"""Hy4-flash's components against independent expected values: the released Engram hash multipliers, n-gram ids
and the Engram history built from whole sequences, iHC against its formula, grouped top-k selection against a
brute-force pick, window picks, the sparse latent attention's sink against an explicit softmax, the LSE sink
correction, and the clamped LatentMoE experts against a per-token loop. CPU only."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from mstar.engine.resources.dsa.paged import (
    grouped_topk,
    sparse_latent_attention,
    window_positions,
)
from mstar.engine.state.adapters import with_sinks
from mstar.model.hy4_flash.components.engram import (
    EngramLayer,
    draw_hash_multipliers,
    next_history,
    ngram_ids,
)
from mstar.model.hy4_flash.components.ihc import HyperConnection, HyperHead, merge
from mstar.model.hy4_flash.components.moe import LatentExperts, clamped_experts_reference
from mstar.model.hy4_flash.config import SPARSE, SWA, Hy4FlashConfig


@pytest.fixture(autouse=True)
def _threads():
    torch.set_num_threads(1)
    torch.manual_seed(0)


def test_released_hash_multipliers():
    # transformers#50903's oracle: the released checkpoint compresses its vocabulary to 92620 ids, and these are its
    # layer-2 (1-based) multipliers
    assert draw_hash_multipliers(0, 2, 92620, 3).tolist() == [81853575799317, 39690085502883, 24229915018165]


def _published_config() -> dict:
    """The parts of tencent/Hy4-flash's config.json the geometry reads."""
    swa = [i not in (0, 1) and (i - 1) % 4 != 0 for i in range(42)]
    primes = [[[10312007 + 2 * (o * 8 + h) + 1 for h in range(8)] for o in range(2)]] * 4
    return {"text_config": {
        "model_type": "hy_v4_flash", "vocab_size": 120832, "hidden_size": 3072, "num_hidden_layers": 42,
        "rms_norm_eps": 1e-5, "hidden_act": "silu",
        "layer_types": ["sliding_attention" if s else "deepseek_sparse_attention" for s in swa],
        "num_attention_heads": 32, "swa_num_attention_heads": 64, "q_lora_rank": 1024, "kv_lora_rank": 512,
        "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256, "sliding_window": 512,
        "rope_parameters": {"sliding_attention": {"rope_theta": 10000, "rope_type": "default"},
                            "deepseek_sparse_attention": {"rope_theta": 10000000, "rope_type": "default"}},
        "index_n_heads": 16, "index_head_dim": 128, "index_topk": 2048, "compressed_indexer_compress_ratio": 4,
        "hc_mult": 4, "hc_eps": 1e-6, "mlp_layer_types": ["dense"] + ["sparse"] * 41,
        "intermediate_size": 13824, "moe_intermediate_size": 1536, "routed_expert_hidden_size": 1536,
        "n_routed_experts": 512, "n_shared_experts": 1, "num_experts_per_tok": 16, "routed_scaling_factor": 3.998,
        "norm_topk_prob": True, "engram_layer_ids": [2, 12, 22, 32],
        "engram_layer_head_vocab_sizes": {str(k): p for k, p in zip([2, 12, 22, 32], primes, strict=True)},
        "max_position_embeddings": 1048576, "eos_token_id": 120025, "engram_fp8_embedding": False,
    }}


def test_config_from_the_published_geometry():
    cfg = Hy4FlashConfig.from_hf_config(_published_config())
    assert cfg.sparse_layers == (0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41)
    assert len(cfg.swa_layers) == 30
    assert cfg.engram_layers == (1, 11, 21, 31)
    assert (cfg.rope_theta, cfg.swa_rope_theta) == (1e7, 1e4)
    assert cfg.attention(SWA).num_attention_heads == 64 and cfg.attention(SPARSE).num_attention_heads == 32
    assert cfg.attention(SPARSE).softmax_scale == 256 ** -0.5
    # the default schedule is the published one
    assert Hy4FlashConfig().layer_types == cfg.layer_types


@pytest.mark.parametrize("change", ["fp8_checkpoint", "fp8_engram_by_default"])
def test_config_refuses_what_is_not_served(change):
    """The FP8 checkpoint, and the Engram fp8 round trip, which the reference turns on when the key is absent."""
    hf = _published_config()
    if change == "fp8_checkpoint":
        hf["quantization_config"] = {"quant_method": "fp8", "weight_block_size": [128, 128]}
    else:
        del hf["text_config"]["engram_fp8_embedding"]
    with pytest.raises(ValueError, match="FP8 checkpoint|engram_fp8_embedding"):
        Hy4FlashConfig.from_hf_config(hf)


def test_engram_hash_matches_a_direct_computation():
    cfg = Hy4FlashConfig.reduced()
    layer = EngramLayer(cfg, 1)
    layer.lookup_table.data = torch.randint(0, 300, (cfg.engram_lookup_table_size,), dtype=torch.int32)
    layer.process_weights_after_loading()
    ngrams = torch.tensor([[5, 7, 9], [cfg.engram_lookup_table_size + 3, 7, cfg.engram_pad_id]])
    got = layer.hash(ngrams)
    table, mult = layer.lookup_table.tolist(), layer.hash_multipliers.tolist()
    sizes = [s for order in cfg.engram_head_vocab_sizes[1] for s in order]
    for row, ids in enumerate(ngrams.tolist()):
        c = [table[i] if i < len(table) else table[cfg.engram_pad_id] for i in ids]
        m = [c[j] * mult[j] for j in range(3)]
        mixes = [m[0] ^ m[1]] * 2 + [m[0] ^ m[1] ^ m[2]] * 2
        assert got[row].tolist() == [mix % size for mix, size in zip(mixes, sizes, strict=True)]


def test_ngrams_and_history_match_whole_sequences():
    """Two rows over three steps (a prompt split in two, then one decode token each): every step's n-grams and the
    history it leaves match the n-grams of each whole sequence, with pad before position 0."""
    pad = 2
    seqs = [[11, 12, 13, 14, 15, 16], [21, 22, 23, 24]]
    steps = [[3, 1], [2, 2], [1, 1]]            # tokens of each row per step
    history = torch.full((2, 2), pad)
    done = [0, 0]

    def expected(seq, p):
        return [seq[p - b] if p - b >= 0 else pad for b in range(3)]

    for lens in steps:
        toks, rows, offs, pos = [], [], [], []
        for r, n in enumerate(lens):
            for o in range(n):
                toks.append(seqs[r][done[r] + o])
                rows.append(r)
                offs.append(o)
                pos.append(done[r] + o)
        tokens = torch.tensor(toks)
        got = ngram_ids(tokens, history, torch.tensor(rows), torch.tensor(offs), torch.tensor(pos), pad)
        want = [expected(seqs[r], p) for r, p in zip(rows, pos, strict=True)]
        assert got.tolist() == want
        starts = torch.tensor([0, lens[0]])
        history = next_history(tokens, history, starts, torch.tensor(lens))
        for r, n in enumerate(lens):
            done[r] += n
            # the last two ids so far, the latest last
            assert history[r].tolist() == [seqs[r][i] if i >= 0 else pad for i in (done[r] - 2, done[r] - 1)]


def test_hyper_connection_matches_its_formula():
    m, d = 4, 8
    hc = HyperConnection(m, d, norm_eps=1e-5, hc_eps=1e-6, magnitude=2.0)
    for p in (hc.hc_fn, hc.hc_base, hc.hc_scale):
        p.data = torch.randn_like(p) * 0.1
    streams = torch.randn(3, m, d, dtype=torch.bfloat16)
    post, x = hc(streams)
    flat = streams.flatten(-2).float()
    mixes = (flat @ hc.hc_fn.T) / flat.square().mean(-1, keepdim=True).add(1e-5).sqrt()
    pre = torch.sigmoid(mixes[:, :m] * hc.hc_scale[0] + hc.hc_base[:m]) + 1e-6
    want_post = 2.0 * torch.sigmoid(mixes[:, m:] * hc.hc_scale[1] + hc.hc_base[m:]) + 1e-6
    torch.testing.assert_close(post, want_post)
    torch.testing.assert_close(x, (pre[..., None] * streams.float()).sum(1).to(torch.bfloat16))
    y = torch.randn(3, d, dtype=torch.bfloat16)
    torch.testing.assert_close(merge(post, y, streams),
                               (post[..., None] * y.float()[:, None] + streams.float()).to(torch.bfloat16))
    cfg = Hy4FlashConfig.reduced(hidden_size=d)
    head = HyperHead(cfg)
    for p in (head.hc_head_fn, head.hc_head_base, head.hc_head_scale):
        p.data = torch.randn_like(p) * 0.1
    mixes = (flat @ head.hc_head_fn.T) / flat.square().mean(-1, keepdim=True).add(cfg.rms_norm_eps).sqrt()
    pre = torch.sigmoid(mixes * head.hc_head_scale + head.hc_head_base) + cfg.hc_eps
    torch.testing.assert_close(head(streams), (pre[..., None] * streams.float()).sum(1).to(torch.bfloat16))


class _Block(torch.nn.Module):
    """A stand-in for a layer's attention, FFN or Engram block."""

    def __init__(self, scale: float):
        super().__init__()
        self.scale = scale

    def forward(self, x, *args):
        return torch.tanh(x.float() * self.scale).to(x.dtype)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused hyper-connection kernels")
@pytest.mark.parametrize("rows", [3, 40])
def test_the_fused_reads_wire_the_layers_as_the_torch_reads(rows):
    """The layer loop and the head with the fused reads (each block's write folded into the read after it, the write
    before an Engram block on its own, the last write into the head's read) and with the torch reads give the same
    streams and hidden states. The blocks are stand-ins, the same on both sides."""
    from mstar.model.hy4_flash.components.language_model import Hy4FlashLanguageModel

    torch.manual_seed(0)
    cfg = Hy4FlashConfig.reduced()
    model = Hy4FlashLanguageModel(cfg)
    for i, layer in enumerate(model.layers):
        layer.self_attn, layer.mlp = _Block(1 + i / 10), _Block(0.5 + i / 10)
        if layer.engram_layer is not None:
            layer.engram_layer = _Block(0.3)
    model.cuda()
    for name, p in model.named_parameters():
        if ".hc_" in f".{name.rsplit('.', 1)[-1]}":
            p.data = (torch.randn_like(p) * (0.5 if "base" in name else 0.1)).float()
        else:
            p.data = (1 + 0.1 * torch.randn_like(p)).to(torch.bfloat16)
    assert all(layer.fused_hc for layer in model.layers)
    assert any(layer.engram_layer is not None for layer in model.layers)
    streams0 = torch.randn(rows, cfg.hc_mult, cfg.hidden_size, device="cuda", dtype=torch.bfloat16)
    pos = torch.arange(rows, device="cuda")
    out = []
    for fused in (True, False):
        for layer in model.layers:
            layer.fused_hc = fused
        was = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            streams, write = streams0, None
            for layer in model.layers:
                streams, write = layer(streams, pos, None, None, write)
            out.append((streams, model.head(streams, write)))
        finally:
            torch.set_float32_matmul_precision(was)
    # a fused write may round once where torch rounds twice
    for got, want in zip(*out, strict=True):
        torch.testing.assert_close(got.float(), want.float(), rtol=3e-2, atol=3e-2)


@pytest.mark.parametrize("per_row", [False, True], ids=["shared_runs", "each_row_s_runs"])
@pytest.mark.parametrize("positions", [[3, 15, 16, 17, 40, 63], [0, 1, 2]])
def test_grouped_topk_picks_the_best_complete_groups_and_its_own(positions, per_row):
    group, count, heads, d = 4, 16, 2, 8
    positions = torch.tensor(positions)
    runs = 64 // group
    q, w = torch.randn(len(positions), heads, d), torch.rand(len(positions), heads)
    keys = torch.randn(runs, d)
    # every row's own copy of the runs scores as the one shared set does
    got = grouped_topk(q, w, keys.expand(len(positions), -1, -1) if per_row else keys, positions, count, group)
    scores = torch.einsum("th,ths->ts", w, torch.einsum("thd,sd->ths", q, keys).relu())
    for t, p in enumerate(positions.tolist()):
        own = p // group
        eligible = list(range(own))
        best = sorted(eligible, key=lambda j: -scores[t, j].item())[:count // group - 1]
        want = {j * group + i for j in best for i in range(group)} | set(range(own * group, p + 1))
        picks = [x for x in got[t].tolist() if x >= 0]
        assert len(picks) == len(set(picks)) and set(picks) == want
        assert got[t, :len(picks)].min() >= 0, "the picks come first, the -1s after them"
        if p < count:
            assert set(picks) == set(range(p + 1))   # below the top-k every earlier position is attended


def test_window_positions():
    got = window_positions(torch.tensor([0, 2, 9]), 4)
    assert got.tolist() == [[-1, -1, -1, 0], [-1, 0, 1, 2], [6, 7, 8, 9]]


def test_sparse_latent_attention_sink_matches_an_explicit_softmax():
    t, h, k, rank, rope = 3, 2, 5, 6, 2
    query, picked = torch.randn(t, h, rank + rope), torch.randn(t, k, rank + rope)
    live = torch.rand(t, k) > 0.3
    live[:, 0] = True
    sinks = torch.randn(h)
    got = sparse_latent_attention(query, picked, live, rank, 0.5, sinks)
    for row in range(t):
        for head in range(h):
            s = (picked[row] @ query[row, head]) * 0.5
            s = s[live[row]]
            p = torch.softmax(torch.cat([s, sinks[head:head + 1]]), 0)[:-1]
            torch.testing.assert_close(got[row, head], p @ picked[row, live[row], :rank], rtol=1e-5, atol=1e-5)


class _DenseWithLse:
    """A dense attention that returns the natural log-sum-exp, as the MLA resource does."""

    def __init__(self, keys):
        self.keys = keys

    def run(self, q, return_lse=False, **kwargs):
        s = torch.einsum("thd,kd->thk", q, self.keys)
        out = torch.einsum("thk,kd->thd", s.softmax(-1), self.keys)
        return (out, torch.logsumexp(s, -1)) if return_lse else out


def test_lse_sink_correction_equals_a_softmax_with_the_sink():
    keys, q, sinks = torch.randn(7, 4), torch.randn(3, 2, 4), torch.randn(2)
    got = with_sinks(_DenseWithLse(keys), q, sinks)
    s = torch.einsum("thd,kd->thk", q, keys)
    p = torch.cat([s, sinks.view(1, 2, 1).expand(3, 2, 1)], -1).softmax(-1)[..., :-1]
    torch.testing.assert_close(got, torch.einsum("thk,kd->thd", p, keys))


def test_clamped_experts_match_a_per_token_loop():
    e, latent, inter, limit = 4, 6, 5, 0.5
    gate_up, down = torch.randn(e, 2 * inter, latent), torch.randn(e, latent, inter)
    x = torch.randn(3, latent)
    ids = torch.tensor([[0, 2], [1, 3], [2, 0]])
    w = torch.rand(3, 2)
    got = clamped_experts_reference(x, gate_up, down, w, ids, limit)
    for t in range(3):
        want = torch.zeros(latent)
        for j in range(2):
            g, u = (gate_up[ids[t, j]] @ x[t]).chunk(2)
            want += w[t, j] * (down[ids[t, j]] @ (F.silu(g.clamp(max=limit)) * u.clamp(-limit, limit)))
        torch.testing.assert_close(got[t], want, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("expert_parallel", [False, True])
def test_latent_experts_load_whole_and_sliced_stacks(expert_parallel):
    from mstar.distributed.communication import CommGroup

    class _Group(CommGroup):
        def __init__(self, rank, world):
            self._r, self._w = rank, world

        @property
        def rank(self):
            return self._r

        @property
        def world_size(self):
            return self._w

    e, latent, inter = 4, 6, 8
    gate_up, down = torch.randn(e, 2 * inter, latent), torch.randn(e, latent, inter)
    shards = [LatentExperts(e, latent, inter, _Group(r, 2), expert_parallel, 10.0) for r in range(2)]
    for r, shard in enumerate(shards):
        shard.gate_up_proj.weight_loader(shard.gate_up_proj, gate_up)
        shard.down_proj.weight_loader(shard.down_proj, down)
        if expert_parallel:
            torch.testing.assert_close(shard.gate_up_proj.data, gate_up[2 * r:2 * r + 2])
            sliced = LatentExperts(e, latent, inter, _Group(r, 2), True, 10.0)
            sliced.down_proj.weight_loader(sliced.down_proj, down[2 * r:2 * r + 2])
            torch.testing.assert_close(sliced.down_proj.data, down[2 * r:2 * r + 2])
        else:
            s = slice(4 * r, 4 * r + 4)
            torch.testing.assert_close(shard.gate_up_proj.data[:, :4], gate_up[:, s])
            torch.testing.assert_close(shard.gate_up_proj.data[:, 4:], gate_up[:, inter + 4 * r:inter + 4 * r + 4])
            torch.testing.assert_close(shard.down_proj.data, down[:, :, s])


def test_rank_loaders_survive_a_meta_build():
    """The engine builds the model on meta, casts it and moves it with ``to_empty``, which makes new parameters: the
    sinks and the Engram table must keep the loaders that take this rank's slice."""
    from mstar.distributed.communication import CommGroup
    from mstar.model.hy4_flash.components.attention import Hy4Attention
    from mstar.model.hy4_flash.components.engram import EngramEmbedding

    class _Rank1Of2(CommGroup):
        rank, world_size = 1, 2

        def __init__(self):
            pass

    cfg = Hy4FlashConfig.reduced()
    with torch.device("meta"):
        attn = Hy4Attention(cfg, SWA, 2, _Rank1Of2())
        table = EngramEmbedding([7, 6], 4, _Rank1Of2())
    attn = attn.to(torch.bfloat16).to_empty(device="cpu")
    table = table.to(torch.bfloat16).to_empty(device="cpu")
    sinks = torch.arange(cfg.swa_num_attention_heads, dtype=torch.float32)
    attn.learnable_sink_param.weight_loader(attn.learnable_sink_param, sinks)
    assert attn.learnable_sink_param.tolist() == sinks[2:].tolist(), "rank 1 of 2 holds the last two heads"
    full = torch.arange(13 * 4, dtype=torch.float32).view(13, 4)
    table.weight.weight_loader(table.weight, full)
    assert torch.equal(table.weight[:table.local_rows].float(), full[7:]), "rank 1 of 2 holds rows 7 to 12"


def test_declared_state_validates_and_binds():
    from mstar.engine.state.adapters import node_resources
    from mstar.engine.state.analysis import state_declaration_problems
    from mstar.model.hy4_flash.hy4_flash_model import Hy4FlashModel

    model = Hy4FlashModel("", config_variant="reduced")
    names = {a.name for a in model.declare_state()}
    assert {"sparse_kv", "swa_kv", "index", "engram_hist", "sampler"} <= names
    assert state_declaration_problems(model) == []
    keys = {spec.resource_key for spec in node_resources(model)}
    # each latent pool, its positions and its read, the window read's own DSA resource, and the index's
    assert {"sparse_kv", "swa_kv", "sparse_pos", "swa_pos", "sparse_attn", "swa_attn", "swa_attn.window",
            "index"} <= keys


def test_prefill_steps_pack_prompts_by_the_token_budget():
    """The prefill walk carries a token budget and chunks, and the submodule reports each row's length: a node that
    reports none is scheduled with no budget at all (`MicroScheduler`). Under it whole prompts pack up to the budget,
    the one that does not fit is cut to what is left, and a cut keeps its token ids' span."""
    from mstar.model.hy4_flash.components.language_model import Hy4FlashForCausalLM
    from mstar.model.hy4_flash.hy4_flash_model import Hy4FlashModel
    from mstar.model.hy4_flash.submodules import PREFILL_TOKENS, Hy4FlashLLMSubmodule
    from mstar.model.submodule_base import NodeSubmodule
    from mstar.worker.batch_builder import fill_token_budget_in_start_order as fill

    policy = Hy4FlashModel("", config_variant="reduced").chunking_policy_of()[("LLM", "prefill")]
    assert policy.max_batch_tokens == PREFILL_TOKENS and policy.chunkable
    # what `Engine.declares_input_sequence_len` asks
    assert Hy4FlashLLMSubmodule.get_input_sequence_len is not NodeSubmodule.get_input_sequence_len
    cfg = Hy4FlashConfig.reduced()
    sub = Hy4FlashLLMSubmodule(Hy4FlashForCausalLM(cfg), cfg)
    prompt = {"text_inputs": [torch.arange(37)]}
    assert sub.get_input_sequence_len("prefill", None, prompt).seq_len == 37
    assert sub.get_input_sequence_len("decode", None, {"text_inputs": [torch.zeros(1, dtype=torch.long)]}).seq_len == 1
    whole = sub.prepare_inputs("prefill", None, prompt)
    cut = sub.split_inputs("prefill", None, whole, 10, 25)
    assert cut.input_seq_len == 15 and cut.input_ids.tolist() == list(range(10, 25))
    # the default (FIFO) builder's share: whole prompts while they fit, then the next cut to what is left
    rows = list(range(64))
    take, waiting = fill(rows, dict.fromkeys(rows, 1500), set(rows), PREFILL_TOKENS)
    assert len(take) == PREFILL_TOKENS // 1500 + 1 and sum(take.values()) == PREFILL_TOKENS
    assert len(waiting) == 64 - len(take)
    assert fill([0], {0: PREFILL_TOKENS + 10}, {0}, PREFILL_TOKENS)[0] == {0: PREFILL_TOKENS}


@pytest.mark.parametrize("cuda_graphs, graph_compile", [(True, True), (False, False)])
def test_decode_capture_and_compile_regions(cuda_graphs, graph_compile):
    """Decode declares one batched capture, which compiles nothing whole; every compile region names a module or a
    method of the submodule, the knobs turn each off."""
    import dataclasses

    from mstar.model.hy4_flash.components.language_model import Hy4FlashForCausalLM
    from mstar.model.hy4_flash.submodules import Hy4FlashLLMSubmodule

    cfg = dataclasses.replace(Hy4FlashConfig.reduced(), cuda_graphs=cuda_graphs, graph_compile=graph_compile)
    sub = Hy4FlashLLMSubmodule(Hy4FlashForCausalLM(cfg), cfg)
    configs = sub.get_accelerator_graph_configs(torch.device("cpu"))
    assert [c.capture_graph_walk for c in configs] == (["decode"] if cuda_graphs else [])
    assert not any(c.compile for c in configs)
    regions = sub.compile_regions()
    assert bool(regions) == graph_compile
    for path in regions:
        owner = sub
        for part in path.split("."):
            owner = getattr(owner, part)
        assert isinstance(owner, torch.nn.Module) or callable(owner), path
    if graph_compile:
        # each layer's three stream regions, the indexer's two on sparse layers, the router on MoE layers
        assert sum(path.endswith((".attn_in", ".mlp_in", ".mlp_out")) for path in regions) == 3 * cfg.num_hidden_layers
        assert sum(path.endswith(".pool") for path in regions) == len(cfg.sparse_layers)


def test_published_config_file_parses_when_cached():
    path = Path.home() / ".cache/huggingface/hub"
    configs = sorted(path.glob("models--tencent--Hy4-flash/snapshots/*/config.json"))
    if not configs:
        pytest.skip("tencent/Hy4-flash is not cached")
    cfg = Hy4FlashConfig.from_hf_config(json.loads(configs[-1].read_text()))
    assert cfg.engram_head_vocab_sizes[1][0][0] == 10312007
