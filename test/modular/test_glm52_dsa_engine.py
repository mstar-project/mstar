"""GLM-5.2 on the DSA resource: guard states, the declared step, IndexShare threading and
decode across ``index_topk`` — over the real ``KVManager`` (MLA latent layout), MLA attention
resource and DSA resource on CPU. The resource's own math is test_dsa_resource.py's.
"""
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _cpu_rmsnorm(x, weight, eps=1e-6):
    x32 = x.float()
    normed = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    return (normed * weight.float()).to(x.dtype)


def _cpu_flashinfer() -> types.ModuleType:
    fi = types.ModuleType("flashinfer")
    fi.norm = types.SimpleNamespace(rmsnorm=_cpu_rmsnorm)
    return fi


@pytest.fixture(autouse=True)
def _force_cpu_flashinfer(monkeypatch):
    monkeypatch.setitem(sys.modules, "flashinfer", _cpu_flashinfer())
    install_cpu_rope(monkeypatch)


from mstar.engine.resources import StepContext  # noqa: E402
from mstar.engine.resources.attn.flashinfer_mla import flashinfer_mla_supports  # noqa: E402
from mstar.engine.resources.dsa.config import INDEX_PLANES  # noqa: E402
from mstar.engine.resources.dsa.manager import DSAManager  # noqa: E402
from mstar.engine.resources.dsa.prefill import EAGER_PREFILL_KEY, PREFILL_CHUNK_TOKENS  # noqa: E402
from mstar.engine.state import sample  # noqa: E402
from mstar.engine.state.analysis import state_declaration_problems  # noqa: E402
from mstar.model.glm52.components.attention import Glm52MLAAttention  # noqa: E402
from mstar.model.glm52.components.causal_lm import Glm52ForCausalLM  # noqa: E402
from mstar.model.glm52.config import (  # noqa: E402
    ATTN,
    INDEX_KEYS,
    KV,
    SAMPLER,
    Glm52ModelConfig,
)
from mstar.model.glm52.glm52_model import Glm52Model  # noqa: E402
from mstar.model.glm52.submodules import Glm52LLMSubmodule  # noqa: E402
from mstar.model.glm52.tests.testing import (  # noqa: E402
    POSITIONS,
    bind_cpu_state,
    build_cpu_resources,
    close_step,
    index_topk,
    install_cpu_rope,
    open_step,
)
from mstar.model.submodule_base import (  # noqa: E402
    EMPTY_INPUT_METADATA,
    ARNodeInputs,
    ModelInputsFromEngine,
    engine_step,
)
from mstar.model.utils import process_weights_after_loading  # noqa: E402

# ---------------------------------------------------------------------------
# preprocess guard, both flag states
# ---------------------------------------------------------------------------

class _FakePositions:
    def __init__(self, starts):
        self._starts = starts

    def position(self, rid, label):
        return self._starts[rid]


def _make_submodule(config) -> Glm52LLMSubmodule:
    sub = object.__new__(Glm52LLMSubmodule)
    sub.config = config
    return sub


def _preprocess(sub, starts, seq_len):
    sub.get_device = lambda: torch.device("cpu")
    sub.kv = SimpleNamespace(positions=_FakePositions(starts))
    inputs = [
        ARNodeInputs(
            input_ids=torch.zeros(seq_len, dtype=torch.long),
            input_seq_len=seq_len,
        )
        for _ in starts
    ]
    engine_inputs = SimpleNamespace(request_ids=list(starts))
    return sub.preprocess("prefill", engine_inputs, inputs)


def test_guard_flag_off_holds_context_to_topk():
    cfg = Glm52ModelConfig()
    assert cfg.dsa_long_context is False
    sub = _make_submodule(cfg)
    _preprocess(sub, {"r0": 2032}, seq_len=16)  # exactly topk: allowed
    with pytest.raises(RuntimeError, match="dsa_long_context"):
        _preprocess(sub, {"r0": 2040}, seq_len=16)


def test_guard_flag_on_lifts_cap_to_max_seq_len():
    cfg = Glm52ModelConfig()
    cfg.dsa_long_context = True
    cfg.max_seq_len = 4096
    sub = _make_submodule(cfg)

    # Decode one past topk: allowed (the DSA resource selects for it).
    _preprocess(sub, {"r0": cfg.index_topk}, seq_len=1)

    # The new cap is max_seq_len, not topk.
    with pytest.raises(RuntimeError, match="max_seq_len"):
        _preprocess(sub, {"r0": 4096}, seq_len=1)


def test_guard_flag_on_lets_a_prefill_past_topk_through():
    """The paged DSA path selects for prefill rows too: a prefill past index_topk runs, held to max_seq_len alone."""
    cfg = Glm52ModelConfig()
    cfg.dsa_long_context = True
    cfg.max_seq_len = 4096
    sub = _make_submodule(cfg)
    _preprocess(sub, {"r0": cfg.index_topk}, seq_len=16)
    with pytest.raises(RuntimeError, match="max_seq_len"):
        _preprocess(sub, {"r0": cfg.max_seq_len - 8}, seq_len=16)


# ---------------------------------------------------------------------------
# Model kwarg plumbing + CUDA-graph gate
# ---------------------------------------------------------------------------

def test_model_kwarg_dsa_long_context():
    m = Glm52Model(model_path_hf="", dsa_long_context=True, max_seq_len=4096)
    assert m.config.dsa_long_context is True
    assert m.config.max_seq_len == 4096

    default = Glm52Model(model_path_hf="", dsa_long_context=True)
    assert default.config.max_seq_len == 8192  # checkpoint generation default

    off = Glm52Model(model_path_hf="")
    assert off.config.dsa_long_context is False
    assert off.config.max_seq_len == off.config.index_topk == 2048

    with pytest.raises(ValueError, match="mla_absorb"):
        Glm52Model(model_path_hf="", config_variant="reduced", dsa_long_context=True)
    # under MTP the keys verify with the latents, a plane for the MTP layer too, whose seed pass selects
    mtp = Glm52Model(model_path_hf="", dsa_long_context=True, mtp_num_draft_tokens=2)
    assert state_declaration_problems(mtp) == []
    declared = {each.name: each for each in mtp.declare_state()}
    assert declared[INDEX_KEYS].verify_span == declared[KV].verify_span == 3
    assert mtp.config.num_hidden_layers in declared[INDEX_KEYS].layers


def test_mtp_verifies_its_drafts_on_the_sampler():
    """The decode step verifies k drafts on the sampler, whose block the latent array's verify span holds."""
    mtp = Glm52Model(model_path_hf="", mtp_num_draft_tokens=2)
    (sampler,) = [d for d in mtp.declare_state() if d.name == SAMPLER]
    assert (sampler.verify, sampler.penalty) == (2, False)
    assert state_declaration_problems(mtp) == []


def test_reduced_variant_grows_trunk_for_mtp():
    # reduced() sizes 2 trunk layers, landing the MTP position on a SHARED
    # indexer slot; a reduced-variant serve yaml with MTP on must still
    # construct. Real variants keep the loud SHARED guard in the constructor.
    from mstar.model.glm52.components.indexer import is_full_indexer_layer
    from mstar.model.glm52.components.mtp import Glm52MTPModule

    off = Glm52Model(model_path_hf="", config_variant="reduced_fp8")
    assert off.config.num_hidden_layers == 2  # untouched without MTP

    for variant in ("reduced", "reduced_fp8"):
        m = Glm52Model(
            model_path_hf="", config_variant=variant, mtp_num_draft_tokens=2)
        pos = m.config.num_hidden_layers
        assert is_full_indexer_layer(m.config, pos), variant
        Glm52MTPModule(m.config)  # the SHARED-slot guard no longer fires


def test_long_context_offers_its_captures_which_the_dsa_resource_can_take():
    """Long context offers the decode and prefill captures the short context does: the DSA resource keeps the index
    keys on the latents' pages and plans a captured step into its slot's buffers, so it answers that it can capture.
    A prefill step past its prompt's first chunk takes a key no capture has (`prefill_capture_key`)."""
    cfg = _longctx_reduced_cfg(topk=4)
    sub = Glm52LLMSubmodule(language_model=_build_absorbed_model(cfg, seed=0), config=cfg)
    walks = {config.capture_graph_walk for config in sub.get_accelerator_graph_configs(torch.device("cpu"))}
    assert walks == {"decode", "prefill"}
    resources, _ = build_cpu_resources(cfg)
    assert resources[INDEX_KEYS].can_capture()
    assert sub.disable_torch_compile, "an uncaptured long-context step would key the compiled frame on its length"


# ---------------------------------------------------------------------------
# The real resources: reduced absorbed model driven a step at a time
# ---------------------------------------------------------------------------

def _build_absorbed_model(cfg, seed):
    """Randomize EVERY parameter (MoE expert containers are raw
    ``torch.empty`` at construction — garbage in them NaNs the logits)."""
    from mstar.model.glm52.components.moe import Glm52SparseMoeBlock

    torch.manual_seed(seed)
    model = Glm52ForCausalLM(cfg)
    model.model.embed_tokens.weight.data.normal_(0, 0.05)
    model.model.norm.weight.data.normal_(1.0, 0.02)
    model.lm_head.weight.data.normal_(0, 0.02)
    for layer in model.model.layers:
        a = layer.self_attn
        for lin in (a.q_a_proj, a.q_b_proj, a.kv_a_proj_with_mqa,
                    a.kv_b_proj, a.o_proj):
            lin.weight.data.normal_(0, 0.03)
        for norm in (a.q_a_layernorm, a.kv_a_layernorm):
            norm.weight.data.normal_(1.0, 0.02)
        if a.indexer is not None:
            a.indexer.wq_b.weight.data.normal_(0, 0.05)
            a.indexer.wk.weight.data.normal_(0, 0.05)
            a.indexer.weights_proj.weight.data.normal_(0, 0.05)
            a.indexer.k_norm.weight.data.normal_(1.0, 0.02)
            a.indexer.k_norm.bias.data.normal_(0, 0.02)
        layer.input_layernorm.weight.data.normal_(1.0, 0.02)
        layer.post_attention_layernorm.weight.data.normal_(1.0, 0.02)
        mlp = layer.mlp
        if isinstance(mlp, Glm52SparseMoeBlock):
            mlp.gate.weight.data.normal_(0, 1)
            mlp.gate.e_score_correction_bias.data = torch.randn(
                cfg.n_routed_experts, dtype=torch.float32)
            mlp.experts.gate_up_proj.data.normal_(0, 0.05)
            mlp.experts.down_proj.data.normal_(0, 0.05)
            mlp.shared_expert.gate_up_proj.weight.data.normal_(0, 0.05)
            mlp.shared_expert.down_proj.weight.data.normal_(0, 0.05)
        else:
            mlp.gate_up_proj.weight.data.normal_(0, 0.05)
            mlp.down_proj.weight.data.normal_(0, 0.05)
    process_weights_after_loading(model, torch.device("cpu"))
    return model.eval()


class _Driver:
    """The engine's per-step cycle for one request over the real resources:
    declare -> admit -> plan (the DSA resource plans its rows off the live KV
    plan, as serving would) -> preprocess -> forward -> commit."""

    def __init__(self, sub: Glm52LLMSubmodule, cfg: Glm52ModelConfig, rid="r0", page_size=8):
        self.sub, self.rid = sub, rid
        self.resources, self.runner = build_cpu_resources(cfg, [rid], page_size=page_size)
        bind_cpu_state(sub, cfg, self.resources)

    def step(self, walk: str, ids: torch.Tensor, chunk_start: int = 0, chunk_total: int | None = None) -> torch.Tensor:
        """One step of ``ids``; ``chunk_start`` and ``chunk_total`` make it a chunk of a longer prompt, as the engine's
        split marks one. The declared step is ``last_step``."""
        ar = ARNodeInputs(input_ids=ids, input_seq_len=ids.shape[0], chunk_start=chunk_start, chunk_total=chunk_total)
        step = self.last_step = engine_step(self.sub, graph_walk=walk, request_ids=[self.rid], inputs=[ar])
        ctx = StepContext(request_ids=(self.rid,), graph_walk=walk, slot=0, capture=False)
        assert open_step(self.runner, step, ctx).ok
        engine_inputs = ModelInputsFromEngine(
            request_ids=[self.rid], per_request_info={}, resources=self.resources, step=step)
        packed = self.sub.preprocess(walk, engine_inputs, [ar])
        with torch.no_grad():
            logits = self.sub.forward(walk, engine_inputs, **packed)["logits"][0]
        # the step's one draw, which forward_batched takes and the logits forward leaves
        sample(self.sub.sampler, logits)
        close_step(self.runner, step)
        return logits


def _serve_steps(driver: _Driver, prompt, decode_tokens):
    """Prefill + teacher-forced decode. Returns the per-step logits."""
    logits_per_step = []
    for i, ids in enumerate([prompt, *[t.view(1) for t in decode_tokens]]):
        logits_per_step.append(driver.step("prefill" if i == 0 else "decode", ids))
    return logits_per_step


def _longctx_reduced_cfg(topk):
    cfg = Glm52ModelConfig.reduced()
    cfg.mla_absorb = True
    cfg.dsa_long_context = True
    cfg.index_topk = topk
    return cfg


def test_declared_step_under_dsa_adds_the_dsa_step():
    cfg = _longctx_reduced_cfg(topk=4)
    sub = Glm52LLMSubmodule(language_model=_build_absorbed_model(cfg, seed=0), config=cfg)
    bind_cpu_state(sub, cfg, build_cpu_resources(cfg)[0])
    ar = ARNodeInputs(input_ids=torch.tensor([1, 2, 3]), input_seq_len=3)
    step = engine_step(sub, graph_walk="prefill", request_ids=["r0"], inputs=[ar])
    assert set(step.steps) == {KV, ATTN, POSITIONS, SAMPLER, INDEX_KEYS}
    assert step.segments[0].span == 3


def test_full_to_shared_threading_order(monkeypatch):
    """Layer 1 (SHARED, no indexer weights) must consume the pick layer 0 (FULL) carried
    THIS forward — the IndexShare reuse window."""
    cfg = _longctx_reduced_cfg(topk=4)
    model = _build_absorbed_model(cfg, seed=0)
    sub = Glm52LLMSubmodule(language_model=model, config=cfg)
    driver = _Driver(sub, cfg)
    dsa = driver.resources[INDEX_KEYS]

    trace = []
    layer = {}

    def spy(self, selection, q_nope, q_pe, latent_layer, sm_scale, label="main"):
        trace.append((layer["idx"], selection))
        return torch.zeros_like(q_nope)

    monkeypatch.setattr(DSAManager, "attend", spy)
    index_pass = Glm52MLAAttention._index_pass

    def tagged(self, *args, **kwargs):
        layer["idx"] = self.layer_idx
        return index_pass(self, *args, **kwargs)

    monkeypatch.setattr(Glm52MLAAttention, "_index_pass", tagged)

    picks = []
    select = DSAManager.select

    def counting(self, *args, **kwargs):
        result = select(self, *args, **kwargs)
        picks.append(result)
        return result

    monkeypatch.setattr(DSAManager, "select", counting)

    prompt = torch.randint(0, cfg.vocab_size, (4,))  # ctx 4 == topk: identity
    decode = [torch.tensor(5)]  # ctx 5 > topk: selection engages
    _serve_steps(driver, prompt, decode)

    # One FULL computation, consumed IN ORDER by layer 0 then layer 1, and
    # both consumed the very tensor the FULL layer produced.
    assert len(picks) == 1
    assert [idx for idx, _ in trace] == [0, 1]
    assert trace[0][1] is picks[0]
    assert trace[1][1] is picks[0]

    # the FULL layer's keys sit on the latents' pages, in a plane of its own; the SHARED layer has none
    kv = driver.resources[KV]
    assert kv.kv_cache.aux[INDEX_PLANES].shape[0] == 1
    assert dsa.current().host.pos == [4]
    assert kv._streams["r0"]["main"].stored_len == 5

    driver.runner.remove_request("r0")
    assert "r0" not in kv._streams, "the keys free with the request's pages"


# ---------------------------------------------------------------------------
# CPU decode across the topk boundary: prefix property + real divergence
# ---------------------------------------------------------------------------

def test_decode_across_topk_prefix_property_and_divergence():
    """Teacher-forced decode with topk=6 vs a dense comparator (topk lifted so selection
    never engages).
    """
    topk = 6
    cfg = _longctx_reduced_cfg(topk)
    model = _build_absorbed_model(cfg, seed=3)
    sub = Glm52LLMSubmodule(language_model=model, config=cfg)

    torch.manual_seed(7)
    prompt = torch.randint(0, cfg.vocab_size, (3,))
    decode = list(torch.randint(0, cfg.vocab_size, (6,)))
    # Step i covers context 3 + 1 + i tokens after it: steps 0..2 end at
    # ctx 4, 5, 6 (identity); steps 3..5 end at 7, 8, 9 (sparse).

    driver = _Driver(sub, cfg, page_size=4)  # the sparse steps span 3 pages
    assert not flashinfer_mla_supports(cfg.kv_lora_rank, cfg.qk_rope_head_dim)
    sparse_logits = _serve_steps(driver, prompt, decode)
    assert driver.resources[KV]._streams["r0"]["main"].stored_len == 3 + len(decode)
    driver.runner.remove_request("r0")
    assert "r0" not in driver.resources[KV]._streams

    cfg.index_topk = 512  # dense comparator: identity regime end to end
    driver2 = _Driver(sub, cfg, page_size=4)  # fresh cache, same weights
    dense_logits = _serve_steps(driver2, prompt, decode)
    driver2.runner.remove_request("r0")

    for i in range(4):  # prefill + decode steps 0..2
        assert torch.equal(sparse_logits[i], dense_logits[i]), f"step {i}"
    for i in range(4, 7):  # decode steps 3..5: beyond topk
        assert not torch.equal(sparse_logits[i], dense_logits[i]), f"step {i}"
        assert torch.isfinite(sparse_logits[i]).all()


def _slot_positions(slots, pages, page_size):
    """Request positions of latent-cache slots, by the request's pages."""
    where = {int(p): j for j, p in enumerate(pages.tolist())}
    return [where[int(s) // page_size] * page_size + int(s) % page_size for s in slots]


def _masked_reference(cache, pages, page_size, n_keys, picked, query, scale, rank):
    """Dense MQA over a request's first ``n_keys`` cached latents with every position outside
    ``picked`` masked; shares no code with dsa/paged.py or sparse_mla."""
    pos = torch.arange(n_keys)
    flat = cache[pages[pos // page_size].long(), pos % page_size].float()
    mask = torch.full((n_keys,), float("-inf"))
    mask[picked] = 0.0
    weights = ((query.float() @ flat.T) * scale + mask).softmax(-1)
    return weights @ flat[:, :rank]


def test_decode_past_topk_matches_an_independent_reference(monkeypatch):
    """Past index_topk the FULL layer picks the reference indexer's top index_topk positions over the keys on the
    latents' pages, and every layer attends a dense softmax masked to them."""
    cfg = _longctx_reduced_cfg(topk=4)
    sub = Glm52LLMSubmodule(language_model=_build_absorbed_model(cfg, seed=0), config=cfg)
    index_pass, attend = Glm52MLAAttention._index_pass, DSAManager.attend
    selected, attended = [], []

    def checked_index_pass(self, hidden, q_c, position_ids):
        picks = index_pass(self, hidden, q_c, position_ids)
        if self.indexer is not None and picks is not None:
            dsa = self.index._dsa
            ctx = dsa.current(self.index.label)
            n, page = ctx.host.pos[0] + 1, ctx.page_size
            pos = torch.arange(n)
            plane_idx = self.index._pool_layer[self.index._layer_id(self.layer)]
            plane = dsa._need_kv().aux_view(INDEX_PLANES, plane_idx)
            keys = plane[ctx.pages[pos // page].long(), pos % page]
            q, w = self.indexer.compute_query(q_c, hidden, position_ids)
            want = index_topk(q, w, keys, position_ids, ctx.topk)[0]
            assert sorted(_slot_positions(picks[0, :ctx.topk], ctx.pages, page)) == sorted(want.tolist()), n
            selected.append(n)
        return picks

    def checked_attend(self, slots, q_nope, q_pe, latent_layer, sm_scale, label=None):
        out = attend(self, slots, q_nope, q_pe, latent_layer, sm_scale, label)
        ctx = self.current(label)
        n, page = ctx.host.pos[0] + 1, ctx.page_size
        picked = _slot_positions(slots[0, :ctx.topk], ctx.pages, page)
        assert len(picked) == ctx.topk < n  # a strict subset of the keys the row sees
        query = torch.cat([q_nope, q_pe], dim=-1)[0]
        args = (latent_layer, ctx.pages, page, n)
        ref = _masked_reference(*args, picked, query, sm_scale, q_nope.shape[-1])
        torch.testing.assert_close(out[0].float(), ref, rtol=1e-5, atol=1e-5)
        # discrimination: attending every key the row sees must not match
        dense = _masked_reference(*args, list(range(n)), query, sm_scale, q_nope.shape[-1])
        assert not torch.allclose(out[0].float(), dense, rtol=1e-3, atol=1e-3)
        attended.append(n)
        return out

    monkeypatch.setattr(Glm52MLAAttention, "_index_pass", checked_index_pass)
    monkeypatch.setattr(DSAManager, "attend", checked_attend)
    driver = _Driver(sub, cfg, page_size=4)
    _serve_steps(driver, torch.tensor([5, 9, 2]), torch.tensor([7, 1, 8, 3, 6, 4]))
    # contexts 5..9 select: the FULL layer picks, the FULL and the SHARED layer attend
    assert selected == [5, 6, 7, 8, 9]
    assert attended == [n for n in range(5, 10) for _ in (0, 1)]


def test_prefill_score_chunks_join_at_their_boundaries():
    """Prefill rows score in chunks under ``prefill_score_bytes``: the boundaries move no logit."""
    cfg = _longctx_reduced_cfg(topk=4)
    sub = Glm52LLMSubmodule(language_model=_build_absorbed_model(cfg, seed=2), config=cfg)
    tokens = torch.tensor([5, 9, 2, 7, 1, 8, 3, 6, 4, 11, 13])
    whole = _Driver(sub, cfg, page_size=4)
    logits_whole = whole.step("prefill", tokens)
    whole.runner.remove_request("r0")
    # 3 rows of 11 keys' scores a chunk: 11 rows in 3, 3, 3, 2
    driver = _Driver(sub, cfg, page_size=4)
    driver.resources[INDEX_KEYS].config.prefill_score_bytes = 4 * 11 * 3
    torch.testing.assert_close(driver.step("prefill", tokens), logits_whole, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# A prefill past topk: whole, in chunks, or topk tokens and a decode of the rest
# ---------------------------------------------------------------------------

def test_a_prefill_past_topk_equals_its_chunks_and_a_decode_of_its_tail():
    """Every prefill row selects over its own causal prefix, so a prompt past index_topk prefilled whole, in chunks
    (each writing its latents and keys before the next selects over them), or as topk tokens and a decode of the rest
    reaches the same last logits. The whole prefill attends every row sparse, the others some rows dense, so they
    agree to rounding."""
    topk = 4
    cfg = _longctx_reduced_cfg(topk)
    sub = Glm52LLMSubmodule(language_model=_build_absorbed_model(cfg, seed=5), config=cfg)
    torch.manual_seed(11)
    prompt = torch.randint(0, cfg.vocab_size, (13,))

    def last_logits(prefills, decodes):
        driver = _Driver(sub, cfg, page_size=4)
        start, total = 0, sum(ids.numel() for ids in prefills)
        for ids in prefills:
            logits = driver.step("prefill", ids, start, total if len(prefills) > 1 else None)
            start += ids.numel()
            # a chunk short of the prompt's end samples a token nothing takes, which must leave the sampler as it was
            kept = driver.last_step.steps[SAMPLER].kept_rids
            assert kept == (None if start == total else frozenset()), (start, kept)
        for token in decodes:
            logits = driver.step("decode", token.view(1))
        driver.runner.remove_request("r0")
        return logits

    whole = last_logits([prompt], [])
    chunked = last_logits([prompt[:5], prompt[5:10], prompt[10:]], [])
    stepwise = last_logits([prompt[:topk]], prompt[topk:])
    assert torch.allclose(whole, chunked, atol=1e-5), (whole - chunked).abs().max()
    assert torch.allclose(whole, stepwise, atol=1e-5), (whole - stepwise).abs().max()


def test_long_context_chunks_a_long_prompt_and_runs_its_later_chunks_eager():
    """A long prompt prefills in chunks of the most rows one sparse plan takes. A captured prefill selects within its
    bucket's rows, so a step with a row past its prompt's first chunk takes a capture key no capture has, read from
    where the engine says each row's chunk starts."""
    cfg = _longctx_reduced_cfg(topk=4)
    (policy,) = Glm52Model(model_path_hf="", dsa_long_context=True).get_chunking_policies()["LLM"]
    assert policy.chunkable and policy.walks == ("prefill",) and policy.max_batch_tokens == PREFILL_CHUNK_TOKENS
    assert Glm52Model(model_path_hf="").get_chunking_policies() == {}
    sub = Glm52LLMSubmodule(language_model=_build_absorbed_model(cfg, seed=0), config=cfg)
    first, later = (EMPTY_INPUT_METADATA._replace(chunk_start=start) for start in (0, 8))
    assert sub.cg_key_info("prefill", {7: None}, {7: first}) is None
    assert sub.cg_key_info("prefill", {7: None, 8: None}, {7: later, 8: first}) == EAGER_PREFILL_KEY
    assert sub.cg_key_info("decode", {7: None}, {7: later}) is None

    # the step declare_step stamps reads each row's own chunk start, and must name the capture the engine leased
    def declared(walk, *starts):
        inputs = [ARNodeInputs(input_ids=torch.tensor([1]), input_seq_len=1, chunk_start=s, chunk_total=s + 9)
                  for s in starts]
        return sub.declare_step(walk, [f"r{n}" for n in range(len(starts))], inputs).cg_key_info

    assert declared("prefill", 0, 0) is None
    assert declared("prefill", 8, 0) == declared("prefill", 0, 8) == EAGER_PREFILL_KEY
    assert declared("decode", 8) is None
