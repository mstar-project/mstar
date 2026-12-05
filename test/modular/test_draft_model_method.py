"""The ``draft_model`` and ``eagle3`` methods: the config's defaults and limits, a separate draft model's
declaration, its attention binding over its own layers with query heads of its own
(`AttentionConfig(layer_set=, num_qo_heads=)`), and its refusals. A draft model one row behind its target
(`DrafterNeeds.lag`) is checked end to end on the GPU; these are the CPU halves."""
from __future__ import annotations

import json

import pytest
import torch

from mstar.engine.resources.draft.config import DraftConfig
from mstar.engine.resources.draft.drafter import DRAFT_KEEP_FIRST, ModelGeometry, VerifyNode, verify_writes
from mstar.engine.resources.draft.startup import geometry_problems
from mstar.engine.resources.step import Lag
from mstar.model.components.draft_model import DraftModel, draft_model_refusals
from mstar.model.components.qwen3_lm import Qwen3LMConfig

# Qwen3-0.6B's shapes, drafting for Qwen3-8B's
DRAFT = Qwen3LMConfig(hidden_size=1024, num_hidden_layers=28, num_attention_heads=16, num_key_value_heads=8,
                      head_dim=128, intermediate_size=3072, vocab_size=151936, tie_word_embeddings=True)
TARGET = ModelGeometry(num_layers=36, num_kv_heads=8, head_dim=128, hidden_size=4096, vocab_size=151936)


@pytest.mark.parametrize("method", ["dspark", "eagle3", "draft_model"])
def test_every_method_needs_k_and_its_own_checkpoint(method):
    assert DraftConfig.parse({"method": method, "model": "m", "num_draft_tokens": 7}).num_draft_tokens == 7
    with pytest.raises(ValueError, match="num_draft_tokens must be a positive integer"):
        DraftConfig.parse({"method": method, "model": "m"})
    with pytest.raises(ValueError, match="set model"):
        DraftConfig.parse({"method": method, "num_draft_tokens": 3})


def test_a_draft_model_past_the_measured_k_warns_and_drafts(caplog):
    """Past k = 4 its passes were measured to cost more than they save; replies are unchanged, so it is a
    warning, and the declaration is the one at any k."""
    import logging

    from mstar.model.components.draft_model import MEASURED_K

    with caplog.at_level(logging.WARNING):
        DraftModel(DRAFT, MEASURED_K, kv_key="kv_cache", pos_key="rope")
    assert not caplog.records
    with caplog.at_level(logging.WARNING):
        decl = DraftModel(DRAFT, 7, kv_key="kv_cache", pos_key="rope")
    assert "past 4, the largest k measured" in caplog.text and decl.needs.lag == Lag(1, (2,) + (1,) * 6)


def test_a_binding_names_its_set_and_an_unknown_set_is_refused():
    from mstar.engine.resources.attn.config import AttentionConfig
    from mstar.engine.resources.kv.config import KVLayerSet, PagedKVConfig

    config = PagedKVConfig(num_layers=2, num_kv_heads=2, head_dim=128, num_qo_heads=4, max_seq_len=512)
    config.join(KVLayerSet("kv", "draft", 1, 2, 128))
    with pytest.raises(ValueError, match="no layer set 'nope'"):
        config.geometry_of("nope")
    with pytest.raises(ValueError, match="needs layer_set"):
        AttentionConfig(kv_cache="kv", num_qo_heads=8)


@pytest.mark.parametrize("shards, kv_heads, qo_heads", [(1, 2, 8), (2, 1, 4), (4, 1, 2)])
def test_a_bindings_view_is_its_sets_layers_with_its_own_query_heads_sharded_as_the_pool(shards, kv_heads, qo_heads):
    """A draft model of the pool's KV geometry with query heads of its own (Qwen3-0.6B's 16 over Qwen3-8B's 8 KV
    heads, here 8 over 2): its binding plans with a view of its set, sharded by the pool's rule."""
    from mstar.engine.resources.kv.config import KVLayerSet, PagedKVConfig

    config = PagedKVConfig(num_layers=2, num_kv_heads=2, head_dim=128, num_qo_heads=4, max_seq_len=512,
                           max_num_pages=32, page_size=16)
    config.join(KVLayerSet("kv", "draft", 1, 2, 128))
    view = config.geometry_of("draft", 8)
    assert (view.num_layers, view.num_kv_heads, view.head_dim, view.num_qo_heads) == (1, 2, 128, 8)
    assert (view.num_units, view.tokens_per_page) == (config.num_units, config.tokens_per_page)
    view.shard(shards)
    assert (view.num_kv_heads, view.num_qo_heads) == (kv_heads, qo_heads)


def test_startup_checks_a_drafters_query_heads_against_its_bindings():
    from mstar.engine.resources.attn.config import AttentionConfig, AttentionSpec
    from mstar.engine.resources.draft.drafter import ChunkBoundary, DrafterNeeds, ModelGeometry, VerifyNode
    from mstar.engine.resources.draft.startup import geometry_problems
    from mstar.engine.resources.kv.config import KVSpec, PagedKVConfig

    drafter = ModelGeometry(num_layers=1, num_kv_heads=2, head_dim=128, hidden_size=16, vocab_size=97,
                            num_qo_heads=8)
    target = ModelGeometry(num_layers=2, num_kv_heads=2, head_dim=128, hidden_size=32, vocab_size=97)
    needs = DrafterNeeds(kv=drafter.layer_set("kv", "draft"), chunk_boundary=ChunkBoundary.NONE, geometry=drafter)
    decl = VerifyNode("LLM", "decode", DraftConfig("draft_model", 3, model="d"), needs, target=target)
    pool = KVSpec(resource_key="kv", nodes={"LLM"}, config=PagedKVConfig(
        num_layers=2, num_kv_heads=2, head_dim=128, num_qo_heads=4, max_seq_len=512))
    pool.config.join(needs.kv)
    target_attn = AttentionSpec(resource_key="attn", nodes={"LLM"}, config=AttentionConfig(kv_cache="kv"))
    specs = {"kv": pool, "attn": target_attn}
    # a draft model reads no residual stream, so its width isn't checked; its query heads are
    assert geometry_problems(decl, specs) == [
        "node 'LLM': the drafter's attention has 8 query heads; the attention over KV 'kv' plans 4. A drafter with "
        "query heads of its own attends through a binding that declares them: AttentionConfig(layer_set='draft', "
        "num_qo_heads=...)"
    ]

    def bound(qo):
        return AttentionSpec(resource_key="draft_attn", nodes={"LLM"},
                             config=AttentionConfig(kv_cache="kv", layer_set="draft", num_qo_heads=qo))

    assert geometry_problems(decl, {**specs, "draft_attn": bound(8)}) == []
    assert any("has 8 query heads; the attention over KV 'kv' plans 16" in p
               for p in geometry_problems(decl, {**specs, "draft_attn": bound(16)}))


def _flashinfer_reason() -> str | None:
    import torch

    if not torch.cuda.is_available():
        return "needs CUDA"
    try:
        import flashinfer  # noqa: F401
    except ImportError:
        return "needs flashinfer"
    return None


@pytest.mark.skipif(_flashinfer_reason() is not None, reason=str(_flashinfer_reason()))
def test_a_binding_plans_and_reads_its_set_with_its_own_query_heads():
    """A draft model's attention (8 query heads) over its layer of a target pool of 2 KV heads of 128 whose own
    attention plans 4: FlashInfer planned with the binding's view, run on the set's layer, against a dense read."""
    import torch

    from mstar.engine.resources.attn.config import AttentionStep
    from mstar.engine.resources.attn.flashinfer import FlashInferManager
    from mstar.engine.resources.kv.cache import KVCache
    from mstar.engine.resources.kv.config import KVLayerSet, PagedKVConfig
    from mstar.engine.resources.kv.plan import KVPlanOutput, KVPlanOutputs, PagedIndptrs, SequenceView
    from mstar.engine.resources.step import StepContext

    page, ctx_len, rows_q, qo, dim = 16, 40, 4, 8, 128
    config = PagedKVConfig(num_layers=2, num_kv_heads=2, head_dim=dim, num_qo_heads=4, max_seq_len=512,
                           max_num_pages=32, page_size=page)
    config.join(KVLayerSet("kv", "draft", 1, 2, dim))
    device = torch.device("cuda")
    cache = KVCache(config, device, torch.bfloat16)
    manager = FlashInferManager(kv_cache="kv", device=device, dtype=torch.bfloat16,
                                kv_config=config.geometry_of("draft", qo))
    pages = [1, 2, 3]
    layer = cache.layer_view(config.layer_sets["draft"].first)
    gen = torch.Generator(device="cuda").manual_seed(0)
    layer[pages] = torch.randn(layer[pages].shape, generator=gen, device=device, dtype=torch.bfloat16)
    views = [SequenceView(request_id="r0", label="main", page_idxs=pages, length=ctx_len, to_compute=rows_q)]
    indptrs = PagedIndptrs(
        qo_indptr=torch.tensor([0, rows_q], dtype=torch.int32),
        paged_kv_indptr=torch.tensor([0, len(pages)], dtype=torch.int32),
        paged_kv_indices=torch.tensor(pages, dtype=torch.int32),
        paged_kv_last_page_len=torch.tensor([ctx_len - (len(pages) - 1) * page], dtype=torch.int32),
    )
    step_ctx = StepContext(request_ids=("r0",), graph_walk="prefill", slot=0, capture=False)
    step_ctx.plan_results = {"kv": KVPlanOutputs({"main": KVPlanOutput(cpu_indptrs=indptrs, views=views)})}
    manager.plan(AttentionStep(causal=True), step_ctx)
    q = torch.randn(rows_q, qo, dim, generator=gen, device=device, dtype=torch.bfloat16)
    out = manager.run(q, "main", kv_cache_layer=layer)

    pos = torch.arange(ctx_len, device=device)
    kv = layer[torch.tensor(pages, device=device)[pos // page], :, pos % page].float()  # [ctx, 2, 2, dim]
    k, v = kv[:, 0].repeat_interleave(qo // 2, 1), kv[:, 1].repeat_interleave(qo // 2, 1)
    at = torch.arange(ctx_len - rows_q, ctx_len, device=device)
    mask = pos[None, :] <= at[:, None]
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.float().transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), attn_mask=mask,
    ).transpose(0, 1)
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)
@pytest.mark.parametrize("k", [1, 3, 4, 6])
def test_a_draft_model_lags_one_row_in_one_row_passes(k):
    decl = DraftModel(DRAFT, k, kv_key="kv_cache", pos_key="rope")
    needs = decl.needs
    assert needs.lag == Lag(1, (2,) + (1,) * (k - 1)) and sum(needs.lag.passes) == k + 1
    assert needs.kv.num_layers == 28 and (needs.kv.num_kv_heads, needs.kv.head_dim) == (8, 128)
    assert needs.carry.width == 1 and needs.carry.dtype == torch.int64
    assert DRAFT_KEEP_FIRST in verify_writes(needs)
    (binding,) = decl.node_resources({"LLM"})
    assert binding.config.layer_set == "draft_model" and binding.config.num_qo_heads == 16


def test_the_draft_model_non_goals_are_refused():
    # its depth is bounded by DraftConfig.parse alone (`test_the_methods_default_and_bound_k`)
    qwen3 = {"model_type": "qwen3", "vocab_size": 151936, "use_sliding_window": False}
    assert draft_model_refusals(qwen3, 151936) == []
    for hf, why in [
        ({**qwen3, "model_type": "qwen3_moe", "num_experts": 128}, "Qwen3 dense family"),
        ({**qwen3, "model_type": "llama"}, "Qwen3 dense family"),
        ({**qwen3, "vocab_size": 32000}, "another vocabulary"),
        ({**qwen3, "use_sliding_window": True}, "sliding-window"),
    ]:
        assert any(why in problem for problem in draft_model_refusals(hf, 151936)), (hf, why)


def _write_tokenizer(directory, words: list[str]) -> None:
    """A loadable tokenizer of ``words``: the target's own is loaded at construction (its stop
    ids), before the draft model's is compared."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    tokenizer = Tokenizer(models.WordLevel({word: i for i, word in enumerate(words)}, unk_token=words[0]))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(directory / "tokenizer.json"))
    (directory / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}))


def test_a_draft_model_with_another_tokenizer_is_refused(tmp_path):
    pytest.importorskip("tokenizers")
    from qwen3_cpu import TARGET, make_model, write_checkpoints

    target, _ = write_checkpoints(tmp_path)
    draft = tmp_path / "draft"
    draft.mkdir()
    (draft / "config.json").write_text(json.dumps(TARGET))
    _write_tokenizer(target, ["<unk>", "a", "b"])
    _write_tokenizer(draft, ["<unk>", "c", "d"])
    block = {"method": "draft_model", "model": str(draft), "num_draft_tokens": 3}
    with pytest.raises(ValueError, match="another tokenizer"):
        make_model(target, block)
    _write_tokenizer(draft, ["<unk>", "a", "b"])
    assert make_model(target, block).drafter_decl is not None


def test_startup_takes_a_draft_models_own_width_and_still_its_vocabulary():
    """A draft model reads only tokens, so its residual width is its own; its vocabulary must be the
    target's (no token map for a draft model)."""
    decl = DraftModel(DRAFT, 3, kv_key="kv_cache", pos_key="rope")
    node = VerifyNode("LLM", "decode", DraftConfig("draft_model", 3, "m"), decl.needs, target=TARGET)
    assert not [p for p in geometry_problems(node, {}) if "residual width" in p]
    other = DraftModel(Qwen3LMConfig(**{**DRAFT.__dict__, "vocab_size": 32000}), 3, kv_key="kv_cache", pos_key="rope")
    node = VerifyNode("LLM", "decode", DraftConfig("draft_model", 3, "m"), other.needs, target=TARGET)
    assert any("vocabulary" in p for p in geometry_problems(node, {}))


def test_the_built_node_drafts_with_its_draft_model_module(tmp_path):
    """The draft model's drafter is an nn.Module: it lives in the node's ``_modules``, and nothing at
    class level may shadow it (the engine refuses a verifying node whose ``drafter`` reads None)."""
    from qwen3_cpu import TARGET, bind_share, build_submodule, make_model, write_checkpoints

    from mstar.model.components.draft_model import DraftModelDrafter

    target, _ = write_checkpoints(tmp_path)
    draft = tmp_path / "draft"
    draft.mkdir()
    # the CPU target's family and vocabulary, two layers
    (draft / "config.json").write_text(json.dumps({**TARGET, "num_hidden_layers": 2}))
    model = make_model(target, {"method": "draft_model", "model": str(draft), "num_draft_tokens": 3}, max_seq_len=512)
    sub = build_submodule(model)
    assert isinstance(sub.drafter, DraftModelDrafter) and sub.drafter is sub._modules["drafter"]
    # k is the engine's to bind at load
    assert bind_share(sub, 3)._block == 4


def test_the_draft_model_selects_each_pass_through_the_engines_selector_before_it_runs():
    """The draft model names none of the resources its passes select: it calls `DraftInputs.select_pass`,
    which the engine binds from the lag's resources, before each pass and ends the passes after the last."""
    from mstar.engine.resources.draft.drafter import DraftInputs
    from mstar.model.components.draft_model import DraftModelDrafter

    tiny = Qwen3LMConfig(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                         head_dim=16, intermediate_size=64, vocab_size=16, tie_word_embeddings=True)
    k, n = 3, 2
    drafter = DraftModelDrafter(DraftModel(tiny, k, kv_key="kv_cache", pos_key="rope"))
    events = []
    drafter._run = lambda ids: events.append(("run", ids.numel())) or torch.zeros(ids.numel(), 32)
    drafter.lm.logits = lambda hidden: torch.zeros(*hidden.shape[:-1], 16)
    inputs = DraftInputs([1, 2], torch.zeros(n, dtype=torch.long), {}, k, torch.zeros(n, 1, dtype=torch.long),
                         select_pass=lambda p: events.append(("select", p)))
    assert drafter.propose(inputs).shape == (n, k)
    assert events == [("select", 0), ("run", 2 * n), ("select", 1), ("run", n), ("select", 2), ("run", n),
                      ("select", None)]


@pytest.mark.parametrize("method", ["eagle3", "draft_model"])
def test_a_drafter_reads_its_weights_from_the_snapshot_its_config_came_from(tmp_path, monkeypatch, method):
    """EAGLE-3 and the draft model, as DSpark: the declaration carries the directory its config was read in
    (`checkpoint_dir`, which roots the prefix cache), and build fetches a hub id's weights at that snapshot's
    commit (`checkpoint_weights_dir`); a local checkpoint is read where it is."""
    import huggingface_hub
    from qwen3_cpu import make_model, write_checkpoints
    from test_drafter_share import DRAFT_MODEL, EAGLE3

    from mstar.model.components.hosted_drafter import checkpoint_weights_dir

    target, _ = write_checkpoints(tmp_path)
    local = tmp_path / method
    local.mkdir()
    config = json.dumps({"draft_model": DRAFT_MODEL, "eagle3": EAGLE3}[method])
    (local / "config.json").write_text(config)
    decl = make_model(target, {"method": method, "model": str(local), "num_draft_tokens": 3}).drafter_decl
    assert decl.checkpoint_dir == str(local)
    assert checkpoint_weights_dir(decl.checkpoint, decl.checkpoint_dir, decl.cache_dir) == local
    calls = []
    snapshot = tmp_path / "snapshots" / "0123abcd"

    def download(repo_id, **kwargs):
        calls.append(kwargs.get("revision"))
        snapshot.mkdir(parents=True, exist_ok=True)
        (snapshot / "config.json").write_text(config)
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    hub = {"method": method, "model": "org/drafter", "num_draft_tokens": 3}
    decl = make_model(target, hub).drafter_decl
    assert decl.checkpoint_dir == str(snapshot) and calls == [None]
    assert checkpoint_weights_dir(decl.checkpoint, decl.checkpoint_dir, decl.cache_dir) == snapshot
    assert calls == [None, "0123abcd"]
