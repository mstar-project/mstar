"""The ``draft_model`` and ``eagle3`` methods: the config's defaults and limits, and a draft model's attention
binding over its own layers with query heads of its own (`AttentionConfig(layer_set=, num_qo_heads=)`)."""
from __future__ import annotations

import pytest

from mstar.engine.resources.draft.config import DraftConfig


def test_the_methods_default_and_bound_k():
    assert DraftConfig.parse({"method": "draft_model", "model": "m"}).num_draft_tokens == 3
    assert DraftConfig.parse({"method": "eagle3", "model": "m"}).num_draft_tokens == 3
    assert DraftConfig.parse({"method": "draft_model", "model": "m", "num_draft_tokens": 4}).num_draft_tokens == 4
    with pytest.raises(ValueError, match="at most 4 tokens"):
        DraftConfig.parse({"method": "draft_model", "model": "m", "num_draft_tokens": 7})
    with pytest.raises(ValueError, match="num_draft_tokens must be a positive integer"):
        DraftConfig.parse({"method": "dspark", "model": "m"})
    with pytest.raises(ValueError, match="set model"):
        DraftConfig.parse({"method": "draft_model"})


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
