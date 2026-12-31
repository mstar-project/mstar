"""A TopKRouter with ``fused_softmax_topk`` routes a decode batch and aligns it in one kernel.
Its choice of experts, its weights and the expert GEMMs' output have to be the eager router's,
and a batch it doesn't cover has to take ``router_topk``."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("triton")

from mstar.model.command_a_plus.components.language_model import CommandAPlusRouter  # noqa: E402
from mstar.model.components import moe  # noqa: E402
from mstar.model.components.moe import NoAuxTcRouter, ParallelSparseMoeBlock, TopKRouter  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="runs Triton kernels")


def _router(experts=128, hidden=256, top_k=8, norm=True, device="cpu", fused=True) -> TopKRouter:
    router = TopKRouter(hidden, experts, top_k, norm_topk_prob=norm, fused_softmax_topk=fused).to(device)
    torch.manual_seed(0)
    router.weight.data.normal_(std=0.2)
    return router.to(torch.bfloat16)


def test_a_cpu_batch_takes_the_eager_router_with_the_flag_set():
    cpu = _router()
    x = torch.randn(2, 256, dtype=torch.bfloat16)
    weights, ids, alignment = cpu.route(x, torch.zeros(128, 64, 256, dtype=torch.bfloat16))
    assert alignment is None
    probs = F.softmax(F.linear(x, cpu.weight), dtype=torch.float, dim=-1)
    ref_weights, ref_ids = probs.topk(8, dim=-1)
    assert torch.equal(ids, ref_ids)
    assert torch.equal(weights, ref_weights / ref_weights.sum(dim=-1, keepdim=True))


def test_only_a_flagged_topk_router_has_the_fused_route():
    assert not TopKRouter(64, 128, 8).fused_softmax_topk
    assert not hasattr(NoAuxTcRouter(64, 128, 8, 2.5), "fused_softmax_topk")
    assert not hasattr(CommandAPlusRouter(64, 128, 8), "fused_softmax_topk")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
@pytest.mark.parametrize("make", [
    pytest.param(lambda: TopKRouter(64, 128, 8), id="topk-default"),
    pytest.param(lambda: NoAuxTcRouter(64, 128, 8, 2.5), id="glm-noaux"),
    pytest.param(lambda: CommandAPlusRouter(64, 128, 8), id="command-a-plus"),
])
def test_a_router_without_the_flag_routes_as_it_always_did(monkeypatch, device, make):
    def refuse(*args, **kwargs):
        raise AssertionError("a router that doesn't set the flag took a fused route")

    monkeypatch.setattr(moe, "route_align", refuse, raising=False)
    monkeypatch.setattr("mstar.utils.fused_moe.decode.router_topk", refuse, raising=False)
    torch.manual_seed(3)
    router = make().to(device).to(torch.bfloat16).requires_grad_(False)
    torch.nn.init.normal_(router.weight)
    x = torch.randn(4, 64, device=device, dtype=torch.bfloat16)
    w1 = torch.zeros(128, 32, 64, device=device, dtype=torch.bfloat16)
    with torch.inference_mode():
        weights, experts, states, alignment = moe._route(router, x, w1, None)
        ref_weights, ref_experts, _ = router(x)
    assert alignment is None and states is None
    assert torch.equal(experts, ref_experts) and torch.equal(weights, ref_weights)


@cuda
def test_router_defaults_to_the_torch_ops():
    torch.manual_seed(2)
    router = TopKRouter(64, 128, 8).cuda().to(torch.bfloat16).requires_grad_(False)
    torch.nn.init.normal_(router.weight)
    x = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        w, ids, _ = router(x)
        probs = F.softmax(F.linear(x, router.weight), dim=-1, dtype=torch.float)
        ref_w, ref_ids = torch.topk(probs, 8, dim=-1)
    assert torch.equal(ids, ref_ids)
    torch.testing.assert_close(w, ref_w / ref_w.sum(dim=-1, keepdim=True), rtol=0, atol=0)


@cuda
def test_router_compiles_with_the_fused_topk():
    router = TopKRouter(64, 128, 8, fused_softmax_topk=True).cuda().to(torch.bfloat16).requires_grad_(False)
    torch.nn.init.normal_(router.weight)
    x = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        eager = router(x)
        compiled = torch.compile(router, fullgraph=True)(x)
    assert torch.equal(eager[1], compiled[1])
    torch.testing.assert_close(eager[0], compiled[0], rtol=0, atol=0)


@pytest.mark.parametrize("shared", [False, True], ids=["routed", "shared-expert"])
@pytest.mark.parametrize(("world", "masked", "aligns"), [(1, False, True), (1, True, False), (2, False, False)])
def test_a_block_offers_its_weights_only_where_it_can_use_the_alignment(monkeypatch, shared, world, masked, aligns):
    block = ParallelSparseMoeBlock(
        hidden_size=8, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=8,
        shared_expert=torch.nn.Identity() if shared else None,
        comm_group=SimpleNamespace(world_size=world, rank=0, all_reduce=lambda t: t),
    )
    seen = []
    real = moe._route
    monkeypatch.setattr(moe, "_route", lambda gate, flat, w1, states: seen.append(w1) or real(gate, flat, w1, states))
    block.experts._dispatch = lambda flat, *args, **kwargs: torch.zeros_like(flat)
    x = torch.randn(3, 8)
    block(x, token_valid=torch.ones(3, dtype=torch.bool) if masked else None)
    assert (seen[0] is block.experts.gate_up_proj) is aligns
    assert (seen[0] is None) is not aligns


@cuda
@pytest.mark.parametrize(("tokens", "top_k"), [(1, 8), (3, 8), (8, 8), (16, 8), (1, 6), (5, 6), (16, 6)])
def test_the_kernels_experts_and_weights_are_the_eager_routers(tokens, top_k):
    from mstar.utils.fused_moe.align import moe_align_block_size

    router = _router(device="cuda", top_k=top_k)
    torch.manual_seed(tokens)
    # fp32 logits rounded to bf16 tie often; torch.topk orders ties arbitrarily
    x = torch.randn(tokens, 256, device="cuda", dtype=torch.bfloat16)
    w1 = torch.zeros(128, 64, 256, device="cuda", dtype=torch.bfloat16)
    weights, ids, alignment = router.route(x, w1)
    assert alignment is not None
    ref_weights, ref_ids, _ = _router(device="cuda", top_k=top_k, fused=False)(x)

    logits = F.linear(x, router.weight).float()
    for row in range(tokens):
        values = logits[row, ids[row].long()]
        assert (values[:-1] >= values[1:]).all(), "ordered by logit"
        floor = values[-1]
        assert (logits[row] > floor).sum() <= top_k - 1, "no expert above the kth was left out"
    # where no tie crosses the kth, the two agree
    kth = logits.topk(top_k + 1, dim=-1).values
    clean = kth[:, top_k - 1] > kth[:, top_k]
    assert torch.equal(ids[clean].sort(dim=-1).values.long(), ref_ids[clean].sort(dim=-1).values)
    assert torch.allclose(
        weights[clean].sort(dim=-1).values.float(), ref_weights[clean].sort(dim=-1).values.float(), atol=1e-2,
    )

    ref_sorted, ref_experts, ref_post = moe_align_block_size(ids, alignment.block_m, 128)
    n = int(alignment.num_tokens_post_padded)
    assert n == int(ref_post)
    m = alignment.block_m
    assert torch.equal(alignment.expert_ids[:n // m], ref_experts[:n // m])
    for b in range(n // m):
        block = slice(b * m, (b + 1) * m)
        assert sorted(alignment.sorted_token_ids[block].tolist()) == sorted(ref_sorted[block].tolist())


@cuda
@pytest.mark.parametrize("tokens", [1, 4, 16])
def test_the_experts_output_matches_through_the_aligned_path(tokens):
    from mstar.utils.fused_moe import fused_experts

    router = _router(device="cuda")
    torch.manual_seed(1000 + tokens)
    x = torch.randn(tokens, 256, device="cuda", dtype=torch.bfloat16)
    w1 = torch.randn(128, 128, 256, device="cuda", dtype=torch.bfloat16) * 0.05
    w2 = torch.randn(128, 256, 64, device="cuda", dtype=torch.bfloat16) * 0.05
    weights, ids, alignment = router.route(x, w1)
    assert alignment is not None
    together = fused_experts(x, w1, w2, weights, ids, alignment=alignment)
    apart = fused_experts(x, w1, w2, weights, ids)
    assert torch.allclose(together.float(), apart.float(), atol=2e-2, rtol=1e-2)


@cuda
@pytest.mark.parametrize("tokens", [3, 5])
def test_the_one_kernel_route_runs_under_a_symbolic_token_count(tokens):
    router = _router(device="cuda")
    w1 = torch.zeros(128, 64, 256, device="cuda", dtype=torch.bfloat16)

    def run(x):
        return router.route(x, w1)[0]

    compiled = torch.compile(run)
    for rows in (tokens, tokens + 1):
        x = torch.randn(rows, 256, device="cuda", dtype=torch.bfloat16)
        assert compiled(x).shape == (rows, 8)


def _takes_router_topk(router, x, align_w1):
    """The batch takes ``router_topk``, with its fp32 weights and int64 experts, and is what ``forward`` returns."""
    weights, ids, alignment = router.route(x, align_w1)
    ref_weights, ref_ids, _ = router(x)
    return (
        alignment is None and ids.dtype == torch.int64 and weights.dtype == torch.float32
        and torch.equal(ids, ref_ids) and torch.equal(weights, ref_weights)
    )


@cuda
def test_the_last_batch_that_fits_takes_the_kernel_and_the_next_takes_router_topk():
    router = _router(device="cuda")
    w1 = torch.zeros(128, 64, 256, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(moe.ROUTE_ALIGN_MAX_SLOTS // 8, 256, device="cuda", dtype=torch.bfloat16)
    assert router.route(x, w1)[2] is not None
    assert _takes_router_topk(router, torch.randn(x.shape[0] + 1, 256, device="cuda", dtype=torch.bfloat16), w1)


@cuda
def test_without_renormalizing_it_takes_router_topk():
    router = _router(device="cuda", norm=False)
    w1 = torch.zeros(128, 64, 256, device="cuda", dtype=torch.bfloat16)
    assert _takes_router_topk(router, torch.randn(4, 256, device="cuda", dtype=torch.bfloat16), w1)


@cuda
def test_with_nothing_to_align_against_it_takes_router_topk():
    router = _router(device="cuda")
    assert _takes_router_topk(router, torch.randn(4, 256, device="cuda", dtype=torch.bfloat16), None)


@cuda
def test_a_batch_fused_experts_runs_per_pair_takes_router_topk():
    """Up to the routed path's crossover, on a shape the per-pair GEMVs fit, ``fused_experts`` reads
    no alignment, so the router doesn't build one; past that the batch takes the one-kernel route.
    On ROCm ``fused_experts`` keeps the grouped path at every size (the per-pair GEMVs target
    NVIDIA GPUs), so the router builds the alignment for the small batch too."""
    from mstar.platforms import current_platform
    from mstar.utils.fused_moe import decode

    router = _router(hidden=1024, device="cuda")
    w1 = torch.zeros(128, 256, 1024, device="cuda", dtype=torch.bfloat16)
    crossover = decode.routed_tuning(w1, w1, router.top_k).pair_max_tokens
    assert crossover and decode.routed_fits(1024, 128, decode.routed_tuning(w1, w1, router.top_k))
    small = torch.randn(crossover, 1024, device="cuda", dtype=torch.bfloat16)
    if current_platform.is_cuda():
        assert _takes_router_topk(router, small, w1)
    else:
        assert router.route(small, w1)[2] is not None
    larger = torch.randn(crossover + 1, 1024, device="cuda", dtype=torch.bfloat16)
    assert router.route(larger, w1)[2] is not None
