"""A request's draws never share an RNG offset, whichever path each step takes.

A step samples eagerly (no slot lease: a prefill past the capture buckets, a
batch over the largest bucket) or under a captured graph, and both draw from
the request's one offset counter. Both ways the captured sampler keeps it are
covered: the in-graph scatter (the default where a node reads its tokens back on
the device, rows taken at admission) and the scatter after the replay.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

sys.path.insert(0, ".")

import pytest
import torch

from mstar.engine.resources.sampler import utils as sampler_utils
from mstar.engine.resources.sampler.config import SamplerStep, SamplingReqConfig
from mstar.engine.resources.sampler.resource import SamplerResource
from mstar.engine.resources.step import BucketKey, SlotLease, StepContext

V = 64
RID = 7
LEASE = SlotLease(slot=0, bucket=BucketKey("decode", 1, 1))
NODE, WALK = "llm", "decode"


@pytest.fixture(params=[True, False], ids=["ingraph_scatter", "scatter_after_replay"])
def ingraph(request, monkeypatch) -> bool:
    monkeypatch.setenv("MSTAR_SAMPLER_INGRAPH_SCATTER", "1" if request.param else "0")
    monkeypatch.setenv("MSTAR_DEVICE_LOOPBACK", "1")
    return request.param


def _resource(device: torch.device, ingraph: bool, **spec) -> SamplerResource:
    res = SamplerResource(vocab_size=V, enable_repetition_penalty=True, device=device, **spec)
    res.enable_device_loopback_reader()
    res.build_accelerator_graph_buffers([SimpleNamespace(slot=0)], max_bs=1, max_seq_len=1)
    assert res._cg_buffers.ingraph_scatter is ingraph
    return res


def _ingest(res: SamplerResource, rid: int, seed: int) -> None:
    cfg = SamplingReqConfig(temperature=1.0)
    cfg.apply_conductor_config(seed=seed, resource_key="sampler")
    res.ingest_request(rid, cfg)
    if res._cg_buffers.ingraph_scatter:
        # admission takes its row
        assert res.reserve(rid, NODE, WALK, None) is None


def _ctx(rid: int, captured: bool) -> StepContext:
    return StepContext(
        request_ids=(rid,), graph_walk="decode" if captured else "prefill", slot=0,
        capture=False, slot_lease=LEASE if captured else None,
    )


@pytest.fixture
def drawn(monkeypatch):
    """The (seed, offset) each draw used, in order, via the two kernel entry points."""
    calls: list[tuple[int, int]] = []

    def eager(logits, *, seed, rand_offset, **kwargs):
        calls.append((int(seed[0]), int(rand_offset[0])))
        return torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)

    def captured(logits, temperature, top_k, top_p, seed, offset, **kwargs):
        calls.append((int(seed[0]), int(offset[0])))
        return torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)

    monkeypatch.setattr(sampler_utils, "sample_tokens", eager)
    monkeypatch.setattr(sampler_utils, "sample_accelerator_graphable_gpu", captured)
    return calls


def _run(res: SamplerResource, rid: int, modes: str, step: SamplerStep = SamplerStep()) -> None:
    """One step per mode, "E" eager or "C" captured (the replay's gather,
    in-graph advance and commit, run eagerly)."""
    logits = torch.zeros(1, V, device=res._device)
    for mode in modes:
        ctx = _ctx(rid, captured=mode == "C")
        res.plan(step, ctx)
        res.sample([rid], logits)
        res.commit(step, ctx)


# between them, every transition (EE, EC, CC, CE) from either first step
@pytest.mark.parametrize("modes", ["EECCE", "CCEEC"])
def test_offsets_are_unique_across_eager_and_captured_steps(drawn, ingraph, modes):
    res = _resource(torch.device("cpu"), ingraph)
    _ingest(res, RID, seed=1)
    _run(res, RID, modes)
    assert [offset for _, offset in drawn] == list(range(len(modes)))
    assert len({seed for seed, _ in drawn}) == 1


def test_a_dropped_eager_draw_does_not_advance(drawn, ingraph):
    res = _resource(torch.device("cpu"), ingraph)
    _ingest(res, RID, seed=1)
    _run(res, RID, "E", SamplerStep(kept_rids=frozenset()))
    _run(res, RID, "EC")
    assert [offset for _, offset in drawn] == [0, 0, 1]


def test_a_recycled_slot_starts_at_zero(drawn, ingraph):
    """A slot reused after eager and captured draws starts at offset 0,
    whichever path draws first."""
    res = _resource(torch.device("cpu"), ingraph)
    _ingest(res, RID, seed=1)
    _run(res, RID, "ECE")
    slot = res._cg_buffers._rid_to_slot[RID]
    res.remove_request(RID)
    for first in "EC":
        drawn.clear()
        _ingest(res, RID + 1, seed=2)
        assert res._cg_buffers._rid_to_slot[RID + 1] == slot
        _run(res, RID + 1, first + "EC")
        assert [offset for _, offset in drawn] == [0, 1, 2]
        res.remove_request(RID + 1)


def test_a_recycled_handle_clears_offset_config_and_penalty():
    """Removing and re-ingesting the same handle resets offset, config, penalty membership, and mask."""
    res = SamplerResource(vocab_size=16, enable_repetition_penalty=True, device=torch.device("cpu"))
    res.ingest_request(RID, SamplingReqConfig(repetition_penalty=1.3))
    res._sampler.get_token_mask(RID).add_tokens(5)
    res._sampler._step_offset[RID] += 1
    res.remove_request(RID)

    res.ingest_request(RID, SamplingReqConfig(temperature=0.5))

    assert res._sampler._step_offset[RID] == 0
    assert res._sampler._sampling_config[RID].temperature == pytest.approx(0.5)
    assert RID not in res._penalty_rids
    assert not res._sampler.get_token_mask(RID)._seen_token_mask.any()


@pytest.mark.parametrize("spec,fused_draw", [({}, True), ({"enable_min_p": True}, False)], ids=["plain", "min_p"])
def test_eager_and_captured_steps_pick_the_same_draw_kernel(monkeypatch, ingraph, spec, fused_draw):
    """The draw kernel is the node's: a node that enables min-p draws through
    FlashInfer on an eager step too, though no row in its batch sets min-p."""
    picked = []

    def entry(logits, *args, fused_draw=None, **kwargs):
        picked.append(fused_draw)
        return torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)

    monkeypatch.setattr(sampler_utils, "sample_tokens", entry)
    monkeypatch.setattr(sampler_utils, "sample_accelerator_graphable_gpu", entry)
    res = _resource(torch.device("cpu"), ingraph, **spec)
    _ingest(res, RID, seed=1)
    _run(res, RID, "EC")
    assert picked == [fused_draw, fused_draw]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlashInfer sampling needs CUDA")
@pytest.mark.parametrize("first_step", ["eager", "captured"])
def test_consecutive_draws_are_independent(ingraph, first_step):
    """Real draws and a real graph replay: with the same near-flat logits on a
    request's step and the captured step after it, two independent draws agree
    about 1/V of the time. Two draws at one offset always agree, since an eager
    and a captured step draw this vocabulary alike (``fused_sample``)."""
    pytest.importorskip("flashinfer")
    assert V <= sampler_utils.FUSED_SAMPLE_MAX_VOCAB
    device = torch.device("cuda")
    res = _resource(device, ingraph)
    pad = -1
    res.ingest_capture_row(pad)
    step = SamplerStep()
    capture_ctx = StepContext(
        request_ids=(pad,), graph_walk="decode", slot=0, capture=True, slot_lease=LEASE,
    )
    res.plan(step, capture_ctx)
    static_logits = torch.zeros(1, V, device=device)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):  # Triton autotune and FlashInfer JIT outside capture
            res.sample([pad], static_logits)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = res.sample([pad], static_logits)
    res.commit(step, capture_ctx)

    logits = 0.1 * torch.randn(1, V, generator=torch.Generator().manual_seed(0)).to(device)

    def captured(rid: int) -> int:
        ctx = _ctx(rid, captured=True)
        res.plan(step, ctx)
        static_logits.copy_(logits)
        graph.replay()
        res.commit(step, ctx)
        return static_out.item()

    n, same = 64, 0
    for i in range(n):
        _ingest(res, i, seed=1000 + i)
        if first_step == "eager":
            ctx = _ctx(i, captured=False)
            res.plan(step, ctx)
            first = res.sample([i], logits).item()
            res.commit(step, ctx)
        else:
            first = captured(i)
        same += int(first == captured(i))
        res.remove_request(i)
    # independent: ~n/V = 1 expected; the shared offset gave n
    assert same <= 8, f"{same}/{n} consecutive token pairs equal"
