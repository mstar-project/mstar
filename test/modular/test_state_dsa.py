"""DSA reads an MLA latent array sparsely: an indexer scores each row's index keys, keeps its top positions, and the
latent read attends only those.

The keys are an array of their own, read by `TopK`, and they sit on the latent array's pages, in its pool's aux planes,
a plane per layer of the key array. The latent array reads through `Selected(of=...)`, and the model passes the picks,
which name the positions by their slots in those pages. While no row reaches more than the read's count, `selects`
says so and the latent read attends densely. A key array that doesn't pair with its latent would pick positions the
latent doesn't hold. The k-pool indexer, `KPoolTopK`, is test_state_kpool.py's.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

sys.path.insert(0, ".")
sys.path.insert(0, "test/modular")

import pytest
import torch
from test_state_declaration_checks import _StubModel

from mstar.engine.resources.dsa.config import INDEX_PLANES, DSAConfig, DSAStep
from mstar.engine.resources.dsa.manager import DSAManager
from mstar.engine.resources.kv.config import AuxPlanes
from mstar.engine.resources.kv.plan import PagedIndptrs, SequenceView
from mstar.engine.resources.step import Segment, StepContext, SubmoduleStep
from mstar.engine.state import (
    Array,
    ArrayStep,
    Attend,
    Causal,
    Entry,
    KVEntry,
    LatentAttend,
    LatentEntry,
    Positions,
    Read,
    Selected,
    TensorType,
    TopK,
    Window,
    pool_prior,
    selects,
)
from mstar.engine.state.adapters import LATENT, PAGED_KEYS, StateSetup, _resolve, build_handle, build_specs, storage_of
from mstar.engine.state.analysis import state_declaration_problems

LAYERS, PAGES, PAGE, HEADS, RANK, ROPE, DIM, COUNT, SCALE = 2, 8, 4, 4, 16, 8, 8, 4, 0.125
SLOTS = PAGES * PAGE


def _keys(**overrides) -> Array:
    return Array("keys", **{
        "nodes": {"LLM"}, "layers": frozenset(range(LAYERS)),
        "entry": Entry(tensors={"k": TensorType((DIM,), dtype=torch.float32)}), "max_len": SLOTS,
        "reads": {"index": Read(mask=Causal(), op=TopK(COUNT, heads=HEADS))}, **overrides,
    })


def _latent(**overrides) -> Array:
    return Array("kv", **{
        "nodes": {"LLM"}, "layers": frozenset(range(LAYERS)),
        "entry": LatentEntry(rank=RANK, rope_dim=ROPE, dtype=torch.float32), "max_len": SLOTS,
        "reads": {"attn": Read(mask=Selected("keys"), op=LatentAttend(HEADS, scale=SCALE))}, **overrides,
    })


def _ref_picks(q, w, keys, position):
    """The positions one row at ``position`` picks over ``keys``: its ``COUNT`` best by the indexer's score, ties to the
    earlier position."""
    scores = torch.einsum("h,hs->s", w.float(), torch.einsum("hd,sd->hs", q.float(), keys.float()).relu())
    scores = scores[: position + 1]
    order = torch.sort(scores, descending=True, stable=True).indices[:COUNT]
    return set(order.tolist())


class _Pages:
    """Latent planes and their aux planes on ``PAGES`` pages, written at the step's slots."""

    def __init__(self):
        self.latents = torch.randn(LAYERS, PAGES, PAGE, RANK + ROPE)
        self.aux = torch.zeros(LAYERS, PAGES, PAGE, DIM)
        self.slots = None  # this step's (page, offset) per token

    def layer_view(self, layer):
        return self.latents[layer]

    def aux_view(self, name, plane):
        assert name == INDEX_PLANES
        return self.aux[plane]

    def write_aux(self, name, rows, layer_idx, label):
        page, offset = self.slots
        self.aux[layer_idx][page, offset] = rows.to(self.aux.dtype)

    def opens_label(self, rid, label):
        return True


class _StubMLA:
    """Counts the dense reads and returns zeros."""

    requires_kv_write = True

    def __init__(self):
        self.runs = 0

    def run(self, q, label=None, kv_cache_layer=None, q_pe=None):
        self.runs += 1
        return torch.zeros_like(q)


def _dsa(pages: _Pages) -> DSAManager:
    kv = SimpleNamespace(tokens_per_page=PAGE, max_seq_len=SLOTS, num_qo_heads=HEADS, kv_lora_rank=RANK,
                         qk_rope_head_dim=ROPE)
    dsa = DSAManager(DSAConfig(kv_cache="kv", topk=COUNT, sm_scale=SCALE, dense_below_topk=True, index_head_dim=DIM),
                     kv, torch.device("cpu"))
    dsa.bind_dependencies({"kv": pages})
    return dsa


def _plan(dsa: DSAManager, pages: _Pages, table: list[int], start: int, end: int, walk: str = "prefill") -> None:
    """Plan one request's rows at positions ``[start, end)`` over ``table``, and point the pages' writes there."""
    views = [SequenceView("r0", "main", table, length=end, to_compute=end - start)]
    plan = SimpleNamespace(views=views, cpu_indptrs=PagedIndptrs(
        qo_indptr=None, paged_kv_indptr=torch.tensor([0, len(table)]),
        paged_kv_indices=torch.tensor(table, dtype=torch.int32), paged_kv_last_page_len=None))
    dsa.plan(DSAStep(), StepContext(request_ids=("r0",), graph_walk=walk, slot=0, capture=False,
                                    plan_results={"kv": {"main": plan}}))
    pages.slots = (torch.tensor([table[p // PAGE] for p in range(start, end)]),
                   torch.tensor([p % PAGE for p in range(start, end)]))


def _handles(dsa: DSAManager, pages: _Pages, rows: int, mla=None, arrays=None):
    arrays = arrays or [_latent(), _keys()]
    resources = {"kv": pages, "attn": mla or _StubMLA(), "keys": dsa}
    resolved = _resolve(arrays, StateSetup())
    latent, keys = (build_handle(array, resources, resolved) for array in arrays)
    step = SubmoduleStep(segments=[Segment(1, "main", rows)], state={"kv": ArrayStep(), "keys": ArrayStep()})
    step.set_ctx(StepContext(request_ids=(1,), graph_walk="prefill", slot=0, capture=False))
    for h in (latent, keys):
        h.begin_step(step)
    return latent, keys


def _positions(slots: torch.Tensor, table: list[int]) -> set[int]:
    where = {page * PAGE + o: i * PAGE + o for i, page in enumerate(table) for o in range(PAGE)}
    return {where[int(s)] for s in slots if s >= 0}


def _no_layout(pattern: str, arrays) -> None:
    with pytest.raises(ValueError, match=pattern):
        build_specs(arrays)


# The declarations


def test_topk_and_selected_refuse_their_own_bad_fields():
    for op, cause in ((TopK(0, heads=HEADS), "count must be a positive int"),
                      (TopK(COUNT, heads=0), "heads must be a positive int")):
        with pytest.raises(ValueError, match=cause):
            _keys(reads={"index": Read(mask=Causal(), op=op)})
    with pytest.raises(ValueError, match="TopK needs entry field k 1-D and unsharded"):
        _keys(entry=Entry(tensors={"k": TensorType((2, DIM), dtype=torch.float32)}))
    with pytest.raises(ValueError, match="Selected.of must be a non-empty str"):
        Selected("")


@pytest.mark.parametrize("latent, keys, problem", [
    ({}, None, "'keys' names no declared array"),
    ({}, {"nodes": {"LLM", "vision"}}, "Array 'keys' has other nodes"),
    ({}, {"max_len": SLOTS // 2}, "Array 'keys' has other max_len"),
    ({"verify_span": 2}, {}, "Array 'keys' has other verify_span"),
    ({}, {"reads": {"index": Read(mask=Causal(), op=TopK(COUNT, heads=HEADS)), "reach": Read(mask=Causal())}},
     "Array 'keys' has a read other than TopK"),
])
def test_selected_names_the_array_that_picks_for_it(latent, keys, problem):
    arrays = [_latent(**latent)] + ([] if keys is None else [_keys(**keys)])
    problems = state_declaration_problems(_StubModel(*arrays))
    assert any(problem in each for each in problems), f"the picks would index a log the keys don't hold: {problems}"


def test_a_key_array_sits_on_its_latent_pool_s_pages_and_builds_the_dsa_resource():
    assert storage_of(_keys()) is PAGED_KEYS and storage_of(_latent()) is LATENT
    specs = {spec.resource_key: spec for spec in build_specs([_latent(), _keys()])}
    assert specs["kv"].config.aux_planes == {INDEX_PLANES: AuxPlanes(num_layers=LAYERS, width=DIM)}, (
        "the keys would have no rows beside the latents")
    assert specs["keys"].config == DSAConfig(
        kv_cache="kv", topk=COUNT, sm_scale=SCALE, dense_below_topk=True, index_head_dim=DIM,
    ), "the DSA resource would plan another pool's rows, attend at another scale or pick below its count"


@pytest.mark.parametrize("arrays, cause", [
    ([_keys()], r"latent arrays \[\] pick through it"),
    ([_latent(), _keys(entry=Entry(tensors={"k": TensorType((DIM,), dtype=torch.float32),
                                            "x": TensorType((DIM,), dtype=torch.float32)}))],
     r"an entry other than \['k'\]"),
    ([_latent(), _keys(positions=Positions())], "positions, which today's resources don't keep on PagedKeyStorage"),
    ([_latent(), _keys(verify_span=2)], "verify_span 2, and its entries sit on 'kv''s rows, whose settle takes a "
                                        "block of 1 back"),
    ([_latent(), _keys(reads={"index": Read(mask=Window(8), op=TopK(COUNT, heads=HEADS))})],
     r"reads\['index'\].mask must be Causal"),
    ([Array("q", nodes={"LLM"}, layers={0}, entry=KVEntry(heads=HEADS, head_dim=DIM), max_len=SLOTS,
            reads={"self": Read(mask=Selected("keys"), op=Attend(q_heads=HEADS))}), _keys()],
     r"reads\['self'\].mask must be"),
    ([_latent(reads={f"attn{layer}": Read(mask=Selected("keys"), op=LatentAttend(HEADS, scale=scale),
                                          layers=frozenset({layer})) for layer, scale in ((0, 0.125), (1, 0.5))}),
      _keys()], "at one scale"),
])
def test_a_key_array_is_one_topk_read_of_k_on_one_latent_s_pages(arrays, cause):
    _no_layout(cause, arrays)


# The calls


@pytest.mark.parametrize("chunks", [[13], [9, 1, 3]])
def test_the_handles_pick_as_the_reference_indexer(chunks):
    """Steps that each add their tokens' keys, then read: each row picks its top positions over the keys the steps
    before it and its own wrote."""
    torch.manual_seed(sum(chunks))
    seq, layer = sum(chunks), 1
    k, q, w = torch.randn(seq, DIM), torch.randn(seq, HEADS, DIM), torch.randn(seq, HEADS)
    table = [5, 2, 7, 0]
    pages = _Pages()
    dsa = _dsa(pages)
    got, start = [], 0
    for chunk in chunks:
        end = start + chunk
        _plan(dsa, pages, table, start, end)
        _, keys = _handles(dsa, pages, chunk)
        keys.add(layer, k=k[start:end])
        picks = keys.read(layer, q[start:end], weights=w[start:end])
        got += [_positions(row, table) for row in picks]
        start = end
    assert got == [_ref_picks(q[t], w[t], k, t) for t in range(seq)]
    assert not pages.aux[0].any(), "an add at one layer would write another layer's plane"


@pytest.mark.parametrize("length", [COUNT, COUNT + 1])
def test_selects_is_the_dsa_plan_s_answer(length):
    pages = _Pages()
    dsa = _dsa(pages)
    _plan(dsa, pages, [0, 1], length - 1, length, walk="decode")
    _, keys = _handles(dsa, pages, 1)
    assert selects(keys) == dsa.needs_selection() == (length > COUNT)


def test_a_selected_read_with_none_runs_the_dense_plan():
    mla = _StubMLA()
    pages = _Pages()
    dsa = _dsa(pages)
    _plan(dsa, pages, [0, 1], 5, 6, walk="decode")
    latent, _ = _handles(dsa, pages, 1, mla)
    latent.read(0, torch.randn(1, HEADS, RANK), q_pe=torch.randn(1, HEADS, ROPE), selected=None)
    assert mla.runs == 1, "a step that picks everything its rows reach attends through the dense plan"


def test_a_selected_read_attends_the_picks_through_the_resource_at_its_scale():
    torch.manual_seed(2)
    pages = _Pages()
    dsa = _dsa(pages)
    _plan(dsa, pages, [0, 1, 2], 0, 9)
    latent, keys = _handles(dsa, pages, 9)
    keys.add(0, k=torch.randn(9, DIM))
    picks = keys.read(0, torch.randn(9, HEADS, DIM), weights=torch.randn(9, HEADS))
    q, q_pe = torch.randn(9, HEADS, RANK), torch.randn(9, HEADS, ROPE)
    expected = dsa.attend(picks, q, q_pe, pages.layer_view(0), SCALE)
    assert torch.equal(latent.read(0, q, q_pe=q_pe, selected=picks), expected)


def test_a_topk_array_takes_no_prior():
    pages = _Pages()
    dsa = _dsa(pages)
    _plan(dsa, pages, [0], 0, 2)
    _, keys = _handles(dsa, pages, 2)
    with pytest.raises(ValueError, match="TopK read pools nothing"):
        pool_prior(keys, 0, torch.zeros(1, DIM))


def test_the_dsa_resource_can_capture():
    assert _dsa(_Pages()).can_capture(), "its plan fills a capture slot's buffers, which the graph reads"


def test_a_query_of_another_dtype_than_the_keys_is_refused_not_rounded():
    """Rounding an fp32 query to the keys' bf16 can turn a near-tie into a tie and move a pick, so every path scores the
    query in the keys' dtype and refuses another."""
    pages = _Pages()
    dsa = _dsa(pages)
    _plan(dsa, pages, [0, 1], 0, 6)
    _, keys = _handles(dsa, pages, 6)
    keys.add(0, k=torch.randn(6, DIM))
    with pytest.raises(ValueError, match="a torch.bfloat16 query, and the keys it scores are torch.float32"):
        keys.read(0, torch.randn(6, HEADS, DIM).bfloat16(), weights=torch.randn(6, HEADS))


@pytest.mark.parametrize("dtype, heads, fits", [
    (torch.bfloat16, 32, True), (torch.bfloat16, 16, True),
    (torch.float32, 32, False),  # the kernels score bf16: an fp32 query keeps the torch math
    (torch.bfloat16, 24, False),  # tl.arange spans the heads, a power of two
    (torch.bfloat16, 8, False),  # tl.dot takes 16+ rows
])
def test_the_score_kernels_take_bf16_queries_of_a_power_of_two_heads(dtype, heads, fits):
    from mstar.engine.resources.dsa import paged

    q = SimpleNamespace(is_cuda=True, dtype=dtype, shape=(4, heads, 128))
    assert paged._kernel_fits(q, SimpleNamespace(dtype=torch.bfloat16)) is fits


def test_the_debug_check_of_the_picks_reads_no_host_value_in_a_capture(monkeypatch):
    """Under MSTAR_KV_DEBUG_ASSERTS a read checks its picks are distinct on the host, which a capture can't sync for."""
    from mstar.engine.state import adapters

    pages = _Pages()
    dsa = _dsa(pages)
    _plan(dsa, pages, [0, 1, 2], 0, 9)
    latent, keys = _handles(dsa, pages, 9)
    keys.add(0, k=torch.randn(9, DIM))
    picks = keys.read(0, torch.randn(9, HEADS, DIM), weights=torch.randn(9, HEADS))
    checked = []
    monkeypatch.setattr(adapters, "_DEBUG_ASSERTS", True)
    monkeypatch.setattr(adapters._SelectedRead, "_check_distinct", lambda self, selected: checked.append(selected))
    q, q_pe = torch.randn(9, HEADS, RANK), torch.randn(9, HEADS, ROPE)
    latent.read(0, q, q_pe=q_pe, selected=picks)
    assert len(checked) == 1, "outside a capture the check runs"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    latent.read(1, q, q_pe=q_pe, selected=picks)
    assert len(checked) == 1, "a capture would sync on the check's host read"
