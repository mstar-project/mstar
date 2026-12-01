"""The State Contract pieces Hy4-flash adds, through real handles on CPU: a latent read through a `Window`, which runs
the dense plan until a row reaches past the window and then attends each row's window from the pages; sinks on
`LatentAttend`, on the dense plan (from the kernel's log-sum-exp) and on the gathered one; a `Selected` read over a
prefill's rows, each with its own picks; and a grouped `TopK`, whose keys and pooled keys the paged DSA resource keeps
on the latent pool's pages, pooling each run as its keys land, and picks whole runs plus each row's own.

Expected values come from an explicit softmax over the stub pages, independent of the DSA resource's code.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from mstar.engine.resources.dsa.config import DSAStep, PagedDSAConfig
from mstar.engine.resources.dsa.paged import PagedDSAManager, grouped_topk
from mstar.engine.resources.kv.plan import SequenceView
from mstar.engine.resources.step import BucketKey, Segment, StepContext, SubmoduleStep
from mstar.engine.state import (
    Array,
    ArrayStep,
    Causal,
    Entry,
    LatentAttend,
    LatentEntry,
    Read,
    Selected,
    TensorType,
    TopK,
    Window,
    selects,
)
from mstar.engine.state.adapters import StateSetup, _resolve, build_handle, build_specs

HEADS, RANK, ROPE, DIM, PAGE, PAGES, SCALE = 2, 8, 4, 8, 4, 8, 0.25


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
    torch.set_num_threads(1)


class _Pages:
    """One layer of MLA pages, (pages, page_size, rank + rope), that the test fills itself."""

    def __init__(self):
        self.pages = torch.randn(1, PAGES, PAGE, RANK + ROPE)

    def layer_view(self, i):
        return self.pages[i]

    def opens_label(self, rid, label):
        return True


class _DenseMLA:
    """Causal attention over the pages of one request on pages 0.., with its natural log-sum-exp, as FlashInfer's MLA
    plan runs it; ``rows`` are the step's query positions."""

    requires_kv_write = True

    def __init__(self, pages, positions):
        self.pages, self.positions, self.runs = pages, positions, 0

    def run(self, q, label=None, kv_cache_layer=None, q_pe=None, return_lse=False):
        self.runs += 1
        out, lse = _attend(self.pages, q, q_pe, [list(range(p + 1)) for p in self.positions], None, lse=True)
        return (out, lse) if return_lse else out


def _attend(pages, q, q_pe, reach, sinks, lse=False):
    """Each row's softmax over the positions it reaches, with the sinks' extra logits."""
    flat = pages.reshape(-1, RANK + ROPE)
    query = torch.cat([q, q_pe], -1)
    outs, lses = [], []
    for row, positions in enumerate(reach):
        keys = flat[positions]
        scores = torch.einsum("hd,kd->hk", query[row], keys) * SCALE
        lses.append(torch.logsumexp(scores, -1))
        if sinks is not None:
            scores = torch.cat([scores, sinks[:, None]], -1)
        p = scores.softmax(-1)[:, :len(positions)]
        outs.append(p @ keys[:, :RANK])
    out = torch.stack(outs)
    return (out, torch.stack(lses)) if lse else out


def _paged(name: str, topk: int, group: int = 1) -> PagedDSAManager:
    """A paged DSA resource over a pool of PAGES pages; with ``group`` above 1, one key layer of DIM."""
    config = PagedDSAConfig(kv_cache=name, topk=topk, group=group, num_layers=1 if group > 1 else 0,
                            key_dim=DIM if group > 1 else 0, key_dtype="float32" if group > 1 else None)
    return PagedDSAManager(config, page_size=PAGE, num_pages=PAGES, max_len=PAGES * PAGE,
                           device=torch.device("cpu"), dtype=torch.float32)


def _plan(dsa: PagedDSAManager, views: list[SequenceView], lease=None) -> None:
    dsa.plan(DSAStep(), SimpleNamespace(plan_results={dsa.config.kv_cache: {"main": SimpleNamespace(views=views)}},
                                        slot_lease=lease, is_preplan=False))


def _dsa(name: str, topk: int, ctx: int, rows: int, group: int = 1) -> PagedDSAManager:
    """A paged DSA resource planned for one request on pages 0.. computing ``rows`` tokens after ``ctx``."""
    dsa = _paged(name, topk, group)
    _plan(dsa, [SequenceView("r0", "main", list(range(PAGES)), length=ctx + rows, to_compute=rows)])
    return dsa


def _open(arrays, resources, rows):
    resolved = _resolve(arrays, StateSetup())
    handles = [build_handle(array, resources, resolved) for array in arrays]
    step = SubmoduleStep(segments=[Segment(1, "main", rows)], state={a.name: ArrayStep() for a in arrays})
    step.set_ctx(StepContext(request_ids=(1,), graph_walk="prefill", slot=0, capture=False))
    for h in handles:
        h.begin_step(step)
    return handles


def _window_array(size: int) -> Array:
    return Array("swa_kv", nodes={"LLM"}, layers=frozenset({0}), entry=LatentEntry(rank=RANK, rope_dim=ROPE),
                 max_len=PAGES * PAGE,
                 reads={"swa_attn": Read(mask=Window(size), op=LatentAttend(HEADS, scale=SCALE, sinks=True))})


def test_a_window_read_builds_its_own_dsa_resource_over_its_pool():
    specs = {spec.resource_key: spec for spec in build_specs([_window_array(4)])}
    assert specs["swa_attn.window"].config == PagedDSAConfig(kv_cache="swa_kv", topk=4)


def test_a_grouped_topk_keeps_its_keys_on_the_latent_pool_s_pages():
    specs = {spec.resource_key: spec for spec in build_specs(_sparse_arrays(8, 4))}
    assert specs["index"].config == PagedDSAConfig(kv_cache="sparse_kv", topk=8, group=4, num_layers=1, key_dim=DIM,
                                                   key_dtype="float32")


@pytest.mark.parametrize("ctx, rows, dense", [(0, 4, True), (2, 7, False), (11, 1, False)])
def test_a_window_read_attends_each_row_s_window_with_its_sinks(ctx, rows, dense):
    """Rows within the window take the dense plan with the sink from the log-sum-exp; a step with a row past it
    attends every row's window from the pages, the sink inside the softmax. Both equal an explicit softmax."""
    size = 4
    pages = _Pages()
    positions = list(range(ctx, ctx + rows))
    mla = _DenseMLA(pages.pages[0], positions)
    resources = {"swa_kv": pages, "swa_attn": mla, "swa_attn.window": _dsa("swa_kv", size, ctx, rows)}
    (h,) = _open([_window_array(size)], resources, rows)
    q, q_pe, sinks = torch.randn(rows, HEADS, RANK), torch.randn(rows, HEADS, ROPE), torch.randn(HEADS)
    got = h.read(0, q, q_pe=q_pe, sinks=sinks)
    reach = [list(range(max(0, p - size + 1), p + 1)) for p in positions]
    torch.testing.assert_close(got, _attend(pages.pages[0], q, q_pe, reach, sinks), rtol=1e-5, atol=1e-5)
    assert (mla.runs == 1) == dense, "the dense plan runs exactly while no row reaches past the window"


def test_a_read_must_pass_the_sinks_its_op_declares():
    pages = _Pages()
    resources = {"swa_kv": pages, "swa_attn": _DenseMLA(pages.pages[0], [0]),
                 "swa_attn.window": _dsa("swa_kv", 4, 0, 1)}
    (h,) = _open([_window_array(4)], resources, 1)
    with pytest.raises(ValueError, match="without sinks"):
        h.read(0, torch.randn(1, HEADS, RANK), q_pe=torch.randn(1, HEADS, ROPE))


def _sparse_arrays(count: int, group: int) -> list[Array]:
    latent = Array("sparse_kv", nodes={"LLM"}, layers=frozenset({0}), entry=LatentEntry(rank=RANK, rope_dim=ROPE),
                   max_len=PAGES * PAGE,
                   reads={"sparse_attn": Read(mask=Selected(of="index"),
                                              op=LatentAttend(HEADS, scale=SCALE, sinks=True))})
    keys = Array("index", nodes={"LLM"}, layers=frozenset({0}), max_len=PAGES * PAGE,
                 entry=Entry({"k": TensorType((DIM,), dtype=torch.float32)}),
                 reads={"topk": Read(mask=Causal(), op=TopK(count, heads=HEADS, group=group))})
    return [latent, keys]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlashInfer's MLA kernel needs a GPU")
@pytest.mark.parametrize("heads", [4, 8, 32, 64])
def test_sinks_from_the_mla_kernel_s_lse_equal_a_softmax_with_the_sink(heads):
    """The real kernel at Hy4-flash's latent shape (ckv 512, rope 64) and its heads per rank (TP8: 4 sparse, 8 SWA;
    TP1: 32, 64): the dense plan's natural log-sum-exp through `with_sinks` gives an explicit fp32 softmax with the
    sink column, the sinks set near each head's log-sum-exp so that a wrong base or scale shows."""
    from mstar.engine.resources.attn.flashinfer_mla import FlashInferMLAWrapper
    from mstar.engine.resources.attn.workspace import WorkspacePool
    from mstar.engine.state.adapters import with_sinks

    dev = torch.device("cuda", 0)
    latent, rope, page, n, rows, scale = 512, 64, 128, 300, 5, 256 ** -0.5
    pages = -(-n // page)
    cache = torch.randn(pages, page, latent + rope, device=dev, dtype=torch.bfloat16)
    q = torch.randn(rows, heads, latent, device=dev, dtype=torch.bfloat16)
    q_pe = torch.randn(rows, heads, rope, device=dev, dtype=torch.bfloat16)
    keys = cache.view(-1, latent + rope)[:n].float()
    scores = torch.einsum("thd,kd->thk", torch.cat([q, q_pe], -1).float(), keys) * scale
    # causal, the rows at the last positions
    after = torch.arange(n, device=dev)[None, None] > torch.arange(n - rows, n, device=dev)[:, None, None]
    scores = scores.masked_fill(after, float("-inf"))
    sinks = torch.logsumexp(scores, -1).mean(0) + torch.randn(heads, device=dev)
    p = torch.cat([scores, sinks.view(1, -1, 1).expand(rows, -1, 1)], -1).softmax(-1)[..., :-1]
    want = torch.einsum("thk,kd->thd", p, keys[:, :latent])

    wrapper = FlashInferMLAWrapper(WorkspacePool(dev, size_mb=128).get("main"), num_qo_heads=heads,
                                   kv_lora_rank=latent, qk_rope_head_dim=rope, page_size=page, sm_scale=scale,
                                   device=dev)
    assert not wrapper.fallback
    wrapper.plan(qo_indptr=torch.tensor([0, rows], dtype=torch.int32),
                 paged_kv_indptr=torch.tensor([0, pages], dtype=torch.int32),
                 paged_kv_indices=torch.arange(pages, dtype=torch.int32),
                 paged_kv_last_page_len=torch.tensor([n - (pages - 1) * page], dtype=torch.int32),
                 causal=True, dtype=torch.bfloat16)

    class _Plan:
        def run(self, q_nope, return_lse, q_pe):
            return wrapper.run(q_nope, q_pe, cache, return_lse=return_lse)

    got = with_sinks(_Plan(), q, sinks, q_pe=q_pe).float()
    torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)


def test_a_selection_of_no_picks_attends_nothing():
    """A selection of no picks returns zeros rather than dividing by them."""
    dsa = _dsa("sparse_kv", 8, 0, 2)
    out = dsa.attend(torch.zeros(2, 0, dtype=torch.int32), torch.randn(2, HEADS, RANK), torch.randn(2, HEADS, ROPE),
                     _Pages().pages[0], SCALE, sinks=torch.randn(HEADS))
    assert out.shape == (2, HEADS, RANK) and not out.any()


def _pool_with(w_pool):
    calls = []

    def pool(k, first):
        calls.append(first.tolist())
        return k.sum(1) @ w_pool + first[:, None].float()

    return pool, calls


def _runs(k: torch.Tensor, w_pool: torch.Tensor, group: int) -> torch.Tensor:
    """The complete runs of ``k`` pooled as ``_pool_with`` pools them."""
    n = k.shape[0] // group * group
    return k[:n].view(-1, group, DIM).sum(1) @ w_pool + torch.arange(0, n, group)[:, None]


def test_a_grouped_topk_and_a_selected_read_over_a_prefill():
    """A prefill of 20 rows on a count of 8 in runs of 4: the add pools each row's run, every row picks its best
    complete run before its own plus its own run, and the latent read attends each row's picks."""
    count, group, rows = 8, 4, 20
    pages = _Pages()
    positions = list(range(rows))
    dsa = _dsa("sparse_kv", count, 0, rows, group)
    resources = {"sparse_kv": pages, "sparse_attn": _DenseMLA(pages.pages[0], positions), "index": dsa}
    latent, keys = _open(_sparse_arrays(count, group), resources, rows)
    assert selects(keys), "a row past the count selects"
    w_pool = torch.randn(DIM, DIM)
    pool, calls = _pool_with(w_pool)
    k = torch.randn(rows, DIM)
    keys.add(0, k=k, pool=pool)
    assert calls == [[p - p % group for p in positions]], "one pool per add, of every row's run"
    q, weights = torch.randn(rows, HEADS, DIM), torch.rand(rows, HEADS)
    picks = keys.read(0, q, weights=weights)
    torch.testing.assert_close(picks, grouped_topk(q, weights, _runs(k, w_pool, group), torch.arange(rows), count,
                                                   group))
    q_lat, q_pe, sinks = torch.randn(rows, HEADS, RANK), torch.randn(rows, HEADS, ROPE), torch.randn(HEADS)
    got = latent.read(0, q_lat, q_pe=q_pe, selected=picks, sinks=sinks)
    reach = [[p for p in row.tolist() if p >= 0] for row in picks]
    torch.testing.assert_close(got, _attend(pages.pages[0], q_lat, q_pe, reach, sinks), rtol=1e-5, atol=1e-5)


def test_an_add_to_a_grouped_topk_passes_its_pool():
    pages = _Pages()
    resources = {"sparse_kv": pages, "sparse_attn": _DenseMLA(pages.pages[0], [0]),
                 "index": _dsa("sparse_kv", 8, 0, 1, 4)}
    _, keys = _open(_sparse_arrays(8, 4), resources, 1)
    with pytest.raises(ValueError, match="without pool"):
        keys.add(0, k=torch.randn(1, DIM))


def test_a_run_split_across_steps_and_requests_pools_once_complete_and_decode_rows_pick_as_prefill_rows_do():
    """Two requests on their own pages, out of order in the pool: a prefill that ends mid-run, then decode steps of
    one row each that complete it. Every complete run's pooled key equals the pool of its whole run, and a decode
    row's picks, from its own fixed-width table, equal what a prefill row at the same position picks."""
    count, group = 8, 4
    tables = {"a": [3, 1, 7], "b": [6, 2, 5]}
    w_pool = torch.randn(DIM, DIM)
    pool, _ = _pool_with(w_pool)
    dsa = _paged("sparse_kv", count, group)
    k = {rid: torch.randn(10, DIM) for rid in tables}
    q, w = torch.randn(1, HEADS, DIM), torch.rand(1, HEADS)
    lengths = {"a": 7, "b": 5}
    _plan(dsa, [SequenceView(rid, "main", tables[rid], length=n, to_compute=n) for rid, n in lengths.items()])
    dsa.store_keys(0, torch.cat([k["a"][:7], k["b"][:5]]), pool=pool)
    for step in range(3):
        views = [SequenceView(rid, "main", tables[rid], length=lengths[rid] + 1, to_compute=1) for rid in tables]
        _plan(dsa, views)
        assert dsa._plans["main"].per_row
        dsa.store_keys(0, torch.stack([k[rid][lengths[rid]] for rid in tables]), pool=pool)
        for rid in tables:
            lengths[rid] += 1
        got = dsa.select(0, q.expand(2, -1, -1), w.expand(2, -1))
        for row, rid in enumerate(tables):
            p = lengths[rid] - 1
            want = grouped_topk(q, w, _runs(k[rid][:p + 1], w_pool, group), torch.tensor([p]), count, group)
            assert sorted(got[row].tolist()) == sorted(want[0].tolist()), (step, rid)
    for rid in tables:
        n = lengths[rid] // group * group
        for run in range(n // group):
            page, slot = tables[rid][run * group // PAGE], (run * group) % PAGE
            torch.testing.assert_close(dsa.pooled[0, page, slot // group], _runs(k[rid][:n], w_pool, group)[run])


def test_a_leased_decode_gives_what_the_eager_one_gives():
    """The same decode step planned eagerly and under a graph lease (one more row, a padding row on the sink page, as a
    replay pads its bucket): the real rows' picks, windows and attention agree, a row within the count picks every
    position it reaches, and the padding row stays on the sink page."""
    count, group, size = 8, 4, 4
    tables = {"a": [3, 1, 7], "b": [6, 2]}
    lengths = {"a": 10, "b": 3}
    w_pool = torch.randn(DIM, DIM)
    pool, _ = _pool_with(w_pool)
    pages = _Pages()
    keys_dsa, window_dsa = _paged("sparse_kv", count, group), _paged("sparse_kv", size)
    k = {rid: torch.randn(10, DIM) for rid in tables}
    _plan(keys_dsa, [SequenceView(rid, "main", tables[rid], length=n - 1, to_compute=n - 1)
                     for rid, n in lengths.items()])
    keys_dsa.store_keys(0, torch.cat([k[rid][:n - 1] for rid, n in lengths.items()]), pool=pool)
    decode = [SequenceView(rid, "main", tables[rid], length=n, to_compute=1) for rid, n in lengths.items()]
    padded = decode + [SequenceView("pad", "main", [0], length=1, to_compute=1)]
    lease = SimpleNamespace(slot=0, bucket=BucketKey(graph_walk="decode", bs=3, num_tokens=3))
    q, w = torch.randn(3, HEADS, DIM), torch.rand(3, HEADS)
    q_lat, q_pe, sinks = torch.randn(3, HEADS, RANK), torch.randn(3, HEADS, ROPE), torch.randn(HEADS)
    got = {}
    for name, views, rows, how in (("eager", decode, 2, None), ("leased", padded, 3, lease)):
        for dsa in (keys_dsa, window_dsa):
            _plan(dsa, views, how)
        new = torch.stack([k[rid][n - 1] for rid, n in lengths.items()] + [torch.zeros(DIM)] * (rows - 2))
        keys_dsa.store_keys(0, new, pool=pool)
        picks = keys_dsa.select(0, q[:rows], w[:rows])
        window = window_dsa.window(size)
        got[name] = (picks, window, keys_dsa.attend(picks, q_lat[:rows], q_pe[:rows], pages.pages[0], SCALE,
                                                    sinks=sinks),
                     window_dsa.attend(window, q_lat[:rows], q_pe[:rows], pages.pages[0], SCALE, sinks=sinks))
        assert window_dsa.needs_selection("main") == (how is not None or max(lengths.values()) > size)
    for i in range(4):
        eager, leased = got["eager"][i], got["leased"][i][:2]
        if i < 2:
            for row in range(2):
                assert sorted(eager[row].tolist()) == sorted(leased[row].tolist()), (i, row)
        else:
            torch.testing.assert_close(leased, eager, rtol=1e-5, atol=1e-5)
    b = list(tables).index("b")
    assert sorted(p for p in got["leased"][0][b].tolist() if p >= 0) == list(range(lengths["b"]))
    assert keys_dsa._plans["main"].pages.view(3, -1)[2].unique().tolist() == [0], "the padding row's table"


def test_a_captured_plan_selects_always_over_static_buffers():
    """Under a graph lease the plan turns selection and window reads on for every row, whatever they reach, stages
    into the bucket's own buffers (the same tensors every replay), and scores every run the window can hold."""
    dsa = _paged("sparse_kv", 8, 4)
    lease = SimpleNamespace(slot=0, bucket=BucketKey(graph_walk="decode", bs=2, num_tokens=2))
    seen = []
    for length in (1, 3):
        _plan(dsa, [SequenceView(rid, "main", [1 + i], length=length, to_compute=1) for i, rid in enumerate("ab")],
              lease)
        plan = dsa._plans["main"]
        assert plan.needs_selection and plan.per_row and plan.max_runs == PAGES * PAGE // 4
        seen.append(plan.row_position.data_ptr())
        assert plan.row_position.tolist() == [length - 1] * 2
    assert seen[0] == seen[1], "a replay reads the buffers the capture recorded"
    _plan(dsa, [SequenceView("a", "main", [1], length=3, to_compute=1)])
    assert not dsa.needs_selection("main"), "an eager step within the count attends every position"


def test_the_plan_names_each_request_s_last_row():
    """`last_rows`, which the logits read when the MLA resource skipped a step's plan (`dense_reach`): each request's
    last row of the step in the plan's order, for a prefill of two requests (one continuing after a cached prefix)
    and for a decode step of a row each."""
    dsa = _paged("sparse_kv", 8, 4)
    _plan(dsa, [SequenceView("a", "main", [3, 1], length=7, to_compute=5),
                SequenceView("b", "main", [6, 2], length=6, to_compute=6)])
    last = dsa.last_rows()
    assert last.tolist() == [4, 10]
    assert dsa._plans["main"].row_position[last].tolist() == [6, 5]
    _plan(dsa, [SequenceView(rid, "main", [1 + i], length=3, to_compute=1) for i, rid in enumerate("ab")])
    assert dsa.last_rows().tolist() == [0, 1]


def test_a_pre_plan_stages_its_own_slot_and_waits_for_its_step():
    """A pre-plan of the next captured step stages into its lease's slot while the plans in use stay; that step's
    own plan takes the staged plans, and a dropped pre-plan stages nothing the step then reads."""
    dsa = _paged("sparse_kv", 8, 4)
    bucket = BucketKey(graph_walk="decode", bs=1, num_tokens=1)

    def plan(length, slot, pre):
        views = [SequenceView("a", "main", [1], length=length, to_compute=1)]
        return dsa.plan(DSAStep(), SimpleNamespace(plan_results={"sparse_kv": {"main": SimpleNamespace(views=views)}},
                                                   slot_lease=SimpleNamespace(slot=slot, bucket=bucket),
                                                   is_preplan=pre))

    plan(2, 0, False)
    in_flight = dsa._plans["main"]
    plan(3, 1, True)
    assert dsa._plans["main"] is in_flight and in_flight.row_position.tolist() == [1]
    staged = plan(3, 1, False)["main"]
    assert dsa._plans["main"] is staged and staged.row_position.tolist() == [2]
    assert staged.row_position.data_ptr() != in_flight.row_position.data_ptr(), "the slots' buffers are apart"
    plan(4, 0, True)
    dsa.clear_preplan()
    assert plan(5, 0, False)["main"].row_position.tolist() == [4]
