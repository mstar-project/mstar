"""The State Contract pieces Hy4-flash adds, through real handles on CPU: a latent read through a `Window`, which runs
the dense plan until a row reaches past the window and then attends each row's window from the pages; sinks on
`LatentAttend`, on the dense plan (from the kernel's log-sum-exp) and on the gathered one; a `Selected` read over a
prefill's rows, each with its own picks; and a grouped `TopK`, which pools complete runs of keys and picks whole runs
plus each row's own.

Expected values come from an explicit softmax over the stub pages, independent of the DSA resource's code.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from mstar.engine.resources.dsa.config import DSAConfig, DSAStep
from mstar.engine.resources.dsa.manager import DSAManager, index_topk_grouped
from mstar.engine.resources.kv.plan import SequenceView
from mstar.engine.resources.step import Segment, StepContext, SubmoduleStep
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


def _dsa(name: str, topk: int, ctx: int, rows: int) -> DSAManager:
    """A DSA resource planned for one request on pages 0.. computing ``rows`` tokens after ``ctx``."""
    dsa = DSAManager(DSAConfig(kv_cache=name, topk=topk), page_size=PAGE, device=torch.device("cpu"))
    views = [SequenceView("r0", "main", list(range(PAGES)), length=ctx + rows, to_compute=rows)]
    dsa.plan(DSAStep(), SimpleNamespace(plan_results={name: {"main": SimpleNamespace(views=views)}}))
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
    assert specs["swa_attn.window"].config == DSAConfig(kv_cache="swa_kv", topk=4)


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


def test_pooled_keys_keep_the_pool_s_dtype_and_no_picks_attend_nothing():
    """A pool wider than the keys keeps its width (a bf16 cache would round near ties into the wrong run), and a
    selection of no picks returns zeros rather than dividing by them."""
    from mstar.engine.resources.dsa.manager import IndexKeyStore

    store = IndexKeyStore()
    store.append("r", 0, torch.zeros(8, 2, dtype=torch.bfloat16), 0)
    pooled = store.pooled("r", 0, 4, lambda k, first: k.float().sum(1) + 1.001, 8)
    assert pooled.dtype == torch.float32 and pooled[0, 0].item() == pytest.approx(1.001)
    dsa = _dsa("sparse_kv", 8, 0, 2)
    out = dsa.attend(torch.zeros(2, 0, dtype=torch.int32), torch.randn(2, HEADS, RANK), torch.randn(2, HEADS, ROPE),
                     _Pages().pages[0], SCALE, sinks=torch.randn(HEADS))
    assert out.shape == (2, HEADS, RANK) and not out.any()


def test_a_grouped_topk_and_a_selected_read_over_a_prefill():
    """A prefill of 20 rows on a count of 8 in runs of 4: the key array pools each complete run once, every row
    picks its best complete run before its own plus its own run, and the latent read attends each row's picks."""
    count, group, rows = 8, 4, 20
    pages = _Pages()
    positions = list(range(rows))
    dsa = _dsa("sparse_kv", count, 0, rows)
    resources = {"sparse_kv": pages, "sparse_attn": _DenseMLA(pages.pages[0], positions), "index": dsa}
    latent, keys = _open(_sparse_arrays(count, group), resources, rows)
    assert selects(keys), "a row past the count selects"
    w_pool = torch.randn(DIM, DIM)
    pooled = []

    def pool(k, first):
        pooled.append(first.tolist())
        return k.sum(1) @ w_pool + first[:, None].float()

    k = torch.randn(rows, DIM)
    keys.add(0, k=k)
    q, weights = torch.randn(rows, HEADS, DIM), torch.rand(rows, HEADS)
    picks = keys.read(0, q, weights=weights, pool=pool)
    runs = k[:rows // group * group].view(-1, group, DIM).sum(1) @ w_pool + torch.arange(0, rows, group)[:, None]
    torch.testing.assert_close(picks, index_topk_grouped(q, weights, runs, torch.arange(rows), count, group))
    assert pooled == [[0, 4, 8, 12, 16]], "each complete run is pooled once, at its first position"
    q_lat, q_pe, sinks = torch.randn(rows, HEADS, RANK), torch.randn(rows, HEADS, ROPE), torch.randn(HEADS)
    got = latent.read(0, q_lat, q_pe=q_pe, selected=picks, sinks=sinks)
    reach = [[p for p in row.tolist() if p >= 0] for row in picks]
    torch.testing.assert_close(got, _attend(pages.pages[0], q_lat, q_pe, reach, sinks), rtol=1e-5, atol=1e-5)
