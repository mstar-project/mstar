"""A sliding window with a prompt sink (`AttentionConfig.prompt_sink`, Unlimited-OCR's R-SWA).

A query at q of a request with a P-token prompt sees {k <= q : k < P or k > q - W}. On
CPU: the config, the request's prompt length off its KV layout, the pool keeping every
token, the second pass's paged arrays against that mask by brute force, and both passes
run and merged on stub kernels. On a GPU: FlashInfer eager, captured, mixed and
graph-replayed steps (decode, prefill and mixed buckets captured on capture rows, as the
engine captures) against an fp32 reference, where a plain window of the same width differs.
"""

import importlib.util
import itertools
import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from mstar.engine.resources.attn.base import AttentionManager
from mstar.engine.resources.attn.config import (
    AttentionConfig,
    AttentionSpec,
    AttentionStep,
    AttnBackend,
    PromptSinkReqConfig,
)
from mstar.engine.resources.attn.prompt_sink import prompt_behind_window
from mstar.engine.resources.attn.wrappers import FlashInferPrefillWrapper
from mstar.engine.resources.base import EngineResourceInfo
from mstar.engine.resources.kv.config import KVSpec, PagedKVConfig
from mstar.engine.resources.kv.plan import (
    KVPlanOutput,
    KVPlanOutputs,
    SequenceView,
    build_paged_indptrs,
)
from mstar.engine.resources.spec import CombinedSplit, resolve_spec_dependencies
from mstar.engine.resources.step import BucketKey, SlotLease, StepContext

PAGE = 16
WINDOW = 8
HEADS, KV_HEADS, DIM = 4, 2, 128


def _layout_row(*span_lengths: int) -> list:
    """A label's KV layout as the wire carries it: ``[spans, growth, ...]``, a span's length first."""
    spans = [[n, n, "prefill", 0, None, None, True, "ids"] for n in span_lengths]
    return [spans, [["decode_loop", 1]], 0, None, 0, None]


def _pool(max_seq_len: int = 256, num_layers: int = 1, max_num_pages: int = 64) -> PagedKVConfig:
    return PagedKVConfig(num_layers=num_layers, num_qo_heads=HEADS, num_kv_heads=KV_HEADS, head_dim=DIM,
                         max_seq_len=max_seq_len, page_size=PAGE, max_num_pages=max_num_pages)


def _build(
    device: str, prompt_sink: bool = True, window: int = WINDOW, splits=(), kernel: str = "auto",
    max_num_pages: int = 64,
) -> AttentionManager:
    """A prompt-sink attention, or a plain window over a pool as long as it, which then
    keeps every token, so the window only masks (as `test_sliding_window_attention`'s)."""
    pool = _pool(max_seq_len=4096 if prompt_sink else window, max_num_pages=max_num_pages)
    kv = KVSpec(resource_key="kv", nodes={"LLM"}, config=pool)
    spec = AttentionSpec(resource_key="attn", nodes={"LLM"}, config=AttentionConfig(
        "kv", backend=AttnBackend.FLASHINFER, sliding_window=window, prompt_sink=prompt_sink, splits=splits,
        flashinfer_backend=kernel,
    ))
    resolve_spec_dependencies([kv, spec])
    return AttentionManager.build(spec, EngineResourceInfo(
        device=torch.device(device), dependencies={"kv": kv}, compute_dtype=torch.bfloat16,
    ))


# ---------------------------------------------------------------------------
# CPU
# ---------------------------------------------------------------------------


def test_a_prompt_sink_needs_a_window_over_every_layer():
    with pytest.raises(ValueError, match="needs one"):
        AttentionConfig("kv", prompt_sink=True)
    with pytest.raises(ValueError, match="every layer"):
        AttentionConfig("kv", sliding_window=WINDOW, prompt_sink=True, layers=(0,))
    assert AttentionConfig("kv", sliding_window=WINDOW, prompt_sink=True).prompt_sink


def test_the_request_brings_its_prompt_length_from_its_kv_layout():
    spec = AttentionSpec(resource_key="attn", nodes={"LLM"},
                         config=AttentionConfig("kv", sliding_window=WINDOW, prompt_sink=True))
    # a media prompt's text, image rows and text, written by one step
    layout = {"kv": {"main": _layout_row(5, 273, 9), "cfg": _layout_row(3)}, "other": {"main": _layout_row(99)}}
    config = spec.request_config({"kv_layout": layout})
    assert config == PromptSinkReqConfig(prompt_lens={"main": 287, "cfg": 3})
    config.validate(spec)
    with pytest.raises(ValueError, match="lays out nothing"):
        spec.request_config({"kv_layout": {"other": layout["other"]}})
    with pytest.raises(ValueError, match="lays out nothing"):
        spec.request_config({})
    plain = AttentionSpec(resource_key="attn", nodes={"LLM"}, config=AttentionConfig("kv", sliding_window=WINDOW))
    assert plain.request_config({"kv_layout": layout}) is None
    # a retained stream would compact its pages under the prompt the second pass reads
    retained = _layout_row(5)
    retained[3] = [64, 5]
    with pytest.raises(ValueError, match="retention"):
        spec.request_config({"kv_layout": {"kv": {"main": retained}}})
    # a scratch write runs several queries past the prompt in one row, which the prompt pass refuses,
    # whether the label declares it or one of its spans
    scratched = _layout_row(5)
    scratched[2] = 16
    with pytest.raises(ValueError, match="scratch"):
        spec.request_config({"kv_layout": {"kv": {"main": scratched}}})
    scratched = _layout_row(4)
    scratched[0][0][3] = 16
    with pytest.raises(ValueError, match="scratch"):
        spec.request_config({"kv_layout": {"kv": {"main": scratched}}})


def test_the_pool_keeps_every_token_for_a_prompt_sink():
    """A window alone lets the pool free the pages behind it; a prompt sink reads them."""
    sink_pool, window_pool = _pool(num_layers=2), _pool(num_layers=2)
    resolve_spec_dependencies([
        KVSpec(resource_key="kv", nodes={"LLM"}, config=sink_pool),
        AttentionSpec(resource_key="attn", nodes={"LLM"},
                      config=AttentionConfig("kv", sliding_window=WINDOW, prompt_sink=True)),
    ])
    resolve_spec_dependencies([
        KVSpec(resource_key="kv", nodes={"LLM"}, config=window_pool),
        AttentionSpec(resource_key="local", nodes={"LLM"},
                      config=AttentionConfig("kv", sliding_window=WINDOW, layers=(1,))),
        AttentionSpec(resource_key="full", nodes={"LLM"}, config=AttentionConfig("kv", layers=None)),
    ])
    assert len(sink_pool.groups) == 1 and sink_pool.groups[0].retention is None
    assert len(window_pool.groups) == 2
    # another attention keeping a window of a layer would free the prompt the sink reads there
    shared = _pool(num_layers=2)
    with pytest.raises(ValueError, match="would free"):
        resolve_spec_dependencies([
            KVSpec(resource_key="kv", nodes={"LLM"}, config=shared),
            AttentionSpec(resource_key="attn", nodes={"LLM"},
                          config=AttentionConfig("kv", sliding_window=WINDOW, prompt_sink=True)),
            AttentionSpec(resource_key="local", nodes={"LLM"},
                          config=AttentionConfig("kv", sliding_window=WINDOW, layers=(1,))),
        ])
    # a reply's K/V under the sink isn't what a prompt holding that reply computes: nothing is shared
    assert sink_pool.prefix_cache is False
    asked = _pool(num_layers=2)
    asked.apply_yaml_overrides(prefix_cache=True)
    with pytest.raises(ValueError, match="doesn't prefix cache"):
        resolve_spec_dependencies([
            KVSpec(resource_key="kv", nodes={"LLM"}, config=asked),
            AttentionSpec(resource_key="attn", nodes={"LLM"},
                          config=AttentionConfig("kv", sliding_window=WINDOW, prompt_sink=True)),
        ])


def _rsw_allowed(prompt: int, length: int, queries: int, window: int) -> np.ndarray:
    """R-SWA's mask for a row's last ``queries`` positions over its ``length`` keys."""
    q = np.arange(length - queries, length)[:, None]
    k = np.arange(length)[None, :]
    return (k <= q) & ((k < prompt) | (k > q - window))


def _second_pass_keys(behind) -> list[np.ndarray]:
    """Per query, in packed order, the keys the second pass reaches under FlashInfer's causal
    mask (a plan row's query i of n sees its first m keys up to m - n + i), checking that every
    plan row is one FlashInfer defines: no keys, or at least as many keys as queries."""
    qo, lens = np.diff(behind.qo_indptr.numpy()), behind.kv_lens.numpy()
    reached = []
    for n, m in zip(qo, lens, strict=True):
        assert m == 0 or m >= n, f"a row of {n} queries over {m} keys, which FlashInfer's causal mask doesn't define"
        reached += [np.arange(m)[np.arange(m) <= m - n + i] for i in range(n)]
    return reached


def _views(rows, pages_of):
    return [SequenceView(f"r{i}", "main", pages_of[i][: -(-length // PAGE)], length, queries)
            for i, (_, length, queries) in enumerate(rows)]


@pytest.mark.parametrize("fixed", [False, True])
def test_the_second_pass_is_exactly_the_prompt_behind_the_window(fixed):
    """Every row of one query, and every prompt row or chunk of one (its queries all within
    it), over prompts shorter and longer than the window, starting at 0, past it, and just
    inside, at and just past its edge (a chunk starting at W - 1 leaves a front of one
    query). With ``fixed`` the plan is padded to a captured wrapper's rows."""
    rng = np.random.default_rng(0)
    rows = []
    for prompt, extra in itertools.product((1, 5, WINDOW, 23, 40), (0, 1, 3, WINDOW, 37)):
        rows.append((prompt, prompt + extra, 1))
        for length in range(2, prompt + 1, 3):
            for queries in {2, 5, length}:
                if queries <= length:
                    rows.append((prompt, length, queries))
        for start, queries in itertools.product((WINDOW - 1, WINDOW, WINDOW + 1), (1, 2, 5)):
            if start + queries <= prompt:
                rows.append((prompt, start + queries, queries))
    rows.append((40, 40, 0))  # a row that reads its stream and adds nothing
    pages_of = [list(rng.permutation(64)[:8] + 1) for _ in rows]
    views = _views(rows, pages_of)
    indptrs = build_paged_indptrs(views, PAGE)
    behind = prompt_behind_window(indptrs, np.array([p for p, _, _ in rows]), WINDOW, PAGE,
                                  rows=2 * len(rows) if fixed else None)
    assert int(behind.qo_indptr[-1]) == int(indptrs.qo_indptr[-1])
    if fixed:
        assert len(behind.qo_indptr) == 2 * len(rows) + 1
    kv_indptr, last = behind.paged_kv_indptr.numpy(), behind.paged_kv_last_page_len.numpy()
    # each plan row reads the leading pages of the row its queries came from, as FlashInfer counts them
    owner = np.repeat(np.arange(len(rows)), [q for _, _, q in rows])
    plan_qo = behind.qo_indptr.numpy()
    for p, m in enumerate(behind.kv_lens.numpy()):
        pages = behind.paged_kv_indices.numpy()[kv_indptr[p]:kv_indptr[p + 1]].tolist()
        assert len(pages) == -(-int(m) // PAGE)
        if pages and plan_qo[p + 1] > plan_qo[p]:
            assert pages == pages_of[owner[plan_qo[p]]][: len(pages)]
            assert m == (len(pages) - 1) * PAGE + last[p]
    reached = iter(_second_pass_keys(behind))
    for r, (prompt, length, queries) in enumerate(rows):
        expected = _rsw_allowed(prompt, length, queries, WINDOW)
        for i, q in enumerate(range(length - queries, length)):
            window = np.zeros(length, dtype=bool)
            window[max(0, q - WINDOW + 1):q + 1] = True
            second = np.zeros(length, dtype=bool)
            second[next(reached)] = True
            assert not (window & second).any(), f"row {r} query {q}: a key counts in both passes"
            np.testing.assert_array_equal(window | second, expected[i],
                                          err_msg=f"row {r} (prompt {prompt}, length {length}): query {q}")


def test_a_row_of_several_queries_past_its_prompt_is_refused():
    # a rebuilt decode: 30 tokens past a 20-token prompt, recomputed in one row
    views = _views([(20, 50, 30)], [list(range(1, 5))])
    with pytest.raises(ValueError, match="past its prompt"):
        prompt_behind_window(build_paged_indptrs(views, PAGE), np.array([20]), WINDOW, PAGE)
    # a padding row (prompt -1) keeps no prompt and is planned empty, whatever it spans
    padded = prompt_behind_window(build_paged_indptrs(views, PAGE), np.array([-1]), WINDOW, PAGE)
    assert padded.kv_lens.tolist() == [0] and padded.paged_kv_indices.numel() == 0


def test_a_row_with_no_query_reads_nothing_of_another_row():
    """The KV plan gives a row with no pages a page's length; its second pass reads no key,
    and the next row still reads its own pages."""
    views = [SequenceView("r0", "main", [], 0, 0), SequenceView("r1", "main", [5, 6], 30, 1)]
    indptrs = build_paged_indptrs(views, PAGE)
    assert indptrs.kv_lens.tolist()[0] == PAGE
    behind = prompt_behind_window(indptrs, np.array([20, 20]), WINDOW, PAGE)
    assert behind.kv_lens.tolist() == [0, 20] and behind.paged_kv_indices.tolist() == [5, 6]


def _merge(o_a, lse_a, o_b, lse_b):
    """FlashInfer's `merge_state` on the CPU: two attentions over disjoint keys, each with its
    base-2 log-sum-exp, as one over both."""
    top = torch.maximum(lse_a, lse_b)
    w_a, w_b = torch.exp2(lse_a - top), torch.exp2(lse_b - top)
    return (o_a * w_a[..., None] + o_b * w_b[..., None]) / (w_a + w_b)[..., None], top + torch.log2(w_a + w_b)


@pytest.fixture
def fake_flashinfer():
    with patch.dict(os.environ, {"MSTAR_WORKSPACE_BUFFER_MB": "1"}), patch.dict("sys.modules", {
        "flashinfer": SimpleNamespace(
            BatchPrefillWithPagedKVCacheWrapper=MagicMock(side_effect=lambda *a, **kw: MagicMock()),
            BatchDecodeWithPagedKVCacheWrapper=MagicMock(side_effect=lambda *a, **kw: MagicMock()),
            merge_state=_merge,
        ),
    }):
        yield


def test_the_manager_keeps_each_requests_prompt_and_never_drops(fake_flashinfer):
    manager = _build("cpu")
    # a rebuild's prefill of the replies would see too little of its prompt
    assert manager.supports_drop is False and _build("cpu", prompt_sink=False).supports_drop
    with pytest.raises(ValueError, match="came without its length"):
        manager.ingest_request("r0", None)
    manager.ingest_capture_row("pad")
    manager.ingest_request("r0", PromptSinkReqConfig(prompt_lens={"main": 7}))
    assert manager._prompt_lens == {"r0": {"main": 7}}
    manager.remove_request("r0")
    assert manager._prompt_lens == {}
    # a prefix cached under a plain window is a different K/V stream
    assert manager.fingerprint() != _build("cpu", prompt_sink=False).fingerprint()


def test_both_passes_plan_and_a_missing_label_is_refused(fake_flashinfer):
    manager = _build("cpu")
    manager.ingest_request("r0", PromptSinkReqConfig(prompt_lens={"main": 20}))
    manager.ingest_request("r1", PromptSinkReqConfig(prompt_lens={"other": 5}))
    views = _views([(20, 30, 1)], [list(range(1, 5))])
    plan = KVPlanOutput(build_paged_indptrs(views, PAGE), views)
    manager.plan(AttentionStep(), StepContext(("r0",), "decode", 0, False,
                                              plan_results={"kv": KVPlanOutputs({"main": plan})}))
    window, second = manager._current_plan_states["main"], manager._current_prompt_states["main"]
    assert window is not second
    assert window.attn_wrapper.plan.call_args.kwargs["window_left"] == WINDOW - 1
    behind = second.attn_wrapper.plan.call_args.kwargs
    # the 20 prompt tokens, two pages; the decode at 29 sees none of the window's in this pass
    assert (behind["window_left"], behind["indptr"].tolist(), behind["seq_lens"].tolist()) == (-1, [0, 2], [20])
    views = [SequenceView("r1", "main", [1], 9, 1)]
    plan = KVPlanOutput(build_paged_indptrs(views, PAGE), views)
    with pytest.raises(ValueError, match="didn't lay out"):
        manager.plan(AttentionStep(), StepContext(("r1",), "decode", 0, False,
                                                  plan_results={"kv": KVPlanOutputs({"main": plan})}))


def test_only_a_capture_or_padding_row_runs_with_no_prompt(fake_flashinfer):
    """A real request that came in with no prompt length would see its window alone: refused.
    A capture's rows and a replay's padding keep none, and plan an empty prompt pass."""
    manager = _build("cpu")
    views = [SequenceView("r9", "main", [1, 2], 30, 1)]
    plan = KVPlanOutputs({"main": KVPlanOutput(build_paged_indptrs(views, PAGE), views)})
    with pytest.raises(ValueError, match="no prompt length"):
        manager.plan(AttentionStep(), StepContext(("r9",), "decode", 0, False, plan_results={"kv": plan}))
    padded = StepContext((), "decode", 0, False, plan_results={"kv": plan})
    padded.set_padded_rids(("r9",))
    for ctx in (StepContext(("r9",), "decode", 0, True, plan_results={"kv": plan}), padded):
        manager.plan(AttentionStep(), ctx)
        assert manager._current_prompt_states["main"].attn_wrapper.plan.call_args.kwargs["seq_lens"].tolist() == [0]


def test_a_row_of_no_query_beside_one_of_two_plans_the_prefill_kernel(fake_flashinfer):
    """Two queries over two rows is one a row on average, not in each: the decode kernel would
    give the chunk's second query nothing, so both passes plan the prefill kernel."""
    manager = _build("cpu")
    for rid in ("r0", "r1"):
        manager.ingest_request(rid, PromptSinkReqConfig(prompt_lens={"main": 20}))
    views = [SequenceView("r0", "main", [1, 2], 30, 0), SequenceView("r1", "main", [3, 4], 20, 2)]
    plan = KVPlanOutputs({"main": KVPlanOutput(build_paged_indptrs(views, PAGE), views)})
    manager.plan(AttentionStep(), StepContext(("r0", "r1"), "prefill", 0, False, plan_results={"kv": plan}))
    for states in (manager._current_plan_states, manager._current_prompt_states):
        assert isinstance(states["main"], FlashInferPrefillWrapper)


def test_a_step_runs_both_passes_and_returns_their_merge(fake_flashinfer):
    """On stub kernels: each pass runs on the step's queries and K/V with its log-sum-exp, and
    the output is the two merged, not the window's alone."""
    manager = _build("cpu")
    manager.ingest_request("r0", PromptSinkReqConfig(prompt_lens={"main": 20}))
    views = _views([(20, 30, 1)], [list(range(1, 5))])
    plan = KVPlanOutput(build_paged_indptrs(views, PAGE), views)
    manager.plan(AttentionStep(), StepContext(("r0",), "decode", 0, False,
                                              plan_results={"kv": KVPlanOutputs({"main": plan})}))
    window, prompt_pass = manager._current_plan_states["main"], manager._current_prompt_states["main"]
    gen = torch.Generator().manual_seed(0)
    parts = [(torch.randn(1, HEADS, DIM, generator=gen), torch.randn(1, HEADS, generator=gen)) for _ in range(2)]
    window.attn_wrapper.run.return_value, prompt_pass.attn_wrapper.run.return_value = parts
    q, layer = torch.randn(1, HEADS, DIM, generator=gen), torch.zeros(5, 2, PAGE, KV_HEADS, DIM)
    out = manager.run(q, "main", layer)
    for wrapper in (window, prompt_pass):
        (queries, kv), kwargs = wrapper.attn_wrapper.run.call_args
        assert torch.equal(queries, q.to(queries.dtype)) and kv is layer and kwargs["return_lse"]
    torch.testing.assert_close(out, _merge(*parts[0], *parts[1])[0])
    assert (out - parts[0][0]).abs().max() > 0.1


# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------

requires_flashinfer = pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("flashinfer") is None,
    reason="CUDA and FlashInfer are required",
)

# per request: (prompt, length after the step, queries); prompts shorter and longer than
# the window, decodes from inside the window to far past it
DECODES = [(30, 31, 1), (30, 60, 1), (5, 9, 1), (5, 47, 1), (60, 69, 1), (3, 4, 1)]
PROMPTS = [(30, 30, 30), (60, 41, 41), (5, 5, 5)]


class _Cache:
    """Random K/V of each request at its own noncontiguous pages."""

    def __init__(self, rows, max_len: int = 96):
        gen = torch.Generator(device="cuda").manual_seed(3)
        n = len(rows)
        self.q = torch.randn(n, max_len, HEADS, DIM, generator=gen, device="cuda", dtype=torch.bfloat16)
        self.k = torch.randn(n, max_len, KV_HEADS, DIM, generator=gen, device="cuda", dtype=torch.bfloat16)
        self.v = torch.randn(n, max_len, KV_HEADS, DIM, generator=gen, device="cuda", dtype=torch.bfloat16)
        per = -(-max_len // PAGE)
        order = torch.randperm(n * per, generator=torch.Generator().manual_seed(1)) + 1
        self.pages = order.view(n, per).tolist()
        self.layer = torch.zeros(n * per + 1, 2, PAGE, KV_HEADS, DIM, device="cuda", dtype=torch.bfloat16)
        positions = torch.arange(max_len, device="cuda")
        for r in range(n):
            page = order.view(n, per)[r].cuda()[positions // PAGE]
            self.layer[page, 0, positions % PAGE] = self.k[r]
            self.layer[page, 1, positions % PAGE] = self.v[r]

    def views(self, rows, rids, at=None):
        """``rows`` over the requests at ``at`` (the first ``len(rows)`` if None)."""
        at = range(len(rows)) if at is None else at
        return [SequenceView(rid, "main", self.pages[i][: -(-length // PAGE)], length, queries)
                for i, rid, (_, length, queries) in zip(at, rids, rows, strict=True)]

    def queries(self, rows, at=None):
        at = range(len(rows)) if at is None else at
        return torch.cat([self.q[i, length - n:length] for i, (_, length, n) in zip(at, rows, strict=True)])

    def reference(self, rows, window: int = WINDOW, at=None):
        """fp32 attention under R-SWA with ``window``; a window as long as the rows is causal."""
        out = []
        for i, (prompt, length, n) in zip(range(len(rows)) if at is None else at, rows, strict=True):
            q = self.q[i, length - n:length].float().transpose(0, 1)
            k = self.k[i, :length].float().repeat_interleave(HEADS // KV_HEADS, 1).transpose(0, 1)
            v = self.v[i, :length].float().repeat_interleave(HEADS // KV_HEADS, 1).transpose(0, 1)
            allowed = torch.from_numpy(_rsw_allowed(prompt, length, n, window)).cuda()
            scores = (q @ k.transpose(-1, -2)) * DIM ** -0.5
            out.append((scores.masked_fill(~allowed, -torch.inf).softmax(-1) @ v).transpose(0, 1))
        return torch.cat(out)


def _step(manager, cache, rows, rids, walk, lease=None, splits_walk=None, *, at=None, capture=False,
          padding=(), preplan=False):
    """Plans a step of ``rows``: a capture's (whose rows keep no prompt), or one whose ``padding``
    rows pad a replay, or a preplan of the next step on its own slot."""
    views = cache.views(rows, rids, at)
    plan = KVPlanOutput(build_paged_indptrs(views, PAGE), views)
    real = tuple(rid for rid in rids if rid not in padding)
    ctx = StepContext(real, splits_walk or walk, 0 if lease is None else lease.slot, capture, slot_lease=lease,
                      is_preplan=preplan, plan_results={"kv": KVPlanOutputs({"main": plan})})
    if padding:
        ctx.set_padded_rids(tuple(rids))
    manager.plan(AttentionStep(), ctx)


def _open(manager, rows, rids):
    for rid, (prompt, _, _) in zip(rids, rows, strict=True):
        manager.ingest_request(rid, PromptSinkReqConfig(prompt_lens={"main": prompt}))


@requires_flashinfer
@pytest.mark.parametrize("captured", [False, True])
@pytest.mark.parametrize("rows", [DECODES, PROMPTS], ids=["decode", "prompt"])
def test_flashinfer_matches_the_reference_where_a_plain_window_does_not(rows, captured):
    with patch.dict(os.environ, {"MSTAR_WORKSPACE_BUFFER_MB": "32"}):
        sink, plain = _build("cuda"), _build("cuda", prompt_sink=False)
    cache = _Cache(rows)
    rids = [f"r{i}" for i in range(len(rows))]
    _open(sink, rows, rids)
    tokens = sum(n for _, _, n in rows)
    walk = "decode" if tokens == len(rows) else "prefill"
    lease = SlotLease(0, BucketKey(walk, len(rows), tokens)) if captured else None
    for manager in (sink, plain):
        _step(manager, cache, rows, rids, walk, lease)
    q = cache.queries(rows)
    torch.testing.assert_close(sink.run(q, "main", cache.layer).float(), cache.reference(rows), atol=0.015, rtol=0.015)
    # a plain window loses the prompt behind it, so this test can fail
    assert (plain.run(q, "main", cache.layer).float() - cache.reference(rows)).abs().max() > 0.1
    if walk == "prefill":
        # a prompt's queries are all within it: R-SWA is causal attention there
        torch.testing.assert_close(cache.reference(rows), cache.reference(rows, window=1 << 20))


@requires_flashinfer
def test_a_mixed_step_runs_both_passes_on_both_halves():
    """Decode rows first, then prompt rows (each planned as two in the second pass), on the
    split wrapper (`FlashInferMixedWrapper`). The edges: a decode row with no prompt behind
    its window (an empty second-pass decode row), and a first prompt row starting at W - 1,
    whose one-query front joins the decode run of the second pass with no pages."""
    rows = [(30, 60, 1), (5, 47, 1), (60, 69, 1), (3, 4, 1), (60, 30, 23), (60, 41, 41), (60, 30, 25)]
    split = CombinedSplit("mixed", prefill_walks=("prefill_text",))
    with patch.dict(os.environ, {"MSTAR_WORKSPACE_BUFFER_MB": "32"}):
        manager = _build("cuda", splits=(split,))
    cache = _Cache(rows)
    rids = [f"r{i}" for i in range(len(rows))]
    _open(manager, rows, rids)
    tokens = sum(n for _, _, n in rows)
    lease = SlotLease(0, BucketKey("mixed", len(rows), tokens + 4))
    _step(manager, cache, rows, rids, "mixed", lease)
    q = torch.zeros(tokens + 4, HEADS, DIM, device="cuda", dtype=torch.bfloat16)
    q[:tokens] = cache.queries(rows)
    out = manager.run(q, "main", cache.layer)[:tokens]
    torch.testing.assert_close(out.float(), cache.reference(rows), atol=0.015, rtol=0.015)


@requires_flashinfer
@pytest.mark.parametrize("kernel", ["fa2", "auto"])
@pytest.mark.parametrize("captured", [False, True])
def test_long_prompt_chunks_beside_a_decode_in_one_plan(kernel, captured):
    """A 2048-query chunk starting 64 tokens into its prompt, a whole 1536-token prompt, a row
    that adds nothing and a decode row, in one prefill plan, under a 128-token window. Planned
    as one causal row of 2048 queries over 1984 keys, the chunk's second pass is wrong on FA2
    (FlashInfer 0.7.2, by 3.4 on H200); split, every row has as many keys as queries or none."""
    window = 128
    rows = [(2112, 2112, 2048), (1536, 1536, 1536), (40, 40, 0), (30, 400, 1)]
    with patch.dict(os.environ, {"MSTAR_WORKSPACE_BUFFER_MB": "256"}):
        manager = _build("cuda", window=window, kernel=kernel, max_num_pages=1024)
    cache = _Cache(rows, max_len=2112)
    rids = [f"r{i}" for i in range(len(rows))]
    _open(manager, rows, rids)
    tokens = sum(n for _, _, n in rows)
    lease = SlotLease(0, BucketKey("prefill", len(rows), tokens)) if captured else None
    _step(manager, cache, rows, rids, "prefill", lease)
    out = manager.run(cache.queries(rows), "main", cache.layer)
    torch.testing.assert_close(out.float(), cache.reference(rows, window=window), atol=0.015, rtol=0.015)


def _capture(manager, q, layer):
    """``manager.run`` captured in a CUDA graph, warmed up on a side stream first."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            manager.run(q, "main", layer)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = manager.run(q, "main", layer)
    return graph, out


@requires_flashinfer
@pytest.mark.parametrize("walk", ["prefill", "mixed"])
def test_a_bucket_captured_on_capture_rows_replays_real_rows(walk):
    """The engine captures a bucket on capture rows, which keep no prompt (-1), so the second
    pass is planned empty at capture. Replanned on real rows, the replay matches the reference:
    decode rows, chunks the second pass splits (starting at W - 1, and 3 in) and ones it doesn't
    (starting at W and past it), and a padding row; then again with no row split."""
    replays = [
        [(30, 60, 1), (5, 47, 1), (60, 22, 15), (60, 23, 20), (60, 50, 20)],
        [(30, 61, 1), (5, 48, 1), (60, 37, 15), (60, 28, 20), (60, 60, 20)],
    ]
    pad = (-1, 0, 0)  # a padding row: no prompt, no query
    splits = (CombinedSplit("mixed", prefill_walks=("prefill_text",)),) if walk == "mixed" else ()
    with patch.dict(os.environ, {"MSTAR_WORKSPACE_BUFFER_MB": "32"}):
        manager = _build("cuda", splits=splits)
    cache = _Cache(replays[0] + [pad])
    rids = [f"r{i}" for i in range(len(replays[0]))] + ["pad"]
    _open(manager, replays[0], rids[:-1])
    tokens = sum(n for _, _, n in replays[0])
    # the mixed wrapper pads the bucket's tokens past the rows' with a row of its own
    lease = SlotLease(0, BucketKey(walk, len(rids), tokens + (4 if walk == "mixed" else 0)))
    capture = [(-1, n, n) for _, _, n in replays[0] + [pad]]
    _step(manager, cache, capture, [f"capture{i}" for i in range(len(capture))], walk, lease, capture=True)
    q = torch.zeros(lease.bucket.num_tokens, HEADS, DIM, device="cuda", dtype=torch.bfloat16)
    graph, out = _capture(manager, q, cache.layer)
    for rows in replays:
        _step(manager, cache, rows + [pad], rids, walk, lease, padding={"pad"})
        q[:tokens].copy_(cache.queries(rows))
        graph.replay()
        torch.testing.assert_close(out[:tokens].float(), cache.reference(rows), atol=0.015, rtol=0.015)


@requires_flashinfer
def test_a_captured_decode_replays_past_the_window_after_replanning():
    rows = [(30, 31, 1), (5, 6, 1)]
    with patch.dict(os.environ, {"MSTAR_WORKSPACE_BUFFER_MB": "32"}):
        manager = _build("cuda")
    cache = _Cache(rows)
    rids = ["r0", "r1"]
    _open(manager, rows, rids)
    lease = SlotLease(0, BucketKey("decode", 2, 2))
    # captured on capture rows, which keep no prompt, as the engine captures
    _step(manager, cache, rows, ["capture0", "capture1"], "decode", lease, capture=True)
    q = cache.queries(rows)
    graph, out = _capture(manager, q, cache.layer)
    for extra in (0, 5, WINDOW, 40, 60):
        rows = [(30, 31 + extra, 1), (5, 6 + extra, 1)]
        _step(manager, cache, rows, rids, "decode", lease)
        q.copy_(cache.queries(rows))
        graph.replay()
        torch.testing.assert_close(out.float(), cache.reference(rows), atol=0.015, rtol=0.015)


@requires_flashinfer
def test_a_preplan_runs_once_promoted_and_a_cleared_one_never():
    """Two slots, as the engine double-buffers: the next step, of other requests with other
    prompts, preplanned on slot 1 while slot 0's runs. The step in flight reads its own two
    passes, eagerly and replayed, until the preplan is promoted, and the promoted step its own;
    a preplan cleared in its place leaves the live plan, and the step after is planned afresh."""
    steps = [[(30, 40, 1), (5, 47, 1)], [(12, 41, 1), (20, 70, 1)], [(3, 50, 1), (40, 60, 1)]]
    at = [(0, 1), (2, 3), (4, 5)]
    rids = [("a0", "a1"), ("b0", "b1"), ("c0", "c1")]
    with patch.dict(os.environ, {"MSTAR_WORKSPACE_BUFFER_MB": "32"}):
        manager = _build("cuda")
    cache = _Cache([row for rows in steps for row in rows])
    for rows, ids in zip(steps, rids, strict=True):
        _open(manager, rows, ids)
    leases = [SlotLease(slot, BucketKey("decode", 2, 2)) for slot in (0, 1)]
    graphs = []
    for lease in leases:
        _step(manager, cache, steps[0], ["capture0", "capture1"], "decode", lease, capture=True)
        q = torch.zeros(2, HEADS, DIM, device="cuda", dtype=torch.bfloat16)
        graphs.append((q, *_capture(manager, q, cache.layer)))

    def runs(slot, i):
        """Step ``i`` as the live plan runs it eagerly, and as ``slot``'s graph replays it."""
        expected = cache.reference(steps[i], at=at[i])
        q, graph, out = graphs[slot]
        q.copy_(cache.queries(steps[i], at[i]))
        eager = manager.run(q.clone(), "main", cache.layer)
        torch.testing.assert_close(eager.float(), expected, atol=0.015, rtol=0.015)
        graph.replay()
        torch.testing.assert_close(out.float(), expected, atol=0.015, rtol=0.015)

    _step(manager, cache, steps[0], rids[0], "decode", leases[0], at=at[0])
    _step(manager, cache, steps[1], rids[1], "decode", leases[1], at=at[1], preplan=True)
    runs(0, 0)
    _step(manager, cache, steps[1], rids[1], "decode", leases[1], at=at[1])
    runs(1, 1)
    _step(manager, cache, steps[2], rids[2], "decode", leases[0], at=at[2], preplan=True)
    manager.clear_preplan()
    runs(1, 1)
    _step(manager, cache, steps[2], rids[2], "decode", leases[0], at=at[2])
    runs(0, 2)
