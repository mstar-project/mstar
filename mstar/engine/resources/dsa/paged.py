"""Sparse attention whose keys live on the MLA cache's pages: a grouped `TopK`'s index keys and the pooled key of each
run of them, and a latent `Window`'s reach, for steps a CUDA graph can capture.

The resource keeps, for each of its key layers, one key per token slot of the latent pool it names, and one pooled key
per run of ``group`` slots, at the same pages the pool's plan gives each request. An add writes the step's keys at
their rows' slots and pools each row's run from the keys stored for it, so a run's pooled key is final once its last
key lands; a read only scores runs that are complete. Selection and attention run on device tensors the plan stages:
each row's page table, the slot its request starts at and its position. A step of one row per request (a decode)
stages a fixed-width table per row; under a graph lease into buffers kept per (bucket, slot, label), with selection
and window reads on for every row, so a capture records one path for every replay.

On the GPU, Triton kernels address the pages from those tables themselves: the attention over picks or a window
(`sparse_mla_paged`) on every step, and on a decode the keys' store and the selection (`paged_triton`). The torch
code serves the rest, and is what the kernels are tested against.
"""

import itertools
from dataclasses import dataclass

import numpy as np
import torch

from mstar.engine.resources.base import CGSlotKey, EngineResourceInfo, Resource
from mstar.engine.resources.dsa.config import DSAStep, PagedDSAConfig, PagedDSASpec
from mstar.engine.resources.kv.plan import SINK_PAGE, KVPlanOutputs
from mstar.engine.resources.step import StepContext
from mstar.utils.h2d import PinnedStager, to_device_nonblocking

try:
    from mstar.engine.resources.dsa import paged_triton
    from mstar.engine.resources.dsa.sparse_mla import (
        sparse_mla_paged,
        tile_rows,
        window_mla_tiles,
        window_tile_bounds,
        window_tiles,
    )
except ImportError:  # pragma: no cover -- no Triton: the torch gather serves every device
    paged_triton = sparse_mla_paged = tile_rows = window_mla_tiles = window_tile_bounds = window_tiles = None

_MAIN = "main"
# fp32 bytes one chunk of `attend` may gather, (rows, picks, rank + rope), and one chunk of a prefill's scores
_CHUNK_BYTES = 1 << 30


def grouped_topk(
    q: torch.Tensor, weights: torch.Tensor, run_keys: torch.Tensor, positions: torch.Tensor, count: int, group: int,
) -> torch.Tensor:
    """`TopK` with ``group``: each row's ``count // group - 1`` best complete runs before its own, ties to the earlier
    run, and its own run up to its position, as positions ``(T, count)`` int32 with the -1s after them. ``run_keys``
    is ``(R, D)``, runs shared by every row (one request), or ``(T, R, D)``, each row's own; a row scores run j by
    ``sum_h weights[t, h] * relu(q[t, h] . key_j)`` in fp32 and sees runs ``j < positions[t] // group``."""
    budget = count // group - 1
    with torch.autocast(q.device.type, enabled=False):
        spec = "thd,rd->thr" if run_keys.dim() == 2 else "thd,trd->thr"
        dots = torch.einsum(spec, q.float(), run_keys.float()).relu()
        scores = torch.einsum("th,thr->tr", weights.float(), dots)
    own = positions // group
    runs = scores.shape[1]
    run_ids = torch.arange(runs, device=q.device)
    scores = scores.masked_fill(run_ids.unsqueeze(0) >= own.unsqueeze(1), float("-inf"))
    k_eff = min(budget, runs)
    picked = scores.sort(dim=1, descending=True, stable=True).indices[:, :k_eff]
    # a row with fewer complete runs than the budget keeps all of them; the -inf rest sort last
    picked = picked.masked_fill(torch.arange(k_eff, device=q.device).unsqueeze(0) >= own.unsqueeze(1), -1)
    offsets = torch.arange(group, device=q.device)
    picked_pos = torch.where(picked.unsqueeze(-1) >= 0, picked.unsqueeze(-1) * group + offsets, -1).flatten(1)
    own_pos = own.unsqueeze(1) * group + offsets
    own_pos = own_pos.masked_fill(own_pos > positions.unsqueeze(1), -1)
    selection = torch.full((q.shape[0], count), -1, dtype=torch.int64, device=q.device)
    selection[:, :picked_pos.shape[1]] = picked_pos
    selection[:, count - group:] = own_pos
    order = (selection < 0).to(torch.int8).argsort(dim=1, stable=True)
    return selection.gather(1, order).to(torch.int32)


def window_positions(positions: torch.Tensor, size: int) -> torch.Tensor:
    """A `Window` of ``size`` as picks: each row's positions ``p - size + 1 .. p``, ``(T, size)`` int32, -1 before
    position 0."""
    picks = positions.unsqueeze(1) - size + 1 + torch.arange(size, device=positions.device)
    return picks.masked_fill(picks < 0, -1).to(torch.int32)


def sparse_latent_attention(
    query: torch.Tensor, picked: torch.Tensor, live: torch.Tensor, rank: int, sm_scale: float,
    sinks: torch.Tensor | None,
) -> torch.Tensor:
    """Absorbed MLA of ``query (T, H, rank + rope)`` over each row's ``picked (T, K, rank + rope)`` latents where
    ``live (T, K)``, in fp32, with a value-less ``sinks (H,)`` logit per head when given."""
    with torch.autocast(query.device.type, enabled=False):
        scores = torch.einsum("thd,tkd->thk", query.float(), picked.float()) * sm_scale
        scores = scores.masked_fill(~live[:, None, :], float("-inf"))
        if sinks is not None:
            sink = sinks.float().view(1, -1, 1).expand(scores.shape[0], -1, 1)
            attn = torch.cat([scores, sink], dim=-1).softmax(dim=-1)[..., :-1]
        else:
            attn = scores.softmax(dim=-1)
        return torch.einsum("thk,tkd->thd", attn, picked[..., :rank].float())


@dataclass
class _Span:
    """One request's rows of a step: ``q_len`` rows from row ``q_start``, the first at position ``ctx_start``;
    ``pages`` its pages in the latent pool, its first token ``page_start`` slots into the first."""

    q_start: int
    q_len: int
    ctx_start: int
    pages: list[int]
    page_start: int


@dataclass
class _Plan:
    """A label's rows this step, on the device: row r's page table starts at ``row_page_offset[r]`` in ``pages``, its
    request's first token sits ``row_start[r]`` slots into it, and the row sits at position ``row_position[r]``.
    ``per_row``: every request has one row and each row a table of ``width`` pages (a decode); under a lease the
    tensors are views of the bucket's buffers and run to its rows."""

    spans: list[_Span]
    needs_selection: bool
    per_row: bool
    captured: bool
    pages: torch.Tensor | None = None
    row_page_offset: torch.Tensor | None = None
    row_start: torch.Tensor | None = None
    row_position: torch.Tensor | None = None
    # the most complete runs a row of the step reaches, the width a read scores (static under a lease)
    max_runs: int = 0
    # a prefill's tiles for the window reads (`window_mla_tiles`: first rows, row counts, rows a tile) and each
    # request's last row, staged with the tables
    window_tiles: tuple[torch.Tensor, torch.Tensor, int] | None = None
    last_rows: torch.Tensor | None = None


class PagedDSAManager(Resource):
    """`PagedDSASpec`: a grouped TopK's keys and pooled keys on the pages of the latent pool ``config.kv_cache``, or,
    with no key layers, a latent Window's reach over that pool."""

    # a captured step selects (and a window cuts) always, so the latent reads it serves attend through it, and the
    # MLA resource's plan has no captured reader
    selects_when_captured = True

    @classmethod
    def build(cls, spec: PagedDSASpec, info: EngineResourceInfo):
        kv = info.dependency(spec.config.kv_cache).config
        if spec.config.num_layers:
            # keys sit on the pool's pages by page id: a pool whose arena pages differ from its pages (groups), or
            # that moves a request's pages (host offload), would leave them behind
            if len(kv.groups) > 1 or kv.num_units != kv.max_num_pages:
                raise ValueError(f"PagedDSA keys over {spec.config.kv_cache!r}: a pool of {len(kv.groups)} page groups")
            if kv.cpu_offload_pages:
                raise ValueError(f"PagedDSA keys over {spec.config.kv_cache!r}: cpu_offload_pages moves a request's "
                                 "pages, and the keys on them stay behind")
        # an entry of dtype None holds the nodes' compute dtype, whatever the cache's (`resolve_dtype`)
        return cls(spec.config, page_size=kv.tokens_per_page, num_pages=kv.max_num_pages, max_len=kv.max_seq_len,
                   device=info.device, dtype=info.resolve_dtype(None, spec.resource_key))

    def __init__(self, config: PagedDSAConfig, page_size: int, num_pages: int, max_len: int, device: torch.device,
                 dtype: torch.dtype = torch.bfloat16):
        group = config.group
        if config.num_layers and (page_size % group or config.topk % group):
            raise ValueError(f"PagedDSA over {config.kv_cache!r}: pages of {page_size} slots and a count of "
                             f"{config.topk} must hold whole runs of {group}")
        self.config, self.page_size, self.num_pages, self.max_len = config, page_size, num_pages, max_len
        self._device = torch.device(device)
        # each row's table under a per-row layout: every page a request of max_len can hold, plus a start offset's
        self.width = -(-max_len // page_size) + 1
        key_dtype = getattr(torch, config.key_dtype) if config.key_dtype else dtype
        if config.num_layers:
            self.keys = torch.zeros(config.num_layers, num_pages, page_size, config.key_dim, dtype=key_dtype,
                                    device=self._device)
            self.pooled = torch.zeros(config.num_layers, num_pages, page_size // group, config.key_dim,
                                      dtype=key_dtype, device=self._device)
        else:
            self.keys = self.pooled = None
        self._plans: dict[str, _Plan] = {}
        # a pre-plan's plans, until its step plans (or the engine drops them)
        self._preplans: dict[str, _Plan] | None = None
        self._static: dict[CGSlotKey, torch.Tensor] = {}
        self._stager = PinnedStager(torch.long, numel=4096)

    def depends_on(self) -> set[str]:
        return {self.config.kv_cache}

    # -- plan -----------------------------------------------------------------------------------------------------

    @property
    def supports_preplan(self) -> bool:
        """A pre-plan stages the next captured step's tables into its own lease's buffers, which the replay in
        flight doesn't read, and keeps its plans apart until that step plans."""
        return True

    def clear_preplan(self) -> None:
        self._preplans = None

    def plan(self, step: DSAStep, ctx: StepContext) -> dict[str, _Plan]:
        """Each label's rows, as the latent pool's plan placed them, staged on the device."""
        del step
        if self._preplans is not None and not ctx.is_preplan:
            # staged a step early, against this step's pool plan
            self._plans, self._preplans = self._preplans, None
            return self._plans
        plan_outputs: KVPlanOutputs = ctx.plan_results.get(self.config.kv_cache)
        assert plan_outputs is not None, f"PagedDSA expected a plan result from {self.config.kv_cache}"
        lease = ctx.slot_lease
        captured = lease is not None and lease.bucket is not None
        if ctx.is_preplan and (not captured or self._preplans is not None):
            raise RuntimeError(f"PagedDSA over {self.config.kv_cache!r}: a pre-plan "
                               + ("of an uncaptured step" if not captured else "while another is pending"))
        plans: dict[str, _Plan] = {}
        if ctx.is_preplan:
            self._preplans = plans
        else:
            self._plans = plans
        for label, kv_out in plan_outputs.items():
            key = CGSlotKey(bucket=lease.bucket, slot=lease.slot, label=label) if captured else None
            # a decode from a plan built from columns, every row holding its pages, skips the views; any other step
            # reads them
            cols = getattr(kv_out, "columns", None)
            if (cols is not None and cols.all_have_pages and len(cols.kv_lens)
                    and np.all(np.diff(cols.qo_indptr) == 1)):
                plans[label] = self._plan_decode(cols, captured, key)
                continue
            spans, q_start = [], 0
            for view in kv_out.views:
                spans.append(_Span(q_start=q_start, q_len=view.to_compute, ctx_start=view.length - view.to_compute,
                                   pages=list(view.page_idxs), page_start=view.start))
                q_start += view.to_compute
            reach = max((s.ctx_start + s.q_len for s in spans), default=0)
            plan = _Plan(
                spans=spans,
                # a capture records one path for every replay, so a captured step selects (and a window cuts) always
                needs_selection=captured or reach > self.config.topk,
                per_row=all(s.q_len == 1 for s in spans),
                captured=captured,
            )
            if self.config.num_layers and any(s.page_start % self.config.group for s in spans):
                raise RuntimeError(f"PagedDSA over {self.config.kv_cache!r}: a request starts mid-run of "
                                   f"{self.config.group} in its first page")
            if captured and not plan.per_row:
                # the prefill layout's per-request loops and reach would be baked into the graph
                raise RuntimeError(f"PagedDSA over {self.config.kv_cache!r}: a captured step of more than one row "
                                   "per request")
            plan.max_runs = (self.max_len if captured else reach) // self.config.group if self.config.num_layers else 0
            self._stage(plan, key)
            plans[label] = plan
        return plans

    def _plan_decode(self, cols, captured: bool, key: CGSlotKey | None) -> _Plan:
        """A decode's plan straight from the pool plan's host columns (`PlanColumns`), with no views or lists: row
        r's page table is its stretch of the flat ``indices`` from ``kv_indptr[r]``, its request's first token at slot
        0 of the first page, and its position its length less one. Under a lease the tables sit in a buffer sized for
        a full-width table per row, so every replay of the bucket reads one layout."""
        n = len(cols.kv_lens)
        reach = int(cols.kv_lens.max())
        plan = _Plan(spans=[], needs_selection=captured or reach > self.config.topk, per_row=True, captured=captured)
        plan.max_runs = (self.max_len if captured else reach) // self.config.group if self.config.num_layers else 0
        pages = cols.indices
        width = n * self.width if captured else len(pages)
        host = np.zeros(width + 3 * n, dtype=np.int64)
        host[:len(pages)] = pages
        host[width:width + n] = cols.kv_indptr[:-1]
        host[width + 2 * n:] = cols.kv_lens - 1
        self._put(plan, host, width, n, key)
        return plan

    def _stage(self, plan: _Plan, key: CGSlotKey | None) -> None:
        """Every layer of the step reads the same tables, so they go to the device once, here."""
        spans = plan.spans
        q_lens = np.fromiter((s.q_len for s in spans), np.int64, len(spans))
        rows = int(q_lens.sum())
        if plan.per_row:
            width = self.width
            pages = []
            for s in spans:
                table = s.pages or [SINK_PAGE]
                pages.extend(table[:width] + [table[-1]] * (width - min(width, len(table))))
            pages = np.asarray(pages, dtype=np.int64)
            offsets = np.arange(rows, dtype=np.int64) * width
        else:
            # a prefill's rows, per span in numpy: a request's table offset and first slot for each of its rows, and
            # the rows' consecutive positions
            n_pages = np.fromiter((len(s.pages) for s in spans), np.int64, len(spans))
            pages = np.fromiter(itertools.chain.from_iterable(s.pages for s in spans), np.int64, int(n_pages.sum()))
            offsets = np.repeat(np.cumsum(n_pages) - n_pages, q_lens)
        starts = np.repeat(np.fromiter((s.page_start for s in spans), np.int64, len(spans)), q_lens)
        first_row = np.cumsum(q_lens) - q_lens
        positions = (np.repeat(np.fromiter((s.ctx_start for s in spans), np.int64, len(spans)) - first_row, q_lens)
                     + np.arange(rows, dtype=np.int64))
        parts, tile = [pages, offsets, starts, positions], 0
        if not plan.per_row:
            # each request's last row, and on the GPU the window reads' tiles, in the same copy
            parts.append(first_row + q_lens - 1)
            if self._device.type == "cuda" and tile_rows is not None:
                tile = tile_rows(self._device)
                parts.extend(window_tile_bounds(first_row, q_lens, tile))
        staged = self._put(plan, np.concatenate(parts), len(pages), rows, key)
        if not plan.per_row:
            at = len(pages) + 3 * rows
            plan.last_rows = staged[at:at + len(spans)]
            if tile:
                n_tiles = (len(staged) - at - len(spans)) // 2
                at += len(spans)
                plan.window_tiles = (staged[at:at + n_tiles], staged[at + n_tiles:], tile)

    def _put(self, plan: _Plan, host: np.ndarray, n: int, rows: int, key: CGSlotKey | None) -> torch.Tensor:
        """``host``, the ``n`` pages then each of ``rows``' table offset, first slot and position (then anything the
        caller appends), on the device: a fresh tensor, or under a lease the bucket's buffer, which the capture
        recorded."""
        if key is None:
            staged = to_device_nonblocking(host, self._device, dtype=torch.long)
        else:
            staged = self._static.get(key)
            if staged is None or staged.numel() != len(host):
                if staged is not None:
                    raise RuntimeError(f"PagedDSA: bucket {key} staged {staged.numel()} entries, now {len(host)}")
                staged = self._static[key] = torch.zeros(len(host), dtype=torch.long, device=self._device)
            # one H2D copy straight into the slot's buffer on the current stream. No force_double_buffer
            # (invariant 7): an inline plan's copy is stream-ordered after the slot's previous replay, and a
            # pre-plan writes the next slot's buffer, after the runner synced that slot's last replay, behind the
            # plan event the step waits on; the stager keeps a host segment until its copies retire
            self._stager.copy_(staged, host)
        plan.pages = staged[:n]
        plan.row_page_offset = staged[n:n + rows]
        plan.row_start = staged[n + rows:n + 2 * rows]
        plan.row_position = staged[n + 2 * rows:n + 3 * rows]
        return staged

    def needs_selection(self, label: str = _MAIN) -> bool:
        """Whether this step's rows attend a pick rather than every key."""
        return self._plans[label].needs_selection

    def last_rows(self, label: str = _MAIN) -> torch.Tensor:
        """Each request's last row of the step, in the plan's order, on the device (int64): staged with a prefill's
        tables, and a decode's rows (a row per request) otherwise."""
        plan = self._plans[label]
        if plan.last_rows is not None:
            return plan.last_rows
        return torch.arange(plan.row_position.numel(), device=self._device)

    # -- addressing -----------------------------------------------------------------------------------------------

    def _page(self, plan: _Plan, rows: torch.Tensor, position: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The page and the slot in it of ``position`` (any shape, broadcast against ``rows``' tables) for ``rows``."""
        at = position + plan.row_start[rows]
        index = plan.row_page_offset[rows] + at // self.page_size
        return plan.pages[index.clamp(0, plan.pages.numel() - 1)], at % self.page_size

    # -- keys -----------------------------------------------------------------------------------------------------

    def _kernels(self, x: torch.Tensor) -> bool:
        """Whether the Triton key kernels (`paged_triton`) serve a decode's keys: on the GPU, power-of-two widths."""
        d, g = x.shape[-1], self.config.group
        return paged_triton is not None and x.is_cuda and d >= 16 and d & (d - 1) == 0 and g & (g - 1) == 0

    def store_keys(self, layer: int, keys: torch.Tensor, label: str = _MAIN, pool=None) -> None:
        """Write the step's ``(T, D)`` keys of one layer at their rows' slots, then pool each row's run from the keys
        stored for it with ``pool(keys (T, group, D), first_positions (T,))`` and write it at the run's slot: a run's
        pooled key is final once its last key lands, and a read scores complete runs only."""
        plan = self._plans[label]
        g = self.config.group
        if g > 1 and pool is None:
            raise ValueError("PagedDSA: an add to a grouped TopK's keys passes the pool that pools a run")
        if g > 1 and plan.per_row and self._kernels(keys):
            # one row per request: a row's run holds no other row's key, so one launch stores and gathers
            tables = (plan.pages, plan.row_page_offset[:keys.shape[0]], plan.row_start[:keys.shape[0]],
                      plan.row_position[:keys.shape[0]], self.page_size, g)
            run, first = paged_triton.store_key_run(self.keys[layer], keys, *tables)
            paged_triton.store_pooled(self.pooled[layer], pool(run, first), *tables)
            return
        rows = torch.arange(keys.shape[0], device=keys.device)
        position = plan.row_position[:keys.shape[0]]
        page, slot = self._page(plan, rows, position)
        self.keys[layer][page, slot] = keys.to(self.keys.dtype)
        if g == 1:
            return
        first = position - position % g
        run_pos = first.unsqueeze(1) + torch.arange(g, device=keys.device)
        run_page, run_slot = self._page(plan, rows.unsqueeze(1), run_pos)
        pooled = pool(self.keys[layer][run_page, run_slot], first)
        page0, slot0 = self._page(plan, rows, first)
        self.pooled[layer][page0, slot0 // g] = pooled.to(self.pooled.dtype)

    def _run_keys(self, layer: int, plan: _Plan, rows: torch.Tensor, runs: int) -> torch.Tensor:
        """Run ``0 .. runs - 1``'s pooled keys of each of ``rows``, ``(len(rows), runs, D)``."""
        first = torch.arange(runs, device=rows.device) * self.config.group
        page, slot = self._page(plan, rows.unsqueeze(1), first.unsqueeze(0))
        return self.pooled[layer][page, slot // self.config.group]

    def select(self, layer: int, q: torch.Tensor, weights: torch.Tensor, label: str = _MAIN) -> torch.Tensor:
        """Each row's `TopK` picks over its request's complete runs, ``(T, topk)`` int32 positions, -1 after them."""
        plan = self._plans[label]
        count, g = self.config.topk, self.config.group
        runs = max(1, plan.max_runs)
        if plan.per_row and self._kernels(q):
            n = q.shape[0]
            return paged_triton.select_runs(q, weights, self.pooled[layer], plan.pages, plan.row_page_offset[:n],
                                            plan.row_start[:n], plan.row_position[:n], self.page_size, g, runs, count)
        if plan.per_row:
            rows = torch.arange(q.shape[0], device=q.device)
            keys = self._run_keys(layer, plan, rows, runs)
            return grouped_topk(q, weights, keys, plan.row_position[:q.shape[0]], count, g)
        out = []
        for s in plan.spans:
            reach = (s.ctx_start + s.q_len) // g
            # the span's first row, made on the device (a host tensor would copy and sync per span and layer)
            row = torch.full((1,), s.q_start, dtype=torch.long, device=q.device)
            keys = self._run_keys(layer, plan, row, max(1, reach))[0]
            # the (rows, heads, runs) fp32 scores of one chunk stay under a fixed budget
            chunk = max(1, _CHUNK_BYTES // max(1, 4 * q.shape[1] * keys.shape[0]))
            for start in range(0, s.q_len, chunk):
                at = slice(s.q_start + start, s.q_start + min(s.q_len, start + chunk))
                out.append(grouped_topk(q[at], weights[at], keys, plan.row_position[at], count, g))
        return torch.cat(out, dim=0) if len(out) > 1 else out[0]

    def window(self, size: int, label: str = _MAIN) -> torch.Tensor:
        """Each row's `Window` of ``size`` as picks, ``(T, size)`` int32."""
        return window_positions(self._plans[label].row_position, size)

    @staticmethod
    def _triton(q_nope: torch.Tensor, q_pe: torch.Tensor, latent_layer: torch.Tensor) -> bool:
        """Whether the Triton kernel serves these shapes: on the GPU, a 16-bit cache, power-of-two widths it tiles."""
        rank, rope = q_nope.shape[-1], q_pe.shape[-1]
        return (sparse_mla_paged is not None and q_nope.is_cuda
                and latent_layer.dtype in (torch.bfloat16, torch.float16)
                and rank >= 16 and rope >= 16 and rank & (rank - 1) == 0 and rope & (rope - 1) == 0)

    def _attend_triton(self, plan: _Plan, q_nope, q_pe, latent_layer, sm_scale, sinks, *, selection=None,
                       window: int = 0) -> torch.Tensor:
        """The Triton kernel over the picks or the window, which finds each pick's slot from the staged tables
        itself, in chunks of rows whose fp32 partial outputs stay under the budget."""
        flat = latent_layer.reshape(-1, latent_layer.shape[-1])
        num_rows, heads, rank = q_nope.shape
        if window and not plan.per_row:
            # a prefill: tiles of each request's consecutive rows read the keys their windows reach once (staged with
            # the tables; cut here only for a plan staged off the GPU)
            if plan.window_tiles is None:
                plan.window_tiles = window_tiles([s.q_start for s in plan.spans], [s.q_len for s in plan.spans],
                                                 flat.device)
            return window_mla_tiles(
                q_nope.to(flat.dtype), q_pe.to(flat.dtype), flat, plan.pages, plan.row_page_offset, plan.row_start,
                plan.row_position, self.page_size, sm_scale, window, plan.window_tiles, sinks=sinks,
            ).to(q_nope.dtype)
        out = q_nope.new_empty(num_rows, heads, rank, dtype=flat.dtype)
        # the kernel splits a row's picks only while the rows are too few to fill the GPU, so a chunk of many rows
        # keeps one fp32 partial output per row and head
        chunk = max(1, _CHUNK_BYTES // (4 * heads * rank))
        for start in range(0, num_rows, chunk):
            at = slice(start, min(num_rows, start + chunk))
            sparse_mla_paged(
                q_nope[at].to(flat.dtype), q_pe[at].to(flat.dtype), flat, plan.pages, plan.row_page_offset[at],
                plan.row_start[at], plan.row_position[at], self.page_size, sm_scale,
                picks=None if selection is None else selection[at], window=window, sinks=sinks, out=out[at])
        return out.to(q_nope.dtype)

    def attend_window(
        self, size: int, q_nope: torch.Tensor, q_pe: torch.Tensor, latent_layer: torch.Tensor, sm_scale: float,
        label: str = _MAIN, sinks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`attend` over each row's `Window` of ``size``, which the Triton kernel walks without a picks tensor."""
        if self._triton(q_nope, q_pe, latent_layer):
            return self._attend_triton(self._plans[label], q_nope, q_pe, latent_layer, sm_scale, sinks, window=size)
        return self.attend(self.window(size, label), q_nope, q_pe, latent_layer, sm_scale, label=label, sinks=sinks)

    def attend(
        self, selection: torch.Tensor, q_nope: torch.Tensor, q_pe: torch.Tensor, latent_layer: torch.Tensor,
        sm_scale: float, label: str = _MAIN, sinks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Absorbed MLA of each row over its picked latents, ``(T, H, kv_lora_rank)``, with a value-less logit
        ``sinks[h]`` per head when given. ``latent_layer`` is the pool's layer view ``[pages, page_size, rank +
        rope]`` with this step's latents written; ``selection`` holds positions, -1 none, and a pick past its row's
        position is masked before it addresses a page. On the GPU the Triton kernel (`sparse_mla_paged`) addresses
        and reads the picks in place; elsewhere rows run through an fp32 gather in chunks that stay under a fixed
        budget."""
        plan = self._plans[label]
        rank = q_nope.shape[-1]
        num_rows, picks = selection.shape
        if picks == 0:
            return q_nope.new_zeros(num_rows, q_nope.shape[1], rank)
        if self._triton(q_nope, q_pe, latent_layer):
            return self._attend_triton(plan, q_nope, q_pe, latent_layer, sm_scale, sinks, selection=selection)
        chunk = max(1, _CHUNK_BYTES // (4 * picks * (rank + q_pe.shape[-1])))
        out = q_nope.new_empty(num_rows, q_nope.shape[1], rank)
        for start in range(0, num_rows, chunk):
            at = slice(start, min(num_rows, start + chunk))
            sel = selection[at].long()
            live = (sel >= 0) & (sel <= plan.row_position[at, None])
            rows = torch.arange(at.start, at.stop, device=sel.device).unsqueeze(1)
            # a dead pick reads position 0, which every row's table holds
            page, slot = self._page(plan, rows, torch.where(live, sel, 0))
            query = torch.cat([q_nope[at], q_pe[at]], dim=-1)
            out[at] = sparse_latent_attention(query, latent_layer[page, slot], live, rank, sm_scale,
                                              sinks).to(out.dtype)
        return out
