"""Sparse attention whose keys live on the MLA cache's pages: a grouped `TopK`'s index keys and the pooled key of each
run of them, and a latent `Window`'s reach, for steps a CUDA graph can capture.

The resource keeps, for each of its key layers, one key per token slot of the latent pool it names, and one pooled key
per run of ``group`` slots, at the same pages the pool's plan gives each request. An add writes the step's keys at
their rows' slots and pools each row's run from the keys stored for it, so a run's pooled key is final once its last
key lands; a read only scores runs that are complete. Selection and attention run on device tensors the plan stages:
each row's page table, the slot its request starts at and its position. A step of one row per request (a decode)
stages a fixed-width table per row; under a graph lease into buffers kept per (bucket, slot, label), with selection
and window reads on for every row, so a capture records one path for every replay.
"""

import itertools
from dataclasses import dataclass

import torch

from mstar.engine.resources.base import CGSlotKey, EngineResourceInfo, Resource
from mstar.engine.resources.dsa.config import DSAStep, PagedDSAConfig, PagedDSASpec
from mstar.engine.resources.kv.plan import SINK_PAGE, KVPlanOutputs
from mstar.engine.resources.step import StepContext
from mstar.utils.h2d import to_device_nonblocking

try:
    from mstar.engine.resources.dsa.sparse_mla import sparse_mla
except ImportError:  # pragma: no cover -- no Triton: the torch gather serves every device
    sparse_mla = None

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


class PagedDSAManager(Resource):
    """`PagedDSASpec`: a grouped TopK's keys and pooled keys on the pages of the latent pool ``config.kv_cache``, or,
    with no key layers, a latent Window's reach over that pool."""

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
        # an entry of dtype None holds the compute dtype, whatever the cache's
        return cls(spec.config, page_size=kv.tokens_per_page, num_pages=kv.max_num_pages, max_len=kv.max_seq_len,
                   device=info.device, dtype=info.compute_dtype or info.kv_dtype)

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
        self._static: dict[CGSlotKey, torch.Tensor] = {}

    def depends_on(self) -> set[str]:
        return {self.config.kv_cache}

    # -- plan -----------------------------------------------------------------------------------------------------

    def plan(self, step: DSAStep, ctx: StepContext) -> dict[str, _Plan]:
        """Each label's rows, as the latent pool's plan placed them, staged on the device."""
        del step
        plan_outputs: KVPlanOutputs = ctx.plan_results.get(self.config.kv_cache)
        assert plan_outputs is not None, f"PagedDSA expected a plan result from {self.config.kv_cache}"
        lease = ctx.slot_lease
        captured = lease is not None and lease.bucket is not None
        self._plans = {}
        for label, kv_out in plan_outputs.items():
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
            self._stage(plan, CGSlotKey(bucket=lease.bucket, slot=lease.slot, label=label) if captured else None)
            self._plans[label] = plan
        return self._plans

    def _stage(self, plan: _Plan, key: CGSlotKey | None) -> None:
        """Every layer of the step reads the same tables, so they go to the device once, here."""
        rows = sum(s.q_len for s in plan.spans)
        if plan.per_row:
            width = self.width
            pages = []
            for s in plan.spans:
                table = s.pages or [SINK_PAGE]
                pages.extend(table[:width] + [table[-1]] * (width - min(width, len(table))))
            offsets = [r * width for r in range(rows)]
        else:
            pages = [page for s in plan.spans for page in s.pages]
            table_at = list(itertools.accumulate((len(s.pages) for s in plan.spans[:-1]), initial=0))
            offsets = [at for s, at in zip(plan.spans, table_at, strict=True) for _ in range(s.q_len)]
        starts = [s.page_start for s in plan.spans for _ in range(s.q_len)]
        positions = [p for s in plan.spans for p in range(s.ctx_start, s.ctx_start + s.q_len)]
        host = pages + offsets + starts + positions
        if key is None:
            staged = to_device_nonblocking(host, self._device, dtype=torch.long)
        else:
            staged = self._static.get(key)
            if staged is None or staged.numel() != len(host):
                if staged is not None:
                    raise RuntimeError(f"PagedDSA: bucket {key} staged {staged.numel()} entries, now {len(host)}")
                staged = self._static[key] = torch.zeros(len(host), dtype=torch.long, device=self._device)
            # no double buffer needed (`force_double_buffer`): the source is a fresh pinned buffer, and the copy is a
            # device-to-device one queued on the compute stream by this inline plan, after the previous replay
            staged.copy_(to_device_nonblocking(host, self._device, dtype=torch.long), non_blocking=True)
        n = len(pages)
        plan.pages = staged[:n]
        plan.row_page_offset = staged[n:n + rows]
        plan.row_start = staged[n + rows:n + 2 * rows]
        plan.row_position = staged[n + 2 * rows:]

    def needs_selection(self, label: str = _MAIN) -> bool:
        """Whether this step's rows attend a pick rather than every key."""
        return self._plans[label].needs_selection

    # -- addressing -----------------------------------------------------------------------------------------------

    def _page(self, plan: _Plan, rows: torch.Tensor, position: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The page and the slot in it of ``position`` (any shape, broadcast against ``rows``' tables) for ``rows``."""
        at = position + plan.row_start[rows]
        index = plan.row_page_offset[rows] + at // self.page_size
        return plan.pages[index.clamp(0, plan.pages.numel() - 1)], at % self.page_size

    # -- keys -----------------------------------------------------------------------------------------------------

    def store_keys(self, layer: int, keys: torch.Tensor, label: str = _MAIN, pool=None) -> None:
        """Write the step's ``(T, D)`` keys of one layer at their rows' slots, then pool each row's run from the keys
        stored for it with ``pool(keys (T, group, D), first_positions (T,))`` and write it at the run's slot: a run's
        pooled key is final once its last key lands, and a read scores complete runs only."""
        plan = self._plans[label]
        rows = torch.arange(keys.shape[0], device=keys.device)
        position = plan.row_position[:keys.shape[0]]
        page, slot = self._page(plan, rows, position)
        self.keys[layer][page, slot] = keys.to(self.keys.dtype)
        if self.config.group == 1:
            return
        if pool is None:
            raise ValueError("PagedDSA: an add to a grouped TopK's keys passes the pool that pools a run")
        g = self.config.group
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
        return (sparse_mla is not None and q_nope.is_cuda and latent_layer.dtype in (torch.bfloat16, torch.float16)
                and rank >= 16 and rope >= 16 and rank & (rank - 1) == 0 and rope & (rope - 1) == 0)

    def attend(
        self, selection: torch.Tensor, q_nope: torch.Tensor, q_pe: torch.Tensor, latent_layer: torch.Tensor,
        sm_scale: float, label: str = _MAIN, sinks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Absorbed MLA of each row over its picked latents, ``(T, H, kv_lora_rank)``, with a value-less logit
        ``sinks[h]`` per head when given. ``latent_layer`` is the pool's layer view ``[pages, page_size, rank +
        rope]`` with this step's latents written; ``selection`` holds positions, -1 none, and a pick past its row's
        position is masked before it addresses a page. On the GPU the Triton kernel (`sparse_mla`) reads the picks
        in place; elsewhere rows run through an fp32 gather in chunks that stay under a fixed budget."""
        plan = self._plans[label]
        rank = q_nope.shape[-1]
        num_rows, picks = selection.shape
        if picks == 0:
            return q_nope.new_zeros(num_rows, q_nope.shape[1], rank)
        if self._triton(q_nope, q_pe, latent_layer):
            # the Triton kernel reads the picked latents in place: each row's flat slots, -1 for a dead pick, in
            # chunks of rows whose int64 addressing tensors stay under the budget
            flat = latent_layer.reshape(-1, latent_layer.shape[-1])
            out = q_nope.new_empty(num_rows, q_nope.shape[1], rank, dtype=flat.dtype)
            chunk = max(1, _CHUNK_BYTES // (8 * 8 * picks))
            for start in range(0, num_rows, chunk):
                at = slice(start, min(num_rows, start + chunk))
                sel = selection[at].long()
                live = (sel >= 0) & (sel <= plan.row_position[at, None])
                rows = torch.arange(at.start, at.stop, device=sel.device).unsqueeze(1)
                page, slot = self._page(plan, rows, torch.where(live, sel, 0))
                slots = torch.where(live, page * self.page_size + slot, -1)
                out[at] = sparse_mla(q_nope[at].to(flat.dtype), q_pe[at].to(flat.dtype), flat, slots, sm_scale, sinks)
            return out.to(q_nope.dtype)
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
