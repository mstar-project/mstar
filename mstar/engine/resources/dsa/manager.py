"""DeepSeek sparse attention (DSA) over a node's paged MLA cache: the resource.

The index keys live on the MLA cache's pages (aux planes ``INDEX_PLANES``), so they share its
page table. A step declares ``DSAStep()``; ``plan`` builds each label's rows from the KV plan
(a ``paged.DSAContext``), into buffers of the (bucket, slot) under a capture lease, which the
graph reads and every plan refills. The MLA layers write keys, select and attend through the
resource (``write_index``, ``select``, ``attend``), which reads the current plan. On the state
contract a key array's handle calls the first two, and the latent array's ``Selected`` read the
third.
"""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import torch

from mstar.engine.resources.attn.workspace import WorkspacePool
from mstar.engine.resources.base import CGSlotSpec, EngineResourceInfo, Resource
from mstar.engine.resources.dsa import paged, sparse_mla
from mstar.engine.resources.dsa.config import INDEX_PLANES, DSAConfig, DSASpec, DSAStep
from mstar.engine.resources.dsa.paged import DSAContext, attn_lens
from mstar.engine.resources.step import BucketKey, StepContext
from mstar.platforms import current_platform
from mstar.utils.h2d import PinnedStager

if TYPE_CHECKING:
    from mstar.model.submodule_base import NodeInputs

_MAIN = "main"


class DSAManager(Resource):
    """DSA for one node's MLA layers over their cache (``config.kv_cache``)."""

    # its index keys sit on the cache's pages, so a hit carries them, and it holds nothing per
    # request: each step's rows come off the KV plan, which starts past the hit
    prefix_skip_safe = True

    @classmethod
    def build(cls, spec: DSASpec, info: EngineResourceInfo):
        # `dependency` hands back the SPEC; its `.config` is the KV config, sharded once
        kv_config = info.dependency(spec.config.kv_cache).config
        planes = kv_config.aux_planes.get(INDEX_PLANES)
        if planes is None:
            raise ValueError(
                f"DSA keeps its index keys on {spec.config.kv_cache}'s pages: declare its "
                f"aux_planes[{INDEX_PLANES!r}]")
        d = spec.config.index_head_dim
        width = None if d is None else spec.config.row.width
        if planes.width != width:
            raise ValueError(f"DSA's {INDEX_PLANES} rows are {width} wide (index_head_dim "
                             f"{d}, kpool {spec.config.kpool}); {spec.config.kv_cache} "
                             f"declares {planes.width}")
        if spec.config.sm_scale is None:
            raise ValueError("DSA attends at DSAConfig.sm_scale: declare it")
        page, kpool = kv_config.tokens_per_page, spec.config.kpool
        if page % kpool:
            # a pool's key sits in its last token's row: pools must not straddle pages
            raise ValueError(f"{spec.config.kv_cache} page_size={page} must be a multiple of "
                             f"index_kpool={kpool}")
        if (page // kpool) & (page // kpool - 1):
            # flashinfer's page-table transform takes power-of-two pools per page
            pools = "" if kpool == 1 else f" over index_kpool={kpool}"
            raise ValueError(f"{spec.config.kv_cache} page_size={page}{pools} must be a power "
                             "of two")
        if info.device.type == "cuda":
            if current_platform.is_rocm():
                raise RuntimeError(
                    f"DSA ({spec.resource_key!r}) is not supported on ROCm: "
                    "FlashInfer sparse MLA kernels run on NVIDIA GPUs only"
                )
            from mstar.engine.resources.attn.flashinfer_mla import _flashinfer_at_least

            # planned against the cache's pages, so the cache's dtype before the nodes'
            dtype = info.resolve_dtype(kv_config.dtype, spec.resource_key)
            if dtype != torch.bfloat16:
                # the kernels take bf16; the torch paths sync with the host and capture nothing
                raise ValueError(f"DSA serves a bf16 KV cache on CUDA, not {dtype}: declare "
                                 f"{spec.config.kv_cache}'s dtype as bfloat16")
            heads = spec.config.index_heads
            for name, n in (("index_head_dim", d), ("index_heads", heads)):
                # the score kernels lay heads and channels out with tl.arange, which takes a power
                # of two, and multiply them with tl.dot, which takes 16 or more
                if n is None or n < 16 or n & (n - 1):
                    raise ValueError(f"DSA's kernels take an {name} of 16 or more that is a power of "
                                     f"two, not {n}")
            if not _flashinfer_at_least("0.6.18"):
                raise ValueError("DSA needs FlashInfer >= 0.6.18, whose "
                                 "top_k_page_table_transform takes a page_size")
        # as the KV resource shards the pool: over the node's TP and SP ranks, not its CFG ranks
        kv_config.shard(info.head_shards)
        group = None
        if info.joint_comm_group is not None and spec.config.shard_prefill:
            group = info.joint_comm_group.tp_group
        return cls(spec.config, kv_config, info.device, spec.resource_key, shard_group=group)

    def __init__(self, config: DSAConfig, kv_config, device: torch.device, name: str = "dsa",
                 shard_group=None):
        self.config = config
        # config.shard_prefill: the TP group a long prefill's selection splits across
        self._shard_group = shard_group
        self.page_size = kv_config.tokens_per_page
        self.kv_rows = kv_config.max_seq_len  # cache rows a request may hold
        self.num_heads = kv_config.num_qo_heads  # this rank's
        self.kv_lora_rank = kv_config.kv_lora_rank
        self.kpe = kv_config.qk_rope_head_dim
        self._device = device
        self._kv = None  # the KV resource whose pages it reads (`bind_dependencies`)
        # label -> this step's plan, which the layers read (None: they attend densely)
        self._current: dict[str, DSAContext | None] = {}
        # pre-planning: a plan made a step ahead, which the next `plan` promotes
        self._preplanned: dict[str, DSAContext] | None = None
        self._int_stager = PinnedStager(torch.int32)
        # (bucket, slot) -> the int32 rows a captured graph reads: pos, row_req, page_start, pages
        self._cg_rows: dict[tuple[BucketKey, int], torch.Tensor] = {}
        # FlashInfer's workspaces: one per (walk, capture slot), one for eager steps
        self._workspaces = WorkspacePool(device, config.workspace_mb, owner=name)
        # (walk, capture slot, rows) -> its sparse-attention plan under CUDA graphs
        self._sparse_plans: dict[tuple[str, int, int], sparse_mla.SparseGraphPlan] = {}
        # (walk, capture slot) -> the index buffer its plans share
        self._sparse_indices: dict[tuple[str, int], torch.Tensor] = {}
        # the pinned zeros every graph plan hands FlashInfer for slots (`SparseGraphPlan`), one
        # allocation for all of them: at 8192 rows x 2048 slots it is 64 MiB of page-locked memory
        self._planned_slots: torch.Tensor | None = None
        # an eager step's sparse plans, reused
        self._eager = (sparse_mla.EagerSparsePlans(self._workspaces)
                       if device.type == "cuda" else None)

    def depends_on(self) -> set[str]:
        return {self.config.kv_cache}

    def bind_dependencies(self, resources: Mapping[str, Resource]) -> None:
        self._kv = resources[self.config.kv_cache]

    @property
    def force_double_buffer(self) -> bool:
        # a captured slot's sparse plan is re-planned in `plan` through FlashInfer's pinned
        # staging, which the replay before it may still be reading
        return True

    @property
    def supports_preplan(self) -> bool:
        return True

    def clear_preplan(self) -> None:
        self._preplanned = None

    # -- capture buffers ---------------------------------------------------------------------

    def _rows_layout(self, bucket: BucketKey) -> tuple[int, int, int]:
        """A captured bucket's rows, requests and page entries: every request at the window."""
        return bucket.num_tokens, bucket.bs, bucket.bs * -(-self.kv_rows // self.page_size)

    def _cg_buffer(self, bucket: BucketKey, slot: int) -> torch.Tensor:
        key = (bucket, slot)
        buf = self._cg_rows.get(key)
        if buf is None:
            rows, reqs, pages = self._rows_layout(bucket)
            buf = self._cg_rows[key] = torch.zeros(
                2 * rows + reqs + pages, dtype=torch.int32, device=self._device)
        return buf

    def build_accelerator_graph_buffers(self, slots: list[CGSlotSpec], max_bs: int,
                                        max_seq_len: int) -> None:
        # a captured step plans its bucket's rows as one sparse plan, which FlashInfer takes up
        # to sparse_mla.MAX_ROWS; refused here whichever ladder, the model's or the serving
        # config's, the buckets came from
        past = sorted({spec.num_tokens for spec in slots if spec.num_tokens > sparse_mla.MAX_ROWS})
        if past:
            raise ValueError(f"DSA: captured buckets of {past} tokens pass one sparse plan's "
                             f"{sparse_mla.MAX_ROWS} rows; cap the node's prefill ladder there")
        for spec in slots:
            self._cg_buffer(spec.bucket, spec.slot)
        # the pinned slots all graph plans share, at the largest planning bucket's size before
        # any plan takes a view of them: capture goes by batch size first, so a decode plan
        # comes before a long one-request prefill would have grown them
        planned = [spec.num_tokens for spec in slots
                   if any(self._graph_plans_sparse(walk, spec.num_tokens) for walk in spec.walks)]
        need = max(planned, default=0) * self._sparse_width
        if need and (self._planned_slots is None or self._planned_slots.numel() < need):
            self._planned_slots = torch.zeros(need, dtype=torch.int32, pin_memory=True)

    @property
    def _sparse_width(self) -> int:
        """Slots a row's sparse plan attends: its top pools' tokens and its tail."""
        return self.config.topk + self.config.kpool - 1

    def _graph_selects(self, walk: str, rows: int) -> bool:
        """Whether a captured step of ``rows`` rows on ``walk`` selects top pools: a decode
        row may sit anywhere in the serving window, a captured prefill's within its bucket."""
        return walk != "prefill" or rows > self.config.topk

    def _graph_plans_sparse(self, walk: str, rows: int) -> bool:
        """Whether that step has a sparse plan (``_graph_plan``): when it selects, and always
        without ``dense_below_topk``."""
        return self._device.type == "cuda" and (
            self._graph_selects(walk, rows) or not self.config.dense_below_topk)

    def seal_capture_buffers(self) -> None:
        # a workspace a plan outgrew would move, and a captured graph holds its address
        self._workspaces.seal()

    # -- the step ----------------------------------------------------------------------------

    def can_replay_step(self, graph_walk: str, inputs: Sequence["NodeInputs"] | None) -> bool:
        # A captured prefill scores only the bucket's keys. A later chunk or a row
        # past a cached prefix also needs keys from before this step.
        if graph_walk != "prefill":
            return True
        return inputs is not None and all(row.chunk_start == 0 for row in inputs)

    def plan(self, step: DSAStep, ctx: StepContext) -> dict[str, DSAContext]:
        """Each label's rows from the KV plan (``ctx.plan_results``), the plan the layers read
        until the next. A pre-plan is kept and the next call promotes it."""
        del step
        if self._preplanned is not None and not ctx.is_preplan:
            self._current, self._preplanned = dict(self._preplanned), None
            return self._current
        plans = {label: self._plan_label(ctx, kv_out)
                 for label, kv_out in ctx.plan_results[self.config.kv_cache].items()}
        if ctx.is_preplan:
            self._preplanned = plans
        else:
            self._current = dict(plans)
        return plans

    def _plan_label(self, step_ctx: StepContext, kv_out) -> DSAContext:
        """One label's rows: per row its position and request, per request its first entry in
        the flat page list. Under a lease every row scores on its own, the score width spans
        the serving window (a prefill bucket's own rows) and the slot's sparse plan is
        re-planned here."""
        lease = step_ctx.slot_lease
        graph = lease is not None and lease.bucket is not None
        walk = step_ctx.graph_walk
        topk, kpool = self.config.topk, self.config.kpool
        pos: list[int] = []
        row_req: list[int] = []
        spans: list[paged.DSASpan] = []
        for i, view in enumerate(kv_out.views):
            spans.append(paged.DSASpan(len(pos), view.to_compute, i))
            pos.extend(range(view.length - view.to_compute, view.length))
            row_req.extend([i] * view.to_compute)
        n_real = rows = len(pos)
        indptr = kv_out.cpu_indptrs.paged_kv_indptr
        n_req = reqs = indptr.numel() - 1
        page_list = kv_out.cpu_indptrs.paged_kv_indices.to(torch.int32)
        if graph:
            rows, reqs, page_cap = self._rows_layout(lease.bucket)
            if n_real > rows or n_req > reqs or page_list.numel() > page_cap:
                raise RuntimeError(f"dsa: {n_real} rows of {n_req} requests ({page_list.numel()} "
                                   f"pages) overflow the {lease.bucket} capture's buffers")
            # a packed bucket's padding rows: position 0 of the first request
            pos += [0] * (rows - n_real)
            row_req += [0] * (rows - n_real)
        host = torch.cat([torch.tensor(pos + row_req, dtype=torch.int32),
                          indptr[:-1].to(torch.int32),
                          torch.zeros(reqs - n_req, dtype=torch.int32), page_list]).numpy()
        if graph:
            staged = self._cg_buffer(lease.bucket, lease.slot)
        else:
            staged = torch.empty(host.size, dtype=torch.int32, device=self._device)
        self._int_stager.copy_(staged, host)
        # score width: the step's most pools; a decode graph's the serving window's, and a
        # captured prefill holds whole prompts no longer than its bucket
        max_pools = (max(pos) + 1) // kpool if pos else 1
        needs_selection = bool(pos) and max(pos) + 1 > topk
        sparse_plan = None
        if graph:
            if walk == "prefill":
                if pos and max(pos) >= rows:
                    raise RuntimeError(f"a captured prefill row sits at {max(pos)}, past its "
                                       f"{rows}-token bucket")
                max_pools = rows // kpool
            else:
                max_pools = self.kv_rows // kpool
            needs_selection = self._graph_selects(walk, rows)
            if self._graph_plans_sparse(walk, rows):
                sparse_plan = self._graph_plan(walk, step_ctx.slot, rows,
                                               attn_lens(pos, topk, kpool))
        return DSAContext(
            pos=staged[:rows], row_req=staged[rows:2 * rows],
            page_start=staged[2 * rows:2 * rows + n_req], pages=staged[2 * rows + reqs:],
            host=None if graph else paged.DSAHost(pos[:n_real], spans, indptr[:-1].tolist()),
            max_pools=max(max_pools, 1), page_size=self.page_size, topk=topk, kpool=kpool,
            needs_selection=needs_selection, decode_rows=graph or walk == "decode",
            sparse_plan=sparse_plan, eager=self._eager, stager=self._int_stager)

    def _graph_plan(self, walk: str, slot: int, rows: int,
                    lens: list[int]) -> sparse_mla.SparseGraphPlan:
        """The capture slot's sparse plan for ``rows`` rows, re-planned with ``lens``."""
        width = self._sparse_width
        key = (walk, slot, rows)
        sparse_plan = self._sparse_plans.get(key)
        if sparse_plan is None:
            indices = self._sparse_indices.get(key[:2])
            if indices is None or indices.numel() < rows * width + 1:
                # captures run largest first, so the first is the slot's size; +1: the
                # plan's spare index entry
                indices = self._sparse_indices[key[:2]] = torch.zeros(
                    rows * width + 1, dtype=torch.int32, device=self._device)
            if self._planned_slots is None or self._planned_slots.numel() < rows * width:
                raise RuntimeError(f"DSA: a graph plan of {rows} rows past the pinned slots "
                                   "build_accelerator_graph_buffers sized for its buckets")
            sparse_plan = self._sparse_plans[key] = sparse_mla.SparseGraphPlan(
                rows, width, self._workspaces.get(walk, slot), indices, self._planned_slots)
        sparse_plan.plan(lens, self.num_heads, self.kv_lora_rank, self.kpe, self.config.sm_scale)
        return sparse_plan

    # -- what the handles call ---------------------------------------------------------------

    def current(self, label: str | None = None) -> DSAContext:
        """This step's plan for ``label``."""
        label = label or _MAIN
        if label not in self._current:
            raise KeyError(f"dsa: no plan for label {label!r}; the step declares DSAStep()")
        return self._current[label]

    def needs_selection(self, label: str | None = None) -> bool:
        """Whether this step's rows pick: some row sees more than ``topk`` keys, or every step
        picks (``dense_below_topk`` off, so a captured step and an eager one take one path)."""
        return not self.config.dense_below_topk or self.current(label).needs_selection

    def _need_kv(self):
        if self._kv is None:
            raise RuntimeError(f"dsa: bind_dependencies never handed it {self.config.kv_cache}")
        return self._kv

    def write_index(self, plane: int, k: torch.Tensor, gate: torch.Tensor | None = None,
                    ape: torch.Tensor | None = None, label: str | None = None) -> None:
        """Write the step's index keys (and with kpool > 1 their gates and the keys of the pools
        they complete) to ``plane`` at the step's slots."""
        paged.write_index(self._need_kv(), plane, label, k, self.current(label), gate=gate,
                          ape=ape)

    def select(self, plane: int, q: torch.Tensor, w: torch.Tensor,
               label: str | None = None) -> torch.Tensor:
        """``[rows, width]`` cache slots each row attends, scored over ``plane``'s keys. Under
        ``config.shard_prefill`` a long prefill's rows split across the TP ranks. ``q`` comes in
        the keys' dtype, which every path scores it in: a query of another dtype is refused,
        not rounded, which could move a pick."""
        view = self._need_kv().aux_view(INDEX_PLANES, plane)
        if q.dtype != view.dtype:
            raise ValueError(f"dsa: a {q.dtype} query, and the keys it scores are {view.dtype}: hand "
                             f"the query in the keys' dtype")
        return paged.select(q, w, view, self.current(label), self._shard_group,
                            score_bytes=self.config.prefill_score_bytes,
                            shard_min_rows=self.config.shard_min_rows)

    def attend(self, slots: torch.Tensor, q_nope: torch.Tensor, q_pe: torch.Tensor,
               latent_layer: torch.Tensor, sm_scale: float, label: str | None = None) -> torch.Tensor:
        """Absorbed MLA of each row over its ``slots`` (``select``'s) of ``latent_layer``, the MLA
        cache's layer view, at ``config.sm_scale`` whether the step is captured or eager: a
        captured step's sparse plan is planned at it, so another ``sm_scale`` is refused."""
        if sm_scale != self.config.sm_scale:
            raise ValueError(f"dsa: an attend at scale {sm_scale}, and its sparse plans are planned at "
                             f"{self.config.sm_scale}")
        return paged.sparse_attend(q_nope, q_pe, latent_layer, slots, self.current(label),
                                   self.config.sm_scale)
