"""Paged attention on FlashAttention-3 (the ``flash_attn_3`` wheel) over rows
of at most ``span`` queries each: a row's queries attend to its KV length,
which counts their own keys, bottom-right causal or all of them. A verify step
can run on it (`FlashInferManager`, `AttentionConfig.verify_backend`).

FA3's paged kernel reads each row's KV length from the device
(``cache_seqlens``), and its split schedule is the kernel's own, so a resident
step can take the lengths straight off the resident tables in the graph
(`gather_resident`). A host-planned step stages the same buffers from the KV
plan.
"""
from __future__ import annotations

import functools

import numpy as np
import torch

from mstar.engine.resources.kv.cache import kv_planes
from mstar.engine.resources.kv.config import KVLayout
from mstar.platforms import current_platform

try:
    from flash_attn_3.flash_attn_interface import flash_attn_with_kvcache
except Exception as _exc:  # noqa: BLE001
    flash_attn_with_kvcache = None
    _IMPORT_ERROR: str | None = f"{type(_exc).__name__}: {_exc}"
else:
    _IMPORT_ERROR = None

# the head dims the wheel builds FA3 kernels for
FA3_HEAD_DIMS = frozenset({64, 96, 128, 192, 256})
# The wheel docs/mintlify/installation.mdx#flash-attn-3-verify-steps-sm90 installs, from PyTorch's index, one
# build per CUDA. A wheel built for another CUDA than torch's fails to import (a cu129 one beside a CUDA 13 torch
# can't load libcudart.so.12).
FA3_VERSION = "3.0.1"


def fa3_install_hint(torch_cuda: str | None) -> str:
    """How to install the ``flash_attn_3`` wheel that loads beside a torch built for CUDA ``torch_cuda``
    (``torch.version.cuda``), over one built for another CUDA, which a plain install would keep."""
    if not torch_cuda:
        return "flash_attn_3 needs a CUDA build of torch"
    tag = "cu" + torch_cuda.replace(".", "")
    return (f"install the wheel for torch's CUDA {torch_cuda}: uv pip install --no-deps --reinstall-package "
            f"flash-attn-3 flash_attn_3=={FA3_VERSION} --index-url https://download.pytorch.org/whl/{tag}")


@functools.cache
def fa3_paged_unavailable_reason(
    device: torch.device | None, head_dim: int | None = None, dtype: torch.dtype | None = None,
) -> str | None:
    """Why paged FA3 can't run here, or None if it can. ``device`` None asks
    about the current GPU."""
    capability = current_platform.cuda_capability(device)
    if capability != (9, 0):
        # the wheel's paged kernels are Hopper's
        return f"paged FA3 runs on SM90, not compute capability {capability}"
    if _IMPORT_ERROR is not None:
        return f"flash_attn_3 doesn't import ({_IMPORT_ERROR}); {fa3_install_hint(torch.version.cuda)}"
    if head_dim is not None and head_dim not in FA3_HEAD_DIMS:
        return f"flash_attn_3 has no kernel for head_dim {head_dim}"
    if dtype is not None and dtype not in (torch.bfloat16, torch.float16):
        return f"paged FA3 reads a bf16 or fp16 cache, not {dtype}"
    try:
        from flash_attn_3.flash_attn_config import CONFIG
    except Exception:  # noqa: BLE001
        CONFIG = {}
    flags = CONFIG.get("build_flags", {})
    for flag, what in (
        ("FLASHATTENTION_DISABLE_PAGEDKV", "paged KV"),
        (f"FLASHATTENTION_DISABLE_HDIM{head_dim}", f"head_dim {head_dim}"),
        ("FLASHATTENTION_DISABLE_FP16" if dtype is torch.float16 else None, "fp16"),
    ):
        if flags.get(flag):
            return f"flash_attn_3 is built without {what}"
    return None


class FA3PagedWrapper:
    """Paged FA3 over rows of at most ``span`` queries, from its own buffers
    (static under a captured graph): a page table ``table_width`` wide (the
    pool's block-table width, `PagedKVConfig.block_table_width`), each row's KV
    length, and the query offsets. The table is that wide in every plan, eager
    or captured, so eager and replayed steps split alike. A row's queries attend
    to its KV length as the plan gives it (its stored keys plus their own),
    bottom-right causal or, with ``causal`` False, all of them. A row may hold
    fewer queries than ``span``, or none (a packed capture's padding). Takes the
    calls `FlashInferPrefillWrapper` takes from the manager, and the resident
    planner's in-graph `gather_resident`."""

    plans_in_graph = True
    supports_gather_resident = False
    # a replay's lengths are fixed by its plan or its gather
    supports_repeats = False

    def __init__(
        self, *, page_size: int, table_width: int, device: torch.device, span: int, causal: bool = True,
        batch_size: int | None = None, accelerator_graph: bool = False, dtype: torch.dtype = torch.bfloat16,
        hidden: int = 0,
    ):
        from mstar.utils.h2d import PinnedStager

        self.device = device
        self.page_size = page_size
        self.width = table_width
        self.span = span
        self.causal = causal
        # the last keys of its block each row's queries don't see (`AttentionConfig.hide_last`), which a host plan
        # has already cut and a resident gather cuts itself
        self.hidden = hidden
        self.accelerator_graph = accelerator_graph
        self.batch_size = batch_size
        # the cache's: a resident step never plans on the host, so this is the one q is cast to
        self.dtype = dtype
        # bound at the first run, so a wrapper builds where the wheel doesn't import
        self._kernel = None
        self._rows = self._tokens = 0
        self._stager = PinnedStager(torch.int32)
        self._page_table = self._seqused = self._qo_indptr_buf = None
        if accelerator_graph:
            assert batch_size is not None, "batch_size required for accelerator graph mode"
            self._rows = batch_size
            self._page_table = torch.zeros(batch_size, self.width, dtype=torch.int32, device=device)
            self._seqused = torch.ones(batch_size, dtype=torch.int32, device=device)
            # a resident step's offsets: every row its whole span
            self._full_qo = torch.arange(0, (batch_size + 1) * span, span, dtype=torch.int32, device=device)
            self._qo_indptr_buf = self._full_qo.clone()

    @torch.compiler.disable
    def plan(
        self, qo_indptr: torch.Tensor, paged_kv_indptr: torch.Tensor, paged_kv_indices: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor, causal: bool = True, dtype: torch.dtype = torch.bfloat16,
        window_left: int = -1, **kwargs,
    ) -> None:
        """A host plan, from the KV plan's arrays. H2D copies only, so it may
        run beside a live graph."""
        del kwargs, causal  # the mask is fixed by the wrapper
        if window_left >= 0:
            raise ValueError("FA3PagedWrapper plans no sliding window")
        qo = qo_indptr.numpy()
        spans = np.diff(qo)
        rows = len(spans)
        if rows and spans.max() > self.span:
            raise ValueError(f"FA3PagedWrapper plans rows of at most {self.span} queries; got {spans.tolist()}")
        kvp = paged_kv_indptr.numpy().astype(np.int64)
        npages = np.diff(kvp)
        if rows and int(npages.max()) > self.width:
            raise ValueError(f"a row of {int(npages.max())} pages, past the page table's {self.width}")
        # a row with no queries (padding) reads no keys
        lens = (np.maximum(npages - 1, 0) * self.page_size + paged_kv_last_page_len.numpy()) * (spans > 0)
        host = np.zeros((rows, self.width), dtype=np.int32)
        row_of = np.repeat(np.arange(rows), npages)
        host[row_of, np.arange(row_of.shape[0]) - kvp[row_of]] = paged_kv_indices.numpy()
        self.dtype = dtype
        self._tokens = int(qo[-1])
        if self.accelerator_graph:
            if rows != self.batch_size:
                raise ValueError(f"FA3PagedWrapper captured for {self.batch_size} rows, planned {rows}")
            # the stager writes flat values through the table's row-major view
            self._stager.copy_(self._page_table, host.reshape(-1))
            self._stager.copy_(self._seqused, lens.astype(np.int32))
            self._stager.copy_(self._qo_indptr_buf, qo.astype(np.int32))
            return
        from mstar.utils.h2d import to_device_nonblocking

        self._rows = rows
        self._page_table = to_device_nonblocking(torch.from_numpy(host), self.device)
        self._seqused = to_device_nonblocking(torch.from_numpy(lens.astype(np.int32)), self.device)
        self._qo_indptr_buf = to_device_nonblocking(torch.from_numpy(qo.astype(np.int32)), self.device)

    def gather_resident(
        self, store: torch.Tensor, slots: torch.Tensor, kv_len: torch.Tensor, stride: int, col: int,
    ) -> None:
        """A resident step's page table and lengths off the tables, in the graph:
        each row's block table, ``table_width`` columns from ``col``, which is
        exactly the table, and its device KV length plus ``span``, every row
        adding its whole span, less the ``hidden`` keys its queries don't see. A
        padding row reads the trash row, all SINK_PAGE at length 0, and attends
        to its own span."""
        columns = store.view(-1, stride)[:, col: col + self.width]
        self._page_table.copy_(columns.index_select(0, slots))
        self._seqused.copy_(kv_len + (self.span - self.hidden))
        self._qo_indptr_buf.copy_(self._full_qo)

    @torch.compiler.disable
    def run(self, q: torch.Tensor, kv_cache_layer) -> torch.Tensor:
        """``q`` [tokens, qo heads, head dim] over a layer's pages: the plan's
        queries, and under a captured graph its bucket's, past them padding."""
        if isinstance(kv_cache_layer, (tuple, list)):
            k, v = kv_cache_layer
        else:
            k, v = kv_planes(kv_cache_layer, KVLayout.NHD)
        if q.shape[0] < self._tokens or (q.shape[0] != self._tokens and not self.accelerator_graph):
            # the kernel reads the queries the plan's offsets name
            raise ValueError(f"FA3PagedWrapper planned {self._tokens} queries, got {q.shape[0]}")
        kernel = self._kernel
        if kernel is None:
            if flash_attn_with_kvcache is None:
                raise RuntimeError(f"paged FA3 can't run: flash_attn_3 doesn't import ({_IMPORT_ERROR})")
            kernel = self._kernel = flash_attn_with_kvcache
        return kernel(
            q.to(self.dtype), k, v, cache_seqlens=self._seqused, page_table=self._page_table,
            cu_seqlens_q=self._qo_indptr_buf, max_seqlen_q=self.span, causal=self.causal,
        )
