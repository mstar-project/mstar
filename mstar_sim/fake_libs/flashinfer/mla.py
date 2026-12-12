"""Stand-in for FlashInfer's MLA paged attention wrapper (absorbed latents)."""

from __future__ import annotations

import torch

from mstar_sim.device import gpu_error

from ._paged import (
    _copy,
    _not_supported,
    allocate,
    attention_kernel,
    buffer_bytes,
    canonical_dtype,
    element_size,
    visible_keys,
)


def mla_allocations(qo: list[int], batch: int, num_heads: int, head_dim_o: int) -> list:
    """What FlashInfer's MLA planner (``MLAPlan``, its fa2/fa3 backends) allocates: fixed
    work arrays, and partials for every cluster of SMs in the float workspace."""
    num_sm = torch.cuda.get_device_properties().multi_processor_count
    packed = sum(qo[i + 1] - qo[i] for i in range(batch)) * num_heads
    cluster = 2 if packed // max(batch, 1) > 64 else 1
    clusters, tile_q = num_sm // cluster, 64 * cluster
    works, per_sm = 4 * 16384, 4 * num_sm
    return [("int", name, works, 16) for name in ("mla_q_indptr", "mla_kv_indptr", "mla_partial_indptr")] + [
        ("int", name, per_sm, 16) for name in (
            "mla_merge_packed_offset_start", "mla_merge_packed_offset_end",
            "mla_merge_partial_packed_offset_start", "mla_merge_partial_packed_offset_end",
            "mla_merge_partial_stride")] + [
        ("int", name, works, 16) for name in (
            "mla_q_len", "mla_kv_len", "mla_q_start", "mla_kv_start", "mla_kv_end", "mla_work_indptr")] + [
        ("float", "mla_partial_o", 2 * clusters * tile_q * 2 * head_dim_o, 16),
        ("float", "mla_partial_lse", 2 * clusters * tile_q * 4, 16)]


class BatchMLAPagedAttentionWrapper:
    """Attention of ``q_nope``/``q_pe`` over paged ``ckv``/``kpe`` latents:
    logits ``(q_nope . ckv + q_pe . kpe) * sm_scale``, values ``ckv``. Each
    row's length is its ``kv_len_arr`` entry."""

    _kernel = attention_kernel("flashinfer.batch_mla_paged_attention")

    def __init__(
        self,
        float_workspace_buffer: torch.Tensor,
        use_cuda_graph: bool = False,
        qo_indptr: torch.Tensor | None = None,
        kv_indptr: torch.Tensor | None = None,
        kv_indices: torch.Tensor | None = None,
        kv_len_arr: torch.Tensor | None = None,
        backend: str = "auto",
    ) -> None:
        self._float_workspace_buffer = float_workspace_buffer
        self.device = float_workspace_buffer.device
        self._backend = backend
        self._use_cuda_graph = use_cuda_graph
        if use_cuda_graph:
            for name, buf in (("qo_indptr", qo_indptr), ("kv_indptr", kv_indptr),
                              ("kv_indices", kv_indices), ("kv_len_arr", kv_len_arr)):
                if not torch.is_tensor(buf):
                    raise gpu_error(ValueError(f"{name} should be a torch.Tensor in cuda graph mode"))
        self._qo_indptr_buf = qo_indptr
        self._kv_indptr_buf = kv_indptr
        self._kv_indices_buf = kv_indices
        self._kv_len_arr_buf = kv_len_arr
        self._planned = False
        self._cost = (0.0, 0.0)

    def plan(
        self,
        qo_indptr: torch.Tensor,
        kv_indptr: torch.Tensor,
        kv_indices: torch.Tensor,
        kv_len_arr: torch.Tensor,
        num_heads: int,
        head_dim_ckv: int,
        head_dim_kpe: int,
        page_size: int,
        causal: bool,
        sm_scale: float,
        q_data_type: torch.dtype,
        kv_data_type: torch.dtype,
        use_profiler: bool = False,
    ) -> None:
        qo_host = [int(x) for x in qo_indptr.tolist()]
        lens_host = [int(x) for x in kv_len_arr.tolist()]
        batch = len(qo_host) - 1
        # every backend plans as fa2/fa3's MLA planner does (auto's choice on Hopper), which
        # refuses a float workspace short of its partials before it allocates anything
        allocations = mla_allocations(qo_host, batch, num_heads, head_dim_ckv)
        # its partials start at the workspace's first 16-byte boundary
        pad = -self._float_workspace_buffer.data_ptr() % 16
        need = pad + sum(size for buffer, _, size, _ in allocations if buffer == "float")
        if buffer_bytes(self._float_workspace_buffer) < need:
            names = [self._backend] if self._backend in ("fa2", "fa3") else ["fa3", "fa2"]
            reasons = [f"{name} MLA needs {need} float workspace bytes for partial outputs and LSE."
                       for name in names]
            raise gpu_error(ValueError(reasons[0] if len(names) == 1 else "No supported planned MLA backend: "
                                       + "; ".join(f"{n}: {r}" for n, r in zip(names, reasons, strict=True))))
        allocate(allocations, buffer_bytes(self._float_workspace_buffer) - pad)
        if self._use_cuda_graph:
            if batch + 1 != len(self._qo_indptr_buf):
                raise gpu_error(ValueError(
                    f"The batch size should be fixed in cudagraph mode: {batch} rows planned, "
                    f"{len(self._qo_indptr_buf) - 1} captured"
                ))
            if len(kv_indices) > len(self._kv_indices_buf):
                raise gpu_error(ValueError("The length of kv_indices exceeds the allocated buffer size."))
            self._qo_indptr_buf.copy_(qo_indptr)
            self._kv_indptr_buf.copy_(kv_indptr)
            self._kv_indices_buf[: len(kv_indices)].copy_(kv_indices)
            self._kv_len_arr_buf[: len(kv_len_arr)].copy_(kv_len_arr)
        else:
            self._qo_indptr_buf = _copy(qo_indptr, self.device)
            self._kv_indptr_buf = _copy(kv_indptr, self.device)
            self._kv_indices_buf = _copy(kv_indices, self.device)
            self._kv_len_arr_buf = _copy(kv_len_arr, self.device)
        self._batch_size = batch
        self._planned_query_shape = (qo_host[batch], num_heads)
        self._num_heads = num_heads
        self._head_dim_ckv = head_dim_ckv
        self._head_dim_kpe = head_dim_kpe
        self._page_size = page_size
        self._causal = bool(causal)
        self._cached_q_data_type = canonical_dtype(q_data_type)
        self._cached_kv_data_type = canonical_dtype(kv_data_type)
        self._planned = True

        pairs = sum(
            visible_keys(qo_host[r + 1] - qo_host[r], lens_host[r], self._causal, -1)
            for r in range(batch)
        )
        width = head_dim_ckv + head_dim_kpe
        q_el = element_size(self._cached_q_data_type)
        kv_el = element_size(self._cached_kv_data_type)
        rows = qo_host[-1]
        kv_tokens = sum(lens_host[r] for r in range(batch) if qo_host[r + 1] > qo_host[r])
        flops = 2.0 * pairs * num_heads * (width + head_dim_ckv)
        nbytes = rows * num_heads * (width + head_dim_ckv) * q_el + kv_tokens * width * kv_el
        self._cost = (flops, float(nbytes))

    def run(
        self, q_nope: torch.Tensor, q_pe: torch.Tensor, ckv_cache: torch.Tensor,
        kpe_cache: torch.Tensor, out: torch.Tensor | None = None, lse: torch.Tensor | None = None,
        return_lse: bool = False, profiler_buffer=None, kv_len: torch.Tensor | None = None,
        page_table: torch.Tensor | None = None, return_lse_base_on_e: bool = False,
        o_scale: float | None = None, *, ckv_scale=None, ckv_scale_arr=None, kpe_scale=None,
    ):
        if not self._planned:
            raise gpu_error(RuntimeError("plan() must be called before run()"))
        if kv_len is not None or page_table is not None:
            _not_supported("mla run(kv_len=, page_table=) (the trtllm-gen path)")
        if ckv_scale is not None or ckv_scale_arr is not None or kpe_scale is not None:
            _not_supported("mla run with fp8 latent scales")
        if q_nope.ndim != 3 or q_pe.ndim != 3:
            raise gpu_error(ValueError("split q tensors must have rank 3."))
        if q_nope.shape[:-1] != q_pe.shape[:-1]:
            raise gpu_error(ValueError("split q tensor shapes must match before the last axis."))
        for leaf, name in ((q_nope, "q_nope"), (q_pe, "q_pe")):
            if leaf.dtype != self._cached_q_data_type:
                raise gpu_error(ValueError(f"{name}.dtype={leaf.dtype} does not match the planned "
                                           f"q_data_type={self._cached_q_data_type}."))
        if (q_nope.shape[-1], q_pe.shape[-1]) != (self._head_dim_ckv, self._head_dim_kpe):
            raise gpu_error(ValueError("split q last dimensions do not match planned widths."))
        if tuple(q_nope.shape[:2]) != self._planned_query_shape:
            raise gpu_error(ValueError("q_nope rows and heads must match the planned query shape."))
        if out is None:
            out = torch.empty(q_nope.shape, dtype=self._cached_q_data_type, device=q_nope.device)
        if return_lse and lse is None:
            lse = torch.empty(q_nope.shape[:2], dtype=torch.float32, device=q_nope.device)
        out, lse = self._kernel(out, lse)
        return (out, lse) if return_lse else out
