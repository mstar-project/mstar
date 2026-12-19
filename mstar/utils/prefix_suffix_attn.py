"""Shared-prefix + ragged-suffix NoPE GQA attention with exact LSE merge.

Used by TLP's whole-table multi-row walks (``predict_table`` /
``predict_encoded_table``) where ``Q`` query rows share one table/column prefix
of length ``P`` and each row ``b`` has its own ragged suffix of length ``S_b``.

Because Nemotron-H uses NoPE (no positional rotation), every suffix token sees
the exact same unrotated prefix K/V with no causal mask:

  1. Prefix cross-attention (zero KV copy): all ``sum(S_b)`` ragged queries
     attend to ``(k_pfx [P, H_kv, D], v_pfx [P, H_kv, D])`` with ``causal=False``.
  2. Suffix causal self-attention: ragged ``(q, k_suf, v_suf)`` over
     ``cu_seqlens`` with ``causal=True``.
  3. Exact online-softmax merge via ``flashinfer.merge_state`` (log2 LSE).

On CPU or when FlashInfer is unavailable (or dtype is not fp16/bf16), falls back
to exact per-row ``F.scaled_dot_product_attention`` so unit tests verify parity
without a GPU.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

logger = logging.getLogger(__name__)

_WORKSPACE_BYTES = 32 * 1024 * 1024  # 32 MiB reusable FlashInfer workspace per device
_WRAPPERS: dict[torch.device, Any] = {}
_FLASHINFER_CHECKED = False
_FLASHINFER_MOD: Any | None = None


def _get_flashinfer() -> Any | None:
    global _FLASHINFER_CHECKED, _FLASHINFER_MOD
    if not _FLASHINFER_CHECKED:
        _FLASHINFER_CHECKED = True
        try:
            import flashinfer

            _FLASHINFER_MOD = flashinfer
        except Exception as exc:  # noqa: BLE001
            logger.debug("FlashInfer unavailable for prefix/suffix attention (%s); using SDPA fallback", exc)
            _FLASHINFER_MOD = None
    return _FLASHINFER_MOD


def _get_ragged_wrapper(device: torch.device) -> Any:
    wrapper = _WRAPPERS.get(device)
    if wrapper is None:
        fi = _get_flashinfer()
        workspace = torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device=device)
        wrapper = fi.BatchPrefillWithRaggedKVCacheWrapper(workspace, kv_layout="NHD")
        _WRAPPERS[device] = wrapper
    return wrapper


def _can_use_flashinfer(tensor: Tensor) -> bool:
    return (
        tensor.device.type == "cuda"
        and tensor.dtype in (torch.float16, torch.bfloat16)
        and _get_flashinfer() is not None
    )


def _sdpa_causal(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """Single-sequence causal GQA SDPA for ``q [L, H_q, D]``, ``k/v [L, H_kv, D]``."""
    n_rep = q.shape[1] // k.shape[1]
    qh = q.transpose(0, 1).unsqueeze(0)
    kh = k.transpose(0, 1).repeat_interleave(n_rep, dim=0).unsqueeze(0)
    vh = v.transpose(0, 1).repeat_interleave(n_rep, dim=0).unsqueeze(0)
    out = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True)
    return out.squeeze(0).transpose(0, 1).contiguous()


def _sdpa_prefix_suffix(
    q: Tensor,
    k_suf: Tensor,
    v_suf: Tensor,
    k_pfx: Tensor | None,
    v_pfx: Tensor | None,
    suffix_lens: list[int],
) -> Tensor:
    """Exact per-row SDPA fallback for ragged suffixes attending to a shared prefix."""
    n_rep = q.shape[1] // k_suf.shape[1]
    has_pfx = k_pfx is not None and v_pfx is not None and k_pfx.shape[0] > 0
    pfx_len = int(k_pfx.shape[0]) if has_pfx else 0
    if has_pfx:
        kp_h = k_pfx.transpose(0, 1).repeat_interleave(n_rep, dim=0)  # [H_q, P, D]
        vp_h = v_pfx.transpose(0, 1).repeat_interleave(n_rep, dim=0)

    outs: list[Tensor] = []
    offset = 0
    for s_len in suffix_lens:
        end = offset + s_len
        qr = q[offset:end].transpose(0, 1).unsqueeze(0)  # [1, H_q, S, D]
        kr = k_suf[offset:end].transpose(0, 1).repeat_interleave(n_rep, dim=0)
        vr = v_suf[offset:end].transpose(0, 1).repeat_interleave(n_rep, dim=0)
        if has_pfx:
            k_all = torch.cat([kp_h, kr], dim=1).unsqueeze(0)
            v_all = torch.cat([vp_h, vr], dim=1).unsqueeze(0)
            # Every suffix query sees all P prefix tokens + causal slice of its own suffix.
            mask = torch.ones((s_len, pfx_len + s_len), dtype=torch.bool, device=q.device)
            mask[:, pfx_len:] = torch.ones((s_len, s_len), dtype=torch.bool, device=q.device).tril()
            o = F.scaled_dot_product_attention(qr, k_all, v_all, attn_mask=mask)
        else:
            o = F.scaled_dot_product_attention(qr, kr.unsqueeze(0), vr.unsqueeze(0), is_causal=True)
        outs.append(o.squeeze(0).transpose(0, 1))
        offset = end
    return torch.cat(outs, dim=0).contiguous()


@torch.compiler.disable
def prefill_prefix_attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """Causal NoPE GQA prefill for one prefix sequence ``[P, H, D]``."""
    if _can_use_flashinfer(q):
        fi = _get_flashinfer()
        return fi.single_prefill_with_kv_cache(
            q.contiguous(), k.contiguous(), v.contiguous(), causal=True, kv_layout="NHD",
        )
    return _sdpa_causal(q, k, v)


class PrefixSuffixAttnPlan:
    """Per-microbatch attention plan reused across all attention layers of a forward pass."""

    def __init__(
        self,
        suffix_lens: list[int],
        *,
        wrapper: Any | None = None,
    ) -> None:
        self.suffix_lens = suffix_lens
        self._wrapper = wrapper

    @classmethod
    @torch.compiler.disable
    def prepare(
        cls,
        suffix_lens: list[int],
        *,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> PrefixSuffixAttnPlan:
        """Plan FlashInfer's ragged causal suffix kernel once for the whole layer stack."""
        if device.type == "cuda" and dtype in (torch.float16, torch.bfloat16):
            fi = _get_flashinfer()
            if fi is not None:
                cu = [0]
                for s in suffix_lens:
                    cu.append(cu[-1] + s)
                indptr = torch.tensor(cu, dtype=torch.int32, device="cpu")
                wrapper = _get_ragged_wrapper(device)
                wrapper.plan(
                    indptr,
                    indptr,
                    num_qo_heads,
                    num_kv_heads,
                    head_dim,
                    causal=True,
                    q_data_type=dtype,
                )
                return cls(suffix_lens, wrapper=wrapper)
        return cls(suffix_lens, wrapper=None)

    @torch.compiler.disable
    def run(
        self,
        q: Tensor,
        k_suf: Tensor,
        v_suf: Tensor,
        k_pfx: Tensor | None,
        v_pfx: Tensor | None,
    ) -> Tensor:
        """Attend ragged suffix ``q/k_suf/v_suf [N_tok, H, D]`` over shared ``k_pfx/v_pfx [P, H_kv, D]``."""
        if self._wrapper is None:
            return _sdpa_prefix_suffix(q, k_suf, v_suf, k_pfx, v_pfx, self.suffix_lens)

        fi = _get_flashinfer()
        qc = q.contiguous()
        kc = k_suf.contiguous()
        vc = v_suf.contiguous()
        if k_pfx is None or v_pfx is None or k_pfx.shape[0] == 0:
            return self._wrapper.run(qc, kc, vc)

        # FlashInfer single_prefill and BatchPrefillWithRaggedKVCacheWrapper both
        # default to log2 LSE, which merge_state combines in one fused CUDA kernel.
        out_pfx, lse_pfx = fi.single_prefill_with_kv_cache(
            qc, k_pfx, v_pfx, causal=False, kv_layout="NHD", return_lse=True,
        )
        out_suf, lse_suf = self._wrapper.run(qc, kc, vc, return_lse=True)
        out, _ = fi.merge_state(out_pfx, lse_pfx, out_suf, lse_suf)
        return out
