"""Stand-in for FlashInfer's attention-state merge (a prompt sink's two passes, `prompt_sink.py`)."""

from __future__ import annotations

import torch

from mstar_sim import clock


@clock.kernel_fn("flashinfer.merge_state",
                 cost=lambda v_a, s_a, v_b, s_b: (6.0 * v_a.numel(),
                                                  3.0 * v_a.numel() * v_a.element_size() + 3.0 * s_a.numel() * 4))
def merge_state(v_a: torch.Tensor, s_a: torch.Tensor, v_b: torch.Tensor, s_b: torch.Tensor):
    """Two attention outputs over disjoint keys merged on their log-sum-exps: the
    merged output, ``v_a``'s shape and dtype, and its log-sum-exp, ``s_a``'s."""
    if v_a.shape != v_b.shape or s_a.shape != s_b.shape or v_a.shape[:2] != s_a.shape:
        raise ValueError(f"merge_state: v {tuple(v_a.shape)} / {tuple(v_b.shape)}, s {tuple(s_a.shape)} / "
                         f"{tuple(s_b.shape)}")
    return torch.empty_like(v_a), torch.empty_like(s_a)
