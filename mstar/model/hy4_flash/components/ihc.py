"""Identity hyper-connections (iHC): the residual stream is ``hc_mult`` parallel streams, which each block reads as a
learned mix and writes back with a learned per-stream gain. DeepSeek-V4's mHC without its Sinkhorn mixing of the
streams themselves. All of it runs in fp32, as the reference does, whatever the engine's autocast. Parameter names
follow the checkpoint's (``hc_attn_layer.hc_pre.hc_fn``, ``hc_head.hc_head_fn``)."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def _inv_rms(flat: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.rsqrt(flat.square().mean(-1, keepdim=True) + eps)


def _fp32(*shape: int) -> nn.Parameter:
    return nn.Parameter(torch.zeros(*shape, dtype=torch.float32), requires_grad=False)


class HyperConnection(nn.Module):
    """One block's read and write gains: ``(post, x) = hc(streams)``, with ``streams (T, m, D)``, ``x (T, D)`` the
    block's input in the streams' dtype and ``post (T, m)`` fp32, the gain `merge` writes the block's output back
    with."""

    def __init__(self, hc_mult: int, hidden_size: int, *, norm_eps: float, hc_eps: float, magnitude: float):
        super().__init__()
        self.hc_mult, self.norm_eps, self.hc_eps, self.magnitude = hc_mult, norm_eps, hc_eps, magnitude
        self.hc_fn = _fp32(2 * hc_mult, hc_mult * hidden_size)
        self.hc_base = _fp32(2 * hc_mult)
        self.hc_scale = _fp32(2)

    def forward(self, streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.hc_mult
        with torch.autocast(streams.device.type, enabled=False):
            flat = streams.flatten(-2).float()
            mixes = F.linear(flat, self.hc_fn) * _inv_rms(flat, self.norm_eps)
            pre = torch.sigmoid(mixes[:, :m] * self.hc_scale[0] + self.hc_base[:m]) + self.hc_eps
            post = self.magnitude * torch.sigmoid(mixes[:, m:] * self.hc_scale[1] + self.hc_base[m:]) + self.hc_eps
            x = (pre.unsqueeze(-1) * streams).sum(dim=1)
        return post, x.to(streams.dtype)


class HCSite(nn.Module):
    """A block's hyper-connection under the checkpoint's ``hc_<site>_layer.hc_pre``."""

    def __init__(self, config):
        super().__init__()
        self.hc_pre = HyperConnection(config.hc_mult, config.hidden_size, norm_eps=config.rms_norm_eps,
                                      hc_eps=config.hc_eps, magnitude=config.hc_magnitude)

    def forward(self, streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.hc_pre(streams)


def merge(post: torch.Tensor, y: torch.Tensor, streams: torch.Tensor) -> torch.Tensor:
    """``streams + post * y``: the block's output ``y (T, D)`` written back into every stream, in fp32."""
    with torch.autocast(streams.device.type, enabled=False):
        return (post.unsqueeze(-1) * y.float().unsqueeze(1) + streams.float()).to(streams.dtype)


class HyperHead(nn.Module):
    """The streams' final collapse into one hidden state, before the model's norm."""

    def __init__(self, config):
        super().__init__()
        m, d = config.hc_mult, config.hidden_size
        self.norm_eps, self.hc_eps = config.rms_norm_eps, config.hc_eps
        self.hc_head_fn = _fp32(m, m * d)
        self.hc_head_base = _fp32(m)
        self.hc_head_scale = _fp32(1)

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        with torch.autocast(streams.device.type, enabled=False):
            flat = streams.flatten(-2).float()
            mixes = F.linear(flat, self.hc_head_fn) * _inv_rms(flat, self.norm_eps)
            pre = torch.sigmoid(mixes * self.hc_head_scale + self.hc_head_base) + self.hc_eps
            out = (pre.unsqueeze(-1) * streams).sum(dim=1)
        return out.to(streams.dtype)
