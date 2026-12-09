"""``fused_add_rms_norm`` sweep: FlashInfer's ROCm fork against M*'s 2-D tile Triton kernel
over its knob space, timed from a captured HIP/CUDA graph and checked against an fp32
single-rounding reference.

    python -m benchmark.kernels.sweep fused_add_rms_norm --dtype bfloat16 --shape hidden=2048 --out ~/kernel-tables
"""

from __future__ import annotations

import itertools
import math

import torch

from benchmark.kernels.sweep import BucketResult
from benchmark.kernels.timing import time_graph
from mstar.engine.resources.rms_norm.rocm import FUSED_ADD_RMS_NORM, _flashinfer_norm
from mstar.kernels import Choice, TableEntry
from mstar.platforms import current_platform

DEFAULT_BUCKETS = (1, 4, 16, 64, 128, 512, 2048)
DEFAULT = Choice("flashinfer")
EPS = 1e-6

_KNOB_KEYS = ("elems_per_thread", "rows_per_program", "waves_per_eu")
_FULL_SPACE = {
    "elems_per_thread": (2, 4, 8, 16, 32),
    "rows_per_program": (1, 2, 4, 8),
    "waves_per_eu": (0, 1, 2, 4),
}
_QUICK_SPACE = {
    "elems_per_thread": (2, 8, 16),
    "rows_per_program": (1, 2, 4),
    "waves_per_eu": (0, 4),
}


def candidates(quick: bool = False) -> list[Choice]:
    """Candidate choices for ``fused_add_rms_norm`` on this platform."""
    space = _QUICK_SPACE if quick else _FULL_SPACE
    waves = space["waves_per_eu"] if current_platform.is_rocm() else (0,)
    found: list[Choice] = [DEFAULT]
    for ept, rpp, wpe in itertools.product(space["elems_per_thread"], space["rows_per_program"], waves):
        cfg = {"elems_per_thread": ept, "rows_per_program": rpp, "waves_per_eu": wpe}
        found.append(Choice("triton", cfg))
    return found


def _ref_single_round(h: torch.Tensor, r: torch.Tensor, w: torch.Tensor, gemma: bool = True):
    total = h.float() + r.float()
    wf = w.float() + 1.0 if gemma else w.float()
    normed = total * torch.rsqrt(total.square().mean(dim=-1, keepdim=True) + EPS) * wf
    return normed.to(h.dtype), total.to(r.dtype)


class FusedAddRmsNormSweep:
    default_buckets = DEFAULT_BUCKETS

    def __init__(self, shape, dtype, device, quick: bool = False):
        self.hidden = int(shape["hidden"])
        self.dtype = dtype
        self.device = device
        self.quick = quick
        self.gemma = True
        self.provenance = {"gemma": self.gemma}

    def _run_choice(self, choice: Choice, h: torch.Tensor, r: torch.Tensor, w: torch.Tensor) -> None:
        if choice.impl == "flashinfer":
            norm = _flashinfer_norm()
            fused = norm.gemma_fused_add_rmsnorm if self.gemma else norm.fused_add_rmsnorm
            fused(h, r, w, EPS)
            return
        from mstar.kernels.triton import norm as triton_norm

        triton_norm.fused_add_rms_norm(h, r, w, EPS, self.gemma, choice.config or triton_norm.DEFAULT_KNOBS)

    def _score(
        self, choice: Choice, h0: torch.Tensor, r0: torch.Tensor, w: torch.Tensor,
        ref_h: torch.Tensor, ref_r: torch.Tensor,
    ) -> float:
        tol = FUSED_ADD_RMS_NORM.impl(choice.impl).tolerance
        h, r = h0.clone(), r0.clone()
        try:
            self._run_choice(choice, h, r, w)
            torch.cuda.synchronize()
        except Exception as exc:  # noqa: BLE001
            print(f"#   {choice.describe()}: {type(exc).__name__}: {str(exc).splitlines()[0][:140]}", flush=True)
            return math.nan
        # residual must match fp32-sum rounded once bit-for-bit, and hidden within single-rounding tolerance
        if not torch.equal(r, ref_r) or tol.error(h, ref_h) > 1.0:
            return math.nan
        rel = float((h.float() - ref_h.float()).norm() / ref_h.float().norm())
        if rel >= 1e-4:
            return math.nan
        ht, rt = h0.clone(), r0.clone()
        try:
            return time_graph(lambda: self._run_choice(choice, ht, rt, w), replays=30)
        except Exception as exc:  # noqa: BLE001
            print(f"#   {choice.describe()}: {type(exc).__name__}: {str(exc).splitlines()[0][:140]}", flush=True)
            return math.nan

    def run_bucket(self, m: int, current: Choice | None) -> BucketResult:
        gen = torch.Generator(device=self.device).manual_seed(m + self.hidden)
        h0 = torch.randn(m, self.hidden, dtype=self.dtype, device=self.device, generator=gen)
        r0 = torch.randn(m, self.hidden, dtype=self.dtype, device=self.device, generator=gen) * 4
        w = torch.randn(self.hidden, dtype=self.dtype, device=self.device, generator=gen) * 0.5
        ref_h, ref_r = _ref_single_round(h0, r0, w, self.gemma)

        current = current or DEFAULT
        cands = candidates(quick=self.quick)
        all_choices = {c.describe(): c for c in (*cands, DEFAULT, current)}
        times = {key: self._score(c, h0, r0, w, ref_h, ref_r) for key, c in all_choices.items()}

        passed = {c.describe(): times[c.describe()] for c in cands if not math.isnan(times[c.describe()])}
        best_key = min(passed, key=passed.get) if passed else None
        impl_us: dict[str, float] = {}
        for c in cands:
            t = passed.get(c.describe())
            if t is not None and (c.impl not in impl_us or t < impl_us[c.impl]):
                impl_us[c.impl] = t
        return BucketResult(
            bucket=m,
            current=current,
            current_us=times[current.describe()],
            default_us=times[DEFAULT.describe()],
            best=all_choices[best_key] if best_key is not None else None,
            best_us=passed[best_key] if best_key is not None else math.nan,
            impl_us=impl_us,
            timed=len(passed),
            rejected=len(cands) - len(passed),
        )

    def check(self, entry: TableEntry) -> None:
        for _, choice in entry.rows:
            if choice.impl == "triton" and choice.config is not None:
                missing = set(_KNOB_KEYS) - set(choice.config)
                if missing:
                    raise ValueError(f"triton norm config lacks {sorted(missing)}")
                if not all(type(choice.config[k]) is int for k in _KNOB_KEYS):
                    raise ValueError(f"triton norm config values must be ints: {dict(choice.config)}")
