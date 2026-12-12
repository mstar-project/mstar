"""The parity bar a kernel meets against its op's reference.

The reference runs on the CPU in fp64 (``reference_outputs``), and a kernel's
output is compared with it under the op's ``Tolerance`` (from
``mstar.kernels.registry``):

- ``rounded_once``: the kernel computes in fp32 or wider and rounds each
  output once, to nearest even. Every element is within one ulp of the fp64
  result rounded to the output dtype, and the relative norm distance from
  that rounded result stays under ``rel_norm``. A truncating store, half an
  ulp off on average, fails the norm bound though each element passes.
- ``accumulated``: a long fp32 reduction rounded once (a GEMM), where the
  summation order moves results by more than an ulp: each element within
  ``rtol * max |ref| + atol`` (and optionally ``rel_norm``).
- ``exact``: bit for bit, for kernels that claim it.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import Any

import torch

from mstar.kernels.registry import Tolerance


@dataclasses.dataclass(frozen=True)
class Comparison:
    """How one output compares with the reference."""

    ok: bool
    numel: int
    # elements outside the elementwise bound
    mismatched: int
    max_abs: float
    # in ulps of the output dtype, for rounded_once
    max_ulps: float
    rel_norm: float

    def summary(self) -> str:
        verdict = "ok" if self.ok else "FAIL"
        return (
            f"{verdict}: {self.mismatched}/{self.numel} outside the bound, max abs {self.max_abs:.3g}, "
            f"max {self.max_ulps:.2f} ulp, rel norm {self.rel_norm:.2e}"
        )


def ulp(values: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """The spacing of ``dtype`` at each of ``values`` (fp64), the gap one
    rounding can open."""
    finfo = torch.finfo(dtype)
    _, exponent = torch.frexp(values.abs())
    spacing = torch.ldexp(torch.full_like(values, finfo.eps), exponent - 1)
    # zero and the subnormal range share the smallest subnormal's spacing
    subnormal = finfo.eps * finfo.tiny
    return torch.where(values == 0, torch.full_like(values, subnormal), spacing.clamp_min(subnormal))


def compare(
    out: torch.Tensor,
    ref: torch.Tensor,
    tol: Tolerance,
    *,
    expected_dtype: torch.dtype | None = None,
) -> Comparison:
    """``out``, a kernel's output, against ``ref``, the reference's in fp64."""
    if out.shape != ref.shape:
        raise ValueError(f"output shape {tuple(out.shape)} != reference {tuple(ref.shape)}")
    if expected_dtype is not None and out.dtype != expected_dtype:
        raise ValueError(f"output dtype {out.dtype} != expected {expected_dtype}")
    if out.dtype.is_complex or ref.dtype.is_complex:
        raise ValueError(f"complex dtype ({out.dtype}, {ref.dtype}) is not supported")
    numel = out.numel()
    if numel == 0:
        return Comparison(True, 0, 0, 0.0, 0.0, 0.0)
    if not out.dtype.is_floating_point:
        got_i = out.detach().to("cpu")
        ref_i = ref.detach().to("cpu")
        if ref_i.dtype.is_floating_point:
            ref64 = ref_i.to(torch.float64)
            if got_i.dtype == torch.bool:
                in_range = (ref64 == 0.0) | (ref64 == 1.0)
                equal = in_range & (got_i.to(torch.float64) == ref64)
                safe_ref = None
            else:
                info = torch.iinfo(got_i.dtype)
                in_range = torch.isfinite(ref64) & (ref64 == ref64.trunc()) & (ref64 >= info.min)
                in_range = in_range & (ref64 < float(1 << 63) if got_i.dtype == torch.int64 else ref64 <= info.max)
                safe_ref = torch.where(in_range, ref64, torch.zeros_like(ref64)).to(got_i.dtype)
                equal = in_range & (got_i == safe_ref)
            mismatched = int((~equal).sum())
            if mismatched == 0:
                max_abs = 0.0
            else:
                diff = (got_i.to(torch.float64) - ref64).abs()
                if not bool(torch.isfinite(diff).all()):
                    max_abs = float("inf")
                else:
                    diff_f = float(diff.max())
                    if diff_f > 0.0 or safe_ref is None:
                        max_abs = diff_f
                    else:
                        max_abs = float((got_i.to(torch.int64) - safe_ref.to(torch.int64)).abs().max())
            return Comparison(mismatched == 0, numel, mismatched, max_abs, 0.0, 0.0)
        if got_i.dtype == torch.bool and ref_i.dtype != torch.bool:
            equal = ((ref_i == 0) | (ref_i == 1)) & (got_i.to(ref_i.dtype) == ref_i)
        elif ref_i.dtype == torch.bool and got_i.dtype != torch.bool:
            equal = ((got_i == 0) | (got_i == 1)) & (got_i == ref_i.to(got_i.dtype))
        else:
            equal = got_i == ref_i
        mismatched = int((~equal).sum())
        if mismatched == 0:
            max_abs = 0.0
        elif torch.bool in (got_i.dtype, ref_i.dtype):
            max_abs = 1.0
        else:
            diff_f = float((got_i.to(torch.float64) - ref_i.to(torch.float64)).abs().max())
            diff_i = float((got_i.to(torch.int64) - ref_i.to(torch.int64)).abs().max())
            max_abs = diff_f if diff_f > 0.0 else diff_i
        return Comparison(mismatched == 0, numel, mismatched, max_abs, 0.0, 0.0)
    got = out.detach().to("cpu", torch.float64)
    ref = ref.detach().to("cpu", torch.float64)
    # the best the output dtype can hold
    rounded = ref.to(out.dtype).to(torch.float64)
    err = (got - rounded).abs()
    finite = torch.isfinite(rounded) & torch.isfinite(got)
    same_nonfinite = (got == rounded) | (torch.isnan(got) & torch.isnan(rounded))
    nonfinite = int((~finite & ~same_nonfinite).sum())
    err = torch.where(finite, err, torch.zeros_like(err))
    max_abs = float(err.max())
    ulps = err / ulp(rounded, out.dtype)
    max_ulps = float(ulps.max())
    # against the rounded reference: a correctly rounded output sits at zero
    # and a truncating store near half an ulp per element
    zero = torch.zeros_like(rounded)
    ref_norm = float(torch.linalg.vector_norm(torch.where(finite, rounded, zero)))
    rel_norm = float(torch.linalg.vector_norm(torch.where(finite, got - rounded, zero))) / max(
        ref_norm, torch.finfo(torch.float64).tiny,
    )
    if tol.kind == "exact":
        bad = (got != rounded) & finite
    elif tol.kind == "rounded_once":
        bad = ulps > 1.0
    else:
        max_ref = float(torch.where(finite, ref.abs(), zero).max())
        bound = tol.rtol * max_ref + tol.atol
        bad = err > bound
    mismatched = int(bad.sum()) + nonfinite
    ok = mismatched == 0 and (tol.rel_norm is None or rel_norm <= tol.rel_norm)
    return Comparison(ok, numel, mismatched, max_abs, max_ulps, rel_norm)


def _to_fp64_cpu(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        target = torch.float64 if value.dtype.is_floating_point else value.dtype
        return value.detach().to(device="cpu", dtype=target, copy=True)
    if isinstance(value, (list, tuple)):
        return type(value)(_to_fp64_cpu(v) for v in value)
    return value


def _clone_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, (list, tuple)):
        return type(value)(_clone_value(v) for v in value)
    return value


def expected_dtypes(
    reference: Callable[..., Any], args: Sequence[Any], mutated: Sequence[int] = (),
) -> list[torch.dtype]:
    """Output dtypes ``reference`` produces for ``args`` at their actual dtypes."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    mode = FakeTensorMode()

    def to_fake(value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            return mode.from_tensor(value)
        if isinstance(value, (list, tuple)):
            return type(value)(to_fake(v) for v in value)
        return value

    try:
        with mode:
            fake_args = [to_fake(a) for a in args]
            result = reference(*fake_args)
            return [t.dtype for t in [*as_tensors(result), *(fake_args[i] for i in mutated)]]
    except Exception:  # noqa: BLE001  fall back to evaluating on real clones
        real_args = [_clone_value(a) for a in args]
        result = reference(*real_args)
        return [t.dtype for t in [*as_tensors(result), *(real_args[i] for i in mutated)]]


def reference_outputs(
    reference: Callable[..., Any], args: Sequence[Any], mutated: Sequence[int] = (),
) -> list[torch.Tensor]:
    """Run ``reference`` on fp64 CPU copies of ``args``: its returned tensors,
    then the arguments at the ``mutated`` positions after the call."""
    args64 = [_to_fp64_cpu(a) for a in args]
    result = reference(*args64)
    return [*as_tensors(result), *(args64[i] for i in mutated)]


def as_tensors(result: Any) -> list[torch.Tensor]:
    if result is None:
        return []
    if isinstance(result, torch.Tensor):
        return [result]
    return [t for t in result if isinstance(t, torch.Tensor)]
