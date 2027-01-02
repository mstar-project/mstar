"""``decode_gemm`` sweep: cold-weight HIP/CUDA graph timing for ROCm decode linears
and gated gate/up projections over hipBLASLt, AITER ``wvSpltK``, Triton split-K GEMV
(FMA and dot families), and tuned hipBLASLt solutions (``aiter.hipb_findallsols``).

    python -m benchmark.kernels.sweep decode_gemm --dtype bfloat16 --shape N=4096,K=4096,gated=0 --out ~/kernel-tables
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable

import torch
import torch.nn.functional as F

from benchmark.kernels.sweep import BucketResult, merge_runs
from mstar.kernels import Choice, TableEntry, rocm_gemm
from mstar.kernels.rocm_gemm import (
    AITER_MAX_ROWS,
    DECODE_GEMM,
    DECODE_GEMV_MAX_ROWS,
    IMPLS,
    aiter_default_applies,
    aiter_fits,
)
from mstar.kernels.table import Rows
from mstar.platforms import current_platform

DEFAULT_BUCKETS = (1, 2, 4, 8, 16, 32, 48, 64)
# Weight pool size per replay to evict the memory-side cache (MALL/L2)
COLD_WEIGHT_BYTES = 320 << 20
MAX_WEIGHT_COPIES = 64
RERANK_SOLUTIONS = 16

FMA_SPACE = {
    "block_n": (2, 4, 8, 16, 32),
    "block_k": (256, 512, 1024, 2048, 4096),
    "num_warps": (1, 2, 4, 8),
    "split_k": (1, 2, 4),
    "xcd_remap": (False, True),
    "waves_per_eu": (0, 2),
}
DOT_SPACE = {
    "block_n": (16, 32, 64),
    "block_k": (64, 128, 256, 512),
    "num_warps": (2, 4, 8),
    "split_k": (1, 2, 4, 8),
    "xcd_remap": (False, True),
    "waves_per_eu": (0, 2),
    "num_stages": (1, 2),
}
QUICK_FMA_SPACE = {
    "block_n": (4, 16),
    "block_k": (512, 1024),
    "num_warps": (2, 4),
    "split_k": (1, 4),
    "xcd_remap": (False, True),
    "waves_per_eu": (0,),
}
QUICK_DOT_SPACE = {
    "block_n": (16, 32),
    "block_k": (128, 256),
    "num_warps": (4,),
    "split_k": (1, 4),
    "xcd_remap": (True,),
    "waves_per_eu": (0,),
    "num_stages": (1,),
}


def triton_candidates(warp_size: int, k: int, quick: bool = False) -> list[dict]:
    """Valid Triton GEMV knob combinations across FMA and matrix-core dot families."""
    fma = QUICK_FMA_SPACE if quick else FMA_SPACE
    dot = QUICK_DOT_SPACE if quick else DOT_SPACE
    found: list[dict] = []
    for bn, bk, nw, sk, xcd, wpe in itertools.product(
        fma["block_n"], fma["block_k"], fma["num_warps"], fma["split_k"], fma["xcd_remap"], fma["waves_per_eu"],
    ):
        per_thread = bn * bk / (nw * warp_size)
        if 8 <= per_thread <= 64 and sk <= -(-k // bk):
            found.append({
                "block_n": bn, "block_k": bk, "num_warps": nw, "split_k": sk,
                "xcd_remap": xcd, "waves_per_eu": wpe, "use_dot": False, "num_stages": 1,
            })
    for bn, bk, nw, sk, xcd, wpe, stages in itertools.product(
        dot["block_n"], dot["block_k"], dot["num_warps"], dot["split_k"],
        dot["xcd_remap"], dot["waves_per_eu"], dot["num_stages"],
    ):
        per_thread = bn * bk / (nw * warp_size)
        if 4 <= per_thread <= 64 and sk <= -(-k // bk):
            found.append({
                "block_n": bn, "block_k": bk, "num_warps": nw, "split_k": sk,
                "xcd_remap": xcd, "waves_per_eu": wpe, "use_dot": True, "num_stages": stages,
            })
    return found


def _weight_ring(
    w: torch.Tensor, nbytes: int = COLD_WEIGHT_BYTES, max_copies: int = MAX_WEIGHT_COPIES,
) -> list[torch.Tensor]:
    copies = max(1, min(max_copies, -(-nbytes // (w.numel() * w.element_size()))))
    return [w] + [w.clone() for _ in range(copies - 1)]


def _time_ring(fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], x: torch.Tensor, weights: list[torch.Tensor],
               calls: int | None = None, replays: int = 3) -> float:
    """Minimum GPU us per call over ``replays`` captured graph runs cycling ``weights``."""
    n_calls = calls or len(weights)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for w in weights[: min(3, len(weights))]:
            fn(x, w)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(n_calls):
            fn(x, weights[i % len(weights)])
    graph.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(replays):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        graph.replay()
        e1.record()
        e1.synchronize()
        times.append(e0.elapsed_time(e1) * 1000.0 / n_calls)
    return min(times)


def _reference(x: torch.Tensor, w: torch.Tensor, gated: bool) -> torch.Tensor:
    out = x.float() @ w.float().T
    if gated:
        gate, up = out.chunk(2, dim=-1)
        return F.silu(gate) * up
    return out


class DecodeGemmSweep:
    default_buckets = DEFAULT_BUCKETS

    def __init__(self, shape, dtype, device, quick: bool = False):
        self.n = int(shape["N"])
        self.k = int(shape["K"])
        self.gated = int(shape["gated"])
        if self.gated not in (0, 1):
            raise SystemExit(f"decode_gemm shape 'gated' must be 0 or 1, got {self.gated}")
        if self.gated and self.n % 2:
            raise SystemExit(f"gated decode_gemm requires even N, got {self.n}")
        self.dtype = dtype
        self.device = device
        self.quick = quick
        self.warp_size = current_platform.warp_size(device)
        stack = rocm_gemm._stack() if not self.gated and dtype == torch.bfloat16 else None
        self.provenance = {"stack": stack} if stack else {}
        self._compiled_silu_mul = None

    def _silu_mul(self):
        if self._compiled_silu_mul is None:
            def act(gate_up: torch.Tensor) -> torch.Tensor:
                gate, up = gate_up.chunk(2, dim=-1)
                return F.silu(gate) * up

            self._compiled_silu_mul = torch.compile(act, dynamic=False)
        return self._compiled_silu_mul

    def _fn_for(self, choice: Choice) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
        from mstar.kernels.triton import gemv as triton_gemv

        if choice.impl == "hipblaslt":
            return F.linear
        if choice.impl == "aiter":
            return lambda x, w: torch.ops.mstar.skinny_gemm(x, w, None)
        if choice.impl == "triton":
            knobs = {**triton_gemv.DEFAULT_KNOBS, **(choice.config or {})}
            return lambda x, w, knobs=knobs: triton_gemv.decode_gemv(x, w, None, knobs=knobs)
        if choice.impl == "hipblaslt_tuned":
            sol = int((choice.config or {})["solution"])
            return lambda x, w: rocm_gemm._aiter_hipb()(x, w.t(), sol)
        if choice.impl == "fused":
            knobs = {**triton_gemv.DEFAULT_KNOBS, **(choice.config or {})}
            return lambda x, w, knobs=knobs: triton_gemv.decode_gemv_silu_mul(x, w, knobs=knobs)
        if choice.impl == "unfused":
            act = self._silu_mul()
            return lambda x, w, act=act: act(F.linear(x, w))
        raise ValueError(f"unknown decode_gemm impl {choice.impl!r}")

    def _score(self, choice: Choice, x: torch.Tensor, weights: list[torch.Tensor], ref: torch.Tensor) -> float:
        tol = DECODE_GEMM.impl(choice.impl).tolerance
        fn = self._fn_for(choice)
        try:
            out = fn(x, weights[0])
            torch.cuda.synchronize()
            if tol.error(out, ref) > 1.0:
                return math.nan
            return _time_ring(fn, x, weights)
        except Exception:  # noqa: BLE001
            torch.cuda.synchronize()
            return math.nan

    def _best_hipblaslt_tuned(
        self, x: torch.Tensor, weights: list[torch.Tensor], ref: torch.Tensor,
    ) -> tuple[Choice | None, float]:
        if not self.provenance.get("stack"):
            return None, math.nan
        import aiter

        sols = aiter.hipb_findallsols(x, weights[0].t())
        quick_weights = weights[: min(8, len(weights))]
        ranked: list[tuple[float, int]] = []
        for sol in sols:
            try:
                us = _time_ring(lambda a, b, s=sol: aiter.hipb_mm(a, b.t(), s), x, quick_weights, calls=8, replays=1)
                ranked.append((us, int(sol)))
            except Exception:  # noqa: BLE001
                torch.cuda.synchronize()
        ranked.sort()
        tol = DECODE_GEMM.impl("hipblaslt_tuned").tolerance
        best_choice, best_us = None, math.nan
        for _, sol in ranked[:RERANK_SOLUTIONS]:
            choice = Choice("hipblaslt_tuned", {"solution": sol})
            try:
                out = aiter.hipb_mm(x, weights[0].t(), sol)
                torch.cuda.synchronize()
                if tol.error(out, ref) > 1.0:
                    continue
                us = _time_ring(lambda a, b, s=sol: aiter.hipb_mm(a, b.t(), s), x, weights)
            except Exception:  # noqa: BLE001
                torch.cuda.synchronize()
                continue
            if math.isnan(best_us) or us < best_us:
                best_choice, best_us = choice, us
        return best_choice, best_us

    def _default_choice(self, m: int) -> Choice:
        if self.gated:
            return Choice("unfused")
        if aiter_default_applies(m, self.n, self.k, dtype=self.dtype, device=self.device, has_bias=False):
            return Choice("aiter")
        return Choice("hipblaslt")

    def run_bucket(self, m: int, current: Choice | None) -> BucketResult:
        gen = torch.Generator(device=self.device).manual_seed(m + self.n + self.k)
        x = torch.randn(m, self.k, dtype=self.dtype, device=self.device, generator=gen)
        w_raw = torch.randn(self.n, self.k, dtype=self.dtype, device=self.device, generator=gen)
        w = (w_raw * (self.k**-0.5)).contiguous()
        weights = _weight_ring(w)
        ref = _reference(x, w, bool(self.gated))

        default = self._default_choice(m)
        current = current or default
        # A generic table lookup can return the next larger bucket's solution or
        # one from another stack. Only benchmark a solution the runtime would use.
        if (
            current.impl == "hipblaslt_tuned"
            and rocm_gemm._decode_solution(m, self.n, self.k, self.dtype, self.device) is None
        ):
            current = Choice("hipblaslt")
        impl_us: dict[str, float] = {}
        best: Choice | None = None
        best_us = math.nan
        timed = rejected = 0

        def consider(choice: Choice, us: float) -> None:
            nonlocal best, best_us, timed, rejected
            if math.isnan(us):
                rejected += 1
                return
            timed += 1
            if choice.impl not in impl_us or us < impl_us[choice.impl]:
                impl_us[choice.impl] = us
            if math.isnan(best_us) or us < best_us:
                best, best_us = choice, us

        if self.gated:
            base = Choice("unfused")
            base_us = self._score(base, x, weights, ref)
            consider(base, base_us)
            if m <= DECODE_GEMV_MAX_ROWS:
                for knobs in triton_candidates(self.warp_size, self.k, quick=self.quick):
                    c = Choice("fused", knobs)
                    consider(c, self._score(c, x, weights, ref))
            default_us = base_us
        else:
            hip_choice = Choice("hipblaslt")
            hip_us = self._score(hip_choice, x, weights, ref)
            consider(hip_choice, hip_us)
            aiter_us = math.nan
            if rocm_gemm._have_aiter() and aiter_fits(m, self.n, self.k, bias_is_none=True, max_rows=AITER_MAX_ROWS):
                aiter_choice = Choice("aiter")
                aiter_us = self._score(aiter_choice, x, weights, ref)
                consider(aiter_choice, aiter_us)
            if m <= DECODE_GEMV_MAX_ROWS:
                for knobs in triton_candidates(self.warp_size, self.k, quick=self.quick):
                    c = Choice("triton", knobs)
                    consider(c, self._score(c, x, weights, ref))
            tuned_choice, tuned_us = self._best_hipblaslt_tuned(x, weights, ref)
            if tuned_choice is not None:
                consider(tuned_choice, tuned_us)
            default_us = aiter_us if default.impl == "aiter" else hip_us

        if current == default:
            current_us = default_us
        else:
            current_us = self._score(current, x, weights, ref)

        return BucketResult(
            bucket=m,
            current=current,
            current_us=current_us,
            default_us=default_us,
            best=best,
            best_us=best_us,
            impl_us=impl_us,
            timed=timed,
            rejected=rejected,
        )

    def rows(self, chosen: list[tuple[int, Choice]]) -> Rows:
        """Keep exact buckets for tuned hipBLASLt (runtime requires ``bucket == rows``)
        and merge runs of other impls, ending with ``"*"`` on the safe fallback
        (``hipblaslt`` or ``unfused``)."""
        fallback = Choice("unfused" if self.gated else "hipblaslt")
        merged: list[tuple[int | None, Choice]] = []
        run: list[tuple[int, Choice]] = []
        for bucket, choice in chosen:
            if choice.impl == "hipblaslt_tuned":
                if run:
                    merged.extend(merge_runs(run))
                    run.clear()
                merged.append((bucket, choice))
            else:
                run.append((bucket, choice))
        if run:
            merged.extend(merge_runs(run))
        if merged and merged[-1][1] == fallback:
            merged[-1] = (None, fallback)
        else:
            merged.append((None, fallback))
        return tuple(merged)

    @staticmethod
    def check(entry: TableEntry) -> None:
        shape = dict(entry.shape)
        n, k, gated = shape["N"], shape["K"], shape["gated"]
        valid = ("fused", "unfused") if gated else IMPLS
        for bucket, choice in entry.rows:
            if choice.impl not in valid:
                raise ValueError(f"decode_gemm gated={gated} row {bucket!r} names invalid impl {choice.impl!r}")
            if choice.impl == "hipblaslt_tuned":
                if bucket is None:
                    raise ValueError("hipblaslt_tuned cannot serve the '*' row")
                if choice.config is None or "solution" not in choice.config:
                    raise ValueError(f"hipblaslt_tuned row {bucket} lacks 'solution'")
            if choice.impl in ("triton", "fused") and (bucket is None or bucket > DECODE_GEMV_MAX_ROWS):
                raise ValueError(f"{choice.impl} cannot serve bucket {bucket!r} (> {DECODE_GEMV_MAX_ROWS})")
            if choice.impl in ("triton", "fused") and choice.config is not None:
                block_k = choice.config.get("block_k", 256)
                split_k = choice.config.get("split_k", 1)
                if block_k < 1 or not 1 <= split_k <= -(-k // block_k):
                    raise ValueError(f"Invalid block_k={block_k}, split_k={split_k} for K={k}")
            if choice.impl == "aiter":
                if bucket is None or not aiter_fits(bucket, n, k, bias_is_none=True, max_rows=AITER_MAX_ROWS):
                    raise ValueError(f"aiter row {bucket!r} violates wvSpltK constraints for N={n}, K={k}")
