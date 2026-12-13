"""``fused_add_rms_norm``: which kernel the in-place residual add + RMSNorm runs on an AMD GPU, per
hidden size and token count (``mstar.engine.resources.rms_norm.rocm``).

    python -m benchmark.kernels.sweep fused_add_rms_norm --dtype bfloat16 --shape hidden=2048 --out ~/kernel-tables

The candidates are AMD FlashInfer's kernel, what a shape without an entry runs, and M*'s Triton
kernel over its knob grid, each built as the server builds a row (``rocm.kernel_for``). Each runs
on the op's synthetic inputs in Gemma's ``(1 + weight)`` form, which the provenance records (rows
aren't keyed by it), and must match the op's fp64 reference before it is timed from a HIP graph:
the new residual bit for bit, the output rounded once.
"""

from __future__ import annotations

import itertools
import math
import statistics

import torch

from benchmark.kernels.sweep import BucketResult, merge_runs
from benchmark.kernels.timing import time_graph
from mstar.engine.resources.rms_norm import rocm
from mstar.engine.resources.rms_norm.rms_norm import FUSED_ADD_RMS_NORM
from mstar.kernels import Choice, TableEntry, Tolerance
from mstar.kernels.numerics import reference_outputs
from mstar.kernels.table import Rows
from mstar.kernels.triton.norm import KNOBS
from mstar.platforms import current_platform

DEFAULT_BUCKETS = (1, 4, 16, 64, 128, 512, 2048)
DEFAULT = Choice("flashinfer")
GEMMA = True
LAUNCHES = 16
_FULL_SPACE = ((2, 4, 8, 16, 32), (1, 2, 4, 8), (0, 1, 2, 4))  # in KNOBS order
_QUICK_SPACE = ((2, 8, 16), (1, 2, 4), (0, 4))


def candidates(quick: bool = False) -> list[Choice]:
    space = _QUICK_SPACE if quick else _FULL_SPACE
    return [DEFAULT, *(Choice("triton", dict(zip(KNOBS, knobs, strict=True))) for knobs in itertools.product(*space))]


class FusedAddRmsNormSweep:
    default_buckets = DEFAULT_BUCKETS

    def __init__(self, shape, dtype, device, quick: bool = False):
        self.hidden, self.dtype, self.device, self.quick = int(shape["hidden"]), dtype, device, quick
        self.warp_size = current_platform.warp_size(device)
        self.provenance = {"gemma": GEMMA, "launches_per_graph": LAUNCHES}

    @staticmethod
    def rows(chosen: list[tuple[int, Choice]]) -> Rows:
        """Keep the last Triton winner inside the measured range."""
        rows = merge_runs(chosen)
        if rows and rows[-1][1] == DEFAULT:
            rows.pop()
        return (*rows, (None, DEFAULT))

    def _score(self, choice: Choice, inputs: tuple, ref_h: torch.Tensor, ref_r: torch.Tensor) -> float:
        """Microseconds per call; NaN when it fails the reference check or won't run."""
        h0, r0, w, eps = inputs
        try:
            kernel = rocm.kernel_for(choice, self.hidden, self.warp_size)
            h, r = h0.clone(), r0.clone()
            kernel(h, r, w, eps, GEMMA)
            torch.cuda.synchronize()
            tol = FUSED_ADD_RMS_NORM.impl(choice.impl).tolerance
            if Tolerance.exact().error(r, ref_r) > 0 or tol.error(h, ref_h) > 1:
                print(f"#   {choice.describe()}: outside tolerance of the reference", flush=True)
                return math.nan
            # One tiny norm per replay mostly times the HIP graph launch. Chain the
            # in-place updates as in a stack of layers and report time per call.
            h, r = h0.clone(), r0.clone()

            def launch():
                for _ in range(LAUNCHES):
                    kernel(h, r, w, eps, GEMMA)

            return statistics.median(time_graph(launch) for _ in range(3)) / LAUNCHES
        except Exception as exc:  # noqa: BLE001
            print(f"#   {choice.describe()}: {type(exc).__name__}: {str(exc).splitlines()[0][:140]}", flush=True)
            return math.nan

    def run_bucket(self, m: int, current: Choice | None) -> BucketResult:
        gen = torch.Generator(device=self.device).manual_seed(m + self.hidden)
        h0, r0, w, eps, _ = FUSED_ADD_RMS_NORM.inputs({"rows": m, "hidden": self.hidden}, self.dtype, self.device, gen)
        inputs = (h0, r0, w, eps)
        ref_h, ref_r = reference_outputs(FUSED_ADD_RMS_NORM.reference, (*inputs, GEMMA),
                                         FUSED_ADD_RMS_NORM.mutated_args())
        current = current or DEFAULT
        cands = candidates(self.quick)
        # Choice holds a dict, so the choices are keyed by how they print
        choices = {c.describe(): c for c in (*cands, current)}
        times = {name: self._score(c, inputs, ref_h, ref_r) for name, c in choices.items()}
        passed = {c.describe(): times[c.describe()] for c in cands if not math.isnan(times[c.describe()])}
        best = min(passed, key=passed.get) if passed else None
        impl_us: dict[str, float] = {}
        for c in cands:
            if c.describe() in passed:
                impl_us[c.impl] = min(impl_us.get(c.impl, math.inf), passed[c.describe()])
        return BucketResult(bucket=m, current=current, current_us=times[current.describe()],
                            default_us=times[DEFAULT.describe()], best=choices[best] if best else None,
                            best_us=passed[best] if best else math.nan, impl_us=impl_us,
                            timed=len(passed), rejected=len(cands) - len(passed))

    def check(self, entry: TableEntry) -> None:
        for _, choice in entry.rows:
            rocm.kernel_for(choice, self.hidden, self.warp_size)
