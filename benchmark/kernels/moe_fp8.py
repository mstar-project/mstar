"""``moe_fp8``: the block-fp8 MoE's grouped kernels (``fused_moe.prefill``), swept per token count.

Each bucket times the gate/up GEMM (``fused_moe_kernel_fp8_w8a8``) and the two-group down kernel
(``_down_kernel``) separately for every candidate tile config, in the weights' e4m3 format
(``--dtype``: the GPU's, ``float8_e4m3fnuz`` on a gfx942), inside a CUDA graph that launches once per
routing in a rotation over copies of the weights, sized so each graph reads at least ``COLD_BYTES``
of distinct expert weights, more than an MI300X's 256 MB Infinity Cache: weights come from HBM, as
in a step through every layer. A candidate competes only when its output is within the
implementation's tolerance of the built-in tiles' (accumulation order). The two kernels share the
alignment's row block, so a row takes the BLOCK_SIZE_M whose best gate/up plus best down is
fastest. On AMD GPUs the best tiles of each kernel and row block are timed again across Triton's
HIP options, which ride in the row's config.
"""
from __future__ import annotations

import itertools
from collections.abc import Iterator, Mapping

import torch
import triton
import triton.language as tl

from benchmark.kernels.sweep import BucketResult
from benchmark.kernels.timing import time_graph
from mstar.kernels import Choice, TableEntry
from mstar.platforms import current_platform
from mstar.utils.fused_moe import prefill
from mstar.utils.fused_moe.align import moe_align_block_size
from mstar.utils.fused_moe.kernels import _grid_rows, invoke_fused_moe_kernel_fp8_w8a8

DEFAULT_BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
BLOCK = 128  # the scale block, and the K tile
COLD_BYTES = 1 << 30
MAX_ROUTINGS = 128
HIP_OPTIONS = {"waves_per_eu": (0, 1, 2), "matrix_instr_nonkdim": (16, 32)}


def row_blocks(m: int, top_k: int) -> tuple[int, ...]:
    """Row blocks worth timing: on an MI300X, 16 won up to 512 tokens and 128 never below."""
    if m * top_k < 256:
        return (16, 32)
    return (16, 32, 64) if m <= 512 else (32, 64, 128)


def up_candidates(bm: int, quick: bool, amd: bool) -> Iterator[dict]:
    stages = (1, 2) if amd else (2, 3, 4)
    for bn, warps, st in itertools.product((16, 32, 64, 128, 256), (2, 4) if quick else (2, 4, 8), stages):
        if bm * bn > 128 * 256 or (bm >= 64 and bn == 16):
            continue
        yield dict(BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, GROUP_SIZE_M=1, num_warps=warps, num_stages=st)


def down_candidates(hidden: int, quick: bool, amd: bool) -> Iterator[dict]:
    splits = (4, 16, 64) if quick else (4, 8, 16, 32, 64)
    for bn, split, warps, st in itertools.product((32, 64, 128), splits, (2, 4, 8), (1, 2) if amd else (2, 3)):
        if hidden % (split * bn) == 0:
            yield dict(BN=bn, SPLIT=split, num_warps=warps, STAGES=st)


def hip_variants(cfg: Mapping, width: int) -> Iterator[dict]:
    """``cfg`` under each HIP option pair its tiles allow (``width``: the narrower dot side)."""
    for waves, nonk in itertools.product(*HIP_OPTIONS.values()):
        if nonk <= width:
            yield {**cfg, "waves_per_eu": waves, "matrix_instr_nonkdim": nonk}


def as_row(up: Mapping, down: Mapping) -> Choice:
    return Choice("triton", {**{k: v for k, v in up.items() if k != "BLOCK_SIZE_K"}, "down": dict(down)})


class MoeFp8Sweep:
    op = "moe_fp8"
    default_buckets = DEFAULT_BUCKETS

    def __init__(self, shape: Mapping[str, int], dtype: torch.dtype, device: torch.device, quick: bool = False):
        self.H, self.E, self.I, self.K = (shape[k] for k in ("H", "E", "I", "K"))
        if self.I != 2 * BLOCK:
            raise ValueError(f"the moe_fp8 kernels' table tiles two-group intermediates (I={2 * BLOCK}), not {self.I}")
        self.dtype, self.device, self.quick = dtype, device, quick
        g = torch.Generator(device=device).manual_seed(0)
        w13 = (torch.randn(self.E, 2 * self.I, self.H, device=device, generator=g) * 0.06).to(dtype)
        w2 = (torch.randn(self.E, self.H, self.I, device=device, generator=g) * 0.06).to(dtype)
        # enough copies of each weight that a graph can read COLD_BYTES of distinct experts
        self.w = {"up": [w13] + [w13.clone() for _ in range(-(-COLD_BYTES // w13.nbytes) - 1)],
                  "down": [w2] + [w2.clone() for _ in range(-(-COLD_BYTES // w2.nbytes) - 1)]}
        self.s13 = torch.rand(self.E, 2 * self.I // BLOCK, self.H // BLOCK, device=device, generator=g) + 0.5
        self.s2 = torch.rand(self.E, self.H // BLOCK, self.I // BLOCK, device=device, generator=g) + 0.5

    def routings(self, m: int, kernel: str) -> int:
        """Launches a graph holds: each reads ~min(E, m * top_k) experts of one weight copy."""
        expert_bytes = self.w[kernel][0].nbytes // self.E
        return max(len(self.w[kernel]), min(MAX_ROUTINGS, -(-COLD_BYTES // (min(self.E, m * self.K) * expert_bytes))))

    def check(self, entry: TableEntry) -> None:
        """Refuse an entry the kernels' lookup would refuse."""
        prefill.row_configs(entry, for_launch=True)

    def builtin(self, m: int) -> Choice:
        t = prefill.tiles(m, self.E, BLOCK)
        return as_row(t.gate_up, t.down_pair)

    def run_bucket(self, m: int, current: Choice | None) -> BucketResult:
        """``current`` is the table's row for ``m``; None, the built-in tiles."""
        default = self.builtin(m)
        current = default if current is None else current
        E, H, I, top_k, dev, dt = self.E, self.H, self.I, self.K, self.device, self.dtype
        g = torch.Generator(device=dev).manual_seed(m)
        a, a_s = prefill._group_quant(torch.randn(m, H, device=dev, generator=g).bfloat16(), BLOCK, fp8_dtype=dt)
        h = torch.randn(m * top_k, 2 * I, device=dev, generator=g).bfloat16()
        a2, a2_s = prefill._group_quant(h, BLOCK, fp8_dtype=dt, swiglu=True)
        routings = [(torch.stack([torch.randperm(E, device=dev, generator=g)[:top_k] for _ in range(m)]).int(),
                     torch.rand(m, top_k, device=dev, generator=g))
                    for _ in range(max(self.routings(m, "up"), self.routings(m, "down")))]
        outs = {"up": torch.empty(m * top_k, 2 * I, device=dev, dtype=torch.bfloat16),
                "down": torch.empty(m, top_k, H, device=dev, dtype=torch.bfloat16)}
        aligned: dict[int, list] = {}

        def launch(cfg, kernel, bm, r, ids, tw, sorted_ids, expert_ids, padded):
            w = self.w[kernel][r % len(self.w[kernel])]
            if kernel == "up":
                invoke_fused_moe_kernel_fp8_w8a8(
                    A=a, B=w, C=outs["up"], A_scale=a_s, B_scale=self.s13, topk_weights=tw, topk_ids=ids,
                    sorted_token_ids=sorted_ids, expert_ids=expert_ids, num_tokens_post_padded=padded,
                    mul_routed_weight=False, top_k=top_k, config=dict(cfg, BLOCK_SIZE_K=BLOCK),
                    compute_type=tl.bfloat16, block_shape=(BLOCK, BLOCK))
                return
            em = _grid_rows(sorted_ids, ids, bm)
            prefill._down_kernel[(triton.cdiv(em, bm), cfg["SPLIT"])](
                a2, a2_s, w, self.s2, tw, sorted_ids, expert_ids, padded, outs["down"], ids.numel(),
                w.stride(0), w.stride(1), self.s2.stride(0), self.s2.stride(1),
                N=H, BM=bm, BK=BLOCK, GN=BLOCK, **cfg)

        def launch_all(cfg, kernel, bm, only_first=False):
            if bm not in aligned:
                aligned[bm] = [moe_align_block_size(ids, bm, E) for ids, _ in routings]
            n = 1 if only_first else self.routings(m, kernel)
            for r in range(n):
                launch(cfg, kernel, bm, r, *routings[r], *aligned[bm][r])

        def split(choice):
            up = dict(choice.config)
            return up, up.pop("down")

        d_up, d_down = split(default)
        refs = {}
        launch_all(d_up, "up", d_up["BLOCK_SIZE_M"], only_first=True)
        refs["up"] = outs["up"].clone()
        launch_all(d_down, "down", d_up["BLOCK_SIZE_M"], only_first=True)
        refs["down"] = outs["down"].clone()
        tolerance = prefill.MOE_FP8.impl("triton").tolerance

        def timed(cfg, kernel, bm) -> float | None:
            try:
                outs[kernel].fill_(float("nan"))  # a candidate that skips tiles fails the check
                launch_all(cfg, kernel, bm, only_first=True)
                if tolerance.error(outs[kernel], refs[kernel]) > 1.0:
                    return None
                n = self.routings(m, kernel)
                return time_graph(lambda: launch_all(cfg, kernel, bm), replays=max(2, 160 // n)) / n
            except Exception:  # noqa: BLE001 - a tile Triton rejects, or one out of shared memory
                return None

        def pair_us(choice) -> float:
            up, down = split(choice)
            times = timed(up, "up", up["BLOCK_SIZE_M"]), timed(down, "down", up["BLOCK_SIZE_M"])
            return float("nan") if None in times else sum(times)

        current_us, default_us = pair_us(current), pair_us(default)
        amd = current_platform.is_rocm()
        tried = rejected = 0
        best: dict[int, dict[str, tuple[float, dict]]] = {}
        for bm in row_blocks(m, top_k):
            for kernel, cands, n_key in (("up", up_candidates(bm, self.quick, amd), "BLOCK_SIZE_N"),
                                         ("down", down_candidates(H, self.quick, amd), "BN")):
                ranked = []
                for cfg in cands:
                    tried += 1
                    us = timed(cfg, kernel, bm)
                    if us is None:
                        rejected += 1
                    else:
                        ranked.append((us, cfg))
                ranked.sort(key=lambda t: t[0])
                if amd:
                    for _, cfg in ranked[:1]:
                        for variant in hip_variants(cfg, min(bm, cfg[n_key])):
                            tried += 1
                            us = timed(variant, kernel, bm)
                            if us is None:
                                rejected += 1
                            else:
                                ranked.append((us, variant))
                    ranked.sort(key=lambda t: t[0])
                if ranked:
                    best.setdefault(bm, {})[kernel] = ranked[0]
        result = BucketResult(bucket=m, current=current, current_us=current_us, default_us=default_us,
                              best=None, best_us=float("nan"), timed=tried - rejected, rejected=rejected)
        both = [bm for bm, k in best.items() if len(k) == 2]
        if both:
            bm = min(both, key=lambda b: best[b]["up"][0] + best[b]["down"][0])
            (up_us, up), (down_us, down) = best[bm]["up"], best[bm]["down"]
            result.best, result.best_us = as_row(up, down), up_us + down_us
            result.impl_us["triton"] = result.best_us
        return result
