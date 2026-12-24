"""``moe_decode``: the small-batch fp8 MoE's launch tiles (``mstar.utils.fused_moe.decode``), per
token count.

Each bucket times ``decode.experts`` (routed plus shared experts) inside a CUDA graph of one call
per routing in a rotation, each with its own shared-expert weights, so expert weights come from
HBM rather than L2, as in a decode step. It times every per-pair (gate/up, down) tile pair and
the grouped kernels, and a bucket takes the faster path. A candidate, and the row that runs now,
competes only when its output is within the implementation's tolerance of the kernels' at their
built-in tiles (the reference), which allows the grouped kernels' other summation order.

An entry runs per-pair kernels up to some token count and grouped ones above it, so its rows are
per-pair ones up to a crossover, then the grouped ``"*"`` row. The crossover is the split of the
swept buckets with the least summed time, not the first bucket the grouped kernels win: which
path wins needn't be monotone in the token count, and a near-tie inside the per-pair range would
otherwise cut it short. A sweep in which the grouped kernels win no bucket writes nothing: extend
``--buckets``.

The kernels run the SwiGLU clamp of the model that calls them (``swiglu_limit``), and the clamp
changes their arithmetic (the grouped down dot takes fp16 act, not bf16) and so their speed and
the crossover. A sweep therefore times the clamp of the models whose experts have its shape,
read from their configs (``MODELS``), and records it in the entry's provenance.
"""
from __future__ import annotations

import importlib
import itertools
import math
from collections.abc import Mapping
from dataclasses import replace
from functools import partial

import torch

from benchmark.kernels.sweep import BucketResult, merge_runs
from benchmark.kernels.timing import time_graph
from mstar.kernels import Choice, TableEntry
from mstar.kernels.table import Rows
from mstar.utils.fused_moe import decode
from mstar.utils.fused_moe.decode import MOE_DECODE

DEFAULT_BUCKETS = tuple(range(1, 17))
ROTATIONS = 10

# The models whose fp8 experts run decode.experts / decode.forward, by config class. A config's
# defaults are its checkpoint's geometry, and its swiglu_limit (none: no clamp) is the one its
# forward passes the kernels.
MODELS = {
    "glm52": "mstar.model.glm52.config:Glm52ModelConfig",
    "glm5_next": "mstar.model.glm5_next.config:Glm5NextModelConfig",
}
# the tensor-parallel degrees a model's experts may be split over, one rank holding I / tp
TP_DEGREES = (1, 2, 4, 8, 16)


def model_experts() -> dict[str, tuple[dict[str, int], float | None]]:
    """Each model's experts before TP (``H, E, I, K``) and its SwiGLU clamp, from its config."""
    out = {}
    for model, path in MODELS.items():
        module, cls = path.split(":")
        config = getattr(importlib.import_module(module), cls)()
        experts = {"H": config.hidden_size, "E": config.n_routed_experts, "I": config.moe_intermediate_size,
                   "K": config.num_experts_per_tok}
        out[model] = (experts, getattr(config, "swiglu_limit", None))
    return out


def models_at(shape: Mapping[str, int]) -> dict[str, float | None]:
    """The models whose experts have ``shape`` on one rank of some TP degree, with their clamps."""
    return {model: limit for model, (experts, limit) in model_experts().items()
            if all(experts[k] == shape[k] for k in "HEK") and any(experts["I"] == shape["I"] * tp for tp in TP_DEGREES)}


def swiglu_limit(shape: Mapping[str, int]) -> float | None:
    """The SwiGLU clamp the models whose experts have ``shape`` run (None: none), which a sweep of
    it times. Refused for a shape no model in ``MODELS`` runs, and for one that two models run
    with different clamps: one entry can't be right for both, so the table would need keying on
    the clamp."""
    found = models_at(shape)
    if not found:
        raise ValueError(f"no model in benchmark.kernels.moe_decode.MODELS has experts of {dict(shape)}; "
                         "add the model there, so the sweep times the SwiGLU clamp it runs")
    if len(set(found.values())) > 1:
        raise ValueError(f"models {found} have experts of {dict(shape)} with different SwiGLU clamps; one "
                         "moe_decode entry can't serve both, so the table would need keying on the clamp")
    return next(iter(found.values()))


def _random_fp8(rows: int, cols: int, block=(128, 128)):
    w = torch.randn(rows, cols, device="cuda") * 0.02
    bo, bi = block
    nb, kb = -(-rows // bo), -(-cols // bi)
    padded = torch.zeros(nb * bo, kb * bi, device="cuda")
    padded[:rows, :cols] = w
    b = padded.view(nb, bo, kb, bi)
    s = b.abs().amax(dim=(1, 3)) / 448.0
    s = torch.where(s == 0, torch.ones_like(s), s)
    q = (b / s[:, None, :, None]).to(torch.float8_e4m3fn).view(nb * bo, kb * bi)[:rows, :cols]
    return q.contiguous().view(torch.uint8), s.contiguous()


def candidates(quick: bool = False):
    gate_up = [dict(bj=bj, bk=bk, bjs=bjs, bks=bks, warps=w) for bj, bk, bjs, bks, w in
               itertools.product((8, 16), (256, 512, 1024), (16, 32), (128, 256), (2, 4))]
    down = [dict(bn=bn, bc=bc, warps=w) for bn, bc, w in itertools.product((16, 32), (128, 256), (4, 8))]
    if quick:
        gate_up = [g for g in gate_up if g["warps"] == 4]
    return itertools.product(gate_up, down)


def as_row(tuning: decode._Tuning, tokens: int) -> Choice:
    """What ``tuning`` launches at ``tokens``, as a table row."""
    if tokens > tuning.pair_max_tokens:
        return Choice("triton", {"path": "grouped", "router": dict(tuning.router)})
    gate_up, down = decode._tiles(tokens, tuning)
    return Choice("triton", {"path": "pair", "gate_up": dict(gate_up), "down": dict(down),
                             "router": dict(tuning.router)})


def as_tuning(choice: Choice, builtin: decode._Tuning) -> decode._Tuning:
    """A row as a tuning that launches it at any token count; no config is the built-in table."""
    if choice.config is None:
        return builtin
    config = choice.config
    router = dict(config["router"])
    if config["path"] == "grouped":
        return replace(builtin, pair_max_tokens=0, router=router)
    return replace(builtin, pair_max_tokens=64, gate_up=((None, dict(config["gate_up"])),),
                   down=((None, dict(config["down"])),), router=router)


class MoeDecodeSweep:
    op = "moe_decode"
    default_buckets = DEFAULT_BUCKETS

    def __init__(self, shape: Mapping[str, int], dtype: torch.dtype, device: torch.device,
                 quick: bool = False):
        self.H, self.E, self.I, self.K = (shape[k] for k in ("H", "E", "I", "K"))
        self.device, self.quick = device, quick
        try:
            self.swiglu_limit = swiglu_limit(shape)
        except ValueError as e:
            raise SystemExit(str(e)) from None
        self.provenance = {"swiglu_limit": self.swiglu_limit}  # the sweep adds it to the entry's
        # by bucket: the fastest per-pair row and its us (None if no per-pair tiling passed), and
        # the grouped kernels' us (NaN if they failed the reference check)
        self.paths: dict[int, dict] = {}
        self._load(device)

    def _load(self, device: torch.device) -> None:
        """Random experts of the shape, ROTATIONS shared experts, and the built-in table."""
        torch.manual_seed(0)
        w13, s13 = zip(*(_random_fp8(2 * self.I, self.H) for _ in range(self.E)), strict=True)
        w2, s2 = zip(*(_random_fp8(self.H, self.I) for _ in range(self.E)), strict=True)
        self.w13, self.s13, self.w2, self.s2 = (torch.stack(t) for t in (w13, s13, w2, s2))
        self.shared = [((torch.randn(2 * self.I, self.H, device="cuda") * 0.02).bfloat16(),
                        (torch.randn(self.H, self.I, device="cuda") * 0.02).bfloat16()) for _ in range(ROTATIONS)]
        self.builtin = decode._tuning(device)  # the built-in table for this GPU

    def rows(self, chosen: list[tuple[int, Choice]]) -> Rows:
        """Per-pair rows up to the crossover, then the grouped ``"*"`` row. The crossover splits
        the buckets into per-pair ones and grouped ones above them with the least summed time
        (``paths``), the smaller split on a tie; with none per-pair, the entry is the ``"*"`` row
        alone. A bucket inside the per-pair range takes its winner if that is per-pair and the
        fastest per-pair row if not; a per-pair winner above it runs grouped. Every row carries the
        built-in router config, which this sweep doesn't time."""
        router = dict(self.builtin.router)

        def routed(c: Choice) -> Choice:
            return Choice(c.impl, {**c.config, "router": router})

        chosen = [(b, routed(c)) for b, c in chosen]
        buckets = [b for b, _ in chosen]
        grouped = [b for b, c in chosen if c.config["path"] == "grouped"]
        if not grouped:
            raise ValueError(f"the grouped kernels won none of buckets {buckets}, so the count where "
                             "they take over is unknown; sweep larger counts (--buckets)")
        paths = [self.paths[b] for b in buckets]
        # a split k runs buckets[:k] per-pair and the rest grouped; k stops at a bucket no per-pair
        # tiling passed, and leaves the last bucket grouped
        top = next((i for i, p in enumerate(paths) if p["pair"] is None), len(buckets) - 1)

        def cost(k):
            total = sum(p["pair"][1] for p in paths[:k]) + sum(p["grouped"] for p in paths[k:])
            return math.inf if math.isnan(total) else total

        k = min(range(min(top, len(buckets) - 1) + 1), key=lambda k: (cost(k), k))
        if math.isinf(cost(k)):
            raise ValueError(f"the grouped kernels failed the reference check at buckets "
                             f"{[b for b, p in zip(buckets, paths, strict=True) if math.isnan(p['grouped'])]}")
        if k == 0 and buckets[0] > 1:
            raise ValueError(f"the grouped kernels won from the smallest bucket, {buckets[0]}; sweep "
                             "smaller counts (--buckets) to find the per-pair range")
        inside = [b for b in buckets[:k] if b in grouped]
        if inside:
            print(f"# buckets {inside}: the grouped kernels won, but per-pair to {buckets[k - 1]} is "
                  f"{cost(buckets.index(grouped[0])) - cost(k):.1f} us faster over the buckets than "
                  "per-pair up to the first of them; they run per-pair", flush=True)
        above = [b for b, c in chosen[k:] if c.config["path"] == "pair"]
        if above:
            print(f"# buckets {above}: per-pair won above the crossover; they run grouped", flush=True)
        pair = [(b, c if c.config["path"] == "pair" else routed(p["pair"][0]))
                for (b, c), p in zip(chosen[:k], paths[:k], strict=True)]
        star = next(c for _, c in chosen if c.config["path"] == "grouped")
        return (*merge_runs(pair), (None, star))

    def check(self, entry: TableEntry) -> None:
        """Refuse an entry the kernels would refuse."""
        decode._from_entry(entry)

    def run_bucket(self, m: int, current: Choice | None) -> BucketResult:
        """``current`` is the table's row for ``m``; None, the built-in table's tiles."""
        # Written, a row carries its tiles, so the built-in table's are spelled out.
        current, default = (as_row(self.builtin, m) if current is None else current), as_row(self.builtin, m)
        x = torch.randn(m, self.H, device="cuda").bfloat16()
        routes = [(torch.rand(m, self.K, device="cuda"),
                   torch.stack([torch.randperm(self.E, device="cuda")[:self.K] for _ in range(m)]))
                  for _ in range(ROTATIONS)]
        orig = decode._tuning
        tolerance = MOE_DECODE.impl("triton").tolerance

        def timed(tuning) -> tuple[float, torch.Tensor] | None:
            decode._tuning = lambda device, shape=None: tuning
            try:
                calls = [partial(decode.experts, x, self.w13, self.s13, self.w2, self.s2, self.shared[i][0],
                                 self.shared[i][1], tw, ids, block_size=(128, 128), swiglu_limit=self.swiglu_limit)
                         for i, (tw, ids) in enumerate(routes)]
                out = calls[0]().clone()
                return time_graph(lambda: [c() for c in calls], replays=20) / ROTATIONS, out
            except Exception:  # noqa: BLE001 - a tile Triton or the kernel's asserts reject
                return None
            finally:
                decode._tuning = orig

        reference = timed(self.builtin)  # the op's reference: the kernels at their built-in tiles
        ref = None if reference is None else reference[1]

        def us_of(tuning) -> float:
            r = timed(tuning)
            if r is None or ref is None or tolerance.error(r[1], ref) > 1.0:
                return float("nan")
            return r[0]

        result = BucketResult(bucket=m, current=current, current_us=us_of(as_tuning(current, self.builtin)),
                              default_us=us_of(as_tuning(default, self.builtin)), best=None,
                              best_us=float("nan"))
        router = dict(self.builtin.router)
        grouped = Choice("triton", {"path": "grouped", "router": router})
        options = [grouped] + [Choice("triton", {"path": "pair", "gate_up": gate_up, "down": down, "router": router})
                               for gate_up, down in candidates(self.quick)]
        pair, grouped_us = None, float("nan")
        for choice in options:
            us = us_of(as_tuning(choice, self.builtin))
            if math.isnan(us):
                result.rejected += 1
                continue
            result.timed += 1
            if result.best is None or us < result.best_us:
                result.best, result.best_us = choice, us
            if choice is grouped:
                grouped_us = us
            elif pair is None or us < pair[1]:
                pair = (choice, us)
        self.paths[m] = {"pair": pair, "grouped": grouped_us}
        if result.best is not None:
            result.impl_us["triton"] = result.best_us
        # each path's fastest, which the crossover is picked from, in the entry's measured block
        result.impl_us.update({"grouped": grouped_us, "pair": math.nan if pair is None else pair[1]})
        return result
