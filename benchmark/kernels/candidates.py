"""Candidates and the knob spaces they are drawn from.

A ``Candidate`` is one way to compute an op: the shipped registry op, a torch
expression, or a Triton or HIP kernel at one point of its knob space.
``valid_for`` drops the points a device cannot run or ignores (three-plus
pipeline stages need gfx950's 160 KB LDS, ``kpack`` is a gfx942 knob,
direct-to-LDS loads exist on gfx950 only), and ``search_order`` puts earlier
winners first and samples the rest under a budget.
"""

from __future__ import annotations

import dataclasses
import itertools
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from benchmark.kernels.roofline import DeviceFacts

KiB = 1024

# AMD knobs, at the value that means "off" elsewhere
_AMD_NEUTRAL: Mapping[str, Any] = {
    "waves_per_eu": 0,
    "matrix_instr_nonkdim": 0,
    "kpack": 1,
    "xcd_remap": False,
    "xcd_map": "round_robin",
    "setprio": (),
    "sched_group_barrier": (),
    "async_lds": False,
}


def is_amd(facts: DeviceFacts) -> bool:
    return bool(facts.arch and facts.arch.startswith("gfx"))


def valid_for(knobs: Mapping[str, Any], facts: DeviceFacts) -> str | None:
    """Why ``knobs`` is not worth running on this device, or None."""
    amd = is_amd(facts)
    for name, neutral in _AMD_NEUTRAL.items():
        value = knobs.get(name, neutral)
        if not amd and (type(value) is not type(neutral) or value != neutral):
            return f"{name} is an AMD knob"
    lds = facts.lds_bytes or 64 * KiB
    if knobs.get("num_stages", 1) > 2 and lds < 160 * KiB:
        return "more than two stages need 160 KB of LDS"
    if knobs.get("kpack", 1) != 1 and facts.arch != "gfx942":
        return "kpack is a gfx942 knob"
    if knobs.get("async_lds") and facts.arch != "gfx950":
        return "direct-to-LDS loads are gfx950's"
    warp = facts.warp_size or (64 if amd else 32)
    threads = knobs.get("waves_per_wg", 1) * warp
    if threads > 1024 or knobs.get("num_warps", 1) * warp > 1024:
        return "more than 1024 threads in a workgroup"
    return None


def space(
    knobs: Mapping[str, Sequence[Any]], facts: DeviceFacts, keep: Callable[[dict], bool] | None = None,
) -> list[dict[str, Any]]:
    """Every point of the product of ``knobs`` this device runs, in order."""
    names = list(knobs)
    points = []
    for values in itertools.product(*(knobs[n] for n in names)):
        point = dict(zip(names, values, strict=True))
        if valid_for(point, facts) is None and (keep is None or keep(point)):
            points.append(point)
    return points


def search_order(
    points: Sequence[Mapping[str, Any]], seeds: Iterable[Mapping[str, Any]] = (), budget: int | None = None,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """``seeds`` that are in ``points`` first (earlier winners), then the rest
    in a seeded random order, at most ``budget`` in all."""
    pool = [dict(p) for p in points]
    first: list[dict[str, Any]] = []
    for s in seeds:
        point = dict(s)
        if point in pool and point not in first:
            first.append(point)
    rest = [p for p in pool if p not in first]
    random.Random(seed).shuffle(rest)
    ordered = first + rest
    return ordered if budget is None else ordered[:budget]


def label(family: str, knobs: Mapping[str, Any]) -> str:
    """A candidate's name: ``triton[num_warps=4,waves_per_eu=2]``."""
    if not knobs:
        return family
    return f"{family}[{','.join(f'{k}={v}' for k, v in sorted(knobs.items()))}]"


@dataclasses.dataclass(frozen=True, eq=False)
class Candidate:
    """One way to compute an op. ``build()`` returns a callable with the op's
    signature (compiling, if it must); ``isa(fn, args)`` returns register and
    LDS statistics once ``fn`` has run, where the family can read them."""

    family: str
    knobs: Mapping[str, Any]
    build: Callable[[], Callable[..., Any]]
    isa: Callable[[Callable[..., Any], tuple], dict] | None = None

    @property
    def name(self) -> str:
        return label(self.family, self.knobs)
