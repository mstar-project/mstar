"""The results store: one JSON record per (kernel, shape, dtype), keyed by
what decides a kernel's speed.

    <root>/<arch>/<product>/<stack>/<kernel>/<shape>-<dtype>.json

``stack`` is the torch / HIP or CUDA / Triton versions, since a kernel's
timings and code generation change with them, and products of one arch are
kept apart (MI300X and MI325X share code objects, not timings). A record
holds every candidate measured for that shape, newest run per candidate, with
its timing, its percent of the roofline floor, its oracle verdict, its ISA
statistics and the job and commit that produced it. It is the search's
memory: earlier winners seed the next search, and ``promote`` writes the
winners into a format-v2 kernel table (``mstar.kernels.table``).
"""

from __future__ import annotations

import datetime
import json
import os
import threading
import uuid
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

import torch

from benchmark.kernels.roofline import DeviceFacts
from mstar.kernels.table import TABLE_DIR, Choice, TableEntry, file_stem, normalize_amd_device_name, write_entry
from mstar.platforms.interface import AMD_UNNAMED

DEFAULT_ROOT = Path(__file__).resolve().parent / "results"


def stack_key() -> str:
    try:
        import triton

        triton_version = triton.__version__
    except ImportError:
        triton_version = "none"
    toolkit = f"hip-{torch.version.hip}" if torch.version.hip else f"cuda-{torch.version.cuda}"
    return f"torch-{torch.__version__}-{toolkit}-triton-{triton_version}".replace("+", "_")


def shape_key(shape: Mapping[str, int], dtype: torch.dtype) -> str:
    dims = "-".join(f"{k}{v}" for k, v in sorted(shape.items()))
    return f"{dims}-{str(dtype).removeprefix('torch.')}"


class ResultsStore:
    def __init__(self, root: str | os.PathLike = DEFAULT_ROOT, stack: str | None = None):
        self.root = Path(root)
        self.stack = stack or stack_key()

    def kernel_dir(self, facts: DeviceFacts, kernel: str) -> Path:
        return self.root / (facts.arch or "unknown") / (facts.product or "unknown") / self.stack / kernel

    def path(self, facts: DeviceFacts, kernel: str, shape: Mapping[str, int], dtype: torch.dtype) -> Path:
        return self.kernel_dir(facts, kernel) / f"{shape_key(shape, dtype)}.json"

    def read(self, facts, kernel, shape, dtype) -> dict[str, Any] | None:
        try:
            with open(self.path(facts, kernel, shape, dtype)) as f:
                return json.load(f)
        except FileNotFoundError:
            return None

    def write(self, facts: DeviceFacts, kernel: str, shape, dtype, record: dict[str, Any]) -> Path:
        """Merge ``record`` into the stored one: its candidates replace theirs
        by name, the rest are kept; ``best`` is recomputed."""
        path = self.path(facts, kernel, shape, dtype)
        stored = self.read(facts, kernel, shape, dtype) or {}
        candidates = {**stored.get("candidates", {}), **record.get("candidates", {})}
        merged = {**stored, **record, "candidates": candidates, "best": best_name(candidates)}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            tmp.write_text(json.dumps(merged, indent=1, sort_keys=True, default=str))
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return path

    def records(self, facts: DeviceFacts, kernel: str) -> list[dict[str, Any]]:
        directory = self.kernel_dir(facts, kernel)
        if not directory.is_dir():
            return []
        return [json.loads(p.read_text()) for p in sorted(directory.glob("*.json"))]

    def seeds(self, facts: DeviceFacts, kernel: str, family: str) -> list[dict[str, Any]]:
        """Knobs of this family's winners on any stored shape, most frequent first."""
        counts: dict[str, tuple[int, dict]] = {}
        for record in self.records(facts, kernel):
            for name, cand in record.get("candidates", {}).items():
                if cand.get("family") == family and name == record.get("best"):
                    key = json.dumps(cand.get("knobs", {}), sort_keys=True)
                    counts[key] = (counts.get(key, (0, {}))[0] + 1, cand.get("knobs", {}))
        return [knobs for _, knobs in sorted(counts.values(), key=lambda item: -item[0])]

    def promote(
        self,
        facts: DeviceFacts,
        kernel: str,
        family: str,
        *,
        bucket: str | None = None,
        root: Path | None = None,
        per_product: bool = False,
        provenance: Mapping[str, Any] | None = None,
    ) -> Path:
        """Write ``family``'s winning knobs into a format-v2 table file
        (``<root>/<kernel>/<stem>.json``) using ``mstar.kernels.table.write_entry``.

        When ``bucket`` names a dynamic shape dimension (e.g. ``"rows"``), records
        sharing the same ``(dtype, static shape)`` are assembled into ascending
        bucket rows ending with ``"*"``. Without ``bucket``, each shape gets a
        single ``"*"`` row. Only promote after a model-level A/B says the family
        should ship."""
        grouped: dict[tuple[str, tuple[tuple[str, int], ...]], list[tuple[int | None, Choice, float]]] = {}
        for record in self.records(facts, kernel):
            passing = {n: c for n, c in record["candidates"].items() if c.get("family") == family and _ok(c)}
            if not passing:
                continue
            winner_name = best_name(passing)
            assert winner_name is not None
            winner = passing[winner_name]
            shape = record["shape"]
            dtype = record["dtype"]
            if bucket is not None:
                if bucket not in shape:
                    raise ValueError(f"record shape {shape} lacks bucket dimension {bucket!r}")
                bucket_val: int | None = int(shape[bucket])
                static_shape = tuple(sorted((k, int(v)) for k, v in shape.items() if k != bucket))
            else:
                bucket_val = None
                static_shape = tuple(sorted((k, int(v)) for k, v in shape.items()))
            knobs = winner.get("knobs")
            choice = Choice(family, MappingProxyType(dict(knobs)) if knobs else None)
            grouped.setdefault((dtype, static_shape), []).append((bucket_val, choice, float(winner["us"])))

        if not grouped:
            raise ValueError(f"no passing {family} results for {kernel} on {facts.arch}/{facts.product}")

        device_name = facts.name
        if device_name and facts.platform == "rocm":
            device_name = normalize_amd_device_name(device_name)
            if per_product and device_name == AMD_UNNAMED:
                raise ValueError(
                    f"libdrm can't name this AMD GPU ({AMD_UNNAMED!r}). Add its PCI id to _AMD_PCI_NAMES "
                    "in mstar/platforms/interface.py or promote by architecture (per_product=False)."
                )
        stem_source = (
            (device_name or facts.product or facts.arch or "unknown")
            if per_product
            else (facts.arch or device_name or facts.product or "unknown")
        )
        path = Path(root or TABLE_DIR) / kernel / f"{file_stem(stem_source)}.json"
        prov: dict[str, Any] = {
            "device": device_name or facts.product or facts.arch or "unknown",
            "date": datetime.date.today().isoformat(),
            "harness": f"benchmark.kernels.search ({self.stack})",
            **({"arch": facts.arch} if facts.arch else {}),
            "stack": self.stack,
            "family": family,
            **(provenance or {}),
        }

        for (dtype, static_shape), items in sorted(grouped.items()):
            if bucket is None:
                _, best_choice, best_us = min(items, key=lambda item: item[2])
                rows: tuple[tuple[int | None, Choice], ...] = ((None, best_choice),)
                measured: dict[int | None, Mapping[str, float]] = {None: MappingProxyType({"us": best_us})}
            else:
                ordered = sorted(items, key=lambda item: item[0] if item[0] is not None else -1)
                assembled_rows: list[tuple[int | None, Choice]] = []
                measured = {}
                for idx, (bval, choice, us) in enumerate(ordered):
                    is_last = idx == len(ordered) - 1
                    row_key = None if is_last else bval
                    if assembled_rows and assembled_rows[-1][1] == choice:
                        prev_key, _ = assembled_rows[-1]
                        assembled_rows[-1] = (row_key, choice)
                        measured.pop(prev_key, None)
                        measured[row_key] = MappingProxyType({"us": us})
                    else:
                        assembled_rows.append((row_key, choice))
                        measured[row_key] = MappingProxyType({"us": us})
                rows = tuple(assembled_rows)
            entry = TableEntry(
                op=kernel,
                dtype=dtype,
                shape=static_shape,
                rows=rows,
                provenance=MappingProxyType(dict(prov)),
                source=str(path),
                measured=MappingProxyType(measured),
            )
            write_entry(path, entry)
        return path


def _ok(candidate: Mapping[str, Any]) -> bool:
    return bool(candidate.get("oracle", {}).get("ok")) and isinstance(candidate.get("us"), (int, float))


def best_name(candidates: Mapping[str, Mapping[str, Any]]) -> str | None:
    """The fastest candidate that passed the oracle."""
    passing = [(c["us"], name) for name, c in candidates.items() if _ok(c)]
    return min(passing)[1] if passing else None
