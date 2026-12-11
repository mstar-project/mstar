"""Kernel ops by name: torch.library dispatch, parity bar, and tuned-config table lookup.

An op is declared next to its kernels and registered under a stable name. It may declare

- tuned-config table metadata: the static dimensions its configs are keyed by (``shape``),
  the dynamic one its rows are keyed by (``bucket``), and its table implementations
  (``impls``), looked up once per process with :meth:`KernelOp.lookup`;
- a ``torch.library`` operator (when ``schema`` is set): its schema, fake, portable
  reference, per-platform/per-arch factories picked lazily by :class:`PlatformDispatch`,
  its parity bar (:class:`Tolerance`), and synthetic inputs/warm shapes for warm-up, parity
  tests, and the kernel harness.

``python -m mstar.kernels [--probe] [--json]`` lists every op.
"""

from __future__ import annotations

import bisect
import dataclasses
import importlib
import logging
import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import torch

from mstar.kernels.table import Choice, Rows, TableEntry, device_key, dtype_name, find_entries, load_table
from mstar.platforms import current_platform
from mstar.platforms.dispatch import Factory, PlatformDispatch

logger = logging.getLogger(__name__)

NAMESPACE = "mstar"

# Ops whose module registers them on import, so a tool can find one by name alone.
_OP_MODULES = {
    "moe_gemm": "mstar.utils.fused_moe.kernels",
    "moe_decode": "mstar.utils.fused_moe.decode",
    "fp8_linear": "mstar.utils.dense_fp8",
    "ragged_attention": "mstar.engine.resources.attn.ragged.kernels",
    "rms_norm": "mstar.engine.resources.rms_norm.rms_norm",
    "fused_add_rms_norm": "mstar.engine.resources.rms_norm.rms_norm",
}

_ARCH_PLATFORMS = ("cuda", "rocm", "xpu")
_PLATFORM_KEYS = (*_ARCH_PLATFORMS, "default")

_OPS: dict[str, KernelOp] = {}
_RUNTIMES: dict[str, _OpRuntime] = {}
_LOOKUPS: dict[tuple, TableEntry | None] = {}
_RESET_HOOKS: list[Callable[[], None]] = []


@dataclass(frozen=True)
class Target:
    """What an op runs: one dtype and shape on one device."""

    device: torch.device
    dtype: torch.dtype
    shape: Mapping[str, int]


@dataclass(frozen=True)
class Tolerance:
    """How close a candidate's output must sit to the reference output.

    - ``accumulated`` (default): every element finite, and
      ``max |out - ref| <= rtol * max |ref| + atol`` (plus optional ``rel_norm``).
    - ``rounded_once``: fp32 math rounded once to nearest even — every element within one
      ulp of the fp64 reference rounded to the output dtype, and relative L2 distance
      ``<= rel_norm``.
    - ``exact``: bit for bit identical after rounding the reference to the output dtype.
    """

    rtol: float = 0.0
    atol: float = 0.0
    kind: str = "accumulated"
    rel_norm: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("accumulated", "rounded_once", "exact"):
            raise ValueError(f"unknown tolerance kind {self.kind!r}")

    @classmethod
    def rounded_once(cls, rel_norm: float = 1e-4) -> Tolerance:
        return cls(rtol=0.0, atol=0.0, kind="rounded_once", rel_norm=rel_norm)

    @classmethod
    def accumulated(cls, rtol: float = 1.6e-2, atol: float = 0.0, rel_norm: float | None = None) -> Tolerance:
        return cls(rtol=rtol, atol=atol, kind="accumulated", rel_norm=rel_norm)

    @classmethod
    def exact(cls) -> Tolerance:
        return cls(rtol=0.0, atol=0.0, kind="exact", rel_norm=None)

    def error(self, out: torch.Tensor, ref: torch.Tensor) -> float:
        """The worst deviation as a fraction of what is allowed: at most 1 passes."""
        if out.shape != ref.shape:
            return math.inf
        if self.kind == "accumulated" and self.rel_norm is None:
            out_f, ref_f = out.float(), ref.float()
            if not bool(torch.isfinite(out_f).all()):
                return math.inf
            worst = float((out_f - ref_f).abs().max()) if out_f.numel() else 0.0
            allowed = self.rtol * (float(ref_f.abs().max()) if ref_f.numel() else 0.0) + self.atol
            return worst / allowed if allowed > 0 else (0.0 if worst == 0 else math.inf)

        from mstar.kernels.numerics import compare

        if out.dtype.is_floating_point and not bool(torch.isfinite(out).all()):
            return math.inf
        cmp = compare(out, ref, self)
        if not out.dtype.is_floating_point or self.kind == "exact":
            return 0.0 if cmp.ok else math.inf
        if self.kind == "rounded_once":
            elem_err = cmp.max_ulps
        else:
            out_f, ref_f = out.float(), ref.float()
            worst = float((out_f - ref_f).abs().max()) if out_f.numel() else 0.0
            allowed = self.rtol * (float(ref_f.abs().max()) if ref_f.numel() else 0.0) + self.atol
            elem_err = worst / allowed if allowed > 0 else (0.0 if worst == 0 else math.inf)
        norm_err = 0.0
        if self.rel_norm is not None:
            norm_err = cmp.rel_norm / self.rel_norm if self.rel_norm > 0 else (
                0.0 if cmp.rel_norm == 0 else math.inf
            )
        if cmp.mismatched > 0 and max(elem_err, norm_err) <= 1.0:
            return math.inf
        return max(elem_err, norm_err)


EXACT = Tolerance(0.0)

# why an implementation can't run a target, or None when it can
Check = Callable[[Target], "str | None"]


@dataclass(frozen=True)
class Impl:
    """One implementation of an op, named by the table rows that configure it. ``check`` says why
    it can't run a target, None when it can (no check: wherever its op runs). ``tolerance`` is how
    far a candidate's output may sit from the reference output its sweep compares it with."""

    name: str
    check: Check | None = None
    tolerance: Tolerance = EXACT
    doc: str = ""

    def unavailable(self, target: Target) -> str | None:
        return None if self.check is None else self.check(target)


@dataclass
class _OpRuntime:
    """Per-op dispatch state bound when a schema-bearing ``KernelOp`` is registered."""

    dispatch: PlatformDispatch
    failures: dict[str, str]
    default_is_reference: bool


def describe_rows(rows: Rows) -> str:
    """``1-2 triton {...}, 3+ triton {...}``: the token counts each row takes."""
    if len(rows) == 1:
        return rows[0][1].describe()
    parts, low = [], 1
    for i, (key, choice) in enumerate(rows):
        span = f"{low}+" if i == len(rows) - 1 else (f"{low}" if key == low else f"{low}-{key}")
        parts.append(f"{span} {choice.describe()}")
        low = (key or 0) + 1
    return ", ".join(parts)


def row_bounds(rows: Rows) -> tuple[int, ...]:
    """The rows' upper bounds, all but the ``"*"`` row's: ``m`` tokens run row
    ``bisect_left(bounds, m)``."""
    return tuple(key for key, _ in rows[:-1])


@dataclass(frozen=True)
class KernelOp:
    """A stable kernel op: tuned-config table metadata, an optional ``mstar::<name>``
    ``torch.library`` operator, or both."""

    name: str
    shape: tuple[str, ...] = ()
    bucket: str | None = None
    impls: tuple[Impl, ...] = ()
    doc: str = ""
    sweep_dtypes: tuple[str, ...] | None = None
    # Optional torch.library op declaration
    schema: str | None = None
    fake: Callable[..., Any] | None = None
    reference: Callable[..., Any] | None = None
    factories: Mapping[str, Factory] | None = None
    archs: Mapping[str, Factory] | None = None
    fallback_to_reference: bool = False
    tags: tuple[torch.Tag, ...] = ()
    inputs: Callable[..., tuple] | None = None
    warm_shapes: tuple[Mapping[str, int], ...] = ()
    warm_dtypes: tuple[torch.dtype, ...] = (torch.bfloat16,)
    tolerance: Tolerance = Tolerance.rounded_once()

    def __post_init__(self) -> None:
        names = [impl.name for impl in self.impls]
        if self.schema is None:
            if not names or len(set(names)) != len(names):
                raise ValueError(f"op {self.name!r} needs implementations with distinct names, got {names}")
            return
        if len(set(names)) != len(names):
            raise ValueError(f"op {self.name!r} needs implementations with distinct names, got {names}")
        if self.fake is None or self.reference is None:
            raise ValueError(f"{self.qualname}: a schema-bearing op needs both fake and reference")
        if self.factories:
            unknown = [k for k in self.factories if k not in _PLATFORM_KEYS]
            if unknown:
                raise ValueError(f"{self.qualname}: unknown implementation keys {unknown}")
        if self.archs:
            for key in self.archs:
                platform, _, arch = key.partition(":")
                if platform not in _ARCH_PLATFORMS or not arch:
                    raise ValueError(f"{self.qualname}: {key!r} is not a '<platform>:<arch>' key")

    # --- table metadata & lookup --------------------------------------------

    def impl(self, name: str) -> Impl:
        for impl in self.impls:
            if impl.name == name:
                return impl
        raise KeyError(f"op {self.name!r} has no implementation {name!r}; it has "
                       f"{[impl.name for impl in self.impls]}")

    def shape_key(self, shape: Mapping[str, int]) -> tuple[tuple[str, int], ...]:
        if set(shape) != set(self.shape):
            raise ValueError(f"op {self.name!r} is keyed by {self.shape}, got {sorted(shape)}")
        return tuple(sorted((name, int(value)) for name, value in shape.items()))

    def format_shape(self, shape: Mapping[str, int]) -> str:
        """``E=128,N=1536,K=2048,top_k=8``: in declaration order, as the sweep takes it."""
        return ",".join(f"{name}={int(shape[name])}" for name in self.shape)

    def sweep_command(self, dtype: torch.dtype | str, shape: Mapping[str, int]) -> str | None:
        """The sweep that tunes (dtype, shape); None for a dtype the sweep doesn't time."""
        if self.sweep_dtypes is not None and dtype_name(dtype) not in self.sweep_dtypes:
            return None
        return (f"python -m benchmark.kernels.sweep {self.name} --dtype {dtype_name(dtype)} "
                f"--shape {self.format_shape(shape)}")

    def target(self, dtype: torch.dtype | str, shape: Mapping[str, int],
               device: torch.device | int | str | None = None) -> Target:
        self.shape_key(shape)
        return Target(_device(device), getattr(torch, dtype_name(dtype)),
                      {name: int(shape[name]) for name in self.shape})

    def unavailable(self, target: Target) -> dict[str, str]:
        """Why each implementation that can't run ``target`` can't."""
        reasons = {impl.name: impl.unavailable(target) for impl in self.impls}
        return {name: reason for name, reason in reasons.items() if reason is not None}

    def check_rows(self, rows: Rows, where: str) -> None:
        """Rows name this op's implementations, ascend, and end with the ``"*"`` row, which takes
        every count above the others. A table that stopped at a numeric row would hand its last
        row every larger count, which nobody measured."""
        if not rows:
            raise ValueError(f"{where}: {self.name} needs at least one row")
        for _, choice in rows:
            self.impl(choice.impl)
        keys = [key for key, _ in rows]
        if keys[-1] is not None or None in keys[:-1]:
            raise ValueError(f"{where}: {self.name}'s last row, and only it, must be '*'")
        if keys[:-1] != sorted(set(keys[:-1])):
            raise ValueError(f"{where}: {self.name}'s rows must ascend, one per count")
        if self.bucket is None and len(keys) > 1:
            raise ValueError(f"{where}: {self.name} has no bucket, so its '*' row is its only row")

    def row_for(self, rows: Rows, m: int) -> Choice:
        """The choice of ``rows`` that ``m`` tokens run."""
        return rows[bisect.bisect_left(row_bounds(rows), m)][1]

    def lookup(self, dtype: torch.dtype | str, shape: Mapping[str, int],
               device: torch.device | int | str | None = None) -> TableEntry | None:
        """The tuned entry for (dtype, shape) on ``device`` (the current GPU by default), or None
        where the caller's built-in configs apply: off GPU, and where no table has the shape. The
        ``MSTAR_KERNEL_TABLES`` directories come first, then the package's; in each, the GPU
        model's file, then its architecture's. Looked up and logged once per process; a caller
        keeps what it needs from the entry rather than looking it up per step."""
        dev = _device(device)
        if dev.type != "cuda":
            return None
        key = (self.name, dtype_name(dtype), self.shape_key(shape), dev)
        if key not in _LOOKUPS:
            _LOOKUPS[key] = self._lookup(dtype_name(dtype), shape, dev)
        return _LOOKUPS[key]

    def _lookup(self, dtype: str, shape: Mapping[str, int], device: torch.device) -> TableEntry | None:
        dev = device_key(device)
        if dev is None:
            return None
        what = f"{self.name} {dtype} {self.format_shape(shape)}"
        entry = next(iter(find_entries(self.name, dev, dtype, self.shape_key(shape))), None)
        if entry is None:
            command = self.sweep_command(dtype, shape)
            logger.info("kernel table: no %s entry for %s; built-in configs. To tune it: %s", what, dev.name,
                        command or "the sweep doesn't time this dtype; measure an entry end to end "
                        "(benchmark/kernels/README.md)")
            return None
        self.check_rows(entry.rows, entry.source)
        logger.info("kernel table: %s on %s: %s (from %s, swept on %s, %s)", what, dev.name,
                    describe_rows(entry.rows), entry.source, entry.provenance.get("device"),
                    entry.provenance.get("date"))
        return entry

    # --- torch.library op dispatch ------------------------------------------

    @property
    def qualname(self) -> str:
        return f"{NAMESPACE}::{self.name}"

    @property
    def factory_keys(self) -> tuple[str, ...]:
        return (*(self.factories or ()), *(self.archs or ()))

    def _runtime(self) -> _OpRuntime:
        rt = _RUNTIMES.get(self.name)
        if rt is None:
            raise RuntimeError(f"kernel op {self.name!r} has no bound torch.library schema")
        return rt

    @property
    def op(self) -> torch._ops.OpOverloadPacket:
        self._runtime()
        return getattr(getattr(torch.ops, NAMESPACE), self.name)

    @property
    def dispatch(self) -> PlatformDispatch:
        """What accelerator tensors reach: the implementation for this process's
        platform and architecture, called with the op's arguments."""
        return self._runtime().dispatch

    def __call__(self, *args, **kwargs):
        return self.op(*args, **kwargs)

    def implementation_key(self) -> str | None:
        """Which implementation this process runs: a factory/arch key, ``"reference"``,
        or None when calling it on a GPU would raise. Runs no factory."""
        rt = self._runtime()
        key = rt.dispatch.selected_key()
        if key == "default" and rt.default_is_reference:
            return "reference"
        return key

    def implementation(self) -> Callable[..., Any]:
        """The callable accelerator tensors reach, running its factory on first use."""
        return self._runtime().dispatch.resolve()

    def unavailable_reason(self) -> str | None:
        """None when an implementation (not the reference fallback) serves this
        platform; otherwise why not. Runs the factory, so call it at build time,
        never inside a capture."""
        rt = self._runtime()
        key = rt.dispatch.selected_key()
        if key is None:
            return f"no implementation for platform {current_platform.name}"
        if key == "default" and rt.default_is_reference:
            return f"no implementation for platform {current_platform.name}; runs the reference"
        rt.dispatch.resolve()
        return rt.failures.get(key)

    def mutated_args(self) -> tuple[int, ...]:
        """Positions of the arguments the op writes in place."""
        schema = self.op.default._schema
        return tuple(
            i for i, arg in enumerate(schema.arguments)
            if arg.alias_info is not None and arg.alias_info.is_write
        )

    def warm(
        self,
        shapes: Iterable[Mapping[str, int]] | None = None,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> list[Mapping[str, int]]:
        """Resolve the implementation and run the op once on synthetic inputs of each
        shape (``warm_shapes`` by default) on ``device`` (the current GPU by default),
        so imports, JIT builds and autotuning happen now and not inside a captured graph."""
        device = torch.device(device if device is not None else "cuda")
        if device.type != "cpu":
            self.implementation()
        if self.inputs is None:
            return []
        dtype = dtype or self.warm_dtypes[0]
        ran = []
        for shape in self.warm_shapes if shapes is None else shapes:
            self.op(*self.inputs(shape, dtype, device, None))
            ran.append(shape)
        return ran

    def describe(self, probe: bool = False) -> dict[str, Any]:
        """Structured summary for ``python -m mstar.kernels``."""
        info: dict[str, Any] = {
            "name": self.name,
            "op": self.qualname if self.schema is not None else self.name,
            "schema": self.schema,
            "shape": list(self.shape),
            "bucket": self.bucket,
            "table_impls": [impl.name for impl in self.impls],
        }
        if self.schema is not None:
            assert self.reference is not None
            info.update(
                impls=list(self.factory_keys),
                reference=f"{self.reference.__module__}.{self.reference.__qualname__}",
                fallback_to_reference=self.fallback_to_reference,
                tolerance=dataclasses.asdict(self.tolerance),
                warm_shapes=[dict(s) for s in self.warm_shapes],
            )
            if probe:
                reason = self.unavailable_reason()
                key = self.implementation_key()
                info["platform"] = current_platform.name
                info["implementation"] = key
                info["unavailable_reason"] = reason
                if key == "reference" or (reason and self.fallback_to_reference):
                    info["runs"] = "reference"
                elif reason:
                    info["runs"] = None
                else:
                    info["runs"] = key
        else:
            info["impls"] = [impl.name for impl in self.impls]
            if probe:
                info["platform"] = current_platform.name
        return info


def _reference_factory(op: KernelOp, reason: str) -> Factory:
    assert op.reference is not None
    reference = op.reference

    def build():
        logger.warning("%s runs its torch reference on %s: %s", op.qualname, current_platform.name, reason)
        return reference

    return build


def _guard_factory(op: KernelOp, key: str, factory: Factory, failures: dict[str, str]) -> Factory:
    """``factory``, recording why it failed; a failure leaves the reference (with
    ``fallback_to_reference``) or a callable that raises."""

    def build():
        try:
            impl = factory()
        except Exception as exc:  # noqa: BLE001  any import or build error
            error = exc
        else:
            failures.pop(key, None)
            return impl
        reason = f"{type(error).__name__}: {error}"
        failures[key] = reason
        if op.fallback_to_reference:
            return _reference_factory(op, reason)()

        def unavailable(*args, **kwargs):
            raise RuntimeError(f"{op.qualname} cannot run on {key}: {reason}") from error

        return unavailable

    return build


def _bind_schema_op(op: KernelOp) -> _OpRuntime:
    assert op.schema is not None and op.fake is not None and op.reference is not None
    failures: dict[str, str] = {}
    guarded_factories = {
        key: _guard_factory(op, key, factory, failures)
        for key, factory in (op.factories or {}).items()
    }
    guarded_archs = {
        key: _guard_factory(op, key, factory, failures)
        for key, factory in (op.archs or {}).items()
    }
    default = guarded_factories.pop("default", None)
    default_is_reference = default is None and op.fallback_to_reference
    if default_is_reference:
        default = _reference_factory(op, "no implementation for this platform")
    dispatch = PlatformDispatch(
        op.qualname,
        default=default,
        archs=guarded_archs,
        on_reset=failures.clear,
        **guarded_factories,
    )

    def accelerated(*args, **kwargs):
        return dispatch(*args, **kwargs)

    accelerated.__name__ = f"{op.name}_accelerated"
    parsed = torch._C.parse_schema(op.qualname + op.schema)
    mutated = tuple(
        arg.name for arg in parsed.arguments if arg.alias_info is not None and arg.alias_info.is_write
    )
    op_def = torch.library.custom_op(
        op.qualname,
        op.reference,
        mutates_args=mutated,
        schema=op.schema,
        tags=op.tags or None,
    )
    # torch calls AMD GPUs "cuda" devices too: the dispatch picks by platform
    op_def.register_kernel("cuda")(accelerated)
    op_def.register_kernel("xpu")(accelerated)
    op_def.register_fake(op.fake)
    return _OpRuntime(dispatch=dispatch, failures=failures, default_is_reference=default_is_reference)


def _device(device: torch.device | int | str | None) -> torch.device:
    """The device a lookup is for: an index or an index-less ``cuda`` means that GPU or the
    current one; None, the current GPU, or the CPU without one."""
    if isinstance(device, int):
        return torch.device("cuda", device)
    if device is None:
        return torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


def register(op: KernelOp) -> KernelOp:
    """Add ``op`` under its name. A second op with the same name is a bug, not an override.
    If ``op.schema`` is set, binds ``mstar::<name>`` on the shared ``torch.library`` fragment."""
    existing = _OPS.get(op.name)
    if existing is not None:
        if existing != op:
            raise ValueError(f"kernel op {op.name!r} is already registered")
        return existing
    if op.schema is not None:
        _RUNTIMES[op.name] = _bind_schema_op(op)
    _OPS[op.name] = op
    return op


def get_op(name: str) -> KernelOp:
    """The op registered as ``name`` (or ``"mstar::<name>"``), importing its module if needed."""
    name = name.removeprefix(f"{NAMESPACE}::")
    if name not in _OPS and name in _OP_MODULES:
        importlib.import_module(_OP_MODULES[name])
    try:
        return _OPS[name]
    except KeyError:
        raise KeyError(f"no kernel op {name!r}; known: {op_names()}") from None


def op_names() -> list[str]:
    return sorted(set(_OPS) | set(_OP_MODULES))


def load_all(*, ignore_import_errors: bool = False) -> list[KernelOp]:
    """Import every module in ``_OP_MODULES``, then return all registered ops sorted by name."""
    for module in dict.fromkeys(_OP_MODULES.values()):
        try:
            importlib.import_module(module)
        except ImportError as exc:
            if not ignore_import_errors:
                raise
            logger.debug("skipping kernel module %s: %s", module, exc)
    return [_OPS[name] for name in sorted(_OPS)]


def on_reset(hook: Callable[[], None]) -> Callable[[], None]:
    """Run ``hook`` in :func:`reset_lookups`: for a module's own cache of what it looked up."""
    _RESET_HOOKS.append(hook)
    return hook


def reset_dispatches() -> None:
    """Drop every op's cached platform implementation and failure record."""
    PlatformDispatch.reset_all()


def reset_lookups() -> None:
    """Forget lookups and loaded tables, so the next lookup reads the files again (tests, and a
    sweep that just wrote one). Code already compiled or captured keeps the configs it looked
    up: a process serves the tables it started with."""
    _LOOKUPS.clear()
    load_table.cache_clear()
    for hook in _RESET_HOOKS:
        hook()
