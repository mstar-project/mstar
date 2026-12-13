"""Decode-sized GEMMs for captured buckets on AMD GPUs.

A linear with up to 16 rows is a weight stream. On ``gfx942``, AITER's
``wvSpltK`` reads the weight once across every CU and beats hipBLASLt at 1-2
rows when the activations fit in LDS (``rows * K <= 32768``), ``N`` is even,
``K % 8 == 0``, and there is no bias. ``mstar::decode_gemv``, a Triton weight
stream with split-K (``mstar.kernels.triton.gemv``), serves 1-16 rows (with a
single-rounding bias epilogue), and ``mstar::decode_gemv_silu_mul`` folds a
gated MLP's ``silu(gate) * up`` into the gate/up projection's store.
``mstar::decode_linear`` runs a stack-matched tuned hipBLASLt solution through
AITER for exact row buckets up to ``DECODE_LINEAR_MAX_ROWS`` rows.

Two Inductor graph passes swap qualifying linears for these ops:
``DecodeLinearPrePass`` before decomposition (where ``F.linear`` and the gated
``silu(gate) * up`` pattern are intact) and ``DecodeGemmPass`` after (for
``aten.mm`` / ``aten.addmm`` that appear in the lowered graph). Which kernel
serves each shape comes from the ``decode_gemm`` kernel table
(``mstar/kernels/tables/decode_gemm/``): ``"aiter"``, ``"triton"``,
``"hipblaslt_tuned"``, or ``"hipblaslt"`` (left to Inductor) for a linear, and
``"fused"`` or ``"unfused"`` for a gated gate/up projection. Without a table
entry, 1-2 row unbiased ``bfloat16`` linears on ``gfx942`` within the measured
shape range (``N >= 1024``, ``K <= 12288``, ``rows * K <= 32768``, even ``N``,
``K % 8 == 0``) go to AITER and everything else stays on hipBLASLt.
``RocmPlatform.inductor_overrides`` installs these passes for
non-packed buckets up to ``DECODE_GEMV_MAX_ROWS`` tokens and for non-packed
one-token-per-row decode buckets up to ``DECODE_LINEAR_MAX_ROWS`` rows when
stack-matched wide tuned hipBLASLt entries are active. Set
``MSTAR_ROCM_DECODE_GEMM=0`` to disable the passes altogether.

AITER and Triton are imported on first call, never at module import.
"""

from __future__ import annotations

import bisect
import functools
import hashlib
import logging
import operator
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch._inductor.custom_graph_pass import CustomGraphPass, get_hash_for_files

from mstar.kernels.registry import (
    Impl,
    KernelOp,
    Tolerance,
    on_reset,
    register,
    row_bounds,
)
from mstar.kernels.table import Choice, TableEntry, candidate_files, device_key, load_table

logger = logging.getLogger(__name__)

# Environment switch to disable decode GEMM graph passes ("0", "false", "off", "no")
DISABLE_ENV = "MSTAR_ROCM_DECODE_GEMM"
# What AITER's wvSpltK serves on gfx942 when no tuned entry says otherwise (measured range)
AITER_DEFAULT_MAX_ROWS = 2
AITER_DEFAULT_MIN_N = 1024
AITER_DEFAULT_MAX_K = 12288
# Hard upper bound for AITER's wvSpltK kernel (enforced on table rows too)
AITER_MAX_ROWS = 4
# wvSpltK's fast variant holds activations in LDS (rows * K <= 32 Ki elements)
AITER_LDS_ELEMENTS = 32 * 1024
# Largest bucket the Triton decode GEMV kernels serve
DECODE_GEMV_MAX_ROWS = 16
# Largest decode bucket a tuned hipBLASLt solution serves
DECODE_LINEAR_MAX_ROWS = 128
# Architectures where no-table AITER fallback is measured and enabled
_AITER_DEFAULT_ARCHS = ("gfx942",)
# Architectures where decode_gemm passes can activate (tables on all, AITER default on gfx942 only)
_PASS_ARCHS = ("gfx90a", "gfx942", "gfx950")
IMPLS = ("aiter", "triton", "hipblaslt_tuned", "hipblaslt")
_GATED_IMPLS = ("fused", "unfused")
_DTYPES = (torch.bfloat16, torch.float16)
# Shapes already logged once per process
_logged: set[tuple] = set()

DECODE_GEMM = register(KernelOp(
    name="decode_gemm",
    shape=("N", "K", "gated"),
    bucket="M",
    impls=(
        Impl("aiter", tolerance=Tolerance(2**-6, 2**-5)),
        Impl("triton", tolerance=Tolerance(2**-6, 2**-5)),
        Impl("fused", tolerance=Tolerance(2**-6, 2**-5)),
        Impl("unfused", tolerance=Tolerance(2**-6, 2**-5)),
        Impl("hipblaslt_tuned", tolerance=Tolerance(2**-6, 2**-5)),
        Impl("hipblaslt", tolerance=Tolerance(2**-6, 2**-5)),
    ),
    sweep_dtypes=("bfloat16",),
    doc="ROCm decode-sized linears and gated gate/up projections (AITER, Triton GEMV, tuned hipBLASLt).",
))


def _is_disabled() -> bool:
    return os.environ.get(DISABLE_ENV, "").strip().lower() in ("0", "false", "off", "no")


def aiter_fits(
    rows: int, n: int, k: int, *, bias_is_none: bool = True, max_rows: int = AITER_MAX_ROWS,
) -> bool:
    """Whether ``[rows, k] @ [n, k].T`` satisfies AITER ``wvSpltK``'s fast-path
    constraints: unbiased, ``0 < rows <= max_rows``, activations within LDS
    (``rows * k <= 32768``), even ``n``, and ``k % 8 == 0``."""
    return (
        bias_is_none
        and 0 < rows <= max_rows
        and rows * k <= AITER_LDS_ELEMENTS
        and n > 0 and n % 2 == 0
        and k >= 8 and k % 8 == 0
    )


def aiter_default_applies(
    rows: int,
    n: int,
    k: int,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | int | None = None,
    has_bias: bool = False,
) -> bool:
    """Whether an off-table linear defaults to AITER ``wvSpltK`` on this device:
    measured ``gfx942`` ``bfloat16`` range (``N >= 1024``, ``K <= 12288``,
    1-2 rows, unbiased, and within ``aiter_fits`` hardware bounds)."""
    return (
        dtype == torch.bfloat16
        and n >= AITER_DEFAULT_MIN_N
        and k <= AITER_DEFAULT_MAX_K
        and _have_aiter()
        and _on_aiter_default_arch(device)
        and aiter_fits(rows, n, k, bias_is_none=not has_bias, max_rows=AITER_DEFAULT_MAX_ROWS)
    )


@functools.cache
def _cu_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _have_aiter() -> bool:
    from mstar.utils.aiter import unavailable_reason

    return unavailable_reason("aiter.ops.custom", ("wvSpltK",)) is None


def _on_aiter_default_arch(device: torch.device | int | None = None) -> bool:
    from mstar.platforms import current_platform

    if not current_platform.is_rocm():
        return False
    try:
        arch = current_platform.arch(device)
    except (AssertionError, RuntimeError):
        return False
    return arch in _AITER_DEFAULT_ARCHS


def _probe_stack() -> str | None:
    """Only loaded, usable hipBLASLt extensions can run tuned solutions."""
    if not torch.cuda.is_available() or not _have_aiter():
        return None
    from mstar.platforms.interface import hipblaslt_stack

    try:
        _aiter_hipb()
    except Exception:  # noqa: BLE001
        logger.warning("AITER hipBLASLt extension unavailable, skipping tuned solutions", exc_info=True)
        return None
    return hipblaslt_stack()


_stack_warned: set[str] = set()
_solution_stack: str | None = None
_SOLUTION_CACHE: dict[tuple, int | None] = {}


def _stack() -> str | None:
    """Check the mapped libraries at compile time and on the first call per shape.

    A lazy import may load hipBLASLt or map a second copy. Discard solution IDs
    when that changes, so warm decode calls only need a shape-cache lookup.
    """
    global _solution_stack
    current = _probe_stack()
    if current != _solution_stack:
        _SOLUTION_CACHE.clear()
        _solution_stack = current
    return current


def _entry_solutions_apply(entry: TableEntry, cur: str | None) -> bool:
    """Whether ``entry``'s hipBLASLt solution IDs apply on this HIP + hipBLASLt stack."""
    stack = entry.provenance.get("stack")
    if cur is None or stack != cur:
        if entry.source not in _stack_warned:
            _stack_warned.add(entry.source)
            logger.warning(
                "decode_gemm table %s was tuned on %s, not %s: hipBLASLt solutions skipped",
                entry.source, stack, cur,
            )
        return False
    return True


def _lookup_entry(
    n: int, k: int, gated: int, dtype: torch.dtype = torch.bfloat16, device: torch.device | int | None = None,
) -> TableEntry | None:
    if device is None and not torch.cuda.is_available():
        return None
    return DECODE_GEMM.lookup(dtype, {"N": n, "K": k, "gated": gated}, device)


def _row_for(entry: TableEntry, rows: int) -> tuple[int | None, Choice]:
    bounds = row_bounds(entry.rows)
    return entry.rows[bisect.bisect_left(bounds, rows)]


def _choice_for(
    rows: int, n: int, k: int, gated: int = 0,
    dtype: torch.dtype = torch.bfloat16, device: torch.device | int | None = None,
    has_bias: bool = False,
) -> tuple[Choice, TableEntry | None, int | None]:
    entry = _lookup_entry(n, k, gated, dtype=dtype, device=device)
    if entry is None:
        if gated:
            return Choice("unfused"), None, None
        if aiter_default_applies(rows, n, k, dtype=dtype, device=device, has_bias=has_bias):
            return Choice("aiter"), None, None
        return Choice("hipblaslt"), None, None
    bucket, choice = _row_for(entry, rows)
    return choice, entry, bucket


def gemv_impl(
    rows: int, n: int, k: int,
    dtype: torch.dtype = torch.bfloat16, device: torch.device | int | None = None,
    has_bias: bool = False,
) -> str:
    """Which kernel serves ``[rows, k] @ [n, k].T`` here: ``"aiter"``,
    ``"triton"``, ``"hipblaslt_tuned"``, or ``"hipblaslt"``."""
    choice, entry, bucket = _choice_for(
        rows, n, k, gated=0, dtype=dtype, device=device, has_bias=has_bias,
    )
    impl = choice.impl
    if impl not in IMPLS:
        raise ValueError(f"decode_gemm table names an invalid linear implementation {impl!r}")
    if impl == "aiter":
        if not (_have_aiter() and aiter_fits(rows, n, k, bias_is_none=not has_bias, max_rows=AITER_MAX_ROWS)):
            return "hipblaslt"
    if impl == "triton" and rows > DECODE_GEMV_MAX_ROWS:
        return "hipblaslt"
    if impl == "hipblaslt_tuned":
        if (has_bias or dtype != torch.bfloat16 or bucket != rows
                or entry is None or not _entry_solutions_apply(entry, _stack())):
            return "hipblaslt"
    return impl


def fuses_silu_mul(
    rows: int, n: int, k: int,
    dtype: torch.dtype = torch.bfloat16, device: torch.device | int | None = None,
) -> bool:
    """Whether a gated MLP's gate/up projection of stacked width ``n`` and its
    ``silu(gate) * up`` run as one ``decode_gemv_silu_mul`` here."""
    if rows > DECODE_GEMV_MAX_ROWS:
        return False
    choice, _, _ = _choice_for(rows, n, k, gated=1, dtype=dtype, device=device)
    if choice.impl not in _GATED_IMPLS:
        raise ValueError(f"decode_gemm table names an invalid gated implementation {choice.impl!r}")
    return choice.impl == "fused"


def _triton_knobs(
    rows: int, n: int, k: int, gated: int, dtype: torch.dtype, device: torch.device,
) -> Mapping[str, Any]:
    from mstar.kernels.triton import gemv as triton_gemv

    choice, _, _ = _choice_for(rows, n, k, gated=gated, dtype=dtype, device=device)
    cfg = choice.config or {}
    return {**triton_gemv.DEFAULT_KNOBS, **{kk: vv for kk, vv in cfg.items() if kk in triton_gemv.KNOBS}}


def _decode_solution(
    rows: int, n: int, k: int, dtype: torch.dtype = torch.bfloat16, device: torch.device | int | None = None,
) -> int | None:
    choice, entry, bucket = _choice_for(rows, n, k, gated=0, dtype=dtype, device=device)
    if (choice.impl != "hipblaslt_tuned" or entry is None or bucket != rows
            or not _entry_solutions_apply(entry, _stack())):
        return None
    if choice.config is None or "solution" not in choice.config:
        return None
    return int(choice.config["solution"])


# --- custom ops --------------------------------------------------------------------------------

def _linear_ref(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    out = x @ weight.T
    return out if bias is None else out + bias


def _silu_mul_ref(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    gate, up = (x @ weight.T).split(weight.shape[0] // 2, dim=-1)
    return F.silu(gate) * up


@functools.cache
def _aiter_wv_spltk():
    from aiter.ops.custom import wvSpltK

    return wvSpltK


@functools.cache
def _aiter_hipb():
    import aiter

    aiter.hipb_create_extension()
    return aiter.hipb_mm


def _run_skinny_gemm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    from mstar.platforms import current_platform

    if (
        bias is not None
        or not weight.is_contiguous()
        or not (current_platform.is_rocm() and x.is_cuda and _have_aiter())
        or not aiter_fits(x.shape[0], weight.shape[0], x.shape[1], bias_is_none=True, max_rows=AITER_MAX_ROWS)
    ):
        return _linear_ref(x, weight, bias)
    x = x.contiguous()
    out = torch.empty((x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)
    _aiter_wv_spltk()(weight, x, out, x.shape[0], _cu_count(x.device.index or 0))
    return out


@torch.library.custom_op("mstar::skinny_gemm", mutates_args=())
def skinny_gemm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    return _run_skinny_gemm(x, weight, bias)


@skinny_gemm.register_fake
def _skinny_gemm_fake(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


# Same op with flexible_layout so Inductor can finish the norm feeding a 1-row
# GEMM in one kernel without forcing an extra copy. Not used for 2+ rows.
@torch.library.custom_op("mstar::skinny_gemm_any", mutates_args=(), tags=(torch.Tag.flexible_layout,))
def skinny_gemm_any(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    return _run_skinny_gemm(x, weight, bias)


@skinny_gemm_any.register_fake
def _skinny_gemm_any_fake(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


_TRITON_GEMV_CACHE: dict[tuple, Any] = {}
_TRITON_SILU_CACHE: dict[tuple, Any] = {}


def _clear_caches() -> None:
    _TRITON_GEMV_CACHE.clear()
    _TRITON_SILU_CACHE.clear()
    _SOLUTION_CACHE.clear()
    _stack_warned.clear()


on_reset(_clear_caches)
on_reset(_cu_count.cache_clear)


@torch.library.custom_op("mstar::decode_gemv", mutates_args=())
def decode_gemv(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    if not x.is_cuda or (bias is not None and bias.stride(-1) != 1):
        return _linear_ref(x, weight, bias)
    from mstar.kernels.triton import gemv as triton_gemv

    key = (x.device.index or 0, x.dtype, x.shape[0], weight.shape[0], x.shape[1])
    knobs = _TRITON_GEMV_CACHE.get(key)
    if knobs is None:
        knobs = _triton_knobs(x.shape[0], weight.shape[0], x.shape[1], 0, x.dtype, x.device)
        _TRITON_GEMV_CACHE[key] = knobs
    return triton_gemv.decode_gemv(x, weight, bias, knobs=knobs)


@decode_gemv.register_fake
def _decode_gemv_fake(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


@torch.library.custom_op("mstar::decode_gemv_silu_mul", mutates_args=())
def decode_gemv_silu_mul(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if not x.is_cuda:
        return _silu_mul_ref(x, weight)
    from mstar.kernels.triton import gemv as triton_gemv

    key = (x.device.index or 0, x.dtype, x.shape[0], weight.shape[0], x.shape[1])
    knobs = _TRITON_SILU_CACHE.get(key)
    if knobs is None:
        knobs = _triton_knobs(x.shape[0], weight.shape[0], x.shape[1], 1, x.dtype, x.device)
        _TRITON_SILU_CACHE[key] = knobs
    return triton_gemv.decode_gemv_silu_mul(x, weight, knobs=knobs)


@decode_gemv_silu_mul.register_fake
def _decode_gemv_silu_mul_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0] // 2))


@torch.library.custom_op("mstar::decode_linear", mutates_args=())
def decode_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    from mstar.platforms import current_platform

    if bias is not None or x.dtype != torch.bfloat16 or not (
        current_platform.is_rocm() and x.is_cuda and _have_aiter()
    ):
        return F.linear(x, weight, bias)
    key = (x.device.index or 0, x.dtype, x.shape[0], weight.shape[0], x.shape[1])
    if key not in _SOLUTION_CACHE:
        _SOLUTION_CACHE[key] = _decode_solution(x.shape[0], weight.shape[0], x.shape[1], x.dtype, x.device)
    solution = _SOLUTION_CACHE[key]
    if solution is None:
        return F.linear(x, weight, bias)
    return _aiter_hipb()(x.contiguous(), weight.contiguous().t(), solution)


@decode_linear.register_fake
def _decode_linear_fake(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


# --- Inductor graph passes ---------------------------------------------------------------------

def _val(node):
    """A node's fake value: ``val`` after AOT, ``example_value`` in Dynamo's graph."""
    if not isinstance(node, torch.fx.Node):
        return None
    return node.meta.get("val", node.meta.get("example_value"))


def _weight_of(node) -> torch.fx.Node | None:
    """``w`` when ``node`` is ``w`` transposed (how a linear reaches ``mm``)."""
    if not isinstance(node, torch.fx.Node) or node.op != "call_function":
        return None
    aten = torch.ops.aten
    if node.target is aten.permute.default and list(node.args[1]) == [1, 0]:
        return node.args[0]
    if node.target is aten.t.default:
        return node.args[0]
    return None


def _shape(x, weight, bias) -> tuple[int, int, int, torch.dtype] | None:
    """``(rows, n, k, dtype)`` when ``x @ weight.T (+ bias)`` is a GEMM the
    decode kernels can serve: up to ``DECODE_LINEAR_MAX_ROWS`` rows, fp16/bf16,
    K a multiple of 8, contiguous [N, K] weight with N > 8, bias absent, [N]
    or [rows, N]; else None."""
    xv, wv = _val(x), _val(weight)
    if not isinstance(xv, torch.Tensor) or not isinstance(wv, torch.Tensor):
        return None
    if xv.dim() != 2 or wv.dim() != 2 or xv.dtype not in _DTYPES or wv.dtype != xv.dtype:
        return None
    rows, k = xv.shape
    n, wk = wv.shape
    if not all(isinstance(d, int) for d in (rows, k, n, wk)):
        return None  # symbolic: a forward compiled for any batch
    if not 1 <= rows <= DECODE_LINEAR_MAX_ROWS or k != wk or k < 8 or k % 8 or n <= 8:
        return None
    if not wv.is_contiguous():
        return None
    if bias is not None:
        bv = _val(bias)
        if not isinstance(bv, torch.Tensor) or bv.dtype != xv.dtype:
            return None
        if tuple(bv.shape) not in ((n,), (rows, n)):
            return None
        stride_last = bv.stride(-1)
        if not isinstance(stride_last, int) or stride_last != 1:
            return None
    return rows, n, k, xv.dtype


def _operand_device(x, weight) -> torch.device | None:
    """Return the CUDA device of the FX operands when available, else None."""
    for node in (x, weight):
        val = _val(node)
        if isinstance(val, torch.Tensor) and val.device.type == "cuda":
            return val.device
    return None


def _op_for(x, weight, bias):
    """The op to run ``x @ weight.T (+ bias)`` as, or None to leave it to Inductor."""
    info = _shape(x, weight, bias)
    if info is None:
        return None
    rows, n, k, dtype = info
    impl = gemv_impl(rows, n, k, dtype=dtype, device=_operand_device(x, weight), has_bias=bias is not None)
    if impl == "aiter":
        return torch.ops.mstar.skinny_gemm_any if rows == 1 else torch.ops.mstar.skinny_gemm
    if impl == "triton":
        return torch.ops.mstar.decode_gemv
    # tuned hipBLASLt solutions were swept on bf16 without bias
    if impl == "hipblaslt_tuned" and bias is None and dtype == torch.bfloat16:
        return torch.ops.mstar.decode_linear
    return None


def _log_once(kind: str, shape: tuple[int, int, int]) -> None:
    if (kind, *shape) not in _logged:
        _logged.add((kind, *shape))
        logger.info("decode GEMM on %s: rows=%d n=%d k=%d", kind, *shape)


def _rewrite(graph: torch.fx.Graph, node: torch.fx.Node, x, weight, bias) -> bool:
    op = _op_for(x, weight, bias)
    if op is None:
        return False
    info = _shape(x, weight, bias)
    assert info is not None
    with graph.inserting_before(node):
        new = graph.call_function(op.default, (x, weight, bias))
    new.meta.update(node.meta)
    _log_once(op.default.name().removeprefix("mstar::") + (" + bias" if bias is not None else ""), info[:3])
    node.replace_all_uses_with(new)
    graph.erase_node(node)
    return True


_SPLITS = ("split", torch.split, torch.Tensor.split)
_SILUS = (F.silu,)
_MULS = (operator.mul, torch.mul, torch.Tensor.mul)
_LINEAR_TARGETS = (torch._C._nn.linear, torch.nn.functional.linear)


def _is_call(node, targets) -> bool:
    return isinstance(node, torch.fx.Node) and node.op in ("call_function", "call_method") and node.target in targets


def _gated_activation(node: torch.fx.Node):
    """``(linear, x, weight, info)`` when ``node`` is ``silu(gate) * up`` for
    ``gate, up = linear(x, weight).split(n // 2, dim=-1)`` with no other use of
    the linear or its halves; else None."""
    if not _is_call(node, _MULS) or len(node.args) != 2 or node.kwargs:
        return None
    act, up = node.args
    if not _is_call(act, _SILUS) or act.kwargs.get("inplace") or len(act.args) != 1:
        return None
    gate = act.args[0]
    for half in (gate, up):
        if not _is_call(half, (operator.getitem,)) or len(half.users) != 1:
            return None
    split = gate.args[0]
    if up.args[0] is not split or (gate.args[1], up.args[1]) != (0, 1) or not _is_call(split, _SPLITS):
        return None
    if len(split.users) != 2 or len(act.users) != 1:
        return None
    linear = split.args[0]
    if not _is_call(linear, _LINEAR_TARGETS) or not linear.args or len(linear.users) != 1:
        return None
    args = [*linear.args, None, None][:3]
    x, weight = args[0], linear.kwargs.get("weight", args[1])
    if linear.kwargs.get("bias", args[2]) is not None:
        return None
    info = _shape(x, weight, None)
    if info is None or info[1] % 2:
        return None
    size = split.args[1] if len(split.args) > 1 else split.kwargs.get("split_size")
    dim = split.args[2] if len(split.args) > 2 else split.kwargs.get("dim", 0)
    if size != info[1] // 2 or dim not in (-1, 1):
        return None
    return linear, x, weight, info


def _fuse_gated_activation(graph: torch.fx.Graph, node: torch.fx.Node) -> bool:
    match = _gated_activation(node)
    if match is None:
        return False
    linear, x, weight, info = match
    rows, n, k, dtype = info
    if not fuses_silu_mul(rows, n, k, dtype=dtype, device=_operand_device(x, weight)):
        return False
    # The pre-grad graph may mutate an operand after the linear but before the multiply.
    with graph.inserting_before(linear):
        new = graph.call_function(torch.ops.mstar.decode_gemv_silu_mul.default, (x, weight))
    new.meta.update(node.meta)
    _log_once("decode_gemv_silu_mul", (rows, n, k))
    node.replace_all_uses_with(new)
    act, up = node.args
    gate = act.args[0]
    split = gate.args[0]
    for dead in (node, act, gate, up, split, linear):
        graph.erase_node(dead)
    return True


class DecodeLinearPrePass(CustomGraphPass):
    """Dynamo's graph, before decomposition: fuses qualifying gated MLP
    ``silu(gate) * up`` projections and rewrites qualifying ``linear(x, w, b)``."""

    def __call__(self, graph: torch.fx.Graph) -> None:
        # gated activations first: they consume the gate/up linear
        for node in list(graph.nodes):
            _fuse_gated_activation(graph, node)
        for node in list(graph.nodes):
            if node.op != "call_function" or node.target not in _LINEAR_TARGETS or not node.args:
                continue
            args = [*node.args, None, None][:3]
            x = args[0]
            weight = node.kwargs.get("weight", args[1])
            bias = node.kwargs.get("bias", args[2])
            _rewrite(graph, node, x, weight, bias)

    def uuid(self) -> bytes:
        return _pass_hash()


class DecodeGemmPass(CustomGraphPass):
    """The lowered graph: rewrites qualifying ``mm(x, w.T)`` and ``addmm(b, x, w.T)``."""

    def __call__(self, graph: torch.fx.Graph) -> None:
        aten = torch.ops.aten
        for node in list(graph.nodes):
            if node.op != "call_function":
                continue
            if node.target is aten.mm.default and len(node.args) == 2 and not node.kwargs:
                bias, (x, wt) = None, node.args
            elif node.target is aten.addmm.default and len(node.args) == 3 and not node.kwargs:
                bias, x, wt = node.args
            else:
                continue
            weight = _weight_of(wt)
            if weight is None or not _rewrite(graph, node, x, weight, bias):
                continue
            if not wt.users:
                graph.erase_node(wt)

    def uuid(self) -> bytes:
        return _pass_hash()


def _device_table_paths() -> tuple[Path, ...]:
    if not torch.cuda.is_available():
        return ()
    dev = device_key()
    if dev is None:
        return ()
    return tuple(p for p in candidate_files(DECODE_GEMM.name, dev) if p.is_file())


@functools.cache
def _tuned_entries() -> tuple[TableEntry, ...]:
    """First entry per shape wins, so a shadowed table cannot activate hipBLASLt."""
    active = {}
    for path in _device_table_paths():
        for entry in load_table(path, DECODE_GEMM.name):
            active.setdefault((entry.dtype, entry.shape), entry)
    return tuple(e for e in active.values() if "hipblaslt_tuned" in e.impls())


def _pass_hash() -> bytes:
    """Inductor's cache key for the passes: this file, any active
    ``decode_gemm`` table, the loaded hipBLASLt stack identity, and AITER
    availability, so a table or runtime dependency change recompiles."""
    file_hash = get_hash_for_files((__file__, *(str(p) for p in _device_table_paths())))
    digest = hashlib.sha256(file_hash)
    stack = _stack() if _tuned_entries() else None
    digest.update(f"|aiter={int(_have_aiter())}|stack={stack!r}".encode())
    return digest.digest()


@functools.cache
def decode_gemm_passes() -> tuple[DecodeLinearPrePass, DecodeGemmPass] | None:
    """The (pre-grad, post-grad) passes, or None where no decode kernel can run."""
    if _is_disabled() or not torch.cuda.is_available():
        return None
    from mstar.platforms import current_platform

    if not current_platform.is_rocm():
        return None
    arch = current_platform.arch()
    if arch not in _PASS_ARCHS:
        return None
    has_default = arch in _AITER_DEFAULT_ARCHS and _have_aiter()
    if not has_default and not _device_table_paths():
        return None
    return DecodeLinearPrePass(), DecodeGemmPass()


def inductor_pass_overrides(
    num_tokens: int | None = None,
    rows: int | None = None,
    *,
    is_packed: bool = False,
) -> dict[str, object]:
    """Inductor custom-pass overrides for ROCm decode buckets, or empty.

    Packed prefill buckets (``is_packed=True``, ``force_prefill=True``) are
    excluded so singleton packed prefills (``num_tokens == rows == 1``) are not
    treated as decode buckets. Non-packed buckets up to ``DECODE_GEMV_MAX_ROWS``
    tokens and non-packed one-token-per-row decode buckets up to
    ``DECODE_LINEAR_MAX_ROWS`` rows (when stack-matched wide tuned hipBLASLt
    entries are active) install the passes.
    """
    if num_tokens is None or is_packed or _is_disabled():
        return {}
    from torch._inductor import config

    # User-supplied passes must keep their ordering and ownership of the graph.
    if config.pre_grad_custom_pass is not None or config.post_grad_custom_post_pass is not None:
        return {}
    decode = rows is not None and rows == num_tokens
    wide = decode and DECODE_GEMV_MAX_ROWS < num_tokens <= DECODE_LINEAR_MAX_ROWS and tunes_wide_decode()
    if (num_tokens <= DECODE_GEMV_MAX_ROWS or wide) and (passes := decode_gemm_passes()) is not None:
        return {
            "pre_grad_custom_pass": passes[0],
            "post_grad_custom_post_pass": passes[1],
        }
    return {}


def tunes_wide_decode() -> bool:
    """Whether any active ``decode_gemm`` table routes a decode bucket past
    ``DECODE_GEMV_MAX_ROWS`` to a tuned hipBLASLt solution valid on this stack."""
    if decode_gemm_passes() is None or not _have_aiter():
        return False
    wide = [
        entry for entry in _tuned_entries()
        if any(
            bucket is not None and DECODE_GEMV_MAX_ROWS < bucket <= DECODE_LINEAR_MAX_ROWS
            and choice.impl == "hipblaslt_tuned"
            for bucket, choice in entry.rows
        )
    ]
    if not wide:
        return False
    current = _stack()
    return any(_entry_solutions_apply(entry, current) for entry in wide)


on_reset(_tuned_entries.cache_clear)
on_reset(decode_gemm_passes.cache_clear)
