"""Linears in a low-precision dtype, opt-in per deployment (``linear_dtype``).

Three pieces, each declared once:

- a format (``LinearFormat``) owns its weight quantization, its activation quantization and its GEMM, as one
  ``mstar::<format>_linear`` op with a fake implementation, so a compiled forward sees one opaque node per linear;
  ``block_scaled.py`` declares ``mxfp8`` and ``nvfp4``, and ``fp8_formats.py`` ``fp8_block``;
- a linear kind says whether it takes a format (``quant_capability``), as ``lora_capability`` does for LoRA:
  ``nn.Linear``, ``FusedColumnLinear`` and the tensor-parallel column and row kinds do, and a kind that can't says
  why, so a declared linear is never skipped silently;
- a model declares which of its linears may go low precision and which stay bf16 (``QuantizableLinears``), and a
  deployment can keep more of them bf16 (``linear_keep_bf16``).

``quantize_at_load`` swaps the selected linears for ``QuantLinear``s, or a tensor-parallel linear's class for its
kind's ``quant_twin``, once, at load, after any LoRA merge and before compile. The output moves from the bf16
model's by the format's rounding, so it is a per-model quality call and off by default.
"""

from __future__ import annotations

import copy
import fnmatch
import importlib
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import ClassVar, NamedTuple

import torch
from torch import nn

from mstar.engine.resources.lora.config import LoraTarget
from mstar.model.components.lora.capable import LoraCapable, LoraOutputAdd, twin_class

logger = logging.getLogger(__name__)

BF16 = "bf16"
# a format's name -> the module that declares it, imported on first use (it registers its ops)
_FORMAT_MODULES = {
    "fp8_block": "mstar.model.components.fp8_formats",
    "mxfp8": "mstar.model.components.block_scaled",
    "nvfp4": "mstar.model.components.block_scaled",
}
LINEAR_DTYPES = (BF16, *_FORMAT_MODULES)
_FORMATS: dict[str, LinearFormat] = {}


class LinearFormat:
    """One low-precision linear format: what ``QuantLinear`` stores for a weight and how it runs a GEMM on it.

    A subclass names the buffers it stores (``buffers``), fills them from a bf16 weight (``quantize_weight``) and
    runs ``x @ W.T`` on them (``linear``), quantizing ``x`` itself. ``linear`` is what a compiled forward traces, so
    it should be one op (``torch.library``) with a fake implementation, or plain torch Inductor can fuse."""

    name: ClassVar[str]
    # the QuantLinear buffers ``linear`` takes after the activation, in order
    buffers: ClassVar[tuple[str, ...]]
    # the weight rows one scale covers
    n_block: ClassVar[int] = 1

    def unavailable_reason(self, device: torch.device) -> str | None:
        """None when this process runs the format's GEMM on ``device``; otherwise why not."""
        raise NotImplementedError

    def check(self, out_features: int, in_features: int, dtype: torch.dtype) -> None:
        """Raise ``ValueError`` for a weight the format's kernels can't take."""

    def quantize_weight(self, weight: torch.Tensor, input_amax: float | None) -> dict[str, torch.Tensor | None]:
        """``buffers`` for one ``[N, K]`` weight. ``input_amax`` is the largest magnitude the model declares this
        linear's input reaches (``QuantizableLinears.input_amax``), for a format whose activation scale has a range
        to place; None when it declares none."""
        raise NotImplementedError

    def linear(self, x: torch.Tensor, *buffers: torch.Tensor | None) -> torch.Tensor:
        """``x [M, K]`` (contiguous) times the stored weight, ``[M, N]`` in ``x``'s dtype."""
        raise NotImplementedError

    def __repr__(self) -> str:
        return self.name


def register_format(fmt: LinearFormat) -> LinearFormat:
    if fmt.name in _FORMATS:
        raise ValueError(f"linear format {fmt.name!r} is declared twice")
    _FORMATS[fmt.name] = fmt
    return fmt


def linear_format(name: str) -> LinearFormat:
    """The format ``linear_dtype: <name>`` runs."""
    if name not in _FORMAT_MODULES:
        raise ValueError(f"linear_dtype must be one of {LINEAR_DTYPES}, got {name!r}")
    if name not in _FORMATS:
        importlib.import_module(_FORMAT_MODULES[name])
    return _FORMATS[name]


def check_linear_dtype(linear_dtype: str) -> str:
    """A model config's ``linear_dtype``, checked when the model is constructed."""
    if linear_dtype not in LINEAR_DTYPES:
        raise ValueError(f"linear_dtype must be one of {LINEAR_DTYPES}, got {linear_dtype!r}")
    return linear_dtype


def check_linear_keep(keep: Sequence[str] | None, knob: str = "linear_keep_bf16") -> tuple[str, ...]:
    """A config's keep list: a list of patterns. A bare string would iterate as one-character patterns, and its
    ``*`` would keep every linear."""
    if keep is None:
        return ()
    if isinstance(keep, str) or not all(isinstance(p, str) for p in keep):
        raise ValueError(f"{knob} is a list of module-name patterns, got {keep!r}")
    return tuple(keep)


@dataclass(frozen=True)
class StepDtypes:
    """The dtype a transformer's quantizable linears run in on each denoise step (``linear_dtype_steps``): step
    ``k`` takes ``steps[k]``, and steps past the list its last entry. The DiT scaffold keys a step on it
    (``StepBucket``), so steps of two dtypes batch and capture apart."""

    steps: tuple[str, ...]

    @property
    def dtypes(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(self.steps))

    def at(self, step: int) -> str:
        return self.steps[min(step, len(self.steps) - 1)]


def check_linear_dtype_steps(steps: int | Sequence[str] | None, linear_dtype: str) -> StepDtypes | None:
    """A config's ``linear_dtype_steps``: a count of leading denoise steps that run bf16, or a dtype per step, each
    ``bf16`` or the deployment's ``linear_dtype``. None when every step runs ``linear_dtype``."""
    if steps is None:
        return None
    if isinstance(steps, bool) or not isinstance(steps, int | list | tuple):
        raise ValueError(f"linear_dtype_steps is a count of leading bf16 steps or a list of dtypes, got {steps!r}")
    if isinstance(steps, int):
        if steps < 0:
            raise ValueError(f"linear_dtype_steps must be >= 0, got {steps}")
        steps = [BF16] * steps + [linear_dtype]
    steps = tuple(steps)
    unknown = [dtype for dtype in steps if dtype not in (BF16, linear_dtype)]
    if not steps or unknown:
        raise ValueError(f"linear_dtype_steps entries are {BF16} or linear_dtype ({linear_dtype}), got {list(steps)}")
    if set(steps) == {linear_dtype}:
        return None
    return StepDtypes(steps)


class QuantWeight:
    """A linear whose weight is a `LinearFormat`'s buffers in place of a ``weight`` parameter. `QuantLinear` mixes it
    into an ``nn.Module``, and so does each tensor-parallel kind that names it as its ``quant_twin``."""

    fmt: LinearFormat
    # this rank's widths
    in_features: int
    out_features: int

    def _hold(self, fmt: LinearFormat, weight: torch.Tensor, input_amax: float | None) -> None:
        """Quantize ``weight`` (``[N, K]``, this rank's shard) into ``fmt``'s buffers and drop the ``weight``
        parameter. It stands in for a constructor, which a class swap doesn't run."""
        self.fmt = fmt
        self.out_features, self.in_features = weight.shape
        fmt.check(self.out_features, self.in_features, weight.dtype)
        tensors = fmt.quantize_weight(weight.detach(), input_amax)
        if "weight" in self._parameters:
            del self.weight
        for name, tensor in tensors.items():
            self.register_buffer(name, tensor)
        self._quantized = {name: tensor.dtype for name, tensor in tensors.items() if tensor is not None}
        self._attach_weight_loaders()

    def _attach_weight_loaders(self) -> None:
        """Give the format's buffers and the bias the loader that refuses. A tensor-parallel kind runs this again
        after a move, which would otherwise attach its bf16 loaders."""
        for name in (*self.fmt.buffers, "bias"):
            tensor = getattr(self, name, None)
            if tensor is not None:
                tensor.weight_loader = self.weight_loader

    def _gemm(self, x: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        """``x`` times the weight the format holds, plus ``bias`` when given."""
        # the kernels index rows as ``row * K``
        rows = x.reshape(-1, self.in_features).contiguous()
        out = self.fmt.linear(rows, *(getattr(self, name) for name in self.fmt.buffers))
        out = out.reshape(*x.shape[:-1], self.out_features)
        return out if bias is None else out + bias

    def weight_loader(self, param, loaded_weight, loaded_shard_id=None):
        raise ValueError(f"{type(self).__name__} holds its weight in {self.fmt.name}, quantized at load, and loads no "
                         "checkpoint tensor into it")

    def quantized_tensors(self) -> Mapping[str, torch.dtype]:
        """Each of the format's buffers, with the dtype the format made it in."""
        return self._quantized

    def lora_local_shape(self) -> tuple[int, int]:
        # the stored weight is packed; the delta is over the linear's own widths
        return self.in_features, self.out_features

    def quant_capability(self) -> QuantCapability:
        return QuantCapability(False, f"already {self.fmt.name}")


class QuantLinear(QuantWeight, nn.Module, LoraCapable):
    """``x @ W.T (+ b)`` with ``W`` held in a ``LinearFormat``; input of any rank, output in its dtype. Replaces the
    module that held the bf16 weight, so the weight's bytes go.

    LoRA-capable with the replaced linear's target: a bound delta reads the same bf16 input and adds to the output,
    so it doesn't see the format."""

    lora_twin = LoraOutputAdd

    def __init__(
        self, weight: torch.Tensor, bias: torch.Tensor | None, fmt: LinearFormat, *,
        input_amax: float | None = None, lora_target: LoraTarget | None = None,
    ):
        super().__init__()
        self._hold(fmt, weight, input_amax)
        self.register_buffer("bias", None if bias is None else bias.detach().clone())
        self._lora_target = lora_target or LoraTarget(
            in_features=self.in_features, out_slices=(self.out_features,), parallel="none",
        )

    @classmethod
    def from_linear(
        cls, linear: nn.Linear | nn.Module, fmt: LinearFormat, input_amax: float | None = None,
    ) -> QuantLinear:
        target = linear.lora_target() if isinstance(linear, LoraCapable) else None
        return cls(linear.weight, linear.bias, fmt, input_amax=input_amax, lora_target=target)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._gemm(x, self.bias)

    def lora_target(self) -> LoraTarget:
        return self._lora_target

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, format={self.fmt.name}"


class QuantCapability(NamedTuple):
    """Whether a linear kind can be replaced by a ``QuantLinear``; else ``reason`` says why not."""

    capable: bool
    reason: str | None = None


def quant_twin_class(module: nn.Module) -> type | None:
    """The class ``module`` swaps to when it holds a format: its family's ``quant_twin`` over its own kind. None for
    a kind that names no twin, which a ``QuantLinear`` replaces instead."""
    kind = type(module)
    family = next((c for c in kind.__mro__ if "quant_twin" in c.__dict__), None)
    return None if family is None else twin_class(kind, family.quant_twin, "Quant")


def quant_capability(module: nn.Module) -> QuantCapability | None:
    """How ``module`` takes a low-precision format, or None when it is no linear (a container, a norm, a conv).
    A linear kind declares it with a ``quant_capability()`` method; a plain ``nn.Linear`` (or a subclass that
    keeps its forward) is capable."""
    kind = type(module)
    declared = getattr(module, "quant_capability", None)
    if declared is not None:
        return declared()
    if not isinstance(module, nn.Linear):
        return None
    if "forward" in module.__dict__:
        return QuantCapability(False, f"{kind.__name__} has its forward replaced on the instance")
    if kind.forward is not nn.Linear.forward:
        return QuantCapability(False, f"{kind.__name__} subclasses nn.Linear with a forward of its own")
    return QuantCapability(True)


_RANGE = re.compile(r"(\d+)-(\d+)")


def matches(name: str, pattern: str) -> bool:
    """Whether a dotted module name matches ``pattern`` segment by segment: each segment is an ``fnmatch`` pattern
    for one name segment (``*`` never spans a dot) or an inclusive index range, so ``single_blocks.0-3.*`` names
    the first four single blocks' linears."""
    parts, pats = name.split("."), pattern.split(".")
    if len(parts) != len(pats):
        return False
    for part, pat in zip(parts, pats, strict=True):
        span = _RANGE.fullmatch(pat)
        if span is not None:
            if not part.isdigit() or not int(span.group(1)) <= int(part) <= int(span.group(2)):
                return False
        elif not fnmatch.fnmatchcase(part, pat):
            return False
    return True


@dataclass(frozen=True)
class QuantizableLinears:
    """A model's declaration over its linears' names (``matches`` patterns): the ones that may run low precision
    (``candidates``) and the ones that stay bf16 (``keep_bf16``). Every linear has to be in one or the other, so a
    new layer can't change dtype silently; ``keep_bf16`` wins where both match.

    ``input_amax`` maps patterns to the largest input magnitude measured on those linears, for a format whose
    activation scale has a range to place (NVFP4's). The first matching pattern counts. ``formats`` are the formats
    the model was measured in, the only ones a deployment may ask of it."""

    candidates: tuple[str, ...]
    keep_bf16: tuple[str, ...]
    input_amax: Mapping[str, float] = field(default_factory=dict)
    formats: frozenset[str] = frozenset()

    def selected(self, name: str, keep: tuple[str, ...] = ()) -> bool:
        if any(matches(name, pattern) for pattern in (*self.keep_bf16, *keep)):
            return False
        if any(matches(name, pattern) for pattern in self.candidates):
            return True
        raise ValueError(f"linear {name!r} is neither a low-precision candidate nor kept bf16")

    def amax_of(self, name: str) -> float | None:
        return next((amax for pattern, amax in self.input_amax.items() if matches(name, pattern)), None)


class LinearSettings(NamedTuple):
    """A model's three ``linear_*`` kwargs, checked in its constructor. ``what`` names the module in messages."""

    declaration: QuantizableLinears
    dtype: str
    keep_bf16: tuple[str, ...]
    steps: StepDtypes | None
    what: str


def check_linear_kwargs(
    declaration: QuantizableLinears, linear_dtype: str, linear_keep_bf16: Sequence[str] | None,
    linear_dtype_steps: int | Sequence[str] | None, what: str,
) -> LinearSettings:
    """The three ``linear_*`` kwargs as one `LinearSettings`. Raises ValueError for a format ``declaration`` doesn't
    list."""
    dtype = check_linear_dtype(linear_dtype)
    if dtype != BF16 and dtype not in declaration.formats:
        listed = ", ".join(sorted(declaration.formats)) or "none"
        raise ValueError(f"{what}: linear_dtype {dtype} is not among the formats it was measured in ({listed})")
    keep = check_linear_keep(linear_keep_bf16)
    return LinearSettings(declaration, dtype, keep, check_linear_dtype_steps(linear_dtype_steps, dtype), what)


class LinearSelection(NamedTuple):
    """What ``select_linears`` picked: the format, and the names to quantize with each one's declared input amax.
    Empty when nothing will be quantized."""

    fmt: LinearFormat | None
    names: tuple[str, ...]
    input_amax: tuple[float | None, ...] = ()


def select_linears(module: nn.Module, settings: LinearSettings) -> LinearSelection:
    """The linears of ``module`` (weights loaded) that ``settings`` would replace, checked: a keep pattern that names
    none of the candidates, a GPU without the format's GEMM, or a selected linear whose kind or widths the format
    can't take, raises before anything is replaced. ``bf16`` selects nothing."""
    linear_dtype, declaration, keep, what = settings.dtype, settings.declaration, settings.keep_bf16, settings.what
    linears: dict[str, nn.Module] = {}
    for name, child in module.named_modules():
        if quant_capability(child) is not None:
            linears[name] = child
    candidates = [name for name in linears if declaration.selected(name)]
    for pattern in keep:
        kept = [name for name in candidates if matches(name, pattern)]
        if not kept:
            raise ValueError(f"{what}: linear_keep_bf16 entry {pattern!r} names none of its candidate linears")
        logger.info("%s: linear_keep_bf16 %r keeps %d linears bf16: %s", what, pattern, len(kept), ", ".join(kept))
    if linear_dtype == BF16:
        return LinearSelection(None, ())
    fmt = linear_format(linear_dtype)
    names = tuple(name for name in candidates if declaration.selected(name, keep))
    if not names:
        logger.info("%s: linear_dtype %s selects no linear; staying bf16", what, linear_dtype)
        return LinearSelection(fmt, ())
    device = linears[names[0]].weight.device
    reason = fmt.unavailable_reason(device)
    if reason is not None:
        raise ValueError(f"{what}: linear_dtype {linear_dtype} can't run on {device}: {reason}")
    for name in names:
        capability = quant_capability(linears[name])
        if not capability.capable:
            raise ValueError(f"{what}: {name!r} can't run {linear_dtype}: {capability.reason}")
        out_features, in_features = linears[name].weight.shape
        # A merged or QKV linear's parts on this rank. With each part whole blocks of rows, no block spans two parts,
        # so a rank groups its rows into the blocks TP 1 does.
        parts = getattr(linears[name], "output_partition_sizes", ())
        try:
            fmt.check(out_features, in_features, linears[name].weight.dtype)
            if any(part % fmt.n_block for part in parts):
                raise ValueError(
                    f"{fmt.name} scales {fmt.n_block} rows at a time, and this linear's parts on this rank are "
                    f"{list(parts)} rows"
                )
        except ValueError as error:
            raise ValueError(f"{what}: {name!r}: {error}") from None
    return LinearSelection(fmt, names, tuple(declaration.amax_of(name) for name in names))


def quantize_linears(module: nn.Module, selection: LinearSelection) -> list[str]:
    """Put ``selection``'s linears in its format, one at a time, so the bf16 weight of each goes before the next is
    quantized: a ``QuantLinear`` replaces a plain linear, and a tensor-parallel linear swaps to its twin and
    quantizes its own rank's weight. Returns the names replaced."""
    for name, amax in zip(selection.names, selection.input_amax, strict=True):
        parent_name, _, leaf = name.rpartition(".")
        parent = module.get_submodule(parent_name)
        linear = getattr(parent, leaf)
        twin = quant_twin_class(linear)
        if twin is None:
            setattr(parent, leaf, QuantLinear.from_linear(linear, selection.fmt, amax))
        else:
            weight = linear.weight
            linear.__class__ = twin
            linear._hold(selection.fmt, weight, amax)
    if selection.names:
        logger.info("linear_dtype %s: %d linears", selection.fmt.name, len(selection.names))
    return list(selection.names)


class AppliedLinears(NamedTuple):
    """What `quantize_at_load` replaced, and, under a step schedule, the schedule and the bf16 copy that runs its bf16
    steps. Both are None when nothing was replaced, since every step is then bf16."""

    names: tuple[str, ...]
    steps: StepDtypes | None
    bf16_twin: nn.Module | None


def quantize_at_load(module: nn.Module, settings: LinearSettings) -> AppliedLinears:
    """Put ``module``'s selected linears in the format, once its weights have loaded and any LoRA merged. Under a
    step schedule, the bf16 steps get a copy of ``module`` taken before quantizing, which shares the comm groups
    ``module``'s layers hold."""
    selection = select_linears(module, settings)
    if not selection.names:
        return AppliedLinears((), None, None)
    twin = None
    if settings.steps is not None:
        twin = copy.deepcopy(module)
    return AppliedLinears(tuple(quantize_linears(module, selection)), settings.steps, twin)
