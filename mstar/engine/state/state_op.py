"""Kernels that write state themselves, in one launch with the math before it, in place of a layer's `add`, or of
its `add` and `read`.

An op is a plain call behind a graph break, as `add` is. It names a fused kernel, the formats that kernel can address,
and a reference over the contract's calls that any other format runs, so an unlisted format loses speed and still boots.
The reference is what the fused kernel is held to.
"""

import functools
import inspect
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from mstar.engine.state.calls import ArrayHandle
from mstar.engine.state.contract import PagedFormat, PagedLatent, PagedNHD

# Off by default: each eager call of a fused op copies the whole array to the host to check what it wrote.
_DEBUG_ASSERTS = os.environ.get("MSTAR_KV_DEBUG_ASSERTS", "0") == "1"


@dataclass(frozen=True)
class StateOp:
    name: str
    fused: Callable[..., Any]
    reference: Callable[..., Any]
    adds: tuple[str, ...]
    writes: tuple[str, ...]
    reads: tuple[str, ...]
    mutates: tuple[str, ...]
    formats: tuple[PagedFormat, ...]
    # where a call's arguments sit: the handles, the handle the kernel's target addresses, and the layer
    handle_at: Mapping[str, int]
    target_at: int
    layer_at: int


# every op imported so far, by name, so that a conformance test can run each one on each format it lists
STATE_OPS: dict[str, StateOp] = {}


def state_op(
    *, adds: Sequence[str] = (), writes: Sequence[str] = (), reads: Sequence[str] = (), mutates: Sequence[str] = (),
    formats: Sequence[PagedFormat], reference: Callable[..., Any],
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Make a kernel a state op: ``adds``, ``writes`` and ``reads`` name the handle parameters it touches, and
    ``mutates`` names its own arguments it changes in place. The kernel takes those, a ``layer``, and a keyword-only
    ``target``, and ``reference`` takes the same without ``target``, and with a keyword-only ``keep=None`` where the op
    adds. Raises ``ValueError`` at import on any other shape, and on a name another op holds.

    A call passes its arguments by position. It counts as the layer's add on the array in ``adds``, which takes the
    call's ``keep`` as `add` does: the reference passes it to its add, and the kernel's target records it, so
    ``keep=False`` makes the op's add scratch. An op that names that array in ``reads`` too ends with the layer's read,
    in its kernel and in its reference, and returns it, so the layer's add and read share one break.
    """

    def decorate(fused: Callable[..., Any]) -> Callable[..., Any]:
        op = _state_op(fused, tuple(adds), tuple(writes), tuple(reads), tuple(mutates), tuple(formats), reference)

        @torch.compiler.disable
        @functools.wraps(fused)
        def call(*args: Any, keep: bool | None = None) -> Any:
            return _call(op, args, keep)

        call.op = op
        STATE_OPS[op.name] = op
        return call

    return decorate


def _state_op(fused, adds, writes, reads, mutates, formats, reference) -> StateOp:
    name = fused.__name__

    def refusal(cause: str) -> ValueError:
        return ValueError(f"state op {name!r}: {cause}")

    if name in STATE_OPS:
        raise refusal(f"the name is taken by the op in {STATE_OPS[name].fused.__module__}")
    parameters = dict(inspect.signature(fused).parameters)
    target = parameters.pop("target", None)
    if target is None or target.kind is not inspect.Parameter.KEYWORD_ONLY:
        raise refusal("its kernel needs a keyword-only parameter target")
    missing = sorted({*adds, *writes, *reads, *mutates, "layer"} - parameters.keys())
    if missing:
        raise refusal(f"parameters {missing} aren't in its signature, {list(parameters)}")
    if len(adds) + len(writes) != 1:
        raise refusal(f"no layout yet: a target addresses one array, and it adds {adds} and writes {writes}")
    if reads and reads != adds:
        raise refusal(f"no layout yet: an op reads only the array it adds to, and it adds {adds} and reads {reads}")
    kinds = {type(fmt) for fmt in formats}
    if len(kinds) > 1 or not kinds <= {PagedNHD, PagedLatent}:
        raise refusal(f"formats must be PagedFormats of one class, PagedNHD or PagedLatent, since a kernel takes one "
                      f"kind of target; got {formats}")

    def shape(of):
        return [(p.name, p.kind, p.default) for p in of]

    # an op that adds takes the call's keep as `add` does, which its reference passes on
    keep = [("keep", inspect.Parameter.KEYWORD_ONLY, None)] if adds else []
    if shape(inspect.signature(reference).parameters.values()) != shape(parameters.values()) + keep:
        raise refusal(f"its reference {reference.__name__!r} must take its signature without target"
                      + (", and a keyword-only keep=None for its add" if adds else ""))
    at = {param: i for i, param in enumerate(parameters)}
    return StateOp(
        name=name, fused=fused, reference=reference, adds=adds, writes=writes, reads=reads, mutates=mutates,
        formats=formats, handle_at={handle: at[handle] for handle in (*adds, *writes, *reads)},
        target_at=at[(adds or writes)[0]], layer_at=at["layer"],
    )


def bind_state_ops(handles: Mapping[str, Any]) -> None:
    """Cache on each array handle which ops may run their fused kernel on it. A paged handle still runs the reference
    on a step whose reads attend the step's own k and v (``PagedArrayHandle.fused_ops``)."""
    for handle in handles.values():
        if isinstance(handle, ArrayHandle):
            handle.fused_ops = frozenset(name for name, op in STATE_OPS.items() if handle.takes_fused(op))


def _check_call(op: StateOp, args: Sequence[Any]) -> None:
    for name, at in op.handle_at.items():
        handle: ArrayHandle = args[at]
        handle._check_open(f"state op {op.name!r}")
        if name in op.reads:
            handle._check_add_read(f"state op {op.name!r} reads {name}")


def _call(op: StateOp, args: Sequence[Any], keep: bool | None) -> Any:
    _check_call(op, args)
    handle: ArrayHandle = args[op.target_at]
    if keep is not None and not op.adds:
        raise handle._refusal(f"state op {op.name!r} with keep={keep}, and it writes, which keeps or drops nothing")
    if op.name not in handle.fused_ops:
        return op.reference(*args, keep=keep) if op.adds else op.reference(*args)
    layer = handle._layer_id(args[op.layer_at])
    target = handle.fused_target(layer, keep)
    # A capture records its launches, so the check's host sync can't run in one.
    if not _DEBUG_ASSERTS or handle._capturing:
        return op.fused(*args, target=target)
    array = handle._pages()
    before = array.to("cpu", copy=True)
    result = op.fused(*args, target=target)
    _check_only_slots_changed(op, handle, array.to("cpu"), before, layer)
    return result


def _steps_apart(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """How many steps of their one-byte float dtype separate each pair in ``a`` and ``b``: 0 for equal values, 1 for
    neighbors, and 256 when either isn't finite, since e4m3fn's NaN is the code next to 448."""

    def rank(x: torch.Tensor) -> torch.Tensor:
        # a sign bit over a magnitude, so a negative value's rank counts down from zero
        code = x.view(torch.uint8).to(torch.int16)
        return torch.where(code >= 128, 128 - code, code)

    finite = a.float().isfinite() & b.float().isfinite()
    return torch.where(finite, (rank(a) - rank(b)).abs(), 256)


def _check_only_slots_changed(
    op: StateOp, handle: ArrayHandle, array: torch.Tensor, before: torch.Tensor, layer: int,
) -> None:
    changed = array.ne(before) & ~(array.isnan() & before.isnan())
    changed[tuple(i.cpu() if isinstance(i, torch.Tensor) else i for i in handle._slots(layer))] = False
    if changed.any():
        raise handle._refusal(f"state op {op.name!r} changed {int(changed.sum())} elements outside this step's slots")


def conformance_problems(
    call: Callable[..., Any], args: Sequence[Any], tolerance: float, keep: bool | None = None,
) -> list[str]:
    """What a fused op does differently from its reference, on a handle in an open step over a real pool, called with
    ``keep``: the mutated arguments, what it returns and the step's slots within ``tolerance``, absolute and relative as
    rounding is, every other byte of the array unchanged, every tensor argument it doesn't list as mutated unchanged, a
    read of the layer on each side exactly when it declares ``reads``, and an add on each side that the step keeps
    exactly when ``keep`` says so.

    In a one-byte dtype a slot may also hold the value next to the reference's, since the two sides can round to
    neighboring e4m3 values."""
    op: StateOp = call.op
    handle: ArrayHandle = args[op.target_at]
    if not handle.takes_fused(op):
        return [f"the handle takes no fused kernel of {op.name!r}, so a call runs the reference either way"]
    layer_id = handle._layer_id(args[op.layer_at])
    names = list(inspect.signature(op.reference).parameters)
    mutated = [names.index(name) for name in op.mutates]
    array = handle._pages()
    start = array.clone()
    others = {
        names[i]: (arg, arg.clone()) for i, arg in enumerate(args) if i not in mutated and isinstance(arg, torch.Tensor)
    }
    problems: list[str] = []

    def run(fused: bool) -> tuple[list[torch.Tensor], torch.Tensor | None, torch.Tensor]:
        array.copy_(start)
        handle._kept.clear()
        handle._scratch.clear()
        handle._read.clear()
        handle.fused_ops = frozenset({op.name}) if fused else frozenset()
        copies = [arg.clone() if i in mutated else arg for i, arg in enumerate(args)]
        returned = call(*copies, keep=keep)
        side = "kernel" if fused else "reference"
        if layer_id in handle._read and not op.reads:
            problems.append(f"the {side} reads the layer, and the op doesn't declare reads")
        elif op.reads and layer_id not in handle._read:
            problems.append(f"the {side} doesn't read the layer, and the op declares reads")
        added = "kept" if layer_id in handle._kept else "scratch" if layer_id in handle._scratch else "unrecorded"
        if added != ("kept" if handle._keep and keep is not False else "scratch"):
            problems.append(f"the {side}'s add is {added}, and the call passes keep={keep} in a step with "
                            f"keep={handle._keep}")
        return [copies[i] for i in mutated], None if returned is None else returned.clone(), array.clone()

    reference_args, reference_out, reference_array = run(fused=False)
    fused_args, fused_out, fused_array = run(fused=True)
    compared = [*zip((f"argument {name}" for name in op.mutates), reference_args, fused_args, strict=True)]
    if (reference_out is None) != (fused_out is None):
        problems.append(f"the return: the {'kernel' if fused_out is None else 'reference'} returns None")
    elif reference_out is not None:
        compared.append(("the return", reference_out, fused_out))
    for what, expected, actual in compared:
        if not torch.allclose(actual.float(), expected.float(), atol=tolerance, rtol=tolerance):
            problems.append(f"{what}: largest difference {(actual.float() - expected.float()).abs().max()}")
    slots = handle._slots(layer_id)
    written, expected = fused_array[slots], reference_array[slots]
    close = torch.isclose(written.float(), expected.float(), atol=tolerance, rtol=tolerance)
    if written.element_size() == 1:
        close |= _steps_apart(written, expected) <= 1
    if not close.all():
        problems.append(f"the step's slots: largest difference {(written.float() - expected.float()).abs().max()}")
    outside = fused_array.clone()
    outside[slots] = start[slots]
    if not torch.equal(outside, start):
        problems.append("the array outside the step's slots changed")
    problems += [f"argument {name} changed, and the op doesn't list it" for name, (arg, was) in others.items()
                 if not torch.equal(arg, was)]
    return problems
