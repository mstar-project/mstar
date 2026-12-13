"""Kernel ops, parity bar, and tuned configs kept as data.

An op (``registry``) names its tuned-config dimensions, its ``torch.library``
schema and per-platform/per-architecture factories (where applicable), and its
parity bar (``Tolerance``, checked in ``numerics``). Tuned configs live in JSON
tables per op and GPU (``table``, ``mstar/kernels/tables/``). Run
``python -m mstar.kernels [--probe] [--json]`` to list every registered op.
"""

from mstar.kernels.registry import (
    EXACT,
    Impl,
    KernelOp,
    Target,
    Tolerance,
    get_op,
    load_all,
    on_reset,
    op_names,
    register,
    reset_dispatches,
    reset_lookups,
)
from mstar.kernels.table import Choice, DeviceKey, TableEntry, device_key, table_dirs

__all__ = [
    "Choice",
    "DeviceKey",
    "EXACT",
    "Impl",
    "KernelOp",
    "TableEntry",
    "Target",
    "Tolerance",
    "device_key",
    "get_op",
    "load_all",
    "on_reset",
    "op_names",
    "register",
    "reset_dispatches",
    "reset_lookups",
    "table_dirs",
]
