from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass

import torch

from mstar.engine.resources.spec import PLAIN_STORAGE_DTYPES, require_unscaled_dtype

# each plain format's dtype, by the name PagedFormat.kv_formats lists it by
PLAIN_FORMATS = {str(dtype).removeprefix("torch."): dtype for dtype in PLAIN_STORAGE_DTYPES}


def require_format_names(names: Iterable[str] | None, where: str) -> frozenset[str]:
    """``names`` as a frozenset. Raises ValueError, naming ``where``, if ``names`` is None or holds a name that
    isn't a format."""
    if names is None:
        raise ValueError(f"{where} must be a set of format names, got None")
    names = frozenset(names)
    if unknown := names - PLAIN_FORMATS.keys():
        raise ValueError(
            f"{where} names {sorted(map(str, unknown))}, which are not KV formats. "
            f"The formats are {', '.join(PLAIN_FORMATS)}"
        )
    return names


class KVFormat(ABC):
    """How a pool stores its entries, decided once per pool.

    ``name`` is the string ``PagedFormat.kv_formats`` lists the format by. ``digest`` covers everything the stored bytes
    depend on beyond the pool's geometry, and the pool's fingerprint hashes it.
    """

    stored_dtype: torch.dtype

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def digest(self) -> bytes: ...


@dataclass(frozen=True)
class PlainKV(KVFormat):
    """Entries stored in the dtype they enter the cache in."""

    stored_dtype: torch.dtype

    def __post_init__(self):
        require_unscaled_dtype(self.stored_dtype, "PlainKV.stored_dtype")

    @property
    def name(self) -> str:
        return next(name for name, dtype in PLAIN_FORMATS.items() if dtype == self.stored_dtype)

    @property
    def digest(self) -> bytes:
        # `fingerprint` hashes a dtype as these bytes, so a plain pool keeps its prefix keys
        return str(self.stored_dtype).encode()
