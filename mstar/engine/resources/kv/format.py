from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

import torch

from mstar.engine.resources.spec import PLAIN_STORAGE_DTYPES, require_unscaled_dtype


class KVFormatName(Enum):
    """The KV formats, each valued by the name a deployment's YAML gives it."""

    FLOAT16 = "float16"
    BFLOAT16 = "bfloat16"
    FLOAT32 = "float32"
    FLOAT64 = "float64"

    def __str__(self) -> str:
        return self.value


# each plain format's dtype
PLAIN_FORMATS = {KVFormatName(str(dtype).removeprefix("torch.")): dtype for dtype in PLAIN_STORAGE_DTYPES}


def require_formats(formats: Iterable[KVFormatName] | None, where: str) -> frozenset[KVFormatName]:
    """``formats`` as a frozenset. Raises ValueError, naming ``where``, if ``formats`` is None or holds anything but
    a `KVFormatName`."""
    if formats is None:
        raise ValueError(f"{where} must be a set of KVFormatName, got None")
    formats = frozenset(formats)
    if others := [repr(f) for f in formats if not isinstance(f, KVFormatName)]:
        raise ValueError(
            f"{where} holds {', '.join(sorted(others))}, which aren't KV formats. "
            f"The formats are {', '.join(f'KVFormatName.{f.name}' for f in KVFormatName)}"
        )
    return formats


class KVFormat(ABC):
    """How a pool stores its entries, decided once per pool.

    ``name`` is the `KVFormatName` ``PagedFormat.kv_formats`` lists the format by. ``digest`` covers everything the
    stored bytes depend on beyond the pool's geometry, and the pool's fingerprint hashes it.
    """

    stored_dtype: torch.dtype

    @property
    @abstractmethod
    def name(self) -> KVFormatName: ...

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
    def name(self) -> KVFormatName:
        return KVFormatName(str(self.stored_dtype).removeprefix("torch."))

    @property
    def digest(self) -> bytes:
        # the bytes `fingerprint` hashes a dtype as, so a plain pool's root is the one its dtype gives
        return str(self.stored_dtype).encode()
