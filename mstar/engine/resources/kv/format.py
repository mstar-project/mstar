from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch

from mstar.engine.resources.spec import require_unscaled_dtype


class KVFormat(ABC):
    """How a pool stores its entries, decided once per pool.

    ``digest`` covers everything the stored bytes depend on beyond the pool's geometry, and the pool's fingerprint
    hashes it.
    """

    stored_dtype: torch.dtype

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
    def digest(self) -> bytes:
        # `fingerprint` hashes a dtype as these bytes, so a plain pool keeps its prefix keys
        return str(self.stored_dtype).encode()
