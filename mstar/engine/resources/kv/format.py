from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

import torch

from mstar.distributed.utils import kv_heads_of_rank
from mstar.engine.resources.kv.keys import fingerprint
from mstar.engine.resources.spec import PLAIN_STORAGE_DTYPES, require_unscaled_dtype
from mstar.platforms import current_platform


class KVFormatName(Enum):
    """The KV formats, each valued by the name a deployment's YAML gives it."""

    FLOAT16 = "float16"
    BFLOAT16 = "bfloat16"
    FLOAT32 = "float32"
    FLOAT64 = "float64"
    FP8_E4M3FN = "fp8_e4m3fn"

    def __str__(self) -> str:
        return self.value


# by the name a YAML gives it
_FORMATS_BY_NAME = {f.value: f for f in KVFormatName}
# each plain format's dtype
PLAIN_FORMATS = {KVFormatName(str(dtype).removeprefix("torch.")): dtype for dtype in PLAIN_STORAGE_DTYPES}
_E4M3_MAX = torch.finfo(torch.float8_e4m3fn).max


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


@dataclass(frozen=True)
class KVQuant:
    """A deployment's choice to store a pool in a quantized ``format``, with K and V scales per KV head and per layer
    of the pool, in the order of the Array's layers.

    The tables hold every KV head, so every rank hashes the same ``digest``.
    """

    format: KVFormatName
    # "unit" for scales of 1.0, or "static" for the tables of the scales file at ``path``
    scales: Literal["unit", "static"]
    # [layers, KV heads], fp32
    k_scale: torch.Tensor = field(compare=False, repr=False)
    v_scale: torch.Tensor = field(compare=False, repr=False)
    path: str | None = None
    digest: bytes = field(init=False, repr=False)

    def __post_init__(self):
        tables = (self.k_scale, self.v_scale)
        if self.scales == "unit" and not all(bool((t == 1).all()) for t in tables):
            raise ValueError("unit scales are 1.0 for every layer and KV head")
        values = () if self.scales == "unit" else (t.contiguous().numpy().tobytes() for t in tables)
        object.__setattr__(self, "digest", fingerprint(self.format, self.scales, *values))

    @classmethod
    def unit(cls, format: KVFormatName, num_layers: int, num_kv_heads: int) -> "KVQuant":
        ones = torch.ones(num_layers, num_kv_heads)
        return cls(format, "unit", ones, ones)

    @classmethod
    def from_yaml(cls, block: object, num_layers: int, num_kv_heads: int) -> "KVQuant":
        """The KVQuant a ``resources.<key>.quant`` block, ``{format: ..., scales: unit | {path: ...}}``, asks for,
        on a pool of ``num_layers`` layers and ``num_kv_heads`` unsharded KV heads. Raises a ValueError naming what is
        wrong."""
        if not isinstance(block, Mapping) or "format" not in block or block.keys() - {"format", "scales"}:
            raise ValueError(
                f"quant takes `format` and `scales`, as {{format: fp8_e4m3fn, scales: unit}}. Got {block!r}"
            )
        name, scales = block["format"], block.get("scales", "unit")
        # a YAML list or mapping is unhashable, so the name lookup would raise TypeError
        if not isinstance(name, str) or (format := _FORMATS_BY_NAME.get(name)) not in KV_FORMATS:
            raise ValueError(
                f"quant.format is {name!r}, and the quantized formats are {', '.join(map(str, KV_FORMATS))}"
            )
        if scales == "unit":
            return cls.unit(format, num_layers, num_kv_heads)
        if not isinstance(scales, Mapping) or scales.keys() != {"path"} or not isinstance(scales["path"], str):
            raise ValueError(f"quant.scales is {scales!r}, and it takes `unit` or {{path: <a safetensors file>}}")
        path = scales["path"]
        return cls(format, "static", *_read_scales(path, (num_layers, num_kv_heads)), path=path)


def _read_scales(path: str, shape: tuple[int, int]) -> list[torch.Tensor]:
    from safetensors import SafetensorError
    from safetensors.torch import load_file

    where = f"quant.scales.path {path!r}"
    try:
        tensors = load_file(path)
    except (OSError, SafetensorError) as e:
        raise ValueError(f"{where} can't be read as safetensors: {e}") from e
    tables = []
    for key in ("k_scale", "v_scale"):
        table = tensors.get(key)
        if table is None:
            raise ValueError(f"{where} has no {key}, only {sorted(tensors)}")
        if table.dtype != torch.float32 or tuple(table.shape) != shape:
            raise ValueError(
                f"{where} holds {key} as {list(table.shape)} of {table.dtype}, and the pool takes {list(shape)} of "
                "torch.float32, one per layer and KV head"
            )
        if not (table.isfinite() & (table > 0)).all():
            raise ValueError(f"{where} holds a {key} entry that isn't finite and positive")
        tables.append(table)
    return tables


class Fp8KV(KVFormat):
    """K and V stored in e4m3, each divided by the scale of its layer and KV head as it is written."""

    name = KVFormatName.FP8_E4M3FN
    stored_dtype = torch.float8_e4m3fn
    # the clamp before the cast, e4m3's largest finite value
    bound = _E4M3_MAX

    def __init__(self, quant: KVQuant, tp_size: int, rank: int, device: torch.device, num_qo_heads: int):
        if reason := self.unavailable_reason(device):
            raise ValueError(f"{self.name} pages on {device}: {reason}")
        heads = kv_heads_of_rank(quant.k_scale.shape[1], tp_size, rank)
        # this rank's rows, [layers, its KV heads], moved to the device once
        self.k_scale, self.v_scale = (
            t[:, heads.start:heads.stop].contiguous().to(device) for t in (quant.k_scale, quant.v_scale)
        )
        # [layers, query heads]: each query head takes the scale of the KV head it reads. The rows are one
        # [query heads, 1] view per layer.
        group = num_qo_heads // len(heads)
        self.k_scale_qo, self.v_scale_qo = (t.repeat_interleave(group, dim=1) for t in (self.k_scale, self.v_scale))
        self._k_rows, self._v_rows = (tuple(t[:, :, None]) for t in (self.k_scale_qo, self.v_scale_qo))
        self._digest = quant.digest

    @property
    def digest(self) -> bytes:
        return self._digest

    @staticmethod
    def unavailable_reason(device: torch.device | None) -> str | None:
        """Why the scatter can't write e4m3 pages on ``device``, or None. None asks about this host's accelerator. Its
        Triton cast to e4m3 needs an NVIDIA GPU of compute capability 8.9 or newer, and a pool on the CPU writes through
        the indexed copy."""
        if current_platform.is_cpu() if device is None else torch.device(device).type == "cpu":
            return None
        if current_platform.has_cuda_capability(8, 9, device):
            return None
        capability = current_platform.cuda_capability(device)
        return "the scatter casts to e4m3 on an NVIDIA GPU of compute capability 8.9 or newer" + (
            "" if capability is None else f", and this one is {capability[0]}.{capability[1]}"
        )

    def quantize(self, k: torch.Tensor, v: torch.Tensor, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """``layer``'s ``k`` and ``v`` ([tokens, KV heads, head_dim]) as the pool stores them: the rule every writer
        is held to."""
        return _to_e4m3(k, self.k_scale[layer]), _to_e4m3(v, self.v_scale[layer])

    def fold_q(self, q: torch.Tensor, layer: int | None) -> torch.Tensor:
        """``q`` with each query head times the K scale of the KV head it reads in ``layer``."""
        return _times_scale(q, self._k_rows, layer)

    def unfold_o(self, o: torch.Tensor, layer: int | None) -> torch.Tensor:
        """``o`` with each query head times the V scale of the KV head it read in ``layer``."""
        return _times_scale(o, self._v_rows, layer)


def _to_e4m3(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    # torch's cast doesn't saturate, so without the clamp a value past 464 would store NaN
    return (x.float() / scale[:, None]).clamp(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn)


def _times_scale(x: torch.Tensor, rows: tuple[torch.Tensor, ...], layer: int | None) -> torch.Tensor:
    if layer is None:
        raise ValueError("a reader of an fp8 pool must pass the layer it reads, since each layer has its own scales")
    # out= keeps x's dtype: the product is taken in fp32 and rounded once, where x * scale would return fp32
    return torch.mul(x, rows[layer], out=torch.empty_like(x))


# the quantized formats by name, each built from a `KVQuant` that names it
KV_FORMATS: dict[KVFormatName, type[Fp8KV]] = {Fp8KV.name: Fp8KV}
