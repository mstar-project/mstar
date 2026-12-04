from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import Literal

import torch

from mstar.distributed.utils import kv_heads_of_rank
from mstar.engine.resources.kv.keys import fingerprint
from mstar.engine.resources.spec import PLAIN_STORAGE_DTYPES, require_unscaled_dtype

# each plain format's name, as PagedNHD.formats lists it
PLAIN_FORMATS = {str(dtype).removeprefix("torch."): dtype for dtype in PLAIN_STORAGE_DTYPES}
_E4M3_MAX = torch.finfo(torch.float8_e4m3fn).max


def require_format_names(names: Iterable[str] | None, where: str) -> frozenset[str]:
    """``names`` as a frozenset. Raises ValueError, naming ``where``, if ``names`` is None or holds a name that
    isn't a format."""
    if names is None:
        raise ValueError(f"{where} must be a set of format names, got None")
    names = frozenset(names)
    if unknown := names - PLAIN_FORMATS.keys() - KV_FORMATS.keys():
        raise ValueError(
            f"{where} names {sorted(map(str, unknown))}, which are not KV formats. "
            f"The formats are {', '.join([*PLAIN_FORMATS, *KV_FORMATS])}"
        )
    return names


class KVFormat(ABC):
    """How a pool stores its entries, decided once per pool.

    ``name`` is the string ``PagedNHD.formats`` lists the format by. ``digest`` covers everything the stored bytes
    depend on beyond the pool's geometry, and the pool's fingerprint hashes it.
    """

    stored_dtype: torch.dtype

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def digest(self) -> bytes: ...

    @abstractmethod
    def quantize(self, k: torch.Tensor, v: torch.Tensor, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """``layer``'s ``k`` and ``v`` ([tokens, KV heads, head_dim]) as the pool stores them: the rule every writer
        is held to."""

    @abstractmethod
    def nhd_write(self, layer: int) -> Callable[..., None]:
        """``layer``'s write into NHD pages, ``(pages, k, v, page_idx, cache_idx)``, which stores what `quantize`
        gives. `KVCache` binds it once per layer. The writes sit with their kernels in kv/cache.py, which imports this
        module, so each format imports its write when the cache asks for it."""

    @abstractmethod
    def nhd_read(self, attend: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
        """``attend(q, label, kv_cache_layer, layer_idx) -> o``, a kernel's attention over the stored NHD pages, with
        what this format's pages need around it. An attention binds it once, when it binds to its pool."""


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

    def quantize(self, k: torch.Tensor, v: torch.Tensor, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        return k.to(self.stored_dtype), v.to(self.stored_dtype)

    def nhd_write(self, layer: int) -> Callable[..., None]:
        # a cast needs no scale, so the launch takes no argument for one, since Triton's launcher pays for each
        from mstar.engine.resources.kv.cache import _kv_scatter_nhd_eager

        return _kv_scatter_nhd_eager

    def nhd_read(self, attend: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
        return attend


@dataclass(frozen=True)
class KVQuant:
    """A deployment's choice to store a pool in a quantized ``format``, with K and V scales per layer and KV head.

    The tables hold every KV head, so every rank hashes the same ``digest``.
    """

    format: str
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
    def unit(cls, format: str, num_layers: int, num_kv_heads: int) -> "KVQuant":
        ones = torch.ones(num_layers, num_kv_heads)
        return cls(format, "unit", ones, ones)

    @classmethod
    def from_yaml(cls, block: object, num_layers: int, num_kv_heads: int) -> "KVQuant":
        """A ``resources.<key>.quant`` block, ``{format: ..., scales: unit | {path: ...}}``, for a pool of
        ``num_layers`` layers and ``num_kv_heads`` unsharded KV heads. Raises a ValueError naming what is wrong."""
        if not isinstance(block, Mapping) or "format" not in block or block.keys() - {"format", "scales"}:
            raise ValueError(f"quant takes `format` and `scales`, as {{format: fp8_e4m3, scales: unit}}; got {block!r}")
        format, scales = block["format"], block.get("scales", "unit")
        if format not in KV_FORMATS:
            raise ValueError(f"quant.format is {format!r}, and the quantized formats are {', '.join(KV_FORMATS)}")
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

    name = "fp8_e4m3"
    stored_dtype = torch.float8_e4m3fn

    def __init__(self, quant: KVQuant, tp_size: int, rank: int, device: torch.device, num_qo_heads: int):
        heads = kv_heads_of_rank(quant.k_scale.shape[1], tp_size, rank)
        # this rank's rows, [layers, its KV heads], moved to the device once
        self.k_scale, self.v_scale = (
            t[:, heads.start:heads.stop].contiguous().to(device) for t in (quant.k_scale, quant.v_scale)
        )
        # [layers, query heads]: each KV head's scale over the query heads that read it, and one view a layer
        group = num_qo_heads // len(heads)
        self.k_scale_qo, self.v_scale_qo = (t.repeat_interleave(group, dim=1) for t in (self.k_scale, self.v_scale))
        self._k_rows, self._v_rows = (tuple(t[:, :, None]) for t in (self.k_scale_qo, self.v_scale_qo))
        self._digest = quant.digest

    @property
    def digest(self) -> bytes:
        return self._digest

    def quantize(self, k: torch.Tensor, v: torch.Tensor, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        return _to_e4m3(k, self.k_scale[layer]), _to_e4m3(v, self.v_scale[layer])

    def nhd_write(self, layer: int) -> Callable[..., None]:
        from mstar.engine.resources.kv.cache import _kv_scatter_nhd_quant_eager

        return partial(
            _kv_scatter_nhd_quant_eager, k_scale=self.k_scale[layer], v_scale=self.v_scale[layer], bound=_E4M3_MAX,
            quantize=partial(self.quantize, layer=layer),
        )

    def nhd_read(self, attend: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
        def folded(q, label, kv_cache_layer, layer_idx=None):
            return self.unfold_o(attend(self.fold_q(q, layer_idx), label, kv_cache_layer, layer_idx), layer_idx)

        return folded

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
KV_FORMATS: dict[str, type[Fp8KV]] = {Fp8KV.name: Fp8KV}
