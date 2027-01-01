

import queue
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from mstar.engine.resources.kv.config import KVLayout, PagedKVConfig
from mstar.engine.resources.kv.format import Fp8KV, KVFormat, PlainKV

if TYPE_CHECKING:
    from mstar.engine.resources.context_parallel import ContextParallel


class PageAllocator:
    """Simple page allocator using a FIFO queue of free page indices.

    Thread-safe: a ``threading.Lock`` makes the qsize-then-get sequence in
    ``allocate``/``try_allocate`` atomic against concurrent ``free`` calls.
    Required by the pre-plan path, where the plan thread runs
    ``try_allocate`` while the GPU thread runs ``free`` from
    ``reset_label`` — the unlocked qsize/get pair could false-negative
    (return None when pages are about to be freed) or partially fill the
    output list under multi-consumer contention.
    """

    def __init__(self, max_num_pages: int):
        self.max_num_pages = max_num_pages
        self.free_pages: queue.Queue[int] = queue.Queue()
        self._lock = threading.Lock()
        for i in range(max_num_pages):
            self.free_pages.put(i)

    def allocate(self, n: int) -> list[int]:
        with self._lock:
            if self.free_pages.qsize() < n:
                raise RuntimeError(
                    f"Not enough free pages: requested {n}, "
                    f"available {self.free_pages.qsize()}"
                )
            return [self.free_pages.get() for _ in range(n)]

    def try_allocate(self, n: int) -> list[int] | None:
        """Like allocate() but returns None instead of raising on failure."""
        with self._lock:
            if self.free_pages.qsize() < n:
                return None
            return [self.free_pages.get() for _ in range(n)]

    def free(self, pages: list[int]) -> None:
        with self._lock:
            for page in pages:
                self.free_pages.put(page)

    def give_back(self, pages: list[int]) -> None:
        """Put ``pages`` back at the front, so the next allocation hands them out first, in this order."""
        with self._lock:
            self.free_pages.queue.extendleft(reversed(pages))

    @property
    def num_free(self) -> int:
        return self.free_pages.qsize()


@dataclass(slots=True)
class GroupPages:
    """A stream's tokens in one group of its pool (`PagedKVConfig.groups`), in that group's
    pages. `CacheStream` holds the first group's itself, in the same fields."""
    page_indices: list[int] = field(default_factory=list)
    stored_len: int = 0
    released: int = 0
    generation: int = 0


def held_pages(groups: Sequence[GroupPages]) -> list[int]:
    """Every page of ``groups`` (`CacheStream.groups`, or a copy of them), group by group."""
    return [page for part in groups for page in part.page_indices]


def on_pages(groups: Sequence[GroupPages], pages: list[int]) -> tuple[GroupPages, ...]:
    """Copies of ``groups`` holding ``pages``, which list as many for each group, in turn: where
    a stream's pages land as they move between the device and the host."""
    moved, at = [], 0
    for part in groups:
        end = at + len(part.page_indices)
        moved.append(GroupPages(pages[at:end], part.stored_len, part.released, part.generation))
        at = end
    return tuple(moved)


def kv_planes(layer: torch.Tensor, layout: KVLayout) -> tuple[torch.Tensor, torch.Tensor]:
    """The keys and the values of one layer's pages (`KVCache.layer_view`) in ``layout``, each
    ``[pages, page_size, kv_heads, head_dim]``: strided views with the same strides, which a kernel
    takes at those strides."""
    if layout is KVLayout.NHD:  # [pages, 2, page_size, kv_heads, head_dim]
        return layer[:, 0], layer[:, 1]
    if layout is KVLayout.INTERLEAVED:  # [pages, page_size, kv_heads, 2, head_dim]
        return layer[..., 0, :], layer[..., 1, :]
    raise NotImplementedError(f"the {layout.value} layout keeps no keys and values")


def _kv_page(layout: KVLayout, slots: int, heads: int, head_dim: int) -> tuple[int, ...]:
    """The shape of one layer's page of keys and values in ``layout``."""
    if layout is KVLayout.NHD:
        return 2, slots, heads, head_dim
    if layout is KVLayout.INTERLEAVED:
        return slots, heads, 2, head_dim
    raise NotImplementedError(f"the {layout.value} layout keeps no keys and values")


@triton.jit
def _kv_scatter_kernel(
    k_cache_ptr, v_cache_ptr, k_ptr, v_ptr, page_idx_ptr, cache_idx_ptr,
    stride_page, stride_slot, stride_head,
    stride_kt, stride_kh, stride_vt, stride_vh,
    num_pages, page_size,
    HEADS: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    page = tl.load(page_idx_ptr + token).to(tl.int64)
    slot = tl.load(cache_idx_ptr + token).to(tl.int64)
    # A bad index would overwrite another page's KV. Compiled in only with TRITON_DEBUG=1.
    tl.device_assert((page >= 0) & (page < num_pages), "KV page index out of range")
    tl.device_assert((slot >= 0) & (slot < page_size), "KV slot index out of range")
    offs = tl.arange(0, BLOCK)
    mask = offs < HEADS * HEAD_DIM
    head, dim = offs // HEAD_DIM, offs % HEAD_DIM
    dst = page * stride_page + slot * stride_slot + head * stride_head + dim
    k = tl.load(k_ptr + token * stride_kt + head * stride_kh + dim, mask=mask)
    v = tl.load(v_ptr + token * stride_vt + head * stride_vh + dim, mask=mask)
    tl.store(k_cache_ptr + dst, k.to(k_cache_ptr.dtype.element_ty), mask=mask)
    tl.store(v_cache_ptr + dst, v.to(v_cache_ptr.dtype.element_ty), mask=mask)


# one compiled kernel for every first slot, so `KVManager.clear_grants` compiles it before a request is served
@triton.jit(do_not_specialize=["first_slot"])
def _kv_clear_kernel(
    page_ptr, first_slot, stride_layer, stride_plane, stride_slot,
    WORDS: tl.constexpr, BLOCK: tl.constexpr,
):
    # one program a layer, slot and plane (keys, then values), in words of the pointer's type
    layer = tl.program_id(0).to(tl.int64)
    slot = (first_slot + tl.program_id(1)).to(tl.int64)
    plane = tl.program_id(2).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    dst = layer * stride_layer + plane * stride_plane + slot * stride_slot + offs
    tl.store(page_ptr + dst, tl.zeros([BLOCK], dtype=page_ptr.dtype.element_ty), mask=offs < WORDS)


@torch.compiler.disable
def _kv_scatter_mla_eager(
    cache: torch.Tensor, layer_idx: int,
    latent: torch.Tensor,
    page_idx: torch.Tensor, cache_idx: torch.Tensor,
) -> None:
    cache[layer_idx][page_idx, cache_idx] = latent.to(cache.dtype)


def _fits_one_launch(
    k_cache: torch.Tensor, v_cache: torch.Tensor,
    k: torch.Tensor, v: torch.Tensor,
    page_idx: torch.Tensor, cache_idx: torch.Tensor,
) -> bool:
    """Whether a scatter kernel can write ``k`` and ``v`` into the slots of one layer's key and value pages
    (`kv_planes`), rather than index_put."""
    tokens, heads, head_dim = k.shape
    return (
        k_cache.is_cuda and tokens > 0
        and k.stride(2) == 1 and v.stride(2) == 1
        and k_cache.stride() == v_cache.stride() and k_cache.stride(3) == 1
        and page_idx.is_contiguous() and cache_idx.is_contiguous()
        # index_put rejects these; the kernel would read or write out of bounds.
        and v.shape == k.shape and k_cache.shape == v_cache.shape and k_cache.shape[-2:] == (heads, head_dim)
        and page_idx.numel() == tokens and cache_idx.numel() == tokens
        and all(t.device == k_cache.device for t in (v_cache, k, v, page_idx, cache_idx))
    )


@torch.compiler.disable
def _kv_scatter_eager(
    k_cache: torch.Tensor, v_cache: torch.Tensor,
    k: torch.Tensor, v: torch.Tensor,
    page_idx: torch.Tensor, cache_idx: torch.Tensor,
) -> None:
    """Write ``k`` and ``v`` ([tokens, kv_heads, head_dim]) to one layer's key and value pages (`kv_planes`) at the
    (page, slot) of each token."""
    tokens, heads, head_dim = k.shape
    if _fits_one_launch(k_cache, v_cache, k, v, page_idx, cache_idx):
        block = triton.next_power_of_2(heads * head_dim)
        # One launch for K and V instead of two index_put kernels.
        _kv_scatter_kernel[(tokens,)](
            k_cache, v_cache, k, v, page_idx, cache_idx,
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
            k.stride(0), k.stride(1), v.stride(0), v.stride(1),
            k_cache.shape[0], k_cache.shape[1],
            HEADS=heads, HEAD_DIM=head_dim, BLOCK=block,
            # On H100, more warps only pay off past a 2048-wide block (32+ KV heads).
            num_warps=max(4, min(16, block // 512)),
        )
        return
    # the pages keep values, as the kernel writes them, not autograd's history: a write that kept it would leave the
    # other plane, a view taken before it, a view of a leaf that now requires grad, which index_put refuses
    k_cache[page_idx, cache_idx] = k.detach().to(k_cache.dtype)
    v_cache[page_idx, cache_idx] = v.detach().to(v_cache.dtype)


@triton.jit
def _kv_scatter_nhd_quant_kernel(
    layer_ptr, k_ptr, v_ptr, page_idx_ptr, cache_idx_ptr, k_scale_ptr, v_scale_ptr,
    stride_page, stride_kv, stride_slot,
    stride_kt, stride_kh, stride_vt, stride_vh,
    num_pages, page_size,
    HEADS: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK: tl.constexpr, BOUND: tl.constexpr,
):
    """`_kv_scatter_kernel` for a quantized pool's NHD pages: each element is divided by its KV head's scale and
    clamped to ``BOUND`` before the cast, the rule of `Fp8KV.quantize`."""
    token = tl.program_id(0).to(tl.int64)
    page = tl.load(page_idx_ptr + token).to(tl.int64)
    slot = tl.load(cache_idx_ptr + token).to(tl.int64)
    tl.device_assert((page >= 0) & (page < num_pages), "KV page index out of range")
    tl.device_assert((slot >= 0) & (slot < page_size), "KV slot index out of range")
    offs = tl.arange(0, BLOCK)
    mask = offs < HEADS * HEAD_DIM
    head, dim = offs // HEAD_DIM, offs % HEAD_DIM
    dst = layer_ptr + page * stride_page + slot * stride_slot + offs
    k = tl.load(k_ptr + token * stride_kt + head * stride_kh + dim, mask=mask).to(tl.float32)
    v = tl.load(v_ptr + token * stride_vt + head * stride_vh + dim, mask=mask).to(tl.float32)
    k_scale = tl.load(k_scale_ptr + head, mask=mask, other=1.0)
    v_scale = tl.load(v_scale_ptr + head, mask=mask, other=1.0)
    # div_rn rounds the divide as torch does, where / would approximate it
    k = tl.clamp(tl.math.div_rn(k, k_scale), -BOUND, BOUND, propagate_nan=tl.PropagateNan.ALL)
    v = tl.clamp(tl.math.div_rn(v, v_scale), -BOUND, BOUND, propagate_nan=tl.PropagateNan.ALL)
    tl.store(dst, k.to(layer_ptr.dtype.element_ty), mask=mask)
    tl.store(dst + stride_kv, v.to(layer_ptr.dtype.element_ty), mask=mask)


@torch.compiler.disable
def _kv_scatter_nhd_quant_eager(
    k_cache: torch.Tensor, v_cache: torch.Tensor,
    k: torch.Tensor, v: torch.Tensor,
    page_idx: torch.Tensor, cache_idx: torch.Tensor,
    *, k_scale: torch.Tensor, v_scale: torch.Tensor, bound: float, quantize: Callable,
) -> None:
    """`_kv_scatter_eager` for a quantized pool. ``k_scale`` and ``v_scale`` are the layer's rows, one per KV head,
    and ``bound`` is the format's clamp. Where the kernel can't run, the indexed copy stores ``quantize(k, v)``."""
    tokens, heads, head_dim = k.shape
    # the kernel writes a slot's heads as one run, which NHD pages keep them in
    if k_cache.stride(2) == head_dim and _fits_one_launch(k_cache, v_cache, k, v, page_idx, cache_idx):
        block = triton.next_power_of_2(heads * head_dim)
        # both planes are views of one layer, whose first element is the first key
        stride_kv = v_cache.storage_offset() - k_cache.storage_offset()
        _kv_scatter_nhd_quant_kernel[(tokens,)](
            k_cache, k, v, page_idx, cache_idx, k_scale, v_scale,
            k_cache.stride(0), stride_kv, k_cache.stride(1),
            k.stride(0), k.stride(1), v.stride(0), v.stride(1),
            k_cache.shape[0], k_cache.shape[1],
            HEADS=heads, HEAD_DIM=head_dim, BLOCK=block, BOUND=bound,
            num_warps=max(4, min(16, block // 512)),
        )
        return
    # detached as in `_kv_scatter_eager`
    k, v = quantize(k.detach(), v.detach())
    k_cache[page_idx, cache_idx] = k
    v_cache[page_idx, cache_idx] = v


# Each format's write into one layer's key and value pages (`kv_planes`), by format class, which stores what the
# format's rule gives. A plain pool's launch takes no scale arguments, since Triton's launcher pays for each one.
_KV_WRITES: dict[type[KVFormat], Callable[[KVFormat, int], Callable[..., None]]] = {
    PlainKV: lambda fmt, layer: _kv_scatter_eager,
    Fp8KV: lambda fmt, layer: partial(
        _kv_scatter_nhd_quant_eager, k_scale=fmt.k_scale[layer], v_scale=fmt.v_scale[layer], bound=fmt.bound,
        quantize=partial(fmt.quantize, layer=layer),
    ),
}


class KVCache:
    """Owns the KV storage and all layout-dependent addressing, so that
    consumers (KV transfer, attention) stay layout-agnostic.

    Token ranges and ``page_size`` are logical. Under context parallelism
    (``placement``, from ``PagedKVConfig.place``) a page stores only this rank's
    ``page_slots`` slots, and every range method maps its logical range to them."""

    # whether `clear_end` clears
    clears_ends = False

    def __init__(
        self,
        cfg: PagedKVConfig,
        device: torch.device,
        *,
        format: KVFormat = PlainKV(torch.bfloat16),
        placement: "ContextParallel | None" = None,
    ):
        self.config = cfg
        self.format = format
        # each layer's write of keys and values, picked once for the format. An MLA pool has none.
        self._kv_writes = [
            _KV_WRITES[type(format)](format, layer) for layer in range(cfg.num_layers)
        ] if cfg.layout is not KVLayout.MLA else []
        self.placement = placement
        # each layer's view of its pages. State handles keep these tensors, so `allocate` moves their storage and
        # not the tensors.
        self._layers: list[torch.Tensor] = []
        self.allocate(device)

    def allocate(self, device: torch.device) -> None:
        """Take the storage of ``config``'s pages, zeroed, in place of any this cache holds."""
        cfg, slots = self.config, self.page_slots
        self.tensor = self.aux = None
        for view in self._layers:
            view.data = view.new_empty(0)
        layers = None
        if len(cfg.groups) > 1:
            layers = self._allocate_groups(cfg, device, self.format.stored_dtype)
        elif cfg.layout in (KVLayout.NHD, KVLayout.INTERLEAVED):
            self.tensor = torch.zeros(
                cfg.num_layers, cfg.max_num_pages, *_kv_page(cfg.layout, slots, cfg.num_kv_heads, cfg.head_dim),
                dtype=self.format.stored_dtype, device=device,
            ).contiguous()
        elif cfg.layout == KVLayout.MLA:
            # [layer, page, token, ckv | kpe]; the attention kernel takes the two
            # column slices as strided views (page/token strides are explicit
            # kernel params, only the last dim must be contiguous)
            self.tensor = torch.zeros(
                cfg.num_layers, cfg.max_num_pages, slots, cfg.latent_dim,
                dtype=self.format.stored_dtype, device=device,
            ).contiguous()
        else:
            raise NotImplementedError(
                f"KV layout {cfg.layout} is not recognized."
            )
        layers = layers or self.tensor.unbind(0)
        self._layers = self._layers or [layer.data for layer in layers]
        for view, layer in zip(self._layers, layers, strict=True):
            view.data = layer
        # per-token planes on the same pages: [layer, page, token, width] each
        if cfg.aux_planes:
            self._check_ungrouped("aux_planes")
            if not isinstance(self.format, PlainKV):
                raise ValueError(
                    f"aux planes {sorted(cfg.aux_planes)} are written with no scale (`write_aux`), so their pool "
                    f"stores a plain format, not {self.format.name}"
                )
        self.aux = {
            name: torch.zeros(
                planes.num_layers, cfg.max_num_pages, cfg.tokens_per_page, planes.width,
                dtype=self.format.stored_dtype, device=device,
            )
            for name, planes in cfg.aux_planes.items()
        }

    def _allocate_groups(self, cfg: PagedKVConfig, device: torch.device, dtype) -> list[torch.Tensor]:
        """Each layer's view of one buffer of ``num_units`` equal pages, each holding one page of a group's layers
        (`PagedKVConfig.groups`). Each group sees it layer-major (``[layers, pages, ...]``, a
        layer's page as `_kv_page` lays it out), so a layer's view is a page-strided tensor the
        kernels take as they take any other, and ``tensor`` is ``[1, pages, page_bytes]``, so a
        whole-page copy (offload) moves any group. Under a placement the first group's page holds
        this rank's slots of it (``page_slots``); a window group's is whole (`placed_groups`)."""
        heads, dim = cfg.num_kv_heads, cfg.head_dim
        own = cfg.groups[0]
        unit = len(own.layers) * 2 * self.page_slots * heads * dim
        # FlashInfer's FA2 kernels take the page stride as a uint32
        if unit >= 2**32:
            raise ValueError(f"a KV page of {unit} elements is past the kernels' 32-bit page stride")
        buf = torch.zeros(cfg.num_units, unit, dtype=dtype, device=device)
        self.tensor = buf.unsqueeze(0)
        layers = [None] * cfg.num_layers
        for g, group in enumerate(cfg.groups):
            slots = self.page_slots if g == 0 else group.page_size
            view = buf.view(cfg.num_units, len(group.layers), *_kv_page(cfg.layout, slots, heads, dim)).transpose(0, 1)
            for j, layer in enumerate(group.layers):
                layers[layer] = view[j]
        return layers

    def _check_ungrouped(self, what: str) -> None:
        # these index ``tensor`` by layer and token, which a page of two groups doesn't have
        if len(self.config.groups) > 1:
            raise NotImplementedError(f"{what} is not implemented for a cache with full and sliding layers")

    @property
    def layout(self) -> KVLayout:
        return self.config.layout

    @property
    def num_layers(self) -> int:
        return self.config.num_layers

    @property
    def page_size(self) -> int:
        return self.config.tokens_per_page

    @property
    def page_slots(self) -> int:
        """Slots a page stores on this rank: ``page_size``, or this rank's share of it."""
        cp = self.placement
        return self.page_size if cp is None else self.page_size // cp.size

    def _slots(self, token_start: int, token_end: int) -> tuple[int, int]:
        cp = self.placement
        return (token_start, token_end) if cp is None else cp.slot_range(token_start, token_end)

    @property
    def device(self) -> torch.device:
        return self.tensor.device

    @property
    def dtype(self) -> torch.dtype:
        return self.tensor.dtype

    @property
    def nbytes(self) -> int:
        return self.tensor.nbytes

    def data_ptr(self) -> int:
        return self.tensor.data_ptr()

    def chunk_ptrs(
        self, layer_idx: int, page_idx: int,
        token_start: int, token_end: int,
        base_ptr: int | None = None,
    ) -> tuple[list[int], int]:
        """Byte pointers to the contiguous chunks holding tokens
        [token_start, token_end) of one page of one layer, plus the size of
        each chunk: one chunk under NHD each for K and V, one under the
        layouts that keep a slot's entries together.

        ``base_ptr`` addresses a remote cache with this same layout/config;
        it defaults to this cache's own storage.
        """
        self._check_ungrouped("chunk_ptrs")
        token_start, token_end = self._slots(token_start, token_end)
        if token_start == token_end:
            # under context parallelism a range can hold none of this rank's slots
            return [], 0
        layer_stride, page_stride = self.tensor.stride()[:2]
        if self.layout is KVLayout.NHD:  # [layer, page, K/V, token, ...]
            kv_stride, token_stride = self.tensor.stride()[2:4]
            chunks = (0, kv_stride)
        else:  # [layer, page, token, ...]
            token_stride, chunks = self.tensor.stride(2), (0,)
        element_size = self.tensor.element_size()
        if base_ptr is None:
            base_ptr = self.data_ptr()
        start = layer_idx * layer_stride + page_idx * page_stride + token_start * token_stride
        nbytes = (token_end - token_start) * token_stride * element_size
        return [base_ptr + (start + chunk) * element_size for chunk in chunks], nbytes

    def layer_view(self, layer_idx: int) -> torch.Tensor:
        """One layer's pages, in this cache's layout — what an attention
        kernel consumes. NHD: [max_num_pages, 2, page_size, num_kv_heads,
        head_dim]. INTERLEAVED: [max_num_pages, page_size, num_kv_heads, 2,
        head_dim]. MLA: [max_num_pages, page_size, latent_dim]. A kernel
        takes the keys and values as `kv_planes` of it."""
        return self._layers[layer_idx]

    def aux_view(self, name: str, layer_idx: int) -> torch.Tensor:
        """One layer of the aux planes ``name``: [max_num_pages, page_size, width]."""
        return self.aux[name][layer_idx]

    def write_aux(
        self, name: str, layer_idx: int, rows: torch.Tensor,
        page_idx: torch.Tensor, cache_idx: torch.Tensor,
    ) -> None:
        """Scatter per-token rows ([num_tokens, width]) into the aux planes ``name`` at the
        (page, offset-in-page) slots given by ``page_idx``/``cache_idx``."""
        _kv_scatter_mla_eager(self.aux[name], layer_idx, rows, page_idx, cache_idx)

    def write_tokens(
        self, layer_idx: int,
        k: torch.Tensor, v: torch.Tensor | None,
        page_idx: torch.Tensor, cache_idx: torch.Tensor,
    ) -> None:
        """Scatter per-token K/V ([num_tokens, num_kv_heads, head_dim]) into
        the (page, offset-in-page) slots given by ``page_idx``/``cache_idx``,
        as the cache's format stores them.
        Under MLA ``k`` is the per-token latent ``[num_tokens, latent_dim]``
        and ``v`` must be ``None``."""
        if self.layout == KVLayout.MLA:
            assert v is None, "MLA caches one latent per token; pass it as k"
            _kv_scatter_mla_eager(self.tensor, layer_idx, k, page_idx, cache_idx)
            return
        self._kv_writes[layer_idx](
            *kv_planes(self.layer_view(layer_idx), self.layout), k, v, page_idx, cache_idx,
        )

    def layer_rows(
        self, layer_start: int, layer_end: int, page_idx: int,
        token_start: int, token_end: int,
        tensor: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        """Tokens [token_start, token_end) of one page over layers
        [layer_start, layer_end), as views of shape ``[layers, ...]`` whose
        rows are each contiguous: one view for a whole page or a token range
        of a layout that keeps a slot's entries together, one each for K and
        V under NHD. ``tensor`` is as for `chunk_view`."""
        self._check_ungrouped("layer_rows")
        if tensor is None:
            tensor = self.tensor
        token_start, token_end = self._slots(token_start, token_end)
        if token_start == token_end:
            return []
        page = tensor[layer_start:layer_end, page_idx]
        if self.layout is not KVLayout.NHD:  # [layers, token, ...]
            return [page[:, token_start:token_end]]
        if token_start == 0 and token_end == self.page_slots:
            return [page]
        return [page[:, kv, token_start:token_end] for kv in range(2)]

    def copy_pages(self, src_pages: list[int], dst_pages: list[int]) -> None:
        """Copy whole pages (every layer, both K and V, all tokens) within
        this cache: ``src_pages[i]`` -> ``dst_pages[i]``."""
        if len(src_pages) != len(dst_pages):
            raise ValueError(
                f"copy_pages got {len(src_pages)} src pages and "
                f"{len(dst_pages)} dst pages."
            )
        if not src_pages:
            return
        src = torch.as_tensor(src_pages, dtype=torch.long, device=self.device)
        dst = torch.as_tensor(dst_pages, dtype=torch.long, device=self.device)
        # Every layout keeps a layer's pages on dim 1. The gather is
        # materialized before the scatter, so pages may appear in both src
        # and dst.
        for t in (self.tensor, *self.aux.values()):
            t[:, dst] = t[:, src]

    def copy_slots(self, src_page: int, dst_page: int, end: int) -> None:
        """Copy tokens [0, end) of one page onto another, every layer (both K and V) and the
        aux planes."""
        self._check_ungrouped("copy_slots")
        # Index with slices rather than tensors. Slices need no copy from the host,
        # so the copy doesn't wait on the stream. Logical slots: only one rank caches
        # an image end (`PrefixCache._cache_image_end`), so no placed pool reaches here.
        if self.layout is KVLayout.NHD:  # [layer, page, K/V, token, ...]
            self.tensor[:, dst_page, :, :end] = self.tensor[:, src_page, :, :end]
        else:  # [layer, page, token, ...]
            self.tensor[:, dst_page, :end] = self.tensor[:, src_page, :end]
        for t in self.aux.values():
            t[:, dst_page, :end] = t[:, src_page, :end]

    def clear_end(self, page: int, start: int = 0) -> None:
        """`clear_slots`, on a pool whose requests must not see what an earlier owner of their pages left
        (`KVManager.clear_grants`)."""
        if self.clears_ends:
            self.clear_slots(page, start)

    def clear_slots(self, page: int, start: int = 0) -> None:
        """Zero tokens [start, page_size) of one of the first group's pages, every layer it holds (both K and V).
        Queued on the current stream, with nothing for the host to wait on. NHD pages only."""
        assert self.layout is KVLayout.NHD, f"clear_slots takes NHD pages, not {self.layout.value}"
        layers = self.config.groups[0].layers
        first = self.layer_view(layers[0])
        # the kernel checks neither, and would zero another page's slots
        if not 0 <= page < first.shape[0] or not 0 <= start <= self.page_slots:
            raise ValueError(
                f"clear_slots: page {page} from slot {start} is outside {first.shape[0]} pages of "
                f"{self.page_slots} slots"
            )
        if start == self.page_slots:
            return
        if not self.tensor.is_cuda:
            for layer in layers:
                self.layer_view(layer)[page, :, start:] = 0
            return
        # One launch. torch's fill would make about one a layer, since a pool's offsets pass 32 bits.
        layer_bytes = self.layer_view(layers[1]).data_ptr() - first.data_ptr() if len(layers) > 1 else 0
        # a slot's heads are one run, and every stride is a multiple of it: 8 bytes a word where they divide it
        words = first.view(*first.shape[:3], -1)
        if words.shape[3] * words.element_size() % 8 == 0:
            words = words.view(torch.int64)
        size = words.shape[3]
        _kv_clear_kernel[(len(layers), self.page_slots - start, 2)](
            words[page], start, layer_bytes // words.element_size(), words.stride(1), words.stride(2),
            WORDS=size, BLOCK=triton.next_power_of_2(size), num_warps=4,
        )

    def poison(self, pages: list[int]) -> None:
        """Fill whole pages with bytes that read as NaN in every format, for `MSTAR_KV_POISON_FREE_PAGES`. Waits for the
        GPU, since the pages' next writer can be on another stream."""
        rows = torch.tensor(pages, device=self.device)
        for layer in self.config.groups[0].layers:
            self.layer_view(layer).flatten(1).view(torch.uint8)[rows] = 0xFF
        if self.tensor.is_cuda:
            torch.cuda.current_stream(self.device).synchronize()

    def holds_poison(self, page: int, start: int) -> bool:
        """Whether a token from ``start`` on in one of the first group's NHD pages is still as `poison` left it."""
        return any(
            (self.layer_view(layer)[page, :, start:].flatten(2).view(torch.uint8) == 0xFF).all(-1).any()
            for layer in self.config.groups[0].layers
        )

    def chunk_view(
        self, layer_idx: int, page_idx: int,
        token_start: int, token_end: int,
        tensor: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """View of tokens [token_start, token_end) of one page of one layer,
        covering both K and V. ``tensor`` overrides the backing storage (e.g.
        a tensor rebuilt from another process' cache with this same layout).
        """
        self._check_ungrouped("chunk_view")
        if tensor is None:
            tensor = self.tensor
        token_start, token_end = self._slots(token_start, token_end)
        if self.layout is KVLayout.NHD:  # [layer, page, K/V, token, ...]
            return tensor[layer_idx, page_idx, :, token_start:token_end]
        return tensor[layer_idx, page_idx, token_start:token_end]
