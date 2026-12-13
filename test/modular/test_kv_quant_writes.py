"""Every write into an fp8 pool stores exactly the bytes `Fp8KV.quantize` gives.

The pool's readers dequantize what is stored, so a writer that rounds, scales or saturates any other way changes what
attention sees with no error. `write_tokens` writes through a Triton scatter on CUDA and an indexed copy elsewhere, and
Qwen3's fused state op writes the pages itself with the scales its target carries. All three are held to the rule.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from mstar.engine.resources.kv import cache as kv_cache
from mstar.engine.resources.kv.cache import KVCache
from mstar.engine.resources.kv.config import KVLayout, PagedKVConfig
from mstar.engine.resources.kv.format import Fp8KV, KVFormatName, KVQuant, PlainKV
from mstar.engine.resources.step import Segment, StepContext, SubmoduleStep
from mstar.engine.state import Array, ArrayStep, Attend, Causal, KVEntry, Read
from mstar.engine.state.adapters import StateSetup, _resolve, build_handle
from mstar.engine.state.state_op import bind_state_ops
from mstar.model.components.qwen3_lm import qk_norm_rope_attend
from mstar.platforms import current_platform

requires_fp8_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform.has_cuda_capability(8, 9),
    reason="Triton casts to e4m3 from compute capability 8.9",
)

LAYERS, PAGES, PAGE = 2, 6, 4


def _fp8(heads: int, device="cpu") -> Fp8KV:
    """K scales from 1/32 to 8, a different one for each KV head of a layer, and V's three times K's."""
    k_scale = 2.0 ** (torch.arange(LAYERS * heads, dtype=torch.float32).view(LAYERS, heads) % 9 - 5)
    quant = KVQuant(KVFormatName.FP8_E4M3FN, "static", k_scale, 3 * k_scale, path="scales.safetensors")
    return Fp8KV(quant, 1, 0, torch.device(device))


def _cache(fmt, heads: int, head_dim: int, device="cpu") -> KVCache:
    cfg = PagedKVConfig(num_layers=LAYERS, num_kv_heads=heads, head_dim=head_dim, max_seq_len=64,
                        max_num_pages=PAGES, page_size=PAGE)
    return KVCache(cfg, torch.device(device), format=fmt)


def _edges(tokens: int, heads: int, head_dim: int) -> torch.Tensor:
    """bf16 K or V from below e4m3's smallest subnormal to past its largest value, after any of `_fp8`'s scales, with
    zeros, negative zeros, values past 448, ties, infinities and NaN."""
    torch.manual_seed(0)
    x = torch.randn(tokens, heads, head_dim) * 2.0 ** torch.randint(-16, 14, (tokens, heads, head_dim))
    specials = torch.tensor([
        0.0, -0.0, 448.5, -465.0, 1e4, -1e4, 6.25, -6.25, 2.0**-7, -(2.0**-10), 2.0**-17, math.inf, -math.inf, math.nan,
    ])
    x[0, :, :len(specials)] = specials
    return x.to(torch.bfloat16)


def _slots(tokens: int, device="cpu") -> tuple[torch.Tensor, torch.Tensor]:
    flat = torch.randperm(PAGES * PAGE, generator=torch.Generator().manual_seed(1))[:tokens].to(device)
    return flat // PAGE, flat % PAGE


def _stored_bytes(cache: KVCache, layer: int, page: torch.Tensor, slot: torch.Tensor) -> tuple[torch.Tensor, ...]:
    view = cache.layer_view(layer)
    return view[page, 0, slot].view(torch.uint8).cpu(), view[page, 1, slot].view(torch.uint8).cpu()


def _quantized_bytes(fmt: Fp8KV, k: torch.Tensor, v: torch.Tensor, layer: int) -> tuple[torch.Tensor, ...]:
    return tuple(t.view(torch.uint8).cpu() for t in fmt.quantize(k, v, layer))


def test_a_plain_pool_writes_through_the_unquantized_scatter():
    """The plain scatter's launch takes no scale argument, so a plain pool's eager write costs what it did before."""
    cache = _cache(PlainKV(torch.bfloat16), 2, 8)
    assert all(write is kv_cache._kv_scatter_nhd_eager for write in cache._nhd_writes), (
        "a plain pool would launch the quantizing scatter"
    )


def test_an_fp8_layers_write_takes_its_scale_rows_and_e4m3s_largest_value():
    fmt = _fp8(4)
    write = _cache(fmt, 4, 8)._nhd_writes[1]
    assert write.func is kv_cache._kv_scatter_nhd_quant_eager and write.keywords["bound"] == 448.0
    k_scale, v_scale = write.keywords["k_scale"], write.keywords["v_scale"]
    assert torch.equal(k_scale, fmt.k_scale[1]) and torch.equal(v_scale, fmt.v_scale[1]), "it took another layer's rows"


def test_the_indexed_copy_stores_exactly_the_bytes_fp8kv_quantize_gives():
    heads, head_dim, tokens = 4, 16, 9
    fmt = _fp8(heads)
    cache = _cache(fmt, heads, head_dim)
    k, v = _edges(tokens, heads, head_dim), _edges(tokens, heads, head_dim).flip(0)
    page, slot = _slots(tokens)
    cache.write_tokens(1, k, v, page, slot)
    stored_k, stored_v = _stored_bytes(cache, 1, page, slot)
    expected_k, expected_v = _quantized_bytes(fmt, k, v, 1)
    assert torch.equal(stored_k, expected_k), "the copy stored K other than Fp8KV.quantize"
    assert torch.equal(stored_v, expected_v), "the copy stored V other than Fp8KV.quantize"
    assert int(cache.tensor[0].view(torch.uint8).count_nonzero()) == 0, "the write reached another layer"


@requires_fp8_cuda
@pytest.mark.parametrize("heads, head_dim", [(8, 128), (5, 96)], ids=["qwen3_8b", "masked_tail"])
def test_the_triton_scatter_stores_exactly_the_bytes_fp8kv_quantize_gives(heads, head_dim, monkeypatch):
    launches = []
    kernel = kv_cache._kv_scatter_nhd_quant_kernel

    class Spy:
        def __getitem__(self, grid):
            launches.append(grid)
            return kernel[grid]

    monkeypatch.setattr(kv_cache, "_kv_scatter_nhd_quant_kernel", Spy())
    tokens = 17
    fmt = _fp8(heads, "cuda")
    cache = _cache(fmt, heads, head_dim, "cuda")
    k, v = _edges(tokens, heads, head_dim).cuda(), _edges(tokens, heads, head_dim).flip(0).cuda()
    page, slot = _slots(tokens, "cuda")
    cache.write_tokens(1, k, v, page, slot)
    assert launches == [(tokens,)], "the write took the indexed copy, not the Triton scatter"
    stored_k, stored_v = _stored_bytes(cache, 1, page, slot)
    expected_k, expected_v = _quantized_bytes(fmt, k, v, 1)
    assert torch.equal(stored_k, expected_k), f"{int((stored_k != expected_k).sum())} K bytes differ from the rule"
    assert torch.equal(stored_v, expected_v), f"{int((stored_v != expected_v).sum())} V bytes differ from the rule"


def test_a_pool_of_full_and_sliding_layers_stores_each_layer_with_its_own_scales():
    cfg = PagedKVConfig(num_layers=LAYERS, num_kv_heads=2, head_dim=16, max_seq_len=64, max_num_pages=PAGES,
                        page_size=PAGE)
    cfg.keep_window(PAGE, (1,))
    assert len(cfg.groups) == 2
    fmt = _fp8(2)
    cache = KVCache(cfg, torch.device("cpu"), format=fmt)
    k, v = _edges(5, 2, 16), _edges(5, 2, 16).flip(0)
    page, slot = torch.tensor([1, 1, 1, 2, 2]), torch.tensor([0, 1, 3, 0, 2])
    for layer in range(LAYERS):
        cache.write_tokens(layer, k, v, page, slot)
        stored = _stored_bytes(cache, layer, page, slot)
        assert all(map(torch.equal, stored, _quantized_bytes(fmt, k, v, layer))), f"layer {layer} took other scales"


# Qwen3's fused norm, RoPE and KV write

HEADS, DIM, TOKENS = 2, 16, 20


class _StubKV:
    """Writes into a real cache at one step's slots, the first ``TOKENS`` slots of the pool."""

    def __init__(self, cache):
        self.kv_cache = cache

    def layer_view(self, i):
        return self.kv_cache.layer_view(i)

    def write_kv(self, k, v, layer_idx=None, label=None):
        self.kv_cache.write_tokens(layer_idx, k, v, *self.write_target(layer_idx)[1:3])

    def write_target(self, layer_idx=None, label=None):
        flat = torch.arange(TOKENS, device=self.kv_cache.tensor.device)
        return self.kv_cache.layer_view(layer_idx), flat // PAGE, flat % PAGE, TOKENS

    def opens_label(self, rid, label):
        return True


class _StubAttn:
    """Returns q without reading the pool."""

    requires_kv_write = True

    def reads_step_kv(self, label=None):
        return False

    def run(self, q, label=None, kv_cache_layer=None, k=None, v=None, layer_idx=None):
        return q


def _handle(cache):
    array = Array("kv", nodes={"llm"}, layers={0, 1}, entry=KVEntry(heads=HEADS, head_dim=DIM), max_len=16,
                  reads={"attn": Read(mask=Causal(), op=Attend(q_heads=HEADS))})
    handle = build_handle(array, {"kv": _StubKV(cache), "attn": _StubAttn()}, _resolve([array], StateSetup()))
    bind_state_ops({"kv": handle})
    return handle


def test_qwen3s_fused_write_takes_a_plain_cuda_pool():
    cache = SimpleNamespace(layout=KVLayout.NHD, format=PlainKV(torch.bfloat16), device=torch.device("cuda"),
                            layer_view=lambda i: None)
    assert "qk_norm_rope_attend" in _handle(cache).fused_ops, "a plain pool lost the fused write"


def test_qwen3s_fused_writes_take_an_fp8_cuda_pool():
    cache = SimpleNamespace(layout=KVLayout.NHD, format=_fp8(HEADS), device=torch.device("cuda"),
                            layer_view=lambda i: None)
    fused = _handle(cache).fused_ops
    assert {"qk_norm_rope_attend", "qk_norm_rope_add"} <= fused, f"an fp8 pool fuses only {sorted(fused)}"


def test_a_fused_ops_target_carries_its_layers_scale_rows():
    fmt = _fp8(HEADS)
    handle = _handle(_cache(fmt, HEADS, DIM))
    _open(handle)
    target = handle.fused_target(1, None)
    assert torch.equal(target.k_scale, fmt.k_scale[1]) and torch.equal(target.v_scale, fmt.v_scale[1]), (
        "the target carries another layer's scales"
    )
    plain = _handle(_cache(PlainKV(torch.bfloat16), HEADS, DIM))
    _open(plain)
    assert plain.fused_target(1, None)[4:] == (None, None), "a plain pool's target carries scales"


def _open(handle) -> None:
    step = SubmoduleStep(segments=(Segment(1, "main", TOKENS),), state={handle.name: ArrayStep()})
    step.set_ctx(StepContext(request_ids=[1], graph_walk="prefill", slot=0, capture=False))
    step.set_state_handles((handle,))
    step.begin_calls()


def _stored_by_qwen3s_op(device: str, k_weight: float) -> tuple[torch.Tensor, ...]:
    """What `qk_norm_rope_attend` stores on a bf16 pool and on an fp8 pool, from the same inputs, and the fp8 bytes
    `Fp8KV.quantize` gives for the bf16 pool's entries. ``k_weight`` scales k's norm, so a large one saturates."""
    torch.manual_seed(0)
    q, k = (torch.randn(TOKENS, HEADS, DIM, dtype=torch.bfloat16, device=device) * 50 for _ in range(2))
    v = _edges(TOKENS, HEADS, DIM).to(device)
    weights = tuple((torch.rand(DIM, device=device) + 0.5) * scale for scale in (1.0, k_weight))
    pos_ids = torch.arange(TOKENS, device=device)
    fmt = _fp8(HEADS, device)
    stored = {}
    for name, pool_format in (("plain", PlainKV(torch.bfloat16)), ("fp8", fmt)):
        cache = _cache(pool_format, HEADS, DIM, device)
        handle = _handle(cache)
        assert ("qk_norm_rope_attend" in handle.fused_ops) is (device == "cuda"), f"the {name} pool took the other path"
        _open(handle)
        qk_norm_rope_attend(handle, 1, q.clone(), k, v, *weights, pos_ids, 1e6, 1e-6, 1e-6)
        view, page, slot, _ = handle._kv.write_target(1)
        stored[name] = view[page, 0, slot], view[page, 1, slot]
    expected = _quantized_bytes(fmt, *stored["plain"], 1)
    return stored["fp8"][0].view(torch.uint8).cpu(), stored["fp8"][1].view(torch.uint8).cpu(), *expected


def test_qwen3s_reference_stores_its_rotated_k_quantized_on_an_fp8_pool():
    stored_k, stored_v, expected_k, expected_v = _stored_by_qwen3s_op("cpu", 1.0)
    assert torch.equal(stored_k, expected_k), "K wasn't quantized as Fp8KV.quantize does"
    assert torch.equal(stored_v, expected_v), "V wasn't quantized as Fp8KV.quantize does"


@requires_fp8_cuda
@pytest.mark.parametrize("k_weight", [1.0, 4000.0], ids=["in_range", "saturating"])
def test_qwen3s_fused_write_stores_exactly_the_bytes_fp8kv_quantize_gives(k_weight):
    """The kernel rounds k to its dtype before it divides, so it stores the bf16 pool's entry quantized, byte for
    byte."""
    stored_k, stored_v, expected_k, expected_v = _stored_by_qwen3s_op("cuda", k_weight)
    assert torch.equal(stored_k, expected_k), f"{int((stored_k != expected_k).sum())} K bytes differ from the rule"
    assert torch.equal(stored_v, expected_v), f"{int((stored_v != expected_v).sum())} V bytes differ from the rule"
