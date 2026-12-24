"""RoPE through ``PositionManager`` on AMD GPUs, against FlashInfer's semantics.

The ROCm kernel reads the fp32 cos/sin cache the manager builds, so these check
the cache (frequency scale, Llama 3.1 blend, partial rotary width) together with
the kernel, on q/k as the strided views of a fused QKV projection that attention
layers pass.
"""

import math

import pytest
import torch

from mstar.engine.resources.position.config import PositionConfig
from mstar.engine.resources.position.manager import RopeManager
from mstar.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_rocm(), reason="needs an AMD GPU")

DEV = torch.device("cuda")
LABEL = "text"


def _inv_freq(rotary_dim, theta, scale, llama31):
    """FlashInfer's per-pair frequency (``pos_enc.cuh``), in fp64."""
    inv = 1.0 / theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float64) / rotary_dim)
    if llama31 is None:
        return inv / scale
    low, high, old = llama31
    smooth = (inv * old / (2 * math.pi * (high - low)) - low / (high - low)).clamp(0, 1)
    return (1 - smooth) * inv / scale + smooth * inv


def _reference(x, pos, rotary_dim, interleave, inv_freq):
    xf = x.double()
    ang = pos.double()[:, None] * inv_freq.to(x.device)[None, :]
    cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]
    rot = xf[..., :rotary_dim]
    if interleave:
        a, b = rot[..., 0::2], rot[..., 1::2]
        out = torch.stack((a * cos - b * sin, b * cos + a * sin), dim=-1).flatten(-2)
    else:
        a, b = rot[..., : rotary_dim // 2], rot[..., rotary_dim // 2:]
        out = torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)
    return torch.cat((out, xf[..., rotary_dim:]), dim=-1)


CASES = {
    # name: (heads, kv_heads, head_dim, PositionConfig kwargs)
    "neox": (24, 8, 128, dict(rope_theta=500000.0)),
    "llama31": (24, 8, 128, dict(
        rope_theta=500000.0, rope_scale=32.0,
        low_freq_factor=1.0, high_freq_factor=4.0, old_context_len=8192,
    )),
    "interleave": (16, 8, 128, dict(interleave=True)),
    "scaled": (16, 8, 64, dict(rope_scale=4.0)),
    "partial-0.25": (16, 4, 256, dict(rotary_dim=64, rope_theta=1e7)),
    "partial-0.5": (8, 2, 128, dict(rotary_dim=64)),
    # widths FlashInfer's cos/sin-cache kernel gets wrong on NVIDIA: no cache, the
    # on-the-fly kernel rotates. The fork's RoPE kernels take head_dim 64, 128, 256
    # or 512 only (`DISPATCH_HEAD_DIM`, rocm/dispatch.cuh), so a width of 48 sits in
    # a 128-wide head here.
    "partial-48-of-128": (8, 2, 128, dict(rotary_dim=48)),
    "partial-16-of-64": (8, 2, 64, dict(rotary_dim=16)),
}


@pytest.mark.parametrize("tokens", [1, 37, 1024])
@pytest.mark.parametrize("case", list(CASES))
def test_rope_matches_flashinfer_semantics(case, tokens):
    heads, kv_heads, head_dim, kwargs = CASES[case]
    config = PositionConfig(kv_cache="kv", **kwargs)
    manager = RopeManager(config, DEV, max_seq_len=32768, head_dim=head_dim)
    if (config.rotary_dim or head_dim) % (16 if config.interleave else 32):
        assert manager._rope_cache is None
    else:
        assert manager._rope_cache.dtype == torch.float32

    torch.manual_seed(tokens)
    pos = torch.randint(0, 32768, (tokens,), device=DEV)
    manager._current_pos_ids[LABEL] = pos
    qkv = torch.randn(tokens, (heads + 2 * kv_heads) * head_dim, device=DEV, dtype=torch.bfloat16)
    q = qkv[:, : heads * head_dim].view(tokens, heads, head_dim)
    k = qkv[:, heads * head_dim:(heads + kv_heads) * head_dim].view(tokens, kv_heads, head_dim)
    v_before = qkv[:, (heads + kv_heads) * head_dim:].clone()

    rotary_dim = config.rotary_dim or head_dim
    llama31 = tuple(config.llama31_params.values()) or None
    inv = _inv_freq(rotary_dim, config.rope_theta, config.rope_scale, llama31)
    ref_q = _reference(q, pos, rotary_dim, config.interleave, inv)
    ref_k = _reference(k, pos, rotary_dim, config.interleave, inv)

    out_q, out_k = manager.apply_qk(q, k, LABEL, **config.llama31_params)
    # The cache's angles are exact in fp32. The on-the-fly kernel computes them with
    # __powf and __sincosf at positions up to 32768, where the angle is off by up to
    # a few 1e-3 rad, so an entry of magnitude 4 can move by about 0.02 (measured on
    # MI300X: 0.0127 at partial-16-of-64, 1024 positions).
    atol = 1e-2 if manager._rope_cache is not None else 3e-2
    for out, ref in ((out_q, ref_q), (out_k, ref_k)):
        # against the exact result rounded once: with the cache, what is left is the
        # kernel's own fp32 arithmetic, an occasional one-ulp difference
        ref = ref.to(out.dtype)
        rel = ((out.double() - ref.double()).norm() / ref.double().norm()).item()
        assert rel < 6e-4, f"{case}: relative error {rel:.2e}"
        torch.testing.assert_close(out, ref, rtol=2 ** -7, atol=atol)
    assert out_q.data_ptr() == q.data_ptr(), "rotated in place"
    assert torch.equal(qkv[:, (heads + kv_heads) * head_dim:], v_before), "v untouched"
    if rotary_dim < head_dim:
        assert torch.equal(out_q[..., rotary_dim:], ref_q[..., rotary_dim:].bfloat16())


@pytest.mark.parametrize("llama31_defaults", [False, True])
def test_arguments_off_the_cache_run_the_on_the_fly_kernel(llama31_defaults):
    """Attention layers pass their own theta, and default Llama 3.1 arguments
    (1, 1, 8192) that change nothing at scale 1; the result must follow them."""
    config = PositionConfig(kv_cache="kv", rope_theta=10000.0)
    manager = RopeManager(config, DEV, max_seq_len=32768, head_dim=128)
    pos = torch.randint(0, 32768, (37,), device=DEV)
    manager._current_pos_ids[LABEL] = pos
    q = torch.randn(37, 8, 128, device=DEV, dtype=torch.bfloat16)
    k = torch.randn(37, 2, 128, device=DEV, dtype=torch.bfloat16)
    inv = _inv_freq(128, 1e6, 1.0, None)
    ref_q, ref_k = _reference(q, pos, 128, False, inv), _reference(k, pos, 128, False, inv)
    extra = dict(low_freq_factor=1.0, high_freq_factor=1.0, old_context_len=8192) if llama31_defaults else {}
    out_q, out_k = manager.apply_qk(q, k, LABEL, rope_theta=1e6, **extra)
    for out, ref in ((out_q, ref_q), (out_k, ref_k)):
        ref = ref.to(out.dtype)
        rel = ((out.double() - ref.double()).norm() / ref.double().norm()).item()
        assert rel < 2e-3, f"relative error {rel:.2e}"


def test_default_llama31_arguments_still_hit_the_cache():
    config = PositionConfig(kv_cache="kv", rope_theta=1e6)
    manager = RopeManager(config, DEV, max_seq_len=1024, head_dim=128)
    manager._current_pos_ids[LABEL] = torch.arange(5, device=DEV)
    q = torch.randn(5, 4, 128, device=DEV, dtype=torch.bfloat16)
    k = torch.randn(5, 2, 128, device=DEV, dtype=torch.bfloat16)
    seen = []
    original = torch.ops.mstar.rope_apply_qk_inplace

    def spy(*args, **kwargs):
        seen.append(args[3])
        return original(*args, **kwargs)

    torch.ops.mstar.rope_apply_qk_inplace = spy
    try:
        manager.apply_qk(q, k, LABEL, rope_theta=1e6, low_freq_factor=1.0,
                         high_freq_factor=1.0, old_context_len=8192)
    finally:
        torch.ops.mstar.rope_apply_qk_inplace = original
    assert seen[0] is manager._rope_cache


def test_rope_under_graph_capture():
    config = PositionConfig(kv_cache="kv", rope_theta=500000.0)
    manager = RopeManager(config, DEV, max_seq_len=4096, head_dim=128)
    pos = torch.zeros(8, dtype=torch.long, device=DEV)
    manager._current_pos_ids[LABEL] = pos
    q = torch.randn(8, 4, 128, device=DEV, dtype=torch.bfloat16)
    k = torch.randn(8, 2, 128, device=DEV, dtype=torch.bfloat16)
    manager.apply_qk(q.clone(), k.clone(), LABEL)
    torch.cuda.synchronize()
    q_static, k_static = q.clone(), k.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        manager.apply_qk(q_static, k_static, LABEL)
    for step in range(3):
        pos.copy_(torch.arange(8, device=DEV) + 100 * step)
        q_static.copy_(q)
        k_static.copy_(k)
        graph.replay()
        eq, ek = q.clone(), k.clone()
        manager.apply_qk(eq, ek, LABEL)
        torch.cuda.synchronize()
        assert torch.equal(q_static, eq) and torch.equal(k_static, ek)


def test_longrope_rotates_from_its_short_and_long_tables():
    """Phi-4-multimodal's LongRoPE (rotary width 96 of 128): the kernel reads
    LongRopeManager's own table by table id, and a long request's ids sit
    ``max_seq_len`` past its positions, in the long half."""
    from mstar.engine.resources.position.config import LongRoPE
    from mstar.engine.resources.position.manager import LongRopeManager

    rotary_dim, head_dim, max_seq_len = 96, 128, 1024
    longrope = LongRoPE(
        short_factor=tuple(1.0 + 0.05 * i for i in range(rotary_dim // 2)),
        long_factor=tuple(1.0 + 0.5 * i for i in range(rotary_dim // 2)),
        original_max_position_embeddings=256, max_position_embeddings=4096,
    )
    config = PositionConfig(kv_cache="kv", rotary_dim=rotary_dim, longrope=longrope)
    manager = LongRopeManager(config, DEV, max_seq_len=max_seq_len, head_dim=head_dim)
    assert manager._rope_cache is None
    ids = torch.tensor([0, 5, 1000, max_seq_len + 3, 2 * max_seq_len - 1], device=DEV)
    manager._current_table_ids[LABEL] = ids
    torch.manual_seed(0)
    q = torch.randn(5, 8, head_dim, device=DEV, dtype=torch.bfloat16)
    k = torch.randn(5, 2, head_dim, device=DEV, dtype=torch.bfloat16)
    table = manager._rope_table.double()
    cos, sin = table[ids, : rotary_dim // 2][:, None, :], table[ids, rotary_dim // 2:][:, None, :]

    def reference(x):
        xf = x.double()
        a, b = xf[..., : rotary_dim // 2], xf[..., rotary_dim // 2: rotary_dim]
        return torch.cat((a * cos - b * sin, b * cos + a * sin, xf[..., rotary_dim:]), dim=-1).to(x.dtype)

    ref_q, ref_k = reference(q), reference(k)
    out_q, out_k = manager.apply_qk(q, k, LABEL)
    for out, ref in ((out_q, ref_q), (out_k, ref_k)):
        torch.testing.assert_close(out, ref, rtol=2 ** -7, atol=1e-2)
