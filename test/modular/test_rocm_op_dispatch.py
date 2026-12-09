"""Which kernel the RMSNorm, RoPE and sampling ops reach on each platform.

The ops' "cuda" kernels serve NVIDIA and AMD GPUs alike (torch calls both
"cuda" devices), so each picks its implementation from ``current_platform``:
FlashInfer on NVIDIA, and on AMD FlashInfer's ROCm fork (with table-configured
``fused_add_rms_norm`` shapes routed to M*'s Triton kernel). These tests point
``current_platform`` at a chosen platform and replace ``flashinfer`` with a
recording stand-in, so they run without a GPU or FlashInfer.
"""

import sys
import types

import pytest
import torch

from mstar import platforms
from mstar.engine.resources.position import rope as rope_ops
from mstar.engine.resources.position.config import PositionConfig
from mstar.engine.resources.position.manager import RopeManager
from mstar.engine.resources.rms_norm import rms_norm as norm_ops
from mstar.engine.resources.sampler import utils as sampler_utils
from mstar.platforms import CudaPlatform, RocmPlatform

_ROCM_BACKENDS = (
    "mstar.engine.resources.rms_norm.rocm",
    "mstar.engine.resources.sampler.rocm",
)
_DISPATCHES = (
    norm_ops._rmsnorm,
    norm_ops._fused_add_rmsnorm,
    rope_ops._rope,
    sampler_utils._top_p_sampling_from_probs,
    sampler_utils._top_k_top_p_sampling_from_probs,
    sampler_utils._sampling_from_probs,
    sampler_utils._top_k_renorm_probs,
    sampler_utils._top_p_renorm_probs,
)


class _Recorder:
    def __init__(self):
        self.calls = []

    def fn(self, name, result=None):
        def call(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            return result
        call.__name__ = name
        return call


def _fake_flashinfer(rec: _Recorder, rocm: bool, seeded: bool = True) -> types.ModuleType:
    fi = types.ModuleType("flashinfer")
    fi.norm = types.SimpleNamespace(
        rmsnorm=rec.fn("norm.rmsnorm", result=torch.zeros(1)),
        fused_add_rmsnorm=rec.fn("norm.fused_add_rmsnorm"),
        gemma_fused_add_rmsnorm=rec.fn("norm.gemma_fused_add_rmsnorm"),
    )
    fi.rope = types.SimpleNamespace(
        apply_rope_pos_ids_inplace=rec.fn("rope.apply_rope_pos_ids_inplace"),
        apply_llama31_rope_pos_ids_inplace=rec.fn("rope.apply_llama31_rope_pos_ids_inplace"),
        apply_rope_with_cos_sin_cache_inplace=rec.fn("rope.apply_rope_with_cos_sin_cache_inplace"),
    )

    def top_p_sampling_from_probs(probs, top_p, deterministic=True, seed=None, offset=None):
        rec.calls.append(("sampling.top_p", (probs, top_p), dict(seed=seed, offset=offset)))
        return "drawn"

    def top_k_top_p_sampling_from_probs(probs, top_k, top_p, deterministic=True, seed=None, offset=None):
        rec.calls.append(("sampling.top_k_top_p", (probs, top_k, top_p), dict(seed=seed, offset=offset)))
        return "drawn"

    def unseeded(probs, top_k, top_p, deterministic=True):
        return "drawn"

    def sampling_from_probs(probs, deterministic=True, seed=None, offset=None):
        rec.calls.append(("sampling.from_probs", (probs,), dict(seed=seed, offset=offset)))
        return "drawn"

    def top_k_renorm_probs(probs, top_k):
        rec.calls.append(("sampling.top_k_renorm", (probs, top_k), {}))
        return probs

    def top_p_renorm_probs(probs, top_p):
        rec.calls.append(("sampling.top_p_renorm", (probs, top_p), {}))
        return probs

    fi.sampling = types.SimpleNamespace(
        top_p_sampling_from_probs=top_p_sampling_from_probs,
        top_k_top_p_sampling_from_probs=top_k_top_p_sampling_from_probs if seeded else unseeded,
        sampling_from_probs=sampling_from_probs,
        top_k_renorm_probs=top_k_renorm_probs,
        top_p_renorm_probs=top_p_renorm_probs,
    )
    if rocm:
        fi.rocm = types.ModuleType("flashinfer.rocm")
    return fi


@pytest.fixture
def stack(monkeypatch):
    """``stack(platform, rocm_fork=..., seeded=...)``: point the platform and
    ``flashinfer`` at stand-ins; returns the call recorder."""
    def use(platform, rocm_fork=True, seeded=True):
        rec = _Recorder()
        fi = _fake_flashinfer(rec, rocm=rocm_fork, seeded=seeded)
        monkeypatch.setattr(platforms, "resolve_platform", lambda: platform)
        monkeypatch.setitem(sys.modules, "flashinfer", fi)
        for sub in ("norm", "rope", "sampling"):
            monkeypatch.setitem(sys.modules, f"flashinfer.{sub}", getattr(fi, sub))
        if rocm_fork:
            monkeypatch.setitem(sys.modules, "flashinfer.rocm", fi.rocm)
        else:
            monkeypatch.delitem(sys.modules, "flashinfer.rocm", raising=False)
        for name in _ROCM_BACKENDS:
            monkeypatch.delitem(sys.modules, name, raising=False)
        for dispatch in _DISPATCHES:
            dispatch.reset()
        return rec

    yield use
    for dispatch in _DISPATCHES:
        dispatch.reset()
    for name in _ROCM_BACKENDS:
        sys.modules.pop(name, None)


# --- RMSNorm ----------------------------------------------------------------


def test_nvidia_rms_norm_is_flashinfers_kernel(stack):
    rec = stack(CudaPlatform(), rocm_fork=False)
    x, w = torch.ones(2, 3, 8), torch.ones(8)
    norm_ops._rmsnorm(x, w, eps=1e-5)
    [(name, args, kwargs)] = rec.calls
    assert name == "norm.rmsnorm" and args[0] is x and kwargs == {"eps": 1e-5}


def test_amd_rms_norm_hands_the_fork_2d_rows(stack):
    rec = stack(RocmPlatform())
    rec_result = torch.arange(48.0).view(6, 8)
    sys.modules["flashinfer"].norm.rmsnorm = rec.fn("norm.rmsnorm", result=rec_result)
    x = torch.ones(2, 3, 8)
    out = norm_ops._rmsnorm(x, torch.ones(8), eps=1e-5)
    [(name, args, kwargs)] = rec.calls
    assert name == "norm.rmsnorm" and args[0].shape == (6, 8) and kwargs == {"eps": 1e-5}
    assert out.shape == x.shape and torch.equal(out.view(6, 8), rec_result)
    x2 = torch.ones(4, 8)
    norm_ops._rmsnorm(x2, torch.ones(8), eps=1e-5)
    assert rec.calls[-1][1][0] is x2, "2-D input goes through unchanged"


@pytest.mark.parametrize("platform", [CudaPlatform(), RocmPlatform()], ids=repr)
@pytest.mark.parametrize("gemma", [False, True])
def test_fused_add_rms_norm_falls_back_to_flashinfer(stack, platform, gemma):
    """NVIDIA always runs FlashInfer; AMD falls back to FlashInfer's ROCm fork
    off GPU, for 3-D inputs, and for shapes without a fused_add_rms_norm table entry."""
    rec = stack(platform, rocm_fork=platform.is_rocm())
    h, r, w = torch.ones(2, 8), torch.ones(2, 8), torch.ones(8)
    norm_ops._fused_add_rmsnorm(h, r, w, 1e-5, gemma)
    [(name, args, _)] = rec.calls
    assert name == ("norm.gemma_fused_add_rmsnorm" if gemma else "norm.fused_add_rmsnorm")
    assert args[0] is h and args[1] is r and args[2] is w and args[3] == 1e-5


class _FakeCudaTensor:
    """Minimal tensor stand-in reporting a CUDA device on CPU-only hosts."""

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype = torch.bfloat16,
        *,
        stride_last: int = 1,
    ):
        self.shape = shape
        self.dtype = dtype
        self.device = torch.device("cuda", 0)
        self.is_cuda = True
        self._stride_last = stride_last

    def dim(self) -> int:
        return len(self.shape)

    def stride(self, dim: int) -> int:
        return self._stride_last if dim in (-1, len(self.shape) - 1) else self.shape[-1] * self._stride_last

    def contiguous(self) -> "_FakeCudaTensor":
        return _FakeCudaTensor(self.shape, self.dtype)


@pytest.mark.parametrize("gemma", [False, True])
def test_amd_fused_add_rms_norm_dispatches_to_triton_when_table_configured(stack, monkeypatch, gemma):
    """On ROCm with a matching fused_add_rms_norm table entry (shipped gfx942.json),
    2-D contiguous inputs dispatch to the Triton kernel; off-table hidden sizes,
    3-D inputs, strided weights, and dtype mismatches fall back to FlashInfer's ROCm fork."""
    from mstar.kernels import DeviceKey, registry

    rec = stack(RocmPlatform())
    monkeypatch.setattr(registry, "_device", lambda dev: torch.device("cuda", 0))
    monkeypatch.setattr(registry, "device_key", lambda dev: DeviceKey("AMD Instinct MI300X", "gfx942"))
    registry.reset_lookups()
    import mstar.engine.resources.rms_norm.rocm as rocm_norm

    triton_calls = []
    monkeypatch.setattr(
        rocm_norm, "_triton_fused_add_rmsnorm",
        lambda h, r, w, eps, g, knobs: triton_calls.append((h.shape, g, dict(knobs))),
    )
    expected_fi = "norm.gemma_fused_add_rmsnorm" if gemma else "norm.fused_add_rmsnorm"
    try:
        # 1024 is in shipped gfx942.json -> Triton
        h_hit = _FakeCudaTensor((4, 1024))
        r_hit = _FakeCudaTensor((4, 1024))
        w_hit = _FakeCudaTensor((1024,))
        norm_ops._fused_add_rmsnorm(h_hit, r_hit, w_hit, 1e-6, gemma)
        assert len(triton_calls) == 1 and triton_calls[0][0] == (4, 1024) and triton_calls[0][1] is gemma
        assert rec.calls == []

        # 3072 is not in gfx942.json -> FlashInfer fallback (not unmeasured Triton)
        h_miss = _FakeCudaTensor((4, 3072))
        r_miss = _FakeCudaTensor((4, 3072))
        w_miss = _FakeCudaTensor((3072,))
        norm_ops._fused_add_rmsnorm(h_miss, r_miss, w_miss, 1e-6, gemma)
        assert len(triton_calls) == 1
        assert rec.calls[-1][0] == expected_fi

        # 3-D input -> FlashInfer fallback even for hidden=1024
        h_3d = _FakeCudaTensor((2, 2, 1024))
        r_3d = _FakeCudaTensor((2, 2, 1024))
        norm_ops._fused_add_rmsnorm(h_3d, r_3d, w_hit, 1e-6, gemma)
        assert len(triton_calls) == 1 and len(rec.calls) == 2

        # Strided weight (e.g. weight[::2], stride(-1) == 2) -> FlashInfer fallback (contiguous weight)
        w_strided = _FakeCudaTensor((1024,), stride_last=2)
        norm_ops._fused_add_rmsnorm(h_hit, r_hit, w_strided, 1e-6, gemma)
        assert len(triton_calls) == 1 and len(rec.calls) == 3
        assert rec.calls[-1][0] == expected_fi and rec.calls[-1][1][2].stride(-1) == 1

        # Weight dtype mismatch -> FlashInfer fallback
        w_fp16 = _FakeCudaTensor((1024,), dtype=torch.float16)
        norm_ops._fused_add_rmsnorm(h_hit, r_hit, w_fp16, 1e-6, gemma)
        assert len(triton_calls) == 1 and len(rec.calls) == 4
        assert rec.calls[-1][0] == expected_fi and rec.calls[-1][1][2] is w_fp16
    finally:
        registry.reset_lookups()


@pytest.mark.parametrize("gemma", [False, True])
def test_fused_add_rms_norm_custom_op_handles_strided_weight(gemma):
    """Strided weight slices (weight[::2]) must produce exact values through the
    production custom op for both ordinary and Gemma RMSNorm."""
    torch.manual_seed(0)
    hidden = 16
    h = torch.randn(3, hidden)
    r = torch.randn(3, hidden)
    w_buf = torch.randn(hidden * 2)
    w_strided = w_buf[::2]
    assert w_strided.stride(-1) == 2

    eps = 1e-6
    total = h + r
    scale = (1.0 + w_strided) if gemma else w_strided
    expected = total * torch.rsqrt(total.square().mean(dim=-1, keepdim=True) + eps) * scale

    torch.ops.mstar.fused_add_rms_norm(h, r, w_strided, eps, gemma)
    assert torch.equal(r, total)
    torch.testing.assert_close(h, expected)


@pytest.mark.parametrize("gemma", [False, True])
def test_triton_norm_entrypoint_rejects_strided_weight_and_dtype_mismatch(gemma):
    from mstar.kernels.triton import norm as triton_norm

    h = torch.randn(2, 16, dtype=torch.bfloat16)
    r = torch.randn(2, 16, dtype=torch.bfloat16)
    w_strided = torch.randn(32, dtype=torch.bfloat16)[::2]
    with pytest.raises(ValueError, match="unit last-dimension stride"):
        triton_norm.fused_add_rms_norm(h, r, w_strided, 1e-6, gemma)

    w_fp16 = torch.randn(16, dtype=torch.float16)
    with pytest.raises(ValueError, match="matching dtypes"):
        triton_norm.fused_add_rms_norm(h, r, w_fp16, 1e-6, gemma)


def test_fused_add_rms_norm_table_choice_and_no_unmeasured_default(tmp_path, monkeypatch):
    import json

    from mstar.engine.resources.rms_norm import rocm as rocm_norm
    from mstar.kernels import DeviceKey, registry, table

    gpu = torch.device("cuda", 0)
    table_path = tmp_path / "fused_add_rms_norm" / "Test_GPU.json"
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text(json.dumps({
        "format": 2,
        "op": "fused_add_rms_norm",
        "entries": [{
            "dtype": "bfloat16",
            "shape": {"hidden": 1024},
            "provenance": {"device": "Test GPU", "arch": "gfx942", "date": "2026-12-08", "harness": "test"},
            "rows": {
                "16": {"impl": "triton", "config": {"elems_per_thread": 2, "rows_per_program": 1, "waves_per_eu": 4}},
                "*": {"impl": "flashinfer"},
            },
        }],
    }))
    monkeypatch.setenv(table.TABLES_ENV, str(tmp_path))
    monkeypatch.setattr(table, "TABLE_DIR", tmp_path / "pkg")
    monkeypatch.setattr(registry, "_device", lambda dev: gpu)
    monkeypatch.setattr(registry, "device_key", lambda dev: DeviceKey("Test GPU", "gfx942"))
    registry.reset_lookups()
    try:
        c1 = rocm_norm._select_fused_add_choice(gpu, torch.bfloat16, 4, 1024)
        assert c1 is not None and c1.impl == "triton" and c1.config["elems_per_thread"] == 2
        c2 = rocm_norm._select_fused_add_choice(gpu, torch.bfloat16, 64, 1024)
        assert c2 is not None and c2.impl == "flashinfer"
        # Unmeasured hidden size (e.g. 3072) has no table entry -> None (FlashInfer fallback)
        assert rocm_norm._select_fused_add_choice(gpu, torch.bfloat16, 4, 3072) is None
        # CPU device -> None without touching GPU properties
        assert rocm_norm._select_fused_add_choice(torch.device("cpu"), torch.bfloat16, 4, 1024) is None
    finally:
        registry.reset_lookups()


# The op's portable kernel (the unfused add, then mstar::rms_norm) and its use on
# CPU tensors are main's, tested in test_rms_norm_op.py.


# --- RoPE -------------------------------------------------------------------


_ROPE_ARGS = dict(rotary_dim=None, interleave=False, rope_scale=1.0, rope_theta=1e4)


@pytest.mark.parametrize("llama31", [False, True])
def test_nvidia_rope_is_flashinfers_kernel(stack, llama31):
    rec = stack(CudaPlatform(), rocm_fork=False)
    q, k, pos = torch.ones(2, 4, 8), torch.ones(2, 2, 8), torch.arange(2)
    extra = (1.0, 4.0, 8192.0) if llama31 else (None, None, None)
    rope_ops._rope(q, k, pos, None, *_ROPE_ARGS.values(), *extra)
    [(name, args, kwargs)] = rec.calls
    if llama31:
        assert name == "rope.apply_llama31_rope_pos_ids_inplace"
        assert kwargs["low_freq_factor"] == 1.0 and kwargs["old_context_len"] == 8192.0
    else:
        assert name == "rope.apply_rope_pos_ids_inplace"
    assert args == (q, k, pos)


@pytest.mark.parametrize("platform", [CudaPlatform(), RocmPlatform()], ids=repr)
@pytest.mark.parametrize("interleave", [False, True])
def test_rope_reads_the_cos_sin_cache(stack, platform, interleave):
    """AMD's fp32 cache and NVIDIA's rope_table_dtype table go to one body, which hands the
    cos/sin kernel q and k as 2-D rows, upstream's documented shape."""
    rec = stack(platform, rocm_fork=platform.is_rocm())
    q, k, pos = torch.ones(2, 4, 8), torch.ones(2, 2, 8), torch.arange(2)
    cache = torch.zeros(16, 8)
    rope_ops._rope(q, k, pos, cache, 8, interleave, 1.0, 1e4, None, None, None)
    [(name, (got_pos, got_q, got_k, head_dim, got_cache), kwargs)] = rec.calls
    assert name == "rope.apply_rope_with_cos_sin_cache_inplace"
    assert got_pos is pos and got_cache is cache and head_dim == 8 and kwargs == {"is_neox": not interleave}
    # views of q and k, so the kernel still rotates them in place
    assert (got_q.shape, got_k.shape) == ((2, 32), (2, 16))
    assert got_q.data_ptr() == q.data_ptr() and got_k.data_ptr() == k.data_ptr()


def test_amd_without_the_fork_names_it(stack):
    stack(RocmPlatform(), rocm_fork=False)
    with pytest.raises(RuntimeError, match="needs amd-flashinfer.*in place of flashinfer-python"):
        norm_ops._rmsnorm(torch.ones(1, 8), torch.ones(8), eps=1e-5)


class _CacheRecorder:
    def __init__(self):
        self.calls = []

    def __call__(self, rotary_dim, rope_scale, rope_theta, dtype, **kwargs):
        self.calls.append((rotary_dim, rope_scale, rope_theta, dtype, kwargs))
        return torch.zeros(4, rotary_dim)


@pytest.mark.parametrize("rotates", [True, False], ids=["rotates", "positions-only"])
@pytest.mark.parametrize("platform", [CudaPlatform(), RocmPlatform()], ids=repr)
def test_only_amd_rope_builds_a_cache(monkeypatch, platform, rotates):
    monkeypatch.setattr(platforms, "resolve_platform", lambda: platform)
    build = _CacheRecorder()
    monkeypatch.setattr(RopeManager, "_build_rope_cache", build)
    config = PositionConfig(
        kv_cache="kv", rope_theta=5e5, rope_scale=32.0,
        low_freq_factor=1.0, high_freq_factor=4.0, old_context_len=8192, rotates=rotates,
    )
    manager = RopeManager(config, torch.device("cuda"), max_seq_len=4, head_dim=128)
    if platform.is_cuda() or not rotates:
        # nor does a manager nothing rotates through (Qwen3.5, the Cosmos3 reasoner): a call that
        # rotates anyway runs on the fly
        assert build.calls == [] and manager._rope_cache is None
        calls = _record_rope_calls(monkeypatch)
        manager._current_pos_ids["text"] = torch.arange(3)
        manager.apply_qk(torch.ones(3, 2, 128), torch.ones(3, 1, 128), "text")
        assert [args[3] for args in calls] == [None]
        return
    assert build.calls == [(128, 32.0, 5e5, torch.float32, {
        "llama31": (1.0, 4.0, 8192), "compute_dtype": torch.float64,
    })]
    assert manager._rope_cache_key == (128, 32.0, 5e5, (1.0, 4.0, 8192))


def test_amd_rope_takes_the_cache_only_for_its_own_arguments(monkeypatch):
    rocm = RocmPlatform()
    monkeypatch.setattr(platforms, "resolve_platform", lambda: rocm)
    monkeypatch.setattr(RopeManager, "_build_rope_cache", _CacheRecorder())
    calls = []
    monkeypatch.setattr(
        torch.ops.mstar, "rope_apply_qk_inplace", lambda *args, **kwargs: calls.append(args),
    )
    config = PositionConfig(kv_cache="kv", rope_theta=1e4, rotary_dim=32)
    manager = RopeManager(config, torch.device("cuda"), max_seq_len=4, head_dim=64)
    manager._current_pos_ids["text"] = torch.arange(3)
    q, k = torch.ones(3, 2, 64, dtype=torch.bfloat16), torch.ones(3, 1, 64, dtype=torch.bfloat16)
    # attention layers pass Llama 3.1 defaults, a no-op at scale 1
    manager.apply_qk(q, k, "text", rope_theta=1e4, low_freq_factor=1.0,
                     high_freq_factor=1.0, old_context_len=8192)
    manager.apply_qk(q, k, "text", rope_theta=1e6)
    manager.apply_qk(q, k, "text", rope_scale=8.0, low_freq_factor=1.0,
                     high_freq_factor=4.0, old_context_len=8192)
    assert [args[3] is manager._rope_cache for args in calls] == [True, False, False]
    assert [args[3] for args in calls[1:]] == [None, None]


def test_amd_rope_rotates_from_a_rope_table_dtype_table(monkeypatch):
    """A config that asks for a rounded table (rope_table_dtype) gets it on AMD
    GPUs too, in place of the fp32 cache."""
    rocm = RocmPlatform()
    monkeypatch.setattr(platforms, "resolve_platform", lambda: rocm)
    build = _CacheRecorder()
    monkeypatch.setattr(RopeManager, "_build_rope_cache", build)
    calls = []
    monkeypatch.setattr(
        torch.ops.mstar, "rope_apply_qk_inplace", lambda *args, **kwargs: calls.append(args),
    )
    # 32: the table's widths are the ones check_table_rotary_dim allows with NeoX pairing
    config = PositionConfig(kv_cache="kv", rope_theta=1e6, rotary_dim=32, rope_table_dtype=torch.bfloat16)
    manager = RopeManager(config, torch.device("cuda"), max_seq_len=4, head_dim=32)
    assert manager._rope_cache is None
    assert [call[3] for call in build.calls] == [torch.bfloat16]
    manager._current_pos_ids["text"] = torch.arange(3)
    q, k = torch.ones(3, 1, 32, dtype=torch.bfloat16), torch.ones(3, 1, 32, dtype=torch.bfloat16)
    manager.apply_qk(q, k, "text")
    assert [args[3] is manager._rope_table for args in calls] == [True]


def _record_rope_calls(monkeypatch) -> list:
    calls = []
    monkeypatch.setattr(
        torch.ops.mstar, "rope_apply_qk_inplace", lambda *args, **kwargs: calls.append(args),
    )
    return calls


def _on_amd(monkeypatch) -> _CacheRecorder:
    rocm = RocmPlatform()
    monkeypatch.setattr(platforms, "resolve_platform", lambda: rocm)
    build = _CacheRecorder()
    monkeypatch.setattr(RopeManager, "_build_rope_cache", build)
    return build


def test_amd_longrope_rotates_from_its_own_tables(monkeypatch):
    """Phi-4-multimodal's LongRoPE: the plain manager under LongRopeManager builds no
    cache, so every call rotates from the short and long tables, whose rows past
    max_seq_len are the long half's (a plain cache has max_seq_len rows only)."""
    from mstar.engine.resources.position.config import LongRoPE
    from mstar.engine.resources.position.manager import LongRopeManager

    build = _on_amd(monkeypatch)
    calls = _record_rope_calls(monkeypatch)
    longrope = LongRoPE(
        short_factor=(1.0,) * 16, long_factor=(4.0,) * 16,
        original_max_position_embeddings=2, max_position_embeddings=8,
    )
    config = PositionConfig(kv_cache="kv", rotary_dim=32, longrope=longrope)
    tensor = torch.tensor

    def host_tensor(data, *args, device=None, **kwargs):
        # the factors go to the GPU; this host has none
        return tensor(data, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(torch, "tensor", host_tensor)
        manager = LongRopeManager(config, torch.device("cuda"), max_seq_len=4, head_dim=32)
    assert manager._rope_cache is None
    assert [call[4].keys() for call in build.calls] == [{"ext_factors"}, {"ext_factors"}]
    manager._current_table_ids["text"] = torch.tensor([0, 5, 6])  # a short row, then a long request's
    q, k = torch.ones(3, 2, 32, dtype=torch.bfloat16), torch.ones(3, 1, 32, dtype=torch.bfloat16)
    manager.apply_qk(q, k, "text")
    [args] = calls
    assert args[3] is manager._rope_table and args[3].shape[0] == 8
    assert args[2].tolist() == [0, 5, 6]


def test_amd_rope_cache_never_stands_in_for_a_table(monkeypatch):
    """A manager that carries a table beside the cache (as a subclass setting its own
    `_rope_table` would) rotates from the table even when the cache's key matches."""
    _on_amd(monkeypatch)
    calls = _record_rope_calls(monkeypatch)
    manager = RopeManager(PositionConfig(kv_cache="kv", rotary_dim=32), torch.device("cuda"), max_seq_len=4)
    assert manager._rope_cache is not None
    manager._rope_table = torch.zeros(8, 32)
    manager._rope_table_key = (32, 1.0, 10000.0)
    manager._current_pos_ids["text"] = torch.arange(3)
    q, k = torch.ones(3, 2, 32, dtype=torch.bfloat16), torch.ones(3, 1, 32, dtype=torch.bfloat16)
    manager.apply_qk(q, k, "text")
    assert [args[3] is manager._rope_table for args in calls] == [True]


@pytest.mark.parametrize(
    ("rotary_dim", "interleave", "cached"),
    [(64, False, True), (96, False, True), (48, False, False), (16, False, False),
     (16, True, True), (48, True, True), (8, True, False)],
)
def test_amd_rope_cache_only_at_widths_flashinfers_table_kernel_rotates(
    monkeypatch, rotary_dim, interleave, cached,
):
    """At the widths `check_table_rotary_dim` refuses for a table on CUDA (16 more
    than a multiple of 32 with NeoX pairing, not a multiple of 16 with GPT-J), the
    fork's port of that kernel isn't used: the on-the-fly kernel rotates."""
    build = _on_amd(monkeypatch)
    calls = _record_rope_calls(monkeypatch)
    config = PositionConfig(kv_cache="kv", rotary_dim=rotary_dim, interleave=interleave)
    manager = RopeManager(config, torch.device("cuda"), max_seq_len=4, head_dim=128)
    assert (manager._rope_cache is not None) == cached and len(build.calls) == int(cached)
    manager._current_pos_ids["text"] = torch.arange(3)
    q, k = torch.ones(3, 2, 128, dtype=torch.bfloat16), torch.ones(3, 1, 128, dtype=torch.bfloat16)
    manager.apply_qk(q, k, "text")
    [args] = calls
    assert (args[3] is not None) == cached and args[4] == rotary_dim


def test_amd_rope_cache_checks_the_calls_pairing(monkeypatch):
    """A cache built for GPT-J pairing at width 16 serves GPT-J calls only: a NeoX
    call at that width takes the on-the-fly kernel."""
    _on_amd(monkeypatch)
    calls = _record_rope_calls(monkeypatch)
    config = PositionConfig(kv_cache="kv", rotary_dim=16, interleave=True)
    manager = RopeManager(config, torch.device("cuda"), max_seq_len=4, head_dim=64)
    manager._current_pos_ids["text"] = torch.arange(3)
    q, k = torch.ones(3, 2, 64, dtype=torch.bfloat16), torch.ones(3, 1, 64, dtype=torch.bfloat16)
    manager.apply_qk(q, k, "text")
    manager.apply_qk(q, k, "text", interleave=False)
    assert [args[3] is manager._rope_cache for args in calls] == [True, False]
    assert calls[1][3] is None


@pytest.mark.parametrize("platform", [CudaPlatform(), RocmPlatform()], ids=repr)
def test_rope_off_the_cache_runs_flashinfers_on_the_fly_kernels(stack, platform):
    """Only AMD GPUs send Llama 3.1 arguments at scale 1, where the blend is a no-op, to the plain
    kernel: NVIDIA keeps main's calls."""
    rec = stack(platform, rocm_fork=platform.is_rocm())
    q, k, pos = torch.ones(2, 4, 8), torch.ones(2, 2, 8), torch.arange(2)
    rope_ops._rope(q, k, pos, None, 8, False, 1.0, 1e6, 1.0, 1.0, 8192)
    rope_ops._rope(q, k, pos, None, 8, False, 32.0, 5e5, 1.0, 4.0, 8192)
    names = [name for name, _, _ in rec.calls]
    at_scale_1 = "rope.apply_rope_pos_ids_inplace" if platform.is_rocm() else "rope.apply_llama31_rope_pos_ids_inplace"
    assert names == [at_scale_1, "rope.apply_llama31_rope_pos_ids_inplace"]
    assert rec.calls[0][2]["rope_theta"] == 1e6
    # on-the-fly kernels take q and k as the layer passes them
    assert all(args[:3] == (q, k, pos) for _, args, _ in rec.calls)


def test_llama31_cache_matches_flashinfers_frequencies():
    """The cache's angles are FlashInfer's: ``pos_enc.cuh`` blends the scaled and
    unscaled frequency by ``clamp(freq * a + b, 0, 1)``."""
    import math

    manager = RopeManager(PositionConfig(kv_cache="kv"), torch.device("cpu"), max_seq_len=64, head_dim=128)
    low, high, old, scale, theta, dim = 1.0, 4.0, 8192, 32.0, 5e5, 128
    cache = manager._build_rope_cache(
        dim, scale, theta, torch.float32, llama31=(low, high, old), compute_dtype=torch.float64,
    )
    freq = theta ** (-torch.arange(0, dim, 2, dtype=torch.float64) / dim)
    smooth_a = old / (2 * math.pi * high - 2 * math.pi * low)
    smooth_b = -1.0 / (high / low - 1.0)
    smooth = (freq * smooth_a + smooth_b).clamp(0, 1)
    freq = (1 - smooth) * (freq / scale) + smooth * freq
    angles = torch.arange(64, dtype=torch.float64)[:, None] * freq[None, :]
    expected = torch.cat((angles.cos(), angles.sin()), dim=-1).float()
    assert cache.dtype == torch.float32
    torch.testing.assert_close(cache, expected, rtol=0, atol=1e-6)


# --- sampling ---------------------------------------------------------------


def test_nvidia_sampling_is_flashinfers_function(stack):
    stack(CudaPlatform(), rocm_fork=False)
    fi = sys.modules["flashinfer"]
    assert sampler_utils._top_k_top_p_sampling_from_probs._resolve() is (
        fi.sampling.top_k_top_p_sampling_from_probs
    )
    assert sampler_utils._top_p_sampling_from_probs._resolve() is fi.sampling.top_p_sampling_from_probs


def test_amd_sampling_passes_tensor_seeds_through(stack):
    rec = stack(RocmPlatform())
    probs, k, p = torch.ones(2, 4), torch.ones(2), torch.ones(2)
    seed, offset = torch.zeros(2, dtype=torch.long), torch.ones(2, dtype=torch.long)
    out = sampler_utils._top_k_top_p_sampling_from_probs(
        probs, k, p, deterministic=True, seed=seed, offset=offset,
    )
    assert out == "drawn"
    [(name, args, kwargs)] = rec.calls
    assert name == "sampling.top_k_top_p" and kwargs["seed"] is seed and kwargs["offset"] is offset


def test_amd_sampling_runs_outside_dynamo(stack):
    """The fork raises when dynamo traces into it; behind ``torch.compiler.disable``
    a traced caller graph-breaks there instead."""
    stack(RocmPlatform())
    seen = []

    def body(x):
        seen.append(torch.compiler.is_compiling())
        return x

    sys.modules["flashinfer"].sampling.top_p_sampling_from_probs = (
        lambda probs, top_p, deterministic=True, seed=None, offset=None: body(probs) + 1
    )
    # resolved outside the trace, as a warmed-up worker has it
    sampler_utils._top_p_sampling_from_probs._resolve()

    def step(probs):
        return sampler_utils._top_p_sampling_from_probs(probs, None, seed=None, offset=None) * 2

    torch._dynamo.reset()
    out = torch.compile(step, backend="eager")(torch.ones(3))
    assert torch.equal(out, torch.full((3,), 4.0)) and seen == [False]


@pytest.mark.parametrize("platform", [CudaPlatform(), RocmPlatform()], ids=repr)
def test_the_filtered_draw_reaches_flashinfers_kernels(stack, platform):
    """Off the fused filter's path, the HF-order draw renorms and draws with
    FlashInfer's kernels, the fork's on AMD."""
    rec = stack(platform, rocm_fork=platform.is_rocm())
    probs = torch.full((2, 8), 0.125)
    seed, offset = torch.zeros(2, dtype=torch.long), torch.ones(2, dtype=torch.long)
    order = sampler_utils.FilterOrder(
        top_p_first=torch.tensor([True, False]), min_keep=torch.ones(2, dtype=torch.int32),
    )
    out = sampler_utils._filter_floor_and_draw(
        probs, torch.full((2,), 4), torch.full((2,), 0.5), seed, offset, None, order,
    )
    assert out == "drawn"
    assert [name for name, _, _ in rec.calls] == [
        "sampling.top_k_renorm", "sampling.top_p_renorm", "sampling.top_k_renorm", "sampling.from_probs",
    ]
    assert rec.calls[-1][2] == {"seed": seed, "offset": offset}


@pytest.mark.parametrize("platform", [CudaPlatform(), RocmPlatform()], ids=repr)
def test_processed_logprobs_renorms_through_the_dispatch(stack, platform):
    """Plain top-k/top-p processed logprobs renorm through the dispatch, so
    the fork's raise-under-dynamo renorms stay wrapped on AMD."""
    rec = stack(platform, rocm_fork=platform.is_rocm())
    probs = torch.full((2, 8), 0.125)
    sampler_utils.processed_logprobs(
        probs, torch.zeros(2, dtype=torch.long), torch.full((2,), 4), torch.full((2,), 0.5),
    )
    assert [name for name, _, _ in rec.calls] == ["sampling.top_k_renorm", "sampling.top_p_renorm"]


def test_amd_renorms_run_outside_dynamo(stack):
    stack(RocmPlatform())
    seen = []

    def renorm(probs, top_k):
        seen.append(torch.compiler.is_compiling())
        return probs + 1

    sys.modules["flashinfer"].sampling.top_k_renorm_probs = renorm
    sampler_utils._top_k_renorm_probs._resolve()

    def step(probs):
        return sampler_utils._top_k_renorm_probs(probs, 2) * 2

    torch._dynamo.reset()
    out = torch.compile(step, backend="eager")(torch.ones(3))
    assert torch.equal(out, torch.full((3,), 4.0)) and seen == [False]


def test_amd_sampling_requires_tensor_seeds(stack):
    stack(RocmPlatform(), seeded=False)
    with pytest.raises(RuntimeError, match="seed/offset"):
        sampler_utils._top_k_top_p_sampling_from_probs(torch.ones(1, 4), 1, 1.0)


def test_prep_autotune_drops_configs_wider_than_a_block(monkeypatch):
    """32 warps is 2048 threads with AMD's 64-wide wavefronts, past the 1024 a
    block may hold; with NVIDIA's 32-wide warps every config fits."""
    configs = sampler_utils._fused_sampling_prep_kernel.configs
    for warp_size, expected in ((32, len(configs)), (64, len(configs) - 1)):
        monkeypatch.setattr(
            torch.cuda, "get_device_properties",
            lambda device, ws=warp_size: types.SimpleNamespace(warp_size=ws),
        )
        kept = sampler_utils._launchable(configs, torch.device("cuda"))
        assert len(kept) == expected
        assert all(c.num_warps * warp_size <= 1024 for c in kept)
