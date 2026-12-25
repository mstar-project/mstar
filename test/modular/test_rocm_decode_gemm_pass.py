"""CPU unit tests for ROCm decode GEMM graph passes, table policy, and runtime guards."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from mstar import platforms
from mstar.kernels import DeviceKey, registry, rocm_gemm, table
from mstar.platforms.compile import with_inductor_overrides
from mstar.platforms.interface import CudaPlatform, RocmPlatform

PROV = {"device": "Test GPU", "arch": "gfx942", "date": "2026-12-08", "harness": "test"}
GPU = torch.device("cuda", 0)


def _write_table(root: Path, op: str, stem: str, entries: list[dict]) -> None:
    p = root / op / f"{stem}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"format": 2, "op": op, "entries": entries}))


@pytest.fixture
def fake_rocm_tables(tmp_path, monkeypatch):
    rocm = RocmPlatform()
    monkeypatch.setattr(platforms, "resolve_platform", lambda: rocm)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties",
        lambda dev=None: SimpleNamespace(gcnArchName="gfx942:sramecc+:xnack-", multi_processor_count=304),
    )
    monkeypatch.setenv(table.TABLES_ENV, str(tmp_path))
    monkeypatch.delenv(rocm_gemm.DISABLE_ENV, raising=False)
    monkeypatch.setattr(table, "TABLE_DIR", tmp_path / "pkg")
    monkeypatch.setattr(registry, "_device", lambda dev: GPU)
    monkeypatch.setattr(registry, "device_key", lambda dev: DeviceKey("Test GPU", "gfx942"))
    monkeypatch.setattr(rocm_gemm, "device_key", lambda dev=None: DeviceKey("Test GPU", "gfx942"))
    monkeypatch.setattr(rocm_gemm, "_have_aiter", lambda: True)
    monkeypatch.setattr(rocm_gemm, "_aiter_hipb", lambda: None)
    monkeypatch.setattr(platforms.interface, "hipblaslt_stack", lambda: "test-stack")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    # On a machine with a GPU the real one initializes CUDA, which reads the properties faked above.
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    registry.reset_lookups()
    yield tmp_path
    registry.reset_lookups()


def _trace_with_meta(fn, *example_args):
    gm = torch.fx.symbolic_trace(fn)
    env = {}
    it = iter(example_args)
    for node in gm.graph.nodes:
        if node.op == "placeholder":
            val = next(it)
        elif node.op == "call_function":
            args = torch.fx.node.map_arg(node.args, lambda n: env[n])
            kwargs = torch.fx.node.map_arg(node.kwargs, lambda n: env[n])
            val = node.target(*args, **kwargs)
        elif node.op == "call_method":
            args = torch.fx.node.map_arg(node.args, lambda n: env[n])
            kwargs = torch.fx.node.map_arg(node.kwargs, lambda n: env[n])
            val = getattr(args[0], node.target)(*args[1:], **kwargs)
        elif node.op == "output":
            continue
        else:
            continue
        env[node] = val
        node.meta["example_value"] = val
    return gm


def test_pre_pass_rewrites_by_table_choice(fake_rocm_tables):
    _write_table(fake_rocm_tables, "decode_gemm", "Test_GPU", [
        {
            "dtype": "bfloat16",
            "shape": {"N": 64, "K": 32, "gated": 0},
            "provenance": {**PROV, "stack": "test-stack"},
            "rows": {
                "1": {"impl": "aiter"},
                "2": {"impl": "aiter"},
                "4": {"impl": "triton", "config": {"block_n": 16, "block_k": 32, "split_k": 1}},
                "8": {"impl": "hipblaslt_tuned", "config": {"solution": 42}},
                "*": {"impl": "hipblaslt"},
            },
        },
    ])

    def mod(x, w):
        return F.linear(x, w)

    w = torch.randn(64, 32, dtype=torch.bfloat16)
    expected = {
        1: torch.ops.mstar.skinny_gemm_any.default,
        2: torch.ops.mstar.skinny_gemm.default,
        4: torch.ops.mstar.decode_gemv.default,
        8: torch.ops.mstar.decode_linear.default,
        16: F.linear,
    }
    for rows, target in expected.items():
        x = torch.randn(rows, 32, dtype=torch.bfloat16)
        gm = _trace_with_meta(mod, x, w)
        rocm_gemm.DecodeLinearPrePass()(gm.graph)
        calls = [n.target for n in gm.graph.nodes if n.op == "call_function"]
        assert calls == [target], f"rows={rows}: got {calls}, expected {[target]}"


def test_biased_linear_stays_off_aiter_but_can_use_triton(fake_rocm_tables):
    """AITER wvSpltK has no bias epilogue, so biased linears never route to AITER
    (neither via no-table default nor via a table row naming aiter), while Triton
    keeps its single-rounding bias epilogue for contiguous biases."""
    _write_table(fake_rocm_tables, "decode_gemm", "Test_GPU", [
        {
            "dtype": "bfloat16",
            "shape": {"N": 1024, "K": 32, "gated": 0},
            "provenance": PROV,
            "rows": {
                "1": {"impl": "aiter"},
                "4": {"impl": "triton", "config": {"block_n": 16, "block_k": 32, "split_k": 1}},
                "*": {"impl": "hipblaslt"},
            },
        },
    ])

    def mod(x, w, b):
        return F.linear(x, w, b)

    w = torch.randn(1024, 32, dtype=torch.bfloat16)
    b = torch.randn(1024, dtype=torch.bfloat16)
    # Table row naming aiter at M=1 with bias -> stays on F.linear
    gm1 = _trace_with_meta(mod, torch.randn(1, 32, dtype=torch.bfloat16), w, b)
    rocm_gemm.DecodeLinearPrePass()(gm1.graph)
    assert [n.target for n in gm1.graph.nodes if n.op == "call_function"] == [F.linear]

    # Off-table shape inside measured range at M=1 with bias -> stays on F.linear
    w_off = torch.randn(1088, 32, dtype=torch.bfloat16)
    b_off = torch.randn(1088, dtype=torch.bfloat16)
    gm_off = _trace_with_meta(mod, torch.randn(1, 32, dtype=torch.bfloat16), w_off, b_off)
    rocm_gemm.DecodeLinearPrePass()(gm_off.graph)
    assert [n.target for n in gm_off.graph.nodes if n.op == "call_function"] == [F.linear]

    # Table row naming triton at M=4 with contiguous bias -> rewrites to decode_gemv
    gm4 = _trace_with_meta(mod, torch.randn(4, 32, dtype=torch.bfloat16), w, b)
    rocm_gemm.DecodeLinearPrePass()(gm4.graph)
    assert [n.target for n in gm4.graph.nodes if n.op == "call_function"] == [
        torch.ops.mstar.decode_gemv.default,
    ]


def test_strided_bias_rejected_by_passes_and_falls_back_cleanly(fake_rocm_tables):
    """Strided biases (1-D bias[::2] and 2-D bias[:, ::2]) must be rejected by
    both FX passes and fall back cleanly at runtime instead of reading unit-stride offsets."""
    from mstar.kernels.triton import gemv as triton_gemv

    _write_table(fake_rocm_tables, "decode_gemm", "Test_GPU", [
        {
            "dtype": "bfloat16",
            "shape": {"N": 16, "K": 32, "gated": 0},
            "provenance": PROV,
            "rows": {"4": {"impl": "triton"}, "*": {"impl": "hipblaslt"}},
        },
    ])

    def pre_linear(x, w, b):
        return F.linear(x, w, b)

    def post_addmm(x, w, b):
        wt = torch.ops.aten.t.default(w)
        return torch.ops.aten.addmm.default(b, x, wt)

    x = torch.ones(4, 32, dtype=torch.bfloat16)
    w = torch.zeros(16, 32, dtype=torch.bfloat16)
    b_1d = torch.arange(32, dtype=torch.bfloat16)[::2]
    b_2d = torch.arange(4 * 32, dtype=torch.bfloat16).view(4, 32)[:, ::2]
    assert b_1d.stride(-1) == 2 and b_2d.stride(-1) == 2

    # DecodeLinearPrePass rejects stride-2 1-D bias
    gm_pre = _trace_with_meta(pre_linear, x, w, b_1d)
    rocm_gemm.DecodeLinearPrePass()(gm_pre.graph)
    assert [n.target for n in gm_pre.graph.nodes if n.op == "call_function"] == [F.linear]

    # DecodeGemmPass rejects both stride-2 1-D and stride-2 2-D bias
    for b_strided in (b_1d, b_2d):
        gm_post = _trace_with_meta(post_addmm, x, w, b_strided)
        rocm_gemm.DecodeGemmPass()(gm_post.graph)
        calls = [n.target for n in gm_post.graph.nodes if n.op == "call_function"]
        assert torch.ops.mstar.decode_gemv.default not in calls
        assert torch.ops.aten.addmm.default in calls

    # Runtime custom op and Triton wrapper fall back cleanly with exact bias values (zero weights)
    out_op_1d = torch.ops.mstar.decode_gemv(x, w, b_1d)
    assert torch.equal(out_op_1d, b_1d.unsqueeze(0).expand(4, 16))
    out_op_2d = torch.ops.mstar.decode_gemv(x, w, b_2d)
    assert torch.equal(out_op_2d, b_2d)

    out_triton_1d = triton_gemv.decode_gemv(x, w, b_1d)
    assert torch.equal(out_triton_1d, b_1d.unsqueeze(0).expand(4, 16))
    out_triton_2d = triton_gemv.decode_gemv(x, w, b_2d)
    assert torch.equal(out_triton_2d, b_2d)

    with pytest.raises(ValueError, match="unit last-dimension bias stride"):
        triton_gemv._launch(
            x, w, torch.empty(4, 16, dtype=torch.bfloat16), b_1d, 16, 0, False, triton_gemv.DEFAULT_KNOBS,
        )


def test_aiter_shape_and_row_guards(fake_rocm_tables):
    """Off-table gfx942 AITER default is bounded to the measured bf16 range
    (N >= 1024, K <= 12288, rows <= 2, even N, K % 8 == 0, unbiased). Table rows
    naming aiter still enforce wvSpltK hardware bounds (rows <= 4, rows * K <= 32768)."""
    # Off-table gfx942 defaults inside measured bf16 range -> aiter
    assert rocm_gemm.gemv_impl(1, 1024, 12288) == "aiter"
    assert rocm_gemm.gemv_impl(2, 1024, 12288) == "aiter"
    # Small unmeasured N (< 1024) -> hipblaslt
    assert rocm_gemm.gemv_impl(1, 512, 4096) == "hipblaslt"
    assert rocm_gemm.gemv_impl(1, 64, 2048) == "hipblaslt"
    # Large unmeasured K (> 12288) -> hipblaslt
    assert rocm_gemm.gemv_impl(1, 1024, 14336) == "hipblaslt"
    assert rocm_gemm.gemv_impl(2, 1024, 16384) == "hipblaslt"
    # Non-bf16 dtype (fp16) -> hipblaslt off-table
    assert rocm_gemm.gemv_impl(1, 1024, 4096, dtype=torch.float16) == "hipblaslt"
    # odd N -> hipblaslt
    assert rocm_gemm.gemv_impl(1, 1025, 2048) == "hipblaslt"
    # biased -> hipblaslt
    assert rocm_gemm.gemv_impl(1, 1024, 2048, has_bias=True) == "hipblaslt"
    # 3 rows off-table -> hipblaslt (default caps at 2)
    assert rocm_gemm.gemv_impl(3, 1024, 2048) == "hipblaslt"

    # A table row naming aiter up to AITER_MAX_ROWS (4) works when LDS fits; > 4 or LDS overflow rejected
    _write_table(fake_rocm_tables, "decode_gemm", "Test_GPU", [
        {
            "dtype": "bfloat16",
            "shape": {"N": 64, "K": 32, "gated": 0},
            "provenance": PROV,
            "rows": {
                "4": {"impl": "aiter"},
                "8": {"impl": "aiter"},
                "*": {"impl": "hipblaslt"},
            },
        },
        {
            "dtype": "bfloat16",
            "shape": {"N": 1024, "K": 12288, "gated": 0},
            "provenance": PROV,
            "rows": {
                "4": {"impl": "aiter"},
                "*": {"impl": "hipblaslt"},
            },
        },
    ])
    registry.reset_lookups()
    assert rocm_gemm.gemv_impl(4, 64, 32) == "aiter"
    assert rocm_gemm.gemv_impl(8, 64, 32) == "hipblaslt"
    # 4 * 12288 = 49152 > 32768 LDS limit -> hipblaslt even if table names aiter
    assert rocm_gemm.gemv_impl(4, 1024, 12288) == "hipblaslt"


def test_hipblaslt_tuned_requires_exact_bucket_and_matching_stack(fake_rocm_tables, monkeypatch):
    _write_table(fake_rocm_tables, "decode_gemm", "Test_GPU", [
        {
            "dtype": "bfloat16",
            "shape": {"N": 64, "K": 32, "gated": 0},
            "provenance": {**PROV, "stack": "test-stack"},
            "rows": {
                "8": {"impl": "hipblaslt_tuned", "config": {"solution": 42}},
                "*": {"impl": "hipblaslt"},
            },
        },
    ])
    assert rocm_gemm.gemv_impl(8, 64, 32) == "hipblaslt_tuned"
    assert rocm_gemm.gemv_impl(8, 64, 32, has_bias=True) == "hipblaslt"
    # intermediate row count must not reuse M=8 hipBLASLt solution
    assert rocm_gemm.gemv_impl(6, 64, 32) == "hipblaslt"

    monkeypatch.setattr(rocm_gemm, "_stack", lambda: "other-stack")
    assert rocm_gemm.gemv_impl(8, 64, 32) == "hipblaslt"


def test_late_hipblaslt_mapping_invalidates_tuned_ids_without_probing_each_decode(fake_rocm_tables, monkeypatch):
    _write_table(fake_rocm_tables, "decode_gemm", "Test_GPU", [{
        "dtype": "bfloat16", "shape": {"N": 64, "K": 32, "gated": 0},
        "provenance": {**PROV, "stack": "test-stack"},
        "rows": {"32": {"impl": "hipblaslt_tuned", "config": {"solution": 42}}, "*": {"impl": "hipblaslt"}},
    }])
    probes, launches = [], []

    def probe():
        probes.append(stack)
        return stack

    def hipb(x, wt, solution):
        launches.append(solution)
        return x @ wt

    monkeypatch.setattr(platforms.interface, "hipblaslt_stack", probe)
    monkeypatch.setattr(rocm_gemm, "_aiter_hipb", lambda: hipb)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    x = torch.randn(32, 32, dtype=torch.bfloat16)
    w = torch.randn(64, 32, dtype=torch.bfloat16)
    stack = "hip-only"  # hipBLASLt not mapped yet
    assert not rocm_gemm.tunes_wide_decode()
    stack = "test-stack"
    assert rocm_gemm.tunes_wide_decode()
    matched = rocm_gemm.DecodeLinearPrePass().uuid()
    rocm_gemm.decode_linear(x, w, None)
    warm = len(probes)
    rocm_gemm.decode_linear(x, w, None)
    assert launches == [42, 42] and len(probes) == warm

    stack = None  # a second library was mapped after warmup
    assert rocm_gemm.DecodeLinearPrePass().uuid() != matched
    assert not rocm_gemm.tunes_wide_decode()
    assert rocm_gemm.gemv_impl(32, 64, 32) == "hipblaslt"
    torch.testing.assert_close(rocm_gemm.decode_linear(x, w, None), F.linear(x, w))
    assert launches == [42, 42]


def test_pass_uuid_changes_with_stack_and_aiter_availability(fake_rocm_tables, monkeypatch):
    """Inductor pass UUIDs incorporate hipblaslt_stack() and _have_aiter() so cache
    entries invalidate automatically in both directions when either changes."""
    _write_table(fake_rocm_tables, "decode_gemm", "Test_GPU", [{
        "dtype": "bfloat16", "shape": {"N": 64, "K": 32, "gated": 0},
        "provenance": {**PROV, "stack": "test-stack"},
        "rows": {"8": {"impl": "hipblaslt_tuned", "config": {"solution": 42}}, "*": {"impl": "hipblaslt"}},
    }])
    pre = rocm_gemm.DecodeLinearPrePass()
    post = rocm_gemm.DecodeGemmPass()

    u_base = pre.uuid()
    assert post.uuid() == u_base

    monkeypatch.setattr(rocm_gemm, "_stack", lambda: "other-stack")
    u_other_stack = pre.uuid()
    assert u_other_stack != u_base
    assert post.uuid() == u_other_stack

    monkeypatch.setattr(rocm_gemm, "_stack", lambda: None)
    u_no_stack = pre.uuid()
    assert u_no_stack not in (u_base, u_other_stack)

    monkeypatch.setattr(rocm_gemm, "_stack", lambda: "test-stack")
    assert pre.uuid() == u_base

    monkeypatch.setattr(rocm_gemm, "_have_aiter", lambda: False)
    u_no_aiter = pre.uuid()
    assert u_no_aiter != u_base
    assert post.uuid() == u_no_aiter


def test_passes_use_fx_operand_device(fake_rocm_tables, monkeypatch):
    """FX passes read the CUDA device from the operands rather than falling back to current_device."""
    seen_gemv: list[object] = []
    seen_gated: list[object] = []

    def fake_gemv_impl(rows, n, k, dtype=torch.bfloat16, device=None, has_bias=False):
        seen_gemv.append(device)
        return "hipblaslt"

    def fake_fuses(rows, n, k, dtype=torch.bfloat16, device=None):
        seen_gated.append(device)
        return False

    monkeypatch.setattr(rocm_gemm, "gemv_impl", fake_gemv_impl)
    monkeypatch.setattr(rocm_gemm, "fuses_silu_mul", fake_fuses)
    # With CUDA faked as available, a fake cuda tensor initializes the real device.
    monkeypatch.setattr("torch._subclasses.fake_tensor.init_gpu_context", lambda device: None)

    def gated(x, w):
        gate, up = F.linear(x, w).split(32, dim=-1)
        return F.silu(gate) * up

    def lowered(x, w):
        return torch.ops.aten.mm.default(x, torch.ops.aten.t.default(w))

    with FakeTensorMode():
        x = torch.empty((4, 32), dtype=torch.bfloat16, device="cuda:1")
        w = torch.empty((64, 32), dtype=torch.bfloat16, device="cuda:1")
        gm_pre = _trace_with_meta(gated, x, w)
        rocm_gemm.DecodeLinearPrePass()(gm_pre.graph)
        gm_post = _trace_with_meta(lowered, x, w)
        rocm_gemm.DecodeGemmPass()(gm_post.graph)

    assert seen_gated == [torch.device("cuda", 1)]
    assert seen_gemv == [torch.device("cuda", 1), torch.device("cuda", 1)]


def test_decode_linear_makes_inputs_contiguous_for_hipb_mm(fake_rocm_tables, monkeypatch):
    seen_contiguous = []

    def fake_hipb(x, wt, sol, bias=None):
        seen_contiguous.append((x.is_contiguous(), wt.t().is_contiguous(), sol))
        return F.linear(x, wt.t(), bias)

    monkeypatch.setattr(rocm_gemm, "_aiter_hipb", lambda: fake_hipb)
    monkeypatch.setattr(rocm_gemm, "_decode_solution", lambda *a, **k: 77)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))

    x_buf = torch.randn(4, 64, dtype=torch.bfloat16)
    x_strided = x_buf[:, :32]
    assert not x_strided.is_contiguous()
    w = torch.randn(32, 64, dtype=torch.bfloat16).t()

    out = rocm_gemm.decode_linear(x_strided, w, None)
    bias = torch.randn(64, dtype=w.dtype)
    torch.testing.assert_close(rocm_gemm.decode_linear(x_strided, w, bias), F.linear(x_strided, w, bias))
    torch.testing.assert_close(rocm_gemm.decode_linear(x_strided.float(), w.float(), None),
                               F.linear(x_strided.float(), w.float()))
    assert seen_contiguous == [(True, True, 77)]
    torch.testing.assert_close(out, F.linear(x_strided, w))


def test_pre_pass_fuses_gated_silu_mul_when_table_picks_fused(fake_rocm_tables):
    _write_table(fake_rocm_tables, "decode_gemm", "Test_GPU", [
        {
            "dtype": "bfloat16",
            "shape": {"N": 64, "K": 32, "gated": 1},
            "provenance": PROV,
            "rows": {
                "4": {"impl": "fused", "config": {"block_n": 16, "block_k": 32}},
                "*": {"impl": "unfused"},
            },
        },
    ])

    def gated(x, w):
        gate, up = F.linear(x, w).split(32, dim=-1)
        return F.silu(gate) * up

    w = torch.randn(64, 32, dtype=torch.bfloat16)
    gm4 = _trace_with_meta(gated, torch.randn(4, 32, dtype=torch.bfloat16), w)
    rocm_gemm.DecodeLinearPrePass()(gm4.graph)
    assert [n.target for n in gm4.graph.nodes if n.op == "call_function"] == [
        torch.ops.mstar.decode_gemv_silu_mul.default,
    ]

    # row 8 falls into "*" -> unfused
    gm8 = _trace_with_meta(gated, torch.randn(8, 32, dtype=torch.bfloat16), w)
    rocm_gemm.DecodeLinearPrePass()(gm8.graph)
    assert torch.ops.mstar.decode_gemv_silu_mul.default not in [
        n.target for n in gm8.graph.nodes if n.op == "call_function"
    ]


def test_post_pass_rewrites_lowered_mm_and_addmm_including_permute(fake_rocm_tables):
    _write_table(fake_rocm_tables, "decode_gemm", "Test_GPU", [
        {
            "dtype": "bfloat16",
            "shape": {"N": 64, "K": 32, "gated": 0},
            "provenance": PROV,
            "rows": {"4": {"impl": "triton"}, "*": {"impl": "hipblaslt"}},
        },
    ])

    def lowered_t(x, w, b):
        wt = torch.ops.aten.t.default(w)
        return torch.ops.aten.addmm.default(b, x, wt)

    def lowered_permute(x, w):
        wt = torch.ops.aten.permute.default(w, [1, 0])
        return torch.ops.aten.mm.default(x, wt)

    x = torch.randn(4, 32, dtype=torch.bfloat16)
    w = torch.randn(64, 32, dtype=torch.bfloat16)
    b = torch.randn(64, dtype=torch.bfloat16)

    gm_t = _trace_with_meta(lowered_t, x, w, b)
    rocm_gemm.DecodeGemmPass()(gm_t.graph)
    assert [n.target for n in gm_t.graph.nodes if n.op == "call_function"] == [
        torch.ops.mstar.decode_gemv.default,
    ]

    gm_p = _trace_with_meta(lowered_permute, x, w)
    rocm_gemm.DecodeGemmPass()(gm_p.graph)
    assert [n.target for n in gm_p.graph.nodes if n.op == "call_function"] == [
        torch.ops.mstar.decode_gemv.default,
    ]


def test_decode_gemm_passes_arch_gate_and_env_off_switch(fake_rocm_tables, monkeypatch):
    """gfx942 activates passes with AITER even without a table; gfx950 only activates
    when a table exists (no unmeasured AITER default); CUDA, unknown arches, and
    MSTAR_ROCM_DECODE_GEMM=0 return None."""
    # gfx942 + AITER + no table -> active
    assert rocm_gemm.decode_gemm_passes() is not None

    # MSTAR_ROCM_DECODE_GEMM=0 disables passes cleanly
    monkeypatch.setenv(rocm_gemm.DISABLE_ENV, "0")
    registry.reset_lookups()
    assert rocm_gemm.decode_gemm_passes() is None
    assert rocm_gemm.inductor_pass_overrides(1, rows=1, is_packed=False) == {}
    monkeypatch.delenv(rocm_gemm.DISABLE_ENV)
    registry.reset_lookups()
    assert rocm_gemm.decode_gemm_passes() is not None

    # gfx950 + AITER + no table -> None (AITER default is gfx942-only)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties",
        lambda dev=None: SimpleNamespace(gcnArchName="gfx950:sramecc+", multi_processor_count=256),
    )
    monkeypatch.setattr(rocm_gemm, "device_key", lambda dev=None: DeviceKey("AMD Instinct MI350X", "gfx950"))
    monkeypatch.setattr(platforms, "resolve_platform", RocmPlatform)
    registry.reset_lookups()
    assert rocm_gemm.decode_gemm_passes() is None
    assert rocm_gemm.gemv_impl(1, 1024, 2048) == "hipblaslt"

    # gfx950 WITH a table -> passes activate
    _write_table(fake_rocm_tables, "decode_gemm", "gfx950", [
        {
            "dtype": "bfloat16",
            "shape": {"N": 64, "K": 32, "gated": 0},
            "provenance": {**PROV, "arch": "gfx950"},
            "rows": {"4": {"impl": "triton"}, "*": {"impl": "hipblaslt"}},
        },
    ])
    registry.reset_lookups()
    assert rocm_gemm.decode_gemm_passes() is not None

    # CUDA platform -> None
    monkeypatch.setattr(platforms, "resolve_platform", CudaPlatform)
    registry.reset_lookups()
    assert rocm_gemm.decode_gemm_passes() is None


def test_tunes_wide_decode_reads_table_and_respects_stack(fake_rocm_tables, monkeypatch):
    """tunes_wide_decode loads the active Path table files via load_table, returns
    True only when a stack-matched hipblaslt_tuned bucket exceeds 16 rows, and
    _pass_hash hashes those files without raising."""
    # No table yet -> False
    assert rocm_gemm.tunes_wide_decode() is False

    # Only <= 16 bucket -> False
    _write_table(fake_rocm_tables, "decode_gemm", "Test_GPU", [
        {
            "dtype": "bfloat16",
            "shape": {"N": 64, "K": 32, "gated": 0},
            "provenance": {**PROV, "stack": "test-stack"},
            "rows": {
                "16": {"impl": "hipblaslt_tuned", "config": {"solution": 42}},
                "*": {"impl": "hipblaslt"},
            },
        },
    ])
    registry.reset_lookups()
    assert rocm_gemm.tunes_wide_decode() is False
    assert isinstance(rocm_gemm._pass_hash(), bytes)

    # Wide bucket (> 16) with matching stack -> True
    _write_table(fake_rocm_tables, "decode_gemm", "Test_GPU", [
        {
            "dtype": "bfloat16",
            "shape": {"N": 64, "K": 32, "gated": 0},
            "provenance": {**PROV, "stack": "test-stack"},
            "rows": {
                "32": {"impl": "hipblaslt_tuned", "config": {"solution": 99}},
                "*": {"impl": "hipblaslt"},
            },
        },
    ])
    registry.reset_lookups()
    assert rocm_gemm.tunes_wide_decode() is True

    # Mismatched stack -> False
    monkeypatch.setattr(rocm_gemm, "_stack", lambda: "other-stack")
    registry.reset_lookups()
    assert rocm_gemm.tunes_wide_decode() is False


def test_inductor_pass_overrides_decode_and_packed_prefill(monkeypatch):
    """Captured buckets carry their row count. Packed buckets skip both passes."""
    import torch._inductor.config as inductor_config

    plat = RocmPlatform()
    fake_passes = (object(), object())
    monkeypatch.setattr(platforms, "resolve_platform", lambda: plat)
    monkeypatch.setattr(rocm_gemm, "decode_gemm_passes", lambda: fake_passes)
    monkeypatch.setattr(rocm_gemm, "tunes_wide_decode", lambda: True)

    # A forward with no capture layout keeps the platform codegen settings.
    assert plat.inductor_overrides(16) == {"max_autotune_gemm_backends": "ATEN"}
    assert plat.inductor_overrides(64) == {}

    # Non-packed decode <= 16 installs passes
    ov16 = rocm_gemm.inductor_pass_overrides(16, rows=16, is_packed=False)
    assert ov16 == {
        "pre_grad_custom_pass": fake_passes[0],
        "post_grad_custom_post_pass": fake_passes[1],
    }
    # Singleton packed prefill (num_tokens=1, rows=1, is_packed=True) is NOT treated as decode
    assert rocm_gemm.inductor_pass_overrides(1, rows=1, is_packed=True) == {}
    # Small packed prefill (num_tokens=8, rows=1, is_packed=True) stays off decode passes
    assert rocm_gemm.inductor_pass_overrides(8, rows=1, is_packed=True) == {}
    # 32-token non-packed non-decode bucket gets no passes
    assert rocm_gemm.inductor_pass_overrides(32, rows=1, is_packed=False) == {}
    # 64-row decode bucket gets passes when wide decode tuning is active
    ov64_dec = rocm_gemm.inductor_pass_overrides(64, rows=64, is_packed=False)
    assert ov64_dec["pre_grad_custom_pass"] is fake_passes[0]
    # 64-token packed bucket with rows=64 stays off decode passes
    assert rocm_gemm.inductor_pass_overrides(64, rows=64, is_packed=True) == {}
    # 64-row decode bucket without wide decode tuning gets no passes
    monkeypatch.setattr(rocm_gemm, "tunes_wide_decode", lambda: False)
    assert rocm_gemm.inductor_pass_overrides(64, rows=64, is_packed=False) == {}

    # with_inductor_overrides merges ATEN + passes for non-packed decode, and ATEN only for packed singleton
    def read_cfg():
        return inductor_config.max_autotune_gemm_backends, inductor_config.pre_grad_custom_pass

    assert with_inductor_overrides(read_cfg, 1, rows=1, is_packed=False)() == ("ATEN", fake_passes[0])
    assert with_inductor_overrides(read_cfg, 1, rows=1, is_packed=True)() == (
        "ATEN", inductor_config.pre_grad_custom_pass,
    )


def test_decode_gemm_sweep_rows_preserves_adjacent_identical_hipblaslt_tuned():
    from benchmark.kernels.decode_gemm import DecodeGemmSweep
    from mstar.kernels import Choice

    sweep = DecodeGemmSweep({"N": 1024, "K": 2048, "gated": 0}, torch.bfloat16, torch.device("cpu"))
    sol = Choice("hipblaslt_tuned", {"solution": 42})
    rows = sweep.rows([
        (1, Choice("aiter")),
        (2, Choice("aiter")),
        (16, sol),
        (32, sol),
        (48, Choice("hipblaslt")),
    ])
    assert rows == (
        (2, Choice("aiter")),
        (16, sol),
        (32, sol),
        (None, Choice("hipblaslt")),
    )


def test_decode_gemm_sweep_shares_aiter_default_predicate(fake_rocm_tables):
    from benchmark.kernels.decode_gemm import DecodeGemmSweep
    from mstar.kernels import Choice

    # Measured bf16 shape on gfx942 -> aiter at M=1..2, hipblaslt at M=4
    s_hit = DecodeGemmSweep({"N": 1024, "K": 12288, "gated": 0}, torch.bfloat16, GPU)
    assert s_hit._default_choice(1) == Choice("aiter")
    assert s_hit._default_choice(2) == Choice("aiter")
    assert s_hit._default_choice(4) == Choice("hipblaslt")

    # Small N, large K, or fp16 -> hipblaslt (same predicate as rocm_gemm.aiter_default_applies)
    hip = Choice("hipblaslt")
    assert DecodeGemmSweep({"N": 512, "K": 4096, "gated": 0}, torch.bfloat16, GPU)._default_choice(1) == hip
    assert DecodeGemmSweep({"N": 1024, "K": 14336, "gated": 0}, torch.bfloat16, GPU)._default_choice(1) == hip
    assert DecodeGemmSweep({"N": 1024, "K": 4096, "gated": 0}, torch.float16, GPU)._default_choice(1) == hip


@pytest.mark.parametrize("mutate", [False, True])
def test_fused_gate_reads_input_at_original_projection(fake_rocm_tables, mutate):
    _write_table(fake_rocm_tables, "decode_gemm", "Test_GPU", [{
        "dtype": "bfloat16", "shape": {"N": 64, "K": 32, "gated": 1},
        "provenance": PROV, "rows": {"1": {"impl": "fused"}, "*": {"impl": "unfused"}},
    }])

    def gated(x, w):
        y = F.linear(x, w)
        if mutate:
            x.add_(1)
        gate, up = y.split(32, dim=-1)
        return F.silu(gate) * up

    x = torch.zeros(1, 32, dtype=torch.bfloat16)
    w = torch.zeros(64, 32, dtype=x.dtype)
    w[:, 0] = 1
    gm = _trace_with_meta(gated, x.clone(), w)
    rocm_gemm.DecodeLinearPrePass()(gm.graph)
    gm.graph.lint()
    gm.recompile()
    assert any(n.target == torch.ops.mstar.decode_gemv_silu_mul.default for n in gm.graph.nodes)
    torch.testing.assert_close(gm(x.clone(), w), gated(x.clone(), w), rtol=0, atol=0)


def test_zero_k_stays_on_linear(fake_rocm_tables):
    assert not rocm_gemm.aiter_fits(1, 1024, 0)
    x = torch.empty(1, 0, dtype=torch.bfloat16)
    w = torch.empty(1024, 0, dtype=x.dtype)
    def linear(x, w):
        return F.linear(x, w)

    gm = _trace_with_meta(linear, x, w)
    rocm_gemm.DecodeLinearPrePass()(gm.graph)
    assert [n.target for n in gm.graph.nodes if n.op == "call_function"] == [F.linear]


def test_skinny_gemm_rejects_transposed_weight(fake_rocm_tables, monkeypatch):
    # flexible_layout allows Inductor to choose the layout of either argument.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(rocm_gemm, "_aiter_wv_spltk", lambda: pytest.fail("noncontiguous weight reached AITER"))
    x = torch.randn(1, 32, dtype=torch.bfloat16)
    w = torch.randn(32, 64, dtype=x.dtype).t()
    torch.testing.assert_close(rocm_gemm.skinny_gemm_any(x, w, None), F.linear(x, w))


def test_no_hipblaslt_extension_for_shadowed_solution(fake_rocm_tables, monkeypatch):
    entry = {
        "dtype": "bfloat16", "shape": {"N": 64, "K": 32, "gated": 0},
        "provenance": {**PROV, "stack": "test-stack"},
    }
    _write_table(fake_rocm_tables, "decode_gemm", "gfx942", [{
        **entry, "rows": {"64": {"impl": "hipblaslt_tuned", "config": {"solution": 42}}, "*": {"impl": "hipblaslt"}},
    }])
    _write_table(fake_rocm_tables, "decode_gemm", "Test_GPU", [{**entry, "rows": {"*": {"impl": "hipblaslt"}}}])
    monkeypatch.setattr(rocm_gemm, "_stack", lambda: pytest.fail("shadowed solution loaded hipBLASLt"))
    assert not rocm_gemm.tunes_wide_decode()
    assert isinstance(rocm_gemm.DecodeLinearPrePass().uuid(), bytes)


@pytest.mark.parametrize("field", ["pre_grad_custom_pass", "post_grad_custom_post_pass"])
def test_explicit_inductor_pass_takes_priority(fake_rocm_tables, field):
    from torch._inductor import config

    user_pass = object()
    with config.patch(**{field: user_pass}):
        wrapped = with_inductor_overrides(lambda: getattr(config, field), 1, rows=1)
        assert wrapped() is user_pass
        assert rocm_gemm.inductor_pass_overrides(1, rows=1) == {}


@pytest.mark.parametrize("quick", [True, False])
def test_sweep_only_emits_realisable_split_counts(quick):
    from benchmark.kernels.decode_gemm import triton_candidates

    configs = triton_candidates(64, 1024, quick=quick)
    assert any(c["split_k"] > 1 for c in configs)
    assert all(c["split_k"] <= -(-1024 // c["block_k"]) for c in configs)
