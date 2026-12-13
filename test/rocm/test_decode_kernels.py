"""ROCm GPU parity and capture tests for decode GEMM ops and Inductor passes."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from mstar.kernels import rocm_gemm
from mstar.kernels.table import load_table
from mstar.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform.is_rocm()),
    reason="ROCm GPU required",
)

DEV = torch.device("cuda")


@pytest.mark.parametrize("rows", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("split_k,use_dot,xcd_remap", [
    (1, False, False),
    (4, False, True),
    (2, True, True),
])
@pytest.mark.parametrize("with_bias", [False, True])
def test_triton_decode_gemv_matches_linear(rows, split_k, use_dot, xcd_remap, with_bias):
    from mstar.kernels.triton.gemv import decode_gemv

    g = torch.Generator(device=DEV).manual_seed(rows * 17 + split_k)
    k, n = 1024, 1536
    x = torch.randn(rows, k, dtype=torch.bfloat16, device=DEV, generator=g)
    w = torch.randn(n, k, dtype=torch.bfloat16, device=DEV, generator=g) * (k**-0.5)
    b = torch.randn(n, dtype=torch.bfloat16, device=DEV, generator=g) if with_bias else None

    knobs = {
        "block_n": 32,
        "block_k": 128,
        "split_k": split_k,
        "num_warps": 4,
        "waves_per_eu": 0,
        "use_dot": use_dot,
        "xcd_remap": xcd_remap,
        "num_stages": 1,
    }
    out = decode_gemv(x, w, b, knobs=knobs)
    ref = F.linear(x, w, b)
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("rows", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("split_k", [1, 4])
def test_triton_decode_gemv_silu_mul_matches_reference(rows, split_k):
    from mstar.kernels.triton.gemv import decode_gemv_silu_mul

    g = torch.Generator(device=DEV).manual_seed(rows * 31 + split_k)
    k, n = 1024, 7168
    x = torch.randn(rows, k, dtype=torch.bfloat16, device=DEV, generator=g)
    w = torch.randn(n, k, dtype=torch.bfloat16, device=DEV, generator=g) * (k**-0.5)

    knobs = {
        "block_n": 32,
        "block_k": 128,
        "split_k": split_k,
        "num_warps": 4,
        "waves_per_eu": 0,
        "use_dot": False,
        "xcd_remap": True,
        "num_stages": 1,
    }
    out = decode_gemv_silu_mul(x, w, knobs=knobs)
    gate, up = F.linear(x, w).split(n // 2, dim=-1)
    ref = F.silu(gate) * up
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)


def test_strided_bias_decode_gemv_and_passes_match_reference():
    """Sliced 1-D (bias[::2]) and 2-D (bias[:, ::2]) biases must not hit the
    unit-stride Triton epilogue and must match F.linear / addmm exactly."""
    from mstar.kernels.triton import gemv as triton_gemv
    from mstar.platforms.compile import with_inductor_overrides

    rows, k, n = 4, 1024, 1536
    x = torch.ones(rows, k, dtype=torch.bfloat16, device=DEV)
    w = torch.zeros(n, k, dtype=torch.bfloat16, device=DEV)
    b1d = torch.arange(n * 2, dtype=torch.bfloat16, device=DEV)[::2]
    b2d = torch.arange(rows * n * 2, dtype=torch.bfloat16, device=DEV).view(rows, n * 2)[:, ::2]

    torch.testing.assert_close(torch.ops.mstar.decode_gemv(x, w, b1d), F.linear(x, w, b1d))
    torch.testing.assert_close(torch.ops.mstar.decode_gemv(x, w, b2d), F.linear(x, w) + b2d)
    torch.testing.assert_close(triton_gemv.decode_gemv(x, w, b1d), F.linear(x, w, b1d))
    torch.testing.assert_close(triton_gemv.decode_gemv(x, w, b2d), F.linear(x, w) + b2d)

    def linear_1d(inp, bias):
        return F.linear(inp, w, bias)

    def addmm_2d(inp, bias):
        return torch.addmm(bias, inp, w.t())

    torch._dynamo.reset()
    c1 = with_inductor_overrides(torch.compile(linear_1d, mode="default"), num_tokens=rows, rows=rows)
    torch.testing.assert_close(c1(x, b1d), F.linear(x, w, b1d))
    torch._dynamo.reset()
    c2 = with_inductor_overrides(torch.compile(addmm_2d, mode="default"), num_tokens=rows, rows=rows)
    torch.testing.assert_close(c2(x, b2d), F.linear(x, w) + b2d)


def _install_kernel_counters(monkeypatch) -> dict[str, int]:
    """Wrap AITER wvSpltK, AITER hipb_mm, and Triton GEMV _launch with call counters."""
    from mstar.kernels.triton import gemv as triton_gemv

    counts = {"aiter": 0, "hipblaslt_tuned": 0, "triton": 0, "fused": 0}

    orig_launch = triton_gemv._launch

    def counting_launch(x, weight, out, bias, n_out, up_rows, silu_mul, knobs):
        counts["fused" if silu_mul else "triton"] += 1
        return orig_launch(x, weight, out, bias, n_out, up_rows, silu_mul, knobs)

    monkeypatch.setattr(triton_gemv, "_launch", counting_launch)

    if rocm_gemm._have_aiter():
        real_wv = rocm_gemm._aiter_wv_spltk()

        def counting_wv(*args, **kwargs):
            counts["aiter"] += 1
            return real_wv(*args, **kwargs)

        monkeypatch.setattr(rocm_gemm, "_aiter_wv_spltk", lambda: counting_wv)

        real_hipb = rocm_gemm._aiter_hipb()

        def counting_hipb(*args, **kwargs):
            counts["hipblaslt_tuned"] += 1
            return real_hipb(*args, **kwargs)

        monkeypatch.setattr(rocm_gemm, "_aiter_hipb", lambda: counting_hipb)

    return counts


def test_decode_gemm_passes_compile_and_capture_on_rocm(monkeypatch):
    from mstar.platforms.compile import with_inductor_overrides

    assert rocm_gemm.decode_gemm_passes() is not None
    counts = _install_kernel_counters(monkeypatch)
    k, n = 1024, 7168
    w_gu = torch.randn(n, k, dtype=torch.bfloat16, device=DEV) * (k**-0.5)
    w_down = torch.randn(k, n // 2, dtype=torch.bfloat16, device=DEV) * ((n // 2) ** -0.5)
    x = torch.randn(1, k, dtype=torch.bfloat16, device=DEV)

    def mlp(inp):
        gate, up = F.linear(inp, w_gu).split(n // 2, dim=-1)
        return F.linear(F.silu(gate) * up, w_down)

    ref = mlp(x)
    monkeypatch.setattr(rocm_gemm, "_logged", set())
    torch._dynamo.reset()
    # A disk cache hit reuses the rewritten graph without running the passes under test.
    with torch._inductor.config.patch(force_disable_caches=True):
        compiled = with_inductor_overrides(torch.compile(mlp, mode="default"), num_tokens=1, rows=1)
        out = compiled(x)
    assert rocm_gemm._logged, "decode_gemm passes did not rewrite any linear in the compiled graph"
    assert sum(counts.values()) > 0, "rewritten decode_gemm ops silently fell back to F.linear"
    torch.testing.assert_close(out, ref, rtol=3e-2, atol=3e-2)

    # HIP graph capture and replay
    static_x = x.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = compiled(static_x)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(static_out, ref, rtol=3e-2, atol=3e-2)


def test_active_device_decode_gemm_table_parity_and_replay(monkeypatch):
    """Exercise every numeric row of the active ROCm GPU's decode_gemm table
    (aiter, triton, fused, hipblaslt_tuned, hipblaslt) against F.linear eagerly
    and under HIP graph replay, failing if any non-hipblaslt row silently falls
    back to F.linear."""
    paths = rocm_gemm._device_table_paths()
    if not paths:
        pytest.skip("no decode_gemm table for the active ROCm GPU")

    counts = _install_kernel_counters(monkeypatch)
    entries = load_table(paths[0], rocm_gemm.DECODE_GEMM.name)
    assert entries
    checked = 0
    for entry in entries:
        dtype = getattr(torch, entry.dtype)
        shape = dict(entry.shape)
        n, k, gated = shape["N"], shape["K"], bool(shape["gated"])
        g_w = torch.Generator(device=DEV).manual_seed(n + k)
        w = (torch.randn(n, k, dtype=dtype, device=DEV, generator=g_w) * (k**-0.5)).contiguous()
        for bucket, choice in entry.rows:
            if bucket is None:
                continue
            impl = choice.impl
            if impl == "unfused":
                continue
            if impl == "hipblaslt_tuned" and not rocm_gemm._entry_solutions_apply(entry, rocm_gemm._stack()):
                continue
            g_x = torch.Generator(device=DEV).manual_seed(bucket * 13 + k)
            x = torch.randn(bucket, k, dtype=dtype, device=DEV, generator=g_x)

            if gated:
                gate, up = F.linear(x, w).split(n // 2, dim=-1)
                ref = F.silu(gate) * up
                fn = lambda a=x, b=w: torch.ops.mstar.decode_gemv_silu_mul(a, b)  # noqa: E731
            else:
                ref = F.linear(x, w)
                if impl == "aiter":
                    op = torch.ops.mstar.skinny_gemm_any if bucket == 1 else torch.ops.mstar.skinny_gemm
                    fn = lambda a=x, b=w, op=op: op(a, b, None)  # noqa: E731
                elif impl == "triton":
                    fn = lambda a=x, b=w: torch.ops.mstar.decode_gemv(a, b, None)  # noqa: E731
                elif impl == "hipblaslt_tuned":
                    fn = lambda a=x, b=w: torch.ops.mstar.decode_linear(a, b, None)  # noqa: E731
                else:
                    fn = lambda a=x, b=w: F.linear(a, b)  # noqa: E731

            before = counts.get(impl, 0)
            eager = fn()
            if impl != "hipblaslt":
                assert counts[impl] == before + 1, (
                    f"decode_gemm {shape} bucket={bucket} impl={impl} silently fell back to F.linear"
                )
            torch.testing.assert_close(eager, ref, rtol=3e-2, atol=3e-2)

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                fn()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                replayed = fn()
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(replayed, ref, rtol=3e-2, atol=3e-2)
            checked += 1
    assert checked > 0


@pytest.mark.parametrize("use_dot", [False, True])
def test_uneven_decode_gemv_and_gated_projection(use_dot):
    """Tail tiles, three live rows, strided input and weights, and distinct bias rows."""
    from mstar.kernels.triton.gemv import DEFAULT_KNOBS, decode_gemv, decode_gemv_silu_mul

    rows, k, n = 3, 520, 291
    g = torch.Generator(device=DEV).manual_seed(42)
    x = torch.randn(rows, 2 * k, dtype=torch.bfloat16, device=DEV, generator=g)[:, ::2]
    w = (torch.randn(k, 2 * n, dtype=x.dtype, device=DEV, generator=g) * (k ** -0.5)).t()
    bias = torch.randn(rows, 2 * n, dtype=x.dtype, device=DEV, generator=g)
    knobs = {**DEFAULT_KNOBS, "block_k": 128, "block_n": 16, "split_k": 2, "use_dot": use_dot}

    out = decode_gemv(x, w, bias, knobs)
    torch.testing.assert_close(out, F.linear(x, w, bias), rtol=2e-2, atol=2e-2)
    gate, up = F.linear(x, w).chunk(2, dim=-1)
    fused = decode_gemv_silu_mul(x, w, knobs)
    torch.testing.assert_close(fused, F.silu(gate) * up, rtol=2e-2, atol=2e-2)
