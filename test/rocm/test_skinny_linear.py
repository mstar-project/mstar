"""``mstar::skinny_linear`` (AITER's ``wvSpltK``) at decode width on AMD GPUs.

Where it runs (gfx942 with AITER), one- and two-row unbiased bf16/fp16
products take it, eager, through the column- and row-parallel layers,
compiled and in a captured graph, and its error against an fp32 reference
stays within that of ``F.linear``'s (hipBLASLt) by a rounding. Every other
call, and every call on a device where it doesn't run, is ``F.linear``, which
a compiled graph then lowers itself.
"""

import pytest
import torch
import torch.nn.functional as F

from mstar.distributed.communication import CommGroup
from mstar.model.components import skinny_linear as sk
from mstar.model.components.distributed.linear import ColumnParallelLinear, RowParallelLinear
from mstar.model.components.skinny_linear import fits_skinny, linear, use_skinny
from mstar.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_rocm(), reason="needs an AMD GPU")

DEV = "cuda"
# Qwen3.5-9B's attention QKV, GDN input, MLP down and LM head projections
SHAPES = [(10240, 4096), (12352, 4096), (4096, 12288), (248320, 4096)]


def _aiter_has_wvspltk() -> bool:
    try:
        from aiter import wvSpltK  # noqa: F401
    except ImportError:
        return False
    return True


# Decided apart from the module's own check, so a regression there fails the
# tests below instead of skipping them
RUNS_HERE = (
    current_platform.is_rocm() and torch.cuda.is_available()
    and current_platform.arch(0) == "gfx942" and _aiter_has_wvspltk()
)
needs_kernel = pytest.mark.skipif(not RUNS_HERE, reason="wvSpltK doesn't run here (gfx942 with AITER)")
elsewhere = pytest.mark.skipif(RUNS_HERE, reason="wvSpltK runs here")
OP = torch.ops.mstar.skinny_linear


@pytest.fixture
def calls(monkeypatch):
    """Counts ``wvSpltK`` launches: the op's kernel, wrapped."""
    count = {"n": 0}
    real = sk._kernel

    def counted(device_index):
        hit = real(device_index)
        if hit is None:
            return None
        kernel, cus = hit

        def wrapped(*args):
            count["n"] += 1
            return kernel(*args)

        return wrapped, cus

    monkeypatch.setattr(sk, "_kernel", counted)
    torch._dynamo.reset()
    yield count
    torch._dynamo.reset()


def _inputs(rows, n, k, dtype, seed=0):
    torch.manual_seed(seed)
    return (torch.randn(rows, k, device=DEV, dtype=dtype),
            torch.randn(n, k, device=DEV, dtype=dtype) * 0.02)


def _within_hipblaslt_error(out, x, w):
    """``out`` is no further from the fp32 product than ``F.linear`` is, give or take one ulp."""
    ref = x.float() @ w.float().t()
    base = (F.linear(x, w).float() - ref).abs().max().item()
    err = (out.float() - ref).abs().max().item()
    ulp = ref.abs().max().item() * torch.finfo(x.dtype).eps
    assert err <= base + ulp, f"max |err| {err:.4g} against F.linear's {base:.4g} (+ one ulp {ulp:.4g})"


def _graph_ops(fn, *args):
    """Compile ``fn`` under Inductor and return its output and the targets of the
    FX graph dynamo hands Inductor."""
    from torch._inductor.compile_fx import compile_fx

    seen = []

    def backend(gm, example_inputs):
        seen.extend(node.target for node in gm.graph.nodes if node.op == "call_function")
        return compile_fx(gm, example_inputs)

    out = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)(*args)
    return out, seen


def _calls_the_op(targets) -> bool:
    """Whether an FX graph's targets include the op, as its overload packet or an overload."""
    return any(t is OP or getattr(t, "overloadpacket", None) is OP for t in targets)


def test_the_module_finds_the_kernel_exactly_where_it_runs():
    assert (sk._kernel(0) is not None) is RUNS_HERE
    assert sk._kernel_available(torch.device(DEV, 0)) is RUNS_HERE


@needs_kernel
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rows", [1, 2])
@pytest.mark.parametrize("n,k", SHAPES)
@torch.inference_mode()
def test_decode_rows_run_wvspltk_within_hipblaslts_error(n, k, rows, dtype, calls):
    x, w = _inputs(rows, n, k, dtype)
    assert use_skinny(x, w)
    _within_hipblaslt_error(linear(x, w), x, w)
    assert calls["n"] == 1


@needs_kernel
@pytest.mark.parametrize("layer", ["column", "row"])
def test_a_column_and_a_row_parallel_layer_run_it(layer, calls):
    group = CommGroup.trivial()
    if layer == "column":
        mod = ColumnParallelLinear(group, 4096, 12352, bias=False, dtype=torch.bfloat16)
    else:
        mod = RowParallelLinear(group, 12288, 4096, bias=False, dtype=torch.bfloat16)
    mod = mod.to(DEV)
    torch.manual_seed(0)
    with torch.no_grad():
        mod.weight.copy_(torch.randn_like(mod.weight) * 0.02)
    x = torch.randn(1, mod.weight.shape[1], device=DEV, dtype=torch.bfloat16)
    with torch.inference_mode():
        out = mod(x)
    _within_hipblaslt_error(out, x, mod.weight.detach())
    assert calls["n"] == 1


@needs_kernel
@torch.inference_mode()
def test_other_calls_stay_on_f_linear(calls):
    x, w = _inputs(4, 4096, 4096, torch.bfloat16)
    cases = {
        "three rows (F.linear is faster)": (x[:3], w),
        "fp32": (x[:1].float(), w.float()),
        "a transposed weight": (x[:1], w.t().contiguous().t()),
        "an odd output width": (x[:1], w[:4095]),
        "K not a multiple of 8": _inputs(1, 4096, 4100, torch.bfloat16),
        "two rows past the LDS": _inputs(2, 4096, 20480, torch.bfloat16),
    }
    for why, (a, b) in cases.items():
        assert not use_skinny(a, b), why
        assert torch.equal(linear(a, b), F.linear(a, b)), why
    with torch.enable_grad():
        assert not use_skinny(x[:1], w), "no autograd formula, so not with grad on"
    fp8 = torch.float8_e4m3fnuz if current_platform.arch(0) == "gfx942" else torch.float8_e4m3fn
    assert not use_skinny(x[:1], w.to(fp8)), "an fp8 weight (quantized linears take their own path)"
    assert calls["n"] == 0


@needs_kernel
@torch.inference_mode()
def test_a_biased_call_is_f_linear(calls):
    """``F.linear`` adds the bias before rounding to bf16; the kernel has no bias epilogue."""
    x, w = _inputs(1, 4096, 4096, torch.bfloat16)
    bias = torch.randn(4096, device=DEV, dtype=torch.bfloat16)
    assert not use_skinny(x, w, bias)
    out = linear(x.view(1, 1, 4096), w, bias)
    assert torch.equal(out, F.linear(x.view(1, 1, 4096), w, bias))
    assert calls["n"] == 0


@needs_kernel
@torch.inference_mode()
def test_a_compiled_graph_keeps_the_op_and_a_captured_one_replays_it(calls):
    x, w = _inputs(1, 12352, 4096, torch.bfloat16)
    out, ops = _graph_ops(lambda a: linear(a, w), x)
    assert _calls_the_op(ops), ops
    assert calls["n"] == 1
    _within_hipblaslt_error(out, x, w)

    fn = torch.compile(lambda a: linear(a, w), fullgraph=True, dynamic=False)
    static = x.clone()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        fn(static)  # compiles and warms up outside capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn(static)
    before = calls["n"]
    for seed in (1, 2):
        new, _ = _inputs(1, 12352, 4096, torch.bfloat16, seed=seed)
        static.copy_(new)
        graph.replay()
        torch.cuda.synchronize()
        _within_hipblaslt_error(out, new, w)
    assert calls["n"] == before, "a replay launches the recorded kernel, not the Python op"


@torch.inference_mode()
def test_where_it_doesnt_run_a_compiled_graph_lowers_f_linear(monkeypatch):
    """With no kernel for the device (another architecture, no AITER), eligible
    calls never reach the op, so Inductor keeps its own lowering of the GEMM."""
    monkeypatch.setattr(sk, "_kernel", lambda device_index: None)
    torch._dynamo.reset()
    try:
        x, w = _inputs(1, 12352, 4096, torch.bfloat16)
        assert fits_skinny(x, w) and not use_skinny(x, w)
        out, ops = _graph_ops(lambda a: linear(a, w), x)
        assert not _calls_the_op(ops), ops
        _within_hipblaslt_error(out, x, w)
    finally:
        torch._dynamo.reset()


@elsewhere
@torch.inference_mode()
def test_this_device_has_no_kernel():
    """On an AMD GPU other than gfx942, or without AITER, nothing takes the op."""
    x, w = _inputs(1, 4096, 4096, torch.bfloat16)
    assert fits_skinny(x, w) and not use_skinny(x, w)
    assert torch.equal(linear(x, w), F.linear(x, w))
