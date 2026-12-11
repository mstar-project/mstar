"""Unified kernel registry ``torch.library`` ops: one ``KernelOp`` per kernel with
its schema and fake defined once, implementations picked per platform and
architecture, the reference for CPU tensors and as fallback, warm-up, and the
CLI listing. ``current_platform`` is pointed at a chosen ``Platform``, so no
accelerator is needed.
"""

from __future__ import annotations

import ast
import itertools
import json
import logging
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from mstar import platforms
from mstar.engine.resources.rms_norm import rms_norm as rms_norm_mod
from mstar.engine.resources.rms_norm import run_rms_norm
from mstar.kernels import registry
from mstar.kernels.numerics import as_tensors
from mstar.kernels.registry import KernelOp, Tolerance, register
from mstar.platforms import CpuPlatform, CudaPlatform, RocmPlatform, XpuPlatform
from mstar.platforms.dispatch import PlatformDispatch

REPO = Path(__file__).resolve().parents[2]
_names = itertools.count()


def _scale(x, scale):
    return x * scale


def _scale_fake(x, scale):
    return torch.empty_like(x)


@pytest.fixture
def declare():
    """Register ops under fresh names; they leave the registry after the test
    (torch keeps their definitions, so a name is never reused)."""
    declared = []

    def make(schema="(Tensor x, float scale) -> Tensor", *, reference=_scale, fake=_scale_fake, **kwargs):
        name = f"_test_op_{next(_names)}"
        op = register(KernelOp(name=name, schema=schema, fake=fake, reference=reference, **kwargs))
        declared.append(name)
        return op

    yield make
    for name in declared:
        registry._OPS.pop(name, None)
        registry._RUNTIMES.pop(name, None)


@pytest.fixture
def on_platform(monkeypatch):
    def use(platform):
        monkeypatch.setattr(platforms, "resolve_platform", lambda: platform)
        return platform

    return use


class _Impl:
    """A factory whose implementation reports ``tag``; counts its runs and can fail."""

    def __init__(self, tag, error=None):
        self.tag, self.error, self.calls = tag, error, 0

    def __call__(self):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return lambda x, scale: (self.tag, x, scale)


class _OnArch(RocmPlatform):
    def __init__(self, arch):
        self._arch = arch

    def arch(self, device=None):
        return self._arch


# --- declaring ---------------------------------------------------------------


def test_declaring_runs_no_factory_and_resolves_no_platform(declare, monkeypatch):
    def no_device():
        raise AssertionError("resolved the platform")

    monkeypatch.setattr(platforms, "resolve_platform", no_device)
    impl = _Impl("cuda")
    op = declare(factories={"cuda": impl}, archs={"rocm:gfx950": _Impl("gfx950")})
    assert impl.calls == 0
    assert registry.get_op(op.name) is op and registry.get_op(op.qualname) is op


def test_the_op_gets_kernels_for_accelerators_and_a_composite_reference(declare):
    op = declare(factories={"cuda": _Impl("cuda")})
    for key in ("CUDA", "XPU", "CompositeExplicitAutograd", "Autograd"):
        assert torch._C._dispatch_has_kernel_for_dispatch_key(op.qualname, key), key
    assert torch.Tag.pt2_compliant_tag in op.op.default.tags


@pytest.mark.parametrize("platform", [CudaPlatform(), RocmPlatform(), XpuPlatform(), CpuPlatform()], ids=repr)
def test_cpu_tensors_run_the_reference_on_every_platform(declare, on_platform, platform):
    on_platform(platform)
    factories = {name: _Impl(name) for name in ("cuda", "rocm", "xpu")}
    op = declare(factories=factories)
    x = torch.arange(6.0).reshape(2, 3)
    torch.testing.assert_close(op(x, 2.0), x * 2)
    assert all(f.calls == 0 for f in factories.values())


def test_the_fake_gives_shapes_to_fake_and_meta_tensors(declare):
    op = declare()
    with FakeTensorMode():
        out = op(torch.empty(4, 8), 3.0)
    assert out.shape == (4, 8)
    assert op(torch.empty(2, 5, device="meta"), 3.0).shape == (2, 5)


def test_one_node_under_dynamo(declare):
    op = declare()

    def fn(x):
        return op.op(x + 1, 2.0) - 1

    graphs = []

    def capture(gm, _example_inputs):
        graphs.append(gm)
        return gm.forward

    x = torch.randn(3, 4)
    torch._dynamo.reset()
    compiled = torch.compile(fn, backend=capture, fullgraph=True)
    torch.testing.assert_close(compiled(x), fn(x))
    assert len(graphs) == 1
    assert any(n.target in (op.op, op.op.default) for n in graphs[0].graph.nodes)


def test_a_name_is_declared_once_and_keys_are_checked(declare):
    op = declare()
    assert register(op) is op
    with pytest.raises(ValueError, match="already registered"):
        register(KernelOp(name=op.name, schema=op.schema, fake=_scale_fake, reference=_scale, doc="different"))
    with pytest.raises(ValueError, match="both fake and reference"):
        KernelOp(name="_bad_schema", schema="(Tensor x) -> Tensor")
    with pytest.raises(ValueError, match="unknown implementation keys"):
        declare(factories={"tpu": _Impl("tpu")})
    with pytest.raises(ValueError, match="unknown implementation keys"):
        declare(factories={"cpu": _Impl("cpu")})
    with pytest.raises(ValueError, match="'<platform>:<arch>'"):
        declare(archs={"rocm:": _Impl("rocm")})


def test_mutated_args_come_from_the_schema(declare):
    def fill(out, x):
        out.copy_(x)

    op = declare("(Tensor(a!) out, Tensor x) -> ()", reference=fill, fake=lambda out, x: None)
    assert op.mutated_args() == (0,)
    assert torch._C._dispatch_has_kernel_for_dispatch_key(op.qualname, "ADInplaceOrView")
    out = torch.zeros(3)
    op(out, torch.ones(3))
    assert torch.equal(out, torch.ones(3))
    assert declare().mutated_args() == ()


# --- which implementation runs ---------------------------------------------------


@pytest.mark.parametrize("platform", [CudaPlatform(), RocmPlatform(), XpuPlatform()], ids=repr)
def test_each_platform_resolves_its_own_implementation_once(declare, on_platform, platform):
    on_platform(platform)
    factories = {name: _Impl(name) for name in ("cuda", "rocm", "xpu")}
    op = declare(factories=factories)
    assert op.implementation_key() == platform.name
    assert op.implementation()(None, 1.0)[0] == platform.name
    assert op.implementation() is op.implementation()
    assert {name: f.calls for name, f in factories.items()} == {name: int(name == platform.name) for name in factories}
    assert op.unavailable_reason() is None


@pytest.mark.parametrize(("arch", "expected"), [("gfx950", "rocm:gfx950"), ("gfx942", "rocm")])
def test_an_arch_implementation_wins_on_its_arch(declare, on_platform, arch, expected):
    on_platform(_OnArch(arch))
    op = declare(factories={"rocm": _Impl("rocm")}, archs={"rocm:gfx950": _Impl("rocm:gfx950")})
    assert op.implementation_key() == expected
    assert op.implementation()(None, 1.0)[0] == expected


def test_a_failing_factory_names_the_op_platform_and_cause(declare, on_platform):
    on_platform(RocmPlatform())
    cause = ImportError("No module named 'flashinfer'")
    factory = _Impl("rocm", error=cause)
    op = declare(factories={"rocm": factory})
    assert op.unavailable_reason() == "ImportError: No module named 'flashinfer'"
    assert op.describe(probe=True)["runs"] is None
    with pytest.raises(RuntimeError, match=f"{op.qualname} cannot run on rocm: ImportError") as excinfo:
        op.implementation()(None, 1.0)
    assert excinfo.value.__cause__ is cause
    op.unavailable_reason()
    assert factory.calls == 1, "a failure is kept, not retried per call"


def test_a_failing_factory_with_fallback_runs_the_reference_and_says_why(declare, on_platform, caplog):
    on_platform(CudaPlatform())
    op = declare(factories={"cuda": _Impl("cuda", error=OSError("libfoo.so"))}, fallback_to_reference=True)
    with caplog.at_level(logging.WARNING, logger=registry.logger.name):
        assert op.implementation() is _scale
        op.implementation()
    assert op.unavailable_reason() == "OSError: libfoo.so"
    assert caplog.text.count("runs its torch reference") == 1
    assert op.describe(probe=True)["runs"] == "reference"


def test_a_platform_without_an_implementation(declare, on_platform):
    on_platform(XpuPlatform())
    strict = declare(factories={"cuda": _Impl("cuda")})
    assert strict.implementation_key() is None
    assert strict.unavailable_reason() == "no implementation for platform xpu"
    with pytest.raises(NotImplementedError, match="no implementation for platform xpu"):
        strict.implementation()
    lenient = declare(factories={"cuda": _Impl("cuda")}, fallback_to_reference=True)
    assert lenient.implementation_key() == "reference"
    assert "runs the reference" in lenient.unavailable_reason()
    assert lenient.implementation() is _scale


def test_the_dispatch_is_what_accelerator_tensors_reach(declare, on_platform):
    on_platform(RocmPlatform())
    op = declare(factories={"rocm": _Impl("rocm")})
    assert op.dispatch(None, 2.0) == ("rocm", None, 2.0)
    assert op.dispatch.resolve() is op.implementation()


def test_a_default_implementation_covers_other_platforms(declare, on_platform):
    on_platform(XpuPlatform())
    op = declare(factories={"cuda": _Impl("cuda"), "default": _Impl("default")})
    assert op.implementation_key() == "default"
    assert op.implementation()(None, 1.0)[0] == "default"


def test_resetting_the_dispatches_resolves_again(declare, on_platform):
    on_platform(CudaPlatform())
    op = declare(factories={"cuda": _Impl("cuda"), "rocm": _Impl("rocm")})
    assert op.implementation()(None, 1.0)[0] == "cuda"
    on_platform(RocmPlatform())
    PlatformDispatch.reset_all()
    assert op.implementation()(None, 1.0)[0] == "rocm"
    on_platform(CudaPlatform())
    registry.reset_dispatches()
    assert op.implementation()(None, 1.0)[0] == "cuda"


# --- warm-up and describe -------------------------------------------------------


def _inputs(shape, dtype, device, generator=None):
    return torch.ones(shape["n"], dtype=dtype, device=device), 2.0


def test_warm_runs_each_shape(declare):
    seen = []

    def reference(x, scale):
        seen.append(x.numel())
        return x * scale

    op = declare(
        reference=reference,
        inputs=_inputs,
        warm_shapes=({"n": 2}, {"n": 300}),
        warm_dtypes=(torch.float32,),
    )
    assert op.warm(device="cpu") == [{"n": 2}, {"n": 300}]
    assert op.warm([{"n": 5}], device="cpu") == [{"n": 5}]
    assert seen == [2, 300, 5]
    assert declare().warm(device="cpu") == []


def test_warm_resolves_the_implementation_for_an_accelerator_device(declare, on_platform):
    on_platform(CudaPlatform())
    factory = _Impl("cuda")
    op = declare(
        factories={"cuda": factory},
        inputs=_inputs,
        warm_shapes=({"n": 2}, {"n": 300}),
        warm_dtypes=(torch.float32,),
    )
    op.warm(device="cpu")
    assert factory.calls == 0, "CPU tensors run the reference"
    # meta tensors stand in for the GPU: the op runs its fake on them
    assert op.warm(device="meta") == [{"n": 2}, {"n": 300}]
    assert factory.calls == 1

    # failing factory without warm_shapes still raises in warm()
    def broken():
        raise ImportError("no kernel")

    broken_op = declare(factories={"cuda": broken})
    with pytest.raises(RuntimeError, match="no kernel"):
        broken_op.warm(device="meta")

    # default device follows XpuPlatform instead of hardcoding cuda
    on_platform(XpuPlatform())
    seen_devices = []

    def xpu_inputs(shape, dtype, device, generator=None):
        seen_devices.append(device)
        return (torch.zeros(shape["n"], dtype=dtype, device="meta"), 2.0)

    xpu_op = declare(factories={"xpu": _Impl("xpu")}, inputs=xpu_inputs, warm_shapes=({"n": 2},))
    assert xpu_op.warm() == [{"n": 2}]
    assert seen_devices == [torch.device("xpu")]


def test_describe_lists_what_a_listing_shows(declare, on_platform):
    on_platform(RocmPlatform())
    op = declare(
        factories={"rocm": _Impl("rocm")},
        inputs=_inputs,
        warm_shapes=({"n": 2}, {"n": 300}),
        tolerance=Tolerance.accumulated(),
    )
    info = op.describe()
    assert info["op"] == op.qualname and info["impls"] == ["rocm"]
    assert info["warm_shapes"] == [{"n": 2}, {"n": 300}]
    assert info["tolerance"]["kind"] == "accumulated" and info["reference"].endswith("_scale")
    probed = op.describe(probe=True)
    assert (probed["platform"], probed["implementation"], probed["runs"]) == ("rocm", "rocm", "rocm")
    assert probed["unavailable_reason"] is None


# --- the declared ops --------------------------------------------------------------


def test_every_declared_schema_op_has_a_reference_fake_and_warm_shapes():
    ops = [op for op in registry.load_all(ignore_import_errors=True) if op.schema is not None]
    assert {"mstar::rms_norm", "mstar::fused_add_rms_norm"} <= {op.qualname for op in ops}
    for op in ops:
        assert op.inputs is not None and op.warm_shapes, op
        for shape in op.warm_shapes:
            for dtype in op.warm_dtypes:
                args = op.inputs(shape, dtype, torch.device("cpu"), None)
                outs, fakes = as_tensors(op.reference(*args)), as_tensors(op.fake(*args))
                assert [(t.shape, t.dtype) for t in fakes] == [(t.shape, t.dtype) for t in outs], (op, shape)


def _kernel_op_modules() -> set[str]:
    """Modules under mstar/ that construct a ``KernelOp``."""
    found = set()
    for path in (REPO / "mstar").rglob("*.py"):
        if path.parent == REPO / "mstar" / "kernels" and path.name == "registry.py":
            continue
        source = path.read_text()
        if "KernelOp" not in source:
            continue
        tree = ast.parse(source)
        if any(
            isinstance(node, ast.Call) and getattr(node.func, "id", None) == "KernelOp"
            for node in ast.walk(tree)
        ):
            found.add(".".join(path.relative_to(REPO).with_suffix("").parts))
    return found


def test_every_module_declaring_an_op_is_listed():
    """`python -m mstar.kernels` lists what `_OP_MODULES` names."""
    assert _kernel_op_modules() == set(registry._OP_MODULES.values())


def test_rms_norm_and_fused_add_rms_norm_declarations():
    rms = registry.get_op("rms_norm")
    assert set(rms.factory_keys) == {"cuda", "rocm", "xpu"}
    assert not rms.fallback_to_reference
    assert rms.tolerance == Tolerance.rounded_once()

    fused = registry.get_op("fused_add_rms_norm")
    assert set(fused.factory_keys) == {"cuda", "rocm", "xpu"}
    assert fused.factories["cuda"] is not fused.factories["rocm"]
    assert not hasattr(rms_norm_mod, "_fused_add_rmsnorm")


def test_rms_norm_is_one_node_under_dynamo():
    weight = torch.randn(64)

    def fn(x):
        return run_rms_norm(x * 2, weight, 1e-6) + 1

    graphs = []

    def capture(gm, _example_inputs):
        graphs.append(gm)
        return gm.forward

    x = torch.randn(5, 64)
    torch._dynamo.reset()
    compiled = torch.compile(fn, backend=capture, fullgraph=True)
    torch.testing.assert_close(compiled(x), fn(x))
    assert len(graphs) == 1
    assert any(n.target in (torch.ops.mstar.rms_norm, torch.ops.mstar.rms_norm.default) for n in graphs[0].graph.nodes)


def test_rms_norm_ops_pass_opcheck_and_aot_eager_compile():
    x = torch.randn(4, 16)
    r = torch.randn(4, 16)
    w = torch.randn(16)
    torch.library.opcheck(torch.ops.mstar.rms_norm, (x, w, 1e-6, None))
    torch.library.opcheck(torch.ops.mstar.fused_add_rms_norm, (x.clone(), r.clone(), w, 1e-6, False))

    wp = torch.nn.Parameter(w.clone())

    def stream(h, res):
        torch.ops.mstar.fused_add_rms_norm(h, res, wp, 1e-6, False)
        return torch.ops.mstar.rms_norm(h, wp, 1e-6, None), res

    torch._dynamo.reset()
    with torch.no_grad():
        want_h, want_r = stream(x.clone(), r.clone())
        compiled = torch.compile(stream, backend="aot_eager", fullgraph=True)
        got_h, got_r = compiled(x.clone(), r.clone())
    assert torch.equal(got_h, want_h) and torch.equal(got_r, want_r)


def test_cli_lists_ops_as_json():
    proc = subprocess.run(
        [sys.executable, "-m", "mstar.kernels", "--json"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    rows = json.loads(proc.stdout)
    names = {row["name"] for row in rows}
    assert {"rms_norm", "fused_add_rms_norm"} <= names
