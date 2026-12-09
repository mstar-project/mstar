"""``PlatformDispatch``, and the platform's inductor overrides at the engine's
compile sites. ``current_platform`` is pointed at a chosen ``Platform``, so no
accelerator is needed.
"""

import functools
import threading
import time
from types import SimpleNamespace

import pytest
import torch
import torch._inductor.config as inductor_config

from mstar import platforms
from mstar.engine.accelerator_graph_config import (
    AcceleratorGraphConfigType,
    PiecewiseCaptureShape,
    PiecewiseConfigType,
)
from mstar.engine.accelerator_graph_runner import (
    AcceleratorGraphRunner,
    PiecewiseAcceleratorGraphRunner,
)
from mstar.engine.engine import Engine
from mstar.platforms import CpuPlatform, CudaPlatform, Platform, RocmPlatform, XpuPlatform
from mstar.platforms.compile import with_inductor_overrides
from mstar.platforms.dispatch import PlatformDispatch
from mstar.testing_utils.engine import make_mgmt


@pytest.fixture
def on_platform(monkeypatch):
    """Make ``current_platform`` resolve to the given instance."""

    def use(platform: Platform) -> Platform:
        monkeypatch.setattr(platforms, "resolve_platform", lambda: platform)
        return platform

    return use


class _Counting:
    """A factory that counts how often it ran; its implementation returns ``tag``."""

    def __init__(self, tag: str):
        self.tag = tag
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return lambda *args, **kwargs: (self.tag, args, kwargs)


def _dispatch(**factories) -> PlatformDispatch:
    return PlatformDispatch("mstar::example", **factories)


# --- PlatformDispatch -------------------------------------------------------


@pytest.mark.parametrize(
    "platform", [CudaPlatform(), RocmPlatform(), XpuPlatform(), CpuPlatform()], ids=repr,
)
def test_each_platform_gets_its_own_implementation(on_platform, platform):
    on_platform(platform)
    factories = {name: _Counting(name) for name in ("cuda", "rocm", "xpu", "cpu")}
    dispatch = _dispatch(**factories)
    assert dispatch(1, key=2) == (platform.name, (1,), {"key": 2})
    assert {name: f.calls for name, f in factories.items()} == {
        name: int(name == platform.name) for name in factories
    }


def test_default_serves_a_platform_without_its_own(on_platform):
    on_platform(RocmPlatform())
    cuda, default = _Counting("cuda"), _Counting("default")
    assert _dispatch(cuda=cuda, default=default)()[0] == "default"
    assert cuda.calls == 0


def test_the_factory_runs_once(on_platform):
    on_platform(CudaPlatform())
    cuda = _Counting("cuda")
    dispatch = _dispatch(cuda=cuda)
    for _ in range(3):
        dispatch()
    assert cuda.calls == 1


def test_concurrent_first_calls_resolve_once(on_platform):
    on_platform(CudaPlatform())
    calls = 0

    def slow_factory():
        nonlocal calls
        calls += 1
        time.sleep(0.05)
        return lambda: "cuda"

    dispatch = _dispatch(cuda=slow_factory)
    start = threading.Barrier(8)
    results = []

    def call():
        start.wait()
        results.append(dispatch())

    threads = [threading.Thread(target=call) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results == ["cuda"] * 8
    assert calls == 1


def test_a_platform_with_no_implementation_is_named(on_platform):
    on_platform(RocmPlatform())
    dispatch = PlatformDispatch("mstar::rms_norm", cuda=_Counting("cuda"))
    with pytest.raises(NotImplementedError) as excinfo:
        dispatch()
    assert str(excinfo.value) == "mstar::rms_norm has no implementation for platform rocm"


def test_constructing_resolves_nothing(monkeypatch):
    def no_device():
        raise AssertionError("resolved the platform")

    monkeypatch.setattr(platforms, "resolve_platform", no_device)
    cuda = _Counting("cuda")
    dispatch = _dispatch(cuda=cuda)
    assert cuda.calls == 0
    with pytest.raises(AssertionError, match="resolved the platform"):
        dispatch()


def test_reset_resolves_again(on_platform):
    on_platform(CudaPlatform())
    cuda, rocm = _Counting("cuda"), _Counting("rocm")
    dispatch = _dispatch(cuda=cuda, rocm=rocm)
    assert dispatch()[0] == "cuda"
    on_platform(RocmPlatform())
    assert dispatch()[0] == "cuda", "the implementation is cached until reset"
    dispatch.reset()
    assert dispatch()[0] == "rocm"
    assert (cuda.calls, rocm.calls) == (1, 1)


# --- with_inductor_overrides ------------------------------------------------


class _SmallGemmsOnAten(RocmPlatform):
    """Overrides inductor for small token counts only, and records each query."""

    def __init__(self):
        self.queries: list[int | None] = []

    def inductor_overrides(self, num_tokens=None):
        self.queries.append(num_tokens)
        if num_tokens is not None and num_tokens <= 32:
            return {"max_autotune_gemm_backends": "ATEN"}
        return {}


def _read_gemm_backends(*args, **kwargs):
    return inductor_config.max_autotune_gemm_backends, args, kwargs


@pytest.mark.parametrize(
    ("platform", "num_tokens"),
    [(CudaPlatform(), 16), (CudaPlatform(), None), (RocmPlatform(), 64), (RocmPlatform(), None)],
    ids=repr,
)
def test_no_overrides_returns_the_callable_itself(on_platform, platform, num_tokens):
    on_platform(platform)
    assert with_inductor_overrides(_read_gemm_backends, num_tokens) is _read_gemm_backends


@pytest.mark.parametrize(
    ("num_tokens", "aten_only"), [(1, True), (32, True), (33, False), (1024, False), (None, False)],
)
def test_rocm_keeps_small_buckets_gemms_on_aten(num_tokens, aten_only):
    """Small buckets autotune GEMMs over hipBLASLt only. Bigger ones, and
    forwards compiled for any token count, keep inductor's defaults."""
    overrides = RocmPlatform().inductor_overrides(num_tokens)
    assert overrides == ({"max_autotune_gemm_backends": "ATEN"} if aten_only else {})


def test_cuda_keeps_inductors_defaults():
    assert all(CudaPlatform().inductor_overrides(n) == {} for n in (1, 16, 32, 64, 1024, None))


def test_rocm_num_xcds_from_arch_and_cu_count_and_caches_per_device(monkeypatch):
    for arch, cus, expected in (
        ("gfx942", 304, 8),  # MI300X / MI325X
        ("gfx942", 228, 6),  # MI300A
        ("gfx942", 80, 4),   # MI308X
        ("gfx942", 38, 1),   # CPX partition
        ("gfx950", 256, 8),  # MI350X / MI355X
        ("gfx90a", 104, 1),
    ):
        plat = RocmPlatform()
        calls = []

        def get_props(idx=None, a=arch, c=cus, calls=calls):
            calls.append(idx)
            return SimpleNamespace(gcnArchName=f"{a}:sramecc+:xnack-", multi_processor_count=c)

        monkeypatch.setattr(torch.cuda, "get_device_properties", get_props)
        assert plat.num_xcds(torch.device("cuda", 0)) == expected
        # Repeated queries for the same device index reuse the per-device cache
        calls_after_first = len(calls)
        assert plat.num_xcds(0) == expected
        assert plat.num_xcds("cuda:0") == expected
        assert len(calls) == calls_after_first
    assert RocmPlatform().num_xcds(torch.device("cpu")) == 1
    assert CudaPlatform().num_xcds(torch.device("cuda", 0)) == 1


def test_rocm_hipblaslt_stack_keys_on_hip_soname_multi_copy_guard_and_caches(monkeypatch, tmp_path):
    from mstar.platforms import interface as plat_iface

    orig_loaded_paths = plat_iface._loaded_hipblaslt_paths
    monkeypatch.setattr(torch.version, "hip", "7.2.53211")
    maps_one = tmp_path / "maps_one"
    maps_one.write_text(
        "7f0000-7f1000 r-xp 00000000 08:01 123 /opt/rocm-7.2.0/lib/libhipblaslt.so.1.0.70200\n"
        "7f1000-7f2000 r--p 00001000 08:01 123 /opt/rocm-7.2.0/lib/libhipblaslt.so.1.0.70200\n"
    )
    assert orig_loaded_paths(maps_one) == frozenset({
        "/opt/rocm-7.2.0/lib/libhipblaslt.so.1.0.70200",
    })

    # Multiple segments of one copy produce a cached stack key (single /proc/self/maps read)
    reads = []

    def read_one():
        reads.append(1)
        return orig_loaded_paths(maps_one)

    monkeypatch.setattr(plat_iface, "_loaded_hipblaslt_paths", read_one)
    plat1 = RocmPlatform()
    s1 = plat1.hipblaslt_stack()
    assert s1 == "hip-7.2.53211-libhipblaslt.so.1.0.70200"
    assert "triton" not in s1
    assert plat1.hipblaslt_stack() == s1
    assert len(reads) == 1

    # Host hipBLASLt upgrade changes the stack key even when torch.version.hip stays the same
    monkeypatch.setattr(
        plat_iface, "_loaded_hipblaslt_paths",
        lambda: frozenset({"/opt/rocm-7.3.0/lib/libhipblaslt.so.1.1.70300"}),
    )
    assert RocmPlatform().hipblaslt_stack() == "hip-7.2.53211-libhipblaslt.so.1.1.70300" != s1

    # Two distinct libhipblaslt copies mapped -> returns None safely (skips tuned indices)
    maps_two = tmp_path / "maps_two"
    maps_two.write_text(
        "7f0000-7f1000 r-xp 00000000 08:01 123 /venv/lib/python3.12/site-packages/torch/lib/libhipblaslt.so\n"
        "7f2000-7f3000 r-xp 00000000 08:01 456 /opt/rocm-7.2.0/lib/libhipblaslt.so.1.0.70200\n"
    )
    two_reads = []

    def read_two():
        two_reads.append(1)
        return orig_loaded_paths(maps_two)

    monkeypatch.setattr(plat_iface, "_loaded_hipblaslt_paths", read_two)
    plat_two = RocmPlatform()
    assert plat_two.hipblaslt_stack() is None
    assert plat_two.hipblaslt_stack() is None
    assert len(two_reads) == 1

    # Off Linux / unmapped libhipblaslt falls back cleanly to hip-<version>
    monkeypatch.setattr(plat_iface, "_loaded_hipblaslt_paths", lambda: None)
    assert RocmPlatform().hipblaslt_stack() == "hip-7.2.53211"
    monkeypatch.setattr(torch.version, "hip", None)
    assert RocmPlatform().hipblaslt_stack() is None
    assert CudaPlatform().hipblaslt_stack() is None


def test_overrides_hold_inside_the_call_only(on_platform):
    platform = on_platform(_SmallGemmsOnAten())
    before = inductor_config.max_autotune_gemm_backends
    assert before != "ATEN"

    wrapped = with_inductor_overrides(_read_gemm_backends, 16)
    assert wrapped is not _read_gemm_backends
    assert wrapped(1, key=2) == ("ATEN", (1,), {"key": 2})
    assert inductor_config.max_autotune_gemm_backends == before
    assert with_inductor_overrides(_read_gemm_backends, 64) is _read_gemm_backends
    assert platform.queries == [16, 64]


def test_overrides_are_undone_when_the_call_raises(on_platform):
    on_platform(_SmallGemmsOnAten())
    before = inductor_config.max_autotune_gemm_backends

    def fails():
        assert inductor_config.max_autotune_gemm_backends == "ATEN"
        raise RuntimeError("compile failed")

    with pytest.raises(RuntimeError, match="compile failed"):
        with_inductor_overrides(fails, 8)()
    assert inductor_config.max_autotune_gemm_backends == before


# --- the engine's compile sites ---------------------------------------------


class _EverythingOnAten(_SmallGemmsOnAten):
    def inductor_overrides(self, num_tokens=None):
        self.queries.append(num_tokens)
        return {"max_autotune_gemm_backends": "ATEN"}


class _Submodule:
    def forward(self, *args, **kwargs):
        return _read_gemm_backends(*args, **kwargs)

    def forward_batched(self, *args, **kwargs):
        return _read_gemm_backends(*args, **kwargs)


@pytest.fixture
def fake_compile(monkeypatch):
    """Swap ``torch.compile`` for one that returns a new eager callable, so a
    call sees the inductor config it ran under. Gives the list of compiled fns."""
    compiled = []

    def compile_(fn, **kwargs):
        compiled.append(fn)
        return functools.partial(fn)

    monkeypatch.setattr(torch, "compile", compile_)
    return compiled


class _GraphRunner:
    _forward_for = AcceleratorGraphRunner._forward_for
    recompile_limit = None

    def __init__(self):
        self._submodule = _Submodule()
        self._compiled_forwards = {}


def _bucket(num_tokens: int, bs: int | None = None, *, packed: bool = False):
    cfg_type = (
        AcceleratorGraphConfigType.FLASH_INFER_PACKED
        if packed
        else AcceleratorGraphConfigType.BASIC_BATCHED
    )
    return SimpleNamespace(
        config=SimpleNamespace(
            compile=True,
            compile_mode=None,
            inductor_options=None,
            capture_forward_method="forward_batched",
            get_config_type=lambda t=cfg_type: t,
        ),
        config_idx=0,
        num_tokens=num_tokens,
        bs=num_tokens if bs is None else bs,
    )


def test_a_capture_without_overrides_gets_the_compiled_forward(on_platform, fake_compile):
    on_platform(CudaPlatform())
    runner = _GraphRunner()
    first = runner._forward_for(_bucket(64))
    assert first is runner._compiled_forwards[0]
    assert runner._forward_for(_bucket(8)) is first
    assert len(fake_compile) == 1


def test_each_capture_runs_under_its_buckets_overrides(on_platform, fake_compile, monkeypatch):
    from mstar.kernels import rocm_gemm

    platform = on_platform(_SmallGemmsOnAten())
    pass_queries: list[tuple[int | None, int | None, bool]] = []
    monkeypatch.setattr(
        rocm_gemm,
        "inductor_pass_overrides",
        lambda num_tokens=None, rows=None, *, is_packed=False: (
            pass_queries.append((num_tokens, rows, is_packed)) or {}
        ),
    )
    runner = _GraphRunner()
    large = runner._forward_for(_bucket(64, bs=64))
    small = runner._forward_for(_bucket(16, bs=16))
    packed_singleton = runner._forward_for(_bucket(1, bs=1, packed=True))
    assert large is runner._compiled_forwards[0]
    assert small()[0] == "ATEN"
    assert packed_singleton()[0] == "ATEN"
    assert platform.queries == [64, 16, 1]
    assert pass_queries == [(64, 64, False), (16, 16, False), (1, 1, True)]
    assert len(fake_compile) == 1, "buckets share one compiled forward"


def test_piecewise_runner_passes_rows_and_packed_flag_to_inductor_overrides(
    on_platform, fake_compile, monkeypatch,
):
    from mstar.kernels import rocm_gemm

    on_platform(_SmallGemmsOnAten())
    pass_queries: list[tuple[int | None, int | None, bool]] = []
    monkeypatch.setattr(
        rocm_gemm,
        "inductor_pass_overrides",
        lambda num_tokens=None, rows=None, *, is_packed=False: (
            pass_queries.append((num_tokens, rows, is_packed)) or {}
        ),
    )

    class _PiecewiseStub:
        _warmed = PiecewiseAcceleratorGraphRunner._warmed

        def __init__(self, cfg_type: PiecewiseConfigType):
            self._dummy_rows = SimpleNamespace(ensure=lambda key, n: list(range(n)), reset=lambda rids: None)
            self._dummy_key = lambda shape, slot: (shape.bs, shape.total_tokens, slot)
            self._config = SimpleNamespace(
                compile=True,
                compile_mode=None,
                capture_fn=lambda call: call,
                make_static_inputs=lambda shape: {},
                get_config_type=lambda: cfg_type,
            )
            self._declare = lambda *a, **k: None
            self._bucket = lambda shape: (shape.bs, shape.total_tokens)
            self._call_inputs = lambda static_inputs, dummy_rids, step: static_inputs
            self._plan = lambda step, shape: None
            self._graph_backend = SimpleNamespace(synchronize=lambda: None)
            self._normalize_output = lambda out: out
            self._device = torch.device("cpu")
            self._autocast_dtype = None

    with _PiecewiseStub(PiecewiseConfigType.BATCHED)._warmed(
        PiecewiseCaptureShape(bs=64, seq_lens=[1] * 64, total_tokens=64), slot=0, forwards=0,
    ):
        pass
    with _PiecewiseStub(PiecewiseConfigType.PACKED)._warmed(
        PiecewiseCaptureShape(bs=1, seq_lens=[1], total_tokens=1), slot=0, forwards=0,
    ):
        pass
    assert pass_queries == [(64, 64, False), (1, 1, True)]


@pytest.mark.parametrize("overrides", [False, True])
def test_compiled_submodule_forwards_take_overrides_for_any_token_count(
    monkeypatch, on_platform, fake_compile, overrides,
):
    platform = on_platform(_EverythingOnAten() if overrides else CudaPlatform())
    engine = Engine(graph_runtime=None, device_capability=SimpleNamespace(is_available=True))
    engine._submodules = {
        "node": make_mgmt(submodule=_Submodule(), forward=None, forward_batched=None),
    }
    engine._item_encoders = set()
    engine._compile_submodules()
    mgmt = engine._submodules["node"]
    expected = "ATEN" if overrides else inductor_config.max_autotune_gemm_backends
    assert mgmt.forward()[0] == expected
    assert mgmt.forward_batched()[0] == expected
    assert len(fake_compile) == 2
    if overrides:
        assert platform.queries == [None, None]
    else:
        assert isinstance(mgmt.forward, functools.partial)
