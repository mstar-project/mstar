"""``mstar.platforms``: which hardware the process runs on."""

import copy
import ctypes
import multiprocessing
import os
import pickle
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mstar import platforms
from mstar.platforms import CpuPlatform, CudaPlatform, RocmPlatform, XpuPlatform, current_platform, interface


@pytest.fixture
def resolve(monkeypatch):
    """Resolve afresh for a given torch build and visible devices."""

    def run(*, cuda: bool, hip: str | None = None, xpu: bool = False):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
        monkeypatch.setattr(torch.version, "hip", hip)
        monkeypatch.setattr(torch, "xpu", SimpleNamespace(is_available=lambda: xpu))
        platforms.resolve_platform.cache_clear()
        return platforms.resolve_platform()

    yield run
    platforms.resolve_platform.cache_clear()


def test_a_rocm_build_is_rocm_though_torch_calls_it_cuda(resolve):
    platform = resolve(cuda=True, hip="7.0")
    assert platform.is_rocm() and not platform.is_cuda()


def test_a_cuda_build_is_cuda(resolve):
    platform = resolve(cuda=True)
    assert platform.is_cuda() and not platform.is_rocm()


def test_xpu_and_cpu(resolve):
    assert resolve(cuda=False, xpu=True).is_xpu()
    assert resolve(cuda=False).is_cpu()


def test_current_platform_follows_resolution(resolve):
    resolve(cuda=False)
    assert current_platform.is_cpu()
    assert repr(current_platform) == "CpuPlatform()"


def test_resolving_caches_the_platform():
    platforms.resolve_platform()
    assert platforms.resolve_platform.cache_info().currsize == 1


def test_the_next_test_starts_with_no_platform_cached():
    # test/modular/conftest.py clears the cache around every test
    assert platforms.resolve_platform.cache_info().currsize == 0


def test_current_platform_pickles_and_copies_as_itself(resolve):
    resolve(cuda=False)
    assert pickle.loads(pickle.dumps(current_platform)) is current_platform
    assert copy.copy(current_platform) is current_platform
    assert copy.deepcopy(current_platform) is current_platform


def test_an_mi300x_is_not_a_hopper(monkeypatch):
    """ROCm reports the GFX version where CUDA reports compute capability."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 4))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device=None: SimpleNamespace(gcnArchName="gfx942:sramecc+:xnack-"),
    )
    platform = RocmPlatform()
    assert platform.arch() == "gfx942"
    assert platform.cuda_capability() is None
    assert not platform.has_cuda_capability(9)


@pytest.mark.parametrize(
    ("capability", "arch", "hopper"),
    [((8, 0), "sm_80", False), ((9, 0), "sm_90", True), ((12, 0), "sm_120", True)],
)
def test_cuda_arch_and_capability(monkeypatch, capability, arch, hopper):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    platform = CudaPlatform()
    assert platform.arch() == arch
    assert platform.has_cuda_capability(9) is hopper
    assert platform.has_cuda_capability(*capability)


def test_cuda_cpu_device_has_no_capability(monkeypatch):
    """A CPU device on a GPU host (a resource built with CPU stand-ins) asks no GPU."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))
    platform = CudaPlatform()
    assert platform.cuda_capability(torch.device("cpu")) is None
    assert platform.arch(torch.device("cpu")) is None
    assert not platform.has_cuda_capability(9, device=torch.device("cpu"))


def test_a_loaded_library_is_found_by_its_mapping(tmp_path):
    """The file this process mapped, so never another copy on the library path: the prefix is no
    file's whole name, as ``libamdhip64.so`` isn't (``libamdhip64.so.7``)."""
    maps = tmp_path / "maps"
    maps.write_text(
        "7f00-7f01 r-xp 0 08:01 1 /opt/torch/lib/libamdhip64.so.7\n"
        "7f02-7f03 r-xp 0 08:01 2 /lib/libc.so.6\n",
    )
    assert interface.loaded_rocm_library("libamdhip64.so", maps) == Path("/opt/torch/lib/libamdhip64.so.7")
    assert interface.loaded_rocm_library("libnot-a-mapped-library", maps) is None
    if Path("/proc/self/maps").exists():
        lib = interface.loaded_rocm_library("libc10")
        assert lib is not None and lib.is_file() and lib.name.startswith("libc10")
        assert lib.parent.resolve() == (Path(torch.__file__).parent / "lib").resolve()
        assert interface.loaded_rocm_library("libnot-a-mapped-library") is None


@pytest.fixture
def hip(monkeypatch):
    """A HIP runtime that knows device 1 at PCI function 1, mapped at ``/opt/torch/lib``; ``hip.opened``
    lists the ``(path, mode)`` pairs it was opened with."""
    def get_bus_id(buffer, size, device):
        if device != 1:
            return 101  # hipErrorInvalidDevice
        if size > 0:
            buffer.value = hip.address[:size - 1]
        return 0

    hip = SimpleNamespace(opened=[], address=b"0000:83:00.1", hipDeviceGetPCIBusId=get_bus_id)

    def cdll(path, mode=0):
        hip.opened.append((path, mode))
        return hip

    monkeypatch.setattr(torch.cuda, "init", lambda: pytest.fail("PCI lookup initialized torch.cuda"))
    monkeypatch.setattr(
        interface, "loaded_rocm_library",
        lambda prefix: interface.Path("/opt/torch/lib/libamdhip64.so.7") if prefix == "libamdhip64.so" else None,
    )
    monkeypatch.setattr(interface.ctypes, "CDLL", cdll)
    return hip


def test_a_rocm_gpus_pci_address_comes_from_hip_with_its_function(hip, monkeypatch):
    """torch's properties carry no function, so a GPU at function 1 would read as function 0's
    device. HIP is asked through the runtime torch loaded."""
    platform = RocmPlatform()
    hip.address = b"FFFFFFFF:83:00.1"
    assert platform.pci_address(1) == "ffffffff:83:00.1"
    assert hip.hipDeviceGetPCIBusId.argtypes == [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    assert hip.hipDeviceGetPCIBusId.restype is ctypes.c_int
    assert hip.opened == [("/opt/torch/lib/libamdhip64.so.7", os.RTLD_NOLOAD | os.RTLD_LAZY)]
    assert platform.pci_address(0) is None  # HIP doesn't know the device
    monkeypatch.setattr(interface, "loaded_rocm_library", lambda prefix: None)
    assert platform.pci_address(1) is None  # no HIP runtime mapped


@pytest.mark.parametrize(("pci_id", "expected"), [
    ("0x74b9", "AMD Instinct MI325X VF"),  # the DigitalOcean MI325X: a VF libdrm 2.4.12x can't name
    ("0x74a5", "AMD Instinct MI325X"),
    ("0x74b5", "AMD Instinct MI300X VF"),
    ("0x74a1", "AMD Instinct MI300X"),
    # an id M* isn't tuned on, or one sysfs doesn't give, keeps libdrm's name
    ("0x1234", interface.AMD_UNNAMED),
    (None, interface.AMD_UNNAMED),
])
def test_an_amd_gpu_libdrm_cant_name_is_named_by_its_pci_id(hip, monkeypatch, tmp_path, pci_id, expected):
    """Read from sysfs at the address HIP gives, function included."""
    monkeypatch.setattr(interface, "_PCI_DEVICES", tmp_path)
    if pci_id is not None:
        (tmp_path / "0000:83:00.1").mkdir()
        (tmp_path / "0000:83:00.1" / "device").write_text(pci_id + "\n")
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: interface.AMD_UNNAMED)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert RocmPlatform().device_name(1) == expected
    assert RocmPlatform().device_name() == expected
    assert RocmPlatform().device_name(0) == interface.AMD_UNNAMED  # no address: HIP doesn't say


def test_a_gpu_libdrm_names_keeps_its_name(monkeypatch):
    def no_address(self, index):
        raise AssertionError("asked for the PCI address of a GPU libdrm named")

    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: "AMD Instinct MI300X")
    monkeypatch.setattr(RocmPlatform, "pci_address", no_address)
    assert RocmPlatform().device_name(0) == "AMD Instinct MI300X"
    # newer amdgpu.ids files spell "MI325X" as "Mi325X"
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: "AMD Instinct Mi325X VF")
    assert RocmPlatform().device_name(0) == "AMD Instinct MI325X VF"
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: "NVIDIA H200")
    assert CudaPlatform().device_name(0) == "NVIDIA H200"
    assert CpuPlatform().device_name() is None


@pytest.mark.parametrize(
    ("hip", "cuda", "xpu", "expected"),
    [
        ("7.0", None, None, RocmPlatform),
        (None, "12.8", None, CudaPlatform),
        (None, None, "20250101", XpuPlatform),
        (None, None, None, CpuPlatform),
    ],
)
def test_env_defaults_come_from_the_build_without_a_device_call(
    monkeypatch, hip, cuda, xpu, expected,
):
    """Resolving ``current_platform`` would initialize the runtime, which reads
    its environment at init."""

    def device_call():
        raise AssertionError("a device call before the environment was set")

    monkeypatch.setattr(torch.cuda, "is_available", device_call)
    monkeypatch.setattr(platforms, "resolve_platform", device_call)
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.version, "cuda", cuda)
    monkeypatch.setattr(torch.version, "xpu", xpu, raising=False)
    monkeypatch.setattr(
        expected, "process_env_defaults", lambda self: {"PLATFORM_ENV_TEST": type(self).__name__},
    )
    # set then deleted, so teardown removes what the call sets
    monkeypatch.setenv("PLATFORM_ENV_TEST", "")
    monkeypatch.delenv("PLATFORM_ENV_TEST")

    platforms.apply_process_env_defaults()
    assert os.environ["PLATFORM_ENV_TEST"] == expected.__name__


def test_env_defaults_keep_a_value_already_set(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "7.0")
    monkeypatch.setattr(
        RocmPlatform,
        "process_env_defaults",
        lambda self: {"PLATFORM_ENV_TEST_UNSET": "default", "PLATFORM_ENV_TEST_SET": "default"},
    )
    monkeypatch.setenv("PLATFORM_ENV_TEST_UNSET", "")
    monkeypatch.delenv("PLATFORM_ENV_TEST_UNSET")
    monkeypatch.setenv("PLATFORM_ENV_TEST_SET", "user")

    platforms.apply_process_env_defaults()
    assert os.environ["PLATFORM_ENV_TEST_UNSET"] == "default"
    assert os.environ["PLATFORM_ENV_TEST_SET"] == "user"


def test_a_callable_env_default_adds_to_the_value_already_set(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "7.0")
    monkeypatch.setattr(
        RocmPlatform, "process_env_defaults",
        lambda self: {"PLATFORM_ENV_TEST_SET": lambda current: f"{current}-default"},
    )
    monkeypatch.setenv("PLATFORM_ENV_TEST_SET", "user")

    platforms.apply_process_env_defaults()
    assert os.environ["PLATFORM_ENV_TEST_SET"] == "user-default"


def test_a_worker_sets_its_env_defaults_before_anything_else(monkeypatch):
    from mstar.conductor import conductor

    class AppliedError(Exception):
        """Raised by the stand-in, so nothing after it runs."""

    def apply():
        raise AppliedError

    monkeypatch.setattr(conductor, "apply_process_env_defaults", apply)
    with pytest.raises(AppliedError):
        conductor._worker_process_target(*[None] * 12)


@pytest.fixture
def rocm_env_default(monkeypatch):
    """A ROCm build whose platform defaults PLATFORM_ENV_TEST, which is unset."""
    monkeypatch.setattr(torch.version, "hip", "7.0")
    monkeypatch.setattr(RocmPlatform, "process_env_defaults", lambda self: {"PLATFORM_ENV_TEST": "default"})
    # set then deleted, so teardown removes what the test sets
    monkeypatch.setenv("PLATFORM_ENV_TEST", "")
    monkeypatch.delenv("PLATFORM_ENV_TEST")
    return "PLATFORM_ENV_TEST"


def test_a_spawned_child_inherits_the_env_defaults(rocm_env_default):
    platforms.apply_process_env_defaults()
    check = f"import os, sys; sys.exit(0 if os.environ.get({rocm_env_default!r}) == 'default' else 3)"
    child = multiprocessing.get_context("spawn").Process(target=exec, args=(check,))
    child.start()
    child.join(timeout=120)
    assert child.exitcode == 0


def test_the_conductor_sets_env_defaults_before_spawning_workers(monkeypatch, rocm_env_default):
    """A spawned worker imports the model's modules while unpickling, before
    its target runs, so the defaults have to be in the parent's environment."""
    from mstar.conductor import conductor

    seen = []

    class Process:
        def __init__(self, **kwargs):
            seen.append(os.environ.get(rocm_env_default))

        def start(self):
            seen.append(os.environ.get(rocm_env_default))

    monkeypatch.setattr(conductor, "mp", SimpleNamespace(get_context=lambda method: SimpleNamespace(Process=Process)))
    monkeypatch.setattr(conductor, "atexit", SimpleNamespace(register=lambda fn: None))
    workers = ["w0", "w1"]
    spawner = SimpleNamespace(
        _sorted_ranks=[0, 1], worker_ids=workers, _worker_processes=[],
        _per_worker_graphs=dict.fromkeys(workers), per_worker_sharding_config=dict.fromkeys(workers),
        parallel_config=SimpleNamespace(per_worker_config=dict.fromkeys(workers)),
        model_config={}, _all_worker_graph_ids_to_graph_walks={}, _all_worker_graph_ids_to_nodes={},
        _all_worker_graph_ids_to_dyn_loops={}, _all_worker_graph_ids_to_instances={},
        hostname="host", socket_path_prefix="/tmp/x",
        _dist_init_method="", model=None, enable_nvtx=False, enable_prof=False, device_type="cuda",
        _worker_devices=["cuda:0", "cuda:1"], log_level="INFO", tensor_comm_protocol=None, tcp_transfer_device="",
        _status_interval_s=None,
        _colocate_workers=False, _colocation=None, _declaration_digests={}, _quant_digests={},
        shutdown=None,
    )
    conductor.Conductor._launch_workers(spawner)
    assert seen == ["default"] * 4
    assert len(spawner._worker_processes) == 2


def _fake_runtime(api: str, register_rc: int = 0, unregister_rc: int = 0):
    """libcudart / libamdhip64 as far as ``HostRegistrar`` uses it: the three
    functions, returning scripted codes and recording each call."""
    calls = []

    def register(ptr, nbytes, flags):
        calls.append(("register", ptr, nbytes, flags))
        return register_rc

    def unregister(ptr):
        calls.append(("unregister", ptr))
        return unregister_rc

    def get_last_error():
        calls.append(("get_last_error",))
        return 0

    lib = SimpleNamespace(**{
        f"{api}HostRegister": register,
        f"{api}HostUnregister": unregister,
        f"{api}GetLastError": get_last_error,
    })
    return lib, calls


@pytest.mark.parametrize("platform", [CpuPlatform(), XpuPlatform()])
def test_only_gpu_platforms_page_lock_host_memory(platform):
    assert not platform.host_register(1 << 20, 4096)
    assert not platform.host_unregister(1 << 20)


@pytest.mark.parametrize("api", ["cuda", "hip"])
@pytest.mark.parametrize(
    ("rc", "registered", "error_read"),
    [(0, True, False), (712, True, True), (1, False, True)],
)
def test_host_register_accepts_a_range_already_registered(api, rc, registered, error_read):
    """712 is the already-registered code of both runtimes. Any nonzero code
    is read back, or the thread's next kernel launch would raise it."""
    from mstar.platforms.host_memory import HostRegistrar

    lib, calls = _fake_runtime(api, register_rc=rc)
    registrar = HostRegistrar(api, lambda: lib)
    assert registrar.register(0x1000, 4096) is registered
    assert calls[0] == ("register", 0x1000, 4096, 0)
    assert (("get_last_error",) in calls) is error_read


def test_host_unregister_of_a_range_never_registered_fails_and_clears_the_error():
    from mstar.platforms.host_memory import HostRegistrar

    lib, calls = _fake_runtime("hip", unregister_rc=713)
    assert not HostRegistrar("hip", lambda: lib).unregister(0x1000)
    assert calls == [("unregister", 0x1000), ("get_last_error",)]


def test_a_runtime_that_cannot_load_is_reported_once(caplog):
    from mstar.platforms.host_memory import HostRegistrar

    loads = []

    def load():
        loads.append(1)
        raise OSError("not here")

    registrar = HostRegistrar("hip", load)
    with caplog.at_level("WARNING", logger="mstar.platforms.host_memory"):
        assert not registrar.register(0x1000, 4096)
        assert not registrar.register(0x2000, 4096)
        assert not registrar.unregister(0x1000)
    assert len(loads) == 1
    assert [r.getMessage() for r in caplog.records if "cannot load" in r.getMessage()] == [
        "cannot load the hip runtime to page-lock host memory (not here); copies through such memory stay pageable"
    ]


def test_rocm_binds_only_the_hip_runtime_torch_already_loaded(monkeypatch):
    """Loading a second HIP runtime (the system ROCm's) would register memory
    with a runtime torch's copies never consult."""
    from mstar.platforms import host_memory

    opened = []

    def cdll(name, mode=0):
        opened.append((name, mode))
        return SimpleNamespace(path=name)

    monkeypatch.setattr(torch.version, "hip", "7.2.53211")
    monkeypatch.setattr(interface, "loaded_rocm_library", lambda prefix: None)
    with pytest.raises(OSError, match="is mapped in this process"):
        host_memory._load_amdhip()

    monkeypatch.setattr(
        interface, "loaded_rocm_library",
        lambda prefix: Path("/opt/torch/lib/libamdhip64.so.7") if prefix == "libamdhip64.so" else None,
    )
    monkeypatch.setattr(interface.ctypes, "CDLL", cdll)
    lib = host_memory._load_amdhip()
    assert lib.path == "/opt/torch/lib/libamdhip64.so.7"
    assert opened == [("/opt/torch/lib/libamdhip64.so.7", os.RTLD_NOLOAD | os.RTLD_LAZY)]


@pytest.mark.parametrize(("platform", "registrar"), [(RocmPlatform(), "HIP_HOST"), (CudaPlatform(), "CUDA_HOST")])
def test_each_gpu_platform_registers_through_its_own_runtime(monkeypatch, platform, registrar):
    from mstar.platforms import host_memory

    api = "hip" if registrar == "HIP_HOST" else "cuda"
    lib, calls = _fake_runtime(api)
    monkeypatch.setattr(host_memory, registrar, host_memory.HostRegistrar(api, lambda: lib))
    assert platform.host_register(0x1000, 8192)
    assert platform.host_unregister(0x1000)
    assert calls == [("register", 0x1000, 8192, 0), ("unregister", 0x1000)]
def test_only_rocm_builds_inductors_compile_pool_without_its_quiesce():
    assert RocmPlatform().compile_pool_overrides() == {"quiesce_async_compile_pool": False}
    for platform in (CudaPlatform(), XpuPlatform(), CpuPlatform()):
        assert platform.compile_pool_overrides() == {}


def test_the_compile_pool_keeps_its_settings_out_of_the_cache_key():
    # a real sidecar, in a process of its own since torch keeps the first pool it builds
    code = """
import torch._inductor.config as config
from torch._inductor.async_compile import AsyncCompile
from mstar.platforms import RocmPlatform, compile as platform_compile

key = config.save_config_portable()
platform_compile.current_platform = RocmPlatform()
platform_compile.start_compile_pool()
pool = AsyncCompile.process_pool()
assert pool.timer is None, "the pool would still quiesce"
assert config.save_config_portable() == key, "a graph's cache key moved"
pool.shutdown()
"""
    subprocess.run([sys.executable, "-c", code], env={**os.environ, "TORCHINDUCTOR_COMPILE_THREADS": "2"}, check=True)


@pytest.mark.parametrize(
    ("platform", "available", "built"),
    [("RocmPlatform", True, True), ("RocmPlatform", False, False), ("CudaPlatform", True, False)],
)
def test_a_worker_builds_the_compile_pool_before_it_touches_the_model(platform, available, built):
    # a model can compile at load, and the first compile builds the pool under inductor's defaults
    code = f"""
from types import SimpleNamespace

import torch
from torch._inductor.async_compile import AsyncCompile

from mstar import platforms
from mstar.platforms import compile as platform_compile
from mstar.worker.engine_manager import EngineManager


class ModelTouched(Exception):
    pass


class Model:
    def __getattr__(self, name):
        raise ModelTouched


platform_compile.current_platform = platforms.{platform}()
try:
    EngineManager.build(
        node_names={{"node"}}, device=torch.device("cpu"), model_config={{}}, parallel_groups=None,
        transfer_engine_info=None, model=Model(), graph_runtime=None,
        device_capability=SimpleNamespace(is_available={available}),
        conductor_digests={{}},
    )
except ModelTouched:
    pass
assert AsyncCompile.process_pool.cache_info().currsize == {int(built)}
if {built}:
    pool = AsyncCompile.process_pool()
    assert pool.timer is None, "the pool would still quiesce"
    pool.shutdown()
"""
    subprocess.run([sys.executable, "-c", code], env={**os.environ, "TORCHINDUCTOR_COMPILE_THREADS": "2"}, check=True)


# MIOpen split-K conv determinism + StaticTritonLauncher workaround on ROCm
ROCM_ZERO_DEFAULTS = (
    "MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_ASM_FWD_GTC_XDLOPS_NHWC",
    "MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_ASM_BWD_GTC_XDLOPS_NHWC",
    "TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER",
)


@pytest.mark.parametrize("var", ROCM_ZERO_DEFAULTS)
def test_only_rocm_sets_its_miopen_and_static_launcher_defaults(var):
    assert RocmPlatform().process_env_defaults()[var] == "0"
    for platform in (CudaPlatform(), XpuPlatform(), CpuPlatform()):
        assert var not in platform.process_env_defaults()


@pytest.mark.parametrize("var", ROCM_ZERO_DEFAULTS)
@pytest.mark.parametrize(("exported", "expected"), [(None, "0"), ("1", "1")])
def test_rocm_env_defaults_keep_exported_values(monkeypatch, var, exported, expected):
    monkeypatch.setattr(torch.version, "hip", "7.0")
    # set first, so teardown restores the variable whatever the call does
    for name in ROCM_ZERO_DEFAULTS:
        monkeypatch.setenv(name, "")
    if exported is None:
        monkeypatch.delenv(var)
    else:
        monkeypatch.setenv(var, exported)
    platforms.apply_process_env_defaults()
    assert os.environ[var] == expected


# --- device selection (mstar serve --gpus) ----------------------------------


@pytest.fixture
def device_env(monkeypatch):
    """Starts with no device variables set. Teardown restores what the test sets."""
    for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)
    return monkeypatch


@pytest.mark.parametrize(
    ("hip", "cuda", "xpu", "expected"),
    [
        (None, "12.8", None, {"CUDA_VISIBLE_DEVICES": "0,1"}),
        (None, None, "20250101", {"CUDA_VISIBLE_DEVICES": "0,1"}),
        ("7.0", None, None, {"CUDA_VISIBLE_DEVICES": "0,1", "HIP_VISIBLE_DEVICES": "0,1"}),
    ],
)
def test_gpus_select_devices_without_a_device_call(device_env, hip, cuda, xpu, expected):
    """ROCm sets both variables since HIP reads HIP_VISIBLE_DEVICES first.
    Other builds set only CUDA_VISIBLE_DEVICES, as before."""

    def device_call():
        raise AssertionError("a device call before the devices were selected")

    device_env.setattr(torch.cuda, "is_available", device_call)
    device_env.setattr(platforms, "resolve_platform", device_call)
    device_env.setattr(torch.version, "hip", hip)
    device_env.setattr(torch.version, "cuda", cuda)
    device_env.setattr(torch.version, "xpu", xpu, raising=False)

    platforms.apply_visible_devices("0,1")
    selected = {
        key: os.environ[key]
        for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")
        if key in os.environ
    }
    assert selected == expected


def test_gpus_replace_a_leftover_hip_selection_on_rocm(device_env):
    device_env.setattr(torch.version, "hip", "7.0")
    device_env.setenv("HIP_VISIBLE_DEVICES", "3")
    platforms.apply_visible_devices("0")
    assert os.environ["HIP_VISIBLE_DEVICES"] == os.environ["CUDA_VISIBLE_DEVICES"] == "0"


@pytest.mark.parametrize(
    ("hip_env", "cuda_env"),
    [
        (None, None),
        ("1", None),
        (None, "1"),
        ("0,1", "0,1"),
        ("0,1", "0, 1"),
        (" 0 , 1 ", "0,1"),
        ("", "  "),
    ],
)
def test_without_gpus_a_consistent_environment_stands(device_env, hip_env, cuda_env):
    device_env.setattr(torch.version, "hip", "7.0")
    if hip_env is not None:
        device_env.setenv("HIP_VISIBLE_DEVICES", hip_env)
    if cuda_env is not None:
        device_env.setenv("CUDA_VISIBLE_DEVICES", cuda_env)
    platforms.apply_visible_devices(None)
    assert os.environ.get("HIP_VISIBLE_DEVICES") == hip_env
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == cuda_env


@pytest.mark.parametrize(
    ("hip_env", "cuda_env"),
    [("1", "0"), ("0,1", "1,0"), ("0, 1", "0"), ("", "0")],
)
def test_without_gpus_conflicting_selections_fail_on_rocm(device_env, hip_env, cuda_env):
    device_env.setattr(torch.version, "hip", "7.0")
    device_env.setenv("HIP_VISIBLE_DEVICES", hip_env)
    device_env.setenv("CUDA_VISIBLE_DEVICES", cuda_env)
    with pytest.raises(ValueError, match=f"HIP_VISIBLE_DEVICES={hip_env!r}"):
        platforms.apply_visible_devices(None)


def test_the_conductor_rejects_mismatched_visible_devices_on_rocm(device_env):
    """Launchers without --gpus (mstar-serve, Dynamo worker) still check via the conductor."""
    from mstar.conductor import conductor

    device_env.setattr(torch.version, "hip", "7.0")
    device_env.setenv("HIP_VISIBLE_DEVICES", "1")
    device_env.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(ValueError, match="HIP_VISIBLE_DEVICES='1'"):
        conductor.Conductor._launch_workers(SimpleNamespace())


def test_without_gpus_cuda_ignores_hip_selection(device_env):
    device_env.setattr(torch.version, "hip", None)
    device_env.setattr(torch.version, "cuda", "12.8")
    device_env.setenv("HIP_VISIBLE_DEVICES", "1")
    device_env.setenv("CUDA_VISIBLE_DEVICES", "0")
    platforms.apply_visible_devices(None)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"


def test_serve_selects_gpus_through_the_platform(device_env):
    from mstar.cli import main as cli

    selected = []

    class SelectedError(Exception):
        """Raised by the stand-in, so the server never starts."""

    def apply(devices):
        selected.append(devices)
        raise SelectedError

    device_env.setattr(platforms, "apply_visible_devices", apply)
    with pytest.raises(SelectedError):
        cli.main(["serve", "kokoro", "--gpus", "2,3"])
    assert selected == ["2,3"]


# --- FP8, shared memory, and capture event capabilities ---------------------


@pytest.mark.parametrize(
    ("capability", "expected_dtype", "expected_rowwise"),
    [
        ((8, 0), None, False),
        ((8, 9), torch.float8_e4m3fn, False),
        ((9, 0), torch.float8_e4m3fn, True),
        ((10, 0), torch.float8_e4m3fn, True),
    ],
)
def test_cuda_fp8_dtype_and_rowwise_gemm(monkeypatch, capability, expected_dtype, expected_rowwise):
    calls = []

    def get_cap(device=None):
        calls.append(device)
        return capability

    monkeypatch.setattr(torch.cuda, "get_device_capability", get_cap)
    platform = CudaPlatform()
    assert platform.fp8_dtype() is expected_dtype
    assert platform.has_rowwise_fp8_gemm() is expected_rowwise
    # repeated queries reuse the cached capability
    assert platform.fp8_dtype() is expected_dtype
    assert platform.has_rowwise_fp8_gemm() is expected_rowwise
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("gcn_arch", "expected_dtype", "expected_rowwise"),
    [
        ("gfx942:sramecc+:xnack-", torch.float8_e4m3fnuz, True),
        ("gfx950:sramecc+:xnack-", torch.float8_e4m3fn, True),
        ("gfx90a", None, False),
    ],
)
def test_rocm_fp8_dtype_and_rowwise_gemm(monkeypatch, gcn_arch, expected_dtype, expected_rowwise):
    calls = []

    def get_props(device=None):
        calls.append(device)
        return SimpleNamespace(gcnArchName=gcn_arch)

    monkeypatch.setattr(torch.cuda, "get_device_properties", get_props)
    platform = RocmPlatform()
    assert platform.fp8_dtype() is expected_dtype
    assert platform.has_rowwise_fp8_gemm() is expected_rowwise
    # repeated queries reuse the cached arch
    assert platform.fp8_dtype() is expected_dtype
    assert platform.has_rowwise_fp8_gemm() is expected_rowwise
    assert len(calls) == 1


@pytest.mark.parametrize("platform_cls", [CudaPlatform, RocmPlatform])
@pytest.mark.parametrize("device", [torch.device("cpu"), "cpu", torch.device("meta"), "meta"])
def test_fp8_and_arch_guard_non_cuda_devices(monkeypatch, platform_cls, device):
    def fail(*args, **kwargs):
        raise AssertionError("queried CUDA/HIP for a non-CUDA device")

    monkeypatch.setattr(torch.cuda, "get_device_capability", fail)
    monkeypatch.setattr(torch.cuda, "get_device_properties", fail)
    platform = platform_cls()
    assert platform.arch(device) is None
    assert platform.fp8_dtype(device) is None
    assert not platform.has_rowwise_fp8_gemm(device)


@pytest.mark.parametrize("platform", [CpuPlatform(), XpuPlatform()])
def test_non_gpu_platforms_report_no_fp8_or_shared_mem(platform):
    assert platform.fp8_dtype() is None
    assert not platform.has_rowwise_fp8_gemm()
    assert platform.max_shared_mem_per_block() is None


@pytest.mark.parametrize("platform_cls", [CudaPlatform, RocmPlatform])
def test_max_shared_mem_prefers_triton_and_caches_per_device(monkeypatch, platform_cls):
    calls = []

    def triton_props(idx):
        calls.append(idx)
        return {"max_shared_mem": 65536 if idx == 0 else 163840}

    fake_triton = SimpleNamespace(
        runtime=SimpleNamespace(driver=SimpleNamespace(active=SimpleNamespace(
            utils=SimpleNamespace(get_device_properties=triton_props),
        ))),
    )
    monkeypatch.setitem(sys.modules, "triton", fake_triton)
    platform = platform_cls()
    assert platform.max_shared_mem_per_block(0) == 65536
    assert platform.max_shared_mem_per_block(torch.device("cuda", 0)) == 65536
    assert platform.max_shared_mem_per_block("cuda:0") == 65536
    assert platform.max_shared_mem_per_block(1) == 163840
    assert calls == [0, 1]


@pytest.mark.parametrize("platform_cls", [CudaPlatform, RocmPlatform])
@pytest.mark.parametrize(
    ("props", "expected"),
    [
        (SimpleNamespace(shared_memory_per_block_optin=232448, shared_memory_per_block=49152), 232448),
        (SimpleNamespace(shared_memory_per_block=65536), 65536),
    ],
)
def test_max_shared_mem_falls_back_to_torch_when_triton_unavailable(monkeypatch, platform_cls, props, expected):
    calls = []

    def get_props(idx):
        calls.append(idx)
        return props

    # stub triton without runtime, as on macOS or CPU-only builds
    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace())
    monkeypatch.setattr(torch.cuda, "get_device_properties", get_props)
    platform = platform_cls()
    assert platform.max_shared_mem_per_block(0) == expected
    assert platform.max_shared_mem_per_block("cuda:0") == expected
    assert calls == [0]


@pytest.mark.parametrize("platform_cls", [CudaPlatform, RocmPlatform])
@pytest.mark.parametrize("device", [torch.device("cpu"), "meta"])
def test_max_shared_mem_returns_none_for_non_cuda_devices(monkeypatch, platform_cls, device):
    def fail(*args, **kwargs):
        raise AssertionError("queried GPU shared memory for a non-CUDA device")

    monkeypatch.setattr(torch.cuda, "get_device_properties", fail)
    assert platform_cls().max_shared_mem_per_block(device) is None


def test_supports_external_capture_events():
    assert CudaPlatform().supports_external_capture_events() is True
    assert RocmPlatform().supports_external_capture_events() is False
    assert XpuPlatform().supports_external_capture_events() is False
    assert CpuPlatform().supports_external_capture_events() is False


def test_per_device_cache_keys_by_device_index_only(monkeypatch):
    cap_calls = []

    def get_cap(idx=None):
        cap_calls.append(idx)
        return (9, 0) if idx == 0 else (10, 0)

    monkeypatch.setattr(torch.cuda, "get_device_capability", get_cap)
    cuda = CudaPlatform()
    assert cuda.cuda_capability(0) == (9, 0)
    assert cuda.cuda_capability("cuda:0") == (9, 0)
    assert cuda.cuda_capability(torch.device("cuda", 0)) == (9, 0)
    assert cuda.cuda_capability(1) == (10, 0)
    assert cap_calls == [0, 1]
    assert set(cuda._device_cache) == {0, 1}

    prop_calls = []

    def get_props(idx=None):
        prop_calls.append(idx)
        return SimpleNamespace(gcnArchName="gfx942:sramecc+:xnack-" if idx == 0 else "gfx950")

    monkeypatch.setattr(torch.cuda, "get_device_properties", get_props)
    rocm = RocmPlatform()
    assert rocm.arch(0) == "gfx942"
    assert rocm.arch("cuda:0") == "gfx942"
    assert rocm.arch(1) == "gfx950"
    assert prop_calls == [0, 1]
    assert set(rocm._device_cache) == {0, 1}


# --- loaded_rocm_libraries, warp_size, KFD num_xcds, hipblaslt_stack --------


def test_loaded_rocm_libraries_deduplicates_symlinks_and_deleted_entries(tmp_path):
    real_lib = tmp_path / "libhipblaslt.so.1.0"
    real_lib.write_text("")
    symlink_lib = tmp_path / "libhipblaslt.so.1"
    symlink_lib.symlink_to(real_lib)
    maps = tmp_path / "maps"
    maps.write_text(
        f"7f00-7f01 r-xp 0 08:01 1 {real_lib}\n"
        f"7f01-7f02 r-xp 0 08:01 1 {symlink_lib}\n"
        "7f02-7f03 r-xp 0 08:01 2 /opt/other/libhipblaslt.so.1 (deleted)\n"
        "7f03-7f04 r-xp 0 08:01 3 /lib/libc.so.6\n"
    )
    assert interface.loaded_rocm_libraries("libhipblaslt.so", maps) == frozenset({
        real_lib.resolve(),
        Path("/opt/other/libhipblaslt.so.1"),
    })
    assert interface.loaded_rocm_libraries("libhipblaslt.so", tmp_path / "missing") == frozenset()


def test_warp_size_defaults_and_rocm_probe(monkeypatch):
    assert CudaPlatform().warp_size() == 32
    assert CpuPlatform().warp_size() == 32
    assert XpuPlatform().warp_size() == 32

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda idx=None: SimpleNamespace(warp_size=32))
    rocm = RocmPlatform()
    assert rocm.warp_size(0) == 32
    # reset_cache clears cached device properties
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda idx=None: SimpleNamespace(warp_size=64))
    assert rocm.warp_size(0) == 32
    rocm.reset_cache()
    assert rocm.warp_size(0) == 64


def test_rocm_num_xcds_reads_kfd_sysfs_by_pci_address(monkeypatch, tmp_path):
    """KFD sysfs matches (domain, location_id = (bus << 8) | (dev << 3) | func)."""
    # CPU node (no num_xcc), MI300X PF at 0000:83:00.0 (0x8300 = 33536), VF at 0000:83:00.1 (0x8301 = 33537)
    (tmp_path / "0").mkdir()
    (tmp_path / "0" / "properties").write_text("domain 0\nlocation_id 0\n")
    (tmp_path / "1").mkdir()
    (tmp_path / "1" / "properties").write_text("domain 0\nlocation_id 33536\nnum_xcc 8\n")
    (tmp_path / "2").mkdir()
    (tmp_path / "2" / "properties").write_text("domain 0\nlocation_id 33537\nnum_xcc 4\n")
    monkeypatch.setattr(interface, "_KFD_NODES", tmp_path)

    addrs = {0: "0000:83:00.0", 1: "0000:83:00.1"}
    rocm = RocmPlatform()
    monkeypatch.setattr(rocm, "pci_address", addrs.get)
    # never needs torch.cuda.get_device_properties when KFD answers
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda idx=None: (_ for _ in ()).throw(AssertionError("unexpected")),
    )
    assert rocm.num_xcds(0) == 8
    assert rocm.num_xcds(1) == 4


@pytest.mark.parametrize(
    ("gcn_arch", "cus", "expected"),
    [
        ("gfx942:sramecc+:xnack-", 304, 8),
        ("gfx942", 228, 6),
        ("gfx942", 80, 4),
        ("gfx942", 38, 1),
        ("gfx950", 256, 8),
        ("gfx950", 128, 1),
        ("gfx90a", 104, 1),
    ],
)
def test_rocm_num_xcds_falls_back_to_cu_count_when_kfd_unreadable(monkeypatch, tmp_path, gcn_arch, cus, expected):
    monkeypatch.setattr(interface, "_KFD_NODES", tmp_path / "missing")
    monkeypatch.setattr(
        torch.cuda, "get_device_properties",
        lambda idx=None: SimpleNamespace(gcnArchName=gcn_arch, multi_processor_count=cus),
    )
    rocm = RocmPlatform()
    monkeypatch.setattr(rocm, "pci_address", lambda idx: "0000:83:00.0")
    assert rocm.num_xcds(0) == expected
    assert CudaPlatform().num_xcds(0) == 1


def test_hipblaslt_stack_tracks_libraries_loaded_after_first_probe(monkeypatch, caplog):
    monkeypatch.setattr(torch.version, "hip", None)
    assert interface.hipblaslt_stack() is None
    monkeypatch.setattr(torch.version, "hip", "7.2+rocm")

    monkeypatch.setattr(interface, "loaded_rocm_libraries", lambda prefix: frozenset())
    assert interface.hipblaslt_stack() == "hip-7.2_rocm"

    monkeypatch.setattr(
        interface, "loaded_rocm_libraries", lambda prefix: frozenset({Path("/opt/lib/libhipblaslt.so.1")}),
    )
    assert interface.hipblaslt_stack() == "hip-7.2_rocm-libhipblaslt.so.1"

    # multiple mapped copies warn and return None
    monkeypatch.setattr(
        interface, "loaded_rocm_libraries",
        lambda prefix: frozenset({Path("/a/libhipblaslt.so.1"), Path("/b/libhipblaslt.so.1")}),
    )
    with caplog.at_level("WARNING", logger="mstar.platforms.interface"):
        assert interface.hipblaslt_stack() is None
    assert "multiple libhipblaslt libraries mapped" in caplog.text
