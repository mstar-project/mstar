"""What a person sees when ``mstar serve`` or ``mstar-serve`` starts on a machine that lacks something."""

import os
import socket
import subprocess
import sys
import sysconfig

import pytest
import torch

from mstar.api_server import entrypoint, rust_frontend
from mstar.cli import main as cli
from mstar.conductor import workers
from mstar.graph.runtime import utils as rust_build
from mstar.utils import serve_check
from mstar.utils.serve_check import check_can_serve

NVCC_HELP = {"12.0": "--compress-all", "12.9": "--compress-all --compress-mode"}


class _Machine:
    """A stand-in for a new machine: one NVIDIA GPU, a C compiler, Python's headers, and FlashInfer with nvcc 12.9."""

    def __init__(self, tmp_path, monkeypatch, capsys):
        self._monkeypatch, self._capsys = monkeypatch, capsys
        self.bin, self.site, self.cuda = tmp_path / "bin", tmp_path / "site", tmp_path / "cuda"
        self.include = tmp_path / "include"
        for directory in (self.bin, self.site, self.cuda / "bin", self.include):
            directory.mkdir(parents=True)
        self._executable(self.bin / "gcc")
        (self.include / "Python.h").touch()
        paths = sysconfig.get_paths
        monkeypatch.setattr(sysconfig, "get_paths", lambda *a, **k: {**paths(*a, **k), "include": str(self.include)})
        self.nvcc("12.9")
        self._executable(self.site / "flashinfer" / "__init__.py")
        self.install("flashinfer-python", "0.7.2")
        monkeypatch.syspath_prepend(self.site)
        monkeypatch.setenv("PATH", str(self.bin))
        monkeypatch.setenv("CUDA_HOME", str(self.cuda))
        for name in ("CC", "CUDA_PATH", "FLASHINFER_NVCC", "CUDA_VISIBLE_DEVICES", "MSTAR_SERVER_HOST"):
            monkeypatch.delenv(name, raising=False)
        self.gpus(1)

    def _executable(self, path, text=""):
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
        path.chmod(0o755)

    def gpus(self, count, device_type="cuda", hip=None):
        self._monkeypatch.setattr(workers, "accelerator_type", lambda: device_type)
        self._monkeypatch.setattr(torch.accelerator, "device_count", lambda: count)
        self._monkeypatch.setattr(torch.version, "cuda", "13.0" if hip is None and device_type == "cuda" else None)
        self._monkeypatch.setattr(torch.version, "hip", hip)

    def nvcc(self, release):
        self._executable(self.cuda / "bin" / "nvcc", f"#!/bin/sh\necho '{NVCC_HELP[release]}'\n")

    def lose_build_tools(self):
        for tool in (self.bin / "gcc", self.include / "Python.h", self.cuda / "bin" / "nvcc"):
            tool.unlink()

    def install(self, distribution, version):
        info = self.site / f"{distribution.replace('-', '_')}-{version}.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {distribution}\nVersion: {version}\n")

    def start(self, *argv, port=None):
        """Run ``mstar serve`` as far as its checks: what it printed, and why it stopped (None if it went on)."""
        class _StartedError(Exception):
            pass

        def started(explicit=None):
            raise _StartedError

        self._monkeypatch.setattr(rust_frontend, "find_server_binary", started)
        stop = None
        try:
            cli.main(["serve", *argv, "--port", str(port or _free_port())])
        except SystemExit as e:
            stop = e.code  # a string: Python prints it and exits with status 1
        except _StartedError:
            pass
        return self._capsys.readouterr().err, stop


@pytest.fixture(autouse=True)
def _the_real_check(monkeypatch, _any_machine_can_serve):
    monkeypatch.setattr(serve_check, "check_can_serve", check_can_serve)
    # it would hand pytest's log handlers to a writer thread
    monkeypatch.setattr(entrypoint, "log_off_thread", lambda: None)
    check_can_serve.cache_clear()
    yield
    check_can_serve.cache_clear()


@pytest.fixture
def machine(tmp_path, monkeypatch, capsys):
    return _Machine(tmp_path, monkeypatch, capsys)


def _free_port():
    with socket.create_server(("127.0.0.1", 0)) as s:
        return s.getsockname()[1]


def _warnings(printed):
    return [line for line in printed.splitlines() if line.startswith("mstar: warning: ")]


def test_a_machine_with_everything_starts_and_hears_nothing(machine):
    printed, stop = machine.start("qwen3_8b")
    assert stop is None
    assert "mstar is starting 'qwen3_8b'" in printed
    assert _warnings(printed) == []


@pytest.mark.parametrize("command", [
    ["mstar.cli.main", "serve", "kokoro"],
    ["mstar.api_server.entrypoint", "--config", "configs/kokoro.yaml"],
], ids=["mstar serve", "mstar-serve"])
def test_a_taken_port_stops_either_command_with_one_line(command):
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    with socket.create_server(("127.0.0.1", 0)) as holder:
        port = holder.getsockname()[1]
        ran = subprocess.run(
            [sys.executable, "-m", *command, "--host", "127.0.0.1", "--port", str(port)],
            cwd=root, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, capture_output=True, text=True, timeout=100,
            check=False)
    assert ran.returncode == 1
    assert ran.stderr.splitlines()[-1] == (
        f"mstar: port {port} on 127.0.0.1 is already in use. Stop what listens there "
        f"(`ss -ltnp | grep :{port}` shows it), or pick another with --port.")
    assert "mstar is starting" not in ran.stderr and "Traceback" not in ran.stderr


def test_the_port_is_checked_on_the_host_the_server_binds(machine, monkeypatch):
    with socket.create_server(("127.0.0.1", 0)) as holder:
        monkeypatch.setenv("MSTAR_SERVER_HOST", "127.0.0.1")
        _, stop = machine.start("qwen3_8b", "--host", "127.0.0.2", port=holder.getsockname()[1])
    assert "on 127.0.0.1 is already in use" in stop


def test_a_config_for_more_gpus_than_are_visible_stops(machine, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    printed, stop = machine.start("qwen3_omni")
    assert stop == (
        "mstar: qwen3omni_2gpu.yaml places its nodes on 2 GPUs, and 1 is visible (CUDA_VISIBLE_DEVICES=3). "
        "Make 2 visible, or pass --config with a YAML whose node_groups fit on 1.")
    assert "mstar is starting" not in printed


@pytest.mark.parametrize(("gpus", "device_type"), [(2, "cuda"), (0, "cpu")])
def test_the_same_config_starts_where_its_workers_have_a_device(machine, gpus, device_type):
    machine.gpus(gpus, device_type)
    assert machine.start("qwen3_omni")[1] is None


def test_workers_that_share_a_gpu_need_only_that_one(machine, tmp_path):
    config = tmp_path / "shared.yaml"
    config.write_text("model: qwen3_omni\nnode_groups:\n  - {node_names: [Thinker], ranks: [0]}\n"
                      "  - {node_names: [Talker], ranks: [1]}\nrank_devices: {1: 0}\n")
    assert machine.start("custom", "--config", str(config))[1] is None


def test_the_client_only_wheel_says_how_to_get_the_one_that_serves(machine, monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "mstar_rust", None)
    monkeypatch.setattr(rust_build, "CHECKOUT_RUST", tmp_path / "rust")
    machine.install("mstar-ai", "1.2.3")
    printed, stop = machine.start("qwen3_8b")
    assert stop.startswith("mstar: this mstar-ai install has no mstar_rust extension")
    assert "`pip install --force-reinstall --no-deps mstar-ai==1.2.3`" in stop
    assert "\n" not in stop
    assert "mstar is starting" not in printed


def test_a_checkout_without_the_extension_says_how_to_build_it(machine, monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "mstar_rust", None)
    monkeypatch.setattr(rust_build, "CHECKOUT_RUST", tmp_path / "rust")
    (tmp_path / "rust").mkdir()
    (tmp_path / "rust" / "Cargo.toml").write_text('[lib]\nname = "mstar_rust"\n')
    _, stop = machine.start("qwen3_8b")
    assert "maturin develop --release -m rust/Cargo.toml" in stop
    assert "\n" not in stop


def test_everything_that_stops_a_start_is_named_at_once(machine, monkeypatch):
    monkeypatch.setitem(sys.modules, "mstar_rust", None)
    with socket.create_server(("0.0.0.0", 0)) as holder:
        _, stop = machine.start("qwen3_omni", port=holder.getsockname()[1])
    assert len(stop.splitlines()) == 3
    assert all(line.startswith("mstar: ") for line in stop.splitlines())


def test_missing_build_tools_are_a_line_each_and_the_start_goes_on(machine):
    machine.lose_build_tools()
    printed, stop = machine.start("qwen3_8b")
    assert stop is None
    assert "mstar is starting 'qwen3_8b'" in printed
    compiler, headers, nvcc = _warnings(printed)
    assert "no C compiler (gcc or clang)" in compiler and "`apt install build-essential`" in compiler
    python = f"{sys.version_info.major}.{sys.version_info.minor}"
    assert f"no Python.h in {machine.include}" in headers
    assert f"`uv venv --managed-python --python {python} --seed`, or `apt install python{python}-dev`" in headers
    assert "no nvcc" in nvcc and "`flashinfer install-jit-cache-wheel --mode minimal`" in nvcc
    assert "CUDA toolkit 12.9 or newer" in nvcc


def test_an_nvcc_flashinfer_cannot_use_is_named(machine):
    machine.nvcc("12.0")
    printed, stop = machine.start("qwen3_8b")
    assert stop is None
    (warning,) = _warnings(printed)
    assert f"{machine.cuda}/bin/nvcc is too old to build FlashInfer's kernels" in warning


@pytest.mark.parametrize(("prebuilt", "warned"), [("0.7.2+cu130", 0), ("0.7.1+cu130", 1)])
def test_prebuilt_flashinfer_kernels_of_its_version_need_no_nvcc(machine, prebuilt, warned):
    (machine.cuda / "bin" / "nvcc").unlink()
    machine.install("flashinfer-jit-cache", prebuilt)
    assert len(_warnings(machine.start("qwen3_8b")[0])) == warned


@pytest.mark.parametrize(("device_type", "hip"), [("cuda", "7.0"), ("xpu", None), ("cpu", None)])
def test_only_nvidia_hears_about_build_tools(machine, device_type, hip):
    machine.gpus(1, device_type, hip)
    machine.lose_build_tools()
    printed, stop = machine.start("qwen3_8b")
    assert (_warnings(printed), stop) == ([], None)


@pytest.mark.parametrize("env", ["CUDA_HOME", "CUDA_PATH", "PATH", "FLASHINFER_NVCC"])
def test_nvcc_is_looked_for_where_flashinfer_looks(machine, monkeypatch, env):
    monkeypatch.delenv("CUDA_HOME")
    where = {"FLASHINFER_NVCC": machine.cuda / "bin" / "nvcc",
             "PATH": f"{machine.bin}{os.pathsep}{machine.cuda / 'bin'}"}
    monkeypatch.setenv(env, str(where.get(env, machine.cuda)))
    assert _warnings(machine.start("qwen3_8b")[0]) == []
