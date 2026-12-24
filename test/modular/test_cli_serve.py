"""``mstar serve`` argument wiring, with the server launch stubbed out."""

import os
import sys
import types

import pytest
import torch

from mstar.cli import main as cli


@pytest.fixture
def launched(monkeypatch):
    calls: list[list[str]] = []
    fake = types.ModuleType("mstar.api_server.entrypoint")
    fake.main = calls.append
    monkeypatch.setitem(sys.modules, "mstar.api_server.entrypoint", fake)
    return calls


def _socket_prefix(argv: list[str]) -> str:
    return argv[argv.index("--socket-path-prefix") + 1]


def test_servers_on_different_ports_get_different_socket_prefixes(launched):
    for port in ("8001", "8002"):
        cli._serve(cli.build_parser().parse_args(["serve", "kokoro", "--port", port]))
    first, second = (_socket_prefix(argv) for argv in launched)
    assert first != second and first.endswith("_8001/") and second.endswith("_8002/")


def test_an_explicit_socket_prefix_is_kept(launched):
    cli._serve(cli.build_parser().parse_args(["serve", "kokoro", "--socket-path-prefix", "/tmp/mine/"]))
    assert _socket_prefix(launched[0]) == "/tmp/mine/"


@pytest.mark.parametrize("flags", [
    ["--enable-metrics"], ["--enable-nvtx"], ["--timeout", "1800.0"], ["--tcp-transfer-device", "eth1"],
])
def test_serve_passes_its_flags_to_the_server(launched, flags):
    cli._serve(cli.build_parser().parse_args(["serve", "kokoro", *flags]))
    argv = launched[0]
    assert argv[argv.index(flags[0]):argv.index(flags[0]) + len(flags)] == flags


def test_serve_leaves_the_server_defaults_alone(launched):
    cli._serve(cli.build_parser().parse_args(["serve", "kokoro"]))
    assert not {"--enable-nvtx", "--timeout", "--tcp-transfer-device"} & set(launched[0])


def _no_metadata(name):
    import importlib.metadata

    raise importlib.metadata.PackageNotFoundError(name)


@pytest.mark.parametrize("version, printed", [
    (lambda name: "0.3.1" if name == "mstar-ai" else None, "mstar 0.3.1"),
    (_no_metadata, "mstar (not installed)"),  # a checkout on sys.path
])
def test_version_prints_the_installed_mstar_ai(monkeypatch, capsys, version, printed):
    import importlib.metadata

    monkeypatch.setattr(importlib.metadata, "version", version)
    with pytest.raises(SystemExit) as exit_:
        cli.main(["--version"])
    assert exit_.value.code == 0
    assert capsys.readouterr().out.strip() == printed


def test_the_launch_banner_says_the_server_is_starting_and_how_to_tell_it_serves(launched, capsys):
    cli._serve(cli.build_parser().parse_args(["serve", "kokoro", "--port", "8123"]))
    banner = capsys.readouterr().err
    assert "mstar is starting 'kokoro' on http://localhost:8123" in banner
    assert "GET http://localhost:8123/health returns 200" in banner
    assert "serving" not in banner.split("Python SDK:")[0]


@pytest.mark.parametrize(("host", "url"), [
    ("0.0.0.0", "http://localhost:8000"), ("::", "http://localhost:8000"), ("::1", "http://[::1]:8000"),
    ("[::1]", "http://[::1]:8000"), ("10.0.0.5", "http://10.0.0.5:8000"),
])
def test_the_banner_url_is_one_a_client_can_open(launched, capsys, host, url):
    cli._serve(cli.build_parser().parse_args(["serve", "kokoro", "--host", host]))
    assert f"GET {url}/health returns 200" in capsys.readouterr().err


@pytest.fixture
def rocm_with_mismatched_devices(monkeypatch):
    """A ROCm build whose two device variables are set to different values."""
    monkeypatch.setattr(torch.version, "hip", "7.0")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")


def test_serve_exits_with_one_line_when_rocms_device_variables_differ(launched, rocm_with_mismatched_devices):
    with pytest.raises(SystemExit) as exited:
        cli._serve(cli.build_parser().parse_args(["serve", "kokoro"]))
    message = exited.value.code
    assert message.startswith("mstar: HIP_VISIBLE_DEVICES='1' and CUDA_VISIBLE_DEVICES='0'"), message
    assert "pass --gpus" in message
    assert launched == []


def test_gpus_serves_despite_rocms_device_variables_differing(launched, rocm_with_mismatched_devices):
    cli._serve(cli.build_parser().parse_args(["serve", "kokoro", "--gpus", "0"]))
    assert len(launched) == 1
    assert os.environ["HIP_VISIBLE_DEVICES"] == os.environ["CUDA_VISIBLE_DEVICES"] == "0"
