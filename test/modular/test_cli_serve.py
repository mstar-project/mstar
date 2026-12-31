"""``mstar serve`` argument wiring and default IPC socket prefixes."""

import os
import shutil
import stat
import sys
import time
import types

import pytest
import torch

from mstar.cli import main as cli
from mstar.communication.rust_communicator import RustZMQCommunicator
from mstar.utils import socket_prefix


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
    assert first != second
    assert first == socket_prefix.per_port_socket_prefix(8001)
    assert second == socket_prefix.per_port_socket_prefix(8002)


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


class _StopError(Exception):
    pass


def _entrypoint_prefix(monkeypatch, tmp_path, *argv) -> str:
    """The prefix ``mstar-serve`` hands the API server, without starting one."""
    from mstar.api_server import entrypoint, rust_frontend
    from mstar.model import registry

    seen = {}

    def fake_api_server(**kwargs):
        seen.update(kwargs)
        raise _StopError

    class _Model:
        PREPROCESS_TORCH_THREADS = None

        def __init__(self, **kwargs):
            pass

    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("model: fake\n")
    monkeypatch.setattr(registry, "get_model_class", lambda name: _Model)
    monkeypatch.setattr(entrypoint, "model_init_kwargs", lambda name: {})
    monkeypatch.setattr(entrypoint, "APIServer", fake_api_server)
    monkeypatch.setattr(rust_frontend, "find_server_binary", lambda explicit=None: "mstar-server")
    monkeypatch.setattr(entrypoint, "_set_preprocess_threads", lambda model, config: None)
    monkeypatch.setattr(entrypoint, "install_deployment_cpus", lambda config: None)
    monkeypatch.setattr(entrypoint, "keep_api_key_from_children", lambda api_key: None)
    monkeypatch.setattr(entrypoint, "quiet_noisy_loggers", lambda: None)
    monkeypatch.setattr(entrypoint, "configure_request_log", lambda *a, **kw: None)
    monkeypatch.setattr(entrypoint, "log_off_thread", lambda: None)
    with pytest.raises(_StopError):
        entrypoint.main(["--config", str(cfg), *argv])
    return seen["socket_path_prefix"]


def test_mstar_serve_entrypoint_keys_the_default_prefix_on_the_port(monkeypatch, tmp_path):
    a = _entrypoint_prefix(monkeypatch, tmp_path, "--port", "8000")
    b = _entrypoint_prefix(monkeypatch, tmp_path, "--port", "8001")
    assert a != b
    assert a == socket_prefix.per_port_socket_prefix(8000)


def test_mstar_serve_entrypoint_keeps_an_explicit_prefix(monkeypatch, tmp_path):
    assert _entrypoint_prefix(monkeypatch, tmp_path, "--socket-path-prefix", "/x/y/") == "/x/y/"


def _dynamo_prefix(monkeypatch, *argv) -> dict:
    """The prefix the Dynamo worker builds its server on, and whether that
    directory still exists after ``main`` returns."""
    from mstar.integrations.dynamo import worker

    seen = {}

    def fake_build_server(args):
        seen["prefix"] = args.socket_path_prefix
        seen["mode"] = stat.S_IMODE(os.stat(args.socket_path_prefix).st_mode)
        raise _StopError

    monkeypatch.setattr(worker, "build_server", fake_build_server)
    # main() would mutate logger levels and hand pytest's log handlers to a writer thread
    monkeypatch.setattr("mstar.utils.logging_config.log_off_thread", lambda: None)
    monkeypatch.setattr("mstar.utils.logging_config.quiet_noisy_loggers", lambda: None)
    monkeypatch.setattr("mstar.utils.logging_config.configure_request_log", lambda *a, **kw: None)
    with pytest.raises(_StopError):
        worker.main(["--config", "c.yaml", "--model-path", "/m", *argv])
    return seen


def test_dynamo_workers_get_a_private_prefix_per_launch_removed_at_exit(monkeypatch):
    a = _dynamo_prefix(monkeypatch)
    b = _dynamo_prefix(monkeypatch)
    assert a["prefix"] != b["prefix"]
    assert a["mode"] == 0o700
    assert not os.path.exists(a["prefix"]) and not os.path.exists(b["prefix"])


def test_dynamo_worker_keeps_and_does_not_remove_an_explicit_prefix(monkeypatch, tmp_path):
    got = _dynamo_prefix(monkeypatch, "--socket-path-prefix", str(tmp_path))
    assert got["prefix"] == str(tmp_path)
    assert tmp_path.is_dir()


def test_two_servers_on_their_default_prefixes_keep_their_own_inboxes():
    """The #490 repro: on a shared prefix, the second server's api_server binds
    over the first one's, so the first conductor's reply reaches the second."""
    a = socket_prefix.per_launch_socket_prefix()
    b = socket_prefix.per_launch_socket_prefix()
    comms = []
    try:
        for prefix in (a, b):
            comms.append(RustZMQCommunicator(
                my_id="api_server", push_ids=["conductor"], ipc_socket_path_prefix=prefix))
            comms.append(RustZMQCommunicator(
                my_id="conductor", push_ids=["api_server"], ipc_socket_path_prefix=prefix))
        a_api, a_cond, b_api, _ = comms
        a_cond.send("api_server", {"reply": "a"})
        got = []
        deadline = time.monotonic() + 5
        while not got and time.monotonic() < deadline:
            got = a_api.get_all_new_messages()
            time.sleep(0.01)
        assert got == [{"reply": "a"}]
        assert b_api.get_all_new_messages() == []
    finally:
        for prefix in (a, b):
            shutil.rmtree(prefix, ignore_errors=True)


@pytest.mark.parametrize("name, kept", [("alice", True), ("a" * 32, True), ("a" * 33, False),
                                        ("\u00e9" * 30, False), ("a b", False), ("", False)])
def test_the_prefix_holds_the_user_name_only_when_it_is_short_and_ascii(monkeypatch, name, kept):
    monkeypatch.setattr(socket_prefix.getpass, "getuser", lambda: name)
    prefix = socket_prefix.per_port_socket_prefix(65535)
    assert prefix == f"/tmp/mstar_{name if kept else os.getuid()}_65535/"
    # a 45-byte socket name, longer than any a deployment binds, still fits a socket path
    assert len((prefix + "x" * 41 + ".ipc").encode()) <= 107
