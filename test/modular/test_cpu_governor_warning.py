"""The startup warning about a CPU frequency governor that slows idle cores
(``mstar.utils.threads.warn_if_cpu_governor_scales``), and the two places that
call it."""
from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")

from mstar.utils import threads  # noqa: E402
from mstar.utils.threads import warn_if_cpu_governor_scales  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh_linux_process(monkeypatch):
    """Each test starts as a Linux process that has not checked yet."""
    monkeypatch.setattr(threads, "_governor_checked", False)
    monkeypatch.setattr(threads.sys, "platform", "linux")


def _sysfs(tmp_path: Path, *governors: str) -> Path:
    """A fake /sys/devices/system/cpu with one CPU per governor, plus the
    entries next to the CPUs that are not CPUs."""
    root = tmp_path / "cpu"
    for name in ("cpufreq", "cpuidle"):
        (root / name).mkdir(parents=True)
    for cpu, governor in enumerate(governors):
        path = root / f"cpu{cpu}" / "cpufreq" / "scaling_governor"
        path.parent.mkdir(parents=True)
        path.write_text(governor + "\n")
    return root


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records
            if r.name == "mstar.utils.threads" and r.levelno == logging.WARNING]


def test_a_host_without_sysfs_is_silent(tmp_path, caplog):
    warn_if_cpu_governor_scales(tmp_path / "absent")
    assert _warnings(caplog) == []


def test_cpus_without_cpufreq_are_silent(tmp_path, caplog):
    root = _sysfs(tmp_path)
    (root / "cpu0").mkdir()
    warn_if_cpu_governor_scales(root)
    assert _warnings(caplog) == []


def test_performance_on_every_core_is_silent(tmp_path, caplog):
    warn_if_cpu_governor_scales(_sysfs(tmp_path, "performance", "performance"))
    assert _warnings(caplog) == []


@pytest.mark.parametrize(("governors", "said"), [
    (["schedutil"] * 2, "governor schedutil on 2 of 2 cores"),
    (["powersave"] * 12, "governor powersave on 12 of 12 cores"),  # two-digit CPU numbers count too
    (["performance", "powersave"], "governor powersave on 1 of 2 cores"),
    (["schedutil", "performance", "powersave", "performance"], "governor powersave, schedutil on 2 of 4 cores"),
])
def test_another_governor_warns_with_its_name_and_core_count(tmp_path, caplog, governors, said):
    warn_if_cpu_governor_scales(_sysfs(tmp_path, *governors))
    [warning] = _warnings(caplog)
    assert said in warning and "cpupower frequency-set -g performance" in warning


def test_unreadable_and_empty_governor_files_are_not_counted(tmp_path, caplog):
    root = _sysfs(tmp_path, "powersave", "performance", "")
    # a directory fails to read for every user, root included
    (root / "cpu3" / "cpufreq" / "scaling_governor").mkdir(parents=True)
    warn_if_cpu_governor_scales(root)
    [warning] = _warnings(caplog)
    assert "governor powersave on 1 of 2 cores" in warning


def test_a_process_warns_once(tmp_path, caplog):
    root = _sysfs(tmp_path, "powersave")
    warn_if_cpu_governor_scales(root)
    warn_if_cpu_governor_scales(root)
    assert len(_warnings(caplog)) == 1


def test_another_platform_is_skipped(tmp_path, caplog, monkeypatch):
    monkeypatch.setattr(threads.sys, "platform", "darwin")
    warn_if_cpu_governor_scales(_sysfs(tmp_path, "powersave"))
    assert _warnings(caplog) == []


def test_the_api_server_checks_at_startup(monkeypatch):
    from mstar.api_server import entrypoint

    calls = []
    monkeypatch.setattr(entrypoint, "warn_if_cpu_governor_scales", lambda: calls.append("checked"))
    monkeypatch.setattr(entrypoint, "deployment_cpu_plan", lambda config: None)
    monkeypatch.setattr(entrypoint.cpus, "install", lambda plan: None)
    monkeypatch.setattr(entrypoint.knobs, "idle_hold", lambda: "off")
    entrypoint.install_deployment_cpus({})
    assert calls == ["checked"]


def test_a_worker_checks_before_its_warmup(monkeypatch):
    import mstar.worker.worker as worker_mod
    from mstar.testing_utils.worker import make_worker

    class _WarmupReachedError(Exception):
        pass

    def barrier_all():
        raise _WarmupReachedError

    calls = []
    monkeypatch.setattr(worker_mod, "warn_if_cpu_governor_scales", lambda: calls.append("checked"))
    worker = make_worker(parallel_groups=SimpleNamespace(barrier_all=barrier_all))
    with pytest.raises(_WarmupReachedError):
        worker.run()
    assert calls == ["checked"]
