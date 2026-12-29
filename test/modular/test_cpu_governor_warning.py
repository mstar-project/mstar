"""Tests for the startup warning about the CPU frequency governor
(``mstar.utils.cpus.warn_if_cpu_governor_scales``) and for its call site."""
from __future__ import annotations

import logging
from pathlib import Path

import pytest

pytest.importorskip("torch")

from mstar.utils import cpus  # noqa: E402
from mstar.utils.cpus import warn_if_cpu_governor_scales  # noqa: E402


@pytest.fixture(autouse=True)
def _linux(monkeypatch):
    """Each test sees a Linux platform."""
    monkeypatch.setattr(cpus.sys, "platform", "linux")


def _sysfs(tmp_path: Path, *governors: str) -> Path:
    """Make a fake /sys/devices/system/cpu with one CPU for each governor. It
    also has the entries adjacent to the CPUs that are not CPUs."""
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
            if r.name == "mstar.utils.cpus" and r.levelno == logging.WARNING]


def test_a_host_without_sysfs_is_silent(tmp_path, caplog):
    warn_if_cpu_governor_scales(tmp_path / "absent")
    assert _warnings(caplog) == []


def test_cpus_without_cpufreq_are_silent(tmp_path, caplog):
    root = _sysfs(tmp_path)
    (root / "cpu0").mkdir()
    warn_if_cpu_governor_scales(root)
    assert _warnings(caplog) == []


def test_performance_on_every_cpu_is_silent(tmp_path, caplog):
    warn_if_cpu_governor_scales(_sysfs(tmp_path, "performance", "performance"))
    assert _warnings(caplog) == []


@pytest.mark.parametrize(("governors", "said"), [
    (["schedutil"] * 2, "governor schedutil on 2 of 2 CPUs"),
    (["powersave"] * 12, "governor powersave on 12 of 12 CPUs"),  # two-digit CPU numbers count too
    (["performance", "powersave"], "governor powersave on 1 of 2 CPUs"),
    (["schedutil", "performance", "powersave", "performance"], "governor powersave, schedutil on 2 of 4 CPUs"),
])
def test_another_governor_warns_with_its_name_and_cpu_count(tmp_path, caplog, governors, said):
    warn_if_cpu_governor_scales(_sysfs(tmp_path, *governors))
    [warning] = _warnings(caplog)
    assert said in warning
    assert "cpupower frequency-set -g performance" in warning
    assert "`uclampset -m 1024` in front of `mstar serve`" in warning
    assert "uclamp_min" not in warning


def test_unreadable_and_empty_governor_files_are_not_counted(tmp_path, caplog):
    root = _sysfs(tmp_path, "powersave", "performance", "")
    # a directory fails to read for every user, root included
    (root / "cpu3" / "cpufreq" / "scaling_governor").mkdir(parents=True)
    warn_if_cpu_governor_scales(root)
    [warning] = _warnings(caplog)
    assert "governor powersave on 1 of 2 CPUs" in warning


def test_another_platform_is_skipped(tmp_path, caplog, monkeypatch):
    monkeypatch.setattr(cpus.sys, "platform", "darwin")
    warn_if_cpu_governor_scales(_sysfs(tmp_path, "powersave"))
    assert _warnings(caplog) == []


def test_the_api_server_checks_at_startup(monkeypatch):
    from mstar.api_server import entrypoint

    calls = []
    monkeypatch.setattr(entrypoint.cpus, "warn_if_cpu_governor_scales", lambda: calls.append("checked"))
    monkeypatch.setattr(entrypoint, "deployment_cpu_plan", lambda config: None)
    monkeypatch.setattr(entrypoint.cpus, "install", lambda plan: None)
    monkeypatch.setattr(entrypoint.knobs, "idle_hold", lambda: "off")
    entrypoint.install_deployment_cpus({})
    assert calls == ["checked"]
