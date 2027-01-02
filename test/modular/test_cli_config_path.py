"""The docs name a repo config as ``--config configs/<name>.yaml``. A pip install has
no configs/ folder, only the same files as package data under ``mstar.default_configs``,
so every non-default config in a recipe exited with ``--config path not found``."""

import importlib.resources
from pathlib import Path

import pytest

from mstar.cli import main as cli

ROOT = Path(__file__).resolve().parents[2]


def test_a_pip_install_finds_a_repo_config_in_its_package_data(monkeypatch, tmp_path):
    shipped = tmp_path / "default_configs"
    shipped.mkdir()
    (shipped / "orpheus_colocated.yaml").write_text("model: orpheus\n")
    monkeypatch.setattr(importlib.resources, "files", lambda package: shipped)
    monkeypatch.setattr(cli, "_repo_root", lambda: tmp_path / "site-packages")
    monkeypatch.chdir(tmp_path)
    resolved = cli._resolve_config("orpheus", "configs/orpheus_colocated.yaml")
    assert resolved == str(shipped / "orpheus_colocated.yaml"), "a recipe's config path only works from a checkout"


def test_a_checkout_finds_a_repo_config_from_another_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    resolved = cli._resolve_config("orpheus", "configs/orpheus_colocated.yaml")
    assert Path(resolved) == ROOT / "configs" / "orpheus_colocated.yaml", "the path only works from the repo root"


def test_an_existing_path_wins_over_the_repo_config(monkeypatch, tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "orpheus_colocated.yaml").write_text("model: orpheus\n")
    monkeypatch.chdir(tmp_path)
    resolved = cli._resolve_config("orpheus", "configs/orpheus_colocated.yaml")
    assert resolved == "configs/orpheus_colocated.yaml", "a user's own copy was replaced by the repo's"


@pytest.mark.parametrize(
    "path", ["elsewhere/orpheus_colocated.yaml", "/nowhere/configs/orpheus_colocated.yaml", "configs/no_such.yaml"]
)
def test_any_other_missing_path_still_exits(monkeypatch, tmp_path, path):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="--config path not found"):
        cli._resolve_config("orpheus", path)
