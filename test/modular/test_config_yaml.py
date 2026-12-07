"""A serving config that names a key twice fails its load: YAML keeps the last, so an override block appended with a
second ``model_kwargs:`` would otherwise drop the first one's keys (GLM-5.3's ``moe_quant_kernel`` and
``prefill_graphs`` among them) without a word."""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, ".")

import pytest
import yaml
from yaml.constructor import ConstructorError

from mstar.utils.config_yaml import load_config

ROOT = Path(__file__).resolve().parents[2]
CONFIG = """\
model: glm5_next
model_kwargs:
  moe_quant_kernel: auto
  prefill_graphs: true
resources:
  kv_cache:
    page_size: 128
"""


def _load(tmp_path, text: str):
    path = tmp_path / "config.yaml"
    path.write_text(text)
    return load_config(path)


def test_a_second_block_of_a_key_is_refused_with_both_lines(tmp_path):
    with pytest.raises(ConstructorError, match=r"'model_kwargs' a second time \(first at line 2\)") as raised:
        _load(tmp_path, CONFIG + "model_kwargs:\n  mtp_num_draft_tokens: 3\n")
    assert "line 8" in str(raised.value), "the error doesn't point at the second block"


def test_a_key_named_twice_inside_a_block_is_refused(tmp_path):
    with pytest.raises(ConstructorError, match="'page_size' a second time"):
        _load(tmp_path, CONFIG + "    page_size: 64\n")


def test_a_config_whose_keys_are_each_named_once_loads_as_yaml_reads_it(tmp_path):
    assert _load(tmp_path, CONFIG + "max_seq_len: 2048\n") == {
        "model": "glm5_next", "model_kwargs": {"moe_quant_kernel": "auto", "prefill_graphs": True},
        "resources": {"kv_cache": {"page_size": 128}}, "max_seq_len": 2048,
    }
    assert _load(tmp_path, "") == {}


@pytest.mark.parametrize("text", [
    "base: &base {a: 1, b: 2}\nderived:\n  <<: *base\n  b: 3\n",
    # a merged mapping that itself overrides what it merges, merged again by a shallower one
    "a: &a {x: 1}\nnodes: {LLM: &b {<<: *a, x: 2}}\nother: {<<: *b}\n",
], ids=["merge", "nested-merge"])
def test_a_merge_may_still_override_what_it_merges(tmp_path, text):
    """A merge names no key twice, so the config loads as PyYAML reads it. What a nested merge yields is PyYAML's to
    say, and its releases differ: 6.0.3 reads ``other`` as ``{x: 2}``, 6.0.4 as ``{x: 1}``."""
    assert _load(tmp_path, text) == yaml.safe_load(text)


@pytest.mark.parametrize("path", sorted((ROOT / "configs").rglob("*.yaml")), ids=lambda p: str(p.relative_to(ROOT)))
def test_every_shipped_config_names_each_key_once(path):
    load_config(path)


# a YAML file the server reads that isn't a serving config
NOT_CONFIGS = {"mstar/model/waypoint/checkpoint.py"}


def test_the_server_reads_its_configs_through_the_loader():
    """No serving module but the loader imports YAML, under any name, so every load goes through `load_config` and
    none skips the refusal."""
    loads = re.compile(r"^\s*(import\s+yaml\b|from\s+yaml\b)", re.MULTILINE)
    found = [
        str(path.relative_to(ROOT)) for path in sorted((ROOT / "mstar").rglob("*.py"))
        if "tests" not in path.parts and path.name != "config_yaml.py" and loads.search(path.read_text())
    ]
    assert set(found) <= NOT_CONFIGS, f"{sorted(set(found) - NOT_CONFIGS)} load YAML without load_config"
