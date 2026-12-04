"""Qwen3 drafting through the state contract: the model's draft hooks, and what every process builds at startup
from a drafting deployment's declarations (its serving specs, a node's handles, the digests).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, ".")
sys.path.insert(0, "test/modular")

import pytest
import torch
import yaml

pytest.importorskip("triton")

from qwen3_cpu import draft_block, make_model, write_checkpoints  # noqa: E402

from mstar.engine.resources.kv.config import LayerSetSlot  # noqa: E402
from mstar.engine.state import Draft  # noqa: E402
from mstar.engine.state.adapters import node_handles  # noqa: E402
from mstar.engine.state.analysis import declaration_digests  # noqa: E402
from mstar.model.base import serving_resources  # noqa: E402
from mstar.model.keys import KV_CACHE, SAMPLER  # noqa: E402
from mstar.model.qwen3.config import LLM_NODE  # noqa: E402

K = 3
DSPARK_CONFIG = Path(__file__).parents[2] / "configs" / "qwen3_8b_dspark.yaml"


@pytest.fixture
def model(tmp_path):
    target, dspark = write_checkpoints(tmp_path)
    return make_model(target, draft_block(dspark, K))


class _Stub:
    """Stands in for any built resource a handle reads at bind."""

    def layer_view(self, i):
        return torch.empty(0)

    def run(self, q, k=None, v=None, label=None):
        return q


def test_the_declared_draft_names_the_models_drafter_and_block(model):
    """The Draft holds what the model knows; the block it parsed and the drafter it built come from the hooks."""
    (draft,) = [declared for declared in model.declare_state() if isinstance(declared, Draft)]
    assert model.draft_config() is model.draft and model.drafter() is model.drafter_decl
    assert draft.num_layers == model.config.num_hidden_layers
    assert model.drafter_decl.checkpoint_dir is not None


def test_a_drafting_deployment_builds_its_specs_handles_and_digests(model):
    """What every process runs at startup on the declarations: the serving specs, a node's handles, and the digests
    the conductor, the API server and the workers compare."""
    deployment = yaml.safe_load(DSPARK_CONFIG.read_text())
    specs = serving_resources(model, deployment)
    kv = next(spec for spec in specs if spec.resource_key == KV_CACHE)
    assert kv.config.max_num_pages == deployment["resources"][KV_CACHE]["max_num_pages"]
    joined = model.drafter_decl.needs.kv
    assert kv.config.layer_sets[joined.name] == LayerSetSlot(model.config.num_hidden_layers, joined.num_layers)
    handles = node_handles(model, LLM_NODE, {spec.resource_key: _Stub() for spec in specs})
    assert set(handles) == {KV_CACHE, SAMPLER}, "a Draft has no handle"
    digests = declaration_digests(model.declare_state(), model.kernel_settings())
    assert digests.keys() == {KV_CACHE, SAMPLER, "draft", "kernel_settings()"}
    assert digests == declaration_digests(model.declare_state(), model.kernel_settings())
