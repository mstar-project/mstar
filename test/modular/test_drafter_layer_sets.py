"""A drafter's KV layers join its target's pool as a layer set
(`PagedKVConfig.join`, `drafter_resources`).

The expected values below (Qwen3 + DSpark) pin the pool's layout and its
fingerprint. Its prefix root names the drafter by its draft block's ``model``, here a
temporary path, so the test pins only that two builds agree on it.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from qwen3_cpu import draft_block, engine, make_model, patch_cpu, write_checkpoints

from mstar.engine.resources.draft.drafter import DrafterNeeds, drafter_resources
from mstar.engine.resources.kv.config import KVLayerSet, KVSpec, PagedKVConfig
from mstar.engine.state.adapters import node_resources

# the KV tensor, its sizing, its page groups, its prefix identity and the drafter's first layer
EXPECTED = {
    "shape": [5, 512, 2, 4, 2, 16], "stride": [131072, 256, 128, 32, 16, 1],
    "num_units": 512, "request_pages": 511, "tokens_per_page": 4, "groups": [([0, 1, 2, 3, 4], 4)],
    "fingerprint": "4d9df2247faa7e8125bb0bc0599021b2a7a752085508aac3560508673cdff786",
    "first_layer": 3,
}


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    patch_cpu(monkeypatch)


def _facts(eng, first_layer: int) -> dict:
    kv = eng._resources["kv_cache"]
    config, tensor = kv.config, kv.kv_cache.tensor
    return {
        "shape": list(tensor.shape), "stride": list(tensor.stride()),
        "num_units": config.num_units, "request_pages": config.request_pages,
        "tokens_per_page": config.tokens_per_page,
        "groups": [(list(group.layers), group.page_size) for group in config.groups],
        "fingerprint": kv.fingerprint().hex(),
        "first_layer": first_layer,
    }


def test_a_dspark_drafters_pool_layout(tmp_path):
    target, dspark = write_checkpoints(tmp_path / "dspark")
    model = make_model(target, draft_block(dspark, 3))
    eng = engine(model, prefix_cache=True)
    drafter = eng._submodules["LLM"].submodule.drafter
    assert eng._resources["kv_cache"].config.layer_sets == {"target": (0, 3), "dspark": (3, 2)}
    assert _facts(eng, drafter.backbone.layers[0].self_attn.attend._layer_offset) == EXPECTED
    root = eng._resources["kv_cache"]._prefix_root
    assert root is not None and engine(model, prefix_cache=True)._resources["kv_cache"]._prefix_root == root
    # the drafter is in it: the same target without a draft block roots elsewhere
    assert engine(make_model(target), prefix_cache=True)._resources["kv_cache"]._prefix_root != root


@pytest.mark.parametrize("page_size", [32, 128])
def test_auto_on_rocm_runs_a_dspark_nodes_attentions_on_flashinfer(tmp_path, monkeypatch, page_size):
    """The target's attention and the drafter's own, through `AttentionManager.build`: AITER has no verify
    kernel, so AUTO on ROCm is FlashInfer over the verifying node's pool (`aiter_paged_refusal`), also at
    128-token pages, where a plain node's AUTO is AITER."""
    from mstar import platforms
    from mstar.engine.resources.attn import aiter as rocm_attn
    from mstar.engine.resources.attn.base import AttentionManager
    from mstar.engine.resources.attn.config import AttentionSpec
    from mstar.engine.resources.attn.flashinfer import FlashInferManager
    from mstar.engine.resources.base import EngineResourceInfo
    from mstar.platforms import RocmPlatform

    monkeypatch.setattr(platforms, "resolve_platform", RocmPlatform)
    monkeypatch.setattr(rocm_attn, "aiter_paged_unavailable_reason", lambda: None)
    monkeypatch.setattr(rocm_attn, "flashinfer_rocm_unavailable_reason", lambda: None)
    target, dspark = write_checkpoints(tmp_path)
    specs = {spec.resource_key: spec for spec in node_resources(make_model(target, draft_block(dspark, 3)))}
    attentions = [spec for spec in specs.values() if isinstance(spec, AttentionSpec)]
    assert len(attentions) == 2  # the target's and DSpark's
    built = {}
    for spec in attentions:
        pool = specs[spec.config.kv_cache]
        pool.apply_yaml_overrides(page_size=page_size)
        try:
            built[spec.resource_key] = type(AttentionManager.build(spec, EngineResourceInfo(
                device=torch.device("cpu"), compute_dtype=torch.bfloat16, dependencies={spec.config.kv_cache: pool},
            )))
        except ValueError as e:  # AITER's manager refuses the toy's head_dim 16
            built[spec.resource_key] = f"refused: {e}"
    # every spec's outcome first, so a failure names the drafter's attention as well as the target's
    assert built == {spec.resource_key: FlashInferManager for spec in attentions}


def test_a_page_size_set_after_the_join_keeps_every_drafter_layer_in_the_first_group(tmp_path):
    target, dspark = write_checkpoints(tmp_path)
    model = make_model(target, draft_block(dspark, 3))
    specs = {spec.resource_key: spec for spec in node_resources(model)}
    config = specs["kv_cache"].config
    # the serving config's `resources:` block applies after the model declared (and joined) its pool
    specs["kv_cache"].apply_yaml_overrides(page_size=8, max_num_pages=64)
    assert [list(group.layers) for group in config.groups] == [[0, 1, 2, 3, 4]]
    assert config.tokens_per_page == 8 and config.layer_sets["dspark"] == (3, 2)


def _pool(**kw) -> PagedKVConfig:
    return PagedKVConfig(num_layers=3, num_kv_heads=2, num_qo_heads=4, head_dim=16, max_seq_len=64, **kw)


def test_a_join_appends_the_layers_and_refuses_another_geometry_or_a_repeat():
    config = _pool()
    assert config.join(KVLayerSet("kv", "draft", 2, 2, 16)) == (3, 2)
    assert config.num_layers == 5 and [list(group.layers) for group in config.groups] == [[0, 1, 2, 3, 4]]
    with pytest.raises(ValueError, match="joined twice"):
        config.join(KVLayerSet("kv", "draft", 1, 2, 16))
    for heads, dim in ((4, 16), (2, 8)):
        with pytest.raises(ValueError, match="its own KV storage geometry is not supported"):
            _pool().join(KVLayerSet("kv", "other", 1, heads, dim))


def test_drafter_resources_needs_the_paged_pool_it_names():
    class _Decl:
        needs = DrafterNeeds(kv=KVLayerSet("kv", "draft", 1, 2, 16))

        def node_resources(self, nodes):
            return []

    from mstar.engine.resources.draft.config import DraftConfig

    config = DraftConfig.parse({"method": "dspark", "model": "m", "num_draft_tokens": 3})
    with pytest.raises(ValueError, match="doesn't declare"):
        drafter_resources([], _Decl(), {"LLM"}, config)
    paged = KVSpec(resource_key="kv", nodes={"LLM"}, config=_pool())
    (out,) = drafter_resources([paged], _Decl(), {"LLM"}, config)
    assert out.config.layer_sets["draft"] == (3, 1)


def test_a_drafter_reading_each_rows_following_token_names_the_pools_pages_a_page_ahead():
    """`ChunkBoundary.FOLLOWING`: the drafter's K/V at a page's last slot reads the next page's first token, so
    the prefix index names each page by the next page's key (`PagedKVConfig.names_ahead`). A recurrent pool's
    snapshots, keyed by page, don't follow that naming: refused."""
    from mstar.engine.resources.draft.config import DraftConfig
    from mstar.engine.resources.draft.drafter import ChunkBoundary
    from mstar.engine.resources.recurrent.config import (
        RecurrentBlockConfig,
        RecurrentStateConfig,
        RecurrentStateSpec,
    )

    def decl(boundary):
        return SimpleNamespace(
            needs=DrafterNeeds(kv=KVLayerSet("kv", "draft", 1, 2, 16), chunk_boundary=boundary),
            node_resources=lambda nodes: [],
        )

    config = DraftConfig.parse({"method": "dspark", "model": "m", "num_draft_tokens": 3})
    for boundary, ahead in ((ChunkBoundary.FOLLOWING, 1), (ChunkBoundary.NONE, 0)):
        paged = KVSpec(resource_key="kv", nodes={"LLM"}, config=_pool())
        (out,) = drafter_resources([paged], decl(boundary), {"LLM"}, config)
        assert out.config.names_ahead == ahead
    pool = RecurrentStateSpec(resource_key="state", nodes={"LLM"}, config=RecurrentStateConfig(
        num_layers=1, blocks={"state": RecurrentBlockConfig(shape=(3,), dtype=None)}, prefix_slots=1, kv_cache="kv",
    ))
    paged = KVSpec(resource_key="kv", nodes={"LLM"}, config=_pool())
    with pytest.raises(ValueError, match="recurrent pool"):
        drafter_resources([paged, pool], decl(ChunkBoundary.FOLLOWING), {"LLM"}, config)


def test_a_drafter_whose_layers_name_no_layer_set_is_refused_at_load(tmp_path, monkeypatch):
    """They would write the target's first layers."""
    from mstar.model.components.dspark.drafter import DSparkDrafter

    target, dspark = write_checkpoints(tmp_path)
    model = make_model(target, draft_block(dspark, 3))
    real = DSparkDrafter.bind_resources

    def forgetting_the_set(self, resources):
        for layer in self.backbone.layers:
            layer.self_attn._kv_layer_set = None
            layer.self_attn.bind_resources(resources)
        real(self, resources)

    monkeypatch.setattr(DSparkDrafter, "bind_resources", forgetting_the_set)
    with pytest.raises(RuntimeError, match="layer set 'dspark' .* holds 2 layers, and 0 attention layers declare it"):
        engine(model)
