"""A resource's storage dtype is its spec's, else its nodes' resolved dtype,
never the engine-wide one (CPU, mock submodules, built through EngineManager)."""
import types

import pytest
import torch

from mstar.communication.tensors import LocalTransferEngine
from mstar.distributed.communication import WorkerParallelGroups
from mstar.engine.precision import NodePrecision
from mstar.engine.resources import AttentionConfig, AttentionSpec, KVSpec
from mstar.engine.resources.attn.config import AttnBackend
from mstar.engine.resources.kv.config import PagedKVConfig
from mstar.engine.resources.kv.transfer import TransferEngineInfo
from mstar.engine.resources.sampler.config import SamplerSpec
from mstar.model.submodule_base import NodeSubmodule
from mstar.testing_utils.model import StubModel
from mstar.worker.engine_manager import EngineManager


class _Node(NodeSubmodule):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(2, 2)

    def prepare_inputs(self, *args, **kwargs):
        raise NotImplementedError

    def forward(self, *args, **kwargs):
        raise NotImplementedError


class _Model(StubModel):
    """What ``EngineManager.build`` reads off a model: one KV cache and its
    attention over ``nodes``."""

    def __init__(self, dtype, nodes, kv_dtype=None):
        self._dtype = dtype
        self._nodes = set(nodes)
        self._kv_dtype = kv_dtype

    def get_node_precision(self, node_name):
        # "inherit" runs in the model's dtype, "fp16" in its own, "opted_out" in none;
        # "autocast_only" keeps its build dtypes but autocasts in bf16, as GLM-5.2 does
        if node_name == "autocast_only":
            return NodePrecision(None, autocast=torch.bfloat16)
        dtype = {"inherit": self._dtype, "fp16": torch.float16, "opted_out": None}[node_name]
        return NodePrecision(dtype)

    def get_submodule(self, node_name, device="cpu", tp_group=None, precision=NodePrecision(None)):
        return _Node()

    def node_specs(self):
        kv = PagedKVConfig(
            num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=16,
            max_num_pages=2, page_size=8, dtype=self._kv_dtype,
        )
        return [
            KVSpec(resource_key="kv", nodes=self._nodes, config=kv),
            AttentionSpec(
                resource_key="attn", nodes=self._nodes,
                config=AttentionConfig(kv_cache="kv", backend=AttnBackend.FLASHINFER),
            ),
        ]


def _build(model, model_config=None) -> EngineManager:
    return EngineManager.build(
        node_names=model._nodes,
        device=torch.device("cpu"),
        model_config={
            "node_groups": [{"node_names": sorted(model._nodes), "ranks": [0]}],
            **(model_config or {}),
        },
        parallel_groups=WorkerParallelGroups(num_workers=1, global_rank=0),
        transfer_engine_info=TransferEngineInfo(
            my_entity_id="test", my_session_id="test",
            transfer_engine=LocalTransferEngine("test"),
        ),
        model=model,
        graph_runtime=types.SimpleNamespace(get_rid_string=str),
    )


def _build_hosting(model, hosted, placed) -> EngineManager:
    """This worker hosts ``hosted`` of the nodes the deployment places."""
    return EngineManager.build(
        node_names=set(hosted),
        device=torch.device("cpu"),
        model_config={"node_groups": [{"node_names": sorted(placed), "ranks": [0]}]},
        parallel_groups=WorkerParallelGroups(num_workers=1, global_rank=0),
        transfer_engine_info=TransferEngineInfo(
            my_entity_id="test", my_session_id="test",
            transfer_engine=LocalTransferEngine("test"),
        ),
        model=model,
        graph_runtime=types.SimpleNamespace(get_rid_string=str),
    )


def _dtypes(model, model_config=None) -> tuple[torch.dtype, torch.dtype]:
    """The KV pages' dtype and the dtype attention is planned in."""
    manager = _build(model, model_config)
    try:
        resources = manager.engine._resources
        return resources["kv"].kv_cache.tensor.dtype, resources["attn"]._dtype
    finally:
        manager.shutdown()


def test_fp32_node_with_bf16_kv_spec_allocates_bf16_pages():
    # attention follows the pages, not the node's fp32
    assert _dtypes(_Model(torch.float32, {"inherit"}, kv_dtype=torch.bfloat16)) == (
        torch.bfloat16, torch.bfloat16,
    )


def test_node_dtype_not_engine_dtype_is_the_fallback():
    assert _dtypes(_Model(torch.bfloat16, {"fp16"})) == (torch.float16, torch.float16)


def test_yaml_sets_the_kv_dtype_per_resource_key():
    config = {"resources": {"kv": {"dtype": "bfloat16"}}}
    assert _dtypes(_Model(torch.float32, {"inherit"}), config) == (
        torch.bfloat16, torch.bfloat16,
    )


def test_nodes_without_a_dtype_must_declare_one():
    with pytest.raises(ValueError, match=r"'kv' declares no dtype .* keep their build dtypes without autocast"):
        _build(_Model(torch.bfloat16, {"opted_out"}))
    # the model-wide None is no fallback either
    with pytest.raises(ValueError, match=r"'kv' declares no dtype"):
        _build(_Model(None, {"inherit"}))
    assert _dtypes(_Model(None, {"inherit"}, kv_dtype=torch.bfloat16)) == (
        torch.bfloat16, torch.bfloat16,
    )


def test_a_node_that_only_autocasts_gives_its_resources_the_autocast_dtype():
    assert _dtypes(_Model(None, {"autocast_only"})) == (torch.bfloat16, torch.bfloat16)


def test_shared_resource_with_mismatched_node_dtypes_errors():
    with pytest.raises(ValueError, match=r"'kv' declares no dtype .* different dtypes"):
        _build(_Model(torch.bfloat16, {"inherit", "fp16"}))
    assert _dtypes(_Model(torch.bfloat16, {"inherit", "fp16"}, kv_dtype=torch.float16)) == (
        torch.float16, torch.float16,
    )


def test_a_worker_resolves_a_shared_resource_from_nodes_it_does_not_host():
    # This worker hosts only "inherit" (bf16). Read from its local nodes alone, the cache
    # would be bf16 here and fp16 on the worker hosting "fp16", and pages would move between
    # the two in different dtypes.
    model = _Model(torch.bfloat16, {"inherit", "fp16"})
    with pytest.raises(ValueError, match=r"'kv' declares no dtype .* different dtypes"):
        _build_hosting(model, hosted={"inherit"}, placed={"fp16", "inherit"})


class _Sampling(_Model):
    """A sampler over ``nodes``: a resource no pages move between workers for."""

    def node_specs(self):
        return [SamplerSpec(resource_key="sampler", nodes=self._nodes, vocab_size=8)]


def test_a_resource_naming_a_node_no_group_places_still_loads():
    # the sampler names "fp16", which the deployment places nowhere, so it never runs
    manager = _build_hosting(_Sampling(torch.bfloat16, {"inherit", "fp16"}), hosted={"inherit"}, placed={"inherit"})
    try:
        assert "sampler" in manager.engine._resources, "a node that never runs has no precision to read"
    finally:
        manager.shutdown()
