"""``PagedKVConfig.aux_planes``: per-token planes on the KV cache's pages."""

from __future__ import annotations

import sys

import pytest
import torch
import yaml

sys.path.insert(0, ".")

from mstar.engine.resources import Segment, StepContext
from mstar.engine.resources.kv import manager as manager_mod
from mstar.engine.resources.kv.cache import KVCache
from mstar.engine.resources.kv.config import AuxPlanes, KVLayout, KVStep, PagedKVConfig
from mstar.engine.resources.kv.format import Fp8KV, KVFormatName, KVQuant, PlainKV
from mstar.engine.resources.kv.manager import KVManager

PAGE_SIZE = 4
WIDTH = 3


class _StubTransferManager:
    def __init__(self, transfer_engine_info, kv_cache, **kwargs):
        del transfer_engine_info, kv_cache, kwargs

    def cleanup(self):
        pass

    def remove_request(self, request_id):
        del request_id


@pytest.fixture(autouse=True)
def _stub_transfer(monkeypatch):
    monkeypatch.setattr(manager_mod, "KVTransferManager", _StubTransferManager)


def _config(**kwargs) -> PagedKVConfig:
    return PagedKVConfig(
        num_layers=2, num_kv_heads=1, head_dim=6, max_seq_len=8 * PAGE_SIZE, max_num_pages=8,
        page_size=PAGE_SIZE, layout=KVLayout.MLA, kv_lora_rank=4, qk_rope_head_dim=2,
        aux_planes={"idx": AuxPlanes(num_layers=2, width=WIDTH)}, **kwargs,
    )


def _manager(needs_remote_transfer: bool = False, **kwargs) -> KVManager:
    return KVManager(
        cfg=_config(**kwargs), name="kv", joint_comm_group=None, transfer_engine_info=None,
        device=torch.device("cpu"), dtype=torch.float32,
        needs_remote_transfer=needs_remote_transfer,
    )


def _ctx() -> StepContext:
    return StepContext(request_ids=("r",), graph_walk="decode", slot=0, capture=False)


def _step(mgr: KVManager, span: int):
    step = KVStep(segments=(Segment("r", "main", span),))
    assert mgr.admit(step, _ctx()).ok
    out = mgr.plan(step, _ctx())
    mgr.commit(step, _ctx())
    return out["main"].views[0]


def test_write_aux_lands_at_the_steps_kv_slots():
    mgr = _manager()
    mgr.ingest_request("r")
    view = _step(mgr, 6)  # two pages
    rows = torch.arange(6 * WIDTH, dtype=torch.float32).view(6, WIDTH)
    mgr.write_kv(torch.ones(6, 6), None, layer_idx=1)
    mgr.write_aux("idx", rows, layer_idx=1)
    # token t's KV and aux row both sit at its page t // PAGE_SIZE, offset t % PAGE_SIZE
    for t in range(6):
        page = view.page_idxs[t // PAGE_SIZE]
        assert torch.equal(mgr.aux_view("idx", 1)[page, t % PAGE_SIZE], rows[t])
        assert torch.equal(mgr.layer_view(1)[page, t % PAGE_SIZE], torch.ones(6))
    assert not mgr.aux_view("idx", 0).any()


def test_page_copies_carry_the_aux_planes():
    cache = KVCache(_config(), torch.device("cpu"), format=PlainKV(torch.float32))
    cache.aux["idx"].normal_()
    cache.tensor.normal_()
    want = cache.aux["idx"][:, 2].clone()
    cache.copy_pages([2], [5])
    assert torch.equal(cache.aux["idx"][:, 5], want)
    cache.copy_slots(3, 6, end=2)
    assert torch.equal(cache.aux["idx"][:, 6, :2], cache.aux["idx"][:, 3, :2])
    assert not torch.equal(cache.aux["idx"][:, 6, 2:], cache.aux["idx"][:, 3, 2:])
    # an MLA page is [token, latent]: whole latents of the first tokens, not their first columns
    assert torch.equal(cache.tensor[:, 6, :2], cache.tensor[:, 3, :2])
    assert not torch.equal(cache.tensor[:, 6, 2:], cache.tensor[:, 3, 2:])


def test_offload_refuses_aux_planes():
    with pytest.raises(ValueError, match="aux_planes"):
        _manager(cpu_offload_pages=4)


def test_a_pool_another_instance_reads_refuses_aux_planes_at_startup():
    """A P/D placement would otherwise start and fail on its first retrieve."""
    with pytest.raises(ValueError, match="aux_planes"):
        _manager(needs_remote_transfer=True)


# prefill and decode on two instances of eight ranks each
PREFILL_DECODE = [
    {"node_names": ["LLM"], "ranks": list(range(8)), "tp_size": 8, "graph_walks": ["prefill"]},
    {"node_names": ["LLM"], "ranks": list(range(8, 16)), "tp_size": 8, "graph_walks": ["decode"]},
]
# two replicas of eight ranks, each serving a request's every walk
REPLICAS = [{"node_names": ["LLM"], "ranks": list(range(16)), "tp_size": 8, "graph_walks": ["prefill", "decode"]}]


@pytest.mark.parametrize(
    "node_groups", [None, REPLICAS, PREFILL_DECODE], ids=["as_shipped", "replicas", "prefill_decode"],
)
def test_the_long_context_glm_pool_is_refused_only_where_another_instance_reads_it(node_groups, tmp_path):
    """GLM-5.2's long-context deployment, placed as shipped on one TP group or on two replicas, builds its KV pool
    with the index keys on its pages: the parallel config the conductor hands its workers tells the engine no other
    instance reads it, since a request runs on one replica. Prefill and decode on two instances would retrieve a
    request's KV across them, and a retrieve can't move the index keys, so that placement is refused when the pool
    is built."""
    from test_glm_configs import LONG
    from test_glm_configs import _config as glm_config

    from mstar.distributed.communication import GlobalParallelConfig
    from mstar.engine.resources import apply_yaml_overrides
    from mstar.engine.resources.base import EngineResourceInfo, build_resource
    from mstar.engine.state.adapters import node_resources
    from mstar.model.glm52.config import KV
    from mstar.model.glm52.glm52_model import Glm52Model

    config = glm_config("glm52_tp8.yaml", (LONG,))
    if node_groups is not None:
        config["node_groups"] = node_groups
    path = tmp_path / "deployment.yaml"
    path.write_text(yaml.safe_dump(config))
    # the checkpoint's shapes over two layers, so the pool is small
    model = Glm52Model("", tokenizer_mode="byte", num_hidden_layers=2, **config["model_kwargs"])
    worker_graphs = model.get_worker_graphs(str(path))
    # the conductor's numbering, and what the engine asks of the worker's groups for each resource
    ranks = sorted({rank for wg in worker_graphs for rank in wg.ranks})
    groups = GlobalParallelConfig(dict(enumerate(worker_graphs)), [f"worker_{rank}" for rank in ranks])
    local = {node for wg in worker_graphs if 0 in wg.ranks for node in wg.section.get_nodes()}
    specs = node_resources(model)
    # a few pages, which the refusal doesn't read
    apply_yaml_overrides(specs, {"resources": {KV: {"max_num_pages": 4, "page_size": 8}}})
    spec = next(spec for spec in specs if spec.resource_key == KV)
    assert spec.config.aux_planes
    remote = groups.per_worker_config["worker_0"].resource_needs_remote_transfer(spec.nodes, spec.nodes & local)
    info = EngineResourceInfo(
        device=torch.device("cpu"), compute_dtype=torch.float32, needs_remote_transfer=remote,
        nodes=frozenset(spec.nodes & local),
    )
    if node_groups is not PREFILL_DECODE:
        assert not remote
        assert build_resource(spec, info).config.aux_planes == spec.config.aux_planes
    else:
        assert remote
        with pytest.raises(ValueError, match="a retrieve can't move its aux_planes"):
            build_resource(spec, info)


def test_a_retrieve_refuses_aux_planes():
    """Moving pages from another instance would leave the aux planes behind."""
    from mstar.communication.tensors import LocalTransferEngine
    from mstar.engine.resources.kv.transfer import KVTransferManager, TransferEngineInfo

    cache = KVCache(_config(), torch.device("cpu"), format=PlainKV(torch.float32))
    info = TransferEngineInfo(my_entity_id="w0", my_session_id="w0",
                              transfer_engine=LocalTransferEngine("localhost"))
    transfer = KVTransferManager(info, cache, resource_key="kv", needs_remote_transfer=False)
    with pytest.raises(NotImplementedError, match="aux planes"):
        transfer.start_async_retrieve(0, 4, [1], [2], kv_transfer_info=None)


def test_a_pool_with_aux_planes_refuses_a_quantized_format():
    """`write_aux` stores each plane with no scale, so its values would land in e4m3 pages unscaled."""
    cfg = PagedKVConfig(num_layers=2, num_kv_heads=1, head_dim=8, max_seq_len=8 * PAGE_SIZE, max_num_pages=8,
                        page_size=PAGE_SIZE, aux_planes={"idx": AuxPlanes(num_layers=2, width=WIDTH)})
    quant = KVQuant(KVFormatName.FP8_E4M3FN, "unit", torch.ones(2, 1), torch.ones(2, 1), path=None)
    with pytest.raises(ValueError, match=r"aux planes \['idx'\] are written with no scale .* not fp8_e4m3fn"):
        KVCache(cfg, torch.device("cpu"), format=Fp8KV(quant, 1, 0, torch.device("cpu"), 1))
