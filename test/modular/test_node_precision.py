"""A node's precision policy: allocation and the load-time cast with fp32
islands, the YAML tighten/refuse rules, and the engine reading one policy for
load, resources and the autocast scope (CPU, mock submodules)."""
import types

import pytest
import torch

from mstar.communication.tensors import LocalTransferEngine
from mstar.distributed.communication import WorkerParallelGroups
from mstar.engine.precision import (
    NodePrecision,
    apply_loaded_precision,
    apply_precision,
    materialize,
)
from mstar.engine.resources import KVSpec
from mstar.engine.resources.kv.config import PagedKVConfig
from mstar.engine.resources.kv.transfer import TransferEngineInfo
from mstar.model.components.block_scaled import MXFP8, NVFP4
from mstar.model.components.fp8_linear import Fp8Linear
from mstar.model.components.quant_linear import QuantLinear
from mstar.model.submodule_base import NodeSubmodule
from mstar.testing_utils.model import StubModel
from mstar.worker.engine_manager import EngineManager


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 4)
        self.norm = torch.nn.LayerNorm(4)
        self.register_buffer("scale", torch.ones(4))
        self.register_buffer("index", torch.arange(4))


class _Node(NodeSubmodule):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([_Block(), _Block()])
        self.head = torch.nn.Linear(4, 2)

    def prepare_inputs(self, *args, **kwargs):
        raise NotImplementedError

    def forward(self, *args, **kwargs):
        raise NotImplementedError


# --- the policy itself ------------------------------------------------------------


def test_fp32_modules_and_their_children_stay_fp32():
    node = apply_precision(_Node(), NodePrecision(torch.bfloat16, fp32_modules=("blocks.*.norm", "head")))
    for block in node.blocks:
        assert block.proj.weight.dtype is torch.bfloat16
        assert block.scale.dtype is torch.bfloat16
        assert block.norm.weight.dtype is torch.float32
        # integer buffers are never cast
        assert block.index.dtype is torch.int64
    assert node.head.weight.dtype is torch.float32


def test_params_and_buffers_match_by_name_and_keep_their_identity():
    node = _Node()
    weight = node.blocks[0].proj.weight
    weight.weight_loader = "kept"
    apply_precision(node, NodePrecision(torch.bfloat16, fp32_modules=("blocks.0.proj.bias", "*.scale")))
    assert node.blocks[0].proj.weight is weight and weight.weight_loader == "kept"
    assert weight.dtype is torch.bfloat16
    assert node.blocks[0].proj.bias.dtype is torch.float32
    assert node.blocks[1].proj.bias.dtype is torch.bfloat16
    assert all(block.scale.dtype is torch.float32 for block in node.blocks)


def test_none_keeps_the_build_dtype_but_still_pins_islands():
    node = _Node().to(torch.float16)
    apply_precision(node, NodePrecision(None, fp32_modules=("head",), autocast=False))
    assert node.blocks[0].proj.weight.dtype is torch.float16
    assert node.head.weight.dtype is torch.float32


def test_materialize_allocates_in_the_final_dtype():
    with torch.device("meta"):
        node = _Node()
    node = materialize(node, NodePrecision(torch.bfloat16, fp32_modules=("head",)), "cpu")
    assert node.blocks[0].proj.weight.dtype is torch.bfloat16
    assert node.head.weight.dtype is torch.float32


def test_a_part_of_a_node_matches_the_globs_at_its_path():
    with torch.device("meta"):
        block = _Block()
    block = materialize(block, NodePrecision(torch.bfloat16, fp32_modules=("blocks.1.norm", "head")), "cpu", "blocks.1")
    assert block.norm.weight.dtype is torch.float32, "the glob names the block by its path in the node"
    assert block.proj.weight.dtype is torch.bfloat16


def test_a_glob_naming_the_part_itself_pins_all_of_it():
    with torch.device("meta"):
        block = _Block()
    block = materialize(block, NodePrecision(torch.bfloat16, fp32_modules=("blocks.1",)), "cpu", "blocks.1")
    assert {p.dtype for p in block.parameters()} == {torch.float32}, "the part's own path is a name the globs match"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA for peak memory")
def test_materialize_never_allocates_bf16_params_in_fp32():
    device = torch.device("cuda")
    with torch.device("meta"):
        node = torch.nn.Linear(4096, 4096, bias=False)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    materialize(node, NodePrecision(torch.bfloat16), device)
    peak = torch.cuda.max_memory_allocated(device) - before
    assert peak == 4096 * 4096 * 2


def test_a_tensor_loaded_narrower_than_its_policy_is_refused():
    node = _Node().to(torch.bfloat16)
    with pytest.raises(ValueError, match=r"head\.weight \(torch\.bfloat16, policy torch\.float32\)"):
        apply_loaded_precision(node, NodePrecision(torch.bfloat16, fp32_modules=("head",)))


# --- YAML -------------------------------------------------------------------------


class _Model(StubModel):
    """A model that declares each node's policy up front; an undeclared node
    gets ``Model``'s default."""

    def __init__(self, precisions, resources=()):
        self._precisions = precisions
        self._resources = list(resources)
        self.built_with = {}

    def get_node_precision(self, node_name):
        return self._precisions.get(node_name, NodePrecision(torch.bfloat16))

    def get_submodule(self, node_name, device="cpu", tp_group=None, precision=NodePrecision(None)):
        self.built_with[node_name] = precision
        return _Node()

    def node_specs(self):
        return self._resources


def _build(model, nodes, model_config=None) -> EngineManager:
    return EngineManager.build(
        node_names=set(nodes),
        device=torch.device("cpu"),
        model_config={
            "node_groups": [{"node_names": sorted(nodes), "ranks": [0]}],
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


def test_engine_reads_one_policy_for_load_resources_and_scope():
    kv = PagedKVConfig(num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=16, max_num_pages=2, page_size=8)
    model = _Model(
        {
            "llm": NodePrecision(torch.bfloat16, fp32_modules=("head",)),
            "encoder": NodePrecision(torch.float16, autocast=True),
            "codec": NodePrecision(None),
        },
        resources=[KVSpec(resource_key="kv", nodes={"llm"}, config=kv)],
    )
    manager = _build(model, {"llm", "encoder", "codec", "undeclared"})
    try:
        engine = manager.engine
        assert model.built_with == {name: engine._submodules[name].precision for name in model.built_with}
        llm = engine._submodules["llm"]
        assert engine._autocast_dtype_for("llm") is None
        assert llm.submodule.blocks[0].proj.weight.dtype is torch.bfloat16
        assert llm.submodule.head.weight.dtype is torch.float32
        # the resource inherits the param dtype even with autocast off
        assert engine._resources["kv"].kv_cache.tensor.dtype is torch.bfloat16
        assert engine._autocast_dtype_for("encoder") is torch.float16
        assert engine._submodules["encoder"].submodule.head.weight.dtype is torch.float16
        # None keeps the build dtype (float32 here) and runs without autocast
        assert engine._autocast_dtype_for("codec") is None
        assert engine._submodules["codec"].submodule.head.weight.dtype is torch.float32
        assert engine._autocast_dtype_for("undeclared") is None
    finally:
        manager.shutdown()


def test_yaml_node_block_reaches_the_build_and_the_policy():
    model = _Model({"llm": NodePrecision(torch.bfloat16)})
    config = {"nodes": {"llm": {"precision": {"param_dtype": "float32", "autocast": False}}}}
    manager = _build(model, {"llm"}, config)
    try:
        assert model.built_with["llm"] == NodePrecision(torch.float32, autocast=False)
        assert manager.engine._submodules["llm"].precision == NodePrecision(torch.float32, autocast=False)
    finally:
        manager.shutdown()


_UNROUNDED = 1 + 2**-10  # bf16 rounds it to 1


class _Loading(_Model):
    """Builds on meta and loads ``head`` with a value bf16 cannot hold."""

    def get_submodule(self, node_name, device="cpu", tp_group=None, precision=NodePrecision(None)):
        with torch.device("meta"):
            node = _Node()
        node = materialize(node, precision, device)
        node.head.weight.data.fill_(_UNROUNDED)
        return node


def test_a_yaml_fp32_island_loads_unrounded():
    model = _Loading({"llm": NodePrecision(torch.bfloat16)})
    manager = _build(model, {"llm"}, {"nodes": {"llm": {"precision": {"fp32_modules": ["head"]}}}})
    try:
        head = manager.engine._submodules["llm"].submodule.head.weight
        assert head.dtype is torch.float32
        assert torch.all(head == _UNROUNDED), "the island was loaded in bf16 and widened after"
    finally:
        manager.shutdown()


def test_nodes_sharing_a_module_must_agree():
    shared = torch.nn.Linear(4, 4)

    class _Sharing(_Model):
        def get_submodule(self, node_name, device="cpu", tp_group=None, precision=NodePrecision(None)):
            node = _Node()
            node.shared = shared
            return node

    agreeing = _Sharing({n: NodePrecision(torch.bfloat16, autocast=False) for n in ("a", "b")})
    _build(agreeing, {"a", "b"}).shutdown()
    clashing = _Sharing({
        "a": NodePrecision(torch.bfloat16, autocast=False),
        "b": NodePrecision(torch.bfloat16, fp32_modules=("shared",), autocast=False),
    })
    with pytest.raises(ValueError, match=r"shared\.weight of node 'a' and shared\.weight of node 'b' are one tensor"):
        _build(clashing, {"a", "b"})


def test_a_param_two_nodes_hold_under_different_modules_must_agree():
    # each node holds its own Linear, and the two share one weight
    weight = torch.nn.Parameter(torch.ones(4, 4))

    class _Tying(_Model):
        def get_submodule(self, node_name, device="cpu", tp_group=None, precision=NodePrecision(None)):
            node = _Node()
            node.tied = torch.nn.Linear(4, 4)
            node.tied.weight = weight
            return node

    clashing = _Tying({
        "a": NodePrecision(torch.bfloat16, fp32_modules=("tied",), autocast=False),
        "b": NodePrecision(torch.bfloat16, autocast=False),
    })
    with pytest.raises(ValueError, match=r"tied\.weight of node 'a' and tied\.weight of node 'b' are one tensor"):
        _build(clashing, {"a", "b"})


def test_quantized_tensors_survive_the_cast():
    # a tensor a quant pass (or a pre-quantized checkpoint) left in fp8 keeps its dtype
    node = _Node()
    node.blocks[0].proj.weight.data = node.blocks[0].proj.weight.data.to(torch.float8_e4m3fn)
    apply_precision(node, NodePrecision(torch.bfloat16))
    assert node.blocks[0].proj.weight.dtype is torch.float8_e4m3fn
    assert node.blocks[1].proj.weight.dtype is torch.bfloat16


def test_an_fp8_linears_block_scales_stay_fp32_under_a_bf16_policy():
    node = _Node()
    node.head = Fp8Linear(256, 128, (128, 128))
    apply_loaded_precision(node, NodePrecision(torch.bfloat16))
    assert node.head.weight.dtype is torch.uint8
    assert node.head.weight_scale_inv.dtype is torch.float32, "a bf16 scale would scale every block wrong"


def test_a_quantized_linears_tensors_keep_the_dtypes_their_format_made():
    # NVFP4 holds fp32 tensor scales, which a bf16 policy would otherwise cast like any fp32 buffer
    node = _Node()
    node.head = QuantLinear.from_linear(torch.nn.Linear(64, 16, dtype=torch.bfloat16), NVFP4)
    node.head.bias = node.head.bias.float()
    made = {name: getattr(node.head, name).dtype for name in NVFP4.buffers if getattr(node.head, name) is not None}
    assert node.head.quantized_tensors() == made and torch.float32 in made.values()
    apply_loaded_precision(node, NodePrecision(torch.bfloat16, fp32_modules=("blocks.*.norm",)))
    assert node.blocks[0].proj.weight.dtype is torch.bfloat16 and node.blocks[0].norm.weight.dtype is torch.float32
    assert node.head.bias.dtype is torch.bfloat16, "the bias isn't the format's, so the policy casts it"
    assert {name: getattr(node.head, name).dtype for name in made} == made, "a bf16 scale would scale every block wrong"


def test_a_quantized_tensor_cast_before_the_policy_is_refused():
    node = _Node()
    node.head = QuantLinear.from_linear(torch.nn.Linear(128, 16, dtype=torch.bfloat16), MXFP8)
    node.head.to(torch.bfloat16)  # a module-wide cast reaches float8 buffers too
    with pytest.raises(ValueError, match=r"head\.weight \(torch\.bfloat16, made torch\.float8_e4m3fn\)"):
        apply_loaded_precision(node, NodePrecision(torch.bfloat16))
