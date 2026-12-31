"""A node's captured batch sizes end at the first that holds the requests the deployment can run on it at once. A
larger graph would take memory and boot time, and no step would replay it."""
from types import SimpleNamespace

import pytest
import torch

from mstar.communication.tensors import LocalTransferEngine
from mstar.distributed.communication import WorkerParallelGroups
from mstar.engine import engine as engine_mod
from mstar.engine.accelerator_graph_config import BatchedAcceleratorGraphConfig
from mstar.engine.accelerator_graph_runner import AcceleratorGraphBucket, AcceleratorGraphRunner
from mstar.engine.engine import Engine
from mstar.engine.resources.kv.bounded import BoundedKVConfig, SinkWindow
from mstar.engine.resources.kv.bounded.manager import BoundedKVManager
from mstar.engine.resources.kv.config import RingKVConfig, RingKVLayerConfig
from mstar.engine.resources.kv.ring import RingKVManager
from mstar.engine.resources.kv.transfer import TransferEngineInfo
from mstar.engine.resources.recurrent import RecurrentStatePool
from mstar.engine.resources.step import BucketKey
from mstar.engine.state import Entry, TensorType, Value
from mstar.engine.state.adapters import build_specs
from mstar.graph.base import GraphNode
from mstar.model.qwen3.submodules import Qwen3LMSubmodule
from mstar.model.submodule_base import ARNodeInputs, NodeSubmodule
from mstar.testing_utils.model import make_model
from mstar.utils import knobs
from mstar.worker.engine_manager import EngineManager


def _captured_sizes(max_requests, drafter=None, step_tokens=lambda walk, rows: None):
    """walk -> the batch sizes a Qwen3 node captures."""
    llm = Qwen3LMSubmodule(None, SimpleNamespace(stop_token_ids=(1,)), drafter=drafter)
    runner = AcceleratorGraphRunner(
        submodule_name="LLM", submodule=llm, resources={}, step_runner=None, device=torch.device("cpu"),
        autocast_dtype=None, joint_comm_group=SimpleNamespace(world_size=1), num_slots=1, head_shards=1,
        max_requests=max_requests, step_tokens=step_tokens,
    )
    return {config.capture_graph_walk: config.capture_batch_sizes for config in runner.capture_configs}, runner


@pytest.mark.parametrize(("max_requests", "decode", "mixed"), [
    (None, 256, 384), (256, 256, 256), (100, 128, 128), (1, 1, 4),
])
def test_the_ladders_end_at_the_requests_a_node_can_run(max_requests, decode, mixed):
    sizes, runner = _captured_sizes(max_requests)
    assert (sizes["decode"][-1], sizes["mixed"][-1]) == (decode, mixed)
    assert runner.max_batch_size_for("decode") == decode, "a full step would be split"


def test_a_deployment_can_ask_for_decode_steps_of_512_requests():
    knobs.configure({"decode_step_requests": 512})
    try:
        sizes, _ = _captured_sizes(None)
    finally:
        knobs.configure(None)
    assert (sizes["decode"][-1], sizes["mixed"][-1]) == (512, 512)


def _capture(runner, walk, sizes):
    (config,) = [config for config in runner.capture_configs if config.capture_graph_walk == walk]
    runner._buckets.update({BucketKey(walk, bs, bs): AcceleratorGraphBucket(config, 0) for bs in sizes})


@pytest.mark.parametrize(("captured", "cap"), [
    ([1, 2, 4, 8, 16, 32, 64, 128], 128), ([1, 2, 4, 8, 16, 32, 64], 64), ([1, 2, 4, 8, 16, 32], 256), ([], 256),
])
def test_a_decode_step_holds_no_more_requests_than_the_largest_size_captured(captured, cap):
    """Boot leaves out the sizes it has no memory for. On Qwen3-8B, 256 chats got 7,400 to 8,300 tokens a second in
    eager steps, 13,300 over graphs of 128 and 9,100 over graphs of 64, but only 5,500 over graphs of 32."""
    _, runner = _captured_sizes(None)
    _capture(runner, "decode", captured)

    assert runner.max_batch_size_for("decode") == cap


def test_a_walk_whose_configs_are_all_blocked_has_no_cap():
    _, runner = _captured_sizes(None)
    _capture(runner, "decode", [1, 2, 4])
    runner._blocked_configs = set(range(len(runner.capture_configs)))

    assert runner.max_batch_size_for("decode") is None


def test_a_batch_is_captured_only_if_every_key_of_its_walk_has_it():
    """A verify step planned ahead can come under any of them, and one without a graph reads the host's lengths."""
    captured = {(None, 8), ("wide", 4)}
    runner = SimpleNamespace(
        _capture_configs=[
            SimpleNamespace(replay_graph_walks={"verify"}, additional_key_info=key) for key in (None, "wide", "blocked")
        ],
        _blocked_configs={2},
        select_batched_bucket=lambda walk, bs, key: (key, bs) if (key, bs) in captured else None,
    )
    assert not AcceleratorGraphRunner.captures_batch(runner, "verify", 8)
    captured.add(("wide", 8))
    assert AcceleratorGraphRunner.captures_batch(runner, "verify", 8)


def test_a_mixed_step_can_hold_a_prompt_beside_every_decode_row_whatever_was_captured():
    """A prompt joins a mixed step only while its decode rows are under the cap, so with a lower one it would wait for
    chats to finish."""
    _, runner = _captured_sizes(None)
    _capture(runner, "decode", [1, 16, 128])
    _capture(runner, "mixed", [4, 16, 64])

    assert runner.max_batch_size_for("mixed") == 384 > runner.max_batch_size_for("decode") == 128


@pytest.mark.parametrize(("ladder", "decode"), [([1, 64, 128, 256], 128), ([256], 256)])
def test_a_node_that_verifies_drafts_runs_128_rows_a_step(monkeypatch, ladder, decode):
    """Qwen3-8B with EAGLE-3 drafts writes as many tokens a second at 128 rows as at 512. A deployment's own ladder
    keeps at least one size."""
    monkeypatch.setattr(Qwen3LMSubmodule, "DECODE_CAPTURE_BATCH_SIZES", ladder)
    sizes, _ = _captured_sizes(None, drafter=SimpleNamespace(k=3, taps=(), carries=()))

    assert sizes["decode"][-1] == decode


def test_mixed_steps_follow_a_deployments_own_decode_ladder(monkeypatch):
    monkeypatch.setattr(Qwen3LMSubmodule, "DECODE_CAPTURE_BATCH_SIZES", [1, 16, 32])
    sizes, _ = _captured_sizes(None)

    assert sizes["mixed"] == [4, 16, 64], "no step holds more than 32 decode rows and a prompt"


def test_the_token_ladders_are_cut_for_the_batches_left():
    """A step's token budget grows with its rows, so one cut for 512 rows would keep token sizes no step reaches."""
    widest = []
    _captured_sizes(100, step_tokens=lambda walk, rows: widest.append(rows))

    assert max(widest) == 128


STATE = Value("seed", nodes={"LLM"}, layers={0}, entry=Entry({"x": TensorType((2,), dtype=torch.float32)}))


def _pool(max_slots, labels=("main",)):
    (spec,) = build_specs([STATE], kernel_settings={"seed": {"max_slots": max_slots}})
    spec.config.labels = labels
    return RecurrentStatePool(torch.device("cpu"), spec.config)


def _bounded(max_slots):
    return BoundedKVManager(BoundedKVConfig(
        num_layers=1, num_heads=1, head_dim=1, rows_per_request=1, max_source_len=0, retention=SinkWindow(0, 1),
        max_slots=max_slots, dtype=torch.float32,
    ), torch.device("cpu"))


def _ring(num_sessions):
    layer = RingKVLayerConfig(ring_frames=1, ring_buckets=1, pinned_dilation=1)
    return RingKVManager(RingKVConfig(
        num_layers=1, num_kv_heads=1, head_dim=1, tokens_per_frame=128, layers=(layer,), num_sessions=num_sessions,
    ), "ring", torch.device("cpu"))


@pytest.mark.parametrize(("cap", "resources", "most"), [
    (None, {}, None),
    (64, {}, 64),
    (None, {"state": _pool(129)}, 128),
    (64, {"state": _pool(129)}, 64),
    (None, {"state": _pool(129, ("cond", "uncond"))}, 64),
    (None, {"state": _pool(129), "window": _bounded(6)}, 6),
    (None, {"frames": _ring(3)}, 3),
])
def test_a_node_runs_no_more_requests_than_the_deployment_admits_or_its_state_slots_hold(cap, resources, most):
    engine = Engine(graph_runtime=None, max_concurrent_requests=cap)
    assert engine._max_requests(resources) == most


class _Node(NodeSubmodule):
    """Captures decode steps of up to eight rows."""

    def get_accelerator_graph_configs(self, device, tp_world_size=1):
        row = ARNodeInputs(input_ids=torch.zeros(1, dtype=torch.long), input_seq_len=1)
        return [BatchedAcceleratorGraphConfig(
            capture_graph_walk="decode", single_request_inputs=row, capture_batch_sizes=[1, 2, 4, 8],
        )]

    def prepare_inputs(self, *args, **kwargs):
        raise NotImplementedError

    def forward(self, *args, **kwargs):
        raise NotImplementedError


@pytest.mark.parametrize(("config", "sizes"), [
    ({}, [1, 2, 4, 8]),
    ({"max_concurrent_requests": 2}, [1, 2]),
    ({"resources": {"seed": {"max_slots": 5}}}, [1, 2, 4]),
])
def test_boot_reads_the_limits_from_the_serving_config(monkeypatch, config, sizes):
    built = []
    monkeypatch.setattr(
        engine_mod, "AcceleratorGraphRunner",
        lambda *args, **kwargs: built.append(AcceleratorGraphRunner(*args, **kwargs)) or built[-1],
    )
    manager = EngineManager.build(
        node_names={"LLM"}, device=torch.device("cpu"),
        model_config={"node_groups": [{"node_names": ["LLM"], "ranks": [0]}], **config},
        parallel_groups=WorkerParallelGroups(num_workers=1, global_rank=0),
        transfer_engine_info=TransferEngineInfo(
            my_entity_id="e", my_session_id="s", transfer_engine=LocalTransferEngine("localhost"),
        ),
        model=make_model(
            declare_state=lambda: [STATE], get_submodule=lambda *args, **kwargs: _Node(),
            get_graph_walk_graphs=lambda: {"decode": GraphNode(name="LLM", input_names=[], outputs=[])},
        ),
        graph_runtime=SimpleNamespace(),
    )
    manager.engine.warmup()

    assert [config.capture_batch_sizes for config in built[0].capture_configs] == [sizes]
