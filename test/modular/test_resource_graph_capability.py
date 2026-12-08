
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from mstar.engine import accelerator_graph_runner as agr
from mstar.engine.accelerator_graph_config import (
    BatchedAcceleratorGraphConfig,
    PiecewiseBatchedConfig,
)
from mstar.engine.accelerator_graph_runner import (
    AcceleratorGraphRunner,
    PiecewiseAcceleratorGraphRunner,
    blocked_capture_resources,
    fail_if_graphs_required,
)
from mstar.model.submodule_base import NodeInputs
from mstar.testing_utils.resource import make_resource


@pytest.mark.parametrize("device_type", ["cpu", "cuda", "xpu"])
def test_resource_owns_kernel_capture_support(device_type):
    from mstar.engine.resources.attn.cross import FlashInferCrossManager
    from mstar.engine.resources.attn.dense import DenseAttentionManager
    from mstar.engine.resources.attn.flashinfer import FlashInferManager
    from mstar.engine.resources.attn.ragged.flashinfer import FlashInferRaggedManager
    from mstar.engine.resources.linear_attn.gdn import GDNManager
    from mstar.engine.resources.linear_attn.mamba2 import Mamba2Manager
    from mstar.engine.resources.sampler.resource import SamplerResource

    if device_type == "cuda":
        for cls in (FlashInferManager, FlashInferRaggedManager,
                    FlashInferCrossManager, GDNManager, Mamba2Manager):
            resource = object.__new__(cls)
            resource._device = torch.device(device_type)
            assert resource.can_capture()
    sampler = object.__new__(SamplerResource)
    sampler._device = torch.device(device_type)
    assert sampler.can_capture() is (device_type != "cpu")
    assert not object.__new__(DenseAttentionManager).can_capture()


def _runner(resource, piecewise: bool, batch_sizes=(1, 2), walks=("decode",), step_tokens=lambda walk, rows: None):
    """A runner over one config of two buckets, batch sizes 1 and 2, whose step is ``resource``'s alone; with its
    step declaration and step runner. A whole-forward one has a config per walk of ``walks``, and the scheduler's
    ``step_tokens``."""
    step = SimpleNamespace(steps={"attention": object()}, state={})
    declare = Mock(return_value=step)
    step_runner = Mock()
    if piecewise:
        config = PiecewiseBatchedConfig(
            seq_len=4, capture_batch_sizes=list(batch_sizes), declare_step=declare,
            capture_fn=lambda **kwargs: None, make_static_inputs=lambda shape: {},
        )
        runner = PiecewiseAcceleratorGraphRunner(
            label="blocks", config=config, resources={"attention": resource},
            step_runner=step_runner, device=torch.device("cpu"),
            autocast_dtype=None, num_slots=2,
        )
    else:
        configs = [
            BatchedAcceleratorGraphConfig(
                capture_graph_walk=walk, capture_batch_sizes=list(batch_sizes),
                single_request_inputs=NodeInputs(tensor_inputs={}, input_seq_len=1),
            )
            for walk in walks
        ]
        submodule = SimpleNamespace(
            get_accelerator_graph_configs=lambda *args: configs, declare_step=declare,
            compiled_entries_per_shape=1,
        )
        runner = AcceleratorGraphRunner(
            submodule_name="llm", submodule=submodule, resources={"attention": resource},
            step_runner=step_runner, device=torch.device("cpu"), autocast_dtype=None,
            joint_comm_group=SimpleNamespace(world_size=1), num_slots=2, head_shards=1,
            step_tokens=step_tokens,
        )
    return runner, declare, step_runner


@pytest.mark.parametrize("piecewise", [False, True])
@pytest.mark.parametrize("can_capture", [False, True])
def test_resource_capability_filters_recipes_and_preserves_strict_mode(
    monkeypatch, caplog, piecewise, can_capture,
):
    resource = make_resource(can_capture=lambda: can_capture)
    runner, declare, step_runner = _runner(resource, piecewise)

    specs = runner.prepare_for_capture()
    assert bool(specs) is can_capture
    assert runner.prepare_for_capture() is specs
    if can_capture:
        step_runner.build_accelerator_graph_buffers.assert_called_once()
        missing = runner.dropped_shapes if piecewise else runner.dropped_buckets
        assert not missing
    else:
        step_runner.build_accelerator_graph_buffers.assert_not_called()
        step_runner.ingest_capture_row.assert_not_called()
        assert declare.call_count == 1, "capability is checked once per recipe"
        assert "resources cannot capture: ['attention']" in caplog.text
        missing = runner.dropped_shapes if piecewise else runner.dropped_buckets
        assert len(missing) == 2
        monkeypatch.setenv("MSTAR_REQUIRE_ACCELERATOR_GRAPHS", "1")
        with pytest.raises(RuntimeError, match="accelerator graphs are required"):
            fail_if_graphs_required([str(bucket) for bucket in missing])


def _runner_logs(caplog) -> list[tuple[str, str]]:
    return [(r.levelname, r.getMessage()) for r in caplog.records if r.name == "mstar.engine.accelerator_graph_runner"]


@pytest.mark.parametrize("piecewise", [False, True])
def test_a_bucket_a_resource_refuses_runs_eagerly_while_the_rest_of_its_config_captures(caplog, piecewise):
    """`can_capture_step` is asked per bucket. A resource that can't run the two-row bucket in a graph leaves it
    to run eagerly, with one warning, while the config's one-row bucket captures, so the config still replays its
    walk and caps its batch. The refused bucket keeps its buffers and is warmed up (its peak counts toward the
    floor); `warmup_and_capture` skips it (test_accelerator_graph_capture)."""
    resource = make_resource(can_capture_step=lambda step, spec=None: spec is None or spec.bucket.bs < 2)
    runner, _, step_runner = _runner(resource, piecewise)

    with caplog.at_level("WARNING", logger="mstar.engine.accelerator_graph_runner"):
        specs = runner.prepare_for_capture()

    if piecewise:
        assert {(shape.bs, shape.total_tokens) for shape in specs} == {(1, 4), (2, 8)}
        assert runner._refused == {(2, 8)} and not runner.dropped_shapes
    else:
        assert {spec.bucket.bs for spec in specs} == {1, 2}
        assert {bucket.bs for bucket in runner._refused} == {2} and not runner.dropped_buckets
        assert runner.max_batch_size_for("decode") == 2 and runner.captures_walk("decode")
    step_runner.build_accelerator_graph_buffers.assert_called_once()
    logs = _runner_logs(caplog)
    assert len(logs) == 1 and logs[0][0] == "WARNING", logs
    what = "shapes eagerly, (bs, total_tokens) [(2, 8)]" if piecewise else "buckets eagerly, (bs, tokens) [(2, 2)]"
    assert f"runs 1 of its 2 {what}: resources cannot capture them: ['attention']" in logs[0][1], logs


@pytest.mark.parametrize("piecewise", [False, True])
def test_a_resource_sees_every_bucket_before_it_is_asked_about_any(piecewise):
    """A resource whose answer for one bucket reads the others (GDN's default captured-prefill bound) is given every
    bucket of the runner, of every config, once, before `can_capture_step` is asked about any, with the most tokens
    the scheduler gives a step that replays each (`replayed_step_tokens`: its walk's at the config's widest batch;
    none a piecewise runner knows). Here it refuses all but the smallest it was given."""
    calls = []

    def note(specs, step_tokens):
        calls.append(("note", sorted({(spec.bucket.graph_walk, spec.bucket.bs, step_tokens(spec)) for spec in specs})))

    def ask(step, spec=None):
        calls.append(("ask", None if spec is None else spec.bucket.bs))
        noted = [c[1] for c in calls if c[0] == "note"]
        return spec is None or (bool(noted) and spec.bucket.bs == min(bs for _, bs, _ in noted[-1]))

    resource = make_resource(can_capture_step=ask, note_capture_buckets=note)
    runner, _, _ = _runner(
        resource, piecewise, batch_sizes=(1, 2, 4), walks=("decode", "verify_draft"),
        step_tokens=lambda walk, rows: 100 * rows + len(walk),
    )
    runner.prepare_for_capture()

    noted = [(walk, bs, 100 * 4 + len(walk)) for walk in ("decode", "verify_draft") for bs in (1, 2, 4)]
    if piecewise:
        noted = [(agr.PIECEWISE_WALK, bs, None) for bs in (1, 2, 4)]
    assert calls[0] == ("note", sorted(noted)), calls
    assert [c for c in calls if c[0] == "note"] == [calls[0]], calls
    asked = sorted(c[1] for c in calls if c[0] == "ask" and c[1] is not None)
    assert asked == ([1, 2, 4] if piecewise else [1, 1, 2, 2, 4, 4]), calls
    refused = runner._refused if piecewise else {(bucket.graph_walk, bucket.bs) for bucket in runner._refused}
    assert refused == (
        {(2, 8), (4, 16)} if piecewise else {(walk, bs) for walk in ("decode", "verify_draft") for bs in (2, 4)}
    ), refused


@pytest.mark.parametrize("piecewise", [False, True])
@pytest.mark.parametrize("batch_sizes", [(1, 2), (1, 2, 2)])
def test_a_config_whose_every_bucket_a_resource_refuses_still_warms_up_and_caps_its_batch(
    caplog, piecewise, batch_sizes,
):
    """A resource that takes the config's step but refuses each of its buckets (GDN at
    ``max_captured_prefill_tokens: 0``, which refuses every prefill bucket) leaves the config whole, as one
    refused bucket does: every bucket keeps its buffers and is warmed up, so its eager peak is sized, and runs
    eagerly, with one warning and no error, and the config still caps its walk's batch at what was sized. A batch
    size listed twice is one bucket."""
    resource = make_resource(can_capture_step=lambda step, spec=None: spec is None)
    runner, _, step_runner = _runner(resource, piecewise, batch_sizes)

    with caplog.at_level("WARNING", logger="mstar.engine.accelerator_graph_runner"):
        specs = runner.prepare_for_capture()

    step_runner.build_accelerator_graph_buffers.assert_called_once()
    logs = _runner_logs(caplog)
    assert len(logs) == 1 and logs[0][0] == "WARNING", logs
    what = "shapes eagerly, (bs, total_tokens) [(1, 4), (2, 8)]" if piecewise else (
        "buckets eagerly, (bs, tokens) [(2, 2), (1, 1)]"
    )
    assert f"runs 2 of its 2 {what}: resources cannot capture them: ['attention']" in logs[0][1], logs
    if piecewise:
        assert {(shape.bs, shape.total_tokens) for shape in specs} == {(1, 4), (2, 8)}
        assert runner._refused == {(1, 4), (2, 8)} and not runner.dropped_shapes
    else:
        assert {spec.bucket.bs for spec in specs} == {1, 2}
        assert {bucket.bs for bucket in runner._refused} == {1, 2} and not runner.dropped_buckets
        assert runner.max_batch_size_for("decode") == 2 and runner.captures_walk("decode")


@pytest.mark.parametrize("piecewise", [False, True])
def test_a_config_whose_step_a_resource_refuses_is_dropped_whole(caplog, piecewise):
    """A resource that refuses the config's step itself (KDA's prefill on the torch reference) refuses the config,
    whatever it would say of each bucket: it is dropped with one error, asked over one step, and nothing is built
    or warmed up for it, nor does it cap its walk's batch."""
    resource = make_resource(can_capture_step=lambda step, spec=None: spec is not None)
    runner, declare, step_runner = _runner(resource, piecewise)

    with caplog.at_level("WARNING", logger="mstar.engine.accelerator_graph_runner"):
        assert not runner.prepare_for_capture()

    step_runner.build_accelerator_graph_buffers.assert_not_called()
    assert declare.call_count == 1
    logs = _runner_logs(caplog)
    assert len(logs) == 1 and logs[0][0] == "ERROR", logs
    assert "resources cannot capture: ['attention']" in logs[0][1]
    assert len(set(runner.dropped_shapes if piecewise else runner.dropped_buckets)) == 2
    assert not runner._refused
    if not piecewise:
        assert runner.max_batch_size_for("decode") is None and not runner.captures_walk("decode")


def test_a_piecewise_shape_a_resource_refuses_is_warmed_to_size_it_and_never_captured(monkeypatch, caplog):
    """As `AcceleratorGraphRunner` does (test_capture_budget, test_accelerator_graph_capture): sizing warms the
    refused shape up in every slot and records its eager peak with no graph, and capture leaves it out, with no
    error, while the region's other shape captures (in every slot the region keeps)."""
    resource = make_resource(can_capture_step=lambda step, spec=None: spec is None or spec.bucket.bs < 2)
    runner, _, _ = _runner(resource, piecewise=True)
    backend = SimpleNamespace(set_device=lambda: None, is_available=lambda: True, graph_pool_handle=lambda: None)
    runner._graph_backend = backend
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (1 << 30, 1 << 31))
    warmed, sized, captured = [], [], []

    @contextmanager
    def fake_warmed(shape, slot, forwards):
        warmed.append((shape.bs, slot))
        yield SimpleNamespace(warm_outputs={}, static_inputs={}, peak=1 << 20, run=lambda: None)

    def fake_size_in_walk(walk, cost, kept_in_pool, capture, what, executable):
        sized.append(what)
        return cost._replace(graph=1 << 20), False

    runner._warmed = fake_warmed
    runner._capture_one = lambda shape, slot, forwards: captured.append((shape.bs, slot))
    monkeypatch.setattr(agr, "_size_in_walk", fake_size_in_walk)

    costs = runner.size_captures()
    slots = range(runner._num_slots)
    assert sorted(warmed) == [(bs, slot) for bs in (1, 2) for slot in slots]
    assert sized == ["blocks bs=1 total_tokens=4"]
    assert {bucket.bs: cost.graph for bucket, cost in costs.items()} == {1: 1 << 20, 2: None}

    with caplog.at_level("WARNING", logger="mstar.engine.accelerator_graph_runner"):
        runner.warmup_and_capture({bucket for bucket, cost in costs.items() if cost.graph is not None})
    assert captured == [(1, slot) for slot in slots]
    assert runner.dropped_shapes == [(2, 8)]
    assert not [message for level, message in _runner_logs(caplog) if level == "ERROR"]

    # unsized (no capture plan to leave it out), the refusal alone keeps it out of the graphs
    runner, _, _ = _runner(resource, piecewise=True)
    runner._graph_backend = backend
    captured.clear()
    runner._capture_one = lambda shape, slot, forwards: captured.append((shape.bs, slot))
    runner.warmup_and_capture(None)
    assert captured == [(1, slot) for slot in range(runner._num_slots)]


def test_a_config_a_resource_blocks_neither_replays_its_walk_nor_caps_its_batch():
    config = BatchedAcceleratorGraphConfig(
        capture_graph_walk="decode", capture_batch_sizes=[1, 2],
        single_request_inputs=NodeInputs(tensor_inputs={}, input_seq_len=1),
    )
    submodule = SimpleNamespace(
        get_accelerator_graph_configs=lambda *args: [config], compiled_entries_per_shape=1,
        declare_step=Mock(return_value=SimpleNamespace(steps={"attention": object()}, state={})),
    )
    runner = AcceleratorGraphRunner(
        submodule_name="llm", submodule=submodule, resources={"attention": make_resource(can_capture=lambda: False)},
        step_runner=Mock(), device=torch.device("cpu"), autocast_dtype=None,
        joint_comm_group=SimpleNamespace(world_size=1), num_slots=2, head_shards=1,
    )
    assert runner.max_batch_size_for("decode") == 2 and runner.captures_walk("decode")
    runner.prepare_for_capture()
    assert runner.max_batch_size_for("decode") is None and not runner.captures_walk("decode"), (
        "the scheduler would split an eager walk at a batch size nothing was captured for"
    )


@pytest.mark.parametrize("piecewise", [False, True])
def test_empty_capture_batch_sizes_capture_nothing(piecewise):
    """``capture_batch_sizes=[]`` means no capture in both runners (``None`` is the
    runner's defaults)."""
    resource = SimpleNamespace(
        can_capture=lambda: True, force_double_buffer=False, lean_capture=False,
        note_capture_buckets=lambda specs, step_tokens: None,
    )
    declare = Mock(return_value=SimpleNamespace(steps={"attention": object()}))
    if piecewise:
        runner = PiecewiseAcceleratorGraphRunner(
            label="blocks", config=PiecewiseBatchedConfig(
                seq_len=4, capture_batch_sizes=[], declare_step=declare,
                capture_fn=lambda **kwargs: None, make_static_inputs=lambda shape: {},
            ),
            resources={"attention": resource}, step_runner=Mock(), device=torch.device("cpu"),
            autocast_dtype=None, num_slots=2,
        )
    else:
        config = BatchedAcceleratorGraphConfig(
            capture_graph_walk="decode", capture_batch_sizes=[],
            single_request_inputs=NodeInputs(tensor_inputs={}, input_seq_len=1),
        )
        runner = AcceleratorGraphRunner(
            submodule_name="llm",
            submodule=SimpleNamespace(
                get_accelerator_graph_configs=lambda *args: [config], declare_step=declare,
                compiled_entries_per_shape=1,
            ),
            resources={"attention": resource}, step_runner=Mock(), device=torch.device("cpu"),
            autocast_dtype=None, joint_comm_group=SimpleNamespace(world_size=1), num_slots=2, head_shards=1,
        )
        assert runner.max_batch_size_for("decode") is None and runner.max_capture_bs({"decode"}) == 0
    assert not runner.prepare_for_capture()
    declare.assert_not_called()


def test_a_resource_that_overrides_can_capture_alone_still_blocks_each_step():
    """A resource written before `can_capture_step` answers for every step through `can_capture`."""
    step = SimpleNamespace(steps={"attention": object()})
    blocked = blocked_capture_resources(step, {"attention": make_resource(can_capture=lambda: False)})
    assert blocked == ["attention"], "an override of can_capture alone no longer reaches the runner"


def test_a_resource_can_block_one_kind_of_step_and_not_another():
    kda = make_resource(can_capture_step=lambda step, spec=None: step == "decode")
    assert blocked_capture_resources(SimpleNamespace(steps={"kda": "prefill"}), {"kda": kda}) == ["kda"]
    assert blocked_capture_resources(SimpleNamespace(steps={"kda": "decode"}), {"kda": kda}) == [], (
        "the step's own answer should decide, not can_capture's"
    )
