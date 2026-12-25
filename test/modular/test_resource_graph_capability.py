
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.distributed import ReduceOp

from mstar.distributed.communication import CommGroup, JointGroups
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


def _runner(
    resource,
    piecewise: bool,
    batch_sizes=(1, 2),
    walks=("decode",),
    step_tokens=lambda walk, rows: None,
    joint_comm_group=None,
):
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
            autocast_dtype=None, num_slots=2, joint_comm_group=joint_comm_group,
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
            joint_comm_group=joint_comm_group or SimpleNamespace(world_size=1), num_slots=2, head_shards=1,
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
    walk and caps its batch. The refused bucket is left out of `build_accelerator_graph_buffers` and warmed up
    eagerly without a lease (its peak counts toward the floor); `warmup_and_capture` skips it."""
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
    built_slots = step_runner.build_accelerator_graph_buffers.call_args.args[0]
    assert {spec.bucket.bs for spec in built_slots} == {1}, "refused buckets must not build capture buffers"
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
    refused bucket does: no capture buffers are built, every bucket is warmed up eagerly so its peak is sized,
    with one warning and no error, and the config still caps its walk's batch at what was sized. A batch
    size listed twice is one bucket."""
    resource = make_resource(can_capture_step=lambda step, spec=None: spec is None)
    runner, _, step_runner = _runner(resource, piecewise, batch_sizes)

    with caplog.at_level("WARNING", logger="mstar.engine.accelerator_graph_runner"):
        specs = runner.prepare_for_capture()

    step_runner.build_accelerator_graph_buffers.assert_not_called()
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
    refused shape up once (slot 0, eagerly) and records its eager peak with no graph, and capture leaves it out,
    with no error, while the region's other shape captures (in every slot the region keeps)."""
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
    assert sorted(warmed) == [(1, slot) for slot in slots] + [(2, 0)]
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


@pytest.mark.parametrize("piecewise", [False, True])
def test_a_refused_bucket_is_warmed_as_an_eager_step_without_a_lease(monkeypatch, piecewise):
    """Both runners warm a refused bucket/shape with ``capture=True`` (so synthetic dummy rows stay on stateful
    pools' sinks) and ``slot_lease=None`` (so every resource takes its eager path instead of building per-bucket
    capture state). Whole-forward runners also pass ``captured=False``, skip static-buffer interning, and skip
    resident planning for refused buckets."""
    seen = {}
    captured_flags = {}
    resident_calls = []
    eager = Mock(return_value={"out": torch.zeros(1)})
    compile_fn = Mock(return_value=Mock(return_value={"out": torch.zeros(1)}))
    monkeypatch.setattr(torch, "compile", compile_fn)

    class _Step:
        steps = {"attention": object()}
        state = {}

        def set_ctx(self, ctx):
            self.ctx = ctx

        def begin_calls(self):
            pass

        def check_calls(self):
            pass

        def end_calls(self):
            pass

    resource = make_resource(can_capture_step=lambda step, spec=None: spec is None or spec.bucket.bs < 2)
    runner, declare, step_runner = _runner(resource, piecewise)
    declare.side_effect = lambda *a, **kw: _Step()
    step_runner.admit.side_effect = lambda step: SimpleNamespace(ok=True, reason=None)

    def record_plan(step):
        seen[len(step.ctx.request_ids)] = (step.ctx.capture, step.ctx.slot_lease)

    step_runner.plan.side_effect = record_plan
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda device=None: 0)
    monkeypatch.setattr(torch.accelerator, "max_memory_allocated", lambda device=None: 0)
    monkeypatch.setattr(torch.accelerator, "reset_peak_memory_stats", lambda device=None: None)
    runner._graph_backend = SimpleNamespace(set_device=lambda: None, synchronize=lambda: None)

    specs = runner.prepare_for_capture()
    if piecewise:
        runner._config.compile = True
        runner._config.capture_fn = eager
        for shape in specs:
            with runner._warmed(shape, 0, forwards=1):
                pass
    else:
        @contextmanager
        def _recording(res):
            yield

        runner._resident = SimpleNamespace(
            covers=lambda bucket: True,
            capture_step=lambda bucket, slot, step: resident_calls.append(bucket) or bucket,
            recording=_recording,
        )

        def _preprocess(*, graph_walk, engine_inputs, inputs):
            bs = len(engine_inputs.request_ids)
            captured_flags[bs] = engine_inputs.captured
            return {"tokens": torch.zeros(bs, dtype=torch.long)}

        runner._submodule.preprocess = _preprocess
        runner._submodule.forward_batched = eager
        for spec in specs:
            if spec.slot == 0:
                with runner._warmed(spec, forwards=1):
                    pass

    compile_fn.assert_called_once()
    eager.assert_called_once()
    inputs = eager.call_args.args[0].engine_inputs if piecewise else eager.call_args.kwargs["engine_inputs"]
    assert len(inputs.request_ids) == 2
    assert seen[1][0] is True and seen[1][1] is not None, f"captured bucket should warm with a lease: {seen}"
    assert seen[2] == (True, None), f"refused bucket should warm with synthetic capture=True and no lease: {seen}"
    if not piecewise:
        assert captured_flags == {1: True, 2: False}
        assert len(resident_calls) == 1 and resident_calls[0].bs == 1
        assert runner._shared_static_buffers[(0, "tokens")].shape == (1,), (
            "refused bucket should not intern oversized static buffers"
        )


def test_refused_bucket_warmup_with_more_rows_than_recurrent_pool_uses_sink_and_eager_wrapper(monkeypatch):
    """Warming a refused bucket whose batch size exceeds the recurrent pool's capacity runs against a real
    ``RecurrentStatePool`` + ``GDNManager`` + ``StepRunner``: synthetic dummy rows stay on the sink (zero real
    slots allocated) and GDN builds only an eager wrapper (no captured slot wrapper)."""
    from mstar.engine.accelerator_graph_config import PackedAcceleratorGraphConfig
    from mstar.engine.resources.base import EngineResourceInfo
    from mstar.engine.resources.linear_attn import (
        LinearAttnBackend,
        LinearAttnConfig,
        LinearAttnManager,
        LinearAttnSpec,
        LinearAttnStep,
        LinearAttnVariant,
    )
    from mstar.engine.resources.recurrent import (
        DeltaNetGeometry,
        RecurrentStateConfig,
        RecurrentStatePool,
        RecurrentStateSpec,
        RecurrentStep,
    )
    from mstar.engine.resources.runner import StepRunner
    from mstar.engine.resources.step import Segment, SubmoduleStep

    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    geometry = DeltaNetGeometry(num_k_heads=2, num_v_heads=4, head_k_dim=8, head_v_dim=8, conv_kernel_size=4)
    pool_spec = RecurrentStateSpec(
        "gdn_state", {"llm"},
        RecurrentStateConfig(num_layers=1, blocks=geometry.to_blocks(), max_slots=4),
    )
    pool = RecurrentStatePool.build(pool_spec, EngineResourceInfo(device=torch.device("cpu")))
    gdn = LinearAttnManager.build(
        LinearAttnSpec(
            "linear_attn", {"llm"},
            LinearAttnConfig(
                recurrent_state="gdn_state", variant=LinearAttnVariant.GDN, backend=LinearAttnBackend.FLASHINFER,
            ),
        ),
        EngineResourceInfo(device=torch.device("cpu"), dependencies={"gdn_state": pool_spec}),
    )
    # Refuse bs=8 while capturing bs=2 (real pool has only max_slots=4 < 8)
    monkeypatch.setattr(gdn, "can_capture_step", lambda step, spec=None: spec is None or spec.bs < 8)

    resources = {"gdn_state": pool, "linear_attn": gdn}
    step_runner = StepRunner(resources)

    def make_inputs(n):
        return NodeInputs(tensor_inputs={"tokens": torch.zeros(n, dtype=torch.long)}, input_seq_len=n)

    def declare_step(*, graph_walk, request_ids, inputs, slot_lease=None, per_request_info=None):
        segs = tuple(Segment(request_id=rid, label="main", span=4) for rid in request_ids)
        return SubmoduleStep(
            steps={
                "gdn_state": RecurrentStep(segments=segs),
                "linear_attn": LinearAttnStep(segments=segs),
            },
        )

    config = PackedAcceleratorGraphConfig(
        capture_graph_walk="prefill",
        capture_batch_sizes=[2, 8],
        capture_token_lengths=[8, 32],
        make_node_input=make_inputs,
        compile=False,
    )
    submodule = SimpleNamespace(
        get_accelerator_graph_configs=lambda *args: [config],
        compiled_entries_per_shape=1,
        declare_step=declare_step,
        preprocess=lambda *, graph_walk, engine_inputs, inputs: {
            "tokens": torch.cat([inp.tensor_inputs["tokens"] for inp in inputs]),
        },
        forward_batched=lambda **kw: {"out": torch.zeros(1)},
    )
    runner = AcceleratorGraphRunner(
        submodule_name="llm",
        submodule=submodule,
        resources=resources,
        step_runner=step_runner,
        device=torch.device("cpu"),
        autocast_dtype=None,
        joint_comm_group=SimpleNamespace(world_size=1),
        num_slots=1,
        head_shards=1,
    )
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda device=None: 0)
    monkeypatch.setattr(torch.accelerator, "max_memory_allocated", lambda device=None: 0)
    monkeypatch.setattr(torch.accelerator, "reset_peak_memory_stats", lambda device=None: None)
    runner._graph_backend = SimpleNamespace(set_device=lambda: None, synchronize=lambda: None)

    specs = runner.prepare_for_capture()
    refused_specs = [spec for spec in specs if spec.bucket in runner._refused]
    assert refused_specs and all(spec.bs == 8 for spec in refused_specs)

    free_before = pool.num_free_slots
    with runner._warmed(refused_specs[0], forwards=1):
        assert pool.num_free_slots == free_before, "synthetic refused warmup must not allocate real recurrent slots"
        assert not gdn._cg_wrappers, "refused bucket warmup must not create captured wrappers"
        assert gdn._eager_wrappers, "refused bucket warmup must plan onto an eager wrapper"
    assert pool.num_free_slots == free_before
    assert runner.any_refused


@pytest.mark.parametrize("piecewise", [False, True])
def test_refusal_agreement_requires_the_cpu_group(piecewise):
    group = CommGroup(0, 0, [0, 1])
    joint = JointGroups(tp_group=group, sp_group=CommGroup.trivial(), instance=group)
    runner, _, _ = _runner(make_resource(), piecewise, joint_comm_group=joint)
    with pytest.raises(ValueError, match="before init_dist set up their cpu_group"):
        runner.prepare_for_capture()


@pytest.mark.parametrize("piecewise", [False, True])
def test_ranks_agree_on_refused_buckets_and_blocked_configs_before_building_buffers(piecewise, monkeypatch):
    """When rank 0 refuses a bucket/shape (or whole step) and rank 1 does not, both ranks agree on the union
    in ``prepare_for_capture`` before building capture buffers or warming anything."""
    import threading

    def _make_pair():
        barrier = threading.Barrier(2)
        slots: dict[int, list[int]] = {}
        out: dict[int, list[int]] = {}

        class _StubGroup:
            world_size = 2

            def __init__(self, rank: int):
                self._rank = rank

            def agree(self, values: list[int], op=None) -> list[int]:
                assert op == ReduceOp.MAX
                slots[self._rank] = list(values)
                barrier.wait(timeout=5)
                if self._rank == 0:
                    assert len(slots[0]) == len(slots[1])
                    merged = [max(a, b) for a, b in zip(slots[0], slots[1], strict=True)]
                    out[0] = out[1] = merged
                barrier.wait(timeout=5)
                return list(out[self._rank])

        return _StubGroup(0), _StubGroup(1)

    def _run_both(r0, r1):
        errors: list[BaseException] = []
        results: dict[int, list] = {}

        def _worker(rank, runner):
            try:
                results[rank] = runner.prepare_for_capture()
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        t0 = threading.Thread(target=_worker, args=(0, r0))
        t1 = threading.Thread(target=_worker, args=(1, r1))
        t0.start()
        t1.start()
        t0.join(timeout=5)
        t1.join(timeout=5)
        assert not errors, errors
        return results[0], results[1]

    # Case 1: rank 0 refuses bs=2, rank 1 refuses nothing -> both refuse bs=2 before building buffers
    g0, g1 = _make_pair()
    r0, _, sr0 = _runner(
        make_resource(can_capture_step=lambda step, spec=None: spec is None or spec.bucket.bs < 2),
        piecewise, joint_comm_group=g0,
    )
    r1, _, sr1 = _runner(
        make_resource(can_capture_step=lambda step, spec=None: True),
        piecewise, joint_comm_group=g1,
    )
    _run_both(r0, r1)
    assert r0._refused == r1._refused
    if piecewise:
        assert r0._refused == {(2, 8)}
    else:
        assert {b.bs for b in r0._refused} == {2}
        assert r0.any_refused and r1.any_refused
    for sr in (sr0, sr1):
        sr.build_accelerator_graph_buffers.assert_called_once()
        built = sr.build_accelerator_graph_buffers.call_args.args[0]
        assert {spec.bucket.bs for spec in built} == {1}

    # Case 2: rank 0 refuses the step itself, rank 1 refuses nothing -> both drop the config whole
    # A combined plan over a placed pool would fail validation on rank 1 before rank 0's vote arrived.
    combined_pools = Mock(return_value=["kv"])
    monkeypatch.setattr(agr, "placed_combined_pools", combined_pools)
    g0, g1 = _make_pair()
    r0, _, sr0 = _runner(
        make_resource(can_capture_step=lambda step, spec=None: spec is not None),
        piecewise, joint_comm_group=g0,
    )
    r1, _, sr1 = _runner(
        make_resource(can_capture_step=lambda step, spec=None: True),
        piecewise, joint_comm_group=g1,
    )
    s0, s1 = _run_both(r0, r1)
    combined_pools.assert_not_called()
    assert not s0 and not s1
    assert not r0._refused and not r1._refused
    sr0.build_accelerator_graph_buffers.assert_not_called()
    sr1.build_accelerator_graph_buffers.assert_not_called()


def test_refused_packed_bucket_warms_with_force_prefill_false_and_eager_forward(monkeypatch):
    """A refused packed bucket runs eagerly without a lease, so warmup sets ``force_prefill=False``
    (matching serving in engine.py, where a 1-token eager batch runs decode rather than forced prefill)
    and invokes ``forward_batched`` rather than a capture-only ``capture_forward_method``."""
    from mstar.engine.accelerator_graph_config import PackedAcceleratorGraphConfig

    class _Step:
        steps = {"attention": object()}
        state = {}

        def set_ctx(self, ctx):
            self.ctx = ctx

        def begin_calls(self):
            pass

        def check_calls(self):
            pass

        def end_calls(self):
            pass

    seen_force_prefill: dict[tuple[int, bool], bool] = {}
    calls: list[tuple[str, int]] = []

    resource = make_resource(can_capture_step=lambda step, spec=None: spec is None or spec.bucket.num_tokens > 1)
    config = PackedAcceleratorGraphConfig(
        capture_graph_walk="prefill",
        capture_batch_sizes=[1, 2],
        capture_token_lengths=[1, 4],
        make_node_input=lambda n: NodeInputs(
            tensor_inputs={"tokens": torch.zeros(n, dtype=torch.long)}, input_seq_len=n,
        ),
        compile=False,
        capture_forward_method="forward_captured",
    )
    step_runner = Mock()
    step_runner.admit.side_effect = lambda step: SimpleNamespace(ok=True, reason=None)
    step_runner.plan.side_effect = lambda step: seen_force_prefill.__setitem__(
        (len(step.ctx.request_ids), step.ctx.slot_lease is not None), step.ctx.force_prefill,
    )
    submodule = SimpleNamespace(
        get_accelerator_graph_configs=lambda *args: [config],
        compiled_entries_per_shape=1,
        declare_step=lambda *a, **kw: _Step(),
        preprocess=lambda *, graph_walk, engine_inputs, inputs: {
            "tokens": torch.cat([inp.tensor_inputs["tokens"] for inp in inputs]),
        },
        forward_captured=lambda **kw: calls.append(("captured", kw["tokens"].numel())) or {"out": torch.zeros(1)},
        forward_batched=lambda **kw: calls.append(("batched", kw["tokens"].numel())) or {"out": torch.zeros(1)},
    )
    runner = AcceleratorGraphRunner(
        submodule_name="llm",
        submodule=submodule,
        resources={"attention": resource},
        step_runner=step_runner,
        device=torch.device("cpu"),
        autocast_dtype=None,
        joint_comm_group=SimpleNamespace(world_size=1),
        num_slots=1,
        head_shards=1,
    )
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda device=None: 0)
    monkeypatch.setattr(torch.accelerator, "max_memory_allocated", lambda device=None: 0)
    monkeypatch.setattr(torch.accelerator, "reset_peak_memory_stats", lambda device=None: None)
    runner._graph_backend = SimpleNamespace(set_device=lambda: None, synchronize=lambda: None)

    specs = runner.prepare_for_capture()
    refused_specs = [spec for spec in specs if spec.bucket in runner._refused]
    captured_specs = [spec for spec in specs if spec.bucket not in runner._refused]
    assert len(refused_specs) == 1 and refused_specs[0].num_tokens == 1
    assert captured_specs

    with runner._warmed(refused_specs[0], forwards=1):
        pass
    with runner._warmed(captured_specs[0], forwards=1):
        pass

    assert seen_force_prefill[(1, False)] is False, "refused packed bucket must warm with force_prefill=False"
    assert seen_force_prefill[(captured_specs[0].bs, True)] is True, "captured packed bucket forces prefill"
    assert ("batched", 1) in calls and ("captured", 1) not in calls
    assert ("captured", captured_specs[0].num_tokens) in calls


def test_engine_warmup_keeps_batch_cap_for_all_refused_config_without_budget_plan(monkeypatch):
    """When sizing is bypassed (no capture budget plan, e.g. off CUDA) and every bucket of a config is
    refused, ``Engine.warmup`` still retains the runner as ``capture_runner`` so ``get_max_batch_size``
    keeps the config's batch cap."""
    from mstar.engine import engine as engine_mod
    from mstar.testing_utils.engine import make_engine, make_mgmt

    monkeypatch.setattr(engine_mod, "keep_split_scans_in_their_workspace", lambda: None)
    resource = make_resource(can_capture_step=lambda step, spec=None: spec is None)
    config = BatchedAcceleratorGraphConfig(
        capture_graph_walk="decode",
        capture_batch_sizes=[1, 2],
        single_request_inputs=NodeInputs(tensor_inputs={}, input_seq_len=1),
    )
    submodule = SimpleNamespace(
        get_accelerator_graph_configs=lambda *args: [config],
        declare_step=lambda *a, **kw: SimpleNamespace(steps={"attention": object()}, state={}),
        compiled_entries_per_shape=1,
        max_batch_size=lambda walk: None,
        get_piecewise_accelerator_graph_configs=lambda *args: [],
        resident_walks=(),
        after_forward=None,
        warmup_compiles=lambda: None,
    )
    mgmt = make_mgmt(
        submodule=submodule,
        resources={"attention": resource},
        joint_comm_group=SimpleNamespace(world_size=1),
        head_shards=1,
    )
    engine = make_engine(
        _device=torch.device("cpu"),
        _submodules={"llm": mgmt},
        _resources={"attention": resource},
        _runner=Mock(),
        _enable_nvtx=False,
        _chunking=SimpleNamespace(max_step_tokens=lambda *a: None),
        _compile_regions=lambda: None,
        _capture_stream_for=lambda node: None,
        _build_resident_planner=lambda node, runner: None,
        _build_piecewise_runners=lambda node, mgmt, stream: {},
        _bind_foreign_planners=lambda: None,
        _plan_verify_ahead=lambda: None,
        _compile_submodules=lambda limits: None,
    )
    # Run the real Engine.warmup on CPU (where _plan_captures returns None)
    engine.warmup()
    assert mgmt.accelerator_graph_runner is None
    assert mgmt.capture_runner is not None and mgmt.capture_runner.any_refused
    assert engine.get_max_batch_size("llm", "decode") == 2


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
