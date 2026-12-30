"""Piecewise regions of one node capture into one shared graph memory pool."""

import inspect

import pytest
import torch

from mstar.engine.accelerator_graph_backend import AcceleratorGraphPool, get_accelerator_graph_backend
from mstar.engine.accelerator_graph_runner import PiecewiseAcceleratorGraphRunner, PiecewiseGraphKey


def test_runner_accepts_a_shared_pool_and_keeps_it():
    assert "memory_pool" in inspect.signature(PiecewiseAcceleratorGraphRunner.__init__).parameters
    runner = object.__new__(PiecewiseAcceleratorGraphRunner)
    runner._memory_pool = None
    # a runner built without a pool allocates its own at capture time (CUDA only)
    src = inspect.getsource(PiecewiseAcceleratorGraphRunner.warmup_and_capture)
    assert "if self._memory_pool is None" in src


@pytest.mark.parametrize("device_type", ["cuda", "xpu"])
def test_two_runners_share_the_pool_handle(device_type):
    from unittest import mock

    device = torch.device(device_type)
    backend = get_accelerator_graph_backend(device)
    if not backend.is_available():
        pytest.skip(f"{device_type} is unavailable")
    pool = backend.graph_pool_handle()
    make = lambda: PiecewiseAcceleratorGraphRunner(  # noqa: E731
        label="r", config=mock.Mock(capture_batch_sizes=[1], declare_step=None), resources={},
        step_runner=mock.Mock(), device=device, autocast_dtype=None, num_slots=1, memory_pool=pool,
    )
    a, b = make(), make()
    assert a._memory_pool is pool and b._memory_pool is pool


def test_region_outputs_are_copied_into_buffers_outside_the_pool(monkeypatch):
    """The captured callable's own tensors stay behind in the pool; what the
    runner keeps (and ``get_view`` aliases) is a copy allocated before the
    capture, so another graph's replay can never land on it."""
    import torch

    from mstar.engine import accelerator_graph_runner as cgr

    produced = {}

    def run():
        produced["x"] = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        produced["y"] = torch.ones(2, dtype=torch.int64)
        return dict(produced)

    captured = {}

    def fake_capture(fn, pool, device, autocast_dtype, keep_graph=False, stream=None):
        captured["pool"] = pool
        return "graph", fn()

    monkeypatch.setattr(cgr, "capture_into_graph", fake_capture)
    warm = run()
    pool = AcceleratorGraphPool("shared")
    graph, static = cgr.capture_with_static_outputs(run, warm, pool=pool, device="cpu", autocast_dtype=None)

    assert graph == "graph" and captured["pool"] is pool
    assert set(static) == {"x", "y"}
    for name, value in static.items():
        assert torch.equal(value, produced[name])
        assert value.data_ptr() != produced[name].data_ptr()
        assert value.data_ptr() != warm[name].data_ptr()


def test_run_without_a_graph_runs_the_region_eagerly_through_its_step():
    """No captured graph for the shape (here an eager-only region, ``[]`` batch sizes):
    ``run`` declares, admits, plans and commits the region's step over the real rows,
    calls the region on the inputs as given, and returns its output."""
    from unittest import mock

    from mstar.engine.accelerator_graph_config import PiecewiseBatchedConfig
    from mstar.engine.resources.step import ADMIT_OK

    seen = {}

    def region(call):
        seen["ids"] = call.engine_inputs.request_ids
        return {"y": call.static_inputs["x"] * 2}

    def declare(request_ids, seq_lens):
        seen["declared"] = (list(request_ids), list(seq_lens))
        return mock.Mock(state=None)

    step_runner = mock.Mock()
    step_runner.admit.return_value = ADMIT_OK
    runner = PiecewiseAcceleratorGraphRunner(
        label="r", config=PiecewiseBatchedConfig(
            capture_fn=region, make_static_inputs=lambda shape: {}, declare_step=declare, seq_len=4,
            capture_batch_sizes=[], eager_fallback=True,
        ),
        resources={}, step_runner=step_runner, device=torch.device("cpu"), autocast_dtype=None, num_slots=1,
    )
    assert not runner.can_run(3)
    out = runner.run(static_inputs={"x": torch.ones(3, 4)}, request_ids=[7, 8, 9], seq_lens=[2, 2, 2])
    assert torch.equal(out.get_view("y"), torch.full((3, 4), 2.0))
    assert seen == {"declared": ([7, 8, 9], [2, 2, 2]), "ids": [7, 8, 9]}
    step = step_runner.admit.call_args.args[0]
    ctx = step.set_ctx.call_args.args[0]
    assert ctx.slot_lease is None and not ctx.capture and tuple(ctx.request_ids) == (7, 8, 9)
    assert step_runner.plan.called and step_runner.commit.called


def test_an_eager_region_leases_the_slot_a_step_no_graph_fits():
    """It plans that step itself, so the node's own step has to leave its resources out."""
    from unittest import mock

    from mstar.engine.accelerator_graph_config import PiecewisePackedConfig

    def runner(eager_fallback):
        return PiecewiseAcceleratorGraphRunner(
            label="r", config=PiecewisePackedConfig(
                capture_fn=lambda call: {}, make_static_inputs=lambda shape: {}, total_tokens=[16],
                eager_fallback=eager_fallback,
            ),
            resources={}, step_runner=mock.Mock(), device=torch.device("cpu"), autocast_dtype=None, num_slots=1,
        )

    lease = runner(eager_fallback=True).lease_slot(1, 64)
    assert lease is not None and lease.bucket is None
    assert runner(eager_fallback=False).lease_slot(1, 64) is None


def test_run_eager_leaves_the_graph_that_fits():
    from unittest import mock

    from mstar.engine.accelerator_graph_config import PiecewisePackedConfig

    runner = PiecewiseAcceleratorGraphRunner(
        label="r", config=PiecewisePackedConfig(
            capture_fn=lambda call: {"y": call.static_inputs["x"] + 1}, make_static_inputs=lambda shape: {},
            total_tokens=[16], capture_batch_sizes=[1], eager_fallback=True,
        ),
        resources={}, step_runner=mock.Mock(), device=torch.device("cpu"), autocast_dtype=None, num_slots=1,
    )
    graph = mock.Mock()
    runner._graphs[PiecewiseGraphKey(bs=1, seq_len=16, slot=0)] = graph
    assert runner.can_run(1, 8)
    out = runner.run(static_inputs={"x": torch.ones(8, 4)}, real_bs=1, seq_lens=[8], eager=True)
    assert torch.equal(out.get_view("y"), torch.full((8, 4), 2.0))
    assert not graph.graph.replay.called


@pytest.mark.skipif(not torch.cuda.is_available(), reason="reads CUDA's allocator")
def test_boot_measures_the_largest_run_a_region_takes_with_no_graph(caplog):
    from unittest import mock

    from mstar.engine.accelerator_graph_config import PiecewisePackedConfig

    device, tokens = torch.device("cuda"), 64 * 1024
    config = PiecewisePackedConfig(
        capture_fn=lambda call: {"y": call.static_inputs["x"].repeat(1, 4).sum(1)},
        make_static_inputs=lambda shape: {"x": torch.zeros(shape.total_tokens, 256, device=device)},
        total_tokens=[16], eager_fallback=True, max_eager_tokens=tokens,
    )
    runner = PiecewiseAcceleratorGraphRunner(
        label="r", config=config, resources={}, step_runner=mock.Mock(), device=device, autocast_dtype=None,
        num_slots=1,
    )
    # 1 KiB of input a token, and four times that in the forward
    assert runner.eager_peak() == pytest.approx(5 * tokens * 1024, rel=0.05)
    config.max_eager_tokens = 2**33
    assert runner.eager_peak() == 0 and "doesn't fit in the memory free" in caplog.text
    config.max_eager_tokens = None
    assert runner.eager_peak() == 0


def test_run_without_a_graph_raises_unless_the_region_falls_back():
    from unittest import mock

    from mstar.engine.accelerator_graph_config import PiecewiseBatchedConfig

    runner = PiecewiseAcceleratorGraphRunner(
        label="r", config=PiecewiseBatchedConfig(
            capture_fn=lambda call: {}, make_static_inputs=lambda shape: {}, seq_len=4, capture_batch_sizes=[],
        ),
        resources={}, step_runner=mock.Mock(), device=torch.device("cpu"), autocast_dtype=None, num_slots=1,
    )
    with pytest.raises(RuntimeError, match="no captured graph"):
        runner.run(static_inputs={}, request_ids=[1])


def test_run_without_a_graph_declares_the_step_a_replay_does():
    """The eager run declares the region's step as a replay would: a packed region
    with ``attn_key`` (no ``declare_step``) gets its one segment per row, in a
    prefill context."""
    from unittest import mock

    from mstar.engine.accelerator_graph_config import PiecewisePackedConfig
    from mstar.engine.resources.step import ADMIT_OK

    step_runner = mock.Mock()
    step_runner.admit.return_value = ADMIT_OK
    runner = PiecewiseAcceleratorGraphRunner(
        label="r", config=PiecewisePackedConfig(
            capture_fn=lambda call: {"y": call.static_inputs["x"]}, make_static_inputs=lambda shape: {},
            attn_key="a", total_tokens=[16], capture_batch_sizes=[], eager_fallback=True,
        ),
        resources={}, step_runner=step_runner, device=torch.device("cpu"), autocast_dtype=None, num_slots=1,
    )
    runner.run(static_inputs={"x": torch.ones(8, 4)}, request_ids=[7, 8], seq_lens=[3, 5])
    step = step_runner.admit.call_args.args[0]
    assert [(s.request_id, s.span) for s in step.segments] == [(7, 3), (8, 5)]
    assert set(step.steps) == {"a"}
    assert step.ctx.force_prefill and step.ctx.slot_lease is None and tuple(step.ctx.request_ids) == (7, 8)
    assert step_runner.plan.called and step_runner.commit.called


def test_run_without_a_graph_declares_each_labeled_layout():
    """A region that plans several ragged layouts passes ``label_seq_lens`` to
    ``declare_step`` on an eager run too, as a replay does."""
    from unittest import mock

    from mstar.engine.accelerator_graph_config import PiecewisePackedConfig
    from mstar.engine.resources.step import ADMIT_OK

    seen = {}

    def declare(request_ids, seq_lens, label_seq_lens=None):
        seen["labels"] = label_seq_lens
        return mock.Mock(state=None)

    step_runner = mock.Mock()
    step_runner.admit.return_value = ADMIT_OK
    runner = PiecewiseAcceleratorGraphRunner(
        label="r", config=PiecewisePackedConfig(
            capture_fn=lambda call: {"y": call.static_inputs["x"]}, make_static_inputs=lambda shape: {},
            declare_step=declare, total_tokens=[16], capture_batch_sizes=[], eager_fallback=True,
        ),
        resources={}, step_runner=step_runner, device=torch.device("cpu"), autocast_dtype=None, num_slots=1,
    )
    labels = {"windows": [4, 4], "frames": [2, 6]}
    runner.run(static_inputs={"x": torch.ones(8, 4)}, request_ids=[7, 8], seq_lens=[3, 5], label_seq_lens=labels)
    assert seen["labels"] == labels


@pytest.mark.parametrize("fails", [False, True], ids=["ran", "raised"])
def test_an_eager_run_opens_the_region_s_step_around_its_callable(fails):
    """Handles that set the open step's calls aside answer for the region's step while it runs, and hand the open step
    back after, checking the region's calls only when its callable returned."""
    from unittest import mock

    from mstar.engine.accelerator_graph_config import PiecewiseBatchedConfig
    from mstar.engine.resources.step import ADMIT_OK

    step_runner = mock.Mock()
    step_runner.admit.return_value = ADMIT_OK
    seen = {}

    def region(call):
        step = step_runner.admit.call_args.args[0]
        seen["inside"] = (step.begin_region_calls.called, step.end_region_calls.called)
        if fails:
            raise RuntimeError("the region failed")
        return {"y": call.static_inputs["x"]}

    runner = PiecewiseAcceleratorGraphRunner(
        label="r", config=PiecewiseBatchedConfig(
            capture_fn=region, make_static_inputs=lambda shape: {},
            declare_step=lambda request_ids, seq_lens: mock.Mock(state=None), seq_len=4, capture_batch_sizes=[],
            eager_fallback=True,
        ),
        resources={}, step_runner=step_runner, device=torch.device("cpu"), autocast_dtype=None, num_slots=1,
    )
    if fails:
        with pytest.raises(RuntimeError, match="the region failed"):
            runner.run(static_inputs={"x": torch.ones(1, 4)}, request_ids=[7], seq_lens=[2])
    else:
        runner.run(static_inputs={"x": torch.ones(1, 4)}, request_ids=[7], seq_lens=[2])
    assert seen["inside"] == (True, False), "the region's calls would count as the open step's"
    step_runner.admit.call_args.args[0].end_region_calls.assert_called_once_with(not fails)
