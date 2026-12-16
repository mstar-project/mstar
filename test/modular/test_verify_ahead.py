"""A node that verifies drafts asynchronously, as the engine runs it: each verify step is planned while the one before
it runs, so the engine lets its arrays' corrections fall due a commit later (lag 2) only where every verify step places
its block off the device's lengths (`Engine._plan_verify_ahead`), loops each row's next anchor back on the device, and
after a refused admit applies every correction its arrays hold. Where planning ahead is optional (``draft.mode: auto``),
the same checks plan each step once the last is cut instead. The lag's own bookkeeping is `test_state_verify_lag.py`,
the resident tables' `test_resident_verify.py`, and the node's tokens on the device `test_qwen3_dspark_device.py`."""

from __future__ import annotations

import re
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, ".")
sys.path.insert(0, "test/modular")

from test_state_verify import _handle, _StubKV  # noqa: E402

from mstar.engine.engine import Engine  # noqa: E402
from mstar.engine.resources.step import BucketKey  # noqa: E402
from mstar.engine.state.adapters import RewindRun  # noqa: E402

NODE, WALK = "LLM", "decode"


def _engine(reads=True, resident=True, hosted=(), capped=True, ahead=True, dropped=(), inputs=("text_inputs",),
            peer=True, peer_wired=True, optional=False, serial=False, beside=None):
    """The engine state `_plan_verify_ahead` reads, for one verify node whose verify walk is ``WALK``, whose captures
    of ``dropped`` (walk, batch size) pairs failed, whose steps take ``inputs`` off the node's last step, whose
    lockstep instance has a ``peer`` rank that can (or can't) plan ahead and whose looped-back rows get (or miss,
    ``peer_wired``) their routed reads, whose verify ahead is ``optional`` (``draft.mode: auto``), and which runs
    tensor parallel without TP async scheduling where ``serial``. Its planner refuses to plan ahead with the reason
    ``beside`` (`ResidentPlanner.ahead_refusal`). Its runtime's ``held`` lists the nodes it was told to hold
    synchronous."""
    kv = _StubKV()
    run = RewindRun(_handle(kv=kv), kv)
    planner = SimpleNamespace(
        walks=frozenset({WALK}), host_planned=lambda walk: list(hosted), ahead_refusal=lambda: beside,
    ) if resident else None
    mgmt = SimpleNamespace(
        submodule=SimpleNamespace(reads_loopback=lambda walk: reads and walk == WALK,
                                  device_loopback=SimpleNamespace(signal="text_inputs"),
                                  verify_ahead_optional=optional),
        # the flags ANDed with the peer's, as `JointGroups.agree` reduces them over the instance
        joint_comm_group=SimpleNamespace(agree=lambda values: [min(values[0], int(peer and peer_wired)),
                                                               min(values[1], int(peer_wired))]),
        resident=planner,
        accelerator_graph_runner=SimpleNamespace(
            max_batch_size_for=lambda walk: 8 if capped else None,
            dropped_buckets=[BucketKey(graph_walk=walk, bs=bs, num_tokens=bs * 8) for walk, bs in dropped],
        ),
    )
    held = []
    runtime = SimpleNamespace(get_consumed_edges=lambda source, dest, walk: {(name, dest) for name in inputs},
                              hold_synchronous=held.append, held=held,
                              schedules_tp_serially=lambda node: serial and node == NODE)
    return SimpleNamespace(
        _verify_cuts={NODE: SimpleNamespace(walk=WALK, runs=(run,), ahead=ahead)},
        _submodules={NODE: mgmt}, _graph_runtime=runtime,
    ), run


def test_a_verify_walk_scheduled_ahead_on_resident_host_free_captures_settles_two_commits_late():
    engine, run = _engine()
    Engine._plan_verify_ahead(engine)
    assert run.lag == 2
    # another walk's failed capture leaves the verify walk's batches on theirs
    engine, run = _engine(dropped=[("prefill_text", 8)])
    Engine._plan_verify_ahead(engine)
    assert run.lag == 2


def test_a_verify_walk_planned_once_the_last_step_is_cut_keeps_lag_one():
    engine, run = _engine(ahead=False, reads=False, resident=False)
    Engine._plan_verify_ahead(engine)
    assert run.lag == 1


# the worker would hand a looped-back row an empty hidden state, planned ahead or not
UNWIRED = (dict(inputs=("text_inputs", "hidden")), r"read \['hidden'\] routed off the last step beside their anchor")
# each would plan a step off the host's lengths, which still count the entries the step before it may not keep
REFUSALS = [
    (dict(reads=False), "don't read their anchor off the device"),
    (dict(resident=False), "doesn't run on resident tables"),
    (dict(hosted=("bucket-8",)), r"captures \['bucket-8'\] still plan a resource on the host"),
    # a row moving between a verify step's streams and others' would need its length before the counts land
    (dict(beside="its resident captures declare the stream sets"), "its resident captures declare the stream sets"),
    (dict(capped=False), "a batch past its captures runs eager"),
    # every rank refuses with it, rather than set the lag and wait in a collective for the rank that raised
    (dict(peer=False), "another rank of its lockstep instance can't"),
    # the scheduler admits up to the sizes configured, and a batch of 5 to 8 rows would find no capture
    (dict(dropped=[(WALK, 8)]), r"its captures \[.*bs=8.*\] failed, so a batch of their size runs eager"),
    # tp_async_sched off: the leader plans no step early, and each correction would wait a commit for nothing
    (dict(serial=True), r"tp_async_sched is off for it.*turn tp_async_sched on, or use synchronous verify"),
]


@pytest.mark.parametrize("change, reason", [UNWIRED, *REFUSALS])
def test_a_verify_walk_scheduled_ahead_that_a_step_could_plan_on_the_host_is_refused(change, reason):
    """Planned ahead, a step's host lengths still count the entries the step before it may not keep."""
    engine, run = _engine(**change)
    with pytest.raises(RuntimeError, match=f"asynchronous verify on walk 'decode'.*{reason}"):
        Engine._plan_verify_ahead(engine)
    assert run.lag == 1


def test_an_optional_verify_ahead_plans_ahead_where_it_can():
    """``draft.mode: auto`` where every check passes (Hopper's FA3 verify on resident captures): asynchronous."""
    engine, run = _engine(optional=True)
    Engine._plan_verify_ahead(engine)
    assert run.lag == 2
    assert engine._verify_cuts[NODE].ahead and engine._graph_runtime.held == []


@pytest.mark.parametrize("change, reason", REFUSALS)
def test_an_optional_verify_ahead_plans_each_step_once_cut_where_it_would_be_refused(change, reason, caplog):
    """``draft.mode: auto`` where a check fails (no FA3 verify leaves the walk off resident tables): the node is held
    synchronous in the runtime, its corrections due at their own commits, and the startup log says why."""
    engine, run = _engine(optional=True, **change)
    with caplog.at_level("INFO", logger="mstar.engine.engine"):
        Engine._plan_verify_ahead(engine)
    assert run.lag == 1
    assert not engine._verify_cuts[NODE].ahead and engine._graph_runtime.held == [NODE]
    assert re.search(f"verify steps on walk 'decode' planned once the last one is cut.*{reason}", caplog.text)


@pytest.mark.parametrize("change, reason", [UNWIRED, (dict(peer_wired=False), "another rank of its lockstep instance")],
                         ids=["here", "on-a-peer"])
def test_an_optional_verify_ahead_is_refused_where_a_looped_back_row_misses_a_routed_read(change, reason):
    """Its rows read their anchor on the device either way, so a row handed none of its other reads is no fallback;
    where one rank's row would be, every rank refuses, so none falls back to wait on the rank that raised."""
    engine, run = _engine(optional=True, **change)
    with pytest.raises(RuntimeError, match=f"asynchronous verify on walk 'decode'.*{reason}"):
        Engine._plan_verify_ahead(engine)
    assert run.lag == 1 and engine._graph_runtime.held == []


def test_only_a_verify_step_reading_its_anchor_on_the_device_loops_its_rows_back():
    engine, _ = _engine()

    def batch(walk, node=NODE):
        return SimpleNamespace(node_name=node, step_context=SimpleNamespace(graph_walk=walk))

    assert Engine._verify_loops_back(engine, batch(WALK))
    assert not Engine._verify_loops_back(engine, batch("prefill_text"))
    assert not Engine._verify_loops_back(engine, batch(WALK, node="other"))
    routed, _ = _engine(reads=False)
    assert not Engine._verify_loops_back(routed, batch(WALK))


def test_a_refused_admit_applies_every_correction_the_node_s_arrays_hold():
    applied = []
    # each array's pool says which requests held one, and the refused batch asks again only where its own rows did
    held = {"mtp": frozenset({"a"}), "kv": frozenset({"a", "b"})}
    runs = tuple(SimpleNamespace(apply_held=lambda name=name: applied.append(name) or held[name])
                 for name in ("mtp", "kv"))
    engine = SimpleNamespace(_verify_cuts={NODE: SimpleNamespace(runs=runs)})
    assert Engine.apply_held_corrections(engine, NODE) == {"a", "b"}
    assert Engine.apply_held_corrections(engine, "other") == frozenset()
    assert applied == ["mtp", "kv"], "every array's, even past the first that held one"
