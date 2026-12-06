"""A node that verifies drafts asynchronously, as the engine runs it: each verify step is planned while the one before
it runs, so the engine lets its arrays' corrections fall due a commit later (lag 2) only where every verify step places
its block off the device's lengths (`Engine._plan_verify_ahead`), loops each row's next anchor back on the device, and
after a refused admit applies every correction its arrays hold. The lag's own bookkeeping is `test_state_verify_lag.py`,
the resident tables' `test_resident_verify.py`, and the node's tokens on the device `test_qwen3_dspark_device.py`."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, ".")
sys.path.insert(0, "test/modular")

from test_state_verify import _handle, _StubKV  # noqa: E402

from mstar.engine.engine import Engine  # noqa: E402
from mstar.engine.state.adapters import RewindRun  # noqa: E402

NODE, WALK = "LLM", "decode"


def _engine(reads=True, resident=True, hosted=(), capped=True, ahead=True):
    """The engine state `_plan_verify_ahead` reads, for one verify node whose verify walk is ``WALK``."""
    kv = _StubKV()
    run = RewindRun(_handle(kv=kv), kv)
    planner = SimpleNamespace(walks=frozenset({WALK}), host_planned=lambda walk: list(hosted)) if resident else None
    mgmt = SimpleNamespace(
        submodule=SimpleNamespace(reads_loopback=lambda walk: reads and walk == WALK),
        resident=planner,
        accelerator_graph_runner=SimpleNamespace(max_batch_size_for=lambda walk: 8 if capped else None),
    )
    return SimpleNamespace(
        _verify_ahead={NODE} if ahead else set(), _verify_runs={NODE: (run,)},
        _verify_cuts={NODE: SimpleNamespace(walk=WALK)}, _submodules={NODE: mgmt},
    ), run


def test_a_verify_walk_scheduled_ahead_on_resident_host_free_captures_settles_two_commits_late():
    engine, run = _engine()
    Engine._plan_verify_ahead(engine)
    assert run.lag == 2


def test_a_verify_walk_planned_once_the_last_step_is_cut_keeps_lag_one():
    engine, run = _engine(ahead=False, reads=False, resident=False)
    Engine._plan_verify_ahead(engine)
    assert run.lag == 1


@pytest.mark.parametrize("change, reason", [
    (dict(reads=False), "don't read their anchor off the device"),
    (dict(resident=False), "doesn't run on resident tables"),
    (dict(hosted=("bucket-8",)), r"captures \['bucket-8'\] still plan a resource on the host"),
    (dict(capped=False), "a batch past its captures runs eager"),
])
def test_a_verify_walk_scheduled_ahead_that_a_step_could_plan_on_the_host_is_refused(change, reason):
    """Planned ahead, a step's host lengths still count the entries the step before it may not keep."""
    engine, run = _engine(**change)
    with pytest.raises(RuntimeError, match=f"asynchronous verify on walk 'decode'.*{reason}"):
        Engine._plan_verify_ahead(engine)
    assert run.lag == 1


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
    runs = tuple(SimpleNamespace(apply_held=lambda name=name: applied.append(name)) for name in ("kv", "mtp"))
    engine = SimpleNamespace(_verify_runs={NODE: runs})
    Engine.apply_held_corrections(engine, NODE)
    Engine.apply_held_corrections(engine, "other")
    assert applied == ["kv", "mtp"]
