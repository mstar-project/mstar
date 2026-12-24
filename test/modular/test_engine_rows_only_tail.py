"""A rows-only step has no per-request outputs, so no request's ``postprocess``
runs; a step on the unbatched forward (per request or a single row) is not
rows-only."""
import threading
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")

from mstar.model.submodule_base import BatchedModelOutput, NodeSubmodule  # noqa: E402
from mstar.testing_utils.engine import make_engine, make_mgmt  # noqa: E402


class _Plain(NodeSubmodule):
    def prepare_inputs(self, *a, **kw):
        return None

    def forward(self, *a, **kw):
        return None


def _engine(sub):
    eng = make_engine(_submodules={"llm": make_mgmt(submodule=sub)})
    eng.per_request_tails = []
    eng.postprocess_batch = lambda batch, outputs: eng.per_request_tails.append(batch)
    return eng


def _batch(rows_only):
    return SimpleNamespace(
        node_name="llm", admit_error=None, rows_only=rows_only, cached_rids=set(),
        per_request_info_wrapped={1: object()}, inputs=[object()],
    )


def test_a_rows_only_step_runs_no_per_request_postprocess():
    eng = _engine(_Plain.__new__(_Plain))
    out = BatchedModelOutput()
    eng.exec = lambda batch: out
    assert eng.exec_and_postprocess(_batch(rows_only=True)) is out
    assert eng.per_request_tails == [], "a rows-only step has no per-request outputs to finish"
    eng.exec_and_postprocess(_batch(rows_only=False))
    assert len(eng.per_request_tails) == 1


@pytest.mark.parametrize("rids", [[1, 2], [1]])
def test_an_unbatched_step_clears_rows_only(rids):
    eng = _engine(_Plain.__new__(_Plain))
    eng._device = SimpleNamespace(type="cpu")
    eng._autocast_dtype_for = lambda sub: None
    eng.reserve_replay_slot = lambda batch: None
    seen = {}

    def _per_request(batch):
        seen["rows_only"] = batch.rows_only
        return BatchedModelOutput()

    eng._exec_per_request = _per_request
    eng._exec_single = _per_request
    batch = SimpleNamespace(
        node_name="llm", request_ids=rids, rows_only=True, running_batched=False,
        step_context=SimpleNamespace(slot_lease=None, graph_walk="decode", rebuild_rids=frozenset(), repeats=1),
        exec_timings=SimpleNamespace(start=None), admit_error=None,
        outputs_ready=threading.Event(), release_waiters=lambda: None,
        preplanned_rids=None, preplan_event=None,
    )
    eng.exec(batch)
    assert seen["rows_only"] is False and batch.rows_only is False
    assert eng._loopback_steps == {}
