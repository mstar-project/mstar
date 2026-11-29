"""Sleep and wake in the conductor's generation control: pause, release every rank's GPU
memory, map it back, continue. Driven like `test_generation_control`, with worker ranks
played by hand."""
from __future__ import annotations

import torch
from test_generation_control import (
    WORKERS,
    _ack,
    _ack_all,
    _answers,
    _conductor,
    _failures,
    _finish_drain,
    _new_request,
    _paused,
    _request_data,
    _steps,
)
from test_worker_weight_control import _Deployment

from mstar.conductor.generation_control import GenerationState
from mstar.utils.ipc_format import (
    ContinueGeneration,
    PauseGeneration,
    SleepEngine,
    UpdateWeightsFromDisk,
    WakeEngine,
    WeightOp,
)


def _asleep(c):
    c._generation.sleep(SleepEngine(op_id="sleep", mode="wait"))
    c._generation.tick(len(c.requests))
    _ack_all(c, WeightOp.QUIESCE)
    _ack_all(c, WeightOp.RELEASE)
    assert _answers(c, "sleep")[-1].status == 200
    return c


def test_sleep_from_serving_waits_for_requests_then_releases():
    c = _conductor({"r1": _request_data()})
    c._generation.sleep(SleepEngine(op_id="s", mode="wait"))
    assert c._generation.state is GenerationState.DRAINING
    c._generation.tick(len(c.requests))
    assert not _steps(c), "no rank is asked anything while a request runs"

    c.requests.pop("r1")
    _finish_drain(c, "r1")
    c._generation.tick(0)
    _ack_all(c, WeightOp.QUIESCE)
    # the pause the sleep started has no client: only the sleep is answered, after the release
    assert _answers(c) == []
    assert [peer for peer, _ in _steps(c, WeightOp.RELEASE)] == WORKERS
    assert c._generation.state is GenerationState.RELEASING

    _ack_all(c, WeightOp.RELEASE)
    (answer,) = _answers(c, "s")
    assert (answer.status, answer.state, answer.paused) == (200, "asleep", True)


def test_sleep_while_paused_releases_at_once():
    c = _paused(_conductor())
    c._generation.sleep(SleepEngine(op_id="s"))
    assert c._generation.state is GenerationState.RELEASING
    _ack_all(c, WeightOp.RELEASE)
    assert _answers(c, "s")[-1].status == 200


def test_asleep_refuses_requests_continue_and_updates_and_reports_paused():
    c = _asleep(_conductor())
    c._generation.resume(ContinueGeneration(op_id="c"))
    assert _answers(c, "c")[-1].status == 409
    assert "wake_up" in _answers(c, "c")[-1].error_message
    c._generation.update(UpdateWeightsFromDisk(op_id="u", model_path="/w", weight_version="v1"))
    assert _answers(c, "u")[-1].status == 409
    c._generation.pause(PauseGeneration(op_id="p", mode="wait"))
    assert _answers(c, "p")[-1].status == 200
    c._generation.sleep(SleepEngine(op_id="again"))
    assert _answers(c, "again")[-1].status == 200
    assert c._generation.paused


def test_wake_maps_back_then_verifies_and_serves():
    c = _asleep(_conductor())
    c._generation.wake(WakeEngine(op_id="w"))
    assert c._generation.state is GenerationState.RESTORING
    _ack_all(c, WeightOp.RESTORE)
    assert c._generation.state is GenerationState.VERIFYING
    assert _answers(c, "w") == []
    _ack_all(c, WeightOp.VERIFY)
    (answer,) = _answers(c, "w")
    assert (answer.status, answer.state, answer.paused) == (200, "serving", False)
    # serving: another wake answers at once
    c._generation.wake(WakeEngine(op_id="w2"))
    assert _answers(c, "w2")[-1].status == 200


def test_a_rank_that_fails_to_release_leaves_it_asleep_and_wake_recovers():
    c = _conductor()
    c._generation.sleep(SleepEngine(op_id="s", mode="wait"))
    c._generation.tick(0)
    _ack_all(c, WeightOp.QUIESCE)
    _ack_all(c, WeightOp.RELEASE, errors={"worker_1": "RuntimeError: cuMemUnmap failed"})
    answer = _answers(c, "s")[-1]
    assert answer.status == 500 and answer.state == "asleep"
    assert "worker_1" in answer.error_message
    c._generation.wake(WakeEngine(op_id="w"))
    _ack_all(c, WeightOp.RESTORE)
    _ack_all(c, WeightOp.VERIFY)
    assert _answers(c, "w")[-1].status == 200


def test_a_rank_that_fails_to_map_back_stays_asleep_until_wake_succeeds():
    c = _asleep(_conductor())
    c._generation.wake(WakeEngine(op_id="w1"))
    _ack(c, WeightOp.RESTORE, "worker_0")
    _ack(c, WeightOp.RESTORE, "worker_1", error="OutOfMemoryError: no room on the GPU")
    answer = _answers(c, "w1")[-1]
    assert (answer.status, answer.state) == (500, "asleep")
    c._generation.wake(WakeEngine(op_id="w2"))
    _ack_all(c, WeightOp.RESTORE)
    _ack_all(c, WeightOp.VERIFY)
    assert _answers(c, "w2")[-1].status == 200


def test_a_pause_during_a_wake_keeps_the_deployment_paused():
    c = _asleep(_conductor())
    c._generation.wake(WakeEngine(op_id="w"))
    c._generation.pause(PauseGeneration(op_id="p", mode="wait"))
    assert _answers(c, "p") == [], "answered once the wake's verify ends"
    _ack_all(c, WeightOp.RESTORE)
    _ack_all(c, WeightOp.VERIFY)
    assert _answers(c, "p")[-1].status == 200
    assert _answers(c, "w")[-1].status == 409
    assert c._generation.state is GenerationState.PAUSED


def test_a_pause_during_a_failed_wake_is_answered_asleep():
    c = _asleep(_conductor())
    c._generation.wake(WakeEngine(op_id="w"))
    c._generation.pause(PauseGeneration(op_id="p", mode="wait"))
    _ack_all(c, WeightOp.RESTORE, errors={"worker_0": "OutOfMemoryError: no room"})
    assert _answers(c, "w")[-1].status == 500
    assert (_answers(c, "p")[-1].status, _answers(c, "p")[-1].state) == (200, "asleep")


def test_a_sleep_after_a_failed_release_releases_again():
    c = _conductor()
    c._generation.sleep(SleepEngine(op_id="s1", mode="wait"))
    c._generation.tick(0)
    _ack_all(c, WeightOp.QUIESCE)
    _ack_all(c, WeightOp.RELEASE, errors={"worker_1": "RuntimeError: cuMemUnmap failed"})
    assert _answers(c, "s1")[-1].status == 500
    c._generation.sleep(SleepEngine(op_id="s2"))
    assert len(_steps(c, WeightOp.RELEASE)) == 4, "every rank is asked to release again"
    _ack_all(c, WeightOp.RELEASE)
    assert _answers(c, "s2")[-1].status == 200
    c._generation.sleep(SleepEngine(op_id="s3"))
    assert _answers(c, "s3")[-1].status == 200 and len(_steps(c, WeightOp.RELEASE)) == 4


def test_a_rank_that_never_confirms_idle_fails_the_sleep():
    c = _conductor(timeout_s=5.0)
    c._generation.sleep(SleepEngine(op_id="s", mode="wait"))
    c._generation.tick(0)
    _ack(c, WeightOp.QUIESCE, "worker_0")
    c.clock.now = 10.0
    c._generation.tick(0)
    answer = _answers(c, "s")[-1]
    assert answer.status == 504 and answer.state == "paused"
    assert not _steps(c, WeightOp.RELEASE)
    # paused, nothing released: wake resumes as continue would
    c._generation.wake(WakeEngine(op_id="w"))
    _ack_all(c, WeightOp.VERIFY)
    assert _answers(c, "w")[-1].status == 200


def test_continue_while_draining_cancels_the_sleep():
    c = _conductor({"r1": _request_data()})
    c._generation.sleep(SleepEngine(op_id="s", mode="wait"))
    c._generation.resume(ContinueGeneration(op_id="c"))
    assert _answers(c, "s")[-1].status == 409
    assert _answers(c, "c")[-1].status == 200
    assert c._generation.state is GenerationState.SERVING


def test_sleep_refuses_a_bad_mode_and_a_running_update():
    c = _conductor()
    c._generation.sleep(SleepEngine(op_id="bad", mode="keep"))
    assert _answers(c, "bad")[-1].status == 400
    c = _paused(_conductor())
    c._generation.update(UpdateWeightsFromDisk(op_id="u", model_path="/w", weight_version="v1"))
    c._generation.sleep(SleepEngine(op_id="s"))
    assert _answers(c, "s")[-1].status == 409


def test_new_requests_get_503_while_asleep():
    c = _asleep(_conductor())
    c._ingest_request(_new_request("late"))
    assert c.admitted == []
    assert _failures(c) == {"late": (503, "generation is paused")}


# ── through the workers' WeightOps ───────────────────────────────────────────


class _SleepEngine:
    """The engine calls a rank makes for sleep and wake; ``fail`` names one that raises."""

    def __init__(self, fail=None):
        self.calls = []
        self.fail = fail

    def drop_cross_request_state(self, salt):
        self.calls.append(("drop", salt))

    def release_memory(self):
        self.calls.append(("release",))
        if self.fail == "release":
            raise RuntimeError("cuMemUnmap failed")
        return 1 << 30

    def restore_memory(self):
        self.calls.append(("restore",))
        if self.fail == "restore":
            raise torch.cuda.OutOfMemoryError("wake_up: no room on the GPU")
        return 1 << 30


def test_every_rank_releases_once_idle_and_maps_back_on_wake():
    engines = [_SleepEngine(), _SleepEngine()]
    d = _Deployment(engines)
    d.control.sleep(SleepEngine(op_id="s", mode="wait"))
    d.run(passes=6)
    assert d.answer("s").status == 200 and d.answer("s").state == "asleep"
    # each rank drops its prefix cache under a salt every rank shares, then releases
    salts = {e.calls[0][1] for e in engines}
    assert len(salts) == 1 and salts.pop().startswith("sleep:")
    d.control.wake(WakeEngine(op_id="w"))
    d.run(passes=6)
    assert d.answer("w").status == 200 and d.answer("w").state == "serving"
    # once per sleep: the restore drops nothing more
    assert [c[0] for c in engines[0].calls] == ["drop", "release", "restore"]


def test_a_rank_whose_restore_fails_keeps_the_deployment_asleep():
    engines = [_SleepEngine(), _SleepEngine(fail="restore")]
    d = _Deployment(engines)
    d.control.sleep(SleepEngine(op_id="s", mode="wait"))
    d.run(passes=6)
    d.control.wake(WakeEngine(op_id="w"))
    d.run(passes=6)
    answer = d.answer("w")
    assert answer.status == 500 and answer.state == "asleep"
    assert "OutOfMemoryError" in answer.ranks["worker_1"]


def test_a_rank_with_work_left_refuses_to_release():
    engines = [_SleepEngine(), _SleepEngine()]
    d = _Deployment(engines)
    assert d.pause().status == 200
    d.workers["worker_0"].runtime.counts = (1, 0, 0)
    d.control.sleep(SleepEngine(op_id="s"))
    d.run(passes=6)
    answer = d.answer("s")
    assert answer.status == 500 and "not idle" in answer.ranks["worker_0"]
    assert engines[0].calls == []
    # once idle, the wake has the refusing rank drop under the same salt as the others,
    # before it serves: the ranks' prefix caches stay in step
    d.workers["worker_0"].runtime.counts = (0, 0, 0)
    d.control.wake(WakeEngine(op_id="w"))
    d.run(passes=6)
    assert d.answer("w").status == 200
    assert engines[0].calls[0] == ("drop", engines[1].calls[0][1])
    assert [c[0] for c in engines[1].calls] == ["drop", "release", "restore"]


def test_a_sleep_after_a_failed_wake_releases_again():
    c = _asleep(_conductor())
    c._generation.wake(WakeEngine(op_id="w"))
    _ack(c, WeightOp.RESTORE, "worker_0")
    _ack(c, WeightOp.RESTORE, "worker_1", error="OutOfMemoryError: no room")
    c._generation.sleep(SleepEngine(op_id="s2"))
    releases = _steps(c, WeightOp.RELEASE)
    assert len(releases) == 4, "worker_0 holds its memory again"
    # the same sleep cycle: no rank drops its cache a second time
    assert releases[-1][1].sleep_cycle == _steps(c, WeightOp.RESTORE)[-1][1].sleep_cycle
    _ack_all(c, WeightOp.RELEASE)
    assert _answers(c, "s2")[-1].status == 200
