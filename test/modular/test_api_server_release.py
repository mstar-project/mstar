"""Unit tests for ``APIServer.release_request`` and ``APIServer.release_submission``."""

import threading
import types

from api_server_helpers import make_test_api_server

from mstar.api_server.entrypoint import APIServer


class _PreprocessWorker:
    def __init__(self):
        self.submitted, self.aborted = [], []

    def new_request(self, inp):
        self.submitted.append(inp.request_id)

    def abort_request(self, key):
        self.aborted.append(key)


class _Metrics:
    def __init__(self):
        self.outcomes = []

    def record(self, req, outcome):
        self.outcomes.append((req.request_id, outcome))


def test_release_request_aborts_only_requests_still_running():
    aborted = []
    done, running = threading.Event(), threading.Event()
    done.set()
    server = types.SimpleNamespace(
        request_lock=threading.Lock(),
        _live={"done": "done#1", "running": "running#2"},
        pending_requests={
            "done#1": types.SimpleNamespace(event=done),
            "running#2": types.SimpleNamespace(event=running),
        },
        _retire=lambda key: None,
        _record_end=lambda req, outcome: None,
        abort_submission=aborted.append,
    )
    APIServer.release_request(server, "done")
    APIServer.release_request(server, "running")
    assert aborted == ["running#2"] and "done#1" not in server.pending_requests


def test_release_submission_counts_a_finished_submission_once_as_abort():
    """A submission that already finished before being released is dropped without
    aborting the data worker and is recorded once with outcome ``abort``."""
    metrics = _Metrics()
    server = make_test_api_server(preprocess_worker=_PreprocessWorker(), metrics=metrics)
    server.submit_request(input_modalities=["text"], output_modalities=["text"], request_id="r1")
    key = server.submission_key("r1")
    server.pending_requests[key].event.set()

    server.release_submission(key)
    server.release_submission(key)

    assert key not in server.pending_requests and "r1" not in server._live
    assert server.preprocess_worker.aborted == []
    assert metrics.outcomes == [("r1", "abort")]


def test_release_submission_targets_its_own_submission_not_a_later_one():
    """The first submission finished and the client resubmitted its id before
    the first stream released: releasing the old key leaves the new one alone."""
    server = make_test_api_server(preprocess_worker=_PreprocessWorker())
    server.submit_request(input_modalities=["text"], output_modalities=["text"], request_id="r1")
    old = server.submission_key("r1")
    server.pending_requests[old].event.set()

    server.submit_request(input_modalities=["text"], output_modalities=["text"], request_id="r1")
    new = server.submission_key("r1")
    assert new != old

    server.release_submission(old)

    assert old not in server.pending_requests and new in server.pending_requests
    assert server._live["r1"] == new
    assert server.preprocess_worker.aborted == []
