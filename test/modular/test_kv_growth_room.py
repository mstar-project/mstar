"""Admission leaves the pages running requests take next. A prompt admitted into the last free pages was the newest
request when one of them needed its next page, so it was dropped and computed again."""

from __future__ import annotations

from functools import partial

import pytest
import test_kv_host_index as host
from test_kv_admission import _remove
from test_kv_preemption import (
    _admitted,
    _drop,
    _make_room,
    _pool,
    _preempt,
    _ready,
    _request,
    _runner,
    _running,
    _short,
    _step,
    _stub_transfer,  # noqa: F401, the transfer manager a pool without a GPU takes
)
from test_kv_prefix_lease import NODE, PAGE_SIZE, WALK, _window_manager
from test_send_registration_failure import _decode_step, _postprocess_worker

from mstar.engine.resources.kv import manager as manager_mod
from mstar.engine.resources.kv.config import KVReqConfig, PrefixSpan, StreamLayout


@pytest.fixture(autouse=True)
def _check_counts(monkeypatch):
    monkeypatch.setattr(manager_mod, "_DEBUG_ASSERTS", True)


def test_a_prompt_waits_while_it_would_take_the_pages_running_requests_take_next():
    kv = _pool()
    _running(kv, "r", 3, arrival=0)
    _running(kv, "s", 3, arrival=1)
    _request(kv, "p", 3, arrival=2)
    assert not _ready(kv, "p"), "p was admitted with one page left for r and s, and is the first either drops"

    _remove(kv, "s")
    assert _ready(kv, "p"), "p still waits, with a page left for r"


def test_running_requests_take_the_pages_a_prompt_left_them():
    kv = _pool()
    _running(kv, "r", 3, arrival=0)
    _running(kv, "s", 3, arrival=1)
    _running(kv, "p", 2, arrival=2)

    assert _step(kv, "r", 1).ok and _step(kv, "s", 1).ok


def test_a_request_behind_the_first_one_leaves_them_too():
    kv = _pool()
    _running(kv, "r", 4, arrival=0)
    _request(kv, "h", 8, arrival=1)
    _request(kv, "p", 6, arrival=2, decodes=0)

    assert not _ready(kv, "h") and not _ready(kv, "p"), "p passed h into the page r takes next"


def test_a_prompt_as_large_as_the_pool_is_admitted_alone():
    kv = _pool()
    _request(kv, "p", 10, arrival=0)

    assert _ready(kv, "p"), "a page was left with no other request to take it"


@pytest.mark.parametrize("decodes", [0, PAGE_SIZE], ids=["its prompt's last page", "its reply's last page"])
def test_no_page_is_left_for_a_request_that_holds_all_it_can_take(decodes):
    kv = _pool()
    _running(kv, "r", 3, arrival=0, decodes=decodes)
    assert not decodes or _step(kv, "r", decodes).ok
    _request(kv, "p", kv.pool.room(), arrival=1, decodes=0)

    assert _ready(kv, "p"), "p waits for a page r can't take"


def test_a_passer_back_from_a_drop_is_left_a_page():
    """p passed h with room for its whole reply. Dropped, it returns with its prompt and a page alone."""
    kv = _pool()
    _running(kv, "x", 4, arrival=0)
    _request(kv, "h", 8, arrival=1)
    _request(kv, "p", 1, arrival=2)
    assert not _ready(kv, "h") and _ready(kv, "p") and kv.pool.allotments["p"].next_pages == 0
    assert _step(kv, "p", PAGE_SIZE).ok

    _drop(kv, "p")
    _remove(kv, "h")
    assert _admitted(kv, "p")

    assert kv.pool.allotments["p"].next_pages == 1


def test_a_guaranteed_request_leaves_no_page_since_it_can_take_back_what_it_needs():
    kv = _pool()
    kv.moves = False  # so its room counts only free pages
    _running(kv, "r", 5, arrival=0)
    _request(kv, "g", 1, arrival=1, guaranteed=True)

    assert _ready(kv, "g"), "a stream waits for a page r has yet to need"


def test_a_request_that_turns_guaranteed_is_left_no_page():
    kv = _pool()
    kv._cpu_pool = host._HostPool(1)
    _running(kv, "r", 1, arrival=0, rebuildable=False)
    assert kv.pool.allotments["r"].next_pages == 1

    assert _step(kv, "r", 1).ok and "r" in kv.pool.guaranteed, "the host had room for r's second page"
    assert kv.pool.allotments["r"].next_pages == 0


@pytest.mark.parametrize("pool, growth, labels, pages", [
    (_pool, 1, ["main", "cfg_img"], 2),
    (partial(_pool, 41), 3 * PAGE_SIZE, ["main"], 3),
    (_window_manager, 1, ["main"], 2),
], ids=["a reply under two prompts", "a frame of three pages", "a layer group with a window"])
def test_a_request_is_left_every_page_its_next_iteration_can_take(pool, growth, labels, pages):
    kv = pool()
    kv.admission.local_loops = {"decode"}
    layout = StreamLayout(spans=(PrefixSpan(PAGE_SIZE, PAGE_SIZE, WALK),), growth=(("decode", growth),))
    _runner(kv).ingest_request("r", {"kv": KVReqConfig(
        kv_layout=dict.fromkeys(labels, layout), loop_caps={"decode": 4 * PAGE_SIZE},
        needed_labels_per_node_walk={(NODE, WALK): labels},
    )}, 0)
    assert _ready(kv, "r")

    assert kv.pool.allotments["r"].next_pages == pages


def test_the_oldest_request_leaves_no_page():
    """v moves the newer c and d and is never moved for them. Leaving them pages kept it waiting until they finished,
    with every newer prompt held back behind it."""
    kv = _pool()
    _request(kv, "v", 7, arrival=0, decodes=PAGE_SIZE)
    _running(kv, "c", 1, arrival=1)
    _running(kv, "d", 1, arrival=2)
    _request(kv, "p", 7, arrival=3, decodes=PAGE_SIZE)

    assert not _ready(kv, "p") and _ready(kv, "v")


def test_the_oldest_request_leaves_no_page_when_it_returns_from_a_drop():
    kv = _pool()
    _running(kv, "r", 3, arrival=0)
    _running(kv, "v", 7, arrival=1, decodes=PAGE_SIZE)
    assert _preempt(kv, "r", _short(kv, "r"), droppable=lambda rid: True).to_drop == ["v"]
    _drop(kv, "v")
    _running(kv, "c", 1, arrival=2)
    _running(kv, "d", 1, arrival=3)
    assert not _admitted(kv, "v")
    _remove(kv, "r")
    assert kv.pool.room() == kv._dropped["v"].returns and kv.pool.next_pages == 2

    assert _admitted(kv, "v")


def test_a_reload_counts_what_the_request_takes_next_again():
    kv = _pool()
    kv._cpu_pool = host._HostPool(64)
    _running(kv, "r", 3, arrival=0, decodes=PAGE_SIZE)
    assert _step(kv, "r", PAGE_SIZE).ok
    kv.offload("r")
    assert kv.reload("r")
    _request(kv, "p", 6, arrival=1)

    assert _ready(kv, "p"), "p waits for a page r can't take"


def test_a_dropped_request_returns_only_with_the_pages_left_that_others_take_next():
    """v, dropped for r's next page, returned as soon as its own pages fit, and was dropped again for the one after."""
    kv = _pool()
    _running(kv, "r", 3, arrival=0)
    _running(kv, "s", 3, arrival=1)
    _running(kv, "v", 4, arrival=2)
    assert _preempt(kv, "r", _short(kv, "r"), droppable=lambda rid: True).to_drop == ["v"]
    _drop(kv, "v")
    assert _step(kv, "r", 1).ok
    _remove(kv, "s")
    assert kv._dropped["v"].returns == kv.pool.room()

    assert not _admitted(kv, "v"), "v returned into the page r takes next"
    _remove(kv, "r")
    assert _admitted(kv, "v")


def test_no_request_is_moved_to_leave_it_a_page():
    """n1 and n2 wait holding their pages, and p, older, needs 5. Moving n2 covers it."""
    kv = _pool()
    _running(kv, "o", 1, arrival=0, decodes=0)
    _running(kv, "n1", 4, arrival=2)
    _running(kv, "n2", 5, arrival=3)
    for rid in ("n2", "n1"):
        assert _preempt(kv, rid, _short(kv, rid), droppable=lambda rid: False).queued
        _runner(kv).readmit(rid, NODE)
    _request(kv, "p", 5, arrival=1)
    assert not _admitted(kv, "p")

    assert _make_room(kv, droppable=lambda rid: True).to_drop == ["n2"], "n1 was moved to leave n1 a page"


def test_no_page_is_left_for_a_request_whose_reply_ended():
    """k's text has ended and its speech hasn't, so its KV stays. A drop and a return don't count it again."""
    kv = _pool()
    _running(kv, "r", 5, arrival=0)
    _running(kv, "k", 5, arrival=1)
    _runner(kv).stop_growing(["k"], NODE)
    assert kv.pool.next_pages == 1, "a page is left for k beside the one for r"

    assert _preempt(kv, "r", _short(kv, "r"), droppable=lambda rid: True).to_drop == ["k"]
    _drop(kv, "k")
    _remove(kv, "r")
    assert _admitted(kv, "k")
    _request(kv, "p", kv.pool.room(), arrival=2)

    assert _ready(kv, "p"), "p waits for a page k never takes"


def test_a_step_reports_the_replies_that_ended_in_it():
    """0's loop stops, and 1's prompt samples a stop token, so its loop never starts."""
    w = _postprocess_worker(refuse=set(), innermost_loop_by_node={("decode", "llm"): "decode"})
    pending, outputs = _decode_step([0, 1, 2], final_stream={0})
    pending.node_batch.partition_done_rids.add(1)

    w.pipeline._finish_step(pending, outputs)

    assert w.log.ended == [("llm", {0, 1})]
