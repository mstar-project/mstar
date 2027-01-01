"""A pool's counts, without a manager around them. The counts used to be fields of ``KVManager`` that any of its methods
could change. A request's cached pages were given back on rank 0 without the other ranks' counts, and a state that two
requests held was counted against both."""
import sys

sys.path.insert(0, ".")

from mstar.engine.resources.kv.arena import new_page_arena
from mstar.engine.resources.kv.manager import CacheStream
from mstar.engine.resources.kv.pool import Pool

PAGES = 16


def _pool() -> Pool:
    pool = Pool({}, new_page_arena(PAGES), leads=True, check=None)
    pool._check = lambda: pool.assert_counted([], decides=True)
    return pool


def _request(pool: Pool, rid: str, pages: int, guaranteed: bool = False) -> None:
    pool._streams[rid] = {"main": CacheStream(page_indices=pool._arena.new_stream())}
    pool.classify(rid, guaranteed)
    pool.open(rid, pages)


def _take(pool: Pool, rid: str, pages: int) -> None:
    pool._streams[rid]["main"].page_indices.extend(pool._arena.acquire(pages))
    pool.recount(rid)


def test_the_room_leaves_out_what_a_request_was_allotted_until_it_leaves():
    pool = _pool()
    _request(pool, "a", 6)
    assert pool.room() == PAGES - 6

    _take(pool, "a", 4)
    assert pool.room() == PAGES - 6, "a page of the allotment was counted twice as it was taken"

    pages = pool._streams["a"]["main"].page_indices.tolist()
    pool.close("a")
    pool.release("a", pool._streams.pop("a")["main"], pages, windows=())
    assert pool.room() == PAGES


def test_a_guaranteed_request_lends_what_it_has_not_written():
    pool = _pool()
    _request(pool, "g", 10, guaranteed=True)
    assert pool.room() == PAGES - 10 and pool.spare() == PAGES

    _take(pool, "g", 3)
    assert pool.borrowable == 7 and pool.held_back("g") == 0


def test_undoing_a_growth_lends_again_what_it_took_back():
    pool = _pool()
    _request(pool, "g", 10, guaranteed=True)
    before = pool.room(), pool.borrowable

    pool.grow("g", 4, undoable=True)
    assert pool.borrowable == 6 and pool.held_back("g") == 4

    pool.undo_growth("g")
    assert (pool.room(), pool.borrowable) == before, "the growth left pages the request no longer lends"


def test_moving_a_request_frees_its_pages_and_what_it_was_still_owed():
    pool = _pool()
    _request(pool, "a", 6)
    _take(pool, "a", 4)
    assert pool.frees(["a"]) == 6
