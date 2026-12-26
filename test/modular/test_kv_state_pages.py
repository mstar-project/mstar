"""Recurrent state saved in the KV pool's pages.

A hybrid model's cached prompt is worth nothing without the recurrent state at its end, and the state nothing without
the KV before it. In one pool eviction can weigh them together, which only holds while a state leaves before the KV
page it is filed under, and leaves whole.
"""

import pytest
import test_kv_host_index
import torch
from test_kv_prefix_lease import _StubTransfer

from mstar.engine.resources.kv import manager as manager_mod
from mstar.engine.resources.kv.config import PagedKVConfig
from mstar.engine.resources.kv.keys import chain
from mstar.engine.resources.kv.manager import KVManager

PAGE = 4
CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def _no_transfer(monkeypatch):
    monkeypatch.setattr(manager_mod, "KVTransferManager", _StubTransfer)


def _manager(max_num_pages: int = 16) -> KVManager:
    kv = KVManager(
        cfg=PagedKVConfig(
            num_layers=3, num_kv_heads=2, head_dim=4, max_seq_len=4 * PAGE, page_size=PAGE,
            max_num_pages=max_num_pages,
        ),
        name="kv", joint_comm_group=None, transfer_engine_info=None, device=CPU, dtype=torch.bfloat16,
    )
    kv.enable_prefix_cache(b"root")
    return kv


def _rows(seed: int = 0) -> list[torch.Tensor]:
    """One slot of a conv tail and a delta rule state: two dtypes, and more bytes than a page has."""
    gen = torch.Generator().manual_seed(seed)
    return [torch.randn(2, 5, 3, generator=gen).to(torch.bfloat16), torch.randn(2, 13, 9, generator=gen)]


def _cached(kv: KVManager, tokens: list[int]) -> list[bytes]:
    """File each whole page of ``tokens`` as a finished request leaves it, and return their keys."""
    keys = chain([tokens[at:at + PAGE] for at in range(0, len(tokens), PAGE)])
    hit = kv._index.pages_for(keys)
    kv._arena.retain(hit)
    pages = [*hit, *kv._arena.acquire(len(keys) - len(hit))]
    kv._index.insert_run(keys, pages, None)
    kv._arena.release(pages)
    return keys


def _saved(kv: KVManager, states, key: bytes, seed: int = 0) -> list[int]:
    name = states.unfiled(key)
    pages = states.reserve(name)
    states.save(name, pages, _rows(seed))
    assert states.file(name, pages, key)
    return pages


def test_a_state_comes_back_with_the_bits_it_was_saved_with():
    kv = _manager()
    states = kv.keep_states("state", _rows())
    assert states.pages_each > 1, "a state of one page wouldn't test how the copy lays out several"
    keys = _cached(kv, list(range(2 * PAGE)))
    _saved(kv, states, keys[0], seed=1)
    _saved(kv, states, keys[1], seed=2)
    for key, seed in zip(keys, (1, 2), strict=True):
        back = [torch.zeros_like(row) for row in _rows()]
        states.load(back, states.find(key))
        assert all(map(torch.equal, back, _rows(seed)))
    kv.assert_pages_conserved()


def test_a_state_is_evicted_whole_and_before_the_kv_page_it_ends_on():
    kv = _manager()
    states = kv.keep_states("state", _rows())
    keys = _cached(kv, list(range(3 * PAGE)))
    _saved(kv, states, keys[2])
    # the prompt is read again and its state is not, so the state is the older of the two
    kv._index.touch(kv._index.pages_for(keys))
    free = kv._arena.num_free
    kv._evict(states.pages_each)
    assert states.find(keys[2]) is None and kv._arena.num_free == free + states.pages_each, "part of a state stays"
    assert kv._index.page_for(keys[2]) is not None, "a KV page went before the state filed under it"
    kv._index.assert_evictable()
    kv.assert_pages_conserved()


@pytest.mark.parametrize("prompts", [1, 2])
def test_a_state_left_behind_goes_first_unless_several_prompts_continue_from_its_page(prompts):
    """The next turn of a chat saves a state further on, and its old one would only take room from other chats. A
    system prompt's state is restored again and again."""
    kv = _manager(max_num_pages=32)
    states = kv.keep_states("state", _rows())
    shared = list(range(PAGE))
    for n in range(prompts):
        keys = _cached(kv, shared + [1000 + n] * PAGE)
    (other,) = _cached(kv, list(range(5000, 5000 + PAGE)))
    _saved(kv, states, other)
    states.touch(left := _saved(kv, states, keys[0]))

    states.leave_behind(keys[0], left)
    kv._evict(states.pages_each)

    assert (states.find(keys[0]) is None, states.find(other) is None) == (prompts == 1, prompts == 2)
    kv.assert_pages_conserved()


def test_a_kv_page_under_a_leased_state_cannot_be_evicted():
    kv = _manager()
    states = kv.keep_states("state", _rows())
    keys = _cached(kv, list(range(3 * PAGE)))
    _saved(kv, states, keys[1])
    length, pages = states.lease("r", keys)
    assert length == 2
    kv._evict(kv.config.max_num_pages)
    assert states.find(keys[1]) == pages and kv._index.pages_for(keys) == kv._index.pages_for(keys[:2])
    kv.assert_pages_conserved()
    states.release("r", pages)
    kv._evict(kv.config.max_num_pages)
    assert states.find(keys[1]) is None and not kv._index.num_pages(), "a returned lease still holds its pages"


def test_saving_a_state_takes_no_room_from_requests():
    """A state still being saved is cached data too. Held back from eviction, it would make a live request run short."""
    kv = _manager(max_num_pages=1 + 8)
    states = kv.keep_states("state", _rows())
    _cached(kv, list(range(4 * PAGE)))
    room = kv._room()
    pages = states.reserve(states.unfiled(b"writer"))
    assert kv._room() == room, "the pages reserved for a state are room a request can't take"
    kv._evict(8)
    assert kv._arena.num_free == 8
    # the forward that was writing the state commits after eviction took its pages
    before = kv.kv_cache.tensor.clone()
    states.save(states.unfiled(b"writer"), pages, _rows(1))
    assert torch.equal(kv.kv_cache.tensor, before), "the save wrote over pages a request may hold by now"
    kv.assert_pages_conserved()


def test_a_save_that_never_ran_leaves_its_pages_to_the_next_one():
    kv = _manager()
    states = kv.keep_states("state", _rows())
    pages = states.reserve(states.unfiled(b"writer"))
    assert states.reserve(states.unfiled(b"writer")) == pages, "each failed step would leave its pages behind"


def test_a_lease_never_takes_pages_that_requests_are_owed():
    """A lease keeps the state's pages from eviction. An admitted request counts on evicting them, and its step would
    raise when it couldn't."""
    kv = _manager()
    states = kv.keep_states("state", _rows())
    keys = _cached(kv, list(range(PAGE)))
    pages = _saved(kv, states, keys[0])
    kv._unused = kv._arena.num_free + 2
    assert states.lease("r", keys) == (0, None), "the lease took pages an admitted request is owed"
    kv._unused -= 1
    assert states.lease("r", keys) == (1, pages)
    kv._unused += states.pages_each
    assert states.lease("s", keys) == (1, pages), "a state another request holds costs no more room to lease"


def test_a_lease_never_takes_the_room_kept_for_the_head():
    kv = _manager()
    states = kv.keep_states("state", _rows())
    keys = _cached(kv, list(range(PAGE)))
    _saved(kv, states, keys[0])
    kv._kept = kv._room() - states.pages_each + 1
    assert states.lease("r", keys) == (0, None)
    kv._kept -= 1
    assert states.lease("r", keys)[0] == 1


def test_a_request_allotted_a_states_pages_leases_it_in_a_pool_others_are_owed(monkeypatch):
    kv = _manager()
    states = kv.keep_states("state", _rows())
    keys = _cached(kv, list(range(PAGE)))
    _saved(kv, states, keys[0])
    kv._kept = kv._room() + 1
    monkeypatch.setattr(kv, "spare_allotment", lambda rid, hit: states.pages_each)
    assert states.lease("r", keys)[0] == 1


def test_a_hit_that_needs_a_state_never_ends_at_an_image_inside_a_page():
    kv = _manager()
    ends = [(PAGE + 1, b"image")]
    assert kv._image_end(ends, held=PAGE, total=2 * PAGE)
    kv.keep_states("state", _rows())
    assert kv._image_end(ends, held=PAGE, total=2 * PAGE) is None


def test_the_first_state_filed_at_a_page_stays():
    """Two chats can end a reply on the same page, and a request may hold the first one's state."""
    kv = _manager()
    states = kv.keep_states("state", _rows())
    keys = _cached(kv, list(range(PAGE)))
    first = _saved(kv, states, keys[0])
    second = states.reserve(states.unfiled(b"another"))
    assert not states.file(states.unfiled(b"another"), second, keys[0])
    assert states.find(keys[0]) == first
    kv.assert_pages_conserved()


def test_two_pools_keep_their_states_apart_and_a_hit_stops_where_both_have_one():
    kv = _manager(max_num_pages=32)
    first, second = kv.keep_states("gdn", _rows()), kv.keep_states("seed", _rows())
    keys = _cached(kv, list(range(3 * PAGE)))
    for at in range(3):
        _saved(kv, first, keys[at])
    _saved(kv, second, keys[1])
    assert second.find(keys[2]) is None
    end, groups = kv._match_capped(keys, 3)
    assert (end, len(groups[0])) == (2 * PAGE, 2), "a hit past the shorter pool's state would skip tokens it never saw"


def test_a_pool_sized_at_boot_keeps_its_states_in_the_pages_it_grew_to():
    kv = _manager()
    kv.config.grows_at_boot = True
    states = kv.keep_states("state", _rows())
    kv.grow(4)
    keys = _cached(kv, list(range(PAGE)))
    pages = _saved(kv, states, keys[0], seed=3)
    back = [torch.zeros_like(row) for row in _rows()]
    states.load(back, pages)
    assert all(map(torch.equal, back, _rows(3))), "the state was written to the storage the pool gave up"
    kv.assert_pages_conserved()


def test_evicting_a_page_before_a_state_counts_for_the_requests_that_wait():
    """The last page was filed while only the index held the page before it, so eviction can take that one first. A
    waiting request's hit then ends before the state, whose pages it stops asking for."""
    kv = _manager()
    states = kv.keep_states("state", _rows())
    keys = _cached(kv, list(range(3 * PAGE)))
    kv._evict(1)
    last = kv._arena.acquire(1)
    kv._index.insert(keys[2], last[0], kv._index.page_for(keys[1]))
    kv._arena.release(last)
    _saved(kv, states, keys[2])
    before = kv._index_counts()

    kv._evict(1)

    assert kv._index.page_for(keys[1]) is None and states.find(keys[2]) is not None
    assert kv._index_counts() != before


@pytest.mark.parametrize("rows", [_rows, lambda: [torch.arange(8.0)]], ids=["three pages", "one page"])
def test_evicting_a_state_counts_for_the_requests_that_wait(rows):
    """A waiting request stops asking for an evicted state's pages, and the room doesn't move to show it."""
    kv = _manager()
    states = kv.keep_states("state", rows())
    keys = _cached(kv, list(range(2 * PAGE)))
    name = states.unfiled(keys[1])
    states.file(name, states.reserve(name), keys[1])
    before = kv._index_counts()
    kv._evict(states.pages_each)
    assert kv._index_counts() != before
    before = kv._index_counts()
    kv._evict(1)
    assert kv._index_counts() == before, "a KV page's eviction can only raise what a request asks for"


def test_states_stay_off_the_host_and_eviction_still_finds_every_page():
    """The host's lookups know no states. Evicting a state also leaves its KV page in the leaf heap twice, and a page
    whose copy to the host is still queued is passed over at first."""
    kv = test_kv_host_index._manager(max_num_pages=40, host_pages=64)
    states = kv.keep_states("state", [torch.zeros(3 * test_kv_host_index.PAGE_SIZE * 2 * 4)])
    test_kv_host_index._serve(kv, "a", list(range(5 * test_kv_host_index.PAGE_SIZE + 2)))
    key = kv.chain_key("a", "main", 5)
    name = states.unfiled(b"reply")
    pages = states.reserve(name)
    assert states.file(name, pages, key)
    states.release("b", states.lease("b", [key])[1])
    queued = kv._host_writes.queued.keys()
    assert not {name, states.filed(key)} & queued, "a state no hit on the host reads is copied there"
    states.drop(states.filed(key), pages)
    assert not kv._host_writes._device_only, "the name of every state ever dropped is kept"
    kv.remove_request("a")
    assert kv._evict(40) == 5
