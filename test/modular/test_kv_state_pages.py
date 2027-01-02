"""Recurrent state saved in the KV pool's pages.

A hybrid model's cached prompt is worth nothing without the recurrent state at its end, and the state nothing without
the KV before it. In one pool eviction can weigh them together, which only holds while a state leaves before the KV
page it is filed under, and leaves whole.
"""

import pytest
import test_kv_host_index
import test_kv_prefix_offload
import torch
from test_kv_prefix_lease import _StubTransfer

from mstar.engine.resources import StepAllowance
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
    states = kv.prefix_cache.keep_states("state", _rows())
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
    states = kv.prefix_cache.keep_states("state", _rows())
    keys = _cached(kv, list(range(3 * PAGE)))
    _saved(kv, states, keys[2])
    # the prompt is read again and its state is not, so the state is the older of the two
    kv._index.touch(kv._index.pages_for(keys))
    free = kv._arena.num_free
    kv.evict(states.pages_each)
    assert states.find(keys[2]) is None and kv._arena.num_free == free + states.pages_each, "part of a state stays"
    assert kv._index.page_for(keys[2]) is not None, "a KV page went before the state filed under it"
    kv._index.assert_evictable()
    kv.assert_pages_conserved()


@pytest.mark.parametrize("prompts", [1, 2])
def test_a_state_left_behind_goes_first_unless_several_prompts_continue_from_its_page(prompts):
    """The next turn of a chat saves a state further on, and its old one would only take room from other chats. A
    system prompt's state is restored again and again."""
    kv = _manager(max_num_pages=32)
    states = kv.prefix_cache.keep_states("state", _rows())
    shared = list(range(PAGE))
    for n in range(prompts):
        keys = _cached(kv, shared + [1000 + n] * PAGE)
    (other,) = _cached(kv, list(range(5000, 5000 + PAGE)))
    _saved(kv, states, other)
    states.touch(left := _saved(kv, states, keys[0]))

    states.leave_behind(keys[0], left)
    kv.evict(states.pages_each)

    assert (states.find(keys[0]) is None, states.find(other) is None) == (prompts == 1, prompts == 2)
    kv.assert_pages_conserved()


def test_a_kv_page_under_a_leased_state_cannot_be_evicted():
    kv = _manager()
    states = kv.prefix_cache.keep_states("state", _rows())
    keys = _cached(kv, list(range(3 * PAGE)))
    _saved(kv, states, keys[1])
    length, pages = states.lease("r", keys)
    assert length == 2
    kv.evict(kv.config.max_num_pages)
    assert states.find(keys[1]) == pages and kv._index.pages_for(keys) == kv._index.pages_for(keys[:2])
    kv.assert_pages_conserved()
    states.release("r", pages)
    kv.evict(kv.config.max_num_pages)
    assert states.find(keys[1]) is None and not kv._index.num_pages(), "a returned lease still holds its pages"


def test_saving_a_state_takes_no_room_from_requests():
    """A state still being saved is cached data too. Held back from eviction, it would make a live request run short."""
    kv = _manager(max_num_pages=1 + 8)
    states = kv.prefix_cache.keep_states("state", _rows())
    _cached(kv, list(range(4 * PAGE)))
    room = kv.pool.room()
    pages = states.reserve(states.unfiled(b"writer"))
    assert kv.pool.room() == room, "the pages reserved for a state are room a request can't take"
    kv.evict(8)
    assert kv._arena.num_free == 8
    # the forward that was writing the state commits after eviction took its pages
    before = kv.kv_cache.tensor.clone()
    states.save(states.unfiled(b"writer"), pages, _rows(1))
    assert torch.equal(kv.kv_cache.tensor, before), "the save wrote over pages a request may hold by now"
    kv.assert_pages_conserved()


def test_a_save_that_never_ran_leaves_its_pages_to_the_next_one():
    kv = _manager()
    states = kv.prefix_cache.keep_states("state", _rows())
    pages = states.reserve(states.unfiled(b"writer"))
    assert states.reserve(states.unfiled(b"writer")) == pages, "each failed step would leave its pages behind"


def test_a_lease_never_takes_pages_that_requests_are_owed():
    """A lease keeps the state's pages from eviction. An admitted request counts on evicting them, and its step would
    raise when it couldn't."""
    kv = _manager()
    states = kv.prefix_cache.keep_states("state", _rows())
    keys = _cached(kv, list(range(PAGE)))
    pages = _saved(kv, states, keys[0])
    kv.pool.unused = kv._arena.num_free + 2
    assert states.lease("r", keys) == (0, None), "the lease took pages an admitted request is owed"
    kv.pool.unused -= 1
    assert states.lease("r", keys) == (1, pages)
    kv.pool.unused += states.pages_each
    assert states.lease("s", keys) == (1, pages), "a state another request holds costs no more room to lease"


def test_a_lease_never_takes_the_room_kept_for_the_head():
    kv = _manager()
    states = kv.prefix_cache.keep_states("state", _rows())
    keys = _cached(kv, list(range(PAGE)))
    _saved(kv, states, keys[0])
    kv.admission._kept["head"] = kv.pool.room() - states.pages_each + 1
    assert states.lease("r", keys) == (0, None)
    kv.admission._kept["head"] -= 1
    assert states.lease("r", keys)[0] == 1


def test_a_request_allotted_a_states_pages_leases_it_in_a_pool_others_are_owed(monkeypatch):
    kv = _manager()
    states = kv.prefix_cache.keep_states("state", _rows())
    keys = _cached(kv, list(range(PAGE)))
    _saved(kv, states, keys[0])
    kv.admission._kept["head"] = kv.pool.room() + 1
    monkeypatch.setattr(kv, "spare_allotment", lambda rid, hit: states.pages_each)
    assert states.lease("r", keys)[0] == 1


def test_a_hit_that_needs_a_state_never_ends_at_an_image_inside_a_page():
    kv = _manager()
    ends = [(PAGE + 1, b"image")]
    assert kv.prefix_cache._image_end(ends, held=PAGE, total=2 * PAGE)
    kv.prefix_cache.keep_states("state", _rows())
    assert kv.prefix_cache._image_end(ends, held=PAGE, total=2 * PAGE) is None


def test_the_first_state_filed_at_a_page_stays():
    """Two chats can end a reply on the same page, and a request may hold the first one's state."""
    kv = _manager()
    states = kv.prefix_cache.keep_states("state", _rows())
    keys = _cached(kv, list(range(PAGE)))
    first = _saved(kv, states, keys[0])
    second = states.reserve(states.unfiled(b"another"))
    assert not states.file(states.unfiled(b"another"), second, keys[0])
    assert states.find(keys[0]) == first
    kv.assert_pages_conserved()


def test_two_pools_keep_their_states_apart_and_a_hit_stops_where_both_have_one():
    kv = _manager(max_num_pages=32)
    first, second = kv.prefix_cache.keep_states("gdn", _rows()), kv.prefix_cache.keep_states("seed", _rows())
    keys = _cached(kv, list(range(3 * PAGE)))
    for at in range(3):
        _saved(kv, first, keys[at])
    _saved(kv, second, keys[1])
    assert second.find(keys[2]) is None
    end, groups = kv.prefix_cache._match_capped(keys, 3)
    assert (end, len(groups[0])) == (2 * PAGE, 2), "a hit past the shorter pool's state would skip tokens it never saw"


def test_a_pool_sized_at_boot_keeps_its_states_in_the_pages_it_grew_to():
    kv = _manager()
    kv.config.grows_at_boot = True
    states = kv.prefix_cache.keep_states("state", _rows())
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
    states = kv.prefix_cache.keep_states("state", _rows())
    keys = _cached(kv, list(range(3 * PAGE)))
    kv.evict(1)
    last = kv._arena.acquire(1)
    kv._index.insert(keys[2], last[0], kv._index.page_for(keys[1]))
    kv._arena.release(last)
    _saved(kv, states, keys[2])
    before = kv.pool.index_counts()

    kv.evict(1)

    assert kv._index.page_for(keys[1]) is None and states.find(keys[2]) is not None
    assert kv.pool.index_counts() != before


@pytest.mark.parametrize("rows", [_rows, lambda: [torch.arange(8.0)]], ids=["three pages", "one page"])
def test_evicting_a_state_counts_for_the_requests_that_wait(rows):
    """A waiting request stops asking for an evicted state's pages, and the room doesn't move to show it."""
    kv = _manager()
    states = kv.prefix_cache.keep_states("state", rows())
    keys = _cached(kv, list(range(2 * PAGE)))
    name = states.unfiled(keys[1])
    states.file(name, states.reserve(name), keys[1])
    before = kv.pool.index_counts()
    kv.evict(states.pages_each)
    assert kv.pool.index_counts() != before
    before = kv.pool.index_counts()
    kv.evict(1)
    assert kv.pool.index_counts() == before, "a KV page's eviction can only raise what a request asks for"


def test_a_state_still_being_saved_stays_off_the_host_and_eviction_still_finds_every_page():
    """Its name changes once it's filed, so nothing would find the copy. Evicting a state also leaves its KV page in the
    leaf heap twice, and a page whose copy to the host is still queued is passed over at first."""
    kv = test_kv_host_index._manager(max_num_pages=40, host_pages=64)
    states = kv.prefix_cache.keep_states("state", [torch.zeros(3 * test_kv_host_index.PAGE_SIZE * 2 * 4)])
    test_kv_host_index._serve(kv, "a", list(range(5 * test_kv_host_index.PAGE_SIZE + 2)))
    key = kv.prefix_cache.chain_key("a", "main", 5)
    name = states.unfiled(b"reply")
    pages = states.reserve(name)
    assert states.file(name, pages, key)
    assert not {name, states.filed(key)} & kv._host_writes.queued.keys(), "a state its request may replace is copied"
    states.drop(states.filed(key), pages)
    assert not kv._host_writes._device_only, "the name of every state ever dropped is kept"
    kv.remove_request("a")
    assert kv.evict(40) == 5


HOST_PAGE = test_kv_host_index.PAGE_SIZE
PROMPT = list(range(6 * HOST_PAGE + 2))


def _with_host(**pages) -> tuple[KVManager, object]:
    """A pool with host pages that keep the bytes copied to them, and its states, of three pages each."""
    kv = test_kv_host_index._manager(**{"max_num_pages": 40, "host_pages": 64, **pages})
    device = kv.kv_cache.tensor
    host = torch.zeros(device.shape[0], kv._cpu_pool.arena.max_num_pages, *device.shape[2:])

    def write(_, copies):
        host[:, copies.cpu] = device[:, copies.gpu]
        kv._cpu_pool.written_out.extend(copies.gpu)

    def copy_in(_, copies):
        device[:, copies.gpu] = host[:, copies.cpu]
        kv._cpu_pool.copied_in.extend(copies.gpu)

    kv._cpu_pool.write, kv._cpu_pool.copy_in = write, copy_in
    return kv, kv.prefix_cache.keep_states("state", [torch.zeros(3 * HOST_PAGE * 2 * 4)])


def _filled(states, value: float) -> list[torch.Tensor]:
    return [torch.full((3 * HOST_PAGE * 2 * 4,), value)]


def _chat_on_host(kv: KVManager, states, saved_at: dict[int, float], prompt=PROMPT) -> dict[int, bytes]:
    """Serve ``prompt``, save a state of each value at its page, end the request and copy it all to the host. Returns
    the keys of those pages."""
    test_kv_host_index._serve(kv, "a", prompt)
    keys = {at: kv.prefix_cache.chain_key("a", "main", at) for at in saved_at}
    for at, value in saved_at.items():
        name = states.unfiled(keys[at])
        pages = states.reserve(name)
        states.save(name, pages, _filled(states, value))
        assert states.file(name, pages, keys[at])
        states.copy_to_host(states.filed(keys[at]))
    kv.remove_request("a")
    kv.after_output_copy(test_kv_prefix_offload._commit(kv))
    while kv.start_host_copy() is not None:
        kv._cpu_pool.land()
        kv._host_writes._allowance.refill()
    kv.assert_pages_conserved()
    return keys


def _back(kv: KVManager, rid: str) -> list[int]:
    """The device pages that hold what a request with ``PROMPT`` and more got from the host."""
    kv._cpu_pool.copied_in.clear()
    test_kv_host_index._ingest(kv, rid, PROMPT + [7] * HOST_PAGE)
    while not test_kv_host_index._ready(kv, rid):
        kv.assert_pages_conserved()
        kv._cpu_pool.land()
    kv.assert_pages_conserved()
    return kv._cpu_pool.copied_in


def test_a_chat_comes_back_from_the_host_with_its_recurrent_state():
    kv, states = _with_host()
    key = _chat_on_host(kv, states, {6: 5.0})[6]
    kv.evict(40)
    assert states.find(key) is None and not kv._index.num_pages()

    assert len(_back(kv, "b")) == 6 + states.pages_each
    back = _filled(states, 0.0)
    states.load(back, states.find(key))

    assert torch.equal(back[0], _filled(states, 5.0)[0]), "the state came back with other bytes"
    assert states.longest(kv.prefix_cache.chain_keys("b", "main", 6)) == 6, "a hit can't end where the state came back"


@pytest.mark.parametrize("on_device, copied", [(0, 4), (6, 0)])
def test_a_copy_back_ends_at_the_furthest_state_and_takes_what_the_device_lacks(on_device, copied):
    """The KV pages past the last saved state can't serve a hit, so they stay on the host."""
    kv, states = _with_host()
    key = _chat_on_host(kv, states, {4: 1.0})[4]
    if on_device:
        states.drop(states.filed(key), states.find(key))
    else:
        kv.evict(40)
    assert states.find(key) is None and kv._index.num_pages() == on_device

    assert len(_back(kv, "b")) == copied + states.pages_each
    assert states.find(key) is not None


def test_a_second_request_waits_for_the_state_another_brings_back():
    kv, states = _with_host()
    _chat_on_host(kv, states, {6: 1.0})
    kv.evict(states.pages_each)
    for rid in ("b", "c"):
        test_kv_host_index._ingest(kv, rid, PROMPT + [7])
        assert not test_kv_host_index._ready(kv, rid)

    assert len(kv._cpu_pool.copied_in) == states.pages_each, "both requests brought the same state back"
    kv._cpu_pool.land()
    assert test_kv_host_index._ready(kv, "c") and test_kv_host_index._ready(kv, "b")


def test_a_state_goes_to_the_host_whole():
    kv, states = _with_host()
    test_kv_host_index._serve(kv, "a", PROMPT)
    key = kv.prefix_cache.chain_key("a", "main", 6)
    kv._host_writes._allowance = allowance = StepAllowance(2 * kv.kv_cache.tensor[:, 0].nbytes)
    pages = states.reserve(states.unfiled(key))
    assert states.file(states.unfiled(key), pages, key)
    states.copy_to_host(states.filed(key))
    kv.remove_request("a")
    kv.after_output_copy(test_kv_prefix_offload._commit(kv))
    pieces = [len(kv._cpu_pool.written_out)]
    while kv.start_host_copy() is not None:
        kv._cpu_pool.land()
        allowance.refill()
        pieces.append(len(kv._cpu_pool.written_out))

    assert sorted(set(pieces)) == [2, 4, 6, 9], "a state larger than a piece was cut, or never went"
    assert kv._cpu_pool.index.entry(states.filed(key)) is not None
    kv.assert_pages_conserved()


def test_a_state_left_behind_is_the_first_to_leave_the_host():
    kv, states = _with_host()
    keys = _chat_on_host(kv, states, {2: 1.0, 6: 2.0})
    host = kv._cpu_pool.index
    # the newest there, so only being left behind puts it first
    host.touch([host.page_for(states.filed(keys[2]))])
    states.copy_to_host(states.filed(keys[2]))
    states.leave_behind(keys[2], states.find(keys[2]))
    assert states.filed(keys[2]) not in kv._host_writes.queued, "a state nothing needs is copied, and kept till last"

    host.evict(states.pages_each)

    assert host.entry(states.filed(keys[2])) is None and host.entry(states.filed(keys[6])) is not None
    kv.assert_pages_conserved()


def test_a_copy_back_that_doesnt_fit_whole_isnt_started():
    kv, states = _with_host()
    _chat_on_host(kv, states, {6: 1.0})
    kv.evict(40)
    # room for the KV pages, and not for the state they need
    held = kv._arena.acquire(kv._arena.num_free - 6 - states.pages_each + 1)
    test_kv_host_index._ingest(kv, "b", PROMPT + [7] * HOST_PAGE)

    assert test_kv_host_index._ready(kv, "b") and not kv._cpu_pool.copied_in, "KV came back without its state"
    kv._arena.release(held)


def test_a_pool_that_owes_its_pages_doesnt_fetch_a_state_no_hit_could_lease():
    """The KV pages come out of the request's own share, and the state's out of what nobody is owed. Fetched without
    that room, the state would be refused at the hit and the prompt computed after all."""
    kv, states = _with_host()
    _chat_on_host(kv, states, {6: 1.0})
    kv.evict(40)
    kv.admission._kept["head"] = kv.pool.room() - states.pages_each + 1
    test_kv_host_index._ingest(kv, "b", PROMPT + [7] * HOST_PAGE)
    assert test_kv_host_index._ready(kv, "b") and not kv._cpu_pool.copied_in

    kv.admission._kept["head"] -= 1
    test_kv_host_index._ingest(kv, "c", PROMPT + [7] * HOST_PAGE)
    assert not test_kv_host_index._ready(kv, "c")
    kv._cpu_pool.land()
    assert test_kv_host_index._ready(kv, "c")
    kv.admission._kept.clear()
    assert states.lease("c", kv.prefix_cache.chain_keys("c", "main", 6))[0] == 6


@pytest.mark.parametrize("ends", ["evicted mid-copy", "no room on the host"])
def test_a_state_that_never_reaches_the_host_gives_its_pages_there_back(ends):
    kv, states = _with_host(host_pages=64 if ends == "evicted mid-copy" else 7)
    test_kv_host_index._serve(kv, "a", PROMPT)
    key = kv.prefix_cache.chain_key("a", "main", 6)
    pages = states.reserve(states.unfiled(key))
    assert states.file(states.unfiled(key), pages, key)
    states.copy_to_host(states.filed(key))
    kv.remove_request("a")
    kv.after_output_copy(test_kv_prefix_offload._commit(kv))
    if ends == "evicted mid-copy":
        assert states.filed(key) in kv._host_writes._writing
        kv.evict(states.pages_each)
    while kv.start_host_copy() is not None:
        kv._cpu_pool.land()
        kv._host_writes._allowance.refill()

    arena = kv._cpu_pool.arena
    assert kv._cpu_pool.index.entry(states.filed(key)) is None and arena.max_num_pages - arena.num_free == 6
    kv.assert_pages_conserved()


def test_the_states_of_two_chats_can_land_together(monkeypatch):
    kv, states = _with_host()
    prompts = {"b": PROMPT, "c": [token + 1000 for token in PROMPT]}
    keys = [_chat_on_host(kv, states, {6: 1.0}, prompt)[6] for prompt in prompts.values()]
    kv.evict(40)
    for rid, prompt in prompts.items():
        test_kv_host_index._ingest(kv, rid, prompt + [7])
        assert not test_kv_host_index._ready(kv, rid)
    kv._cpu_pool.land()

    # as a pool that decides admission checks its pages, with the first chat's released and the second's still held
    monkeypatch.setattr(kv.pool, "recount", lambda rid: kv.assert_pages_conserved())
    assert test_kv_host_index._ready(kv, "b") and test_kv_host_index._ready(kv, "c")
    assert None not in [states.find(key) for key in keys]


def test_a_state_that_comes_back_after_its_request_left_is_still_filed():
    kv, states = _with_host()
    key = _chat_on_host(kv, states, {6: 1.0})[6]
    kv.evict(states.pages_each)
    test_kv_host_index._ingest(kv, "b", PROMPT + [7])
    assert not test_kv_host_index._ready(kv, "b")
    kv.remove_request("b")
    kv._cpu_pool.land()
    with kv._lock:
        kv._land_host_copies()

    assert states.find(key) is not None, "the next request brings the same state back again"
    kv.assert_pages_conserved()
    kv._index.assert_evictable()


def test_a_state_waits_for_the_host_pages_of_copies_under_way():
    """Those pages can be evicted once they land, so a host with no room for the state now has some soon."""
    kv, states = _with_host(host_pages=9)
    test_kv_host_index._serve(kv, "z", [token + 1000 for token in PROMPT])
    kv.remove_request("z")
    kv.after_output_copy(test_kv_prefix_offload._commit(kv))
    assert len(kv._cpu_pool.written_out) == 6 and kv._host_writes.landing
    test_kv_host_index._serve(kv, "a", PROMPT[:HOST_PAGE + 2])
    key = kv.prefix_cache.chain_key("a", "main", 1)
    pages = states.reserve(states.unfiled(key))
    assert states.file(states.unfiled(key), pages, key)
    states.copy_to_host(states.filed(key))
    kv.remove_request("a")

    kv.after_output_copy(test_kv_prefix_offload._commit(kv))
    assert len(kv._cpu_pool.written_out) == 7 and states.filed(key) in kv._host_writes.queued
    while kv.start_host_copy() is not None:
        kv._cpu_pool.land()
        kv._host_writes._allowance.refill()

    assert kv._cpu_pool.index.entry(states.filed(key)) is not None, "a's next turn computes its prompt again"
    kv.assert_pages_conserved()


def _poisoned_chat_on_host(monkeypatch):
    """A chat whose KV pages hold 3 and whose state holds 1, on the host alone, in a pool that fills each page it hands
    out with NaN. A copy back writes its pages when it lands. Returns the pool, its states, the state's key and the
    copies on their way."""
    kv, states = _with_host()
    kv.kv_cache.tensor.fill_(3.0)
    key = _chat_on_host(kv, states, {6: 1.0})[6]
    kv.evict(40)
    monkeypatch.setattr(manager_mod, "_POISON_PAGES", True)
    running, copy_in, land = [], kv._cpu_pool.copy_in, kv._cpu_pool.land

    def lands():
        while running:
            copy_in(None, running.pop(0))
        land()

    kv._cpu_pool.copy_in = lambda _, copies: running.append(copies)
    kv._cpu_pool.land = lands
    return kv, states, key, running


def _poisoned(kv: KVManager, pages: list[int]) -> bool:
    return bool(kv.kv_cache.tensor[:, pages].isnan().any())


def test_a_copy_back_cancelled_midway_keeps_its_pages_until_it_lands(monkeypatch):
    """Handed to another request before then, they'd be written under it."""
    kv, states, key, running = _poisoned_chat_on_host(monkeypatch)
    test_kv_host_index._ingest(kv, "b", PROMPT + [7])
    assert not test_kv_host_index._ready(kv, "b")
    arriving = running[0].gpu
    kv.remove_request("b")
    other = [token + 1000 for token in PROMPT]
    test_kv_host_index._serve(kv, "other", other)
    held = test_kv_host_index._pages(kv, "other")
    kv.kv_cache.tensor[:, held] = 5.0
    assert not set(held) & set(arriving)

    kv._cpu_pool.land()

    assert bool((kv.kv_cache.tensor[:, held] == 5.0).all())
    test_kv_host_index._ingest(kv, "c", PROMPT + [7])
    assert test_kv_host_index._ready(kv, "c") and not running, "c brings back pages that are here"
    assert test_kv_host_index._probe(kv, "c", PROMPT + [7]) == 6 * HOST_PAGE, "the copy landed and wasn't filed"
    assert bool((kv.kv_cache.tensor[:, test_kv_host_index._pages(kv, "c")[:6]] == 3.0).all())
    rows = _filled(states, 0.0)
    states.load(rows, states.find(key))
    assert bool((rows[0] == 1.0).all())
    kv.assert_pages_conserved()


def test_a_copy_back_that_fails_to_launch_files_nothing_and_its_prompt_is_computed(monkeypatch):
    """Filed anyway, its pages would hand the next request with the same prompt whatever they held before."""
    kv, states, key, _ = _poisoned_chat_on_host(monkeypatch)
    free, on_host, fetch = kv._arena.num_free, kv._cpu_pool.arena.num_free, kv._cpu_pool.fetch

    def fails(gpu_kv_cache, copies):
        raise RuntimeError("copy failed")

    kv._cpu_pool.fetch = fails
    test_kv_host_index._ingest(kv, "b", PROMPT + [7])
    assert not test_kv_host_index._ready(kv, "b"), "copies that did launch can still be writing b's pages"
    assert not kv._arriving, "another request would wait for this copy"
    kv._cpu_pool.land()
    assert test_kv_host_index._ready(kv, "b")

    assert test_kv_host_index._probe(kv, "b", PROMPT + [7]) == 0 and states.find(key) is None
    assert not kv._host_copies and not kv._index.num_pages()
    assert (kv._arena.num_free, kv._cpu_pool.arena.num_free) == (free, on_host)
    kv.assert_pages_conserved()

    kv._cpu_pool.fetch = fetch
    kv.remove_request("b")
    test_kv_host_index._ingest(kv, "c", PROMPT + [7])
    assert not test_kv_host_index._ready(kv, "c")
    kv._cpu_pool.land()
    assert test_kv_host_index._ready(kv, "c")
    assert test_kv_host_index._probe(kv, "c", PROMPT + [7]) == 6 * HOST_PAGE and not _poisoned(kv, kv._index.pages())


def test_a_failed_copy_back_with_no_event_to_wait_on_stops_the_worker(monkeypatch):
    """`fetch` ends by recording its event, so what failed there can fail again. Its request would wait forever."""
    kv, *_ = _poisoned_chat_on_host(monkeypatch)

    def fails(*args):
        raise RuntimeError("the device is lost")

    kv._cpu_pool.fetch = kv._cpu_pool.record = fails
    test_kv_host_index._ingest(kv, "b", PROMPT + [7])
    with pytest.raises(SystemExit, match="no event could be recorded"):
        test_kv_host_index._ready(kv, "b")
