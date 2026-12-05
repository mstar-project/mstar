"""A `KPoolTopK` key array sits on its latent array's pages: GLM-5.3's k-pool indexer, whose keys page, admit and free
with the latents.

The keys are an array of their own, read by `KPoolTopK`, and the latent array reads through `Selected(of=...)`. The
storage gives the latent pool aux planes, a plane per layer of the key array, and builds the paged DSA resource over
that pool. A layer hands its handle the learned prior each pool's gates add (`pool_prior`), adds its keys and gates, and
reads each row's picks, which the latent read attends at its own scale. These tests drive the handles over the real
resource on a stand-in for the pool's pages, against the reference indexer.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

sys.path.insert(0, ".")
sys.path.insert(0, "test/modular")

import pytest
import torch
from test_state_declaration_checks import _StubModel

from mstar.engine.resources.dsa.config import INDEX_PLANES, DSAConfig, DSAStep
from mstar.engine.resources.dsa.manager import DSAManager
from mstar.engine.resources.kv.config import AuxPlanes
from mstar.engine.resources.kv.plan import PagedIndptrs, SequenceView
from mstar.engine.resources.step import Segment, StepContext, SubmoduleStep
from mstar.engine.state import (
    Array,
    ArrayStep,
    Causal,
    Entry,
    KPoolTopK,
    LatentAttend,
    LatentEntry,
    Read,
    Selected,
    TensorType,
    pool_prior,
    selects,
)
from mstar.engine.state.adapters import LATENT, PAGED_KEYS, StateSetup, _resolve, build_handle, build_specs, storage_of
from mstar.engine.state.analysis import state_declaration_problems

LAYERS, PAGES, PAGE, HEADS, RANK, DIM, KPOOL, COUNT, SCALE = 2, 40, 16, 16, 32, 16, 4, 64, 0.125
SLOTS = PAGES * PAGE


def _keys(**overrides) -> Array:
    return Array("keys", **{
        "nodes": {"LLM"}, "layers": frozenset(range(LAYERS)),
        "entry": Entry(tensors={"k": TensorType((DIM,), dtype=torch.float32),
                                "gate": TensorType((DIM,), dtype=torch.float32)}),
        "max_len": SLOTS, "reads": {"topk": Read(mask=Causal(), op=KPoolTopK(COUNT, heads=HEADS, pool=KPOOL))},
        **overrides,
    })


def _latent(**overrides) -> Array:
    return Array("kv", **{
        "nodes": {"LLM"}, "layers": frozenset(range(LAYERS)),
        "entry": LatentEntry(rank=RANK, rope_dim=0, dtype=torch.float32), "max_len": SLOTS,
        "reads": {"attn": Read(mask=Selected("keys"), op=LatentAttend(HEADS, scale=SCALE))}, **overrides,
    })


# -- the reference indexer (transformers modeling_glm5_next.Glm5NextTextIndexer), unpadded --------------------------


def _ref_pools(k, gate, prior, kpool):
    """The keys of one sequence's complete pools (P, D) and their members (P, KP)."""
    s = k.shape[0]
    idx = torch.arange(s // kpool * kpool).view(-1, kpool)
    prob = (gate[idx].float() + prior.float()[None]).softmax(dim=1).to(k.dtype)
    return (prob * k[idx]).sum(dim=1), idx


def _ref_picks(q, w, k, gate, prior, positions):
    """Each row's picked positions: its top ``COUNT // KPOOL`` complete pools' members, then its tail."""
    keys, members = _ref_pools(k, gate, prior, KPOOL)
    out = []
    for r, p in enumerate(positions):
        visible = members[:, -1] <= p
        scores = torch.einsum("h,hj->j", w[r].float(), torch.einsum("hd,jd->hj", q[r].float(), keys.float()).relu())
        scores = scores.masked_fill(~visible, torch.finfo(scores.dtype).min)
        best = scores.topk(min(COUNT // KPOOL, scores.shape[0])).indices
        picked = {int(t) for j in best if visible[j] for t in members[j]}
        out.append(picked | set(range(p + 1 - (p + 1) % KPOOL, p + 1)))
    return out


# -- the pool's pages, which the resource reads, and its plan -------------------------------------------------------


class _Pages:
    """Latent planes and their aux planes on ``PAGES`` pages, written at the step's slots."""

    def __init__(self, width: int):
        self.latents = torch.randn(LAYERS, PAGES, PAGE, RANK)
        self.aux = torch.zeros(LAYERS, PAGES, PAGE, width)
        self.slots = None  # this step's (page, offset) per token

    def layer_view(self, layer):
        return self.latents[layer]

    def aux_view(self, name, plane):
        assert name == INDEX_PLANES
        return self.aux[plane]

    def write_aux(self, name, rows, layer_idx, label):
        assert name == INDEX_PLANES
        page, offset = self.slots
        self.aux[layer_idx][page, offset] = rows.to(self.aux.dtype)

    def opens_label(self, rid, label):
        return True


class _StubMLA:
    requires_kv_write = True

    def run(self, q, label=None, kv_cache_layer=None, q_pe=None):
        raise AssertionError("a KPoolTopK step attends its picks, never the dense plan")


def _dsa(pages: _Pages, scale: float = SCALE) -> DSAManager:
    kv = SimpleNamespace(tokens_per_page=PAGE, max_seq_len=SLOTS, num_qo_heads=HEADS, kv_lora_rank=RANK,
                         qk_rope_head_dim=0)
    dsa = DSAManager(DSAConfig(kv_cache="kv", topk=COUNT, kpool=KPOOL, sm_scale=scale, index_head_dim=DIM), kv,
                   torch.device("cpu"))
    dsa.bind_dependencies({"kv": pages})
    return dsa


def _plan(dsa: DSAManager, pages: _Pages, table: list[int], start: int, end: int, rid: str = "r0") -> None:
    """Plan one request's prefill of positions ``[start, end)`` over ``table``, and point the pages' writes there."""
    views = [SequenceView(rid, "main", table, length=end, to_compute=end - start)]
    plan = SimpleNamespace(views=views, cpu_indptrs=PagedIndptrs(
        qo_indptr=None, paged_kv_indptr=torch.tensor([0, len(table)]),
        paged_kv_indices=torch.tensor(table, dtype=torch.int32), paged_kv_last_page_len=None))
    dsa.plan(DSAStep(), StepContext(request_ids=(rid,), graph_walk="prefill", slot=0, capture=False,
                                    plan_results={"kv": {"main": plan}}))
    pages.slots = (torch.tensor([table[p // PAGE] for p in range(start, end)]),
                   torch.tensor([p % PAGE for p in range(start, end)]))


def _handles(dsa: DSAManager, pages: _Pages, rows: int, arrays=None):
    arrays = arrays or [_latent(), _keys()]
    resources = {"kv": pages, "attn": _StubMLA(), "keys": dsa}
    resolved = _resolve(arrays, StateSetup())
    latent, keys = (build_handle(array, resources, resolved) for array in arrays)
    step = SubmoduleStep(segments=[Segment(1, "main", rows)], state={"kv": ArrayStep(), "keys": ArrayStep()})
    step.set_ctx(StepContext(request_ids=(1,), graph_walk="prefill", slot=0, capture=False))
    for h in (latent, keys):
        h.begin_step(step)
    return latent, keys


def _positions(slots: torch.Tensor, table: list[int]) -> set[int]:
    where = {page * PAGE + o: i * PAGE + o for i, page in enumerate(table) for o in range(PAGE)}
    return {where[int(s)] for s in slots if s >= 0}


def _no_layout(pattern: str, arrays) -> None:
    with pytest.raises(ValueError, match=pattern):
        build_specs(arrays)


# The declarations


@pytest.mark.parametrize("op, cause", [
    (KPoolTopK(0, heads=HEADS, pool=KPOOL), "count must be a positive int"),
    (KPoolTopK(COUNT, heads=0, pool=KPOOL), "heads must be a positive int"),
    (KPoolTopK(COUNT, heads=HEADS, pool=1), "pool must be an int of at least 2"),
    (KPoolTopK(COUNT + 1, heads=HEADS, pool=KPOOL), "must be a multiple of pool"),
])
def test_kpool_topk_refuses_its_own_bad_fields(op, cause):
    with pytest.raises(ValueError, match=cause):
        _keys(reads={"topk": Read(mask=Causal(), op=op)})


@pytest.mark.parametrize("tensors, cause", [
    ({"k": TensorType((2, DIM), dtype=torch.float32), "gate": TensorType((DIM,), dtype=torch.float32)},
     "entry field k 1-D and unsharded"),
    ({"k": TensorType((DIM,), dtype=torch.float32), "gate": TensorType((DIM + 1,), dtype=torch.float32)},
     "gate of k's shape and dtype"),
    ({"k": TensorType((DIM,), dtype=torch.float32), "gate": TensorType((DIM,), dtype=torch.bfloat16)},
     "gate of k's shape and dtype"),
])
def test_kpool_topk_refuses_an_entry_it_cannot_pool(tensors, cause):
    with pytest.raises(ValueError, match=cause):
        _keys(entry=Entry(tensors=tensors))


def test_selected_takes_a_kpool_topk_array_as_its_picker():
    problems = state_declaration_problems(_StubModel(_latent(), _keys()))
    assert not [each for each in problems if "mask.of" in each], problems


def test_a_key_array_gives_its_latent_pool_aux_planes_and_builds_the_paged_dsa_resource():
    assert storage_of(_keys()) is PAGED_KEYS and storage_of(_latent()) is LATENT
    specs = {spec.resource_key: spec for spec in build_specs([_latent(), _keys()])}
    assert specs["kv"].config.aux_planes == {INDEX_PLANES: AuxPlanes(num_layers=LAYERS, width=3 * DIM)}, (
        "the keys would have no rows beside the latents")
    assert specs["keys"].config == DSAConfig(
        kv_cache="kv", topk=COUNT, kpool=KPOOL, sm_scale=SCALE, index_head_dim=DIM,
    ), "the DSA resource would plan another pool's rows or attend at another scale"
    assert specs["keys"].resource_class is DSAManager


def test_the_aux_planes_follow_the_key_array_s_layers():
    """A key array on some of the latent's layers (GLM-5.2's FULL indexer layers) holds a plane for each of its own."""
    specs = {spec.resource_key: spec for spec in build_specs([_latent(), _keys(layers=frozenset({1}))])}
    assert specs["kv"].config.aux_planes == {INDEX_PLANES: AuxPlanes(num_layers=1, width=3 * DIM)}


def test_a_latent_array_without_paged_keys_keeps_no_aux_planes():
    latent = _latent(reads={"attn": Read(mask=Causal(), op=LatentAttend(HEADS, scale=SCALE))})
    (pool,) = [spec for spec in build_specs([latent]) if spec.resource_key == "kv"]
    assert pool.config.aux_planes == {}


@pytest.mark.parametrize("arrays, cause", [
    ([_keys()], r"latent arrays \[\] pick through it"),
    ([_latent(), Array("kv2", nodes={"LLM"}, layers=frozenset(range(LAYERS)),
                       entry=LatentEntry(rank=RANK, rope_dim=0, dtype=torch.float32), max_len=SLOTS,
                       reads={"attn2": Read(mask=Selected("keys"), op=LatentAttend(HEADS, scale=SCALE))}), _keys()],
     r"latent arrays \['kv', 'kv2'\] pick through it"),
    # the latent's settle takes back the rows the keys sit on, a block of its own verify span
    ([_keys(verify_span=2), _latent()], "verify_span 2, and its entries sit on 'kv''s rows, whose settle takes a "
                                        "block of 1 back"),
    ([_latent(layers=frozenset({0})), _keys()], r"layers \[1\], which 'kv' doesn't hold"),
    ([_latent(entry=LatentEntry(rank=RANK, rope_dim=0, dtype=torch.bfloat16)), _keys()],
     "whose dtype is torch.bfloat16"),
    ([_latent(reads={f"attn{layer}": Read(mask=Selected("keys"), op=LatentAttend(HEADS, scale=scale),
                                          layers=frozenset({layer})) for layer, scale in ((0, 0.125), (1, 0.5))}),
      _keys()], "at one scale"),
])
def test_a_key_array_sits_on_one_latent_array_s_pages(arrays, cause):
    _no_layout(cause, arrays)


def test_a_verifying_latent_is_holed_unless_a_read_picks_through_it():
    """GLM-5.3's MTP keeps each verify block whole, its rejected entries holes, so no verify step waits on the host for
    its count. A latent a read picks through is rewound instead: DSA plans each row by its position on the host, and its
    keys pool and pick positions. Its keys ride that rewind and settle nothing of their own."""
    from mstar.engine.state.adapters import HOLED, Holes, Rewind, RideRewind, Verify

    causal = {"attn": Read(mask=Causal(), op=LatentAttend(HEADS, scale=SCALE))}
    assert storage_of(_latent(verify_span=3, reads=causal)) is HOLED
    assert storage_of(_latent(verify_span=3)) is LATENT
    holed = _resolve([_latent(verify_span=3, reads=causal)], StateSetup())
    rewound = _resolve([_latent(verify_span=3), _keys(verify_span=3)], StateSetup())

    def verify_binding(resolved, name):
        (bound,) = [each.binding for each in resolved.bound[name] if isinstance(each.declared, Verify)]
        return type(bound)

    assert verify_binding(holed, "kv") is Holes
    assert (verify_binding(rewound, "kv"), verify_binding(rewound, "keys")) == (Rewind, RideRewind)


def test_a_key_array_takes_its_latent_s_verify_blocks_and_no_settle():
    from mstar.engine.state import settle

    pages = _Pages(3 * DIM)
    dsa = _dsa(pages)
    arrays = [_latent(verify_span=3), _keys(verify_span=3)]
    _plan(dsa, pages, [0], 0, 3)
    resources = {"kv": pages, "attn": _StubMLA(), "keys": dsa}
    resolved = _resolve(arrays, StateSetup())

    def begin(span):
        """A fresh key handle, which begins a verify step of ``span`` entries a row."""
        keys = build_handle(arrays[1], resources, resolved)
        step = SubmoduleStep(segments=[Segment(1, "main", span)],
                             state={"kv": ArrayStep(verify=True), "keys": ArrayStep(verify=True)})
        step.set_ctx(StepContext(request_ids=(1,), graph_walk="decode", slot=0, capture=False))
        keys.begin_step(step)
        return keys

    keys = begin(3)
    with pytest.raises(ValueError, match="which that array's settle takes back"):
        settle(keys, torch.tensor([1]))
    with pytest.raises(ValueError, match="a verify block holds 1 to verify_span 3"):
        begin(4)


def test_a_rejected_block_s_keys_never_reach_the_next_step_s_picks():
    """A verify step writes a block's keys, then keeps the first: the rewind plans the next step at the first rejected
    position, whose key it writes over, and the rest sit past every row's reach. A rejected key that scores highest,
    and completes a pool, so moves no pick: the next step picks as the reference indexer over the kept keys and its
    own."""
    torch.manual_seed(7)
    layer, prompt = 1, 70  # 17 pools and a 2-token tail; the block's second row completes pool 17
    seq = prompt + 3
    k, gate, prior = torch.randn(seq, DIM), torch.randn(seq, DIM), torch.randn(KPOOL, DIM)
    q, w = torch.randn(seq, HEADS, DIM), torch.randn(seq, HEADS).abs()
    # the rejected rows: along the next row's query, the best keys by far if a read reached them; its own key against
    aligned = q[prompt + 1].mean(0)
    k[prompt + 1:] = 50 * aligned
    table = torch.randperm(PAGES)[: -(-seq // PAGE)].tolist()
    pages = _Pages(3 * DIM)
    dsa = _dsa(pages)
    _plan(dsa, pages, table, 0, prompt)
    _, keys = _handles(dsa, pages, prompt)
    pool_prior(keys, layer, prior)
    keys.add(layer, k=k[:prompt], gate=gate[:prompt])
    _plan(dsa, pages, table, prompt, seq)  # the verify block, rows prompt .. prompt + 2
    _, keys = _handles(dsa, pages, 3)
    pool_prior(keys, layer, prior)
    keys.add(layer, k=k[prompt:], gate=gate[prompt:])
    # the latent's settle keeps 1 of 3, so the next step starts at prompt + 1 with its own key there
    fresh = -50 * aligned[None]
    _plan(dsa, pages, table, prompt + 1, prompt + 2)
    _, keys = _handles(dsa, pages, 1)
    pool_prior(keys, layer, prior)
    keys.add(layer, k=fresh, gate=gate[prompt + 1:prompt + 2])
    picks = keys.read(layer, q[prompt + 1:prompt + 2], weights=w[prompt + 1:prompt + 2])
    kept = torch.cat([k[:prompt + 1], fresh])
    want = _ref_picks(q[prompt + 1:prompt + 2], w[prompt + 1:prompt + 2], kept, gate[:prompt + 2], prior, [prompt + 1])
    assert [_positions(picks[0], table)] == want
    stale = _ref_picks(q[prompt + 1:prompt + 2], w[prompt + 1:prompt + 2], k[:prompt + 2], gate[:prompt + 2], prior,
                       [prompt + 1])
    assert stale != want, "the rejected key would have moved the picks, so the test would show nothing"


def test_a_latent_array_s_pages_hold_one_key_array():
    """Two key arrays on one latent's disjoint layers would each take that pool's one set of planes from plane 0, so
    their keys would alias."""
    reads = {"attn0": Read(mask=Selected("keys"), op=LatentAttend(HEADS, scale=SCALE), layers=frozenset({0})),
             "attn1": Read(mask=Selected("keys2"), op=LatentAttend(HEADS, scale=SCALE), layers=frozenset({1}))}
    arrays = [_latent(reads=reads), _keys(layers=frozenset({0})), Array("keys2", **{
        "nodes": {"LLM"}, "layers": frozenset({1}), "entry": _keys().entry, "max_len": SLOTS,
        "reads": {"topk2": Read(mask=Causal(), op=KPoolTopK(COUNT, heads=HEADS, pool=KPOOL))},
    })]
    _no_layout(r"key arrays \['keys', 'keys2'\]", arrays)


def test_the_keys_take_their_latent_pool_s_dtype():
    """The keys sit in the latent pool's pages, in its dtype: unset keys follow it, and a declared key dtype beside an
    unset latent one, the node's, would be stored rounded to the node's on a bf16 node."""
    unset_latent = _latent(entry=LatentEntry(rank=RANK, rope_dim=0))
    unset_keys = _keys(entry=Entry(tensors={"k": TensorType((DIM,), dtype=None),
                                            "gate": TensorType((DIM,), dtype=None)}))
    fp32_keys = _keys(entry=Entry(tensors={"k": TensorType((DIM,), dtype=torch.float32),
                                           "gate": TensorType((DIM,), dtype=torch.float32)}))
    for arrays in ([unset_latent, unset_keys], [_latent(), unset_keys], [_latent(), fp32_keys]):
        specs = {spec.resource_key: spec for spec in build_specs(arrays)}
        assert specs["kv"].config.aux_planes
    _no_layout("whose dtype is the node's: leave it unset", [unset_latent, fp32_keys])


def test_a_step_lays_the_keys_out_over_the_latents_rows():
    """The resource plans the keys' rows from the latent pool's plan, so a step that lays the keys out otherwise, or
    lists them without the latents, would write a key at another token's slot."""
    from mstar.engine.state.adapters import state_steps

    pages = _Pages(3 * DIM)
    arrays = [_latent(), _keys()]
    resolved = _resolve(arrays, StateSetup())
    handles = {array.name: build_handle(array, {"kv": pages, "attn": _StubMLA(), "keys": _dsa(pages)}, resolved)
               for array in arrays}
    segments = [Segment(1, "main", 1), Segment(2, "main", 2)]
    state_steps(SubmoduleStep(segments=segments, state={"kv": ArrayStep(), "keys": ArrayStep()}), handles)
    swapped = [Segment(1, "main", 2), Segment(2, "main", 1)]
    with pytest.raises(ValueError, match="over other rows than 'kv'"):
        state_steps(SubmoduleStep(segments=segments, state={"kv": ArrayStep(), "keys": ArrayStep(segments=swapped)}),
                    handles)
    with pytest.raises(ValueError, match="without 'kv'"):
        state_steps(SubmoduleStep(segments=segments, state={"keys": ArrayStep()}), handles)


def test_every_kept_latent_row_gets_its_key_in_the_same_step():
    """A step that keeps latents without writing their keys would leave those rows' aux rows as the pages last held
    them, which a later paired step scores; keys beside latents the step doesn't keep would sit at rows no latent
    holds. A step whose latent adds are scratch writes no keys."""
    from mstar.engine.state.adapters import state_steps

    pages = _Pages(3 * DIM)
    arrays = [_latent(), _keys()]
    resolved = _resolve(arrays, StateSetup())
    handles = {array.name: build_handle(array, {"kv": pages, "attn": _StubMLA(), "keys": _dsa(pages)}, resolved)
               for array in arrays}
    segments = [Segment(1, "main", 3)]
    with pytest.raises(ValueError, match="keeps its adds without 'keys'"):
        state_steps(SubmoduleStep(segments=segments, state={"kv": ArrayStep()}), handles)
    with pytest.raises(ValueError, match="that keeps no adds"):
        state_steps(SubmoduleStep(segments=segments, state={"kv": ArrayStep(keep=False), "keys": ArrayStep()}),
                    handles)
    state_steps(SubmoduleStep(segments=segments, state={"kv": ArrayStep(keep=False)}), handles)


def test_the_box_tunes_the_dsa_resource_through_the_key_array():
    settings = {"keys": {"shard_prefill": True, "workspace_mb": 64, "shard_min_rows": 32}}
    specs = {spec.resource_key: spec for spec in build_specs([_latent(), _keys()], kernel_settings=settings)}
    config = specs["keys"].config
    assert (config.shard_prefill, config.workspace_mb, config.shard_min_rows) == (True, 64, 32)
    with pytest.raises(ValueError, match="shard_prefill must be true or false"):
        build_specs([_latent(), _keys()], kernel_settings={"keys": {"shard_prefill": "false"}})


# The calls


@pytest.mark.parametrize("chunks", [[150], [100, 1, 49], [67], [65, 3]])
def test_the_handles_pick_as_the_reference_indexer_with_the_layer_s_prior(chunks):
    """Steps that each add their tokens' keys and gates, then read: a pool whose members span two steps pools once its
    last member lands, with the prior its layer handed over."""
    torch.manual_seed(sum(chunks))
    seq, layer = sum(chunks), 1
    k, gate, prior = torch.randn(seq, DIM), torch.randn(seq, DIM), torch.randn(KPOOL, DIM)
    q, w = torch.randn(seq, HEADS, DIM), torch.randn(seq, HEADS)
    table = torch.randperm(PAGES)[: -(-seq // PAGE)].tolist()
    pages = _Pages(3 * DIM)
    dsa = _dsa(pages)
    got, start = [], 0
    for chunk in chunks:
        end = start + chunk
        _plan(dsa, pages, table, start, end)
        _, keys = _handles(dsa, pages, chunk)
        pool_prior(keys, layer, prior)
        keys.add(layer, k=k[start:end], gate=gate[start:end])
        picks = keys.read(layer, q[start:end], weights=w[start:end])
        got += [_positions(row, table) for row in picks]
        start = end
    assert got == _ref_picks(q, w, k, gate, prior, list(range(seq)))
    assert not pages.aux[0].any(), "an add at one layer would write another layer's plane"


def test_a_request_past_a_prefix_hit_picks_over_the_keys_another_request_left_on_the_pages():
    """A prefix hit hands a request the pages another request wrote, its index keys and pooled keys with them, and the
    request's plan starts at the hit, where its KV plan's rows do: the resource keeps nothing per request, so it is
    safe past a hit (``prefix_skip_safe``), and the request picks as the reference indexer does over its whole
    sequence."""
    assert DSAManager.prefix_skip_safe
    torch.manual_seed(11)
    hit, seq, layer = 4 * PAGE, 6 * PAGE + 5, 1
    k, gate, prior = torch.randn(seq, DIM), torch.randn(seq, DIM), torch.randn(KPOOL, DIM)
    q, w = torch.randn(seq, HEADS, DIM), torch.randn(seq, HEADS)
    pages = _Pages(3 * DIM)
    dsa = _dsa(pages)
    # the first request: the shared pages, then a tail of its own on another page
    first = list(range(hit // PAGE + 1))
    tail_k, tail_gate = torch.randn(7, DIM), torch.randn(7, DIM)
    _plan(dsa, pages, first, 0, hit + 7, rid="first")
    _, keys = _handles(dsa, pages, hit + 7)
    pool_prior(keys, layer, prior)
    keys.add(layer, k=torch.cat([k[:hit], tail_k]), gate=torch.cat([gate[:hit], tail_gate]))
    # the second: the first's pages up to the hit, its own past it, and only its rows past the hit run
    second = first[:hit // PAGE] + list(range(20, 20 + -(-(seq - hit) // PAGE)))
    _plan(dsa, pages, second, hit, seq, rid="second")
    _, keys = _handles(dsa, pages, seq - hit)
    pool_prior(keys, layer, prior)
    keys.add(layer, k=k[hit:], gate=gate[hit:])
    picks = keys.read(layer, q[hit:], weights=w[hit:])
    got = [_positions(row, second) for row in picks]
    assert got == _ref_picks(q[hit:], w[hit:], k, gate, prior, list(range(hit, seq)))
    assert any(p < hit for row in got for p in row), "no pick reached the pages the hit handed over"


def test_a_selected_read_attends_the_picks_through_the_resource_at_its_scale():
    torch.manual_seed(3)
    seq, table = 40, list(range(3))
    pages = _Pages(3 * DIM)
    dsa = _dsa(pages)
    _plan(dsa, pages, table, 0, seq)
    latent, keys = _handles(dsa, pages, seq)
    pool_prior(keys, 0, torch.randn(KPOOL, DIM))
    keys.add(0, k=torch.randn(seq, DIM), gate=torch.randn(seq, DIM))
    picks = keys.read(0, torch.randn(seq, HEADS, DIM), weights=torch.randn(seq, HEADS))
    q = torch.randn(seq, HEADS, RANK)
    expected = dsa.attend(picks, q, q.new_empty(seq, HEADS, 0), pages.layer_view(0), SCALE)
    assert torch.equal(latent.read(0, q, selected=picks), expected)
    with pytest.raises(ValueError, match="planned at"):
        dsa.attend(picks, q, q.new_empty(seq, HEADS, 0), pages.layer_view(0), 2 * SCALE)


def test_an_add_pools_only_with_a_prior_its_layer_handed_over():
    pages = _Pages(3 * DIM)
    dsa = _dsa(pages)
    _plan(dsa, pages, [0], 0, 4)
    _, keys = _handles(dsa, pages, 4)
    with pytest.raises(ValueError, match="handed over no prior"):
        keys.add(0, k=torch.randn(4, DIM), gate=torch.randn(4, DIM))
    with pytest.raises(ValueError, match=r"a prior of shape \(4, 17\)"):
        pool_prior(keys, 0, torch.randn(KPOOL, DIM + 1))
    with pytest.raises(ValueError, match="isn't one of its layers"):
        pool_prior(keys, LAYERS, torch.randn(KPOOL, DIM))
    pool_prior(keys, 0, torch.randn(KPOOL, DIM))
    with pytest.raises(ValueError, match=r"the key entry holds \['gate', 'k'\]"):
        keys.add(0, k=torch.randn(4, DIM))


def test_the_prior_an_add_pools_with_is_the_layer_s_tensor_as_it_stands():
    """A weight loaded into the prior after the layer handed it over is the one the next add pools with."""
    torch.manual_seed(4)
    k, gate, prior = torch.randn(4, DIM), torch.randn(4, DIM), torch.zeros(KPOOL, DIM)
    pages = _Pages(3 * DIM)
    dsa = _dsa(pages)
    _plan(dsa, pages, [0], 0, 4)
    _, keys = _handles(dsa, pages, 4)
    pool_prior(keys, 0, prior)
    prior.copy_(torch.randn(KPOOL, DIM))
    keys.add(0, k=k, gate=gate)
    want, _ = _ref_pools(k, gate, prior, KPOOL)
    assert torch.allclose(pages.aux[0][0, KPOOL - 1, 2 * DIM:], want[0])


def test_selects_is_refused_since_every_kpool_step_picks():
    pages = _Pages(3 * DIM)
    dsa = _dsa(pages)
    _plan(dsa, pages, [0], 0, 4)
    _, keys = _handles(dsa, pages, 4)
    assert dsa.needs_selection()
    with pytest.raises(ValueError, match="selects"):
        selects(keys)
