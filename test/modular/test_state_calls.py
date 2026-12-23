"""A layer reaches declared state through a handle.

The order of a step's calls is the contract: a read sees this layer's latest add, and nothing adds to a layer after
its kept add. Nothing in a kernel would notice a broken order, so each rule raises here, naming the array and the
cause, in eager steps and at capture. A replay runs no Python, so it skips all of them.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

sys.path.insert(0, ".")

from unittest.mock import Mock

import pytest
import torch
from torch._dynamo.utils import counters

from mstar.engine import state
from mstar.engine.resources.attn.base import AttentionManager
from mstar.engine.resources.base import EngineResourceInfo
from mstar.engine.resources.kv.bounded.config import StreamPosition
from mstar.engine.resources.kv.bounded.manager import BoundedKVManager
from mstar.engine.resources.position.config import PositionConfig
from mstar.engine.resources.position.manager import RopeManager
from mstar.engine.resources.recurrent.config import RecurrentStep
from mstar.engine.resources.recurrent.pool import RecurrentStatePool
from mstar.engine.resources.resident import build_planner
from mstar.engine.resources.sampler import utils as sampler_utils
from mstar.engine.resources.sampler.config import SamplerStep
from mstar.engine.resources.sampler.resource import SamplerResource
from mstar.engine.resources.step import PIECEWISE_WALK, BucketKey, Segment, SlotLease, StepContext, SubmoduleStep
from mstar.engine.state import (
    Array,
    ArrayStep,
    Attend,
    Bidirectional,
    Block,
    Causal,
    CausalConv,
    Entry,
    Fork,
    GatedDeltaNet,
    KeptWindow,
    KVEntry,
    Layout,
    Mamba2,
    Positions,
    Read,
    Rope,
    Sampler,
    SampleStep,
    TensorType,
    Value,
    Window,
    add_read,
    at_last_token,
    causal_conv,
    draft_args,
    drew,
    fused_draw_args,
    gated_delta_net,
    kernel_setting,
    last_sampled,
    mamba2,
    position,
    positions,
    rope,
    sample,
    verify,
    verify_sampled,
)
from mstar.engine.state.adapters import (
    GDN,
    StateSetup,
    WithinStepHandle,
    _resolve,
    build_handle,
    build_specs,
    kv_layouts,
    state_steps,
)
from mstar.engine.state.calls import ArrayHandle, SamplerHandle
from mstar.engine.state.host_fields import HostFields

LAYERS, SLOTS, HEADS, DIM = 4, 64, 2, 8
TOKENS = 3


class _StubKV:
    """Holds real pages per layer and records writes instead of touching a plan."""

    def __init__(self, layers=LAYERS):
        self.pages = torch.zeros(layers, SLOTS, 2, HEADS, DIM)
        self.writes = []
        self.unopened = set()

    def layer_view(self, i):
        return self.pages[i]

    def write_kv(self, k, v, layer_idx=None, label=None, tokens=None):
        self.writes.append((layer_idx, label))
        self.pages[layer_idx, :k.shape[0], 0] = k
        self.pages[layer_idx, :k.shape[0], 1] = v

    def opens_label(self, rid, label):
        return (rid, label) not in self.unopened


class _StubAttn:
    """Reads the pages it is handed, and records who asked."""

    requires_kv_write = True
    max_segments_per_step = 7

    def __init__(self):
        self.runs = []

    def run(self, q, label=None, kv_cache_layer=None, k=None, v=None, layer_idx=None):
        self.runs.append((layer_idx, label, k is not None))
        return q + kv_cache_layer[:q.shape[0], 0]

    def select_last_hidden(self, x, label="main"):
        return x[-1:]

    def reads_step_kv(self, label=None):
        return not self.requires_kv_write


class _StubDense(_StubAttn):
    """Takes k and v at the read, as the dense backend does."""

    requires_kv_write = False


class _StubExchange(_StubAttn, AttentionManager):
    """Attention whose every call goes through its exchange, which hands its run the step whole."""

    def __init__(self):
        super().__init__()
        self.exchanges = []

    def step_exchanges(self, label=None):
        return True

    def exchange(self, run, q, k, v, label=None):
        self.exchanges.append("attend" if q is not None else "write")
        return run(q, k, v)


class _StubRagged:
    """A within-step kernel: only ever sees k and v at the read."""

    max_segments_per_step = 7

    def __init__(self):
        self.runs = []

    def run(self, q, k, v, label=None):
        self.runs.append(label)
        return q + k + v


class _StubPool:
    """Holds a real block per field and records scatters."""

    def __init__(self, blocks):
        self.blocks = blocks
        self.scatters = []

    def block(self, name, i):
        return self.blocks[name][i]

    def scatter_(self, name, value, layer_idx, *, label):
        self.scatters.append((name, layer_idx, label, value.shape))


class _StubLinear:
    """Writes its state block in place, as the kernels do."""

    def __init__(self):
        self.labels = []

    def run_conv(self, x, conv_layer, weight, bias, label):
        self.labels.append(label)
        conv_layer[0] = 1
        return x * 2

    def run(self, q, k, v, a, b, state_layer, a_log, dt_bias, label):
        self.labels.append(label)
        state_layer[0] = 1
        return v + 1


class _StubMamba2(_StubLinear):
    """Records what `Mamba2Manager.run` would get, and writes the ssm block in place as its kernels do."""

    def run(self, x, dt, b, c, ssm_layer, a_log, d, dt_bias, label):
        self.labels.append(label)
        self.ran = (x, dt, b, c, a_log, d, dt_bias)
        ssm_layer[0] = 1
        return x + 1


class _StubPositions:
    def __init__(self):
        self.ids = torch.arange(TOKENS)
        self.seen = []

    def position(self, rid, label):
        return 5

    def pos_ids(self, label):
        self.seen.append(label)
        return self.ids

    def apply_qk(self, q, k, label=None, rope_dtype=None):
        self.seen.append((label, rope_dtype))
        return q, k


def _ctx(capture=False, leased=False, rows=(1,)) -> StepContext:
    lease = SlotLease(slot=0, bucket=BucketKey("decode", len(rows), TOKENS)) if leased else None
    return StepContext(request_ids=rows, graph_walk="decode", slot=0, capture=capture, slot_lease=lease)


def _step(*handles, segments=None, ctx=None, **declared) -> SubmoduleStep:
    step = SubmoduleStep(
        segments=[Segment(1, "main", TOKENS)] if segments is None else segments,
        state={h.name: declared.get(h.name, SampleStep() if isinstance(h, SamplerHandle) else ArrayStep())
               for h in handles},
    )
    step.set_ctx(ctx or _ctx())
    return step


def _begin(*handles, **kwargs) -> SubmoduleStep:
    step = _step(*handles, **kwargs)
    for h in handles:
        h.begin_step(step)
    return step


def _array(**overrides) -> Array:
    return Array("kv", **{
        "nodes": {"LLM"}, "layers": frozenset(range(LAYERS)), "entry": KVEntry(heads=HEADS, head_dim=DIM),
        "max_len": SLOTS, "reads": {"attn": Read(mask=Causal(), op=Attend(q_heads=HEADS))}, **overrides,
    })


def _kv_handle(array=None, kv=None, attn=None) -> ArrayHandle:
    array = array or _array()
    resources = {"kv": kv or _StubKV(len(array.layers)), **{key: attn or _StubAttn() for key in array.reads}}
    return build_handle(array, resources, _resolve([array], StateSetup()))


def _value_handle(labels=frozenset({"main"})) -> ArrayHandle:
    entry = Entry({
        "state": TensorType((HEADS, DIM, DIM + 1), dtype=torch.float32, shard=0),
        "conv": TensorType((3 * HEADS * DIM, 3), dtype=None, shard=0),
    })
    updates = {"c": CausalConv(), "d": GatedDeltaNet()}
    array = replace(Value("gdn", nodes={"LLM"}, layers={1, 5}, entry=entry, updates=updates), labels=frozenset(labels))
    pool = _StubPool({
        "state": torch.zeros(2, SLOTS, HEADS, DIM + 1, DIM),
        "conv": torch.zeros(2, SLOTS, 3 * HEADS * DIM, 3),
    })
    return build_handle(array, {"gdn": pool, "d": _StubLinear()}, _resolve([_array(), array], StateSetup()))


def _within_handle(ragged=None) -> WithinStepHandle:
    array = _array(max_len=0, reads={"vision": Read(mask=Block(), op=Attend(q_heads=HEADS))})
    return build_handle(array, {"vision": ragged or _StubRagged()}, _resolve([array], StateSetup()))


def _sampler_handle(draws=1) -> SamplerHandle:
    resource = SamplerResource(vocab_size=8, enable_repetition_penalty=True, device=torch.device("cpu"))
    resource.ingest_request(1, None)
    return SamplerHandle(Sampler("sampler", nodes={"LLM"}, vocab_size=8, draws=draws), resource)


def _tensors(n=TOKENS):
    return torch.randn(n, HEADS, DIM), torch.randn(n, HEADS, DIM), torch.randn(n, HEADS, DIM)


# The calls


def test_a_read_sees_this_layers_add_through_the_layers_own_pages():
    kv, attn = _StubKV(), _StubAttn()
    h = _kv_handle(kv=kv, attn=attn)
    _begin(h)
    q, k, v = _tensors()
    h.add(2, k=k, v=v)
    out = h.read(2, q)
    assert kv.writes == [(2, "main")] and attn.runs == [(2, "main", True)]
    assert torch.equal(out, q + k), "the read should see the k this layer just added"
    assert kv.pages[0].abs().sum() == 0 and kv.pages[3].abs().sum() == 0, "the add should touch only its own layer"


def test_a_layer_id_is_the_models_and_the_pool_counts_among_the_arrays_layers():
    kv, attn = _StubKV(layers=2), _StubAttn()
    h = _kv_handle(_array(layers={3, 7}), kv=kv, attn=attn)
    _begin(h)
    q, k, v = _tensors()
    h.add(7, k=k, v=v)
    h.read(7, q)
    assert kv.writes == [(1, "main")] and attn.runs == [(1, "main", True)]


def test_a_label_comes_from_the_steps_segments():
    kv, attn = _StubKV(), _StubAttn()
    h = _kv_handle(_array(labels={"main", "cfg"}), kv=kv, attn=attn)
    _begin(h, segments=[Segment(1, "cfg", TOKENS)])
    q, k, v = _tensors()
    h.add(0, k=k, v=v)
    h.read(0, q)
    assert kv.writes == [(0, "cfg")] and attn.runs == [(0, "cfg", True)]


def test_an_array_steps_own_segments_win_over_the_steps():
    h = _kv_handle(_array(labels={"main", "cfg"}))
    _begin(h, kv=ArrayStep(segments=(Segment(1, "cfg", TOKENS),)))
    assert h.label == "cfg"


def test_a_kernel_that_takes_no_writes_gets_k_and_v_at_the_read():
    kv, attn = _StubKV(), _StubDense()
    h = _kv_handle(kv=kv, attn=attn)
    _begin(h)
    q, k, v = _tensors()
    h.add(1, k=k, v=v)
    h.read(1, q)
    assert kv.writes == [(1, "main")], "a kept add reaches the pages whatever kernel reads it"
    assert attn.runs == [(1, "main", True)]


def test_a_within_step_read_passes_the_add_to_the_kernel_and_keeps_no_hold():
    ragged = _StubRagged()
    h = _within_handle(ragged)
    _begin(h)
    q, k, v = _tensors()
    h.add(0, k=k, v=v)
    assert torch.equal(h.read(0, q), q + k + v)
    assert ragged.runs == ["main"]
    assert h._held is None, "a hold would pin the whole projection k and v are views of"


def test_a_within_step_add_nobody_read_goes_at_the_end_of_the_step():
    h = _within_handle()
    step = _begin(h)
    _, k, v = _tensors()
    h.add(0, k=k, v=v)
    assert h._held is not None
    h.end_step(step)
    assert h._held is None, "a hold after the step would pin its tensors until the node's next step"


def test_scratch_adds_can_repeat_before_the_kept_add():
    kv = _StubKV()
    h = _kv_handle(kv=kv)
    _begin(h)
    _, k, v = _tensors()
    h.add(0, keep=False, k=k, v=v)
    h.add(0, keep=False, k=k, v=v)
    h.add(0, k=k, v=v)
    assert len(kv.writes) == 3


def test_a_step_that_keeps_nothing_makes_every_add_scratch():
    h = _kv_handle()
    _begin(h, kv=ArrayStep(keep=False))
    _, k, v = _tensors()
    h.add(0, k=k, v=v)
    h.add(0, k=k, v=v)


def test_write_overwrites_a_value_field_in_its_stored_layout():
    h = _value_handle()
    _begin(h)
    h.write(5, state=torch.zeros(TOKENS, HEADS, DIM, DIM + 1))
    assert h._pool.scatters == [("state", 1, "main", (TOKENS, HEADS, DIM + 1, DIM))], "state is stored K-last"


class _RowPool(_StubPool):
    """Writes each scattered row into its layer's block, from slot 0."""

    def scatter_(self, name, value, layer_idx, *, label):
        self.blocks[name][layer_idx, :value.shape[0]] = value


def test_a_state_written_through_its_handle_reads_back_through_gdn():
    """GDN stores a state K-last and owns that layout both ways, so a row read back from the pool is the row written."""
    entry = Entry({
        "state": TensorType((HEADS, DIM, DIM + 1), dtype=torch.float32, shard=0),
        "conv": TensorType((3 * HEADS * DIM, 3), dtype=None, shard=0),
    })
    array = Value("gdn", nodes={"LLM"}, layers={5}, entry=entry, updates={"d": GatedDeltaNet()})
    stored = GDN().block(entry.tensors["state"]).shape
    pool = _RowPool({"state": torch.zeros(1, SLOTS, *stored), "conv": torch.zeros(1, SLOTS, 3 * HEADS * DIM, 3)})
    h = build_handle(array, {"gdn": pool, "d": _StubLinear()}, _resolve([_array(), array], StateSetup()))
    _begin(h)
    state = torch.randn(1, HEADS, DIM, DIM + 1)
    h.write(5, state=state)
    assert torch.equal(GDN().stored(pool.blocks["state"][0, :1]), state), "a write and a read disagree on the layout"


def test_updates_run_on_the_layers_own_field_and_write_it_in_place():
    h = _value_handle()
    _begin(h)
    x = torch.randn(TOKENS, 3 * HEADS * DIM)
    out = causal_conv(h, 5, x, weight=torch.ones(3 * HEADS * DIM, 4))
    assert torch.equal(out, x * 2)
    assert h._pool.blocks["conv"][1].abs().sum() > 0 and h._pool.blocks["conv"][0].abs().sum() == 0
    q, k, v = _tensors()
    core = gated_delta_net(h, 1, q, k, v, q, q, q, q)
    assert torch.equal(core, v + 1)
    assert h._pool.blocks["state"][0].abs().sum() > 0 and h._pool.blocks["state"][1].abs().sum() == 0


def test_mamba2_and_causal_conv_reach_the_mamba2_manager():
    channels = HEADS * DIM + 2 * 4
    entry = Entry({
        "ssm": TensorType((HEADS, DIM, 4), dtype=torch.float32, shard=0),
        "conv": TensorType((channels, 3), dtype=None, shard=0),
    })
    array = Value("ssm", nodes={"LLM"}, layers={1, 5}, entry=entry, updates={"c": CausalConv(), "m": Mamba2()})
    pool = _StubPool({"ssm": torch.zeros(2, SLOTS, HEADS, DIM, 4), "conv": torch.zeros(2, SLOTS, channels, 3)})
    run = _StubMamba2()
    h = build_handle(array, {"ssm": pool, "m": run}, _resolve([array], StateSetup()))
    _begin(h)
    xbc = torch.randn(TOKENS, channels)
    assert torch.equal(causal_conv(h, 5, xbc, weight=torch.ones(channels, 4)), xbc * 2)
    assert pool.blocks["conv"][1].abs().sum() > 0 and pool.blocks["conv"][0].abs().sum() == 0, "the conv ran on layer 5"
    x, dt, b = torch.randn(TOKENS, HEADS, DIM), torch.randn(TOKENS, HEADS), torch.randn(TOKENS, 1, 4)
    a_log, d, dt_bias = torch.randn(HEADS), torch.randn(HEADS), torch.randn(HEADS)
    assert torch.equal(mamba2(h, 1, x, dt, b, -b, a_log, d, dt_bias), x + 1)
    assert all(map(torch.equal, run.ran, (x, dt, b, -b, a_log, d, dt_bias))), "run takes the call's tensors as given"
    assert pool.blocks["ssm"][0].abs().sum() > 0 and pool.blocks["ssm"][1].abs().sum() == 0, "the update ran on layer 1"
    assert run.labels == ["main", "main"], "both kernels run on the Mamba-2 manager, under the step's label"


def test_positions_read_the_resource_at_the_steps_label():
    pos = _StubPositions()
    array = _array(labels={"main", "cfg"}, positions=Positions(rope=Rope(dtype=torch.bfloat16)))
    h = build_handle(array, {"kv": _StubKV(), "attn": _StubAttn(), "rope": pos}, _resolve([array], StateSetup()))
    _begin(h, segments=[Segment(1, "cfg", TOKENS)])
    assert position(h, 1, "cfg") == 5
    assert torch.equal(positions(h), pos.ids)
    q, k, _ = _tensors()
    assert rope(h, q, k) == (q, k)
    assert pos.seen == ["cfg", ("cfg", torch.bfloat16)], "each should read the step's label, and a declared dtype"


def test_rope_with_no_declared_dtype_rotates_in_qs():
    pos = _StubPositions()
    resources = {"kv": _StubKV(), "attn": _StubAttn(), "rope": pos}
    array = _array(positions=Positions(rope=Rope()))
    h = build_handle(array, resources, _resolve([array], StateSetup()))
    _begin(h)
    q, k, _ = _tensors()
    rope(h, q.double(), k)
    assert pos.seen == [("main", torch.float64)]


def test_rope_at_explicit_positions_rotates_there_and_without_k_rotates_q_alone(monkeypatch):
    seen = []
    monkeypatch.setattr(torch.ops.mstar, "rope_apply_qk_inplace",
                        lambda q, k, pos_ids, *args, **kwargs: seen.append((tuple(k.shape), pos_ids.tolist())))
    array = _array(positions=Positions(rope=Rope()))
    rotary = RopeManager(PositionConfig(kv_cache="kv"), torch.device("cpu"))
    h = build_handle(array, {"kv": _StubKV(), "attn": _StubAttn(), "rope": rotary}, _resolve([array], StateSetup()))
    _begin(h)
    q, _, _ = _tensors()
    at = torch.arange(TOKENS) + 1
    assert rope(h, q, None, at=at)[1] is None, "a rotation of q alone hands back no key"
    assert seen == [((TOKENS, 1, DIM), at.tolist())], (
        "the kernel would rotate at the step's planned positions, or a key the caller never passed"
    )


def test_at_last_token_reads_the_reads_resource_and_a_paged_read_reports_no_setting_back():
    h = _kv_handle()
    _begin(h)
    x = torch.arange(3.0)
    assert at_last_token(h, x).tolist() == [2.0]
    _refused(r"Array 'kv': no max_segments_per_step for read 'attn', whose binding PagedAttend reports back none",
             lambda: kernel_setting(h, "attn", "max_segments_per_step"))


def test_sample_takes_the_steps_rows_padding_included():
    h = _sampler_handle()
    seen = []
    h.resource.sample = lambda rows, logits: seen.append(rows) or logits.argmax(-1)
    ctx = _ctx(rows=(1,))
    ctx.set_padded_rids((1, -1))
    _begin(h, ctx=ctx)
    assert sample(h, torch.eye(2, 8)).tolist() == [0, 1]
    assert seen == [[1, -1]], "a padding row must stay in the rows, since the logits have a row for it"


def test_last_sampled_reads_the_resource_with_the_steps_rows():
    h = _sampler_handle()
    h.resource.loopback_tokens = torch.tensor
    _begin(h, ctx=_ctx(rows=(4, 5)))
    assert last_sampled(h).tolist() == [4, 5]


def test_two_draws_in_a_step_draw_at_different_offsets_and_a_third_raises(monkeypatch):
    offsets = []

    def draw(logits, *, rand_offset, **kwargs):
        offsets.append(int(rand_offset[0]))
        return torch.zeros(logits.shape[0], dtype=torch.long)

    monkeypatch.setattr(sampler_utils, "sample_tokens", draw)
    h = _sampler_handle(draws=2)
    h.resource.plan(SamplerStep(), _ctx())
    step = _begin(h)
    logits = torch.randn(1, 8)
    sample(h, logits)
    sample(h, logits)
    assert offsets[0] != offsets[1], "a second draw at the first's offset would repeat its randomness"
    with pytest.raises(ValueError, match=r"Sampler 'sampler': sample number 3 in one step, and draws is 2"):
        sample(h, logits)


def test_a_step_that_samples_too_few_times_is_refused_by_its_check():
    h = _sampler_handle(draws=2)
    h.resource.sample = lambda rows, logits: logits.argmax(-1)
    step = _begin(h)
    sample(h, torch.randn(1, 8))
    with pytest.raises(ValueError, match=r"Sampler 'sampler': a step listing it sampled 1 times, and draws is 2"):
        h.check_step(step)


def test_a_replay_checks_no_draws_and_inherits_none_from_a_failed_step():
    h = _sampler_handle()
    h.resource.sample = lambda rows, logits: logits.argmax(-1)
    failed = _begin(h)
    sample(h, torch.randn(1, 8))
    h.end_step(failed)
    replay = _begin(h, ctx=_ctx(leased=True, rows=(7,)))
    h.check_step(replay)
    assert h.rows == (7,) and h._drawn == 0, "the replay's rows, and no draws carried over"


@pytest.mark.parametrize("make", [_kv_handle, _sampler_handle], ids=["array", "sampler"])
def test_a_begin_on_an_open_handle_raises(make):
    h = make()
    step = _begin(h)
    _refused(rf"'{h.name}': a step began while another is open", lambda: h.begin_step(step))
    h.end_step(step)
    h.begin_step(step)


def test_a_capture_row_passes_the_opened_label_check_on_any_label():
    h = _kv_handle()
    h._kv.opens_label = lambda rid, label: False
    _begin(h, ctx=_ctx(capture=True))
    h.end_step(_step(h))
    _refused(r"Array 'kv': a step touches label 'main' of request 1, which it didn't open", lambda: _begin(h))


# Refusals: one per rule, each naming the array and the cause


def _refused(pattern: str, call) -> None:
    with pytest.raises(ValueError, match=pattern):
        call()


def test_an_add_on_an_array_the_step_does_not_list_raises():
    h = _kv_handle()
    _, k, v = _tensors()
    _refused(r"Array 'kv': add in a step that doesn't list the array", lambda: h.add(0, k=k, v=v))


def test_a_read_on_an_array_the_step_does_not_list_raises():
    h = _kv_handle()
    q, _, _ = _tensors()
    _refused(r"Array 'kv': read in a step that doesn't list the array", lambda: h.read(0, q))


def test_an_update_on_an_array_the_step_does_not_list_raises():
    h = _value_handle()
    q, k, v = _tensors()
    _refused(r"Array 'gdn': the update of state in a step that doesn't list",
             lambda: gated_delta_net(h, 1, q, k, v, q, q, q, q))


def test_a_sample_on_a_sampler_the_step_does_not_list_raises():
    h = _sampler_handle()
    _refused(r"Sampler 'sampler': sample in a step that doesn't list", lambda: sample(h, torch.ones(1, 8)))


def _verifying_handle(k=2) -> SamplerHandle:
    resource = SamplerResource(vocab_size=8, enable_repetition_penalty=False, device=torch.device("cpu"),
                               verify_draft_tokens=k)
    resource.ingest_request(1, None)
    return SamplerHandle(Sampler("sampler", nodes={"LLM"}, vocab_size=8, penalty=False, verify=k), resource)


def _begin_verify_step(h: SamplerHandle, verifies: bool = True) -> SubmoduleStep:
    """A step listing the sampler and an array, which runs a verify step if ``verifies``."""
    step = SubmoduleStep(segments=[Segment(1, "main", TOKENS)],
                         state={h.name: SampleStep(), "kv": ArrayStep(verify=verifies)})
    step.set_ctx(_ctx())
    h.begin_step(step)
    return step


def test_verify_is_the_steps_draw_over_its_rows():
    h = _verifying_handle()
    seen = []
    h.resource.verify = lambda rows, logits, drafts, *proposal: seen.append(rows) or (drafts, drafts[:, 0])
    step = _begin_verify_step(h)
    drafts = torch.zeros(1, 2, dtype=torch.long)
    verify(h, torch.randn(3, 8), drafts)
    h.check_step(step)
    assert seen == [[1]]
    _refused(r"Sampler 'sampler': draw number 2 in one step, and draws is 1",
             lambda: verify(h, torch.randn(3, 8), drafts))


def test_drafts_drawn_with_draft_args_verify_against_their_logits():
    """A drafter's draws are part of the step's verify draw: `draft_args` once over the step's rows, before the
    verify, which then takes the logits the drafts were drawn from, and only then. `verify` refuses them, since its
    point-mass test would keep fewer of them."""
    h = _verifying_handle()
    seen = []
    h.resource.draft_args = lambda rows: seen.append(rows) or "args"
    h.resource.verify = lambda rows, logits, drafts, *proposal: seen.append(proposal) or (drafts, drafts[:, 0])
    drafts, draft_logits = torch.zeros(1, 2, dtype=torch.long), torch.randn(1, 2, 8)
    step = _begin_verify_step(h)
    assert draft_args(h) == "args"
    _refused(r"Sampler 'sampler': draft_args after the step's draft_args", lambda: draft_args(h))
    _refused(r"Sampler 'sampler': verify after the step's draft_args",
             lambda: verify(h, torch.randn(3, 8), drafts))
    _refused(r"Sampler 'sampler': verify_sampled requires draft_logits",
             lambda: verify_sampled(h, torch.randn(3, 8), drafts, None))
    verify_sampled(h, torch.randn(3, 8), drafts, draft_logits)
    h.check_step(step)
    h.end_step(step)
    assert seen == [[1], (draft_logits,)]
    step = _begin_verify_step(h)
    _refused(r"Sampler 'sampler': verify_sampled with no draft_args this step drew the drafts",
             lambda: verify_sampled(h, torch.randn(3, 8), drafts, draft_logits))
    verify(h, torch.randn(3, 8), drafts)
    _refused(r"Sampler 'sampler': draft_args after the step's draft_args or verify", lambda: draft_args(h))


def test_sampler_unfiltered_lean_kernel_setting():
    s_verify = Sampler("sampler", nodes={"LLM"}, vocab_size=16, penalty=False, verify=2)
    (spec,) = build_specs([s_verify], kernel_settings={"sampler": {"unfiltered_lean": True}})
    assert spec.unfiltered_lean is True
    s_plain = Sampler("sampler", nodes={"LLM"}, vocab_size=16)
    with pytest.raises(ValueError, match="unfiltered_lean is a verifying sampler's lean step"):
        build_specs([s_plain], kernel_settings={"sampler": {"unfiltered_lean": True}})


def test_draft_args_on_a_sampler_that_declares_no_drafts_raises():
    h = _sampler_handle()
    _begin(h)
    _refused(r"Sampler 'sampler': draft_args on a sampler that declares no drafts to verify", lambda: draft_args(h))


def test_a_verify_on_a_sampler_that_declares_no_drafts_raises():
    h = _sampler_handle()
    _begin(h)
    _refused(r"Sampler 'sampler': verify on a sampler that declares no drafts to verify",
             lambda: verify(h, torch.ones(3, 8), torch.zeros(1, 2, dtype=torch.long)))


def test_a_verify_in_a_step_that_settles_no_array_raises():
    """Nothing would take a row's rejected entries back."""
    h = _verifying_handle()
    _begin_verify_step(h, verifies=False)
    _refused(r"Sampler 'sampler': verify in a step that runs no array's verify step",
             lambda: verify(h, torch.ones(3, 8), torch.zeros(1, 2, dtype=torch.long)))


def test_a_verify_on_a_sampler_the_step_does_not_list_raises():
    h = _verifying_handle()
    _refused(r"Sampler 'sampler': verify in a step that doesn't list",
             lambda: verify(h, torch.ones(3, 8), torch.zeros(1, 2, dtype=torch.long)))


def test_a_call_after_the_steps_end_raises():
    h = _kv_handle()
    h.end_step(_begin(h))
    _, k, v = _tensors()
    _refused(r"doesn't list the array", lambda: h.add(0, k=k, v=v))


def test_a_call_on_an_undeclared_layer_raises():
    h = _kv_handle()
    _begin(h)
    q, k, v = _tensors()
    _refused(r"Array 'kv': add on layer 9, which the array doesn't declare", lambda: h.add(9, k=k, v=v))
    _refused(r"Array 'kv': read on layer 9, which the array doesn't declare", lambda: h.read(9, q))


def test_a_within_step_call_on_an_undeclared_layer_raises():
    h = _within_handle()
    _begin(h)
    _, k, v = _tensors()
    _refused(r"Array 'kv': add on layer 9, which the array doesn't declare", lambda: h.add(9, k=k, v=v))


def test_an_update_on_an_undeclared_layer_raises():
    h = _value_handle()
    _begin(h)
    _refused(r"Array 'gdn': no field 'conv' on layer 3",
             lambda: causal_conv(h, 3, torch.ones(TOKENS, 6), weight=torch.ones(6, 4)))


def test_an_add_after_a_kept_add_raises():
    h = _kv_handle()
    _begin(h)
    _, k, v = _tensors()
    h.add(0, k=k, v=v)
    _refused(r"Array 'kv': an add on layer 0 after its kept add", lambda: h.add(0, k=k, v=v))


def test_the_kept_add_may_follow_a_read():
    """A world model's chunk step runs scratch passes, each an add and a read, then one kept pass in the same layers."""
    h = _kv_handle()
    step = _begin(h)
    q, k, v = _tensors()
    for layer in range(LAYERS):
        h.add(layer, keep=False, k=k, v=v)
        h.read(layer, q)
        h.add(layer, k=k, v=v)
        h.read(layer, q)
    h.check_step(step)


def test_the_kept_add_still_ends_a_layer():
    h = _kv_handle()
    _begin(h)
    q, k, v = _tensors()
    h.add(0, keep=False, k=k, v=v)
    h.read(0, q)
    h.add(0, k=k, v=v)
    h.read(0, q)
    _refused(r"Array 'kv': an add on layer 0 after its kept add", lambda: h.add(0, keep=False, k=k, v=v))


def test_a_kept_add_after_a_read_with_no_add_before_it_raises():
    """A read before any add of its layer attends the step's slots before anything wrote them, which no later add
    can repair; only a read that a scratch add came before may precede the kept add."""
    h = _kv_handle()
    _begin(h)
    q, k, v = _tensors()
    h.read(0, q)
    _refused(r"Array 'kv': a kept add on layer 0 after a read that no add of the layer came before",
             lambda: h.add(0, k=k, v=v))
    h.add(1, keep=False, k=k, v=v)
    h.read(1, q)
    h.add(1, k=k, v=v)


def test_a_kept_add_after_a_read_leaves_its_own_entries_on_the_pages():
    """On a kernel that reads the pages, the scratch pass writes the step's slots and the kept add writes them again."""
    kv = _StubKV()
    h = _kv_handle(kv=kv)
    _begin(h)
    q, scratch_k, scratch_v = _tensors()
    _, k, v = _tensors()
    h.add(0, keep=False, k=scratch_k, v=scratch_v)
    h.read(0, q)
    h.add(0, k=k, v=v)
    assert torch.equal(h.read(0, q), q + k), "the read after the kept add should see the kept add's keys"
    assert torch.equal(kv.pages[0, :TOKENS, 0], k) and torch.equal(kv.pages[0, :TOKENS, 1], v), (
        "the pages the step commits should hold the kept add, not the scratch pass"
    )


def test_a_kernel_that_takes_k_and_v_at_the_read_gets_the_kept_add_after_a_read():
    """The dense kernel takes each add at its read, so its read after the kept add takes the kept add, and only the kept
    add reaches the pages."""
    kv, attn, taken = _StubKV(), _StubDense(), []
    attn.run = lambda q, label=None, kv_cache_layer=None, k=None, v=None, layer_idx=None: taken.append((k, v)) or q
    h = _kv_handle(kv=kv, attn=attn)
    _begin(h)
    q, scratch_k, scratch_v = _tensors()
    _, k, v = _tensors()
    h.add(0, keep=False, k=scratch_k, v=scratch_v)
    h.read(0, q)
    h.add(0, k=k, v=v)
    h.read(0, q)
    assert [(a is k, b is v) for a, b in taken] == [(False, False), (True, True)], (
        "each read should take the add just before it"
    )
    assert kv.writes == [(0, "main")] and h._held is None, "the pages should hold the kept add, not the scratch pass"


def test_a_scratch_add_after_a_read_starts_another_pass():
    """Pi0.5's action step runs every Euler step in one engine step: each adds the action tokens again and reads."""
    h = _kv_handle()
    step = _begin(h, kv=ArrayStep(keep=False))
    q, k, v = _tensors()
    for _ in range(2):
        for layer in range(LAYERS):
            h.add(layer, k=k, v=v)
            h.read(layer, q)
    h.check_step(step)


def test_write_on_an_append_only_array_raises():
    h = _kv_handle()
    _begin(h)
    _refused(r"Array 'kv': write on an append-only array", lambda: h.write(0, k=torch.ones(1)))


def test_write_at_positions_has_no_layout_yet():
    h = _value_handle()
    _begin(h)
    _refused(r"Array 'gdn': no layout yet: write at positions",
             lambda: h.write(1, at=torch.tensor([0]), state=torch.ones(1)))


def test_keep_true_on_max_len_zero_raises():
    h = _within_handle()
    _begin(h)
    _, k, v = _tensors()
    _refused(r"Array 'kv': keep=True, and max_len 0 keeps nothing", lambda: h.add(0, keep=True, k=k, v=v))


def test_a_within_step_read_with_no_add_raises():
    h = _within_handle()
    _begin(h)
    q, _, _ = _tensors()
    _refused(r"Array 'kv': a read on layer 0 with no add before it", lambda: h.read(0, q))


def test_a_second_update_of_a_field_in_a_layer_raises():
    h = _value_handle()
    _begin(h)
    x, weight = torch.ones(TOKENS, 6), torch.ones(6, 4)
    causal_conv(h, 1, x, weight=weight)
    _refused(r"Array 'gdn': a second update of conv on layer 1", lambda: causal_conv(h, 1, x, weight=weight))


@pytest.mark.parametrize("call, name", [
    (lambda h, q, k, v: h.add(1, k=k, v=v), "add"),
    (lambda h, q, k, v: add_read(h, 1, q, k=k, v=v), "add_read"),
    (lambda h, q, k, v: at_last_token(h, q), "at_last_token"),
    (lambda h, q, k, v: kernel_setting(h, "d", "splits"), "kernel_setting of 'd'"),
], ids=["add", "add_read", "at_last_token", "kernel_setting"])
def test_a_call_a_value_does_not_run_has_no_layout_yet(call, name):
    h = _value_handle()
    _begin(h)
    _refused(rf"Array 'gdn': no layout yet: {name} on a ValueHandle", lambda: call(h, *_tensors()))


def test_an_update_the_value_does_not_declare_is_refused():
    entry = Entry({
        "state": TensorType((HEADS, DIM, DIM), dtype=torch.float32, shard=0),
        "conv": TensorType((6, 3), dtype=None, shard=0),
    })
    array = Value("gdn", nodes={"LLM"}, layers={1}, entry=entry, updates={"d": GatedDeltaNet()})
    pool = _StubPool({"state": torch.zeros(1, SLOTS, HEADS, DIM, DIM), "conv": torch.zeros(1, SLOTS, 6, 3)})
    h = build_handle(array, {"gdn": pool, "d": _StubLinear()}, _resolve([_array(), array], StateSetup()))
    _begin(h)
    _refused(r"Array 'gdn': an update of type CausalConv, which the array doesn't declare",
             lambda: causal_conv(h, 1, torch.ones(TOKENS, 6), weight=torch.ones(6, 4)))


def test_a_read_with_no_op_or_with_mask_arguments_has_no_layout_yet():
    h = _kv_handle()
    _begin(h)
    q, _, _ = _tensors()
    _refused(r"Array 'kv': no layout yet: a read with no op", lambda: h.read(0))
    _refused(r"Array 'kv': no layout yet: mask arguments \['top_k'\]", lambda: h.read(0, q, top_k=3))


def test_a_step_on_an_undeclared_label_raises():
    h = _kv_handle()
    _refused(r"Array 'kv': a step touches labels \['cfg'\], and the array declares \['main'\]",
             lambda: _begin(h, segments=[Segment(1, "cfg", TOKENS)]))


def test_a_step_over_two_labels_that_isnt_label_major_has_no_layout_yet():
    h = _kv_handle(_array(labels={"main", "cfg"}))
    segments = [Segment(1, "main", TOKENS), Segment(1, "cfg", TOKENS), Segment(2, "main", TOKENS)]
    _refused(r"Array 'kv': no layout yet: segments name 'main', 'cfg', 'main'",
             lambda: _begin(h, segments=segments, ctx=_ctx(rows=(1, 2))))


def test_a_fork_on_an_undeclared_label_raises():
    h = _kv_handle()
    fork = Fork(src="main", dst="cfg", at="start")
    _refused(r"Array 'kv': a fork names labels \['cfg'\]", lambda: _begin(h, kv=ArrayStep(forks=(fork,))))


def test_a_row_on_a_label_its_request_did_not_open_raises():
    kv = _StubKV()
    kv.unopened.add((1, "main"))
    h = _kv_handle(kv=kv)
    _refused(r"Array 'kv': a step touches label 'main' of request 1, which it didn't open", partial(_begin, h))


def test_each_replay_starts_clean_for_an_add_that_runs_outside_the_graph():
    h = _kv_handle()
    for _ in range(2):
        step = _begin(h, ctx=_ctx(leased=True), kv=ArrayStep(eager_add=True))
        _add(h, 1)
        h.end_step(step)


def test_adds_outside_the_graph_write_every_layer_before_a_read_attends_the_pages():
    kv, attn = _StubKV(), _StubAttn()
    h = _kv_handle(kv=kv, attn=attn)
    _begin(h, kv=ArrayStep(eager_add=True))
    q, k, v = _tensors()
    for layer in range(LAYERS):
        h.add(layer, k=k + layer, v=v)
    out = h.read(0, q)
    assert kv.writes == [(layer, "main") for layer in range(LAYERS)]
    assert attn.runs == [(0, "main", False)] and torch.equal(out, q + k)


def test_an_exchanging_step_writes_each_add_once_through_the_exchange():
    # an add waits for its read's exchange, so one its layer never reads is written at the next add or the check
    kv, attn = _StubKV(), _StubExchange()
    h = _kv_handle(kv=kv, attn=attn)
    step = _begin(h)
    q, k, v = _tensors()
    for layer in range(LAYERS):
        h.add(layer, k=k, v=v)
        if layer == 1:
            h.read(1, q)
    h.check_step(step)
    assert kv.writes == [(layer, "main") for layer in range(LAYERS)]
    assert attn.exchanges == ["write", "attend", "write", "write"]


@pytest.mark.parametrize("attn", [_StubDense, _StubExchange], ids=["dense", "exchange"])
def test_an_add_outside_the_graph_is_refused_where_its_read_needs_the_steps_kv(attn):
    h = _kv_handle(attn=attn())
    _begin(h, kv=ArrayStep(eager_add=True))
    _, k, v = _tensors()
    _refused(r"Array 'kv': an eager_add step adds layer 0 outside the graph .* needs the step's own k and v",
             lambda: h.add(0, k=k, v=v))


@pytest.mark.parametrize("make, declared, cause", [
    (_kv_handle, ArrayStep(advance=(1,)), "advance or position_ids"),
    (_kv_handle, ArrayStep(position_ids=torch.zeros(1)), "advance or position_ids"),
    (_value_handle, ArrayStep(placeholders=frozenset({(1, "main")})), "a step sets placeholders, and the array has no"),
    (_value_handle, ArrayStep(eager_add=True), "eager_add on a Value whose update ops write every field"),
    (_within_handle, ArrayStep(forks=(Fork(src="main", dst="main", at="start"),)), "forks an array with max_len 0"),
], ids=["advance", "position_ids", "placeholders", "eager_add", "forks"])
def test_a_step_field_the_array_cannot_use_is_refused(make, declared, cause):
    h = make()
    _refused(cause, lambda: _begin(h, **{h.name: declared}))


@pytest.mark.parametrize("call", [
    positions,
    lambda h: rope(h, torch.zeros(1), torch.zeros(1)),
    lambda h: at_last_token(h, torch.zeros(1)),
], ids=["positions", "rope", "at_last_token"])
def test_a_read_of_this_steps_plan_on_an_unlisted_array_raises(call):
    _refused(r"Array 'kv': .* in a step that doesn't list the array", lambda: call(_kv_handle()))


def test_last_sampled_on_an_unlisted_sampler_raises():
    _refused("last_sampled in a step that doesn't list the sampler", lambda: last_sampled(_sampler_handle()))


def test_a_placeholder_row_may_touch_a_label_its_request_did_not_open():
    kv = _StubKV()
    kv.unopened.add((1, "main"))
    h = _kv_handle(kv=kv)
    _begin(h, kv=ArrayStep(placeholders=frozenset({(1, "main")})))


def test_keep_false_on_a_value_with_updates_raises():
    h = _value_handle()
    _refused(r"Array 'gdn': keep=False on a Value with tensor fields", lambda: _begin(h, gdn=ArrayStep(keep=False)))


def test_a_replay_skips_every_step_check():
    kv = _StubKV()
    kv.unopened.add((1, "main"))
    h = _kv_handle(kv=kv)
    step = _begin(h, segments=[Segment(1, "cfg", TOKENS)], ctx=_ctx(leased=True))
    assert h.label == "cfg", "preprocess runs on a replay too, and reads the step's label"
    h.end_step(step)


def test_a_replay_doesnt_answer_for_the_scratch_adds_of_a_failed_step():
    h = _kv_handle()
    failed = _begin(h)
    _add(h, 1, keep=False)
    h.end_step(failed)
    h.check_step(_begin(h, ctx=_ctx(leased=True)))


def test_capture_runs_the_checks():
    h = _kv_handle()
    _refused(r"a step touches labels \['cfg'\]",
             lambda: _begin(h, segments=[Segment(1, "cfg", TOKENS)], ctx=_ctx(capture=True, leased=True)))


# Under compile


class _Block(torch.nn.Module):
    def __init__(self, layer, h):
        super().__init__()
        self.layer, self.h = layer, h

    def forward(self, x):
        self.h.add(self.layer, k=x * 2, v=x + 1)
        return self.h.read(self.layer, x)


@torch.no_grad()
def test_blocks_compiled_one_by_one_share_a_graph_and_leave_no_hold():
    """The ViT compiles each block alone so they reuse one traced graph, which a guard on the layer would undo."""
    torch._dynamo.reset()
    calls = []

    @torch.library.custom_op("mstar_test::ragged", mutates_args=())
    def ragged(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        calls.append(1)
        return q + k + v

    @ragged.register_fake
    def _(q, k, v):
        return q.new_empty(q.shape)

    class _Op(_StubRagged):
        def run(self, q, k, v, label=None):
            return ragged(q, k, v)

    h = _within_handle(_Op())
    _begin(h)
    blocks = [_Block(i, h) for i in range(LAYERS)]
    for block in blocks:
        block.forward = torch.compile(block.forward, dynamic=True)
    x = torch.randn(TOKENS, HEADS, DIM)
    blocks[0](x)
    with torch.compiler.set_stance("fail_on_recompile"):
        for block in blocks[1:]:
            block(x)
        for block in blocks:
            block(torch.randn(TOKENS + 2, HEADS, DIM))
    assert len(calls) == 2 * LAYERS
    assert h._held is None, "a compiled block should not return k and v from its graph"


# One call for add then read. Two breaks compile a resume frame between them, once per shape, paid at boot. So a layer
# with nothing traced between them takes one break.


@pytest.mark.parametrize("attn", [_StubAttn, _StubDense], ids=["pages", "held"])
@pytest.mark.parametrize("keep", [None, False], ids=["kept", "scratch"])
def test_add_read_does_what_add_then_read_does(attn, keep):
    kv_two, attn_two, kv_one, attn_one = _StubKV(), attn(), _StubKV(), attn()
    two, one = _kv_handle(kv=kv_two, attn=attn_two), _kv_handle(kv=kv_one, attn=attn_one)
    _begin(two)
    _begin(one)
    q, k, v = _tensors()
    two.add(1, keep=keep, k=k, v=v)
    expected = two.read(1, q)
    assert add_read(one, 1, q, keep=keep, k=k, v=v).equal(expected)
    assert (kv_one.writes, attn_one.runs) == (kv_two.writes, attn_two.runs)
    assert kv_one.pages.equal(kv_two.pages)
    assert (one._kept, one._scratch, one._read) == (two._kept, two._scratch, two._read)


def _added(h, q, k, v):
    h.add(0, k=k, v=v)


@pytest.mark.parametrize(("setup", "layer", "keep", "with_q", "mask_args", "cause"), [
    (None, LAYERS + 1, None, True, {}, f"add on layer {LAYERS + 1}, which the array doesn't declare"),
    (_added, 0, None, True, {}, "an add on layer 0 after its kept add"),
    # both calls would refuse, and the add's check runs first
    (_added, 0, None, False, {}, "an add on layer 0 after its kept add"),
    (None, 0, None, False, {}, "no layout yet: a read with no op"),
    (None, 0, None, True, {"top_k": 3}, r"no layout yet: mask arguments \['top_k'\]"),
])
def test_add_read_refuses_with_the_message_of_the_call_that_refuses(setup, layer, keep, with_q, mask_args, cause):
    q, k, v = _tensors()
    read_q = q if with_q else None
    messages = []
    for run in (
        lambda h: (h.add(layer, keep=keep, k=k, v=v), h.read(layer, read_q, **mask_args)),
        lambda h: add_read(h, layer, read_q, keep=keep, k=k, v=v, **mask_args),
    ):
        h = _kv_handle()
        _begin(h)
        if setup:
            setup(h, q, k, v)
        with pytest.raises(ValueError, match=f"Array 'kv': {cause}") as refused:
            run(h)
        messages.append(str(refused.value))
    assert messages[0] == messages[1]


def test_add_read_on_an_array_the_step_does_not_list_raises():
    q, k, v = _tensors()
    _refused(r"Array 'kv': add in a step that doesn't list the array", lambda: add_read(_kv_handle(), 0, q, k=k, v=v))


def test_add_read_refuses_keep_true_in_a_step_that_keeps_nothing_as_add_does():
    h = _kv_handle()
    _begin(h, kv=ArrayStep(keep=False))
    q, k, v = _tensors()
    _refused(r"Array 'kv': keep=True on layer 0 in a step with keep=False",
             lambda: add_read(h, 0, q, keep=True, k=k, v=v))


def test_add_read_refuses_an_array_with_max_len_0_whose_read_stays_in_the_graph():
    h = _within_handle()
    _begin(h)
    q, k, v = _tensors()
    _refused(r"Array 'kv': add_read with max_len 0", lambda: add_read(h, 0, q, k=k, v=v))


def _resume_frames(fn, *args) -> list[str]:
    """Counted from Dynamo's resume frames, since a frame with no graph doesn't show in ``graph_break_count``."""
    torch._dynamo.reset()
    counters.clear()
    torch.compile(fn)(*args)
    return sorted(counters["resumes"])


@torch.no_grad()
def test_add_read_compiles_one_resume_frame_where_add_then_read_compile_two():
    h = _kv_handle()
    _begin(h)
    q, k, v = _tensors()

    def two_calls(q, k, v):
        h.add(0, keep=False, k=k * 2, v=v * 2)
        return h.read(0, q * 2) * 2

    def one_call(q, k, v):
        return add_read(h, 1, q * 2, keep=False, k=k * 2, v=v * 2) * 2

    assert len(_resume_frames(two_calls, q, k, v)) == 2
    frames = _resume_frames(one_call, q, k, v)
    assert len(frames) == 1 and "in_one_call" in frames[0], frames


# What a step keeps, which the resources decide for the step as a whole


def _add(h, layer, **kwargs) -> None:
    _, k, v = _tensors()
    h.add(layer, k=k, v=v, **kwargs)


def test_a_scratch_add_then_a_kept_add_passes_the_check():
    h = _kv_handle()
    step = _begin(h)
    _add(h, 1, keep=False)
    for layer in range(LAYERS):
        _add(h, layer)
    h.check_step(step)


def test_a_step_that_keeps_adds_on_only_some_layers_is_refused():
    h = _kv_handle()
    step = _begin(h)
    _add(h, 1)
    _refused(r"Array 'kv': layers \[0, 2, 3\] have no add in a step that keeps adds on others",
             lambda: h.check_step(step))


def test_a_step_that_adds_on_no_layer_only_reads_and_passes():
    h = _kv_handle()
    h.check_step(_begin(h, segments=[Segment(1, "main", 0)]))


def test_a_step_that_keeps_rows_at_span_above_0_and_adds_nothing_is_refused():
    """The pages keep a step's span whether or not an add wrote it, and later reads would see those entries."""
    h = _kv_handle()
    step = _begin(h)
    _refused(r"Array 'kv': a step that keeps lists rows at span above 0 and adds nothing",
             lambda: h.check_step(step))


def test_a_placeholder_row_needs_no_add():
    h = _kv_handle()
    h.check_step(_begin(h, kv=ArrayStep(placeholders=frozenset({(1, "main")}))))


def test_a_captured_step_with_eager_adds_needs_no_add_in_its_forward():
    h = _kv_handle()
    h.check_step(_begin(h, ctx=_ctx(capture=True, leased=True), kv=ArrayStep(eager_add=True)))


def _plain_value_handle() -> ArrayHandle:
    """A Value of one field no update op writes, as the Qwen3-TTS codec's watermark caches are."""
    array = Value("wm", nodes={"LLM"}, layers={0}, entry=Entry({"caches": TensorType((4,), dtype=torch.float32)}))
    return build_handle(array, {"wm": _StubPool({"caches": torch.zeros(1, SLOTS, 4)})}, _resolve([array], StateSetup()))


def test_a_captured_value_step_with_eager_calls_needs_no_write_in_its_forward():
    h = _plain_value_handle()
    h.check_step(_begin(h, ctx=_ctx(capture=True, leased=True), wm=ArrayStep(eager_add=True)))


@pytest.mark.parametrize("leased", [False, True], ids=["eager", "replay"])
def test_a_value_step_with_eager_calls_still_needs_its_write(leased):
    """Its write runs in Python after the forward, on a replay too, so every step but a capture checks it."""
    h = _plain_value_handle()
    step = _begin(h, ctx=_ctx(leased=leased), wm=ArrayStep(eager_add=True))
    _refused(r"Array 'wm': layer 0's fields \['caches'\] are unwritten in a kept step", lambda: h.check_step(step))
    h.write(0, caches=torch.ones(1, 4))
    h.check_step(step)


def test_a_replay_checks_no_value_write_its_graph_made():
    h = _plain_value_handle()
    h.check_step(_begin(h, ctx=_ctx(leased=True)))


def test_a_region_s_step_sets_no_eager_add():
    """A region's replay counts its rows as written, so a write that never ran would pass there and fail eagerly."""
    h = _plain_value_handle()
    region = StepContext(request_ids=(1,), graph_walk=PIECEWISE_WALK, slot=0, capture=True)
    _refused(r"Array 'wm': a region's step sets eager_add", lambda: _begin(h, ctx=region, wm=ArrayStep(eager_add=True)))


def test_a_resident_replay_whose_step_sets_eager_add_is_refused():
    """A replay skips the step's checks, and its capture's declaration may not have set eager_add: a resident step's
    calls outside the graph would address the host's last plan, another step's."""
    h = _plain_value_handle()
    ctx = _ctx(leased=True)
    ctx.resident = object()
    _refused(r"Array 'wm': a resident step sets eager_add", lambda: _begin(h, ctx=ctx, wm=ArrayStep(eager_add=True)))


def test_an_eager_step_with_eager_adds_still_needs_its_adds():
    h = _kv_handle()
    step = _begin(h, kv=ArrayStep(eager_add=True))
    _refused(r"Array 'kv': a step that keeps lists rows at span above 0 and adds nothing", lambda: h.check_step(step))


def test_a_layer_ending_on_a_scratch_add_in_a_step_that_keeps_is_refused():
    h = _kv_handle()
    step = _begin(h)
    _add(h, 1, keep=False)
    _refused(r"Array 'kv': layers \[1\] end on a scratch add in a step that keeps its adds", lambda: h.check_step(step))


def test_keep_true_in_a_step_with_keep_false_is_refused():
    h = _kv_handle()
    _begin(h, kv=ArrayStep(keep=False))
    _refused(r"Array 'kv': keep=True on layer 1 in a step with keep=False", lambda: _add(h, 1, keep=True))


def test_a_step_with_keep_false_passes_its_check_with_scratch_adds():
    h = _kv_handle()
    step = _begin(h, kv=ArrayStep(keep=False))
    _add(h, 1)
    _add(h, 1, keep=False)
    h.check_step(step)


def test_a_read_cannot_take_the_add_held_for_another_layer():
    h = _within_handle()
    _begin(h)
    q, k, v = _tensors()
    h.add(0, k=k, v=v)
    h.add(1, k=k, v=v)
    _refused(r"Array 'kv': a read on layer 0 would take the add of layer 1", lambda: h.read(0, q))


# The layer's two forms


def test_every_call_takes_the_layer_as_the_int_or_its_cpu_tensor():
    kv = _kv_handle()
    _begin(kv)
    q, k, v = _tensors()
    kv.add(torch.tensor(1), k=k, v=v)
    kv.read(torch.tensor(1), q)
    kv.add(2, k=k, v=v)
    kv.read(2, q)
    assert kv._kv.writes == [(1, "main"), (2, "main")], "the tensor form should name the layer the int does"
    assert kv._read == {1, 2}

    gdn = _value_handle()
    _begin(gdn)
    x = torch.randn(TOKENS, 3 * HEADS * DIM)
    causal_conv(gdn, torch.tensor(1), x, weight=torch.ones(3 * HEADS * DIM, 4))
    gated_delta_net(gdn, torch.tensor(5), q, k, v, q, q, q, q)
    assert gdn._updated == {("conv", 1), ("state", 5)}
    gdn._pool.scatter_ = Mock()
    gdn.write(torch.tensor(5), conv=torch.ones(1, 3 * HEADS * DIM, 3))
    assert gdn._pool.scatter_.call_args.args[2] == 1, "layer 5 is the second of the Value's declared layers"


@pytest.mark.parametrize("layer", [
    torch.tensor([1]), torch.tensor(1.0), torch.tensor(1, dtype=torch.int32), torch.tensor(1, device="meta"),
], ids=["not_0d", "a_float", "not_int64", "off_the_cpu"])
def test_every_call_refuses_any_other_layer_tensor_naming_the_array(layer):
    cause = r"a layer tensor must be 0-d int64 on the CPU"
    kv = _kv_handle()
    _begin(kv)
    q, k, v = _tensors()
    _refused(rf"Array 'kv': {cause}", lambda: kv.add(layer, k=k, v=v))
    _refused(rf"Array 'kv': {cause}", lambda: kv.read(layer, q))
    gdn = _value_handle()
    _begin(gdn)
    _refused(rf"Array 'gdn': {cause}", lambda: causal_conv(gdn, layer, q, weight=q))
    _refused(rf"Array 'gdn': {cause}", lambda: gated_delta_net(gdn, layer, q, k, v, q, q, q, q))
    _refused(rf"Array 'gdn': {cause}", lambda: gdn.write(layer, conv=q))
    within = _within_handle()
    _begin(within)
    _refused(rf"Array 'kv': {cause}", lambda: within.add(layer, k=k, v=v))
    _refused(rf"Array 'kv': {cause}", lambda: within.read(layer, q))


def test_every_call_reads_the_steps_label():
    q, k, v = _tensors()
    gdn = _value_handle(labels={"main", "cfg"})
    _begin(gdn, segments=[Segment(1, "cfg", TOKENS)])
    causal_conv(gdn, 1, torch.randn(TOKENS, 3 * HEADS * DIM), weight=torch.ones(3 * HEADS * DIM, 4))
    gated_delta_net(gdn, 1, q, k, v, q, q, q, q)
    assert gdn._runners[GatedDeltaNet].labels == ["cfg", "cfg"]
    ragged = _StubRagged()
    array = _array(max_len=0, labels={"cfg"}, reads={"vision": Read(mask=Block(), op=Attend(q_heads=HEADS))})
    within = build_handle(array, {"vision": ragged}, _resolve([array], StateSetup()))
    _begin(within, segments=[Segment(1, "cfg", TOKENS)])
    within.add(0, k=k, v=v)
    within.read(0, q)
    assert ragged.runs == ["cfg"]


# Where the graph breaks


def _compiling_at_each_kernel(h_calls, record) -> list[bool]:
    """What each kernel saw of `is_compiling` when a compiled caller made ``h_calls``, which a traced call sees as True
    and a call behind a break as False."""
    torch._dynamo.reset()
    seen = []
    record(lambda: seen.append(torch.compiler.is_compiling()))

    def caller(x):
        return h_calls(x * 2)

    torch._dynamo.optimize("eager", dynamic=False)(caller)(torch.randn(TOKENS, HEADS, DIM))
    return seen


@torch.no_grad()
def test_every_call_on_a_kept_array_runs_behind_a_graph_break():
    """A model writes no `torch.compiler.disable`, so a call that lost its break would trace into the model's frame."""
    kv = _kv_handle()
    _begin(kv)
    _, k, v = _tensors()

    def attend(x):
        kv.add(1, k=k, v=v)
        return kv.read(1, x)

    def record(note):
        write, run = kv._kv.write_kv, kv.first_read.run
        kv._kv.write_kv = lambda *args, **kwargs: (note(), write(*args, **kwargs))[1]
        kv.first_read.run = lambda *args, **kwargs: (note(), run(*args, **kwargs))[1]

    assert _compiling_at_each_kernel(attend, record) == [False, False]


@torch.no_grad()
def test_every_update_runs_behind_a_graph_break():
    h = _value_handle()
    _begin(h)
    width = 3 * HEADS * DIM
    _, k, v = _tensors()

    def updates(x):
        causal_conv(h, 1, torch.zeros(TOKENS, width), weight=torch.ones(width, 4))
        h.write(1, conv=torch.ones(1, width, 3))
        return gated_delta_net(h, 5, x, k, v, x, x, x, x)

    def record(note):
        linear = h._runners[GatedDeltaNet]
        conv, delta, scatter = linear.run_conv, linear.run, h._pool.scatter_
        linear.run_conv = lambda *args, **kwargs: (note(), conv(*args, **kwargs))[1]
        linear.run = lambda *args, **kwargs: (note(), delta(*args, **kwargs))[1]
        h._pool.scatter_ = lambda *args, **kwargs: (note(), scatter(*args, **kwargs))[1]

    assert _compiling_at_each_kernel(updates, record) == [False, False, False]


@torch.no_grad()
def test_a_sample_runs_behind_a_graph_break():
    h = _sampler_handle()
    _begin(h)
    resource = SimpleNamespace(sample=None)

    def record(note):
        resource.sample = lambda rows, logits: (note(), logits.argmax(-1))[1]
        h.resource = resource

    assert _compiling_at_each_kernel(lambda x: sample(h, x), record) == [False]


@torch.no_grad()
def test_a_within_step_handle_adds_no_break_of_its_own():
    torch._dynamo.reset()
    h = _within_handle()
    _begin(h)
    _, k, v = _tensors()
    graphs = []

    def backend(graph_module, inputs):
        graphs.append(graph_module)
        return graph_module.forward

    block = torch._dynamo.optimize(backend, dynamic=True)(_Block(0, h))
    block(torch.randn(TOKENS, HEADS, DIM))
    assert len(graphs) == 1, "a break in the add or the read would split a block compiled alone"


def test_a_step_that_keeps_no_rows_sample_may_draw_nothing():
    """An eager prefill short of its last chunk has no token to keep, and sampling anyway would change its kernels."""
    h = _sampler_handle()
    step = _step(h, sampler=SampleStep(kept_rows=frozenset()))
    h.begin_step(step)
    h.check_step(step)


def test_a_step_that_keeps_a_rows_sample_still_needs_its_draw():
    h = _sampler_handle()
    step = _step(h, sampler=SampleStep(kept_rows=frozenset({1})))
    h.begin_step(step)
    with pytest.raises(ValueError, match="sampled 0 times, and draws is 1"):
        h.check_step(step)


# A plain Value, over a real pool: a fp32 matrix `x`, a 0-d int64 count `n`, row 1 fresh and row 2 written
def _plain_value() -> tuple[ArrayHandle, RecurrentStatePool]:
    entry = Entry({"x": TensorType((2, 3), dtype=torch.float32), "n": TensorType((), dtype=torch.int64)})
    array = Value("state", nodes={"LLM"}, layers={0}, entry=entry)
    (spec,) = build_specs([array], kernel_settings={"state": {"max_slots": 4}})
    pool = RecurrentStatePool(torch.device("cpu"), spec.config)
    for rid in (1, 2):
        pool.ingest_request(rid)
    return build_handle(array, {"state": pool}, _resolve([array], StateSetup())), pool


def _plan(pool, segments, capture=False):
    plan = RecurrentStep(segments=tuple(segments))
    rows = [segment.request_id for segment in segments]
    ctx = StepContext(request_ids=rows, graph_walk="decode", slot=0, capture=capture)
    assert pool.admit(plan, ctx).ok, "the pool holds a slot for every row"
    pool.plan(plan, ctx)
    return plan, ctx


def _value_step(h, pool, segments) -> tuple[SubmoduleStep, RecurrentStep, StepContext]:
    plan, ctx = _plan(pool, segments)
    step = _begin(h, segments=list(segments), ctx=ctx)
    return step, plan, ctx


def _commit_written(h, pool, rid=2, x=4.0, n=9) -> None:
    """A kept step that leaves row ``rid`` written."""
    step, plan, ctx = _value_step(h, pool, [Segment(rid, "main", 1)])
    h.write(0, x=torch.full((1, 2, 3), x), n=torch.tensor([n]))
    h.check_step(step)
    pool.commit(plan, ctx)
    h.end_step(step)


def test_a_values_read_and_write_are_the_pools_gather_and_scatter():
    h, pool = _plain_value()
    _commit_written(h, pool)
    step, _, _ = _value_step(h, pool, [Segment(2, "main", 1)])
    reached = h.read(0)
    assert torch.equal(reached.fields["x"], pool.gather("x")), "a read returns what the pool holds"
    assert reached.fields["n"].tolist() == [9], "a 0-d field reads one scalar per row"
    assert reached.fields["x"].dtype is torch.float32 and reached.fields["n"].dtype is torch.int64
    h.end_step(step)


def test_row_offsets_count_one_entry_per_row():
    h, pool = _plain_value()
    step, _, _ = _value_step(h, pool, [Segment(1, "main", 1), Segment(2, "main", 1)])
    offsets = h.read(0).row_offsets
    assert offsets.tolist() == [0, 1, 2] and offsets.dtype is torch.int32, "row r holds its one entry at index r"
    h.end_step(step)


def test_fresh_and_span_zero_rows_read_start_per_field_and_zeros_for_the_rest():
    h, pool = _plain_value()
    h.set_start({"x": torch.full((2, 3), 7.0)})
    _commit_written(h, pool)
    step, _, _ = _value_step(h, pool, [Segment(1, "main", 1), Segment(2, "main", 0)])
    reached = h.read(0)
    assert reached.fields["x"].equal(torch.full((2, 2, 3), 7.0)), "row 2 holds state, and span 0 still reads the start"
    assert reached.fields["n"].tolist() == [0, 0], "a field start doesn't name reads zeros"
    h.end_step(step)


def test_a_written_row_reads_its_entry_and_not_start():
    h, pool = _plain_value()
    start = {"x": torch.full((2, 3), 7.0)}
    h.set_start(start)
    _commit_written(h, pool)
    step, _, _ = _value_step(h, pool, [Segment(1, "main", 1), Segment(2, "main", 1)])
    x = h.read(0).fields["x"]
    assert x[0].equal(start["x"]) and x[1].equal(torch.full((2, 3), 4.0)), "a written row kept its entry"
    h.end_step(step)


def test_writing_what_a_read_returned_changes_no_state():
    h, pool = _plain_value()
    _commit_written(h, pool)
    step, _, _ = _value_step(h, pool, [Segment(2, "main", 1)])
    reached = h.read(0)
    reached.fields["x"].add_(100.0)
    reached.fields["n"].add_(100)
    assert h.read(0).fields["n"].tolist() == [9], "the read's tensors are the caller's"
    h.end_step(step)


def test_a_write_is_visible_to_the_next_steps_read():
    h, pool = _plain_value()
    _commit_written(h, pool)
    _commit_written(h, pool, x=5.0, n=10)
    step, _, _ = _value_step(h, pool, [Segment(2, "main", 1)])
    assert h.read(0).fields["n"].tolist() == [10], "a committed step's write is the entry the next step reads"
    h.end_step(step)


def _gdn_over_a_pool(array: Array) -> tuple[RecurrentStatePool, ArrayHandle]:
    specs = {spec.resource_key: spec for spec in build_specs([_array(), array])}
    info = EngineResourceInfo(device=torch.device("cpu"), compute_dtype=torch.float32)
    pool = RecurrentStatePool(torch.device("cpu"), specs["gdn"].config, info=info)
    pool.ingest_request(1)
    return pool, build_handle(array, {"gdn": pool, "d": _StubLinear()}, _resolve([_array(), array], StateSetup()))


def test_a_gated_delta_nets_state_reads_declared_and_stores_k_last():
    entry = Entry({
        "state": TensorType((HEADS, DIM, DIM + 1), dtype=torch.bfloat16, shard=0),
        "conv": TensorType((3 * HEADS * DIM, 3), dtype=None, shard=0),
    })
    array = Value("gdn", nodes={"LLM"}, layers={0}, entry=entry, updates={"d": GatedDeltaNet()})
    pool, h = _gdn_over_a_pool(array)
    step, _, _ = _value_step(h, pool, [Segment(1, "main", 1)])
    state = torch.ones(1, HEADS, DIM, DIM + 1, dtype=torch.bfloat16)
    h.write(0, state=state)
    assert pool.block("state", 0).shape[1:] == (HEADS, DIM + 1, DIM), "the stored layout is K-last"
    h._written.clear()
    assert h.read(0).fields["state"].shape == (1, HEADS, DIM, DIM + 1), "a read returns the declared layout"
    assert h.read(0).fields["state"].dtype is torch.bfloat16, "a read returns the declared dtype"
    h.end_step(step)


def test_a_second_write_of_a_field_is_refused():
    h, pool = _plain_value()
    step, _, _ = _value_step(h, pool, [Segment(1, "main", 1)])
    h.write(0, x=torch.ones(1, 2, 3))
    _refused(r"Array 'state': a second write of field 'x' on layer 0", lambda: h.write(0, x=torch.ones(1, 2, 3)))
    h.end_step(step)


def test_a_value_field_written_with_no_row_axis_is_refused_by_name():
    h, pool = _plain_value()
    step, _, _ = _value_step(h, pool, [Segment(1, "main", 1)])
    _refused(r"Array 'state': field 'x' written with no row axis", lambda: h.write(0, x=torch.tensor(1.0)))
    h.end_step(step)


def test_a_read_after_a_write_of_the_layer_is_refused():
    h, pool = _plain_value()
    step, _, _ = _value_step(h, pool, [Segment(1, "main", 1)])
    h.write(0, x=torch.ones(1, 2, 3))
    _refused(r"Array 'state': a read of layer 0 after its write or update", lambda: h.read(0))
    h.end_step(step)


def test_a_read_after_an_update_of_the_layer_is_refused():
    entry = Entry({
        "state": TensorType((HEADS, DIM, DIM + 1), dtype=torch.float32, shard=0),
        "conv": TensorType((3 * HEADS * DIM, 3), dtype=None, shard=0),
    })
    array = Value("gdn", nodes={"LLM"}, layers={0}, entry=entry, updates={"c": CausalConv(), "d": GatedDeltaNet()})
    pool, h = _gdn_over_a_pool(array)
    step, _, _ = _value_step(h, pool, [Segment(1, "main", 1)])
    causal_conv(h, 0, torch.randn(1, 3 * HEADS * DIM), weight=torch.ones(3 * HEADS * DIM, 4))
    _refused(r"Array 'gdn': a read of layer 0 after its write or update", lambda: h.read(0))
    h.end_step(step)


@pytest.mark.parametrize("call, cause", [
    (lambda h: h.read(0, torch.ones(1)), r"a Value's read takes no q and no keyword, and got \['q'\]"),
    (lambda h: h.read(0, bias=1), r"a Value's read takes no q and no keyword, and got \['bias'\]"),
    (lambda h: h.read(1), r"read on layer 1, which the array doesn't declare"),
    (lambda h: h.write(0, y=torch.ones(1)), r"no field 'y' on layer 0"),
    (lambda h: h.write(0, x=torch.ones(1, 2, 4)), r"write of field 'x' on layer 0 is \(2, 4\)"),
    (lambda h: h.write(0, n=torch.ones(1).long().float()), r"write of field 'n' on layer 0 is \(\) of torch.float32"),
], ids=["q", "a mask keyword", "an undeclared layer", "an undeclared write", "a write's shape", "a write's dtype"])
def test_a_values_calls_refuse_what_the_field_cant_hold(call, cause):
    h, pool = _plain_value()
    step, _, _ = _value_step(h, pool, [Segment(1, "main", 1)])
    _refused(rf"Array 'state': {cause}", lambda: call(h))
    h.end_step(step)


def test_a_read_outside_a_step_is_refused():
    h, _ = _plain_value()
    _refused(r"Array 'state': read in a step that doesn't list the array", lambda: h.read(0))


def test_a_read_on_a_value_with_only_host_fields_is_refused():
    array = Value("host", nodes={"LLM"}, layers={0}, entry=Entry({}, host={"n": int}))
    setup = StateSetup(host_fields=HostFields())
    h = build_handle(array, {}, _resolve([array], setup), setup)
    _refused(r"Array 'host': no layout yet: read on a HostValueHandle", lambda: h.read(0))


def test_a_write_on_a_value_with_only_host_fields_is_refused():
    array = Value("host", nodes={"LLM"}, layers={0}, entry=Entry({}, host={"n": int}))
    setup = StateSetup(host_fields=HostFields())
    h = build_handle(array, {}, _resolve([array], setup), setup)
    _refused(r"Array 'host': no layout yet: write on a HostValueHandle", lambda: h.write(0, n=torch.ones(1)))


def test_set_start_on_an_array_that_isnt_a_value_is_refused():
    _refused(r"Array 'kv': no layout yet: set_start on a PagedArrayHandle",
             lambda: _kv_handle().set_start({"k": torch.ones(1)}))


def test_set_start_after_the_first_step_is_refused():
    """A captured read keeps the start tensors it read, so a start set later would differ from that read's replay."""
    h, pool = _plain_value()
    step, _, _ = _value_step(h, pool, [Segment(1, "main", 1)])
    h.end_step(step)
    _refused(r"Array 'state': set_start after the handle's first step", lambda: h.set_start({"x": torch.zeros(2, 3)}))


@pytest.mark.parametrize("start, cause", [
    ({"y": torch.ones(1)}, r"start names fields \['y'\], of \['n', 'x'\]"),
    ({"x": torch.ones(2, 4)}, r"start of field 'x' on layer 0 is \(2, 4\)"),
    ({"x": torch.ones(2, 3).double()}, r"start of field 'x' on layer 0 is .*float64"),
], ids=["an undeclared field", "a shape", "a dtype"])
def test_set_start_refuses_what_the_field_cant_hold(start, cause):
    h, _ = _plain_value()
    _refused(rf"Array 'state': {cause}", lambda: h.set_start(start))


def test_a_pool_with_a_start_declines_resident_planning():
    """A resident step reads each row's slot, which holds zeros until the row's first write, so a row with nothing
    written would read zeros where it asked for its start."""
    h, pool = _plain_value()
    h.set_start({"x": torch.full((2, 3), 7.0)})
    planner, why = build_planner("LLM", ("decode",), {"state": pool}, {}, torch.device("cpu"), 4)
    assert planner is None and "start" in why, "the node would run resident steps that read zeros for the start"


def test_a_second_handle_on_the_pool_can_not_change_its_start():
    """A pool's rows all read one start, so a second handle can't change what the first one's rows read."""
    h, pool = _plain_value()
    h.set_start({"x": torch.full((2, 3), 7.0)})
    other = build_handle(h.array, {"state": pool}, _resolve([h.array], StateSetup()))
    other.set_start({"x": torch.full((2, 3), 7.0)})
    _refused(r"a start that differs from the one it holds", lambda: other.set_start({"x": torch.full((2, 3), 8.0)}))


def test_keep_false_on_a_plain_value_is_refused():
    h, pool = _plain_value()
    _, ctx = _plan(pool, [Segment(1, "main", 1)])
    _refused(r"Array 'state': keep=False on a Value with tensor fields",
             lambda: _begin(h, state=ArrayStep(keep=False), ctx=ctx))


def test_a_kept_step_that_leaves_a_field_unwritten_is_refused_naming_it():
    h, pool = _plain_value()
    step, _, _ = _value_step(h, pool, [Segment(1, "main", 1)])
    h.write(0, x=torch.ones(1, 2, 3))
    _refused(r"Array 'state': layer 0's fields \['n'\] are unwritten", lambda: h.check_step(step))
    h.end_step(step)


def test_a_step_over_a_fresh_row_and_a_written_row_counts_only_its_own_write():
    """A row counts as written by the step's own write or by a region whose own step lists it. A fresh row that
    neither wrote would commit as written, and read zeros next rather than its start."""
    h, pool = _plain_value()
    _commit_written(h, pool)
    step, _, _ = _value_step(h, pool, [Segment(1, "main", 1), Segment(2, "main", 1)])
    slot = pool.addressing("main").host_slot_indices[1]
    pool.block("x", 0)[slot] = 5.0
    pool.block("n", 0)[slot] = 10
    _refused(r"Array 'state': layer 0's fields \['n', 'x'\] are unwritten in a kept step for rows \[1, 2\]",
             lambda: h.check_step(step))
    with pytest.raises(ValueError, match="1 rows for a step that declared 2"):
        h.write(0, x=torch.ones(1, 2, 3))
    h.end_step(step)


def _gdn_entry() -> Entry:
    return Entry({
        "state": TensorType((HEADS, DIM, DIM), dtype=torch.float32, shard=0),
        "conv": TensorType((3 * HEADS * DIM, 3), dtype=None, shard=0),
    })


@pytest.mark.parametrize("updates, unwritten", [
    ({"c": CausalConv(), "d": GatedDeltaNet()}, None),
    ({"d": GatedDeltaNet()}, r"\['conv'\]"),
], ids=["both updates", "no causal conv"])
def test_a_kept_step_writes_exactly_the_fields_no_update_op_writes(updates, unwritten):
    """The fields a step writes itself are the entry's minus those its update ops write, whatever kind of Value it
    is. A GatedDeltaNet and its CausalConv write state and conv in place. A GatedDeltaNet alone leaves conv to the
    step, which would otherwise keep zeros."""
    pool, h = _gdn_over_a_pool(Value("gdn", nodes={"LLM"}, layers={0}, entry=_gdn_entry(), updates=updates))
    step, _, _ = _value_step(h, pool, [Segment(1, "main", 1)])
    if unwritten is None:
        h.check_step(step)
    else:
        _refused(rf"Array 'gdn': layer 0's fields {unwritten} are unwritten in a kept step for rows \[1\], and no "
                 "update op writes them", lambda: h.check_step(step))
    h.end_step(step)


def test_nothing_but_gdn_turns_the_state_k_last(monkeypatch):
    """GDN holds the K-last layout and both of its conversions. With them as the identity, a written state lands in
    the pool as declared and reads back unchanged, so nothing else transposes it."""
    monkeypatch.setattr(GDN, "stored", lambda self, value: value)
    monkeypatch.setattr(GDN, "from_stored", lambda self, stored: stored)
    updates = {"c": CausalConv(), "d": GatedDeltaNet()}
    pool, h = _gdn_over_a_pool(Value("gdn", nodes={"LLM"}, layers={0}, entry=_gdn_entry(), updates=updates))
    state = torch.randn(1, HEADS, DIM, DIM)
    step, plan, ctx = _value_step(h, pool, [Segment(1, "main", 1)])
    h.write(0, state=state)
    slot = pool.addressing("main").host_slot_indices[0]
    assert torch.equal(pool.block("state", 0)[slot], state[0]), "the write transposed the state outside GDN"
    pool.commit(plan, ctx)
    h.end_step(step)
    step, _, _ = _value_step(h, pool, [Segment(1, "main", 1)])
    assert torch.equal(h.read(0).fields["state"], state), "the read transposed the state outside GDN"
    h.end_step(step)


def test_a_value_read_that_never_asks_for_row_offsets_builds_none(monkeypatch):
    """No model reads a Value's row offsets, so building them would cost every eager read a launch and every captured
    read a recorded kernel."""
    h, pool = _plain_value()
    step, _, _ = _value_step(h, pool, [Segment(1, "main", 1), Segment(2, "main", 1)])
    with monkeypatch.context() as patched:
        patched.setattr(torch, "arange", Mock(side_effect=AssertionError("the read built row_offsets")))
        reached = h.read(0)
    assert reached.row_offsets.tolist() == [0, 1, 2], "asked for, they still count one entry per row"
    h.end_step(step)


def test_a_step_with_every_row_at_span_zero_needs_no_write():
    h, pool = _plain_value()
    step, _, _ = _value_step(h, pool, [Segment(1, "main", 0)])
    h.check_step(step)
    h.end_step(step)


def test_a_replay_skips_the_write_check():
    h, _ = _plain_value()
    step = _begin(h, segments=[Segment(1, "main", 1)], ctx=_ctx(leased=True))
    h.check_step(step)
    h.end_step(step)


class _StubDrawing:
    """Answers `fused_draw_args` and counts the offsets' advance, as a leased graph sampler does."""

    def __init__(self, args="args"):
        self.args = args
        self.advanced = []

    def fused_draw_args(self):
        return self.args

    def advance_offsets(self, n):
        self.advanced.append(n)

    def sample(self, rows, logits):
        self.advanced.append("sample")
        return logits


def _drawing(resource=None, vocab_size=2048, draws=15) -> SamplerHandle:
    sampler = Sampler("draws", nodes={"LLM"}, vocab_size=vocab_size, draws=draws)
    return SamplerHandle(sampler, resource or _StubDrawing())


def test_fused_draw_args_hands_out_the_samplers_answer():
    s = _drawing()
    _begin(s)
    assert fused_draw_args(s) == "args"


def test_no_arguments_from_the_sampler_means_the_model_samples():
    s = _drawing(_StubDrawing(args=None))
    _begin(s)
    assert fused_draw_args(s) is None, "an eager step or a penalty draws through `sample`"


@pytest.mark.parametrize("vocab_size, fused", [(2048, True), (2049, False), (3072, False), (4096, False)])
def test_fused_draws_stop_where_fused_sample_leaves_the_layout_draw_row_assumes(vocab_size, fused, monkeypatch):
    launched = {}
    monkeypatch.setattr(sampler_utils, "_fused_sample_kernel", {(1,): lambda *args, **kw: launched.update(kw)})
    logits = torch.zeros(1, vocab_size)
    no_draw = (torch.zeros(1), torch.zeros(1, dtype=torch.int32), torch.ones(1), torch.zeros(1, dtype=torch.int64),
               torch.zeros(1, dtype=torch.int64))
    sampler_utils.fused_sample(logits, *no_draw)
    s = _drawing(vocab_size=vocab_size)
    _begin(s)
    assert (fused_draw_args(s) is not None) == fused
    assert (launched["num_warps"] == sampler_utils.FUSED_DRAW_WARPS) == fused, \
        "draw_row's layout takes FUSED_DRAW_WARPS warps, so the cap has to follow the launch"


def test_a_vocabulary_above_the_cap_draws_through_sample():
    s = _drawing(vocab_size=2049, draws=1)
    _begin(s)
    assert fused_draw_args(s) is None
    _refused(r"Sampler 'draws': drew, and no fused_draw_args this step returned arguments", lambda: drew(s, 1))
    sample(s, torch.zeros(1, 2049))
    s.check_step(_step(s))


def test_drew_advances_the_offsets_after_the_launch_and_counts_toward_draws():
    s = _drawing()
    step = _begin(s)
    assert fused_draw_args(s) == "args"
    assert s.resource.advanced == [], "handing out arguments must not move the offsets the kernel is about to read"
    drew(s, 15)
    assert s.resource.advanced == [15], "the advance is one per draw, what 15 sample calls would move"
    s.check_step(step)


def test_sample_and_drew_mix_in_one_step_in_order():
    s = _drawing()
    step = _begin(s)
    fused_draw_args(s)
    drew(s, 14)
    sample(s, torch.zeros(1, 2048))
    assert s.resource.advanced == [14, "sample"]
    s.check_step(step)


def test_a_forgotten_drew_fails_the_step():
    s = _drawing()
    step = _begin(s)
    fused_draw_args(s)
    _refused(r"Sampler 'draws': a step listing it counted 0 draws by sample and drew, and draws is 15",
             lambda: s.check_step(step))


@pytest.mark.parametrize("n", [0, -1, 16, 1.0, True])
def test_drew_refuses_a_count_outside_the_steps_draws(n):
    s = _drawing()
    _begin(s)
    fused_draw_args(s)
    _refused(rf"Sampler 'draws': drew\({n!r}\) after 0 draws, and draws is 15", lambda: drew(s, n))


def test_drew_refuses_past_the_steps_draws_after_a_sample():
    s = _drawing()
    _begin(s)
    fused_draw_args(s)
    sample(s, torch.zeros(1, 2048))
    _refused(r"Sampler 'draws': drew\(15\) after 1 draws", lambda: drew(s, 15))


def test_drew_with_no_arguments_handed_out_is_refused():
    s = _drawing()
    _begin(s)
    _refused(r"Sampler 'draws': drew, and no fused_draw_args", lambda: drew(s, 1))


def test_arguments_from_one_step_dont_carry_to_the_next():
    s = _drawing()
    step = _begin(s)
    fused_draw_args(s)
    s.end_step(step)
    _begin(s)
    _refused(r"Sampler 'draws': drew, and no fused_draw_args", lambda: drew(s, 1))


def test_fused_draw_args_in_a_step_that_doesnt_list_the_sampler_is_refused():
    _refused(r"Sampler 'draws': fused_draw_args in a step that doesn't list the sampler",
             lambda: fused_draw_args(_drawing()))


def test_the_sampler_imports_nothing_from_the_state_contract():
    """A resource's launch settings and types live in the resource, and the contract imports them, never the other
    way round."""
    script = (
        "import sys, mstar.engine.resources.sampler.resource; "
        "sys.exit(any(name.startswith('mstar.engine.state') for name in sys.modules))"
    )
    imported = subprocess.run([sys.executable, "-c", script], check=False).returncode
    assert imported == 0, "the sampler imports the contract"


def test_importing_the_contract_leaves_gluon_unimported():
    script = "import sys, mstar.engine.state; sys.exit('triton.experimental.gluon' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", script], check=False).returncode == 0, "the contract imported Gluon"


def test_the_contract_exports_the_fused_draw_outside_its_surface():
    from mstar.engine.resources.sampler import fused_draw
    from mstar.engine.state import draw_row, draw_row_layout

    assert draw_row is fused_draw.draw_row and draw_row_layout is fused_draw.layout
    names = {"FusedDrawArgs", "fused_draw_args", "drew", "draw_row", "draw_row_layout"}
    assert names.isdisjoint(state.__all__), "the fused draw can change until a second model draws in place"


# An unbounded array: a bounded KV keeps each row's newest entries, and its attention stores the step's keys.

BOUNDED_DIM, WINDOW = 16, 4


def _unbounded(**overrides) -> Array:
    return Array("enc_kv", **{
        "nodes": {"LLM"}, "layers": {3, 6}, "entry": KVEntry(heads=HEADS, head_dim=BOUNDED_DIM), "max_len": None,
        "reads": {"enc": Read(mask=Window(WINDOW), op=Attend(q_heads=HEADS), packed=False)}, **overrides,
    })


def _bounded(array=None, dtype=torch.float32, device="cpu") -> tuple[ArrayHandle, BoundedKVManager]:
    array = array or _unbounded()
    (spec,) = build_specs([array])
    kv = BoundedKVManager(spec.config, torch.device(device), dtype)
    return build_handle(array, {array.name: kv}, _resolve([array], StateSetup())), kv


def _bounded_step(h, kv, spans=(2,), **declared) -> SubmoduleStep:
    """A step that lists rows 1, 2, ... at ``spans``, expanded, admitted, planned and begun as the engine runs it."""
    segments = [Segment(rid, "main", span) for rid, span in enumerate(spans, start=1)]
    step = state_steps(_step(h, segments=segments, ctx=_ctx(rows=tuple(range(1, len(spans) + 1))), **declared),
                       {h.name: h})
    assert kv.admit(step.steps[h.name], step.ctx).ok
    kv.plan(step.steps[h.name], step.ctx)
    h.begin_step(step)
    return step


def _frames(rows=1, t=2, dtype=torch.float32):
    q, k, v = (torch.randn(rows, t, HEADS, BOUNDED_DIM, dtype=dtype) for _ in range(3))
    return q, k, v, torch.randn(rows, HEADS, t, WINDOW, dtype=dtype)


def test_a_bounded_read_equals_the_manager_s_own_attend():
    """Layer 6 is the pool's layer 1, so the read passes the pool's index, not the model's."""
    h, kv = _bounded()
    other, direct = _bounded()
    _bounded_step(h, kv)
    _bounded_step(other, direct)
    q, k, v, bias = _frames()
    h.add(6, k=k, v=v)
    out = h.read(6, q, distance_bias=bias)
    expected = direct.attend(1, q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), rel_bias=bias)
    assert out.shape == (1, 2, HEADS, BOUNDED_DIM), "a read returns (rows, T, heads, head_dim)"
    assert torch.equal(out, expected), "the binding converts only the input layout"
    assert torch.equal(kv.layer(1), direct.layer(1)) and not kv.layer(0).any(), "the read stored layer 6's keys"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the bounded kernels need a GPU")
def test_a_bounded_read_on_the_device_equals_the_torch_path():
    """The read's conversions reach the Triton kernels as they reach the torch path, over two steps of three frames
    whose second reads what the window keeps of the first."""
    torch.manual_seed(0)
    arms = [_bounded(), _bounded(device="cuda")]
    for _ in range(2):
        q, k, v, bias = _frames(t=3)
        outs = []
        for (h, kv), device in zip(arms, ("cpu", "cuda"), strict=True):
            step = _bounded_step(h, kv, spans=(3,))
            for layer in sorted(h.array.layers):
                h.add(layer, k=k.to(device), v=v.to(device))
                outs.append(h.read(layer, q.to(device), distance_bias=bias.to(device)).cpu())
            h.check_step(step)
            kv.commit(step.steps[h.name], step.ctx)
            h.end_step(step)
        for host, dev in zip(outs[:2], outs[2:], strict=True):
            torch.testing.assert_close(dev, host, atol=1e-4, rtol=1e-4)


def test_a_bounded_read_casts_q_to_the_kv_dtype():
    """Under bf16 autocast a parameter added to q leaves it fp32, and the kernel takes one dtype."""
    h, kv = _bounded(dtype=torch.bfloat16)
    _bounded_step(h, kv)
    q, k, v, _ = _frames(dtype=torch.bfloat16)
    h.add(3, k=k, v=v)
    assert h.read(3, q.float()).dtype is torch.bfloat16, "q reaches the kernel in k's dtype"


def test_position_on_a_bounded_array_is_its_committed_count():
    h, kv = _bounded(_unbounded(positions=Positions()))
    step = _bounded_step(h, kv, spans=(3,))
    assert position(h, 1, "main") == 0
    q, k, v, _ = _frames(t=3)
    for layer in (3, 6):
        h.add(layer, k=k, v=v)
        h.read(layer, q)
    h.check_step(step)
    kv.commit(step.steps[h.name], step.ctx)
    h.end_step(step)
    assert position(h, 1, "main") == 3 == kv.written(1), "one record of a row's position: the manager's count"
    assert state_steps(_step(h, segments=[Segment(1, "main", 1)]), {h.name: h}).steps[h.name].positions[1].written == 3


def test_a_region_s_commit_inside_a_step_leaves_the_count_advanced_once():
    """Both steps declare the count they were built at, and a commit sets the count from it."""
    h, kv = _bounded()
    outer = _bounded_step(h, kv, spans=(1,))
    region = state_steps(_step(h, segments=[Segment(1, "main", 1)]), {h.name: h})
    assert region.steps[h.name].positions[1].written == 0, "the region's step is built before either commit"
    kv.commit(region.steps[h.name], region.ctx)
    kv.commit(outer.steps[h.name], outer.ctx)
    assert kv.written(1) == 1, "two commits of one frame advance the count by one"


def test_a_bounded_array_answers_position_only_where_declared():
    h, _ = _bounded()
    _refused(r"Array 'enc_kv': the array declares no positions", lambda: position(h, 1, "main"))


def test_a_bounded_array_refuses_position_ids_and_rope():
    h, kv = _bounded(_unbounded(positions=Positions()))
    _bounded_step(h, kv)
    q, k, _, _ = _frames()
    _refused(r"no layout yet: positions\(\), and its positions are a count with no ids", lambda: positions(h))
    _refused(r"no layout yet: rope\(\), and its positions declare no Rope", lambda: rope(h, q, k))


def test_a_bounded_step_sets_no_advance_or_position_ids():
    h, kv = _bounded(_unbounded(positions=Positions()))
    for field in ({"advance": (1,)}, {"position_ids": torch.arange(2)}):
        with pytest.raises(ValueError, match=r"Array 'enc_kv': no layout yet: a step sets advance or position_ids"):
            state_steps(_step(h, enc_kv=ArrayStep(**field)), {h.name: h})


@pytest.mark.parametrize("declared, refusal", [
    (ArrayStep(keep=False), "no layout yet: keep=False on an unbounded array"),
    (ArrayStep(forks=(Fork(src="main", dst="main", at="start"),)), "no layout yet: a fork of an unbounded array"),
    (ArrayStep(placeholders=frozenset({(1, "main")})), "a step sets placeholders, and the array has no paged entries"),
    (ArrayStep(eager_add=True), "a step sets eager_add, and this array's calls run only in the forward"),
], ids=["keep=False", "fork", "placeholders", "eager_add"])
def test_a_bounded_step_keeps_its_adds_and_forks_nothing(declared, refusal):
    h, _ = _bounded()
    _refused(rf"Array 'enc_kv': {refusal}", lambda: _begin(h, enc_kv=declared))


def test_a_bounded_add_is_kept_since_its_read_stores_it():
    h, kv = _bounded()
    _bounded_step(h, kv)
    _, k, v, _ = _frames()
    _refused(r"Array 'enc_kv': no layout yet: keep=False on layer 3 of an unbounded array",
             lambda: h.add(3, keep=False, k=k, v=v))


def test_a_bounded_add_while_another_layer_s_add_waits_is_refused():
    """The kernel stores an add at its read, so a second layer's add would leave the first one's keys unstored."""
    h, kv = _bounded()
    _bounded_step(h, kv)
    _, k, v, _ = _frames()
    h.add(3, k=k, v=v)
    _refused(r"Array 'enc_kv': an add on layer 6 while layer 3's add waits for its read", lambda: h.add(6, k=k, v=v))


def test_a_bounded_add_left_unread_is_refused():
    """The kernel stores an add as it attends, so an add with no read would leave a committed entry unwritten."""
    h, kv = _bounded()
    step = _bounded_step(h, kv)
    q, k, v, _ = _frames()
    h.add(3, k=k, v=v)
    h.read(3, q)
    h.add(6, k=k, v=v)
    _refused(r"Array 'enc_kv': the step ends with layer 6's add unread", lambda: h.check_step(step))


def test_a_bounded_read_takes_only_its_window_s_keyword():
    h, kv = _bounded()
    _bounded_step(h, kv)
    q, k, v, _ = _frames()
    h.add(3, k=k, v=v)
    _refused(r"Array 'enc_kv': no layout yet: a read with no op", lambda: h.read(3))
    _refused(r"Array 'enc_kv': no layout yet: mask arguments \['scale'\], which no mask defines",
             lambda: h.read(3, q, scale=1.0))


def test_a_bounded_add_and_read_take_two_calls():
    """The encoder adds and reads in two calls, and the bounded handle runs no read in one break with its add."""
    h, kv = _bounded()
    _bounded_step(h, kv)
    q, k, v, _ = _frames()
    _refused(r"Array 'enc_kv': no layout yet: add_read on a BoundedHandle", lambda: add_read(h, 3, q, k=k, v=v))


@pytest.mark.parametrize("handle, where", [(_kv_handle, "on a paged read"), (_within_handle, "within a step")],
                         ids=["paged", "within a step"])
def test_distance_bias_has_no_layout_on_paged_or_within_step_reads(handle, where):
    h = handle()
    _begin(h)
    q, k, v = _tensors()
    h.add(0, k=k, v=v)
    _refused(rf"no layout yet: distance_bias {where}", lambda: h.read(0, q, distance_bias=q))


# A region: a piecewise graph replayed inside the open step, whose own step commits the rows it lists.


def _region(h, rows) -> SubmoduleStep:
    """A region's step over ``rows`` at span 1, replayed and committed inside ``h``'s open step."""
    region = _step(h, segments=[Segment(rid, "main", 1) for rid in rows], ctx=_ctx(leased=True, rows=tuple(rows)))
    h.commit_step(region)
    return region


def test_a_row_only_a_region_wrote_passes_and_a_row_nobody_wrote_is_refused():
    h, pool = _plain_value()
    step, _, _ = _value_step(h, pool, [Segment(1, "main", 1), Segment(2, "main", 1)])
    _region(h, [1])
    _refused(r"Array 'state': layer 0's fields \['n', 'x'\] are unwritten in a kept step for rows \[2\], and no "
             "update op writes them", lambda: h.check_step(step))
    _region(h, [2])
    h.check_step(step)
    h.end_step(step)


def test_a_bounded_row_only_a_region_added_passes_and_a_row_nobody_added_is_refused():
    h, kv = _bounded()
    step = _bounded_step(h, kv, spans=(1, 1))
    _region(h, [2])
    _refused(r"Array 'enc_kv': a step that keeps lists rows \[1\] at span above 0, which neither its adds nor a "
             r"region's step added to; list those rows at span 0", lambda: h.check_step(step))
    _region(h, [1])
    h.check_step(step)


def test_a_region_s_rows_cover_only_the_step_it_ran_in():
    h, pool = _plain_value()
    first, _, _ = _value_step(h, pool, [Segment(1, "main", 1)])
    _region(h, [1])
    h.check_step(first)
    h.end_step(first)
    second, _, _ = _value_step(h, pool, [Segment(1, "main", 1)])
    _refused(r"Array 'state': layer 0's fields \['n', 'x'\] are unwritten in a kept step for rows \[1\]",
             lambda: h.check_step(second))


def test_a_step_s_own_replay_records_no_region_rows():
    """A whole-forward replay replays too, and its rows got their entries at capture, not from a region."""
    h = _kv_handle()
    step = _begin(h, ctx=_ctx(leased=True))
    h.commit_step(step)
    assert not h._region_rows, "the open step's own commit is no region's"
    h.end_step(step)
    eager = _begin(h)
    _refused(r"Array 'kv': a step that keeps lists rows at span above 0 and adds nothing, so the pages would keep "
             r"entries no add wrote; list those rows at span 0", lambda: h.check_step(eager))


def test_a_region_s_rows_reach_a_value_with_host_fields():
    """A region's step records its rows on a Value with host fields too, since that handle's commit reaches the
    base's."""
    entry = Entry({"x": TensorType((2, 3), dtype=torch.float32)}, host={"n": int})
    array = Value("state", nodes={"LLM"}, layers={0}, entry=entry)
    (spec,) = build_specs([array], kernel_settings={"state": {"max_slots": 4}})
    pool = RecurrentStatePool(torch.device("cpu"), spec.config)
    pool.ingest_request(1)
    setup = StateSetup(host_fields=HostFields())
    h = build_handle(array, {"state": pool}, _resolve([array], setup), setup)
    step, _, _ = _value_step(h, pool, [Segment(1, "main", 1)])
    _region(h, [1])
    h.check_step(step)
    h.end_step(step)


# An unbounded array whose rows begin from shared starts, read through a kept window.


def _started(**overrides) -> Array:
    return _unbounded(**{
        "reads": {"enc": Read(mask=Bidirectional(kept_window=True), op=Attend(q_heads=HEADS), packed=False)},
        "start_lengths": range(2, 5), "kept_windows": {"enc": KeptWindow(1, window=2, grows="sink")}, **overrides,
    })


def _start(n: int, dtype=torch.float32) -> dict[str, torch.Tensor]:
    return {field: torch.randn(2, n, HEADS, BOUNDED_DIM, dtype=dtype) for field in ("k", "v")}


def _with_starts(*lengths) -> tuple[ArrayHandle, BoundedKVManager, list[dict[str, torch.Tensor]]]:
    h, kv = _bounded(_started())
    starts = [_start(n) for n in lengths]
    h.set_starts(starts)
    return h, kv, starts


def test_each_row_reads_the_start_its_step_names():
    """Row 1 begins from the 3-entry start and row 2 from the 2-entry one. The read hands the manager both, laid out as
    the layer's source, and each row's position names its own."""
    h, kv, starts = _with_starts(2, 3)
    step = _bounded_step(h, kv, spans=(2, 2), enc_kv=ArrayStep(starts={1: 1, 2: 0}))
    assert step.steps[h.name].positions == {
        1: StreamPosition(source_len=3, written=0, source=1), 2: StreamPosition(source_len=2, written=0, source=0),
    }
    q, k, v, _ = _frames(rows=2)
    bias = torch.randn(2, HEADS, 2, 16)
    h.add(6, k=k, v=v)
    out = h.read(6, q, distance_bias=bias)
    direct = BoundedKVManager(kv.config, torch.device("cpu"), torch.float32)
    assert direct.admit(step.steps[h.name], step.ctx).ok
    direct.plan(step.steps[h.name], step.ctx)
    source = torch.zeros(2, 1, HEADS, 3, 2 * BOUNDED_DIM)
    for i, start in enumerate(starts):
        source[i, 0, :, :start["k"].shape[1]] = torch.cat([start["k"][1], start["v"][1]], dim=-1).transpose(0, 1)
    expected = direct.attend(1, q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), source, rel_bias=bias)
    assert torch.equal(out, expected), "each row attends its own start, then its step's entries"


def test_a_region_takes_a_rows_start_from_the_open_step():
    """The node's step names each row's start once, and a region's step inside it names none."""
    h, kv, _ = _with_starts(2, 3)
    _bounded_step(h, kv, spans=(2,), enc_kv=ArrayStep(starts={1: 1}))
    region = state_steps(_step(h, segments=[Segment(1, "main", 2)]), {h.name: h})
    assert region.steps[h.name].positions[1] == StreamPosition(source_len=3, written=0, source=1), (
        "the region would plan row 1 as padding, with no start"
    )


def test_set_starts_after_the_first_step_is_refused():
    h, kv, starts = _with_starts(2)
    _bounded_step(h, kv, enc_kv=ArrayStep(starts={1: 0}))
    _refused(r"Array 'enc_kv': set_starts after the handle's first step", lambda: h.set_starts(starts))


def test_a_start_of_a_length_outside_start_lengths_is_refused():
    h, _ = _bounded(_started())
    _refused(rf"Array 'enc_kv': start 0's k is \(2, 5, {HEADS}, {BOUNDED_DIM}\), and a start is \(layers 2, n, heads "
             rf"{HEADS}, head_dim {BOUNDED_DIM}\) with n in range\(2, 5\)", lambda: h.set_starts([_start(5)]))


def test_a_start_in_another_dtype_than_the_cache_is_refused():
    h, _ = _bounded(_started())
    _refused(r"Array 'enc_kv': start 0's k is torch.float16, and the bounded KV holds torch.float32",
             lambda: h.set_starts([_start(3, dtype=torch.float16)]))


def test_a_real_row_with_no_start_is_refused():
    """The bounded KV would plan it as padding, and it would attend none of its start."""
    h, _, _ = _with_starts(2)
    _refused(r"Array 'enc_kv': rows \[1\] begin from no start", lambda: _begin(h, segments=[Segment(1, "main", 2)]))


def test_a_capture_s_rows_begin_from_no_start():
    h, _, _ = _with_starts(2)
    step = state_steps(_step(h, segments=[Segment("dummy", "main", 2)], ctx=_ctx(capture=True, rows=("dummy",))),
                       {h.name: h})
    h.begin_step(step)
    assert step.steps[h.name].positions == {}, "a capture's rows are padding, which the bounded KV plans as such"


def test_a_start_past_those_set_is_refused():
    h, _, _ = _with_starts(2)
    _refused(r"Array 'enc_kv': row 1 begins from start 1, and set_starts gave 1", lambda: state_steps(
        _step(h, segments=[Segment(1, "main", 2)], enc_kv=ArrayStep(starts={1: 1})), {h.name: h},
    ))


def test_starts_on_an_array_with_no_start_lengths_are_refused():
    h, _ = _bounded()
    _refused(r"Array 'enc_kv': a step names starts, and the array declares no start_lengths",
             lambda: _begin(h, enc_kv=ArrayStep(starts={1: 0})))


def test_a_layout_that_sizes_an_unbounded_kept_window_is_refused():
    with pytest.raises(RuntimeError, match=r"state_layout\['enc_kv'\]\['main'\]\.kept_windows: an unbounded array"):
        kv_layouts([_started()], {"enc_kv": {"main": Layout(kept_windows={"enc": KeptWindow(1, window=2)})}}, {})


def test_a_row_at_span_0_reads_its_adds_and_stores_none():
    """A stream's last window attends its own entries and adds none to what the window keeps: it lists its row at
    span 0, whose adds the bounded KV reads whole and stores none of."""
    q, k, v, bias = _frames(t=3)
    reads = []
    for span in (3, 0):
        h, kv = _bounded()
        step = _bounded_step(h, kv, spans=(span,))
        for layer in sorted(h.array.layers):
            h.add(layer, k=k, v=v)
            reads.append(h.read(layer, q, distance_bias=bias))
        h.check_step(step)
        kv.commit(step.steps[h.name], step.ctx)
    assert all(map(torch.equal, reads[:2], reads[2:])), "a row at span 0 would read fewer of its adds"
    assert kv.written(1) == 0 and not kv.layer(0).any() and not kv.layer(1).any(), "a row at span 0 kept its adds"


# A region run eagerly inside the open step: its calls answer for its own step, as a replay's would.


def _eager_value_region(h, pool, rows) -> SubmoduleStep:
    """A region's step over ``rows`` at span 1, planned and opened on ``h`` inside its open step, as an eager run of
    the region opens it."""
    segments = [Segment(rid, "main", 1) for rid in rows]
    _, ctx = _plan(pool, segments)
    region = _step(h, segments=segments, ctx=ctx)
    h.begin_region(region)
    return region


def test_two_regions_run_eagerly_in_one_step_each_answer_for_their_own_calls():
    """Two windows' regions each read and write the Value; counted as the open step's, the second read would come
    after the first write, and the second write would write its fields twice."""
    h, pool = _plain_value()
    step, _, _ = _value_step(h, pool, [Segment(1, "main", 1), Segment(2, "main", 1)])
    for rid in (1, 2):
        region = _eager_value_region(h, pool, [rid])
        h.read(0)
        h.write(0, x=torch.full((1, 2, 3), float(rid)), n=torch.tensor([rid]))
        h.end_region(region, ran=True)
    h.check_step(step)
    assert h._step is step, "the handle would answer for the last region rather than the open step"


def test_an_eager_region_that_leaves_a_field_unwritten_is_refused_at_its_end():
    h, pool = _plain_value()
    step, _, _ = _value_step(h, pool, [Segment(1, "main", 1)])
    region = _eager_value_region(h, pool, [1])
    h.write(0, x=torch.ones(1, 2, 3))
    _refused(r"Array 'state': layer 0's fields \['n'\] are unwritten in a kept step for rows \[1\]",
             lambda: h.end_region(region, ran=True))
    assert h._step is step and h._open, "a refused region would leave the handle answering for it"


def test_two_bounded_regions_run_eagerly_in_one_step_each_add_once_per_layer():
    """A step's full windows and its last ones run in two regions, each adding to every layer once."""
    h, kv = _bounded()
    step = _bounded_step(h, kv, spans=(2, 2))
    for rid in (1, 2):
        region = state_steps(_step(h, segments=[Segment(rid, "main", 2)], ctx=_ctx(rows=(rid,))), {h.name: h})
        kv.plan(region.steps[h.name], region.ctx)
        h.begin_region(region)
        q, k, v, bias = _frames()
        for layer in (3, 6):
            h.add(layer, k=k, v=v)
            h.read(layer, q, distance_bias=bias)
        h.end_region(region, ran=True)
    h.check_step(step)


def test_an_eager_region_takes_its_rows_starts_from_the_step_it_runs_in():
    """The node's step names each row's start, and a region run eagerly inside it answers for its own step, whose rows
    still begin from those starts."""
    h, kv, _ = _with_starts(2, 3)
    _bounded_step(h, kv, spans=(2,), enc_kv=ArrayStep(starts={1: 1}))
    region = state_steps(_step(h, segments=[Segment(1, "main", 2)]), {h.name: h})
    kv.plan(region.steps[h.name], region.ctx)
    h.begin_region(region)
    q, k, v, _ = _frames()
    for layer in (3, 6):
        h.add(layer, k=k, v=v)
        h.read(layer, q, distance_bias=torch.randn(1, HEADS, 2, 16))
    h.end_region(region, ran=True)


def test_an_add_the_open_step_holds_for_its_read_is_not_the_region_s():
    """A region run eagerly between the open step's add and its read starts with nothing held, and the open step gets
    its add back after."""
    h, kv = _bounded()
    _bounded_step(h, kv, spans=(2,))
    q, k, v, bias = _frames()
    h.add(3, k=k, v=v)
    region = state_steps(_step(h, segments=[Segment(1, "main", 2)], ctx=_ctx(rows=(1,))), {h.name: h})
    kv.plan(region.steps[h.name], region.ctx)
    h.begin_region(region)
    for layer in (6, 3):
        h.add(layer, k=k, v=v)
        h.read(layer, q, distance_bias=bias)
    h.end_region(region, ran=True)
    assert h._held_layer == 3, "the open step would lose the add its layer 3 read takes"


def test_a_region_one_handle_refuses_hands_every_handle_the_open_step_back():
    """The first handle refuses the region's calls at its end; the next still answers for the open step again, rather
    than for a region step that has ended."""
    value, pool = _plain_value()
    bounded, kv = _bounded()
    segments = [Segment(1, "main", 1)]
    _, ctx = _plan(pool, segments)

    def opened() -> SubmoduleStep:
        step = state_steps(_step(value, bounded, segments=segments, ctx=ctx), {h.name: h for h in (value, bounded)})
        assert kv.admit(step.steps[bounded.name], ctx).ok
        kv.plan(step.steps[bounded.name], ctx)
        step.set_state_handles((value, bounded))
        return step

    step = opened()
    step.begin_calls()
    region = opened()
    region.begin_region_calls()
    _refused(r"Array 'state': layer 0's fields", lambda: region.end_region_calls(ran=True))
    assert all(h._step is step and h._open and h._outer is None for h in (value, bounded)), (
        "a handle after the refusing one would still answer for the region's step"
    )


def test_a_region_run_eagerly_leaves_the_open_step_s_calls_as_they_were():
    """Every field the open step's calls set is back after a region that made calls of its own, so a field `begin_step`
    sets that the handle doesn't set aside would show here. The open step reads and the region only writes, so each
    call set differs between them. Only the rows the region gave entries are new."""
    h, pool = _plain_value()
    _value_step(h, pool, [Segment(1, "main", 1), Segment(2, "main", 1)])
    h.read(0)
    before = {name: value.copy() if isinstance(value, set | dict) else value for name, value in vars(h).items()}
    region = _eager_value_region(h, pool, [2])
    h.write(0, x=torch.full((1, 2, 3), 2.0), n=torch.tensor([2]))
    h.end_region(region, ran=True)
    after = vars(h)
    moved = sorted(
        name for name, value in before.items() if name != "_region_rows"
        and not (after[name] is value or not isinstance(value, torch.Tensor) and after[name] == value)
    )
    assert moved == [], f"the open step's {moved} would carry the region's calls"
    assert h._region_rows == {(2, "main")}, "the region's row would not count as given its entries"
