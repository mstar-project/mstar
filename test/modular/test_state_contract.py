"""A model's state declarations are values, and a bad one is refused where it is written.

The conductor, the data worker and the workers each call ``declare_state``, so a declaration has to be immutable and
hashable: a dict the model changes later must not change the array. A refusal names the array and the field, or a
model author reads a shape error from a worker minutes later.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass

sys.path.insert(0, ".")

import pytest
import torch

from mstar.engine.state import (
    Array,
    Attend,
    Bidirectional,
    Block,
    BlockCausal,
    Causal,
    CausalConv,
    Entry,
    Fork,
    FrameWindow,
    GatedDeltaNet,
    KeptWindow,
    KVEntry,
    KVFormatName,
    Mamba2,
    PagedNHD,
    Positions,
    Read,
    Rope,
    Sampler,
    TensorType,
    Value,
    Window,
)
from mstar.engine.state.analysis import _sampler_problems
from mstar.engine.state.contract import Mask, Op

_ENTRY = KVEntry(heads=4, head_dim=8)
_GDN = Entry({
    "state": TensorType((4, 8, 8), dtype=torch.float32, shard=0),
    "conv": TensorType((32, 3), dtype=None, shard=0),
})


def _array(**overrides) -> Array:
    return Array("kv", **{"nodes": {"LLM"}, "layers": {0, 1, 2}, "entry": _ENTRY, "max_len": 16, **overrides})


def _read(**overrides) -> Read:
    return Read(**{"mask": Causal(), "op": Attend(q_heads=8), **overrides})


def _value(**overrides) -> Array:
    return Value("gdn", **{"nodes": {"LLM"}, "layers": {0}, "entry": _GDN, **overrides})


def _entry(k: TensorType, v: TensorType) -> Entry:
    return Entry({"k": k, "v": v})


def _holding(tensor: TensorType) -> Array:
    return _array(entry=Entry({"k": tensor}))


REFUSALS = {
    "list shape": (lambda: _holding(TensorType([4, 8], dtype=None)), "Array 'kv'.entry.tensors['k'].shape"),
    "zero in shape": (lambda: _holding(TensorType((4, 0), dtype=None)), "Array 'kv'.entry.tensors['k'].shape"),
    "bool in shape": (lambda: _holding(TensorType((True, 8), dtype=None)), "Array 'kv'.entry.tensors['k'].shape"),
    "shard past the shape": (lambda: _holding(TensorType((4, 8), dtype=None, shard=2)),
                             "Array 'kv'.entry.tensors['k'].shard"),
    "negative shard": (lambda: _holding(TensorType((4, 8), dtype=None, shard=-1)),
                       "Array 'kv'.entry.tensors['k'].shard"),
    "a value's tensor": (lambda: _value(entry=Entry({"conv": TensorType((32, 0), dtype=None)})),
                         "Array 'gdn'.entry.tensors['conv'].shape"),
    "host object": (lambda: _value(entry=Entry({}, host={"gen": torch.Generator})), "Array 'gdn'.entry.host['gen']"),
    "host list": (lambda: _value(entry=Entry({}, host={"ids": list})), "Array 'gdn'.entry.host['ids']"),
    "host tuple of objects": (lambda: _value(entry=Entry({}, host={"ids": tuple[object, ...]})),
                              "Array 'gdn'.entry.host['ids']"),
    "window of zero": (lambda: _array(reads={"r": _read(mask=Window(0))}), "Array 'kv'.reads['r'].mask.size"),
    "q_heads of zero": (lambda: _array(reads={"r": _read(op=Attend(q_heads=0))}), "Array 'kv'.reads['r'].op.q_heads"),
    "scale of zero": (
        lambda: _array(reads={"r": _read(op=Attend(q_heads=8, scale=0.0))}), "Array 'kv'.reads['r'].op.scale",
    ),
    "scale as text": (
        lambda: _array(reads={"r": _read(op=Attend(q_heads=8, scale="0.1"))}), "Array 'kv'.reads['r'].op.scale",
    ),
    "empty read layers": (lambda: _array(reads={"r": _read(layers=set())}), "Array 'kv'.reads['r'].layers"),
    "empty read walks": (lambda: _array(reads={"r": _read(walks=set())}), "Array 'kv'.reads['r'].walks"),
    "read layers from an empty generator": (lambda: _array(reads={"r": _read(layers=(i for i in ()))}),
                                            "Array 'kv'.reads['r'].layers"),
    "a mask as a read": (lambda: _array(reads={"r": Causal()}), "Array 'kv'.reads['r']"),
    "no nodes": (lambda: _array(nodes=set()), "Array 'kv'.nodes"),
    "no layers": (lambda: _array(layers=set()), "Array 'kv'.layers is empty, and only a Value"),
    "no layers on a rewritable log": (lambda: _array(layers=set(), rewritable=True),
                                      "Array 'kv'.layers is empty, and only a Value"),
    "no layers on one append-only entry": (lambda: _array(layers=set(), max_len=1),
                                           "Array 'kv'.layers is empty, and only a Value"),
    "negative axis with no layers": (
        lambda: _value(layers=set(), entry=Entry({"conv": TensorType((32, -1), dtype=None)})),
        "Array 'gdn'.entry.tensors['conv'].shape",
    ),
    "float axis with no layers": (
        lambda: _value(layers=set(), entry=Entry({"conv": TensorType((32, 0.0), dtype=None)})),
        "Array 'gdn'.entry.tensors['conv'].shape",
    ),
    "an axis of 0 under a read with no layers": (
        lambda: _array(layers=set(), max_len=1, rewritable=True, reads={"r": _read()},
                       entry=_entry(TensorType((0, 8), dtype=None), TensorType((0, 8), dtype=None))),
        "Array 'kv'.entry.tensors['k'].shape",
    ),
    "negative layer": (lambda: _array(layers={-1}), "Array 'kv'.layers"),
    "negative max_len": (lambda: _array(max_len=-1), "Array 'kv'.max_len"),
    "no labels": (lambda: _array(labels=set()), "Array 'kv'.labels"),
    "sampler with no nodes": (lambda: Sampler("s", nodes=set(), vocab_size=8), "Sampler 's'.nodes"),
    "read layer outside": (lambda: _array(reads={"r": _read(layers={7})}), "Array 'kv'.reads['r'].layers"),
    "attend without v": (
        lambda: _array(entry=Entry({"k": TensorType((4, 8), dtype=None)}), reads={"r": _read()}),
        "Array 'kv'.reads['r'].op",
    ),
    "attend on rank 3": (
        lambda: _array(entry=_entry(TensorType((4, 8, 8), dtype=None), TensorType((4, 8), dtype=None)),
                       reads={"r": _read()}),
        "Array 'kv'.reads['r'].op",
    ),
    "attend on unequal heads": (
        lambda: _array(entry=_entry(TensorType((4, 8), dtype=None), TensorType((2, 8), dtype=None)),
                       reads={"r": _read()}),
        "Array 'kv'.reads['r'].op",
    ),
    "attend on two dtypes": (
        lambda: _array(entry=_entry(TensorType((4, 8), dtype=torch.float32), TensorType((4, 8), dtype=None)),
                       reads={"r": _read()}),
        "Array 'kv'.reads['r'].op",
    ),
    "attend on two shards": (
        lambda: _array(entry=_entry(TensorType((4, 8), dtype=None, shard=0), TensorType((4, 8), dtype=None)),
                       reads={"r": _read()}),
        "Array 'kv'.reads['r'].op",
    ),
    "attend sharded off the heads": (
        lambda: _array(entry=_entry(TensorType((4, 8), dtype=None, shard=1), TensorType((4, 8), dtype=None, shard=1)),
                       reads={"r": _read()}),
        "Array 'kv'.reads['r'].op",
    ),
    "q_heads off the heads": (lambda: _array(reads={"r": _read(op=Attend(q_heads=6))}), "Array 'kv'.reads['r'].op"),
    "update off a Value": (lambda: _array(updates={"u": CausalConv()}), "Array 'kv'.updates['u']"),
    "host fields off a Value": (lambda: _array(entry=Entry({}, host={"sent": bool})), "Array 'kv'.entry.host"),
    "queries with a mask that uses the query's position": (
        lambda: _array(reads={"r": _read(queries="video")}), "Array 'kv'.reads['r'].queries",
    ),
    "queries with no op": (
        lambda: _array(reads={"r": Read(mask=Bidirectional(), queries="video")}),
        "Array 'kv'.reads['r'].queries: a read with no op",
    ),
    "queries naming the read's own array": (
        lambda: _array(reads={"r": _read(mask=Bidirectional(), queries="kv")}),
        "Array 'kv'.reads['r'].queries names this array",
    ),
    "queries naming the read's own array, within the step": (
        lambda: _array(max_len=0, reads={"r": _read(mask=Block(), queries="kv")}),
        "Array 'kv'.reads['r'].queries names this array",
    ),
    "update on one entry that isn't rewritable": (
        lambda: _array(entry=_GDN, max_len=1, updates={"u": CausalConv()}),
        "Array 'kv'.updates['u']: only a Value",
    ),
    "update of another kind": (lambda: _value(updates={"u": Attend(q_heads=8)}), "Array 'gdn'.updates['u']"),
    "conv without its field": (
        lambda: _value(entry=Entry({"state": _GDN.tensors["state"]}), updates={"u": CausalConv()}),
        "Array 'gdn'.updates['u']",
    ),
    "conv of rank 3": (
        lambda: _value(entry=Entry({"conv": TensorType((4, 8, 8), dtype=None)}), updates={"u": CausalConv()}),
        "Array 'gdn'.updates['u']",
    ),
    "delta net without its field": (
        lambda: _value(entry=Entry({"conv": _GDN.tensors["conv"]}), updates={"u": GatedDeltaNet()}),
        "Array 'gdn'.updates['u']",
    ),
    "delta net of rank 2": (
        lambda: _value(entry=Entry({"state": TensorType((4, 8), dtype=None)}), updates={"u": GatedDeltaNet()}),
        "Array 'gdn'.updates['u']",
    ),
}


@pytest.mark.parametrize("name", REFUSALS)
def test_a_bad_declaration_is_refused_naming_the_array_and_field(name):
    build, where = REFUSALS[name]
    with pytest.raises(ValueError) as refused:
        build()
    assert str(refused.value).startswith(where), f"the refusal should open with {where}: {refused.value}"


@dataclass(frozen=True)
class _UndeclaredMask(Mask):
    """Sets neither property a mask declares."""


@pytest.mark.parametrize("build, where", [
    (lambda: Read(mask="nope"), "Read.mask"),
    (lambda: Read(mask=_UndeclaredMask()), "Read.mask: _UndeclaredMask leaves ['uses_query_position'"),
    (lambda: Read(mask=Causal(), op="garbage"), "Read.op"),
    (lambda: Read(mask=Causal(), op=CausalConv()), "Read.op: a read changes no field"),
])
def test_a_bad_mask_or_op_is_refused_when_the_read_is_built(build, where):
    with pytest.raises(ValueError) as refused:
        build()
    assert str(refused.value).startswith(where), f"the refusal should open with {where}: {refused.value}"


@pytest.mark.parametrize("mask, uses_query_position, sees_step_whole", [
    (Causal(), True, False), (Window(4), True, False), (Block(), False, True), (Bidirectional(), False, True),
    (FrameWindow(4, frames=2), True, True),
    (BlockCausal(4), True, True),
])
def test_each_mask_says_whether_it_uses_the_query_position_and_sees_a_step_whole(
    mask, uses_query_position, sees_step_whole,
):
    """`queries` takes a mask that uses no query position, and a regrouped walk refuses one that sees a step whole."""
    assert (mask.uses_query_position, mask.sees_step_whole) == (uses_query_position, sees_step_whole)


@pytest.mark.parametrize("mask, change", [
    (Block(), "Block sees each step's adds as a whole"),
    (Bidirectional(), "Bidirectional sees each step's adds as a whole"),
    (FrameWindow(4, frames=2), "A step boundary inside a frame cuts what the frame's queries see"),
])
def test_each_mask_that_sees_a_step_whole_says_what_a_split_step_changes(mask, change):
    """The refusal of a regrouped walk gives the sentence of the read's mask."""
    assert mask.split_step_change() == change


@pytest.mark.parametrize("size", [0, -1, 2.0, True])
def test_block_causal_refuses_a_bad_size(size):
    with pytest.raises(ValueError, match=re.escape(f"BlockCausal.size must be a positive int, got {size!r}")):
        BlockCausal(size)


@dataclass(frozen=True)
class _Decay(Op):
    """An update kernel the contract doesn't define yet, on a state of rank 3."""

    writes = ("state",)

    def check(self, where, entry):
        if len(entry.tensors["state"].shape) != 3:
            raise ValueError(f"{where}: _Decay needs a state of rank 3")


def test_a_new_op_brings_its_own_check():
    _value(updates={"u": _Decay()})
    with pytest.raises(ValueError, match=re.escape("Array 'gdn'.updates['u']: _Decay needs a state of rank 3")):
        _value(entry=Entry({"state": TensorType((4, 8), dtype=None)}), updates={"u": _Decay()})


@pytest.mark.parametrize("build", [
    lambda: _array(reads={"local": _read(mask=Window(4), layers={0, 1}), "global": _read(layers={2})}),
    lambda: _value(updates={"conv": CausalConv(), "delta": GatedDeltaNet(qk_l2norm=True)}),
    lambda: Entry({}, host={"eos_sent": bool, "seen": tuple[int, ...], "pair": tuple[int, str]}),
    lambda: _array(labels={"main", "cfg"}, positions=Positions(rope=Rope(theta=5.0, dtype=torch.bfloat16))),
    lambda: _array(max_len=0, reads={"r": _read(mask=Block())}),
    lambda: Sampler("s", nodes={"LLM"}, vocab_size=8, eos_ids=(1, 2), draws=15),
])
def test_a_declaration_hashes_and_equals_one_built_the_same(build):
    assert hash(build()) == hash(build())
    assert build() == build(), "two processes building one declaration should get equal values"


def test_changing_a_dict_after_passing_it_changes_nothing():
    tensors = {"k": TensorType((4, 8), dtype=None, shard=0), "v": TensorType((4, 8), dtype=None, shard=0)}
    reads = {"r": _read()}
    array = _array(entry=Entry(tensors), reads=reads)
    tensors["w"] = tensors["k"]
    reads["other"] = _read()
    assert set(array.entry.tensors) == {"k", "v"} and set(array.reads) == {"r"}, "the array kept a live dict"


def test_changing_a_set_after_passing_it_changes_nothing():
    layers, nodes = {0, 1}, {"LLM"}
    read = Read(mask=Causal(), layers=layers)
    array = _array(nodes=nodes, layers=layers)
    layers.add(9)
    nodes.add("other")
    assert read.layers == {0, 1} and array.layers == {0, 1} and array.nodes == {"LLM"}, "a live set was kept"


def test_a_declaration_cannot_be_assigned_to():
    array = _array()
    with pytest.raises(AttributeError):
        array.max_len = 1
    with pytest.raises(TypeError):
        array.reads["r"] = _read()


def test_an_array_opens_main_unless_it_declares_other_labels():
    assert _array().labels == {"main"}
    assert _array(labels=["main", "cfg"]).labels == frozenset({"main", "cfg"})


def test_a_value_is_a_rewritable_array_of_one_entry():
    value = _value()
    assert value.rewritable and value.max_len == 1


def test_a_value_with_no_layers_may_hold_an_empty_axis():
    conv = TensorType((32, 0), dtype=None, shard=0)
    assert _value(layers=set(), entry=Entry({"conv": conv})).entry.tensors["conv"] == conv, (
        "a model with no linear layers would be refused at a conv kernel of 1"
    )


def test_kv_entry_is_k_and_v_sharded_on_the_heads():
    t = TensorType((4, 8), dtype=None, shard=0)
    assert KVEntry(heads=4, head_dim=8) == Entry({"k": t, "v": t})


def test_an_entry_may_hold_only_host_fields():
    assert Entry({}, host={"eos_sent": bool}).tensors == {}, "a Value of host fields has no tensors"


def test_a_paged_format_is_a_value_whatever_set_it_is_given():
    assert PagedNHD(devices=["cuda"]) == PagedNHD(devices={"cuda"})
    assert hash(PagedNHD(kv_formats={KVFormatName.BFLOAT16})) == hash(PagedNHD(kv_formats=[KVFormatName.BFLOAT16]))


@pytest.mark.parametrize("formats, refusal", [
    ({"bfloat16"}, r"PagedNHD.kv_formats holds 'bfloat16', which aren't KV formats. The formats are "
                   r"KVFormatName.FLOAT16, KVFormatName.BFLOAT16"),
    ({torch.bfloat16, torch.float16}, r"PagedNHD.kv_formats holds torch.bfloat16, torch.float16, which aren't"),
    (None, "PagedNHD.kv_formats must be a set of KVFormatName, got None"),
])
def test_a_paged_format_refuses_none_and_anything_but_a_format(formats, refusal):
    """A state op builds its `PagedNHD` at import, so a name in place of a `KVFormatName` fails there, and not as an
    op that runs its reference on every pool."""
    with pytest.raises(ValueError, match=refusal):
        PagedNHD(kv_formats=formats)


def test_a_fork_refuses_a_time_it_doesnt_have():
    assert Fork(src="main", dst="cfg", at="end").at == "end"
    with pytest.raises(ValueError, match="Fork.at must be 'start' or 'end', got 'begin'"):
        Fork(src="main", dst="cfg", at="begin")


def test_a_sampler_with_a_list_of_eos_ids_stays_hashable():
    sampler = Sampler("s", nodes={"LLM"}, vocab_size=8, eos_ids=[1, 2])
    assert hash(sampler) == hash(Sampler("s", nodes={"LLM"}, vocab_size=8, eos_ids=(1, 2)))


def test_a_scalar_field_declares_an_empty_shape():
    assert _value(entry=Entry({"count": TensorType((), dtype=torch.int64)})).entry.tensors["count"].shape == ()


def test_a_scalar_field_has_no_axis_to_shard():
    with pytest.raises(ValueError, match=r"shard must be None or an axis of shape \(\)"):
        _value(entry=Entry({"count": TensorType((), dtype=torch.int64, shard=0)}))


def test_a_scalar_field_has_no_kv_layout():
    with pytest.raises(ValueError, match="Attend needs entry fields"):
        _array(entry=_entry(TensorType((), dtype=None), TensorType((), dtype=None)), reads={"attn": _read()})


@pytest.mark.parametrize("window", [-1, 2.0, None])
def test_a_sampler_refuses_a_repetition_window_that_is_not_an_int_of_at_least_zero(window):
    with pytest.raises(ValueError, match="repetition_window must be an int >= 0"):
        Sampler("s", nodes={"n"}, vocab_size=8, repetition_window=window)


@pytest.mark.parametrize("fields", [{"eos_ids": (2,)}, {"repetition_window": 4}])
def test_a_verifying_sampler_refuses_what_reads_its_tokens_one_draw_at_a_time(fields):
    with pytest.raises(ValueError, match="a sampler that verifies drafts takes no eos_ids or repetition_window"):
        Sampler("s", nodes={"n"}, vocab_size=8, verify=2, **fields)
    # its verify penalizes each row of a block by the drafts before it
    assert Sampler("s", nodes={"n"}, vocab_size=8, verify=2).penalty


@pytest.mark.parametrize("verify", [-1, 2.0, None])
def test_a_sampler_refuses_a_draft_count_that_is_not_an_int_of_at_least_zero(verify):
    with pytest.raises(ValueError, match="verify must be an int >= 0"):
        Sampler("s", nodes={"n"}, vocab_size=8, penalty=False, verify=verify)


def test_a_verifying_sampler_sits_on_nodes_whose_array_verifies_its_block():
    """A verify step settles its array by the count `verify` returns, out of a block of ``verify + 1``."""
    sampler = Sampler("s", nodes={"LLM"}, vocab_size=8, penalty=False, verify=2)
    assert (_sampler_problems(sampler, [_array(verify_span=3)], ())
            == _sampler_problems(sampler, [_array(verify_span=4)], ()))
    assert _sampler_problems(sampler, [_array(verify_span=4)], ()) == []
    for arrays in ([_array()], [_array(verify_span=2)], [_array(verify_span=3, nodes={"other"})]):
        assert _sampler_problems(sampler, arrays, ()) == [
            "Sampler 's'.verify: 2, and no array on 'LLM' has a verify_span of 3 or more",
        ]


_SSM = Entry({
    "ssm": TensorType((4, 8, 16), dtype=torch.float32, shard=0),
    "conv": TensorType((4 * 8 + 2 * 16, 3), dtype=None, shard=0),
})


def test_a_mamba2_update_needs_a_rank_three_ssm():
    _value(entry=_SSM, updates={"ssm": Mamba2()})
    with pytest.raises(ValueError, match=re.escape(
        "Array 'gdn'.updates['ssm']: Mamba2 needs entry field ssm of shape (heads, head_dim, state_size)",
    )):
        _value(entry=Entry({"ssm": TensorType((4, 8), dtype=torch.float32)}), updates={"ssm": Mamba2()})


@pytest.mark.parametrize("limit", [(1.0, 0.0), (0.5, 0.5), (-1.0, 1.0), (0.0, 1.0, 2.0), [0.0, 1.0], ("0", "1")])
def test_a_mamba2_time_step_limit_is_an_increasing_range(limit):
    _value(entry=_SSM, updates={"ssm": Mamba2(time_step_limit=(0.001, 0.1))})
    with pytest.raises(ValueError, match=re.escape(
        f"Array 'gdn'.updates['ssm'].time_step_limit must be a tuple (low, high) with 0 <= low < high, got {limit!r}",
    )):
        _value(entry=_SSM, updates={"ssm": Mamba2(time_step_limit=limit)})


@pytest.mark.parametrize("max_len", [-1, 1.5, True, "8"])
def test_max_len_is_none_or_a_non_negative_int(max_len):
    assert _array(max_len=None).max_len is None, "None declares an unbounded log"
    with pytest.raises(ValueError, match=re.escape(f"Array 'kv'.max_len must be None or an int >= 0, got {max_len!r}")):
        _array(max_len=max_len)


# Starts on an unbounded array


def test_start_lengths_and_kept_windows_sit_only_on_an_unbounded_array():
    _array(max_len=None, start_lengths=range(2, 5), kept_windows={"attn": KeptWindow(1, window=0, grows="sink")})
    for field in ({"start_lengths": range(2, 5)}, {"kept_windows": {"attn": KeptWindow(1, window=2)}}):
        with pytest.raises(ValueError, match=re.escape(
            "Array 'kv': start_lengths and kept_windows size an unbounded array's kept window, and max_len is 16",
        )):
            _array(**field)


@pytest.mark.parametrize("lengths", [range(4, 2), range(0, 8, 2), range(-1, 3), (2, 3, 4)])
def test_start_lengths_are_every_length_between_two(lengths):
    """The bounded KV sizes its slots over every length from the shortest start to the longest."""
    with pytest.raises(ValueError, match=re.escape(
        f"Array 'kv'.start_lengths must be a non-empty range of step 1 over lengths >= 0, got {lengths!r}",
    )):
        _array(max_len=None, start_lengths=lengths)


def test_a_kept_windows_base_is_a_kept_window():
    with pytest.raises(ValueError, match=re.escape("Array 'kv'.kept_windows['attn'] must be a KeptWindow, got (1, 0)")):
        _array(max_len=None, kept_windows={"attn": (1, 0)})


def test_a_kept_window_may_be_a_sink_alone():
    """A 25 Hz conformer keeps its first entries and no window, as upstream truncates it to its prompt and 50 more."""
    assert KeptWindow(50, window=0, grows="sink").window == 0, "a sink alone keeps entries"


def test_a_kept_window_grows_on_its_sink_or_its_window():
    with pytest.raises(ValueError, match=re.escape("KeptWindow.grows must be None, 'sink' or 'window', got 'both'")):
        KeptWindow(1, window=1, grows="both")


def test_last_first_needs_a_kept_window():
    """The mask ignores order, so last-first means something only where a kept window cuts the adds."""
    with pytest.raises(ValueError, match=re.escape(
        "Bidirectional.last_first orders what a kept window cuts, and kept_window is False",
    )):
        Bidirectional(last_first=True)
