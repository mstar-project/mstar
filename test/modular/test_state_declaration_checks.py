"""A declaration is checked against the model that made it, and every process can compare what it built.

Layer code still picks its resource key by name, so a read naming a walk the model doesn't have, or two reads over one
layer and walk, would otherwise run the wrong mask silently. The digest is how the conductor and the workers will
compare declarations, so it can't rest on Python's ``hash``, which randomizes strings per process.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Tuple

sys.path.insert(0, ".")

import pytest
import torch

from mstar.engine.resources.attn.ragged.config import RaggedAttnBackend
from mstar.engine.state import (
    Array,
    Attend,
    Bidirectional,
    Block,
    BlockCausal,
    Causal,
    CausalConv,
    Entry,
    GatedDeltaNet,
    KeptWindow,
    KVEntry,
    LongRoPE,
    Positions,
    Read,
    Rope,
    Sampler,
    SeqShard,
    TensorType,
    Value,
    Window,
)
from mstar.engine.state.adapters import build_specs
from mstar.engine.state.analysis import (
    declaration_digests,
    digest_mismatch,
    state_declaration_problems,
)
from mstar.engine.state.contract import Mask
from mstar.graph.base import GraphNode, Parallel
from mstar.model.base import KVLabel, PrefixKeys
from mstar.model.rebuild import RebuildPolicy
from mstar.model.submodule_base import ChunkingPolicy
from mstar.worker import engine_manager

_ATTEND = Attend(q_heads=8)


class _StubModel:
    """Serves declarations and walks without building anything."""

    def __init__(self, *arrays, combined=None, kv_labels=None, rebuild=None):
        self.arrays = list(arrays)
        self.combined = combined or {}
        self.labels = kv_labels or {}
        self.rebuild = rebuild or {}

    def kv_labels(self):
        return self.labels

    def declare_state(self):
        return self.arrays

    def get_chunking_policies(self):
        return {}

    def rebuild_policies(self):
        return self.rebuild

    def get_graph_walk_graphs(self):
        return {
            "prefill": GraphNode(name="LLM", input_names=["text_inputs"], outputs=[]),
            "decode": GraphNode(name="LLM", input_names=[], outputs=[]),
            "encode": GraphNode(name="vision", input_names=[], outputs=[]),
        }

    def get_combined_graph_walks(self):
        return self.combined


class _NoWalks(_StubModel):
    """Fails the way a model whose walk graphs read a checkpoint does."""

    def get_graph_walk_graphs(self):
        raise OSError("no checkpoint here")


def _array(name="kv", **overrides) -> Array:
    return Array(name, **{"nodes": {"LLM"}, "layers": {0, 1, 2}, "entry": KVEntry(heads=4, head_dim=8),
                          "max_len": 16, **overrides})


def _read(**overrides) -> Read:
    return Read(**{"mask": Causal(), "op": _ATTEND, **overrides})


def _one_problem(*arrays, **kwargs) -> str:
    problems = state_declaration_problems(_StubModel(*arrays, **kwargs))
    assert len(problems) == 1, problems
    return problems[0]


def test_a_model_that_declares_nothing_never_builds_its_walk_graphs():
    assert state_declaration_problems(_NoWalks()) == []


def test_the_walk_graphs_are_built_once_since_building_them_can_read_checkpoints():
    class _Counting(_StubModel):
        builds = 0

        def get_graph_walk_graphs(self):
            self.builds += 1
            return super().get_graph_walk_graphs()

    model = _Counting(_array())
    assert state_declaration_problems(model) == [] and model.builds == 1


def test_a_good_declaration_has_no_problems():
    assert state_declaration_problems(_StubModel(
        _array(reads={"local": _read(mask=Window(4), layers={0, 1}), "global": _read(layers={2})}),
    )) == []


def test_two_arrays_may_not_share_a_name():
    assert _one_problem(_array(), _array()).startswith("Array 'kv'.name: the name 'kv'")


def test_two_arrays_may_not_derive_one_positions_key():
    problem = _one_problem(
        _array(positions=Positions()), _array("mem", reads={"other": _read()}, positions=Positions()),
    )
    assert problem == "Array 'mem'.positions: the name 'rope' is declared twice, also by Array 'kv'.positions"


def test_a_positions_key_may_not_equal_another_declared_name():
    problem = _one_problem(_array("thinker_kv", reads={"thinker_pos": _read()}, positions=Positions()))
    assert problem == (
        "Array 'thinker_kv'.positions: the name 'thinker_pos' is declared twice, also by Array 'thinker_kv'.reads"
    )


def test_a_read_may_not_reuse_an_array_name():
    problem = _one_problem(_array(), _array("other", reads={"kv": _read()}))
    assert problem.startswith("Array 'other'.reads: the name 'kv'")


def test_an_update_may_not_reuse_a_read_key():
    gdn = Entry({"conv": TensorType((32, 3), dtype=None)})
    problem = _one_problem(
        _array(reads={"attn": _read()}),
        Value("gdn", nodes={"LLM"}, layers={0}, entry=gdn, updates={"attn": CausalConv()}),
    )
    assert problem.startswith("Array 'gdn'.updates: the name 'attn'")


def test_a_node_must_be_in_the_model():
    assert _one_problem(_array(nodes={"LLM", "dit"})).startswith("Array 'kv'.nodes: 'dit'")


def test_a_read_must_name_a_real_walk():
    problem = _one_problem(_array(reads={"r": _read(walks={"nope"})}))
    assert problem.startswith("Array 'kv'.reads['r'].walks: 'nope' is not a walk of the model")


def test_a_read_must_name_a_walk_of_the_array_nodes():
    problem = _one_problem(_array(reads={"r": _read(walks={"encode"})}))
    assert problem.startswith("Array 'kv'.reads['r'].walks: 'encode' runs none")


def test_a_combined_walk_is_refused_because_its_rows_read_by_their_own_walk():
    problem = _one_problem(
        _array(reads={"r": _read(walks={"mixed"})}), combined={"LLM": {"mixed": {"prefill", "decode"}}},
    )
    assert problem.startswith("Array 'kv'.reads['r'].walks: 'mixed' is a combined walk")


def test_two_reads_may_not_cover_one_layer_and_walk():
    problem = _one_problem(_array(reads={"a": _read(layers={0, 1}), "b": _read(layers={1, 2})}))
    assert problem.startswith("Array 'kv'.reads['b'].layers: layer 1"), "layer 1 reads through both"


def test_layers_none_expands_to_every_layer_of_the_array():
    problem = _one_problem(_array(reads={"a": _read(), "b": _read(layers={2})}))
    assert problem.startswith("Array 'kv'.reads['b'].layers: layer 2"), "a has every layer, so 2 is read twice"


def test_walks_none_expands_to_every_walk_of_the_nodes():
    problem = _one_problem(_array(reads={"a": _read(), "b": _read(walks={"decode"})}))
    assert "on walk 'decode'" in problem, "a has every walk of LLM, so decode is read twice"


def test_two_reads_may_share_a_layer_on_different_walks():
    assert state_declaration_problems(_StubModel(_array(reads={
        "p": _read(walks={"prefill"}), "d": _read(walks={"decode"}),
    }))) == []


def test_a_layer_with_no_read_is_allowed():
    assert state_declaration_problems(_StubModel(_array(reads={"r": _read(layers={0})}))) == []


def _gdn_entry() -> Entry:
    return Entry({"state": TensorType((4, 8, 8), dtype=torch.float32), "conv": TensorType((32, 3), dtype=None)})


def test_a_sampler_may_not_reuse_a_declared_name():
    problem = _one_problem(_array(reads={"r": _read()}), Sampler("r", nodes={"LLM"}, vocab_size=8))
    assert problem.startswith("Sampler 'r'.name") and "declared twice" in problem


@pytest.mark.parametrize("shard, problem", [
    (dict(walks={"mixed"}), "SeqShard 'shard'.walks: 'mixed' is a combined walk"),
    (dict(walks={"encode"}), "SeqShard 'shard'.walks: 'encode' runs none of the shard's nodes"),
    (dict(labels={"cfg"}), "SeqShard 'shard'.labels: ['cfg'] are opened by no array on nodes ['LLM']"),
    (dict(independent=True), "SeqShard 'shard'.labels: ['main'] are opened by an array on nodes ['LLM'], whose ops"),
], ids=["combined walk", "walk off its nodes", "label no array opens", "independent label an array opens"])
def test_a_sequence_shard_lists_rows_walks_and_labels_its_arrays_open(shard, problem):
    # a label or walk that never comes would leave the shard copying every step, and nothing would say so
    declared = SeqShard("shard", nodes={"LLM"}, **shard)
    assert _one_problem(_array(), declared, combined={"LLM": {"mixed": {"prefill", "decode"}}}).startswith(problem)


def test_an_independent_sequence_shard_needs_no_array_and_cuts_a_requests_units_as_one_row():
    # a video decoder's clips: no op mixes them, so nothing exchanges them, and the node has no array to open them
    declared = SeqShard("shard", nodes={"LLM"}, labels={"clips"}, independent=True)
    assert state_declaration_problems(_StubModel(declared)) == []
    (spec,) = build_specs([declared])
    assert (spec.axis, spec.exchanges) == (1, False), "the decoder's batch would split across requests, or exchange"


def test_an_independent_sequence_shard_takes_auto_or_none_since_it_exchanges_nothing():
    for exchange in ("auto", "none"):
        SeqShard("shard", nodes={"LLM"}, labels={"clips"}, independent=True, exchange=exchange)
    with pytest.raises(ValueError, match="an independent shard exchanges nothing, so it takes auto or none"):
        SeqShard("shard", nodes={"LLM"}, labels={"clips"}, independent=True, exchange="ulysses")


def test_an_independent_sequence_shard_lists_one_label():
    # a shard of several labels brackets the one combined label an array plans them as, and no array opens these
    with pytest.raises(ValueError, match=r"SeqShard 'shard'.labels: \['a', 'b'\] are several, and an independent"):
        SeqShard("shard", nodes={"LLM"}, labels={"a", "b"}, independent=True)



def test_a_sequence_shard_cuts_its_label_on_one_axis():
    # rows of one span split each row alike (axis 1), packed tokens contiguously (axis 0): one tensor can't take both
    rows = _array("rows", max_len=0, reads={"rows_attn": _read(mask=Block(), packed=False)})
    packed = _array("packed", max_len=0, reads={"packed_attn": _read(mask=Block())})
    problem = _one_problem(rows, packed, SeqShard("shard", nodes={"LLM"}))
    assert problem.startswith("SeqShard 'shard'.labels: reads on nodes ['LLM'] take queries on ['main'] both as rows")


def test_a_block_read_needs_max_len_zero():
    problem = _one_problem(_array(reads={"r": _read(mask=Block())}))
    assert problem.startswith("Array 'kv'.reads['r'].mask") and "Block needs max_len 0" in problem


def test_every_read_of_an_array_with_max_len_zero_is_a_block_read():
    problem = _one_problem(_array(max_len=0, reads={"r": _read()}))
    assert problem.startswith("Array 'kv'.reads['r'].mask") and "is Causal" in problem


def test_a_block_read_on_max_len_zero_has_no_problem():
    assert state_declaration_problems(_StubModel(_array(max_len=0, reads={"r": _read(mask=Block())}))) == []


def test_a_block_causal_read_on_max_len_zero_has_no_problem():
    array = _array(max_len=0, reads={"r": _read(mask=BlockCausal(4))})
    assert state_declaration_problems(_StubModel(array)) == []


@pytest.mark.parametrize("array", [
    Value("kv", nodes={"LLM"}, layers={0}, entry=_gdn_entry()),
    Array("kv", nodes={"LLM"}, layers={0}, entry=KVEntry(heads=4, head_dim=8), max_len=0,
          reads={"r": _read(mask=Block())}),
])
def test_positions_sit_only_on_an_append_only_array_that_keeps_entries(array):
    with_positions = replace(array, positions=Positions())
    problem = _one_problem(with_positions)
    assert problem.startswith("Array 'kv'.positions") and "append-only" in problem


@pytest.mark.parametrize("rope", [
    Rope(low_freq_factor=1.0),
    Rope(low_freq_factor=1.0, high_freq_factor=1.0),
    Rope(old_context_len=8192),
])
def test_a_rope_sets_all_three_llama_fields_or_none(rope):
    problem = _one_problem(_array(positions=Positions(rope=rope)))
    assert problem.startswith("Array 'kv'.positions.rope") and "all set or all None" in problem


def test_a_longrope_on_the_whole_head_takes_half_the_head_dim_in_factors():
    """``Rope`` can't count against a ``rotary_dim`` of None, so the head dim is read off the entry."""
    longrope = LongRoPE(
        short_factor=(1.0,) * 8, long_factor=(4.0,) * 8, original_max_position_embeddings=8, max_position_embeddings=16,
    )
    problem = _one_problem(_array(positions=Positions(rope=Rope(longrope=longrope))))
    assert problem.startswith("Array 'kv'.positions.rope.longrope")
    assert "needs 4 factors per set for the head dim 8" in problem, "the GPU would build the tables from 8 factors"


@pytest.mark.parametrize("positions", [
    Positions(),
    Positions(rope=Rope()),
    Positions(rope=Rope(low_freq_factor=1.0, high_freq_factor=4.0, old_context_len=8192)),
])
def test_a_good_rope_has_no_problem(positions):
    assert state_declaration_problems(_StubModel(_array(positions=positions))) == []


def test_kv_labels_may_name_only_declared_labels():
    problem = _one_problem(_array(), kv_labels={"kv": {"main": KVLabel(), "cfg": KVLabel()}})
    assert problem.startswith("kv_labels()['kv']['cfg']") and "Array 'kv'.labels" in problem


def test_kv_labels_may_name_only_declared_arrays():
    problem = _one_problem(_array(), kv_labels={"other": {"main": None}})
    assert problem.startswith("kv_labels()['other']") and "no declared array" in problem


def _kept(**overrides) -> Array:
    return _array(reads={"gen": _read(mask=Bidirectional(kept_window=True))}, **overrides)


@pytest.mark.parametrize("labels, kv_labels, missing", [
    ({"main", "cfg"}, {}, "['cfg', 'main']"),
    ({"main", "cfg"}, {"kv": {"main": KVLabel()}}, "['cfg']"),
], ids=["no pool", "a label left out"])
def test_every_label_of_a_kept_window_array_must_be_in_kv_labels(labels, kv_labels, missing):
    """Only a request's layout sizes a kept window, and the conductor refuses a request that opens a label with no
    layout only on the pools ``kv_labels`` names. A label left out could open with no window, and the read would
    reach every entry the request ever wrote, with no error."""
    problem = _one_problem(_kept(labels=labels), kv_labels=kv_labels)
    assert problem == (
        f"Array 'kv'.reads['gen'] keeps a window, and labels {missing} aren't in kv_labels()['kv'], so a request "
        "could open them with no layout and reads['gen'] would reach every entry; add them to kv_labels()['kv']"
    )


def test_a_kept_window_array_with_every_label_in_kv_labels_has_no_problem():
    labels = {"main": KVLabel(), "cfg": KVLabel()}
    assert state_declaration_problems(_StubModel(_kept(labels={"main", "cfg"}), kv_labels={"kv": labels})) == []


def test_a_kept_window_array_in_the_rolling_store_may_stay_out_of_kv_labels():
    """Its one read is its one label's kept window, so the rolling store holds it, and its handle refuses a request
    that opens with no layout."""
    assert state_declaration_problems(_StubModel(_kept())) == []


def test_an_array_that_keeps_no_window_may_stay_out_of_kv_labels():
    assert state_declaration_problems(_StubModel(_array(reads={"gen": _read(mask=Bidirectional())}))) == []


def test_a_sampler_node_must_be_in_the_model():
    problem = _one_problem(Sampler("s", nodes={"talker"}, vocab_size=8))
    assert problem.startswith("Sampler 's'.nodes") and "'talker' is not a node" in problem


@pytest.mark.parametrize("field, value", [("vocab_size", 0), ("draws", 0)])
def test_a_sampler_field_must_be_at_least_one(field, value):
    problem = _one_problem(Sampler("s", **{"nodes": {"LLM"}, "vocab_size": 8, field: value}))
    assert problem.startswith(f"Sampler 's'.{field}") and "at least 1" in problem


def test_a_node_whose_sampler_verifies_drafts_declares_no_rebuild_policy():
    """`Rebuilds.keep_samples` logs one sampled id a step, and a verify step emits a run of tokens a row, so a rebuilt
    request would reprefill a history missing them. The declarations say so, so it fails before any weights load."""
    kv = _array(reads={"r": _read()}, verify_span=4)
    verifying = Sampler("s", nodes={"LLM"}, vocab_size=8, penalty=False, verify=3)
    assert state_declaration_problems(_StubModel(kv, verifying)) == []
    assert state_declaration_problems(_StubModel(kv, _sampler(), rebuild=_REBUILD)) == []
    assert _one_problem(kv, verifying, rebuild=_REBUILD) == (
        "Sampler 's'.verify: 3, and 'LLM' declares a rebuild policy, whose log of one sampled id a step doesn't keep "
        "the runs of tokens a verify step emits"
    )


def test_every_problem_is_reported():
    problems = state_declaration_problems(_StubModel(_array(nodes={"dit"}), _array(nodes={"sit"})))
    assert len(problems) == 3, f"the clashing name and both unknown nodes: {problems}"


def _declarations() -> list[Array]:
    entry = Entry({
        "state": TensorType((4, 8, 8), dtype=torch.float32, shard=0),
        "conv": TensorType((32, 3), dtype=None, shard=0),
    }, host={"seen": tuple[int, ...], "done": bool})
    return [
        _array(reads={"local": _read(mask=Window(4), layers={0, 1}, walks={"prefill", "decode"}),
                      "global": _read(layers={2})}),
        Value("gdn", nodes={"LLM", "vision"}, layers={3, 5}, entry=entry,
              updates={"conv": CausalConv(), "delta": GatedDeltaNet(qk_l2norm=True, scale=0.5)}),
    ]


def _empty_value() -> Array:
    entry = Entry({"state": TensorType((4, 8, 8), dtype=torch.float32, shard=0)})
    return Value("gdn", nodes={"LLM"}, layers=set(), entry=entry, updates={"delta": GatedDeltaNet()})


def _within(name, **overrides) -> Array:
    return Array(name, **{"nodes": {"LLM"}, "layers": {0, 1}, "entry": KVEntry(heads=4, head_dim=8), "max_len": 0,
                          "reads": {f"{name}_attn": Read(mask=Block(), op=_ATTEND)}, **overrides})


def _cross(name="text", queries="video", **overrides) -> Array:
    return _within(name, reads={f"{name}_attn": Read(mask=Block(), op=_ATTEND, queries=queries)}, **overrides)


def test_a_cross_read_over_an_array_on_its_node_has_no_problems():
    assert state_declaration_problems(_StubModel(_within("video"), _cross())) == []


def test_a_cross_read_over_an_array_that_keeps_entries_has_no_problems():
    assert state_declaration_problems(_StubModel(_array("video", reads={"r": _read()}), _cross())) == []


def test_a_kept_cross_read_over_an_array_that_keeps_entries_has_no_problems():
    context = _array("context", reads={"context_attn": _read(mask=Bidirectional(), queries="kv")})
    assert state_declaration_problems(_StubModel(_array(reads={"r": _read()}), context)) == []


def test_a_bidirectional_read_needs_an_array_that_keeps_entries():
    problem = _one_problem(_within("vision", reads={"r": _read(mask=Bidirectional())}))
    assert "every read of an array with max_len 0 is a Block or BlockCausal read, and this one is Bidirectional" in (
        problem
    )


def _chunked(*arrays, chunkable=True) -> _StubModel:
    model = _StubModel(*arrays)
    model.get_chunking_policies = lambda: {"LLM": (ChunkingPolicy(walks=("prefill",), chunkable=chunkable),)}
    return model


@pytest.mark.parametrize("array, mask", [
    (_array(reads={"r": _read(mask=Bidirectional())}), "Bidirectional"),
    (_within("vision", reads={"r": _read(mask=Block())}), "Block"),
], ids=["kept", "within_step"])
def test_a_chunked_walk_cant_read_this_steps_adds_as_a_whole(array, mask):
    """Splitting a row's adds across steps changes what they see, with no error from any kernel."""
    problems = state_declaration_problems(_chunked(array))
    assert len(problems) == 1
    assert problems[0].startswith(f"Array {array.name!r}.reads['r']: {mask} on walk 'prefill'")
    assert "which a chunking policy splits across steps" in problems[0]


@pytest.mark.parametrize("array", [
    _array(reads={"r": _read(mask=Bidirectional())}),
    _within("vision", reads={"r": _read(mask=Block())}),
], ids=["kept", "within_step"])
def test_a_policy_that_doesnt_split_rows_can_read_this_steps_adds_as_a_whole(array):
    assert state_declaration_problems(_chunked(array, chunkable=False)) == []


def test_a_chunked_walk_reads_causally_and_another_nodes_reads_stay_free():
    causal = _array(reads={"r": _read()})
    vision = _within("vision", nodes={"vision"}, reads={"v": _read(mask=Block())})
    assert state_declaration_problems(_chunked(causal, vision)) == []


def test_a_chunked_walk_outside_a_reads_walks_is_free():
    array = _array(reads={"r": _read(mask=Bidirectional(), walks={"decode"})})
    assert state_declaration_problems(_chunked(array)) == []


_REBUILD = {
    "LLM": RebuildPolicy(walks=frozenset({"prefill"}), ids_input="text_inputs", sample_output="token", loop="loop"),
}


def _keyed(growth=False) -> dict:
    keys = PrefixKeys("text_inputs", ("prefill",), growth=growth)
    return {"kv": {"main": KVLabel(growth=(("decode", "loop"),), keys=keys)}}


@pytest.mark.parametrize("kwargs, cause", [
    ({"kv_labels": _keyed()}, "kv_labels()['kv']['main'] keys for prefix reuse"),
    ({"rebuild": _REBUILD}, "LLM's rebuild policy runs it again with the ids sampled after the prompt"),
], ids=["prefix_keys", "rebuild"])
def test_a_walk_a_prefix_hit_or_a_rebuild_regroups_cant_read_this_steps_adds_as_a_whole(kwargs, cause):
    """A hit can end inside one step's adds, and a rebuild runs the prompt again beside the ids sampled after it."""
    problem = _one_problem(_array(reads={"r": _read(mask=Bidirectional())}), **kwargs)
    assert problem.startswith("Array 'kv'.reads['r']: Bidirectional on walk 'prefill'") and cause in problem


@pytest.mark.parametrize("growth, refused", [(True, 1), (False, 0)])
def test_a_keyed_growth_walk_cant_read_this_steps_adds_as_a_whole(growth, refused):
    """A growth step can add several entries per row, and with growth its sampled ids extend the keys."""
    array = _array(reads={"p": _read(walks={"prefill"}), "d": _read(mask=Bidirectional(), walks={"decode"})})
    problems = state_declaration_problems(_StubModel(array, kv_labels=_keyed(growth)))
    assert len(problems) == refused
    assert all(problem.startswith("Array 'kv'.reads['d']: Bidirectional on walk 'decode'") for problem in problems)


@pytest.mark.parametrize("other, mask", [
    (_array("image_kv", reads={"o": _read(mask=Bidirectional())}), "Bidirectional"),
    (_within("vision", reads={"o": _read(mask=Block())}), "Block"),
], ids=["kept", "within_step"])
def test_another_arrays_read_on_a_keyed_node_cant_read_this_steps_adds_as_a_whole(other, mask):
    """A hit trims the step for every array on the node, and the keyed entries came from layers that read the rest."""
    problem = _one_problem(_array(reads={"r": _read()}), other, kv_labels=_keyed())
    assert problem.startswith(f"Array {other.name!r}.reads['o']: {mask} on walk 'prefill'")


def test_keyed_and_rebuilt_walks_read_causally_have_no_problems():
    model = _StubModel(_array(reads={"r": _read()}), kv_labels=_keyed(growth=True), rebuild=_REBUILD)
    assert state_declaration_problems(model) == []


def test_a_keyed_walk_whose_node_reads_another_tensor_is_left_to_each_request():
    """Bagel keys each image on prefill_vit by its digest, where its LLM reads the image's embeddings and not the keyed
    ids, so one item fills each step. The data worker checks each request's spans there instead."""
    keys = PrefixKeys("caption_ids", ("prefill",))
    model = _StubModel(_array(reads={"r": _read(mask=Bidirectional())}), kv_labels={"kv": {"main": KVLabel(keys=keys)}})
    assert state_declaration_problems(model) == [], "a keyed walk was refused where its node reads no keyed ids"


class _TwoNodes(_StubModel):
    """Runs its prefill on two nodes, as Bagel's CFG branches each run one."""

    def get_graph_walk_graphs(self):
        return {**super().get_graph_walk_graphs(), "prefill": Parallel(sections=[
            GraphNode(name="LLM", input_names=["text_inputs"], outputs=[]),
            GraphNode(name="LLM_cfg", input_names=["text_inputs"], outputs=[]),
        ])}


def test_a_refused_read_of_an_array_on_two_nodes_is_reported_once():
    array = _array(nodes={"LLM", "LLM_cfg"}, reads={"r": _read(mask=Bidirectional())})
    problems = state_declaration_problems(_TwoNodes(array, kv_labels=_keyed()))
    assert len(problems) == 1, f"one refusal per node of the array: {problems}"


@pytest.mark.parametrize("masks, refused", [
    ((Causal(), Bidirectional()), True),
    ((Causal(), Causal()), False),
], ids=["two_masks", "one_mask"])
def test_a_combined_walk_whose_walks_read_a_layer_with_two_masks_is_refused(masks, refused):
    """A combined step plans one causal flag per resource, and its rows each read by their own walk."""
    array = _array(reads={
        "attn": _read(mask=masks[0], walks={"prefill"}), "attn_image": _read(mask=masks[1], walks={"decode"}),
    })
    problems = state_declaration_problems(_StubModel(array, combined={"LLM": {"mixed": {"prefill", "decode"}}}))
    assert bool(problems) == refused, problems
    if refused:
        assert problems == [
            "Array 'kv': combined walk 'mixed' runs 'decode' through reads['attn_image'] (Bidirectional) and "
            "'prefill' through reads['attn'] (Causal) on layer 0; a combined step plans one mask per resource"
        ]


def test_a_combined_walk_whose_walks_read_different_layers_is_refused():
    """The step would read layer 2 for its 'decode' rows, whose walk has no read there."""
    array = _array(reads={
        "attn": _read(walks={"prefill"}), "attn_short": _read(walks={"decode"}, layers={0, 1}),
    })
    assert _one_problem(array, combined={"LLM": {"mixed": {"prefill", "decode"}}}) == (
        "Array 'kv': combined walk 'mixed' runs 'prefill', which reads layer 2, and 'decode', which doesn't; a "
        "combined step reads each layer for all its rows"
    )


@pytest.mark.parametrize("arrays, where, cause", [
    ((_cross(queries="nothing"),), "reads['text_attn'].queries", "'nothing' is not a declared array"),
    ((_within("video", nodes={"vision"}), _cross()), "reads['text_attn'].queries", "isn't on nodes ['LLM']"),
])
def test_a_cross_read_is_refused_naming_its_array_and_the_cause(arrays, where, cause):
    problem = _one_problem(*arrays)
    assert problem.startswith("Array 'text'.") and where in problem and cause in problem


def _queries() -> Array:
    return Array("video", nodes={"LLM"}, layers={0}, entry=Entry({}), max_len=0)


def test_an_array_with_no_reads_that_lays_out_a_cross_reads_queries_has_no_problems():
    assert state_declaration_problems(_StubModel(_cross(), _queries())) == []


def test_an_array_with_no_reads_must_lay_out_a_reads_queries():
    assert _one_problem(_queries()) == (
        "Array 'video'.reads: with max_len 0 and no reads, the array only lays out another read's queries, and no "
        "read's queries names 'video'"
    )


def _flag() -> Array:
    return Value("flags", nodes={"LLM"}, layers={0}, entry=Entry({}, host={"sent": bool}))


def test_a_value_of_host_fields_has_no_problems_on_a_node_without_prefix_keys():
    labels = {"kv": {"main": KVLabel()}}
    assert state_declaration_problems(_StubModel(_array(reads={"r": _read()}), _flag(), kv_labels=labels)) == []


def test_host_fields_are_refused_on_a_node_with_prefix_keys():
    labels = {"kv": {"main": KVLabel(keys=PrefixKeys("text_inputs", ("prefill",)))}}
    problem = _one_problem(_array(reads={"r": _read()}), _flag(), kv_labels=labels)
    assert problem.startswith("Array 'flags'.entry.host") and "prefix keys" in problem


def _plain_value(layers=frozenset({0})) -> Value:
    return Value("plain", nodes={"LLM"}, layers=layers, entry=Entry({"x": TensorType((2,), dtype=torch.float32)}))


def test_a_plain_value_has_no_problems_on_a_node_without_prefix_keys():
    labels = {"kv": {"main": KVLabel()}}
    assert state_declaration_problems(_StubModel(_array(reads={"r": _read()}), _plain_value(), kv_labels=labels)) == []


def test_a_plain_value_is_refused_on_a_node_with_prefix_keys():
    labels = {"kv": {"main": KVLabel(keys=PrefixKeys("text_inputs", ("prefill",)))}}
    problem = _one_problem(_array(reads={"r": _read()}), _plain_value(), kv_labels=labels)
    assert problem.startswith("Array 'plain': nodes ['LLM'] have prefix keys")
    assert "wouldn't restore its entry" in problem, "a plain field has no kernel to write mid-prefill snapshots"


def test_a_plain_value_each_prompt_rewrites_loads_on_a_node_with_prefix_keys():
    """A Value the step ending each prompt writes whole (MTP's draft seed) needs no snapshot: a hit skips only steps
    before that one."""
    labels = {"kv": {"main": KVLabel(keys=PrefixKeys("text_inputs", ("prefill",)))}}
    seed = Value("plain", nodes={"LLM"}, layers=frozenset({0}), prefill_rewrites=True,
                 entry=Entry({"x": TensorType((2,), dtype=torch.float32)}))
    assert state_declaration_problems(_StubModel(_array(reads={"r": _read()}), seed, kv_labels=labels)) == []


def test_a_gated_delta_net_with_no_causal_conv_is_refused_on_a_node_with_prefix_keys():
    """The rule comes from what the ops write, not the Value's kind: with no CausalConv the step writes conv itself, and
    a prefix hit would bring conv back as zeros."""
    labels = {"kv": {"main": KVLabel(keys=PrefixKeys("text_inputs", ("prefill",)))}}
    entry = Entry({
        "state": TensorType((2, 8, 8), dtype=torch.float32, shard=0),
        "conv": TensorType((48, 3), dtype=None, shard=0),
    })
    gated = Value("gdn", nodes={"LLM"}, layers={0}, entry=entry, updates={"d": GatedDeltaNet()})
    problem = _one_problem(_array(reads={"r": _read()}), gated, kv_labels=labels)
    assert problem.startswith("Array 'gdn': nodes ['LLM'] have prefix keys"), "a snapshot holds no field a step writes"


def test_a_plain_value_with_no_layers_is_refused():
    problem = _one_problem(_plain_value(layers=frozenset()))
    assert problem.startswith("Array 'plain'.layers is empty"), "nothing could read or write its fields"


def test_a_value_with_no_layers_has_no_problems():
    assert state_declaration_problems(_StubModel(_array(), _empty_value())) == []


def test_the_digest_tells_a_value_with_no_layers_from_one_with_a_layer():
    empty = _empty_value()
    with_layer = Value(empty.name, nodes=empty.nodes, layers={0}, entry=empty.entry, updates=empty.updates)
    assert declaration_digests([empty]) != declaration_digests([with_layer])


def test_the_digest_ignores_the_order_of_arrays_and_keys():
    a, b = _declarations()
    swapped = Array(a.name, nodes=a.nodes, layers=a.layers, entry=a.entry, max_len=a.max_len,
                    reads=dict(reversed(list(a.reads.items()))))
    assert declaration_digests([b, swapped]) == declaration_digests([a, b])


def test_a_mismatch_names_each_declaration_that_differs_or_one_side_lacks():
    a, b = _declarations()
    ours = declaration_digests([a, b])
    changed = declaration_digests([replace(a, max_len=a.max_len + 1), _sampler()])
    assert digest_mismatch(ours, declaration_digests([b, a]), here="worker w0", there="conductor") is None
    message = digest_mismatch(ours, changed, here="worker w0", there="conductor")
    assert message.startswith(
        "the worker w0 and the conductor declare different state: gdn (only on the worker w0), kv, s (only on the "
        "conductor)."
    ), message
    assert "get_worker_graphs" in message, "the message should say where a declaration that follows placement reads it"


def test_the_digests_cover_the_kernel_settings_since_a_pool_size_can_follow_the_deployment():
    a, b = _declarations()
    ours = declaration_digests([a, b], {"kv": {"max_num_pages": 64}})
    theirs = declaration_digests([a, b], {"kv": {"max_num_pages": 128}})
    message = digest_mismatch(ours, theirs, here="API server", there="conductor")
    assert message is not None and "declare different state: kernel_settings()." in message, message


def test_the_digests_take_a_ragged_backend_among_the_kernel_settings():
    a, b = _declarations()
    dense = declaration_digests([a, b], {"attn": {"backend": RaggedAttnBackend.DENSE}})
    auto = declaration_digests([a, b], {"attn": {"backend": RaggedAttnBackend.AUTO}})
    assert dense != auto, "a worker running another attention kernel would match the conductor"


def test_a_worker_whose_declarations_differ_from_the_conductors_fails_before_it_builds(monkeypatch):
    monkeypatch.setattr(engine_manager, "serving_resources", lambda *args: pytest.fail("built specs before the check"))
    model = SimpleNamespace(declare_state=lambda: [_sampler()], kernel_settings=dict)
    with pytest.raises(RuntimeError, match=r"the worker w0 and the conductor declare different state: s \(only on "
                                           r"the worker w0\)"):
        engine_manager.EngineManager.build(
            {"LLM"}, torch.device("cpu"), {}, None, SimpleNamespace(my_entity_id="w0"), model, None,
            conductor_digests={},
        )


def test_the_digest_matches_across_processes_with_different_hash_seeds():
    script = (
        "import sys; sys.path.insert(0, 'test/modular'); sys.path.insert(0, '.')\n"
        "from test_state_declaration_checks import _declarations\n"
        "from mstar.engine.state.analysis import declaration_digests\n"
        "print(declaration_digests(_declarations()))\n"
    )
    digests = {
        subprocess.run(
            [sys.executable, "-c", script], env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        for seed in ("0", "1", "2024")
    }
    assert digests == {str(declaration_digests(_declarations()))}, "the digest moved with PYTHONHASHSEED"


# Every model a port test builds on the CPU, by that test's own builder, Bagel placed by a CFG-parallel YAML. Each
# process digests them as startup does.
_PORTED_DIGESTS = """
import json, sys, tempfile
from pathlib import Path
import pytest
sys.path[:0] = ["test/modular", "."]
from mstar.engine.state.analysis import declaration_digests
from test_chatterbox_model import _make_model as chatterbox
from test_state_bagel_port import CFG_PARALLEL, _bagel
from test_state_chatterbox_port import VARIANTS
from test_state_diffusion_ports import MODELS as DIFFUSION, _ltx
from test_state_omni_port import _model as omni
from test_state_ports import QWEN3_5, _command_a_plus, _qwen3_5, _qwen3_5_vision
from test_state_read_ports import _ac, _canary, _masked, _pi05
from test_state_value_ports import MODELS
from test_state_whisper_port import GEOMETRY, _model as whisper
with pytest.MonkeyPatch.context() as monkeypatch:
    models = {name: build() for name, (build, _) in {**MODELS, **DIFFUSION}.items()}
    models |= {"ltx2_5": _ltx(), "pi05": _pi05(), "vjepa2_ac": _ac(), "vjepa2_masked": _masked(), "canary": _canary()}
    models |= {f"qwen3_5_{size}": _qwen3_5(**geometry) for size, geometry in QWEN3_5.items()}
    models["qwen3_5_vision"] = _qwen3_5_vision(monkeypatch)
    models["command_a_plus"] = _command_a_plus(Path(tempfile.mkdtemp()))
    models |= {"qwen3_omni": omni(), "bagel_cfg_parallel": _bagel(CFG_PARALLEL)}
    models |= {f"chatterbox_{variant}": chatterbox(variant) for variant in VARIANTS}
    models |= {name: whisper(name) for name in GEOMETRY}
    print(json.dumps({name: declaration_digests(m.declare_state(), m.kernel_settings()) for name, m in models.items()}))
"""


def test_every_port_tested_model_digests_alike_in_processes_with_different_hash_seeds():
    """Every process of a deployment builds its own declarations, and startup fails on any digest that differs from the
    conductor's. A set kept in its iteration order differs from one process to the next."""
    outputs = []
    for seed in ("0", "1"):
        done = subprocess.run([sys.executable, "-c", _PORTED_DIGESTS], env={**os.environ, "PYTHONHASHSEED": seed},
                              capture_output=True, text=True, check=False)
        assert done.returncode == 0, done.stderr[-2000:]
        outputs.append(json.loads(done.stdout))
    assert len(outputs[0]) == 30, f"the script built {sorted(outputs[0])}"
    assert outputs[0] == outputs[1], "a deployment of one of these models would fail its startup check"


@dataclass(frozen=True)
class _OtherMask(Mask):
    """Has no fields, as `Causal` has none, so only its class tells them apart."""

    uses_query_position = True
    sees_step_whole = False


_T = TensorType((4, 8), dtype=None, shard=0)
_READ = Read(mask=Causal(), op=_ATTEND)
_FIELD_CHANGES = {
    "mask class": _array(reads={"r": Read(mask=_OtherMask(), op=_ATTEND)}),
    "name": _array("kv2", reads={"r": _READ}),
    "nodes": _array(nodes={"vision"}, reads={"r": _READ}),
    "layers": _array(layers={0, 1, 3}, reads={"r": _READ}),
    "max_len": _array(max_len=17, reads={"r": _READ}),
    "rewritable": _array(rewritable=True, reads={"r": _READ}),
    "read key": _array(reads={"s": _READ}),
    "no reads": _array(),
    "mask": _array(reads={"r": Read(mask=Window(4), op=_ATTEND)}),
    "window size": _array(reads={"r": Read(mask=Window(5), op=_ATTEND)}),
    "op": _array(reads={"r": Read(mask=Causal(), op=Attend(q_heads=4))}),
    "no op": _array(reads={"r": Read(mask=Causal())}),
    "read layers": _array(reads={"r": Read(mask=Causal(), op=_ATTEND, layers={0})}),
    "other read layers": _array(reads={"r": Read(mask=Causal(), op=_ATTEND, layers={1})}),
    "read walks": _array(reads={"r": Read(mask=Causal(), op=_ATTEND, walks={"decode"})}),
    "other read walks": _array(reads={"r": Read(mask=Causal(), op=_ATTEND, walks={"prefill"})}),
    "tensor shape": _array(entry=KVEntry(heads=4, head_dim=16), reads={"r": _READ}),
    "tensor dtype": _array(entry=Entry({"k": TensorType((4, 8), dtype=torch.bfloat16, shard=0), "v": _T}),
                           reads={"r": Read(mask=Causal())}),
    "tensor shard": _array(entry=Entry({"k": TensorType((4, 8), dtype=None), "v": _T}),
                           reads={"r": Read(mask=Causal())}),
    "tensor name": _array(entry=Entry({"k": _T, "w": _T}), reads={"r": Read(mask=Causal())}),
    "labels": _array(labels={"main", "cfg"}, reads={"r": _READ}),
    "a block read": _array(max_len=0, reads={"r": Read(mask=Block(), op=_ATTEND)}),
    "an unpacked block read": _array(max_len=0, reads={"r": Read(mask=Block(), op=_ATTEND, packed=False)}),
    "a segmented read": _array(max_len=0, reads={"r": Read(mask=Block(), op=_ATTEND, packed=False, segmented=True)}),
    "a cross read": _array(max_len=0, reads={"r": Read(mask=Block(), op=_ATTEND, queries="video")}),
    "a counter": _array(positions=Positions(), reads={"r": _READ}),
    "a rope": _array(positions=Positions(rope=Rope()), reads={"r": _READ}),
    **{
        f"rope {field}": _array(positions=Positions(rope=Rope(**{field: value})), reads={"r": _READ})
        for field, value in (
            ("theta", 5.0), ("rotary_dim", 8), ("interleave", True), ("scale", 2.0), ("low_freq_factor", 1.0),
            ("high_freq_factor", 4.0), ("old_context_len", 8192), ("dtype", torch.bfloat16),
            ("table_dtype", torch.float32),
        )
    },
}


def test_every_field_change_moves_the_digest():
    [base] = declaration_digests([_array(reads={"r": _READ})]).values()
    digests = {name: next(iter(declaration_digests([array]).values())) for name, array in _FIELD_CHANGES.items()}
    assert all(digest != base for digest in digests.values()), [n for n, d in digests.items() if d == base]
    assert len(set(digests.values())) == len(digests), "two changes landed on one digest"


@pytest.mark.parametrize("host", [{"done": bool}, {"done": int}, {"sent": bool}, {"done": tuple[bool, ...]},
                                  {"done": Tuple[int, ...]}])
def test_a_host_field_change_moves_the_digest(host):
    def value(fields):
        return Value("v", nodes={"LLM"}, layers={0}, entry=Entry({}, host=fields))

    assert declaration_digests([value({})]) != declaration_digests([value(host)])
    assert declaration_digests([value(host)]) == declaration_digests([value(dict(host))])


def _sampler(**overrides) -> Sampler:
    return Sampler("s", **{"nodes": {"LLM"}, "vocab_size": 8, **overrides})


@pytest.mark.parametrize("changed", [
    _sampler(nodes={"vision"}), _sampler(vocab_size=9), _sampler(penalty=False), _sampler(min_p=True),
    _sampler(eos_ids=(1,)), _sampler(draws=2),
])
def test_a_sampler_field_change_moves_the_digest(changed):
    assert declaration_digests([_sampler()]) != declaration_digests([changed])


@pytest.mark.parametrize("first, second", [
    (CausalConv(), CausalConv(activation=None)),
    (GatedDeltaNet(), GatedDeltaNet(qk_l2norm=False)),
    (GatedDeltaNet(), GatedDeltaNet(scale=0.5)),
    (CausalConv(), GatedDeltaNet()),
])
def test_an_update_field_change_moves_the_digest(first, second):
    entry = Entry({
        "state": TensorType((4, 8, 8), dtype=torch.float32), "conv": TensorType((32, 3), dtype=None),
    })

    def value(update):
        return Value("gdn", nodes={"LLM"}, layers={0}, entry=entry, updates={"u": update})
    assert declaration_digests([value(first)]) != declaration_digests([value(second)])


def test_a_rebuild_leaves_a_whole_step_read_on_a_walk_that_takes_no_ids():
    """A rebuild reruns its steps as they ran, and only a walk that reads the ids input takes the ids sampled since.
    Bagel's image walks read their adds as a whole and take no ids."""
    rebuild = {"LLM": RebuildPolicy(
        walks=frozenset({"prefill", "decode"}), ids_input="text_inputs", sample_output="token", loop="loop",
    )}
    array = _array(reads={"p": _read(walks={"prefill"}), "d": _read(mask=Bidirectional(), walks={"decode"})})
    assert state_declaration_problems(_StubModel(array, rebuild=rebuild)) == [], (
        "a walk whose rebuild rows take no sampled ids was refused"
    )


def test_a_block_read_needs_max_len_zero_also_when_unbounded():
    problem = _one_problem(_array(max_len=None, reads={"r": _read(mask=Block())}))
    assert problem.startswith("Array 'kv'.reads['r'].mask") and "max_len is None" in problem, problem


def test_positions_are_allowed_on_an_unbounded_array():
    unbounded = _array(max_len=None, positions=Positions(), reads={"r": _read(mask=Window(4), packed=False)})
    assert state_declaration_problems(_StubModel(unbounded)) == [], "an unbounded array keeps entries and counts them"


def test_an_unbounded_array_digests_alike_in_two_processes():
    """A None that read as 0, or digested by its id, would stop every server at the digest check."""
    script = (
        "import sys; sys.path.insert(0, 'test/modular'); "
        "from test_state_declaration_checks import _unbounded_digests; print(_unbounded_digests())"
    )
    other = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True).stdout.strip()
    assert other == str(_unbounded_digests()), "two processes digest one unbounded array differently"
    assert _unbounded_digests() != declaration_digests([_array(max_len=0)]), "None and 0 digest alike"


def _unbounded_digests() -> dict[str, str]:
    return declaration_digests([_array(max_len=None, reads={"r": _read(mask=Window(4), packed=False)})])


def test_the_digest_takes_an_unbounded_array_s_start_lengths():
    """Two processes that take their voices' lengths apart would size their bounded KVs apart."""
    def started(lengths: range) -> Array:
        return Array(
            "enc_kv", nodes={"LLM"}, layers={0}, max_len=None, entry=KVEntry(heads=2, head_dim=4),
            reads={"enc": Read(mask=Bidirectional(kept_window=True), op=Attend(q_heads=2), packed=False)},
            start_lengths=lengths, kept_windows={"enc": KeptWindow(1, window=2, grows="sink")},
        )

    assert declaration_digests([started(range(2, 5))]) != declaration_digests([started(range(2, 6))]), (
        "the conductor would take a worker with other start lengths for its own"
    )
