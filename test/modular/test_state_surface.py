"""The state contract only grows once it is released, and this snapshot is how a pull request shows that.

Every model written against the contract relies on its names, fields and defaults, so renaming a field or changing a
default breaks models outside this repo with no error of their own. Any change to the surface fails here. A new name, or
a new keyword field whose default keeps every declaration's meaning, adds lines to the snapshot and passes. Any other
change has to edit or remove a line of the snapshot to pass, which the pull request's diff shows.
"""

from __future__ import annotations

import inspect
import sys
from collections.abc import Mapping
from enum import Enum

sys.path.insert(0, ".")

import pytest

from mstar.engine import state
from mstar.engine.state.adapters import (
    BoundedHandle,
    LatentHandle,
    PagedArrayHandle,
    RingHandle,
    ValueHandle,
    WithinStepHandle,
)
from mstar.engine.state.calls import ArrayHandle

# Today's types the surface re-exports, and a NamedTuple, whose fields stay positional.
_POSITIONAL = {"LongRoPE", "PagedLatentTarget", "PagedNHDTarget", "Segment", "ShortConvAddress", "SlotLease", "Span"}
# The calls take the handle first, then what every call names, and only then keywords.
_CALLS = {
    "add_read", "at_last_token", "causal_conv", "gated_delta_net", "gather", "host", "kimi_delta", "last_sampled",
    "mamba2", "openable", "position", "positions", "rope", "sample", "scatter", "settle", "short_conv",
    "short_conv_address", "split_range", "verify",
}
# Each public name's parameters as ``[name, kind, default]``. A dataclass's parameters are its fields.
# a frozenset of `KVFormatName` members, as `_default` renders one
_PLAIN_FORMATS = (
    "frozenset({KVFormatName.BFLOAT16, KVFormatName.FLOAT16, KVFormatName.FLOAT32, KVFormatName.FLOAT64})"
)

SNAPSHOT = {
    "Array": [
        ["name", "POSITIONAL_OR_KEYWORD", None],
        ["nodes", "KEYWORD_ONLY", None],
        ["layers", "KEYWORD_ONLY", None],
        ["entry", "KEYWORD_ONLY", None],
        ["max_len", "KEYWORD_ONLY", None],
        ["reads", "KEYWORD_ONLY", '{}'],
        ["updates", "KEYWORD_ONLY", '{}'],
        ["rewritable", "KEYWORD_ONLY", 'False'],
        ["labels", "KEYWORD_ONLY", "frozenset({'main'})"],
        ["positions", "KEYWORD_ONLY", 'None'],
        ["start_lengths", "KEYWORD_ONLY", 'None'],
        ["kept_windows", "KEYWORD_ONLY", '{}'],
        ["verify_span", "KEYWORD_ONLY", '1'],
        ["verify_past_end", "KEYWORD_ONLY", 'False'],
        ["largest", "KEYWORD_ONLY", '{}'],
        ["lookahead", "KEYWORD_ONLY", 'None'],
        ["prefill_rewrites", "KEYWORD_ONLY", 'False'],
    ],
    "ArrayStep": [
        ["segments", "KEYWORD_ONLY", 'None'],
        ["keep", "KEYWORD_ONLY", 'True'],
        ["forks", "KEYWORD_ONLY", '()'],
        ["placeholders", "KEYWORD_ONLY", 'frozenset()'],
        ["eager_add", "KEYWORD_ONLY", 'False'],
        ["fixed_layout", "KEYWORD_ONLY", 'False'],
        ["advance", "KEYWORD_ONLY", 'None'],
        ["position_ids", "KEYWORD_ONLY", 'None'],
        ["host", "KEYWORD_ONLY", '{}'],
        ["starts", "KEYWORD_ONLY", '{}'],
        ["verify", "KEYWORD_ONLY", 'False'],
    ],
    "Attend": [
        ["q_heads", "POSITIONAL_OR_KEYWORD", None],
        ["scale", "KEYWORD_ONLY", 'None'],
        ["position_bias", "KEYWORD_ONLY", 'None'],
        ["sinks", "KEYWORD_ONLY", 'False'],
        ["gate", "KEYWORD_ONLY", 'False'],
    ],
    "Bidirectional": [
        ["kept_window", "KEYWORD_ONLY", 'False'],
        ["whole_pages", "KEYWORD_ONLY", 'False'],
        ["last_first", "KEYWORD_ONLY", 'False'],
    ],
    "Block": [],
    "BlockCausal": [
        ["size", "POSITIONAL_OR_KEYWORD", None],
    ],
    "Causal": [],
    "CausalConv": [
        ["activation", "KEYWORD_ONLY", "'silu'"],
    ],
    "DraftBlock": [
        ["hide_last", "KEYWORD_ONLY", None],
        ["window", "KEYWORD_ONLY", 'None'],
    ],
    "Entry": [
        ["tensors", "POSITIONAL_OR_KEYWORD", None],
        ["host", "KEYWORD_ONLY", '{}'],
    ],
    "Fork": [
        ["src", "KEYWORD_ONLY", None],
        ["dst", "KEYWORD_ONLY", None],
        ["at", "KEYWORD_ONLY", None],
        ["rows", "KEYWORD_ONLY", 'None'],
    ],
    "FrameWindow": [
        ["tokens", "POSITIONAL_OR_KEYWORD", None],
        ["frames", "KEYWORD_ONLY", None],
        ["stride", "KEYWORD_ONLY", '1'],
    ],
    "GatedDeltaNet": [
        ["qk_l2norm", "KEYWORD_ONLY", 'True'],
        ["scale", "KEYWORD_ONLY", 'None'],
    ],
    "KPoolTopK": [
        ["count", "POSITIONAL_OR_KEYWORD", None],
        ["heads", "KEYWORD_ONLY", None],
        ["pool", "KEYWORD_ONLY", None],
    ],
    "KVEntry": [
        ["heads", "KEYWORD_ONLY", None],
        ["head_dim", "KEYWORD_ONLY", None],
        ["dtype", "KEYWORD_ONLY", 'None'],
    ],
    "KVFormatName": [
        ["FLOAT16", "MEMBER", "'float16'"],
        ["BFLOAT16", "MEMBER", "'bfloat16'"],
        ["FLOAT32", "MEMBER", "'float32'"],
        ["FLOAT64", "MEMBER", "'float64'"],
    ],
    "KeptWindow": [
        ["sink", "POSITIONAL_OR_KEYWORD", None],
        ["window", "KEYWORD_ONLY", None],
        ["grows", "KEYWORD_ONLY", 'None'],
    ],
    "KimiDelta": [
        ["lower_bound", "KEYWORD_ONLY", None],
        ["full_rank_gate", "KEYWORD_ONLY", 'False'],
    ],
    "KimiDeltaWeights": [
        ["conv", "KEYWORD_ONLY", None],
        ["a_log", "KEYWORD_ONLY", None],
        ["dt_bias", "KEYWORD_ONLY", None],
        ["f_b", "KEYWORD_ONLY", None],
        ["g_b", "KEYWORD_ONLY", 'None'],
        ["norm_weight", "KEYWORD_ONLY", 'None'],
        ["norm_eps", "KEYWORD_ONLY", '1e-05'],
    ],
    "LatentAttend": [
        ["q_heads", "POSITIONAL_OR_KEYWORD", None],
        ["scale", "KEYWORD_ONLY", None],
    ],
    "LatentEntry": [
        ["rank", "KEYWORD_ONLY", None],
        ["rope_dim", "KEYWORD_ONLY", None],
        ["dtype", "KEYWORD_ONLY", 'None'],
    ],
    "Layout": [
        ["spans", "KEYWORD_ONLY", '()'],
        ["growth", "KEYWORD_ONLY", '()'],
        ["scratch", "KEYWORD_ONLY", '0'],
        ["max_growth", "KEYWORD_ONLY", 'None'],
        ["kept_windows", "KEYWORD_ONLY", '{}'],
        ["sizes", "KEYWORD_ONLY", '{}'],
    ],
    "Mamba2": [
        ["time_step_limit", "KEYWORD_ONLY", '(0.0, inf)'],
    ],
    "LongRoPE": [
        ["short_factor", "POSITIONAL_OR_KEYWORD", None],
        ["long_factor", "POSITIONAL_OR_KEYWORD", None],
        ["original_max_position_embeddings", "POSITIONAL_OR_KEYWORD", None],
        ["max_position_embeddings", "POSITIONAL_OR_KEYWORD", None],
    ],
    "PagedFormat": [
        ["kv_formats", "KEYWORD_ONLY", _PLAIN_FORMATS],
        ["devices", "KEYWORD_ONLY", 'None'],
    ],
    "PagedLatent": [
        ["kv_formats", "KEYWORD_ONLY", _PLAIN_FORMATS],
        ["devices", "KEYWORD_ONLY", 'None'],
        ["rope_table", "KEYWORD_ONLY", 'False'],
    ],
    "PagedLatentTarget": [
        ["cache", "POSITIONAL_OR_KEYWORD", None],
        ["page_of_token", "POSITIONAL_OR_KEYWORD", None],
        ["slot_of_token", "POSITIONAL_OR_KEYWORD", None],
        ["count", "POSITIONAL_OR_KEYWORD", None],
        ["rope_table", "POSITIONAL_OR_KEYWORD", None],
    ],
    "PagedNHD": [
        ["kv_formats", "KEYWORD_ONLY", _PLAIN_FORMATS],
        ["devices", "KEYWORD_ONLY", 'None'],
    ],
    "PagedNHDTarget": [
        ["cache", "POSITIONAL_OR_KEYWORD", None],
        ["page_of_token", "POSITIONAL_OR_KEYWORD", None],
        ["slot_of_token", "POSITIONAL_OR_KEYWORD", None],
        ["count", "POSITIONAL_OR_KEYWORD", None],
    ],
    "Positions": [
        ["rope", "KEYWORD_ONLY", 'None'],
    ],
    "Reached": [
        ["fields", "POSITIONAL_OR_KEYWORD", None],
        ["row_offsets", "KEYWORD_ONLY", None],
    ],
    "Read": [
        ["mask", "KEYWORD_ONLY", None],
        ["op", "KEYWORD_ONLY", 'None'],
        ["layers", "KEYWORD_ONLY", 'None'],
        ["walks", "KEYWORD_ONLY", 'None'],
        ["queries", "KEYWORD_ONLY", 'None'],
        ["packed", "KEYWORD_ONLY", 'True'],
        ["segmented", "KEYWORD_ONLY", 'False'],
        ["scratch_only", "KEYWORD_ONLY", 'False'],
    ],
    "Rope": [
        ["theta", "KEYWORD_ONLY", '10000.0'],
        ["rotary_dim", "KEYWORD_ONLY", 'None'],
        ["interleave", "KEYWORD_ONLY", 'False'],
        ["scale", "KEYWORD_ONLY", '1.0'],
        ["low_freq_factor", "KEYWORD_ONLY", 'None'],
        ["high_freq_factor", "KEYWORD_ONLY", 'None'],
        ["old_context_len", "KEYWORD_ONLY", 'None'],
        ["dtype", "KEYWORD_ONLY", 'None'],
        ["table_dtype", "KEYWORD_ONLY", 'None'],
        ["longrope", "KEYWORD_ONLY", 'None'],
    ],
    "RowTensors": [
        ["fields", "POSITIONAL_OR_KEYWORD", None],
    ],
    "SampleSettings": [
        ["temperature", "KEYWORD_ONLY", '0.6'],
        ["top_k", "KEYWORD_ONLY", '0'],
        ["top_p", "KEYWORD_ONLY", '1.0'],
        ["min_p", "KEYWORD_ONLY", '0.0'],
        ["repetition_penalty", "KEYWORD_ONLY", '1.0'],
        ["repetition_window", "KEYWORD_ONLY", '0'],
        ["penalize_prompt", "KEYWORD_ONLY", 'True'],
        ["min_tokens", "KEYWORD_ONLY", '0'],
        ["ignore_eos", "KEYWORD_ONLY", 'False'],
        ["top_p_first", "KEYWORD_ONLY", 'False'],
        ["top_p_min_keep", "KEYWORD_ONLY", '1'],
        ["return_logprobs", "KEYWORD_ONLY", 'False'],
        ["logprobs_mode", "KEYWORD_ONLY", "'raw'"],
    ],
    "SampleStep": [
        ["apply_penalty", "KEYWORD_ONLY", 'True'],
        ["apply_filters", "KEYWORD_ONLY", 'True'],
        ["prompt_tokens", "KEYWORD_ONLY", '{}'],
        ["kept_rows", "KEYWORD_ONLY", 'None'],
    ],
    "Sampler": [
        ["name", "POSITIONAL_OR_KEYWORD", None],
        ["nodes", "KEYWORD_ONLY", None],
        ["vocab_size", "KEYWORD_ONLY", None],
        ["penalty", "KEYWORD_ONLY", 'True'],
        ["min_p", "KEYWORD_ONLY", 'False'],
        ["eos_ids", "KEYWORD_ONLY", '()'],
        ["draws", "KEYWORD_ONLY", '1'],
        ["repetition_window", "KEYWORD_ONLY", '0'],
        ["top_p_first", "KEYWORD_ONLY", 'False'],
        ["verify", "KEYWORD_ONLY", '0'],
        ["unfiltered_lean", "KEYWORD_ONLY", 'False'],
    ],
    "Segment": [
        ["request_id", "POSITIONAL_OR_KEYWORD", None],
        ["label", "POSITIONAL_OR_KEYWORD", None],
        ["span", "POSITIONAL_OR_KEYWORD", None],
    ],
    "Selected": [
        ["of", "POSITIONAL_OR_KEYWORD", None],
    ],
    "SeqShard": [
        ["name", "POSITIONAL_OR_KEYWORD", None],
        ["nodes", "KEYWORD_ONLY", None],
        ["labels", "KEYWORD_ONLY", "frozenset({'main'})"],
        ["walks", "KEYWORD_ONLY", 'None'],
        ["exchange", "KEYWORD_ONLY", "'auto'"],
        ["independent", "KEYWORD_ONLY", 'False'],
    ],
    "ShortConv": [
        ["kernel", "KEYWORD_ONLY", None],
        ["writes_snapshots", "KEYWORD_ONLY", 'False'],
    ],
    "ShortConvAddress": [
        ["pos", "POSITIONAL_OR_KEYWORD", None],
        ["seq_idx", "POSITIONAL_OR_KEYWORD", None],
        ["query_start", "POSITIONAL_OR_KEYWORD", None],
        ["block_table", "POSITIONAL_OR_KEYWORD", None],
        ["slot_mapping", "POSITIONAL_OR_KEYWORD", None],
        ["tail", "POSITIONAL_OR_KEYWORD", None],
        ["padding", "POSITIONAL_OR_KEYWORD", None],
    ],
    "Size": [
        ["name", "POSITIONAL_OR_KEYWORD", None],
        ["scale", "KEYWORD_ONLY", '1'],
    ],
    "SlotLease": [
        ["slot", "POSITIONAL_OR_KEYWORD", None],
        ["bucket", "POSITIONAL_OR_KEYWORD", None],
    ],
    "Span": [
        ["kind", "POSITIONAL_OR_KEYWORD", None],
        ["walk", "POSITIONAL_OR_KEYWORD", None],
        ["length", "POSITIONAL_OR_KEYWORD", None],
        ["advance", "POSITIONAL_OR_KEYWORD", None],
        ["source", "POSITIONAL_OR_KEYWORD", None],
        ["params", "POSITIONAL_OR_KEYWORD", '()'],
        ["scratch", "POSITIONAL_OR_KEYWORD", '0'],
        ["opens_step", "POSITIONAL_OR_KEYWORD", 'True'],
    ],
    "TensorType": [
        ["shape", "POSITIONAL_OR_KEYWORD", None],
        ["dtype", "KEYWORD_ONLY", None],
        ["shard", "KEYWORD_ONLY", 'None'],
    ],
    "TopK": [
        ["count", "POSITIONAL_OR_KEYWORD", None],
        ["heads", "KEYWORD_ONLY", None],
    ],
    "Value": [
        ["name", "POSITIONAL_OR_KEYWORD", None],
        ["nodes", "KEYWORD_ONLY", None],
        ["layers", "KEYWORD_ONLY", None],
        ["entry", "KEYWORD_ONLY", None],
        ["updates", "KEYWORD_ONLY", '{}'],
        ["verify_span", "KEYWORD_ONLY", '1'],
        ["largest", "KEYWORD_ONLY", '{}'],
        ["prefill_rewrites", "KEYWORD_ONLY", 'False'],
    ],
    "Window": [
        ["size", "POSITIONAL_OR_KEYWORD", None],
    ],
    "add_read": [
        ["h", "POSITIONAL_OR_KEYWORD", None],
        ["layer", "POSITIONAL_OR_KEYWORD", None],
        ["q", "POSITIONAL_OR_KEYWORD", 'None'],
        ["keep", "KEYWORD_ONLY", 'None'],
        ["keywords", "VAR_KEYWORD", None],
    ],
    "at_last_token": [
        ["h", "POSITIONAL_OR_KEYWORD", None],
        ["x", "POSITIONAL_OR_KEYWORD", None],
        ["label", "KEYWORD_ONLY", 'None'],
    ],
    "causal_conv": [
        ["h", "POSITIONAL_OR_KEYWORD", None],
        ["layer", "POSITIONAL_OR_KEYWORD", None],
        ["x", "POSITIONAL_OR_KEYWORD", None],
        ["weight", "KEYWORD_ONLY", None],
        ["bias", "KEYWORD_ONLY", 'None'],
    ],
    "gated_delta_net": [
        ["h", "POSITIONAL_OR_KEYWORD", None],
        ["layer", "POSITIONAL_OR_KEYWORD", None],
        ["q", "POSITIONAL_OR_KEYWORD", None],
        ["k", "POSITIONAL_OR_KEYWORD", None],
        ["v", "POSITIONAL_OR_KEYWORD", None],
        ["a", "POSITIONAL_OR_KEYWORD", None],
        ["b", "POSITIONAL_OR_KEYWORD", None],
        ["a_log", "POSITIONAL_OR_KEYWORD", None],
        ["dt_bias", "POSITIONAL_OR_KEYWORD", None],
    ],
    "gather": [
        ["h", "POSITIONAL_OR_KEYWORD", None],
        ["xs", "VAR_POSITIONAL", None],
        ["dim", "KEYWORD_ONLY", "None"],
    ],
    "host": [
        ["h", "POSITIONAL_OR_KEYWORD", None],
        ["request", "POSITIONAL_OR_KEYWORD", None],
        ["label", "POSITIONAL_OR_KEYWORD", None],
        ["layer", "POSITIONAL_OR_KEYWORD", None],
    ],
    "kimi_delta": [
        ["h", "POSITIONAL_OR_KEYWORD", None],
        ["layer", "POSITIONAL_OR_KEYWORD", None],
        ["qkv", "POSITIONAL_OR_KEYWORD", None],
        ["g", "POSITIONAL_OR_KEYWORD", None],
        ["beta", "POSITIONAL_OR_KEYWORD", None],
        ["weights", "POSITIONAL_OR_KEYWORD", None],
        ["gate", "KEYWORD_ONLY", 'None'],
    ],
    "last_sampled": [
        ["s", "POSITIONAL_OR_KEYWORD", None],
    ],
    "mamba2": [
        ["h", "POSITIONAL_OR_KEYWORD", None],
        ["layer", "POSITIONAL_OR_KEYWORD", None],
        ["x", "POSITIONAL_OR_KEYWORD", None],
        ["dt", "POSITIONAL_OR_KEYWORD", None],
        ["b", "POSITIONAL_OR_KEYWORD", None],
        ["c", "POSITIONAL_OR_KEYWORD", None],
        ["a_log", "POSITIONAL_OR_KEYWORD", None],
        ["d", "POSITIONAL_OR_KEYWORD", None],
        ["dt_bias", "POSITIONAL_OR_KEYWORD", None],
    ],
    "openable": [
        ["h", "POSITIONAL_OR_KEYWORD", None],
    ],
    "position": [
        ["h", "POSITIONAL_OR_KEYWORD", None],
        ["rid_handle", "POSITIONAL_OR_KEYWORD", None],
        ["label", "POSITIONAL_OR_KEYWORD", None],
    ],
    "positions": [
        ["h", "POSITIONAL_OR_KEYWORD", None],
    ],
    "rope": [
        ["h", "POSITIONAL_OR_KEYWORD", None],
        ["q", "POSITIONAL_OR_KEYWORD", None],
        ["k", "POSITIONAL_OR_KEYWORD", None],
        ["at", "KEYWORD_ONLY", "None"],
    ],
    "state_op": [
        ["adds", "KEYWORD_ONLY", "()"],
        ["writes", "KEYWORD_ONLY", "()"],
        ["reads", "KEYWORD_ONLY", "()"],
        ["mutates", "KEYWORD_ONLY", "()"],
        ["formats", "KEYWORD_ONLY", None],
        ["reference", "KEYWORD_ONLY", None],
    ],
    "sample": [
        ["s", "POSITIONAL_OR_KEYWORD", None],
        ["logits", "POSITIONAL_OR_KEYWORD", None],
    ],
    "scatter": [
        ["h", "POSITIONAL_OR_KEYWORD", None],
        ["xs", "VAR_POSITIONAL", None],
        ["dim", "KEYWORD_ONLY", "None"],
    ],
    "selects": [
        ["h", "POSITIONAL_OR_KEYWORD", None],
    ],
    "settle": [
        ["h", "POSITIONAL_OR_KEYWORD", None],
        ["kept", "POSITIONAL_OR_KEYWORD", None],
    ],
    "short_conv": [
        ["h", "POSITIONAL_OR_KEYWORD", None],
        ["layer", "POSITIONAL_OR_KEYWORD", None],
    ],
    "short_conv_address": [
        ["h", "POSITIONAL_OR_KEYWORD", None],
        ["pos", "POSITIONAL_OR_KEYWORD", None],
        ["span", "KEYWORD_ONLY", "None"],
        ["last", "KEYWORD_ONLY", "None"],
    ],
    "short_conv_store_tail": [
        ["cache", "POSITIONAL_OR_KEYWORD", None],
        ["x", "KEYWORD_ONLY", None],
        ["tail", "KEYWORD_ONLY", None],
        ["offset", "KEYWORD_ONLY", None],
        ["width", "KEYWORD_ONLY", None],
    ],
    "split_range": [
        ["h", "POSITIONAL_OR_KEYWORD", None],
    ],
    "verify": [
        ["s", "POSITIONAL_OR_KEYWORD", None],
        ["logits", "POSITIONAL_OR_KEYWORD", None],
        ["drafts", "POSITIONAL_OR_KEYWORD", None],
        ["draft_logits", "KEYWORD_ONLY", 'None'],
    ],
}


HANDLE_SNAPSHOT = {
    "add": [
        ["self", "POSITIONAL_OR_KEYWORD", None],
        ["layer", "POSITIONAL_OR_KEYWORD", None],
        ["keep", "KEYWORD_ONLY", "None"],
        ["fields", "VAR_KEYWORD", None],
    ],
    "read": [
        ["self", "POSITIONAL_OR_KEYWORD", None],
        ["layer", "POSITIONAL_OR_KEYWORD", None],
        ["q", "POSITIONAL_OR_KEYWORD", "None"],
        ["mask_args", "VAR_KEYWORD", None],
    ],
    "write": [
        ["self", "POSITIONAL_OR_KEYWORD", None],
        ["layer", "POSITIONAL_OR_KEYWORD", None],
        ["at", "KEYWORD_ONLY", "None"],
        ["fields", "VAR_KEYWORD", None],
    ],
}


def _default(parameter: inspect.Parameter) -> str | None:
    if parameter.default is inspect.Parameter.empty:
        return None
    if isinstance(parameter.default, frozenset) and parameter.default:
        # sorted, since a set iterates in an order that changes with each process's hash seed
        return "frozenset({" + ", ".join(sorted(map(_member, parameter.default))) + "})"
    # the type of a mapping is engine-private, so renaming it isn't a change to the surface
    return repr(dict(parameter.default) if isinstance(parameter.default, Mapping) else parameter.default)


def _member(value) -> str:
    return f"{type(value).__name__}.{value.name}" if isinstance(value, Enum) else repr(value)


def _surface() -> dict[str, list[list[str | None]]]:
    return {
        name: (
            # an enum's surface is its members
            [[member.name, "MEMBER", repr(member.value)] for member in obj]
            if isinstance(obj := getattr(state, name), type) and issubclass(obj, Enum)
            else [[p.name, p.kind.name, _default(p)] for p in inspect.signature(obj).parameters.values()]
        )
        for name in sorted(state.__all__)
    }


def test_all_is_exactly_the_frozen_surface():
    assert sorted(state.__all__) == sorted(SNAPSHOT)


def test_the_surface_equals_the_snapshot():
    assert _surface() == SNAPSHOT, "an addition updates SNAPSHOT, and a change in meaning comes as a new name"


@pytest.mark.parametrize(
    "handle", [ArrayHandle, PagedArrayHandle, ValueHandle, WithinStepHandle, BoundedHandle, RingHandle, LatentHandle],
)
def test_a_handles_calls_equal_the_snapshot(handle):
    surface = {
        name: [[p.name, p.kind.name, _default(p)] for p in inspect.signature(getattr(handle, name)).parameters.values()]
        for name in HANDLE_SNAPSHOT
    }
    assert surface == HANDLE_SNAPSHOT, "`add`, `read` and `write` are the surface a layer calls"


def test_set_start_equals_the_snapshot():
    surface = [[p.name, p.kind.name, _default(p)] for p in inspect.signature(ArrayHandle.set_start).parameters.values()]
    assert surface == [
        ["self", "POSITIONAL_OR_KEYWORD", None], ["start", "POSITIONAL_OR_KEYWORD", None],
    ], "`set_start` is the call a submodule makes at bind for a Value's start state"


def test_every_field_after_the_first_is_keyword_only():
    positional = {
        name: [p[0] for p in params[1:] if p[1] not in ("KEYWORD_ONLY", "MEMBER")]
        for name, params in _surface().items() if name not in _POSITIONAL | _CALLS
    }
    assert not any(positional.values()), positional
