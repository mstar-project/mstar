"""A drafter declared through the state contract (`Draft`) builds what the draft package builds for one by hand.

A `Draft` holds what the model knows: the node, its KV array, its sampler, the walk it verifies on, the input
kinds and the target's geometry, all plain values. The drafter, its checkpoint, ``k`` and the mode are the
deployment's draft block, which the model parses once (`Model.draft_config`). Under it the adapter takes the
drafter's declaration from the model (`Model.drafter`), joins it to the specs the arrays build
(`drafter_resources`) and declares the verify node (`VerifyNode`); the engine marks the verify walk's attentions and
its one-row sampler (`drafter_step`), which a node on the contract can't declare.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from types import SimpleNamespace

sys.path.insert(0, ".")

import pytest

pytest.importorskip("triton")

from mstar.engine.resources.attn.config import AttentionStep  # noqa: E402
from mstar.engine.resources.draft.config import DraftConfig  # noqa: E402
from mstar.engine.resources.draft.drafter import (  # noqa: E402
    ChunkBoundary,
    DrafterDecl,
    DrafterNeeds,
    ModelGeometry,
    VerifyNode,
    drafter_resources,
)
from mstar.engine.resources.draft.node import DrafterShare, drafter_step  # noqa: E402
from mstar.engine.resources.kv.config import KVSpec, KVStep  # noqa: E402
from mstar.engine.resources.position.config import PositionStep  # noqa: E402
from mstar.engine.resources.sampler.config import SamplerSpec, SamplerStep  # noqa: E402
from mstar.engine.resources.step import Segment, SubmoduleStep  # noqa: E402
from mstar.engine.state import Array, Attend, Causal, Draft, KVEntry, Positions, Read, Rope, Sampler  # noqa: E402
from mstar.engine.state.adapters import build_specs, node_resources, verify_node  # noqa: E402
from mstar.engine.state.analysis import declaration_digests, state_declaration_problems  # noqa: E402
from mstar.model.base import Model  # noqa: E402

NODE, K = "LLM", 3
WALKS = ("prefill", "decode")


class _Decl(DrafterDecl):
    """A drafter with no layers in the pool and one step of its own on each walk."""

    needs = DrafterNeeds(chunk_boundary=ChunkBoundary.NONE)

    def node_resources(self, nodes):
        return []

    def prefill_steps(self):
        return {"own": KVStep()}

    def verify_steps(self):
        return {"own": PositionStep()}


def _config(k: int = K) -> DraftConfig:
    return DraftConfig.parse({"method": "dspark", "model": "toy", "num_draft_tokens": k})


def _arrays() -> list:
    return [
        Array(
            "kv_cache", nodes={NODE}, layers=frozenset(range(4)), entry=KVEntry(heads=2, head_dim=16), max_len=256,
            positions=Positions(rope=Rope(theta=10_000.0)), reads={"attn": Read(mask=Causal(), op=Attend(q_heads=4))},
        ),
        Sampler("sampler", nodes={NODE}, vocab_size=97, penalty=True),
    ]


def _draft(**overrides) -> Draft:
    fields = dict(nodes={NODE}, array="kv_cache", sampler="sampler", walk="decode", num_layers=6, hidden_size=32)
    return Draft("draft", **{**fields, **overrides})


def _model(declarations, config: DraftConfig | None = None) -> SimpleNamespace:
    """A model declaring ``declarations``, deployed with ``config`` as its draft block (the toy's by default)."""
    config = _config() if config is None else config
    return SimpleNamespace(
        declare_state=lambda: declarations, kernel_settings=lambda: {}, get_combined_graph_walks=lambda: {},
        get_node_resources=lambda: [], draft_node_fields=lambda draft: {"token_stop": "stop"},
        draft_config=lambda: config, drafter=_Decl,
        get_graph_walk_graphs=lambda: {walk: SimpleNamespace(get_nodes=lambda: [NODE]) for walk in WALKS},
        kv_labels=lambda: {}, get_chunking_policies=lambda: {}, rebuild_policies=lambda: {},
    )


def _undeployed(declarations) -> SimpleNamespace:
    """``declarations`` on a deployment with no draft block."""
    model = _model(declarations)
    model.draft_config = lambda: None
    return model


def test_a_drafts_specs_are_the_draft_packages_over_the_declared_ones():
    specs = node_resources(_model([*_arrays(), _draft()]))
    expected = drafter_resources(build_specs(_arrays()), _Decl(), {NODE}, _config())
    assert specs == expected
    kv = next(spec for spec in specs if isinstance(spec, KVSpec))
    sampler = next(spec for spec in specs if isinstance(spec, SamplerSpec))
    assert kv.draft_slack == _config().kv_slack and sampler.verifies and not sampler.enable_repetition_penalty


def test_without_a_draft_the_specs_are_the_arrays_alone():
    specs = node_resources(_model(_arrays()))
    assert specs == build_specs(_arrays())
    assert not next(spec for spec in specs if isinstance(spec, SamplerSpec)).verifies


def test_a_declared_draft_without_a_draft_block_does_nothing():
    """The model declares what it can draft on; the deployment's block alone turns it on."""
    model = _undeployed([*_arrays(), _draft()])
    assert node_resources(model) == build_specs(_arrays())
    assert Model.declared_verify_nodes(model) == []


def test_the_verify_node_reads_the_targets_geometry_off_the_declarations():
    declarations = [*_arrays(), _draft()]
    node = verify_node(declarations[-1], declarations, _Decl(), _config(), token_stop="stop")
    # the target's depth is declared: on a hybrid model the KV array holds only some of its layers
    assert node == VerifyNode(
        NODE, "decode", _config(), _Decl.needs, token_stop="stop",
        target=ModelGeometry(num_layers=6, num_kv_heads=2, head_dim=16, hidden_size=32, vocab_size=97),
        prefill_steps={"own": KVStep()}, verify_steps={"own": PositionStep()},
    )


def test_the_drafters_checkpoint_dir_reaches_the_verify_node():
    """The prefix-cache root reads the directory the model resolved the drafter's checkpoint to."""
    decl = _Decl()
    decl.checkpoint_dir = "/drafter"
    declarations = [*_arrays(), _draft()]
    node = verify_node(declarations[-1], declarations, decl, _config(), token_stop="stop")
    assert node.checkpoint_dir == "/drafter"


def test_a_model_declares_its_verify_nodes_by_its_drafts_under_its_draft_block():
    config = _config(k=5)
    model = _model([*_arrays(), _draft()], config)
    (node,) = Model.declared_verify_nodes(model)
    assert node.node == NODE and node.token_stop == "stop" and node.config is config
    assert Model.declared_verify_nodes(_model(_arrays())) == []


def test_a_model_that_drafts_nothing_never_reads_its_declarations_for_it():
    """The default `verify_nodes` is `declared_verify_nodes`, which reads no declaration without a draft block:
    a model that doesn't draft keeps its startup path."""
    def unread():
        raise AssertionError("verify_nodes read the declarations")

    model = SimpleNamespace(declare_state=unread, draft_config=lambda: None)
    model.declared_verify_nodes = lambda: Model.declared_verify_nodes(model)
    assert Model.verify_nodes(model) == []


def test_the_default_verify_nodes_are_the_declared_ones():
    """One gate: a model whose draft block gives it drafter specs also declares their VerifyNode."""
    model = _model([*_arrays(), _draft()])
    model.declared_verify_nodes = lambda: Model.declared_verify_nodes(model)
    (node,) = Model.verify_nodes(model)
    assert node.node == NODE and node.config == _config()


def test_a_draft_is_a_value_the_digests_read():
    """Every field is a plain value, so two processes that build it digest it alike."""
    digest = declaration_digests([_draft()])["draft"]
    assert digest == declaration_digests([_draft()])["draft"]
    assert digest != declaration_digests([_draft(num_layers=7)])["draft"]
    assert hash(_draft()) == hash(_draft()) and _draft() == _draft()
    json.dumps(digest)


def test_a_draft_holds_no_deployment_setting():
    """The drafter, its checkpoint, k and the mode come from the draft block alone, so a declaration can't
    disagree with it."""
    for name in ("method", "model", "checkpoint", "num_draft_tokens", "mode", "dtype"):
        with pytest.raises(TypeError):
            _draft(**{name: None})


def test_a_draft_names_what_its_node_declares():
    assert state_declaration_problems(_model([*_arrays(), _draft()])) == []
    problems = state_declaration_problems(_model([*_arrays(), _draft(array="kv", sampler="other", walk="verify")]))
    assert [p.split(":")[0] for p in problems] == ["Draft 'draft'.array", "Draft 'draft'.sampler", "Draft 'draft'.walk"]


def test_a_drafting_node_whose_kv_declares_a_verify_span_is_refused():
    """The engine's take-back gives a verifying node's KV back, so a paged array that also declared a verify span
    would have its lengths moved twice (the state contract's settle beside the ledger's take-back)."""
    kv, sampler = _arrays()
    problems = state_declaration_problems(_model([replace(kv, verify_span=K + 1), sampler, _draft()]))
    assert any("'kv_cache' declares verify_span" in p and "take-back" in p for p in problems), problems


@pytest.mark.parametrize("fields, message", [
    (dict(nodes={NODE, "other"}), "must name one node"),
    (dict(hidden_size=0), "hidden_size must be a positive int"),
    (dict(num_layers=True), "num_layers must be a positive int"),
])
def test_a_draft_refuses_a_shape_it_cant_serve(fields, message):
    with pytest.raises(ValueError, match=message):
        _draft(**fields)


def _share(**given) -> DrafterShare:
    """A share with ``given``, and every other field the engine binds empty."""
    return DrafterShare(**{
        name: given.get(name, frozenset() if name.endswith("writes") else {})
        for name in DrafterShare._fields if name not in DrafterShare._field_defaults
    })._replace(**{name: value for name, value in given.items() if name in DrafterShare._field_defaults})


SHARE = _share(
    verify_walk="decode", sampler_key="sampler", num_draft_tokens=K, prompt_walks=frozenset({"prefill"}),
    prompt_steps={}, verify_steps={"own": PositionStep()},
)


def _step(sampler=SamplerStep(apply_penalty=False), attention=AttentionStep(causal=True)) -> SubmoduleStep:
    return SubmoduleStep(
        segments=[Segment(1, "main", K + 1), Segment(2, "main", K + 1)],
        steps={"kv_cache": KVStep(), "attn": attention, "sampler": sampler, "rope": PositionStep()},
    )


ROWS = [Segment(1, "main", 1), Segment(2, "main", 1)]


def test_a_verify_step_runs_its_attention_on_the_verify_kernel_and_samples_a_row_a_request():
    declared = _step()
    step = drafter_step(declared, "decode", SHARE)
    assert step.steps["attn"] == replace(declared.steps["attn"], verify=True)
    assert step.steps["sampler"] == replace(declared.steps["sampler"], segments=ROWS)
    assert step.steps["kv_cache"] == declared.steps["kv_cache"] and step.steps["own"].segments == declared.segments


def test_a_prompt_step_and_a_node_without_a_drafter_are_left_alone():
    plain = _step()
    assert drafter_step(plain, "prefill", SHARE).steps["attn"] == plain.steps["attn"]
    assert drafter_step(plain, "decode", None) is plain


def test_what_a_node_on_resources_declares_itself_stands():
    declared = _step(SamplerStep(apply_penalty=False, segments=ROWS), AttentionStep(causal=True, verify=True))
    step = drafter_step(declared, "decode", SHARE)
    assert step.steps["attn"] == declared.steps["attn"] and step.steps["sampler"] == declared.steps["sampler"]
