"""The engine owns a drafter's share of its node's steps (`drafter_step`, from `engine_step`): on each prompt and
verify step, the drafter's own resources' steps (`VerifyNode.prefill_steps` / `verify_steps`) and the loop-back
state it stores through the node's sampler step (`carry_writes` / `verify_writes`). The target declares none of
it. Checked for every drafter on the CPU harness's real engine load: DSpark, EAGLE-3 and a draft model on Qwen3."""
from __future__ import annotations

import dataclasses
import json

import pytest
import torch
from qwen3_cpu import engine as qwen3_engine
from qwen3_cpu import make_model, patch_cpu, write_checkpoints

from mstar.engine.resources.attn.config import AttentionStep
from mstar.engine.resources.draft.drafter import DRAFT_CARRY, DRAFT_KEEP_FIRST, carry_writes, verify_writes
from mstar.engine.resources.step import Segment, StepContext
from mstar.engine.state.adapters import state_steps
from mstar.model.submodule_base import ARNodeInputs, engine_step

DRAFT_MODEL = dict(architectures=["Qwen3ForCausalLM"], model_type="qwen3", hidden_size=32, num_hidden_layers=2,
                   num_attention_heads=4, num_key_value_heads=2, head_dim=16, intermediate_size=48, vocab_size=97,
                   rms_norm_eps=1e-6, rope_theta=10_000.0, max_position_embeddings=512, tie_word_embeddings=True,
                   torch_dtype="float32", use_sliding_window=False)
# the speculators format, at the CPU target's sizes
EAGLE3 = {"architectures": ["Eagle3Speculator"], "speculators_model_type": "eagle3", "draft_vocab_size": 97,
          "eagle_aux_hidden_state_layer_ids": [0, 1, 2], "norm_before_residual": False, "torch_dtype": "float32",
          "transformer_layer_config": {
              "hidden_size": 32, "intermediate_size": 48, "num_attention_heads": 4, "num_key_value_heads": 2,
              "num_hidden_layers": 1, "head_dim": 16, "rms_norm_eps": 1e-6, "rope_theta": 10_000.0, "vocab_size": 97,
          }}


def _qwen3_engine(tmp_path, monkeypatch, method: str):
    patch_cpu(monkeypatch)
    target, dspark = write_checkpoints(tmp_path)
    if method == "dspark":
        return qwen3_engine(make_model(target, {"method": "dspark", "model": str(dspark), "num_draft_tokens": 3}))
    draft = tmp_path / method
    draft.mkdir()
    (draft / "config.json").write_text(json.dumps(DRAFT_MODEL if method == "draft_model" else EAGLE3))
    return qwen3_engine(make_model(target, {"method": method, "model": str(draft), "num_draft_tokens": 3}))


def _old_step(declared, sampler: str, writes, own, lag, walk: str, verify_walk: str):
    """The step a target declared itself before the engine owned the drafter's share: its verify step's attentions
    on their verify kernels and its sampler on one row a request, its sampler step listing the writes, the
    drafter's steps after its own, the lag copied in by the engine. ``declared`` is the target's step with its
    state expanded (Qwen3 declares its state), whose handles the step keeps."""
    steps = dict(declared.steps)
    if walk == verify_walk:
        steps.update((key, dataclasses.replace(value, verify=True)) for key, value in steps.items()
                     if isinstance(value, AttentionStep))
        rows = [Segment(seg.request_id, seg.label, 1) for seg in declared.segments]
        steps[sampler] = dataclasses.replace(steps[sampler], segments=rows)
    steps = {**steps, sampler: dataclasses.replace(steps[sampler], loopback_writes=writes),
             **{key: dataclasses.replace(value) for key, value in own.items()}}
    if lag is not None and walk == lag.walk:
        for key, value in ((lag.kv_key, {lag.layer_set: lag.lag}), (lag.pos_key, lag.lag), (lag.attn_key, lag.lag)):
            steps[key] = dataclasses.replace(steps[key], lag=value)
    old = dataclasses.replace(declared, steps=steps)
    old.set_state_handles(declared.state_handles)
    return old


def _walk_kwargs(draft, walk: str) -> dict:
    n = draft.decl.config.block if walk == draft.walk else 3
    return dict(graph_walk=walk, request_ids=[1, 2], per_request_info={},
                inputs=[ARNodeInputs(input_ids=torch.tensor([5] * n), input_seq_len=n)] * 2)


@pytest.mark.parametrize("method", ["dspark", "eagle3", "draft_model"])
def test_each_walks_step_is_the_one_its_target_declared_before_and_the_target_declares_no_share(
    tmp_path, monkeypatch, method,
):
    eng = _qwen3_engine(tmp_path, monkeypatch, method)
    (node, draft), = eng._drafts.items()
    decl, sub, sampler = draft.decl, eng._submodules[node].submodule, draft.sampler_key
    walks = {walk: (decl.prefill_steps, carry_writes(decl.needs)) for walk in draft.token_stop.prefill_walks}
    walks[draft.walk] = (decl.verify_steps, verify_writes(decl.needs))
    for walk, (own, writes) in walks.items():
        kwargs = _walk_kwargs(draft, walk)
        declared = state_steps(sub.declare_step(**kwargs), sub.state_handles, graph_walk=walk)
        step = engine_step(sub, **kwargs)
        assert not declared.steps.keys() & own.keys(), walk
        assert declared.steps[sampler].loopback_writes == frozenset(), walk
        old = _old_step(declared, sampler, writes, own, draft.lag, walk, draft.walk)
        assert list(step.steps) == list(old.steps) and step == old, walk
    if method == "draft_model":
        # a lagged drafter's keep flag, which only a verify step sets
        assert walks[draft.walk][1] == {DRAFT_CARRY, DRAFT_KEEP_FIRST}


@pytest.mark.parametrize("method", ["dspark", "eagle3", "draft_model"])
def test_the_engine_binds_a_lagged_drafter_one_pass_selector_over_its_nodes_resources(tmp_path, monkeypatch, method):
    """A lagged drafter (the draft model) selects its passes through the selector the engine binds when it loads
    the node (`DrafterShare.select_pass`), over the KV, positions and attention the lag names among the node's
    resources; every verify step hands the drafter that one (`test_draft_lag`). It is the function `pass_selector`
    built at load, not a callable that builds one per call. A drafter with no lag gets none."""
    from mstar.engine.resources.draft import drafter as drafter_mod

    built, build = [], drafter_mod.pass_selector
    monkeypatch.setattr(drafter_mod, "pass_selector", lambda *args: built.append(build(*args)) or built[-1])
    eng = _qwen3_engine(tmp_path, monkeypatch, method)
    (node, draft), = eng._drafts.items()
    share = eng._submodules[node].submodule.drafter_share
    if method != "draft_model":
        assert draft.lag is None and share.select_pass is None and not built
        return
    assert built == [share.select_pass]
    lag, resources = draft.lag, eng._submodules[node].resources
    selected = {key: [] for key in (lag.kv_key, lag.pos_key, lag.attn_key)}
    for key, passes in selected.items():
        # the CPU harness's attention (`qwen3_cpu.CPUPagedAttention`) defines no select_pass of its own
        monkeypatch.setattr(resources[key], "select_pass", passes.append, raising=False)
    share.select_pass(1)
    share.select_pass(None)
    assert selected == {key: [1, None] for key in selected}


@pytest.mark.parametrize("method", ["dspark", "eagle3"])
def test_a_pre_plans_key_is_the_real_steps_on_a_prompt_walk(tmp_path, monkeypatch, method):
    """The runner matches a staged pre-plan to the step that runs by its key, every resource's segments
    included: both are declared through `engine_step`, so the sampler step's rows are the same in both.
    EAGLE-3 stores a carry, so its sampler step is the one `drafter_step` replaced with its writes."""
    eng = _qwen3_engine(tmp_path, monkeypatch, method)
    (node, draft), = eng._drafts.items()
    sub = eng._submodules[node].submodule
    keys = []
    for preplan in (True, False):
        step = engine_step(sub, **_walk_kwargs(draft, "prefill_text"))
        step.set_ctx(StepContext(request_ids=(1, 2), graph_walk="prefill_text", slot=0, capture=False,
                                 is_preplan=preplan))
        keys.append(eng._runner._step_key(step))
    assert keys[0] == keys[1]
    assert dict(keys[0][-1])[draft.sampler_key] == tuple(step.segments)
    assert bool(step.steps[draft.sampler_key].loopback_writes) == (method == "eagle3")


def test_a_target_that_declares_its_drafters_step_itself_is_refused(tmp_path, monkeypatch):
    eng = _qwen3_engine(tmp_path, monkeypatch, "dspark")
    (node, draft), = eng._drafts.items()
    sub = eng._submodules[node].submodule
    real = sub.declare_step

    def doubled(*args, **kwargs):
        step = real(*args, **kwargs)
        return type(step)(segments=step.segments, steps={**step.steps, **draft.decl.verify_steps})

    sub.declare_step = doubled
    block = draft.decl.config.block
    with pytest.raises(RuntimeError, match="its drafter's steps, which the engine adds"):
        engine_step(sub, graph_walk=draft.walk, request_ids=[1],
                    inputs=[ARNodeInputs(input_ids=torch.tensor([5] * block), input_seq_len=block)])
