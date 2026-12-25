"""Qwen3 with a DSpark drafter, verified synchronously on the state contract, and plain Qwen3, on the real `Engine`
with a tiny random target and drafter on the CPU (`qwen3_dspark_cpu`).

Greedy parity: whatever the drafts, a drafting node's reply is plain greedy's, checked against the target recomputed
densely in float64 at a top-2 margin no rounding reaches. A random drafter rarely guesses right, so the parity cases
wrap the real ``propose`` (its scratch adds and draft-block reads still run) and propose the target's own continuation,
spoiled from a chosen draft on: an always-rejecting drafter, an always-accepting one, and every accepted count between.
The drafts themselves are checked against DSpark recomputed densely from the target's taps.
"""
from __future__ import annotations

import collections
import json
import sys

import pytest
import torch

sys.path.insert(0, ".")

from qwen3_dspark_cpu import (  # noqa: E402
    MARGIN,
    MASK,
    STOP,
    VOCAB,
    Driver,
    build_node,
    decode,
    engine,
    forced_drafts,
    make_model,
    patch_cpu,
    reference_drafts,
    reference_greedy,
    write_checkpoints,
)

from mstar.model.multimodal_decoder import MIXED_SPLIT  # noqa: E402

PROMPTS = {1: [5, 9, 2, 7, 11, 3], 2: [17], 3: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]}
MAX = 14


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    patch_cpu(monkeypatch)


@pytest.fixture
def ckpt(tmp_path):
    return write_checkpoints(tmp_path)


def _references(target, max_tokens=MAX, extra=6, prompts=PROMPTS):
    """Each prompt and its plain greedy continuation past the budget, recomputed densely, every compared token's
    margin asserted."""
    lm = build_node(make_model(target)).model
    refs = {}
    for rid, prompt in prompts.items():
        margins: list[float] = []
        reply = reference_greedy(lm, prompt, max_tokens + extra, margins)
        assert min(margins[:max_tokens]) > MARGIN, (rid, min(margins))
        refs[rid] = prompt + reply
    return refs


def _replies(refs, max_tokens=MAX, prompts=PROMPTS):
    """Each reference's reply as the budget and the stop id cut it."""
    out = {}
    for rid, prompt in prompts.items():
        reply = refs[rid][len(prompt):][:max_tokens]
        out[rid] = reply[: reply.index(STOP) + 1] if STOP in reply else reply
    return out


# ── plain Qwen3 on the harness ──


def test_without_a_draft_block_it_is_plain_qwen3(ckpt):
    target, _ = ckpt
    model = make_model(target)
    assert model.drafter is None
    out, _ = decode(model, PROMPTS, MAX)
    assert out == _replies(_references(target))


# ── greedy parity ──


@pytest.mark.parametrize("k", [1, 3, 4])
@pytest.mark.parametrize("first_wrong", ["all", None, 0, 1, 2])
@pytest.mark.parametrize("batched", [True, False])
def test_greedy_output_is_plain_greedy_whatever_the_drafts(ckpt, k, first_wrong, batched):
    """``all``: every draft spoiled, a drafter that is always rejected. None: none is, one that is always accepted.
    Else drafts ``first_wrong`` on are spoiled, so every step accepts exactly that many. A step whose block runs past
    the budget accepts what fits."""
    if isinstance(first_wrong, int) and first_wrong >= k:
        pytest.skip("no such draft")
    target, dspark = ckpt
    refs = _references(target)
    spoil = {"all": lambda j: True, None: lambda j: False}.get(first_wrong, lambda j: j >= first_wrong)
    out, driver = decode(make_model(target, dspark, k), PROMPTS, MAX, batched=batched,
                         prepare=forced_drafts(refs, spoil))
    assert out == _replies(refs)
    want = {"all": 0, None: k}.get(first_wrong, first_wrong)
    accepted = collections.Counter(driver.accepted)
    assert set(accepted) <= set(range(want + 1)), accepted
    # only a row's last step, cut by its budget, accepts fewer
    assert accepted[want] >= len(driver.accepted) - len(PROMPTS), accepted


def test_a_chat_dropped_before_every_step_writes_the_same_reply(ckpt):
    """Its rebuild writes the prompt and the tokens its runs emitted, for the target and the drafter. The last of its
    three drafts is always wrong, so each run ends inside its block."""
    target, dspark = ckpt
    refs = _references(target)
    rid, prompt = next(iter(PROMPTS.items()))
    model = make_model(target, dspark, 3)
    eng, sub = engine(model)
    driver = Driver(eng, model)
    forced_drafts(refs, lambda j: j == 2)(sub, driver)
    driver.add(rid, prompt, MAX)
    driver.prefill([rid])
    stopped = False
    while not stopped:
        driver.rebuild(rid)
        stopped = driver.step([rid])[rid]
    assert driver.out[rid] == _replies(refs)[rid]
    assert set(driver.accepted[:-1]) == {2}, "every run was a whole block or one token"


@pytest.mark.parametrize("mode", ["synchronous", "asynchronous"])
@pytest.mark.parametrize("shares", [False, True], ids=["own", "targets"])
def test_the_real_drafter_decodes_plain_greedy(ckpt, shares, mode):
    """Asynchronous here is its node on the host's plan: no capture keeps the sampler's slot masters, so a row reads
    its anchor routed and the engine never plans a step ahead (`test_qwen3_dspark_device.py` runs it captured).
    ``targets``: the drafter holds the target's embedding and head matrices, as DeepSeek's Qwen3-8B drafter loads."""
    target, dspark = ckpt
    model = make_model(target, dspark, 3, mode)
    sub = build_node(model)
    if shares:
        weights = _drafter_weights(sub.drafter, extra=_targets(sub.model))
        sub.drafter.load_weights(iter(weights.items()), set(weights), target=sub.model)
        assert sub.drafter.backbone.lm_head is sub.model.lm_head
    out, driver = decode(model, PROMPTS, MAX, sub=sub)
    assert out == _replies(_references(target))
    assert driver.accepted
    # the engine knows the node's verify walk is scheduled ahead, and with nothing captured never sets its lag
    cut = driver.eng._verify_cuts["LLM"]
    assert cut.ahead == (mode == "asynchronous")
    assert cut.runs and all(run.lag == 1 for run in cut.runs)


def test_a_stop_id_inside_a_block_ends_the_reply_there(tmp_path):
    """The stop id is the reference's fourth token: an always-accepting drafter of k = 4 drafts past it in the first
    verify step, and the cut ends the reply on it."""
    target, dspark = write_checkpoints(tmp_path)
    prompt = PROMPTS[1]
    reply = _references(target, prompts={1: prompt})[1][len(prompt):]
    stop = reply[3]
    assert stop not in reply[:3] and stop != STOP
    target, dspark = write_checkpoints(tmp_path, target={"eos_token_id": stop})
    out, driver = decode(make_model(target, dspark, 4), {1: prompt}, MAX,
                         prepare=forced_drafts({1: prompt + reply}))
    assert out[1] == reply[:4]
    assert driver.accepted == [4], "the block emitted past the stop and was cut"


@pytest.mark.parametrize("max_tokens", [2, 5, 6, 7])
def test_the_budget_cuts_a_block_to_what_the_reply_has_left(ckpt, max_tokens):
    target, dspark = ckpt
    refs = _references(target, max_tokens=max_tokens)
    out, _ = decode(make_model(target, dspark, 4), PROMPTS, max_tokens, prepare=forced_drafts(refs))
    want = _replies(refs, max_tokens)
    assert out == want
    assert all(len(reply) == max_tokens for rid, reply in want.items() if STOP not in reply)


# ── what DSpark drafts ──


@pytest.mark.parametrize("spoil", ["every2", "none"])
def test_dspark_drafts_what_a_dense_recomputation_drafts(ckpt, spoil):
    """Every verify step's real drafts are DSpark recomputed densely from the target's taps over the kept tokens: so
    the prompt's and each block's context adds, the settle of rejected rows on the drafter's layers, the hidden last
    row of the block and the Markov head each compute what DSpark computes."""
    target, dspark = ckpt
    refs = _references(target)
    record: list = []
    rule = {"every2": lambda j: j % 2 == 1, "none": lambda j: False}[spoil]
    model = make_model(target, dspark, 3)
    prompts = {1: PROMPTS[1], 3: PROMPTS[3]}
    out, driver = decode(model, prompts, 12, prepare=forced_drafts(refs, rule, record))
    lm, drafter = driver.sub.model, driver.sub.drafter
    checked = 0
    for rids, ats, drafts in record:
        for row, (rid, at) in enumerate(zip(rids, ats, strict=True)):
            margins: list[float] = []
            want = reference_drafts(lm, drafter, prompts[rid] + out[rid], at, margins)
            if min(margins) > MARGIN:
                assert want == drafts[row].tolist(), (rid, at)
                checked += 1
    assert checked >= 6


# ── the drafter's layers in the target's array ──


def test_the_drafters_layers_follow_the_targets_in_one_array(ckpt):
    from mstar.engine.state import ArrayStep, DraftBlock, SampleStep

    target, dspark = ckpt
    model = make_model(target, dspark, 3)
    kv, sampler = model.declare_state()
    assert kv.layers == frozenset(range(3 + 2)) and kv.verify_span == 4
    assert kv.reads["attn"].layers == frozenset(range(3))
    draft = kv.reads["draft"]
    assert draft.layers == frozenset({3, 4}) and draft.mask == DraftBlock(hide_last=1) and draft.scratch_only
    assert draft.walks == frozenset({"decode"})
    assert sampler.verify == 3 and not sampler.penalty
    sub = build_node(model)
    assert [layer.self_attn.layer.item() for layer in sub.drafter.backbone.layers] == [3, 4]
    assert all(layer.self_attn.keep is False for layer in sub.drafter.backbone.layers)
    inputs = sub.prepare_inputs("decode", None, {"text_inputs": [torch.tensor([5])]})
    step = sub.declare_step("decode", [1, 2], [inputs] * 2)
    assert [s.span for s in step.segments] == [4, 4]
    assert step.state["kv_cache"] == ArrayStep(verify=True)
    assert step.state["sampler"] == SampleStep(apply_penalty=False)


def test_plain_qwen3_declares_what_it_did(ckpt):
    target, _ = ckpt
    model = make_model(target)
    kv, sampler = model.declare_state()
    assert kv.layers == frozenset(range(3)) and kv.verify_span == 1 and set(kv.reads) == {"attn"}
    assert sampler.verify == 0 and sampler.penalty
    assert model.kernel_settings() == {"attn": {"splits": (MIXED_SPLIT,)}}
    assert model.extra_checkpoints() == ()


def test_drafting_turns_off_mixed_steps_combined_walks_and_async_planning(ckpt):
    from mstar.graph.base import GraphNode, Loop

    target, dspark = ckpt
    plain, drafting = make_model(target), make_model(target, dspark, 3)
    assert drafting.kernel_settings() == {"attn": {"splits": ()}}
    assert drafting.get_combined_graph_walks() == {} and plain.get_combined_graph_walks()
    for model, scheduled in ((plain, True), (drafting, False)):
        for walk in model.get_graph_walk_graphs().values():
            node = walk.section if isinstance(walk, Loop) else walk
            assert isinstance(node, GraphNode) and node.enable_async_scheduling is scheduled
    sub = build_node(drafting)
    # its verify walk runs on resident tables wherever its attention reads a whole block a row off them
    assert sub.device_loopback is None and sub.resident_walks() == frozenset({"decode"})
    assert sub.token_stop.verify_walk == "decode" and not sub.token_stop.runtime_check


def test_a_drafting_model_declares_the_rebuild_policy_it_has_without_a_drafter(ckpt):
    target, dspark = ckpt
    policies = make_model(target, dspark, 3).rebuild_policies()
    assert policies == make_model(target).rebuild_policies() != {}, "a full pool could never drop a drafting request"


def test_asynchronous_drafting_plans_ahead_reading_each_anchor_on_the_device_and_routing_each_run(ckpt):
    from mstar.graph.base import Loop

    target, dspark = ckpt
    model = make_model(target, dspark, 3, "asynchronous")
    for walk in model.get_graph_walk_graphs().values():
        assert (walk.section if isinstance(walk, Loop) else walk).enable_async_scheduling
    sub = build_node(model)
    assert sub.device_loopback is not None and sub.device_loopback.covers("decode")
    # the run goes to the host for the engine's cut; only the next anchor stays on the device
    assert sub.device_loopback_signals("decode") == frozenset() and sub.inline_signals("decode") == {}
    # where the sampler keeps no slot masters (no capture) a row brings its anchor routed
    sub.reads_loopback = lambda walk: False
    assert sub.uniform_row_inputs("decode", has_loopback=True) is None
    sub.reads_loopback = lambda walk: True
    row = sub.uniform_row_inputs("decode", has_loopback=True)
    assert row.input_ids is None and row.input_seq_len == 4
    looped = sub.prepare_inputs("decode", None, {"text_inputs": []}, has_loopback=True)
    assert looped.input_ids is None and looped.input_seq_len == 4
    routed = sub.prepare_inputs("decode", None, {"text_inputs": [torch.tensor([7, 8, 9])]}, has_loopback=False)
    assert routed.input_ids.tolist() == [9] and routed.input_seq_len == 4


def test_auto_drafting_is_built_asynchronous_and_lets_the_engine_plan_each_step_once_the_last_is_cut(ckpt):
    """``mode: auto`` is sized and captured as asynchronous in every process, its rows reading each anchor on the
    device; only its node lets the engine fall back to synchronous verify where it can't plan ahead
    (`test_verify_ahead.py`, and on a device `test_qwen3_dspark_device.py`)."""
    from mstar.graph.base import Loop

    target, dspark = ckpt
    auto, ahead = make_model(target, dspark, 3, "auto"), make_model(target, dspark, 3, "asynchronous")
    assert auto.asynchronous and auto.get_loop_caps(max_output_tokens=10) == ahead.get_loop_caps(max_output_tokens=10)
    for walk in auto.get_graph_walk_graphs().values():
        assert (walk.section if isinstance(walk, Loop) else walk).enable_async_scheduling
    sub = build_node(auto)
    assert sub.device_loopback is not None and sub.device_loopback.covers("decode")
    assert sub.verify_ahead_optional
    for model in (ahead, make_model(target, dspark, 3)):
        assert not build_node(model).verify_ahead_optional


def test_a_verify_step_leaves_k_positions_of_room_under_the_context(ckpt):
    """The loop's cap leaves the block's k scratch positions past the reply's budget inside the context."""
    target, dspark = ckpt
    plain, drafting = make_model(target), make_model(target, dspark, 3)
    assert drafting.get_loop_caps(max_output_tokens=10) == {
        loop: cap + 3 for loop, cap in plain.get_loop_caps(max_output_tokens=10).items()
    }
    # a one-token reply ends at its prompt step, so a prompt k short of the context still fits
    assert drafting.get_loop_caps(max_output_tokens=1) == plain.get_loop_caps(max_output_tokens=1)
    # planned ahead, one more block can run past the reply's end before its cut is known
    ahead = make_model(target, dspark, 3, "asynchronous")
    assert ahead.get_loop_caps(max_output_tokens=10) == {
        loop: cap + 7 for loop, cap in plain.get_loop_caps(max_output_tokens=10).items()
    }
    # A budget of the whole context is in the loop's bound, which the conductor refuses a cap past (a 400) before it
    # fits an unasked budget to the room the KV pool has: the scratch is room, not a bound on the reply.
    from mstar.graph.base import Loop

    whole = plain.config.max_position_embeddings
    for model in (plain, drafting, ahead):
        loop = model.get_graph_walk_graphs()["decode"]
        assert isinstance(loop, Loop)
        assert model.get_loop_caps(max_output_tokens=whole)[loop.name] <= loop.max_iters


def test_the_prefix_root_names_the_drafters_checkpoint(ckpt):
    target, dspark = ckpt
    assert make_model(target, dspark, 2).extra_checkpoints() == (str(dspark),)
    kv, = (r for r in make_model(target, dspark, 2).kv_labels()["kv_cache"].values())
    assert kv.keys.growth is False


def test_a_prompt_prefix_hit_reuses_the_drafters_context(ckpt):
    """A second request sharing the first's prompt pages decodes and drafts as the first did: its cached pages hold
    the drafter's context of the prompt too."""
    from qwen3_dspark_cpu import PAGE, Driver

    from mstar.engine.resources.kv.keys import chain

    target, dspark = ckpt
    model = make_model(target, dspark, 3)
    prompt = PROMPTS[3]
    refs = _references(target, prompts={1: prompt, 2: prompt})
    eng, sub = engine(model, prefix_cache=True)
    driver = Driver(eng, model)
    driver.sub = sub
    record: list = []
    forced_drafts(None, record=record)(sub, driver)
    whole = len(prompt) // PAGE
    keys = {"prefix_keys": {"main": chain([prompt[at: at + PAGE] for at in range(0, whole * PAGE, PAGE)])},
            "prefix_tail": {"main": prompt[whole * PAGE:]}}
    drafted = {}
    for rid in (1, 2):
        driver.add(rid, prompt, MAX, keys=keys)
        driver.prefill([rid], prefix_hit=rid == 2)
        driver.run([rid])
        drafted[rid], record[:] = [drafts.tolist() for _, _, drafts in record], []
    # what plain Qwen3 hits on this prompt too
    assert driver.hit >= PAGE
    assert driver.out == _replies(refs, prompts={1: prompt, 2: prompt})
    assert drafted[2] == drafted[1]


# ── the drafter's checkpoint ──


def test_the_checkpoints_config_parses():
    from qwen3_dspark_cpu import DSPARK

    from mstar.model.components.dspark.config import DSparkConfig

    config = DSparkConfig.from_hf(DSPARK)
    assert config.taps == (1, 2) and config.block_size == 4 and config.mask_token_id == MASK
    assert config.rope_theta == 10_000.0 and config.target_hidden_size == 32


@pytest.mark.parametrize("change, message", [
    ({"mask_token_id": VOCAB}, "outside its vocabulary"),
    ({"rope_parameters": {"type": "linear", "factor": 2.0}}, "rope scaling"),
    ({"rope_parameters": None, "rope_scaling": {"rope_type": "yarn"}}, "rope scaling"),
    ({"is_causal": True}, "causal"),
    ({"draft_vocab_size": 50}, "reduced draft vocabulary"),
    ({"block_size": None}, "no block_size"),
    ({"layer_types": ["sliding_attention"]}, "sliding-window"),
    ({"dspark_block_size": 7}, "MLA or MTP"),
    ({"markov_head_type": "gated"}, "markov_head_type 'gated'"),
])
def test_a_format_or_option_the_drafter_doesnt_implement_is_refused(change, message):
    from qwen3_dspark_cpu import DSPARK

    from mstar.model.components.dspark.config import DSparkConfig

    with pytest.raises(ValueError, match=message):
        DSparkConfig.from_hf({**DSPARK, **change})


@pytest.mark.parametrize("draft, message", [
    ({"method": "eagle"}, "drafts with 'dspark'"),
    ({"num_draft_tokens": 0}, "int >= 1"),
    ({"num_draft_tokens": 5}, "1 to its block_size 4"),
    ({"model": None}, "name the drafter checkpoint"),
    ({"lag": 2}, "a block of"),
    ({"mode": "async"}, "'synchronous', 'asynchronous' or 'auto', got 'async'"),
])
def test_a_draft_block_qwen3_cant_serve_is_refused(ckpt, draft, message):
    from mstar.model.qwen3.qwen3_model import Qwen3Model

    target, dspark = ckpt
    with pytest.raises(ValueError, match=message):
        Qwen3Model(str(target), draft={"method": "dspark", "model": str(dspark), "num_draft_tokens": 3, **draft})


@pytest.mark.parametrize("change, field", [
    ({"num_key_value_heads": 4}, "num_key_value_heads"),
    ({"head_dim": 8}, "head_dim"),
    ({"num_attention_heads": 2}, "num_attention_heads"),
    ({"rope_parameters": {"rope_theta": 1e6, "rope_type": "default"}}, "rope_theta"),
    ({"target_hidden_size": 64}, "target_hidden_size"),
])
def test_a_drafter_whose_layers_cant_join_the_targets_array_is_refused(tmp_path, change, field):
    target, dspark = write_checkpoints(tmp_path, dspark=change)
    with pytest.raises(ValueError, match=f"can't join the target's array.*{field}"):
        make_model(target, dspark, 2)


def test_a_drafter_reading_the_last_layers_output_is_refused(tmp_path):
    target, dspark = write_checkpoints(tmp_path, dspark={"target_layer_ids": [0, 2]})
    with pytest.raises(ValueError, match="after the final norm"):
        make_model(target, dspark, 2)


def test_a_checkpoint_defaulting_a_repetition_penalty_is_refused_when_drafting(ckpt):
    target, dspark = ckpt
    (target / "generation_config.json").write_text(json.dumps({"repetition_penalty": 1.05}))
    make_model(target)
    with pytest.raises(ValueError, match="repetition_penalty to 1.05"):
        make_model(target, dspark, 2)


def _drafter_weights(drafter, drop=(), extra=None) -> dict[str, torch.Tensor]:
    """The drafter's parameters under a DSpark checkpoint's names, less ``drop``, plus ``extra``."""
    names = {}
    for name, p in drafter.named_parameters():
        if name.startswith("backbone."):
            name = "model." + name.removeprefix("backbone.")
        names[name] = p.detach().clone()
    for stacked, parts in (("qkv_proj", ("q_proj", "k_proj", "v_proj")), ("gate_up_proj", ("gate_proj", "up_proj"))):
        for name in [n for n in names if f".{stacked}." in n]:
            tensor = names.pop(name)
            sizes = _split_sizes(drafter, stacked)
            for part, piece in zip(parts, tensor.split(sizes), strict=True):
                names[name.replace(stacked, part)] = piece.clone()
    for name in drop:
        names.pop(name)
    return {**names, **(extra or {})}


def _split_sizes(drafter, stacked):
    c = drafter.config
    if stacked == "qkv_proj":
        return [c.num_attention_heads * c.head_dim, c.num_key_value_heads * c.head_dim,
                c.num_key_value_heads * c.head_dim]
    return [c.intermediate_size, c.intermediate_size]


def _reload(drafter, weights, target=None, seed=1, before=None):
    """A fresh drafter of the same config, random from ``seed``, then ``weights`` loaded into it, ``before(fresh)``
    called first."""
    from mstar.model.components.dspark.drafter import DSparkDrafter

    fresh = DSparkDrafter(drafter.config, drafter.k, array="kv_cache", first_layer=3).to(torch.float64)
    torch.manual_seed(seed)
    for p in fresh.parameters():
        p.data.normal_()
    if before is not None:
        before(fresh)
    fresh.load_weights(iter(weights.items()), set(weights), target=target)
    return fresh


def _targets(lm) -> dict[str, torch.Tensor]:
    """The target's embedding and head under a DSpark checkpoint's names, as DeepSeek's Qwen3-8B drafter ships
    Qwen3-8B's."""
    return {"model.embed_tokens.weight": lm.embed_tokens.weight.clone(),
            "model.lm_head.weight": lm.lm_head.weight.clone()}


def test_the_checkpoints_load_under_their_own_names(ckpt):
    target, dspark = ckpt
    drafter = build_node(make_model(target, dspark, 2)).drafter
    weights = _drafter_weights(drafter, extra={"confidence_head.weight": torch.zeros(1, 32, dtype=torch.float64)})
    fresh = _reload(drafter, weights)
    for (name, want), (_, got) in zip(drafter.named_parameters(), fresh.named_parameters(), strict=True):
        assert torch.equal(want, got), name


def test_a_drafter_without_an_embedding_or_head_borrows_the_targets(ckpt):
    target, dspark = ckpt
    sub = build_node(make_model(target, dspark, 2))
    weights = _drafter_weights(sub.drafter, drop=("model.embed_tokens.weight", "model.lm_head.weight"))
    fresh = _reload(sub.drafter, weights, target=sub.model)
    assert fresh.backbone.embed_tokens is sub.model.embed_tokens and fresh.backbone.lm_head is sub.model.lm_head
    with pytest.raises(RuntimeError, match="no target lends them"):
        _reload(sub.drafter, weights)


def test_a_drafter_shipping_the_targets_embedding_and_head_holds_the_targets(ckpt):
    """DeepSeek's Qwen3-8B drafter ships Qwen3-8B's own embedding and head: each one bit for bit equal to the target's
    is the target's module, and the drafter's copy is freed as it loads, not left to the cycle collector, so the node
    holds one copy. One that differs in a single element stays the drafter's own."""
    import gc
    import weakref

    target, dspark = ckpt
    sub = build_node(make_model(target, dspark, 2))
    lm = sub.model
    own = []

    def keep(fresh):
        own.extend(weakref.ref(getattr(fresh.backbone, module).weight) for module in ("embed_tokens", "lm_head"))

    gc.disable()
    try:
        fresh = _reload(sub.drafter, _drafter_weights(sub.drafter, extra=_targets(lm)), target=lm, before=keep)
        assert all(ref() is None for ref in own), "the drafter's own copy outlived its load"
    finally:
        gc.enable()
    assert fresh.backbone.embed_tokens is lm.embed_tokens and fresh.backbone.lm_head is lm.lm_head
    head = lm.lm_head.weight.clone()
    head[3, 5] = torch.nextafter(head[3, 5], head[3, 5] + 1)
    fresh = _reload(sub.drafter, _drafter_weights(sub.drafter, extra={**_targets(lm), "model.lm_head.weight": head}),
                    target=lm)
    assert fresh.backbone.embed_tokens is lm.embed_tokens and fresh.backbone.lm_head is not lm.lm_head
    assert torch.equal(fresh.backbone.lm_head.weight, head)


def test_a_drafter_tying_its_head_uses_its_own_embedding(tmp_path):
    target, dspark = write_checkpoints(tmp_path, dspark={"tie_word_embeddings": True})
    sub = build_node(make_model(target, dspark, 2))
    fresh = _reload(sub.drafter, _drafter_weights(sub.drafter, drop=("model.lm_head.weight",)), target=sub.model)
    assert torch.equal(fresh.backbone.lm_head.weight, sub.drafter.backbone.embed_tokens.weight)
    # the embedding's own matrix, not a copy of it
    assert fresh.backbone.lm_head.weight is fresh.backbone.embed_tokens.weight
    assert fresh.backbone.lm_head is not sub.model.lm_head
    # shipping neither, its head would be the target's embedding; the untied target's head is another matrix
    neither = _drafter_weights(sub.drafter, drop=("model.embed_tokens.weight", "model.lm_head.weight"))
    with pytest.raises(RuntimeError, match="ties its head to an embedding it doesn't ship"):
        _reload(sub.drafter, neither, target=sub.model)


def test_a_checkpoints_mask_embedding_is_refused_not_ignored(ckpt):
    target, dspark = ckpt
    drafter = build_node(make_model(target, dspark, 2)).drafter
    weights = _drafter_weights(drafter, extra={"model.mask_embedding": torch.zeros(32, dtype=torch.float64)})
    with pytest.raises(RuntimeError, match="mask_embedding"):
        _reload(drafter, weights)


# ── the decoder pieces ──


def test_run_layers_returns_the_streams_entering_the_tapped_layers():
    from mstar.model.components.decoder_layer import run_layers

    class _Norm(torch.nn.Module):
        def forward_residual(self, h, residual, comm_group=None):
            residual = h.clone() if residual is None else residual.add_(h)
            return residual * 2, residual

    class _Layer(torch.nn.Module):
        def __init__(self, add):
            super().__init__()
            self.add, self.input_layernorm, self.post_attention_layernorm = add, _Norm(), _Norm()
            self.self_attn = lambda h: h * 0 + self.add
            self.mlp = lambda h: h * 0

        def forward_mlp_residual(self, h, residual, next_norm, comm_group=None):
            h, residual = self.post_attention_layernorm.forward_residual(h, residual)
            return next_norm.forward_residual(self.mlp(h), residual)

    layers = torch.nn.ModuleList([_Layer(1.0), _Layer(10.0), _Layer(100.0)])
    x = torch.zeros(2, 1)
    _, taps = run_layers(layers, x, _Norm(), lambda i, attn: None, taps=(0, 1, 2))
    assert taps.tolist() == [[0.0, 1.0, 11.0]] * 2
    with pytest.raises(ValueError, match="one of the 3 layers"):
        run_layers(layers, x, _Norm(), lambda i, attn: None, taps=(3,))


def test_a_scratch_stack_is_placed_in_an_array():
    from mstar.model.components.qwen3_lm import Qwen3DenseLM, Qwen3LMConfig

    config = Qwen3LMConfig(hidden_size=32, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                           head_dim=16, intermediate_size=48, vocab_size=VOCAB)
    for kwargs in ({"first_layer": 3}, {"scratch": True}):
        with pytest.raises(ValueError, match="pass array"), torch.device("meta"):
            Qwen3DenseLM(config, attn_key="attn", kv_key="kv", pos_key="rope", **kwargs)
