"""Qwen3 with an EAGLE-3 drafter, verified synchronously on the state contract, on the real `Engine` with a tiny random
target and drafter on the CPU (`qwen3_dspark_cpu`).

Greedy parity: whatever the drafts, a drafting node's reply is plain greedy's, checked against the target recomputed
densely in float64 at a top-2 margin no rounding reaches. The parity cases wrap the real ``propose`` (its seed read and
scratch passes still run) and propose the target's own continuation, spoiled from a chosen draft on. The drafts and
every step's seed are checked against EAGLE-3 recomputed densely from the target's taps, as the ``speculators``
reference computes it, over the tokens each request kept: a prompt, a block, a settle or a prefix hit that left the
layer's entries or the seed wrong shows there.
"""
from __future__ import annotations

import collections
import json
import logging
import sys

import pytest
import torch

sys.path.insert(0, ".")
sys.path.insert(0, "test/modular")

from qwen3_dspark_cpu import (  # noqa: E402
    EAGLE3,
    MARGIN,
    PAGE,
    VOCAB,
    Driver,
    build_node,
    decode,
    engine,
    forced_drafts,
    make_model,
    patch_cpu,
    reference_eagle3_drafts,
    scrambled_d2t,
    write_checkpoints,
    write_eagle3,
)
from test_qwen3_dspark import MAX, PROMPTS, _references, _replies  # noqa: E402

from mstar.model.components.eagle3 import Eagle3, Eagle3Config, default_taps  # noqa: E402

METHOD = "eagle3"


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    patch_cpu(monkeypatch)


@pytest.fixture
def ckpt(tmp_path):
    target, _ = write_checkpoints(tmp_path)
    return target, write_eagle3(tmp_path)


def _model(ckpt, k: int = 3, mode: str = "synchronous"):
    target, eagle3 = ckpt
    return make_model(target, eagle3, k, mode, method=METHOD)


def _seeds(record: list):
    """A ``prepare``, after `forced_drafts`, that records each ``propose``'s seed: the output its first draft reads."""

    def prepare(sub, driver):
        drafter = sub.drafter
        real_draft, real_propose = drafter._draft, drafter.propose
        first = [False]

        def draft(out):
            if first[0]:
                record.append(out.detach().clone())
                first[0] = False
            return real_draft(out)

        def propose(anchor):
            first[0] = True
            return real_propose(anchor)

        drafter._draft, drafter.propose = draft, propose

    return prepare


def _both(*prepares):
    def prepare(sub, driver):
        for each in prepares:
            each(sub, driver)

    return prepare


def _check_drafts(driver, prompts, out, record, seeds, least: int) -> None:
    """Each step's seed is the dense recomputation's, and its drafts too wherever the oracle's margins allow."""
    lm, drafter = driver.sub.model, driver.sub.drafter
    assert len(record) == len(seeds)
    checked = 0
    for (rids, ats, drafts), seed in zip(record, seeds, strict=True):
        for row, (rid, at) in enumerate(zip(rids, ats, strict=True)):
            margins: list[float] = []
            want, want_seed = reference_eagle3_drafts(lm, drafter, prompts[rid] + out[rid], at, margins)
            # the target rotates with float32 angles on the CPU, the oracle with float64 ones
            torch.testing.assert_close(seed[row].double(), want_seed, atol=1e-4, rtol=1e-4, msg=f"{rid}@{at}")
            if min(margins) > MARGIN:
                assert want == drafts[row].tolist(), (rid, at)
                checked += 1
    assert checked >= least, checked


# ── greedy parity ──


@pytest.mark.parametrize("k", [1, 3])
@pytest.mark.parametrize("first_wrong", ["all", None, 0, 1])
@pytest.mark.parametrize("batched", [True, False])
def test_greedy_output_is_plain_greedy_whatever_the_drafts(ckpt, k, first_wrong, batched):
    if isinstance(first_wrong, int) and first_wrong >= k:
        pytest.skip("no such draft")
    refs = _references(ckpt[0])
    spoil = {"all": lambda j: True, None: lambda j: False}.get(first_wrong, lambda j: j >= first_wrong)
    out, driver = decode(_model(ckpt, k), PROMPTS, MAX, batched=batched, prepare=forced_drafts(refs, spoil))
    assert out == _replies(refs)
    want = {"all": 0, None: k}.get(first_wrong, first_wrong)
    accepted = collections.Counter(driver.accepted)
    assert set(accepted) <= set(range(want + 1)), accepted
    assert accepted[want] >= len(driver.accepted) - len(PROMPTS), accepted


def test_a_chat_dropped_before_every_step_writes_the_same_reply_from_the_same_drafts(ckpt):
    """Its rebuild writes the prompt and the tokens its runs emitted, for the target and the drafter. The last of its
    three drafts is always wrong, so each run ends inside its block."""
    refs = _references(ckpt[0])
    rid, prompt = next(iter(PROMPTS.items()))
    model = _model(ckpt)
    eng, sub = engine(model)
    driver = Driver(eng, model)
    driver.sub, record, seeds = sub, [], []
    _both(forced_drafts(refs, lambda j: j == 2, record), _seeds(seeds))(sub, driver)
    driver.add(rid, prompt, MAX)
    driver.prefill([rid])
    stopped = False
    while not stopped:
        driver.rebuild(rid)
        stopped = driver.step([rid])[rid]
    assert driver.out[rid] == _replies(refs)[rid]
    assert set(driver.accepted[:-1]) == {2}, "every run was a whole block or one token"
    _check_drafts(driver, PROMPTS, driver.out, record, seeds, least=1)


@pytest.mark.parametrize("mode", ["synchronous", "asynchronous"])
def test_the_real_drafter_decodes_plain_greedy(ckpt, mode):
    """Asynchronous here runs on the host's plan, as `test_qwen3_dspark.py`'s does; `test_qwen3_eagle3_device.py` runs
    it captured, planned ahead."""
    out, driver = decode(_model(ckpt, mode=mode), PROMPTS, MAX)
    assert out == _replies(_references(ckpt[0]))
    assert driver.accepted
    assert driver.eng._verify_cuts["LLM"].ahead == (mode == "asynchronous")


# ── what EAGLE-3 drafts ──


@pytest.mark.parametrize("norm_before_residual", [True, False])
@pytest.mark.parametrize("k", [1, 3])
@pytest.mark.parametrize("spoil", ["every2", "none", "all"])
def test_eagle3_drafts_what_a_dense_recomputation_drafts(ckpt, tmp_path, k, spoil, norm_before_residual):
    """Every verify step's seed and real drafts are EAGLE-3 recomputed densely over the kept tokens: so the prompt
    step's entries and seed, each block's kept entries, the settle of rejected rows on its layer, the seed at each
    row's last kept position, the chain's scratch passes and the token map each compute what EAGLE-3 computes. So
    does a head whose residual skips the norm (``norm_before_residual`` false), which no shipped head is."""
    if not norm_before_residual:
        ckpt = ckpt[0], write_eagle3(tmp_path / "unnormed", {"norm_before_residual": False})
    refs = _references(ckpt[0])
    record: list = []
    seeds: list = []
    rule = {"every2": lambda j: j % 2 == 1, "none": lambda j: False, "all": lambda j: True}[spoil]
    prompts = {1: PROMPTS[1], 3: PROMPTS[3]}
    out, driver = decode(_model(ckpt, k), prompts, 12, prepare=_both(forced_drafts(refs, rule, record), _seeds(seeds)))
    # each step checks both rows, three steps a row where every block is accepted
    _check_drafts(driver, prompts, out, record, seeds, least=4)


# ── the drafter in the target's array ──


def test_its_layer_follows_the_targets_under_their_read_and_seeds_a_value(ckpt):
    from mstar.engine.state import ArrayStep, SampleStep

    model = _model(ckpt)
    kv, sampler, seed = model.declare_state()
    assert kv.layers == frozenset(range(4)) and kv.verify_span == 4 and kv.lookahead == 1
    assert set(kv.reads) == {"attn"} and kv.reads["attn"].layers == frozenset(range(4))
    assert sampler.verify == 3 and not sampler.penalty
    assert seed.name == "draft_seed" and seed.prefill_rewrites and set(seed.entry.tensors) == {"hidden"}
    assert seed.entry.tensors["hidden"].shape == (32,)
    assert model.kernel_settings() == {"attn": {"splits": ()}, "draft_seed": {"max_slots_of": "kv_cache"}}
    assert model.extra_checkpoints() == (str(ckpt[1]),)
    assert model.drafter.taps == (2, 1, 0), "the default taps of a 3-layer target"
    sub = build_node(model)
    assert sub.drafter.self_attn.layer == 3 and sub.drafter.carries == ("draft_seed",)
    inputs = sub.prepare_inputs("decode", None, {"text_inputs": [torch.tensor([5])]})
    step = sub.declare_step("decode", [1, 2], [inputs] * 2)
    assert [s.span for s in step.segments] == [4, 4]
    assert step.state == {"kv_cache": ArrayStep(verify=True), "sampler": SampleStep(apply_penalty=False),
                          "draft_seed": ArrayStep()}
    prompt = sub.node_step(step.segments, {}, None)
    assert prompt.state["draft_seed"] == ArrayStep()


def test_a_prompt_lays_out_the_seed(ckpt, monkeypatch):
    from mstar.engine.state import Layout
    from mstar.model.qwen3.qwen3_model import Qwen3Model

    # the checkpoints here ship no tokenizer
    monkeypatch.setattr(Qwen3Model, "_prompt_ids", lambda self, parts, raw, **kwargs: torch.tensor([5, 9, 2]))
    target, _ = ckpt
    out = _model(ckpt).process_prompt("hi", ["text"], ["text"])
    assert out.metadata["state_layout"]["draft_seed"] == {"main": Layout()}
    assert set(out.metadata["state_layout"]) == {"kv_cache", "draft_seed"}
    plain = make_model(target).process_prompt("hi", ["text"], ["text"])
    assert set(plain.metadata["state_layout"]) == {"kv_cache"}


def test_a_node_that_chunks_prompts_is_refused(ckpt, monkeypatch):
    model = _model(ckpt)
    monkeypatch.setattr(model, "get_chunking_policies", lambda: {"LLM": ("a policy",)})
    with pytest.raises(ValueError, match="chunks prompts"):
        model.declare_state()


def test_a_prefix_hit_leaves_the_page_whose_last_entry_read_past_the_match(ckpt):
    """b shares a's first two pages and goes its own way from token 8. a's entry at position 7 read token 8, a's own;
    b's hit takes a's first page alone, and every seed and draft of b is the recomputation over b's own tokens."""
    from mstar.engine.resources.kv.keys import chain

    prompts = {1: [5, 9, 2, 7, 11, 3, 6, 8] + [20, 21, 22, 23, 24, 25], 2: [5, 9, 2, 7, 11, 3, 6, 8] + [30, 31, 32, 33]}
    refs = _references(ckpt[0], prompts=prompts)
    model = _model(ckpt)
    eng, sub = engine(model, prefix_cache=True)
    driver = Driver(eng, model)
    driver.sub = sub
    record: list = []
    seeds: list = []
    _both(forced_drafts(None, record=record), _seeds(seeds))(sub, driver)
    for rid, prompt in prompts.items():
        whole = len(prompt) // PAGE
        keys = {"prefix_keys": {"main": chain([prompt[at: at + PAGE] for at in range(0, whole * PAGE, PAGE)])},
                "prefix_tail": {"main": prompt[whole * PAGE:]}}
        driver.add(rid, prompt, MAX, keys=keys)
        driver.prefill([rid], prefix_hit=rid == 2)
        driver.run([rid], remove=False)
    assert driver.hit == PAGE, "the hit took the page whose last entry read a's token 8"
    assert driver.out == _replies(refs, prompts=prompts)
    _check_drafts(driver, prompts, driver.out, record, seeds, least=4)


# ── the checkpoint's config ──


def test_the_speculators_format_parses():
    config = Eagle3Config.from_hf(EAGLE3)
    heads = (config.num_attention_heads, config.num_key_value_heads, config.head_dim)
    assert config.hidden_size == 32 and heads == (4, 2, 16)
    assert (config.vocab_size, config.draft_vocab_size, config.target_hidden_size) == (VOCAB, 64, 32)
    assert config.norm_before_residual and config.trained_depth == 3 and config.taps is None
    assert config.rope_theta == 10_000.0
    # Qwen3-8B's 36 layers: the streams entering 2, 18 and 33
    assert default_taps(36) == (2, 18, 33)
    named = Eagle3Config.from_hf({**EAGLE3, "eagle_aux_hidden_state_layer_ids": [1, 2, 0]})
    assert named.taps == (1, 2, 0)


@pytest.mark.parametrize("layer, top, why", [
    ({"model_type": "qwen3"}, {}, "model_type 'qwen3'"),
    ({"num_hidden_layers": 2}, {}, "2 decoder layers"),
    ({"norm_before_fc": True}, {}, "norm_before_fc"),
    ({}, {"fc_norm": True}, "fc_norm"),
    ({}, {"norm_output": True}, "norm_output"),
    ({}, {"parallel_drafting": True}, "parallel_drafting"),
    ({"attention_bias": True}, {}, "biases"),
    ({"hidden_act": "gelu"}, {}, "hidden_act 'gelu'"),
    ({"rope_scaling": {"rope_type": "llama3", "factor": 8.0}}, {}, "RoPE scaling"),
    ({"rope_scaling": {"type": "yarn", "factor": 4.0}}, {}, "RoPE scaling"),
    ({"rope_parameters": {"rope_type": "dynamic", "factor": 2.0}}, {}, "RoPE scaling"),
])
def test_a_variant_no_supported_checkpoint_uses_is_refused(layer, top, why):
    hf = {**EAGLE3, **top, "transformer_layer_config": {**EAGLE3["transformer_layer_config"], **layer}}
    with pytest.raises(ValueError, match=why):
        Eagle3Config.from_hf(hf)
    with pytest.raises(ValueError, match="not a speculators EAGLE-3 checkpoint"):
        Eagle3Config.from_hf({"model_type": "llama", "draft_vocab_size": 32})
    with pytest.raises(ValueError, match="draft vocabulary of 128 ids"):
        Eagle3Config.from_hf({**EAGLE3, "draft_vocab_size": 128})


@pytest.mark.parametrize("value", [True, False])
def test_a_config_must_say_whether_the_drafter_norms_before_its_residual(value):
    """Readers default an unset ``norm_before_residual`` differently, so a config that doesn't say is refused."""
    unset = {key: setting for key, setting in EAGLE3.items() if key != "norm_before_residual"}
    with pytest.raises(ValueError, match="no norm_before_residual"):
        Eagle3Config.from_hf(unset)
    assert Eagle3Config.from_hf({**unset, "norm_before_residual": value}).norm_before_residual is value


def test_k_past_the_trained_depth_warns_and_drafts(caplog):
    config = Eagle3Config.from_hf(EAGLE3)
    with caplog.at_level(logging.WARNING):
        Eagle3(config, 3, (2, 1, 0), checkpoint="eagle3")
    assert not caplog.records
    with caplog.at_level(logging.WARNING):
        Eagle3(config, 5, (2, 1, 0), checkpoint="eagle3")
    assert "past the 3 its checkpoint was trained" in caplog.text


@pytest.mark.parametrize("layer, top, message", [
    ({"num_key_value_heads": 4}, {}, "can't join the target's array.*num_key_value_heads"),
    ({"head_dim": 8}, {}, "can't join the target's array.*head_dim"),
    ({"num_attention_heads": 2}, {}, "can't join the target's array.*num_attention_heads"),
    ({"rope_theta": 1e6}, {}, "can't join the target's array.*rope_theta"),
    ({}, {"target_hidden_size": 64}, "can't join the target's array.*target_hidden_size"),
    ({}, {"eagle_aux_hidden_state_layer_ids": [0, 3]}, r"target layers \[0, 3\], and the target has 3"),
])
def test_a_drafter_qwen3_cant_serve_is_refused(tmp_path, layer, top, message):
    target, _ = write_checkpoints(tmp_path)
    with pytest.raises(ValueError, match=message):
        make_model(target, write_eagle3(tmp_path, top, layer), 3, method=METHOD)


def test_a_checkpoint_defaulting_a_repetition_penalty_is_refused_when_drafting(ckpt):
    target, _ = ckpt
    (target / "generation_config.json").write_text(json.dumps({"repetition_penalty": 1.05}))
    with pytest.raises(ValueError, match="repetition_penalty to 1.05"):
        _model(ckpt)


def test_eagle3_defaults_omitted_num_draft_tokens_to_trained_depth(tmp_path):
    from mstar.model.qwen3.qwen3_model import Qwen3Model

    target, _ = write_checkpoints(tmp_path)
    eagle = write_eagle3(tmp_path, {}, {})
    model = Qwen3Model(str(target), draft={"method": METHOD, "model": str(eagle)})
    assert model._k == 3
    # without speculative_tokens in speculators_config, omitting num_draft_tokens is refused
    no_depth = write_eagle3(
        tmp_path / "no_depth", {"speculators_config": {"algorithm": "eagle3", "proposal_methods": []}}, {},
    )
    with pytest.raises(ValueError, match="num_draft_tokens must be an int >= 1"):
        Qwen3Model(str(target), draft={"method": METHOD, "model": str(no_depth)})


# ── the checkpoint's weights ──


def _weights(drafter, drop=(), d2t=None) -> dict[str, torch.Tensor]:
    """The drafter's parameters under a speculators checkpoint's names, its ``d2t`` and a ``t2d``, less ``drop``."""
    c = drafter.config
    sizes = {"qkv_proj": [c.num_attention_heads * c.head_dim, *[c.num_key_value_heads * c.head_dim] * 2],
             "gate_up_proj": [c.intermediate_size] * 2}
    parts = {"qkv_proj": ("q_proj", "k_proj", "v_proj"), "gate_up_proj": ("gate_proj", "up_proj")}
    names = {}
    for name, p in drafter.named_parameters():
        own = name.startswith(("embed_tokens.", "fc.", "norm.", "lm_head."))
        name = name if own else f"layers.0.{name}"
        stacked = next((s for s in parts if f".{s}." in name), None)
        if stacked is None:
            names[name] = p.detach().clone()
            continue
        for part, piece in zip(parts[stacked], p.detach().split(sizes[stacked]), strict=True):
            names[name.replace(stacked, part)] = piece.clone()
    names["d2t"] = scrambled_d2t(c.draft_vocab_size, c.vocab_size) if d2t is None else d2t
    names["t2d"] = torch.zeros(c.vocab_size, dtype=torch.bool)
    for name in drop:
        names.pop(name)
    return names


def _reload(drafter, weights, target=None):
    """A fresh drafter of the same config with other random weights, then ``weights`` loaded into it."""
    from mstar.model.components.eagle3 import Eagle3Drafter

    fresh = Eagle3Drafter(drafter.config, drafter.k, drafter.taps, array="kv_cache", layer=3, seed="draft_seed")
    fresh = fresh.to(torch.float64)
    torch.manual_seed(1)
    for p in fresh.parameters():
        p.data.normal_()
    fresh.reset_buffers()
    fresh.load_weights(iter(weights.items()), set(weights), target=target)
    return fresh


def test_the_checkpoints_load_under_their_own_names(ckpt):
    sub = build_node(_model(ckpt))
    drafter = sub.drafter
    fresh = _reload(drafter, _weights(drafter))
    for (name, want), (_, got) in zip(drafter.named_parameters(), fresh.named_parameters(), strict=True):
        assert torch.equal(want, got), name
    assert torch.equal(fresh._to_target, drafter._to_target)
    assert sorted(fresh._to_target.tolist()) != list(range(64)), "the map is the identity"
    assert fresh.embed_tokens is not sub.model.embed_tokens, "an embedding other than the target's is the drafter's"


def test_an_embedding_left_out_or_equal_to_the_targets_is_the_targets(ckpt):
    sub = build_node(_model(ckpt))
    drafter, lm = sub.drafter, sub.model
    weights = _weights(drafter, drop=("embed_tokens.weight",))
    assert _reload(drafter, weights, target=lm).embed_tokens is lm.embed_tokens
    with pytest.raises(RuntimeError, match="no target lends one"):
        _reload(drafter, weights)
    same = {**_weights(drafter), "embed_tokens.weight": lm.embed_tokens.weight.detach().clone()}
    assert _reload(drafter, same, target=lm).embed_tokens is lm.embed_tokens


def test_a_target_embedding_of_another_width_is_refused(ckpt):
    from dataclasses import replace

    from mstar.model.components.eagle3 import Eagle3Drafter

    sub = build_node(_model(ckpt))
    config = replace(sub.drafter.config, hidden_size=48)
    wide = Eagle3Drafter(config, 3, sub.drafter.taps, array="kv_cache", layer=3, seed="draft_seed")
    wide = wide.to(torch.float64)
    wide.reset_buffers()
    with pytest.raises(ValueError, match="the target's is"):
        _reload(wide, _weights(wide, drop=("embed_tokens.weight",)), target=sub.model)


@pytest.mark.parametrize("d2t, message", [
    (torch.zeros(63, dtype=torch.long), "maps 63 draft ids"),
    (torch.full((64,), VOCAB, dtype=torch.long), "outside the target's"),
    (-torch.arange(64), "two draft ids to one target id"),
])
def test_a_token_map_that_isnt_one_to_one_into_the_targets_vocabulary_is_refused(ckpt, d2t, message):
    drafter = build_node(_model(ckpt)).drafter
    with pytest.raises(ValueError, match=message):
        _reload(drafter, _weights(drafter, d2t=d2t))


def test_a_reduced_vocabulary_without_d2t_is_refused(ckpt):
    drafter = build_node(_model(ckpt)).drafter
    with pytest.raises(RuntimeError, match="ships no d2t"):
        _reload(drafter, _weights(drafter, drop=("d2t",)))
