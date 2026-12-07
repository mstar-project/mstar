"""Qwen3.5 speculative decoding with the checkpoint's MTP layer, on CPU: what a drafting model declares (the MTP layer
as one more KV layer, verify steps on both arrays, the sampler's verify, the seed), what it refuses (prompt keys,
mixed steps, media, LoRA, a checkpoint it can't draft with, and a deployment or request that asks for them), how its
verify steps reach the engine's token cut (the anchor, the run handed over, the stop, the loop's room), and its draft
passes against the MTP layer run by hand."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mstar.engine.engine import Engine
from mstar.engine.state import ArrayStep, SampleStep
from mstar.engine.state.analysis import state_declaration_problems
from mstar.engine.verify_cut import VERIFY_ACCEPTED, VERIFY_STOPPED, VERIFY_TOKENS
from mstar.graph.base import GraphNode, Loop
from mstar.model.keys import MIXED, PREFILL_TEXT
from mstar.model.qwen3_5.components.mtp import mtp_draft_tokens
from mstar.model.qwen3_5.config import (
    GDN_STATE,
    KV_CACHE,
    LINEAR_ATTN,
    LLM_SHARD,
    MTP_SEED,
    SAMPLER,
    Qwen3_5Config,
)
from mstar.model.qwen3_5.qwen3_5_model import Qwen3_5DenseModel
from mstar.model.qwen3_5.submodules import MTP_NEXT, LLMSubmodule
from mstar.model.qwen3_5.weight_loader import qwen3_5_mtp_name_remapper, qwen3_5_name_remapper
from mstar.model.submodule_base import ARNodeInputs, HostRows

K = 3
EOS = 7


def _config(**overrides) -> Qwen3_5Config:
    fields = dict(
        num_hidden_layers=4, hidden_size=64, intermediate_size=128,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        num_attention_heads=2, num_key_value_heads=1, head_dim=32,
        linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=32, linear_value_head_dim=32,
        linear_conv_kernel_dim=4, vocab_size=128, rms_norm_eps=1e-6, max_position_embeddings=64,
        mtp_num_hidden_layers=1,
    )
    return Qwen3_5Config(**{**fields, **overrides})


def _model(k: int) -> Qwen3_5DenseModel:
    model = object.__new__(Qwen3_5DenseModel)
    model.config = _config(mtp_num_draft_tokens=k)
    model.vision_config = None
    model.media = ()
    model.mtp_k = k
    model.sampling_defaults = {}
    return model


def _sub(k: int = K) -> LLMSubmodule:
    return LLMSubmodule(None, SimpleNamespace(stop_token_ids=frozenset({EOS})), mtp_k=k)


# ── what a drafting model declares ──


@pytest.mark.parametrize("value", [True, -1, 1.5, "3"])
def test_draft_tokens_must_be_a_count(value):
    with pytest.raises(ValueError, match="mtp_num_draft_tokens must be an integer"):
        mtp_draft_tokens(_config(), value)


@pytest.mark.parametrize("overrides,match", [
    ({"mtp_num_hidden_layers": 0}, "one MTP layer, and the checkpoint has 0"),
    ({"mtp_num_hidden_layers": 2}, "one MTP layer, and the checkpoint has 2"),
    ({"mtp_use_dedicated_embeddings": True}, "its own embedding table"),
])
def test_a_checkpoint_without_one_shared_embedding_mtp_layer_is_refused(overrides, match):
    with pytest.raises(ValueError, match=match):
        mtp_draft_tokens(_config(**overrides), K)
    # off, the checkpoint's MTP layer doesn't matter
    assert mtp_draft_tokens(_config(**overrides), 0) == 0


def test_a_drafting_model_verifies_on_both_arrays_through_the_sampler():
    model = _model(K)
    state = {each.name: each for each in model.declare_state()}

    kv, gdn, sampler, seed = state[KV_CACHE], state[GDN_STATE], state[SAMPLER], state[MTP_SEED]
    assert set(kv.layers) == {3, 4}, "the MTP layer is one more layer of the KV array, one past the stack's"
    assert kv.verify_span == gdn.verify_span == K + 1
    assert sampler.verify == K and not sampler.penalty
    assert seed.rewritable and seed.max_len == 1 and set(seed.entry.tensors) == {"hidden", "draft"}
    assert state_declaration_problems(model) == []


def test_a_model_that_doesnt_draft_declares_as_before():
    state = {each.name: each for each in _model(0).declare_state()}

    assert set(state[KV_CACHE].layers) == {3} and state[KV_CACHE].verify_span == state[GDN_STATE].verify_span == 1
    assert state[SAMPLER].verify == 0 and state[SAMPLER].penalty
    assert MTP_SEED not in state
    assert _model(0).get_combined_graph_walks() == {"LLM": {MIXED: {PREFILL_TEXT, "decode"}}}
    assert state_declaration_problems(_model(0)) == []


def test_a_drafting_model_keys_no_prompt_mixes_no_step_and_plans_each_step_after_the_last():
    model = _model(K)

    assert model.kv_labels()[KV_CACHE]["main"].keys is None, "a cached page's last MTP row read the token after it"
    assert model.get_combined_graph_walks() == {}
    assert model.rebuild_policies() == {}
    assert [policy.walks for policy in model.get_chunking_policies()["LLM"]] == [(PREFILL_TEXT,)]
    settings = model.kernel_settings()
    assert "splits" not in settings.get("attn", {}) and LINEAR_ATTN not in settings
    assert settings[MTP_SEED] == {"max_slots_of": GDN_STATE}
    # a verify step's anchor is the last run's last token, which the token cut routes once the step has landed
    for drafting, walks in ((True, model.get_graph_walk_graphs()), (False, _model(0).get_graph_walk_graphs())):
        nodes = [walk.section if isinstance(walk, Loop) else walk for walk in walks.values()]
        assert all(isinstance(node, GraphNode) and node.enable_async_scheduling != drafting for node in nodes)


def test_a_verify_step_leaves_k_positions_of_room_under_the_context():
    """The step that spends a reply's budget keeps up to a block from its anchor, k past the budget: the loop's cap
    reserves them, so the conductor fits a request near the context to k fewer tokens."""
    drafting, plain = _model(K), _model(0)

    assert drafting.get_loop_caps(max_output_tokens=20) == {"decode_loop": 19 + K}
    assert plain.get_loop_caps(max_output_tokens=20) == {"decode_loop": 19}
    # a one-token reply ends at its prompt step
    assert drafting.get_loop_caps(max_output_tokens=1) == plain.get_loop_caps(max_output_tokens=1)


@pytest.mark.parametrize("k", [0, K])
def test_a_drafting_model_serves_no_lora(k):
    """An adapter reads one row a token and one head row a request, and a verify step runs the embedding and the head
    on draft rows and k + 1 rows a request: a drafting model declares no LoRA root, so the deployment's resource
    check refuses its `resources: lora:`."""
    from mstar.engine.state.adapters import StateSetup
    from mstar.model.base import enabled_resources
    from mstar.validation.resources import check_resources

    lora = {"resources": {"lora": {}}}
    model = _model(k)

    problems = check_resources(model, enabled_resources(model, lora, StateSetup()), lora)

    assert bool(model.lora_roots()) != bool(k)
    assert any("unknown resource(s) ['lora']" in problem for problem in problems) == bool(k), problems


class _PadsTokenizer:
    """A released checkpoint's tokenizer, as `__init__` reads it: a turn's end and the media pads."""
    eos_token_id = EOS
    unk_token_id = None

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()

    def convert_tokens_to_ids(self, token: str) -> int | None:
        return {"<|image_pad|>": 120, "<|video_pad|>": 121}.get(token)


@pytest.mark.parametrize("k", [0, K])
def test_a_drafting_node_of_a_checkpoint_with_a_tower_has_none(tmp_path, monkeypatch, k):
    """The released checkpoints have a vision tower. A node drafting with the MTP layer takes text alone, so it has no
    vision node, media or vision KV, and no LoRA root on a node it lacks, which the deployment's checks refuse."""
    from dataclasses import asdict

    from mstar.model.qwen3_5 import qwen3_5_model
    from mstar.model.qwen3_5.config import VISION_TOKENS
    from mstar.validation import _lora_root_problems

    monkeypatch.setattr(qwen3_5_model, "AutoTokenizer", _PadsTokenizer)
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "qwen3_5", "text_config": asdict(_config()),
        "vision_config": dict(
            depth=2, hidden_size=32, intermediate_size=64, num_heads=2, in_channels=3, patch_size=16,
            temporal_patch_size=2, spatial_merge_size=2, num_position_embeddings=16, out_hidden_size=64,
        ),
    }))

    model = Qwen3_5DenseModel(model_path_hf=str(tmp_path), mtp_num_draft_tokens=k)

    towers = {"vision_encoder"} if not k else set()
    assert set(model.nodes) == {"LLM", *towers}
    assert {root.node for root in model.lora_roots()} == ({"LLM", *towers} if not k else set())
    assert {media.modality for media in model.media} == ({"image", "video"} if towers else set())
    assert (VISION_TOKENS in {each.name for each in model.declare_state()}) == bool(towers)
    assert _lora_root_problems(model) == [] and state_declaration_problems(model) == []
    # a request with an image gets a 400: the data worker refuses its files before decoding them, and the intake
    # refuses the part
    assert model.max_input_files() == ({"audio": 0} if towers else {"image": 0, "audio": 0, "video": 0})
    if k:
        with pytest.raises(ValueError, match="has no image path; text only"):
            model.intake("What is in this image?", ["text", "image"], {"image_inputs": [torch.zeros(3, 32, 32)]})


_BASE_DEPLOYMENT = {"node_groups": [{"node_names": ["LLM"], "ranks": [0]}], "resources": {GDN_STATE: {"max_slots": 9}}}
_ASKS = {
    "prefix_slots": ({"resources": {GDN_STATE: {"prefix_slots": 128}}},
                     "keeps no prefix cache.*drop `resources: gdn_state: prefix_slots`"),
    "seed_prefix_slots": ({"resources": {MTP_SEED: {"prefix_slots": 16}}}, "drop `resources: mtp_seed: prefix_slots`"),
    "prefix_cache": ({"resources": {KV_CACHE: {"prefix_cache": True}}}, "drop `resources: kv_cache: prefix_cache`"),
    "prefix_cache_tp": ({"resources": {KV_CACHE: {"prefix_cache_tp": True}}},
                        "drop `resources: kv_cache: prefix_cache_tp`"),
    "prefix_cache_salt": ({"resources": {KV_CACHE: {"prefix_cache_salt": "v2"}}},
                          "drop `resources: kv_cache: prefix_cache_salt`"),
    "mixed_ladder": ({"prefill_token_buckets": {"LLM": {MIXED: [32, 64]}}},
                     "runs no mixed step.*drop `prefill_token_buckets: LLM: mixed`"),
    "tower": ({"node_groups": [{"node_names": ["LLM", "vision_encoder"], "ranks": [0]}]},
              "takes text prompts alone; drop vision_encoder"),
    # a split prompt step's MTP pass reads the whole step after the stack's gather, and its K/V add exchanges a label
    # nothing scattered: every prompt past the captured buckets failed on SP ranks
    "split_all_gather": ({"node_groups": [{"node_names": ["LLM"], "ranks": [0, 1], "sp_size": 2}],
                          "resources": {GDN_STATE: {"max_slots": 9}, KV_CACHE: {"context_parallel": True},
                                        LLM_SHARD: {"exchange": "all_gather"}}},
                         "splits no prompt step.*drop `resources: llm_shard: exchange: all_gather`"),
    "split_ulysses": ({"resources": {GDN_STATE: {"max_slots": 9}, LLM_SHARD: {"exchange": "ulysses"}}},
                      "drop `resources: llm_shard: exchange: ulysses`"),
    "split_auto": ({"resources": {GDN_STATE: {"max_slots": 9}, LLM_SHARD: {"exchange": "auto"}}},
                   "drop `resources: llm_shard: exchange: auto`"),
}


@pytest.mark.parametrize("asks,match", list(_ASKS.values()), ids=list(_ASKS))
def test_a_drafting_deployment_that_asks_for_what_the_node_doesnt_run_is_refused(asks, match):
    """A prefix cache, a mixed step's ladder or a vision tower in a drafting deployment's YAML is refused at load,
    naming the key, where it would do nothing; with drafting off the hook checks none of them."""
    deployment = {**_BASE_DEPLOYMENT, **asks}

    with pytest.raises(ValueError, match=f"mtp.yaml: a node drafting with the MTP layer .*{match}"):
        _model(K).validate_config_yaml(deployment, "mtp.yaml")
    _model(0).validate_config_yaml(deployment, "plain.yaml")


@pytest.mark.parametrize("name", ["qwen3_5_2b_mtp.yaml", "qwen3_5_9b_mtp.yaml"])
def test_the_shipped_drafting_deployments_ask_for_nothing_the_node_doesnt_run(name):
    import yaml

    deployment = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs" / name).read_text())
    _model(K).validate_config_yaml(deployment, name)
    off = {**_BASE_DEPLOYMENT, "resources": {
        GDN_STATE: {"prefix_slots": 0}, MTP_SEED: {"prefix_slots": 0},
        KV_CACHE: {"prefix_cache": False, "prefix_cache_tp": False, "prefix_cache_salt": ""},
    }}
    _model(K).validate_config_yaml(off, "off.yaml")


def test_a_drafting_nodes_decode_walk_is_the_engines_token_cuts():
    """A verify row's run is cut by the engine (`TokenStop.verify_walk`), which takes the node: its token comes back
    routed, its sampler is the contract's, and no combined walk holds its decode rows."""
    model, sub = _model(K), _sub()
    sampler = {SAMPLER: SimpleNamespace(sampler=SimpleNamespace(verify=K))}

    assert sub.token_stop.verify_walk == "decode" and not sub.token_stop.runtime_check
    assert sub.device_loopback is None and sub.resident_walks() == frozenset()
    cut = Engine._verify_cut(model, "LLM", sub.token_stop, sampler, sub.device_loopback)
    assert (cut.walk, cut.k) == ("decode", K) and set(cut._stop_ids) == {EOS}
    # with a plain node's mixed walk back, the engine would refuse the node at load
    mixed = SimpleNamespace(get_combined_graph_walks=_model(0).get_combined_graph_walks)
    with pytest.raises(RuntimeError, match=r"its verify walk 'decode' is in combined walks \['mixed'\]"):
        Engine._verify_cut(mixed, "LLM", sub.token_stop, sampler, sub.device_loopback)
    plain = _sub(0)
    assert plain.token_stop.verify_walk is None and plain.device_loopback is not None


def test_only_a_drafting_model_loads_the_mtp_layer():
    assert qwen3_5_name_remapper("mtp.fc.weight") is None
    assert qwen3_5_mtp_name_remapper("mtp.layers.0.self_attn.q_proj.weight") == "mtp.layers.0.self_attn.q_proj.weight"
    assert qwen3_5_mtp_name_remapper("model.language_model.norm.weight") == "model.norm.weight"


def test_the_mtp_layer_writes_the_kv_layer_past_the_stack():
    from mstar.model.qwen3_5.components.language_model import Qwen3_5ForCausalLM

    assert Qwen3_5ForCausalLM(_config()).mtp is None
    lm = Qwen3_5ForCausalLM(_config(mtp_num_draft_tokens=K))
    assert lm.mtp.layers[0].self_attn.layer == 4
    assert lm.checkpoint_rules().remap is qwen3_5_mtp_name_remapper


# ── the submodule's steps ──


def test_a_decode_step_verifies_a_block_on_both_arrays():
    step = _sub().declare_step("decode", [1, 2], [ARNodeInputs(input_seq_len=K + 1)] * 2)

    assert [seg.span for seg in step.segments] == [K + 1, K + 1]
    assert step.state[KV_CACHE] == ArrayStep(verify=True) and step.state[GDN_STATE] == ArrayStep(verify=True)
    assert step.state[MTP_SEED] == ArrayStep() and step.state[SAMPLER] == SampleStep(apply_penalty=False)


def test_a_prompt_step_writes_the_seed_and_counts_no_prompt():
    step = _sub().declare_step(PREFILL_TEXT, [1], [ARNodeInputs(input_seq_len=5, input_ids=torch.arange(5))])

    assert step.state[MTP_SEED] == ArrayStep() and not step.state[KV_CACHE].verify
    assert step.state[SAMPLER] == SampleStep(apply_penalty=False)
    plain = _sub(0).declare_step(PREFILL_TEXT, [1], [ARNodeInputs(input_seq_len=5, input_ids=torch.arange(5))])
    assert MTP_SEED not in plain.state and plain.state[SAMPLER].apply_penalty


def test_a_decode_row_is_the_verify_block_from_the_last_runs_last_token():
    sub = _sub()

    row = sub.prepare_inputs("decode", None, {"text_inputs": [torch.tensor([5, 6, 9])]})

    assert row.input_seq_len == K + 1 and row.input_ids.tolist() == [9]
    assert sub.get_input_sequence_len("decode", None, {}).seq_len == K + 1
    assert sub.speculative_input_seq_len("decode", None, 1) == K + 1


def test_a_verify_step_hands_its_rows_blocks_to_the_token_cut(monkeypatch):
    sub = _sub()
    tokens, accepted = torch.tensor([[20, 21, 22, 23], [30, 31, 32, 33]]), torch.tensor([3, 0])
    monkeypatch.setattr(sub, "_verify", lambda engine_inputs, input_ids, **tensors: (tokens, accepted))

    out = sub.forward_batched("decode", None, torch.tensor([1, 2]))

    assert out.row_outputs["new_token"] is tokens
    assert out.check_stop_buffers == {VERIFY_TOKENS: tokens, VERIFY_ACCEPTED: accepted}
    # the cut's verdict ends the loop
    info = SimpleNamespace(graph_walk="decode")
    host = HostRows((1, 2), {VERIFY_STOPPED: torch.tensor([False, True])})
    assert sub.check_stop_batched([1, 2], {1: info, 2: info}, host) == {2: {"decode_loop"}}


def test_a_chunk_reads_the_next_chunks_first_token_and_the_prompts_last_the_sampled_one():
    sub = _sub()
    prompt = ARNodeInputs(input_seq_len=6, input_ids=torch.tensor([10, 11, 12, 13, 14, 15]))

    first = sub.split_inputs(PREFILL_TEXT, None, prompt, 0, 4)
    last = sub.split_inputs(PREFILL_TEXT, None, prompt, 4, 6)

    assert first.kwargs[MTP_NEXT].tolist() == [14]
    assert MTP_NEXT not in last.kwargs
    assert not _sub(0).split_inputs(PREFILL_TEXT, None, prompt, 0, 4).kwargs


def test_a_prompt_step_stages_each_rows_next_token(monkeypatch):
    monkeypatch.setattr(LLMSubmodule, "_rope_in_graph", staticmethod(lambda engine_inputs, walk: True))
    sub = _sub()
    rows = [
        ARNodeInputs(input_seq_len=2, input_ids=torch.tensor([1, 2]), kwargs={MTP_NEXT: torch.tensor([3])}),
        ARNodeInputs(input_seq_len=3, input_ids=torch.tensor([4, 5, 6])),
    ]

    out = sub.preprocess(PREFILL_TEXT, SimpleNamespace(captured=True), rows)

    assert out[MTP_NEXT].tolist() == [3, -1]
    anchors = [ARNodeInputs(input_seq_len=K + 1, input_ids=torch.tensor([9])), ARNodeInputs(
        input_seq_len=K + 1, input_ids=torch.tensor([4]))]
    decode = sub.preprocess("decode", SimpleNamespace(captured=True), anchors)
    assert set(decode) == {"input_ids"} and decode["input_ids"].tolist() == [9, 4]


def test_decode_and_prompts_are_captured_and_the_decode_row_is_the_block():
    """A prompt step captures as a plain node's does, so a request doesn't compile the prompt path on its way: the
    first after startup took 17 s when it ran eagerly. No mixed step is captured, since none runs."""
    configs = _sub().get_accelerator_graph_configs(torch.device("cpu"))
    plain = _sub(0).get_accelerator_graph_configs(torch.device("cpu"))

    assert [c.capture_graph_walk for c in configs] == [c.capture_graph_walk for c in plain if c.capture_graph_walk
                                                       != MIXED] == ["decode", PREFILL_TEXT]
    decode = configs[0]
    assert decode.single_request_inputs.input_seq_len == K + 1
    assert decode.single_request_inputs.input_ids.tolist() == [0]


class _PromptLM:
    """The language model a prompt step's forward calls, as identities that keep what the MTP pass reads: the
    stack's output is its embedding, the token's id."""

    def __init__(self):
        self.embedded: list[torch.Tensor] = []

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        self.embedded.append(ids.clone())
        return ids.float()[:, None]

    def __call__(self, x: torch.Tensor, label: str, cos_sin) -> torch.Tensor:
        return x

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden

    def mtp(self, hidden: torch.Tensor, embeds: torch.Tensor, cos_sin, keep: torch.Tensor) -> torch.Tensor:
        return hidden.index_select(0, keep)


def test_a_captured_prompt_steps_padding_row_leaves_each_rows_next_token(monkeypatch):
    """The MTP pass reads each row's next token: the prompt's, and at a row's last the next chunk's first or the
    sampled one. A captured step pads its rows, and a padding row holds no tokens, so its last token is the real row's
    before it and its next token, stale in the static buffer, must not land there."""
    from mstar.model.qwen3_5 import submodules

    sub, lm = _sub(), _PromptLM()
    sub.model, sub.kv, sub.sampler = lm, None, None
    monkeypatch.setattr(sub, "decoder_kwargs", lambda *args, **kwargs: {"cos_sin": None})
    monkeypatch.setattr(sub, "_seed", lambda hidden: None)
    # a chunk of 3 tokens whose next chunk starts with 30, a prompt's last 2 tokens, then a padding row
    monkeypatch.setattr(submodules, "at_last_token", lambda kv, rows: torch.tensor([2, 4, 4]))
    monkeypatch.setattr(submodules, "sample", lambda sampler, logits: torch.tensor([70, 71, 72]))

    sub._forward(PREFILL_TEXT, None, torch.tensor([10, 11, 12, 20, 21]), **{MTP_NEXT: torch.tensor([30, -1, 5])})

    assert lm.embedded[-1].tolist() == [11, 12, 30, 21, 71]


# ── the draft passes ──


class _DenseKV:
    """The MTP layer's K/V as dense tensors a request, through the attention's state call (`add_read`): a step's rows
    attend causally over their request's entries and the step's rows before them, and a kept add appends the step's
    rows, where a scratch add (``keep=False``) doesn't. ``adds`` keeps each call's K/V, ``span`` rows a request."""

    def __init__(self, layer: int, cached: list[tuple[torch.Tensor, torch.Tensor]], span: int, scratch: bool):
        """``span`` rows a request each call, scratch adds alone where ``scratch``, kept adds alone where not."""
        self.layer, self.span, self.scratch = layer, span, scratch
        self.k, self.v = [k for k, _ in cached], [v for _, v in cached]
        self.adds: list[tuple[torch.Tensor, torch.Tensor]] = []

    def _add_read(self, layer, q, keep=None, *, k, v):
        n, span = len(self.k), self.span
        assert layer == self.layer and (keep is False) == self.scratch
        assert q.shape[0] == k.shape[0] == v.shape[0] == n * span
        self.adds.append((k.view(n, span, *k.shape[1:]).clone(), v.view(n, span, *v.shape[1:]).clone()))
        out = []
        for r in range(n):
            rows = slice(r * span, (r + 1) * span)
            keys, values = torch.cat([self.k[r], k[rows]]), torch.cat([self.v[r], v[rows]])
            group = q.shape[1] // keys.shape[1]
            # row i sees every earlier entry and the step's rows up to i
            mask = torch.ones(span, keys.shape[0], dtype=torch.bool).tril(self.k[r].shape[0])
            out.append(torch.nn.functional.scaled_dot_product_attention(
                q[rows].transpose(0, 1), keys.repeat_interleave(group, 1).transpose(0, 1),
                values.repeat_interleave(group, 1).transpose(0, 1), attn_mask=mask,
            ).transpose(0, 1))
            if keep is not False:
                self.k[r], self.v[r] = keys, values
        return torch.cat(out)


@pytest.mark.parametrize("k", [K, K + 1])
def test_each_draft_pass_is_the_mtp_layer_run_alone_at_its_own_position(monkeypatch, k):
    """`_propose`'s draft passes against the MTP layer run by hand, a token at a time: pass ``j`` at its row's
    position (the request's length so far plus ``j``), on the last pass's output and draft, over the entries the
    request's MTP rows left and the passes before it. On CPU in float32, with the attention over dense K/V: every
    pass's output agrees to rounding and the drafts are the same, where a pass at the row after its own is far off.
    The passes add their K/V as scratch, k + 1 rows a request, each pass's rows so far in order the hand run's. With
    the output gate and two KV heads of two query heads each, as the checkpoints have both."""
    from mstar.model.qwen3_5.components.language_model import Qwen3_5ForCausalLM

    config = _config(mtp_num_draft_tokens=k, attn_output_gate=True, num_attention_heads=4, num_key_value_heads=2)
    lm = Qwen3_5ForCausalLM(config).eval()
    gen = torch.Generator().manual_seed(k)
    with torch.no_grad():
        for param in lm.parameters():
            param.copy_(0.2 * torch.randn(param.shape, generator=gen))
    lengths = torch.tensor([5, 9])
    n, block, heads, dim = len(lengths), k + 1, config.num_key_value_heads, config.head_dim
    cached = [(torch.randn(int(m), heads, dim, generator=gen), torch.randn(int(m), heads, dim, generator=gen))
              for m in lengths]
    seed = {"hidden": torch.randn(n, config.hidden_size, generator=gen), "draft": torch.tensor([11, 42])}
    # the reference's own copy, which nothing `_propose` does to the seed reaches
    given = {name: tensor.clone() for name, tensor in seed.items()}
    attn = lm.mtp.layers[0].self_attn
    sub = _sub(k)
    sub.model = lm
    passes = []
    real = lm.mtp.forward_block_row
    monkeypatch.setattr(lm.mtp, "forward_block_row", lambda *args: passes.append(real(*args)) or passes[-1])

    with torch.no_grad():
        drafting = attn.state = _DenseKV(config.mtp_layer, cached, span=block, scratch=True)
        cos, sin = lm.model.build_text_cos_sin((lengths[:, None] + torch.arange(block)).view(-1), torch.float32)
        drafts = sub._propose(seed, cos.view(n, block, -1), sin.view(n, block, -1))

        assert drafts.shape == (n, k) and drafts[:, 0].tolist() == given["draft"].tolist() and len(passes) == k - 1

        def by_hand(h: torch.Tensor, draft: torch.Tensor, at: torch.Tensor) -> torch.Tensor:
            return lm.mtp(h, lm.embed(draft), lm.model.build_text_cos_sin(at, torch.float32))

        attn.state = _DenseKV(config.mtp_layer, cached, span=1, scratch=False)
        late = by_hand(given["hidden"], drafts[:, 0], lengths + 1)
        serial = attn.state = _DenseKV(config.mtp_layer, cached, span=1, scratch=False)
        h = given["hidden"]
        for row in range(k - 1):
            hand = by_hand(h, drafts[:, row], lengths + row)
            assert (passes[row] - hand).norm() <= 1e-5 * hand.norm(), row
            assert lm.logits(hand).argmax(-1).tolist() == drafts[:, row + 1].tolist(), row
            if row == 0:
                assert (late - hand).norm() > 1e-2 * hand.norm(), "a row off would pass the check"
            for field in (0, 1):
                got = drafting.adds[row][field][:, :row + 1]
                want = torch.cat([add[field] for add in serial.adds], 1)
                assert (got - want).norm() <= 1e-5 * want.norm(), (row, field)
            h = hand
