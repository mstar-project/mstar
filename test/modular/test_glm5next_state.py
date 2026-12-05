"""GLM-5.3-Flash builds the specs, steps and layouts it wrote by hand, apart from three named differences.

The hand-written specs and steps below are the reference, copied from the model as it stood before the port, so the
adapter can't pass by agreeing with itself. The differences: MTP's draft seed is its own Value's pool, where the KDA
pool held it as two blocks; on ``reduced`` the latent pool keeps ``64 * (k + 1)`` rows where the hand-written one
kept ``512 * (k + 1)``, since the declaration holds the context to ``min(index_topk, max_seq_len)``; and with vision,
the tower's ragged attention names the label its plans run under, which only a sequence shard reads, and the tower's
node has none.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

sys.path.insert(0, ".")
sys.path.insert(0, "test/modular")

import pytest
import torch
import yaml
from request_walks import walk_runtime
from test_state_ports import _assert_equal_per_key, _assert_steps_equal, _compute_dtype, _published, _StubResource

from mstar.engine.resources.attn.config import AttentionConfig, AttentionSpec, AttentionStep, AttnBackend
from mstar.engine.resources.attn.ragged.config import RaggedAttentionConfig, RaggedAttentionSpec
from mstar.engine.resources.kv.config import KVLayout, KVSpec, KVStep, PagedKVConfig
from mstar.engine.resources.linear_attn.config import (
    LinearAttnBackend,
    LinearAttnConfig,
    LinearAttnSpec,
    LinearAttnStep,
    LinearAttnVariant,
)
from mstar.engine.resources.recurrent.config import (
    DeltaNetGeometry,
    RecurrentBlockConfig,
    RecurrentStateConfig,
    RecurrentStateSpec,
    RecurrentStep,
)
from mstar.engine.resources.sampler.config import SamplerSpec, SamplerStep
from mstar.engine.resources.spec import apply_yaml_overrides
from mstar.engine.resources.step import Segment, SubmoduleStep
from mstar.engine.state import Span
from mstar.engine.state.adapters import StateSetup, kv_layouts, node_handles, node_resources
from mstar.engine.state.analysis import state_declaration_problems
from mstar.model.base import LabelLayout, enabled_resources, serving_resources
from mstar.model.components.block_loop_encoder import VISION_BLOCK_LOOP
from mstar.model.glm5_next.components.causal_lm import Glm5NextForCausalLM
from mstar.model.glm5_next.config import ATTN, COUNT, KDA, KDA_STATE, KV_CACHE, MTP_SEED, PROMPT_LEN, SAMPLER
from mstar.model.glm5_next.glm5_next_model import VISION, VISION_WALK, Glm5NextModel
from mstar.model.glm5_next.submodules import Glm5NextLLMSubmodule
from mstar.model.glm5_next.vision import Glm5NextVisionEncoderSubmodule
from mstar.model.keys import VISION_ATTN
from mstar.model.multimodal import MEDIA_LAYOUT, MEDIA_MASK, BytePatchNormalizer
from mstar.model.submodule_base import ARNodeInputs, engine_step

_MODELS = pytest.mark.parametrize("variant, k", [(None, 0), (None, 3), ("reduced", 0), ("reduced", 3)])


def _model(variant: str | None = None, k: int = 0, **kwargs) -> Glm5NextModel:
    return Glm5NextModel("x", mtp_num_draft_tokens=k, **({"config_variant": variant} if variant else {}), **kwargs)


def _hand_written(model: Glm5NextModel) -> list:
    """``get_node_resources`` as the model wrote it, with ``kv_rows`` and ``mla_cache_kpe`` written out."""
    cfg, k = model.config, model.config.mtp_num_draft_tokens
    kda_blocks = DeltaNetGeometry(
        num_k_heads=cfg.linear_num_heads, num_v_heads=cfg.linear_num_heads, head_k_dim=cfg.linear_head_dim,
        head_v_dim=cfg.linear_head_dim, conv_kernel_size=cfg.linear_conv_kernel_size,
    ).to_blocks(conv_dtype=model.kda_conv_dtype, speculative_tokens=k)
    if k:
        kda_blocks["mtp_hidden"] = RecurrentBlockConfig(
            shape=(cfg.hidden_size,), dtype=model.kda_conv_dtype, per_layer=False,
        )
        kda_blocks["mtp_draft"] = RecurrentBlockConfig(shape=(1,), dtype=torch.long, per_layer=False)
    kpe = 64 if k else 0
    return [
        KVSpec(resource_key=KV_CACHE, nodes={"LLM"}, config=PagedKVConfig(
            num_layers=len(cfg.full_attn_layer_indices) + (1 if k else 0), num_kv_heads=1,
            head_dim=cfg.kv_lora_rank + kpe, max_seq_len=cfg.max_seq_len * (k + 1),
            num_qo_heads=cfg.num_attention_heads, layout=KVLayout.MLA, kv_lora_rank=cfg.kv_lora_rank,
            qk_rope_head_dim=kpe, dtype=model.kda_conv_dtype,
        )),
        AttentionSpec(resource_key=ATTN, nodes={"LLM"}, config=AttentionConfig(
            kv_cache=KV_CACHE, backend=AttnBackend.FLASHINFER_MLA, sm_scale=cfg.qk_head_dim ** -0.5,
        )),
        SamplerSpec(
            resource_key=SAMPLER, nodes={"LLM"}, vocab_size=cfg.vocab_size, enable_repetition_penalty=True,
            enable_min_p=bool(model.sampling_defaults.get("min_p")),
        ),
        RecurrentStateSpec(resource_key=KDA_STATE, nodes={"LLM"}, config=RecurrentStateConfig(
            num_layers=len(cfg.kda_layer_indices), blocks=kda_blocks, max_slots=model.kda_max_requests + 1,
        )),
        LinearAttnSpec(resource_key=KDA, nodes={"LLM"}, config=LinearAttnConfig(
            recurrent_state=KDA_STATE, variant=LinearAttnVariant.KDA, backend=LinearAttnBackend.TRITON,
        )),
        *_hand_written_vision(model),
    ]


def _hand_written_vision(model: Glm5NextModel) -> list:
    """The tower's ragged attention, as the vision PR wrote it by hand before the port, when vision is on."""
    v = model.vision_config
    if v is None:
        return []
    return [RaggedAttentionSpec(
        resource_key=VISION_ATTN, nodes={"vision_encoder"},
        config=RaggedAttentionConfig(
            num_qo_heads=v.num_heads, num_kv_heads=v.num_heads, head_dim=v.head_dim,
            max_segments_per_step=Glm5NextVisionEncoderSubmodule.max_segments(v),
            # the tower is built bf16 and runs outside autocast
            dtype=torch.bfloat16,
        ),
    )]


def _reference(model: Glm5NextModel) -> list:
    """The hand-written specs with the three named differences."""
    cfg, k = model.config, model.config.mtp_num_draft_tokens
    specs = _hand_written(model)
    by_key = {spec.resource_key: spec for spec in specs}
    if VISION_ATTN in by_key:
        by_key[VISION_ATTN].labels = frozenset({"main"})
    by_key[KV_CACHE].config.max_seq_len = cfg.context_limit * (k + 1)
    kda = by_key[KDA_STATE].config
    if k:
        del kda.blocks["mtp_hidden"], kda.blocks["mtp_draft"]
        specs.append(RecurrentStateSpec(resource_key=MTP_SEED, nodes={"LLM"}, config=RecurrentStateConfig(
            num_layers=1, max_slots_of=KDA_STATE, blocks={
                "token": RecurrentBlockConfig(shape=(), dtype=torch.long),
                "hidden": RecurrentBlockConfig(shape=(cfg.hidden_size,), dtype=model.kda_conv_dtype),
                "draft": RecurrentBlockConfig(shape=(), dtype=torch.long),
            },
        )))
    return specs


@_MODELS
def test_specs_equal_the_hand_written_ones_apart_from_the_named_differences(variant, k):
    model = _model(variant, k)
    _assert_equal_per_key(enabled_resources(model, {}, StateSetup()), _reference(model))


def test_the_published_configs_are_the_three_shipped_ones():
    assert {path.stem for path in _published("Glm5NextModel")} == {
        "glm5_next_tp8", "glm5_next_tp8_mtp", "glm5_next_tp2_vision",
    }, "a config here that the port never compares would change with no test noticing"


@pytest.mark.parametrize("path", _published("Glm5NextModel"), ids=lambda path: path.stem)
def test_specs_equal_the_hand_written_ones_on_every_published_config(path):
    deployment = yaml.safe_load(path.read_text())
    model = Glm5NextModel("x", **deployment["model_kwargs"])
    expected = _reference(model)
    apply_yaml_overrides(expected, deployment)
    kv_dtype = _compute_dtype(model, deployment, expected)
    _assert_equal_per_key(serving_resources(model, deployment), expected, kv_dtype)


@_MODELS
def test_declarations_have_no_problems(variant, k):
    model = _model(variant, k)
    assert state_declaration_problems(model) == []


@_MODELS
def test_vision_specs_equal_the_hand_written_ones_and_declare_no_problem(variant, k):
    model = _model(variant, k, vision=True)
    _assert_equal_per_key(enabled_resources(model, {}, StateSetup()), _reference(model))
    assert state_declaration_problems(model) == []


def test_a_yaml_override_of_the_vision_ceiling_still_holds():
    model = _model("reduced", vision=True)
    overrides = {"resources": {VISION_ATTN: {"max_segments_per_step": 3}}}
    reference = _reference(model)
    apply_yaml_overrides(reference, overrides)
    specs = serving_resources(model, overrides)
    _assert_equal_per_key(specs, reference)
    assert {spec.resource_key: spec for spec in specs}[VISION_ATTN].config.max_segments_per_step == 3


@pytest.mark.parametrize("k", [0, 3])
def test_the_layout_converts_to_the_hand_written_one(k):
    model = _model(k=k, tokenizer_mode="byte")
    metadata = model.process_prompt("hello", ["text"], ["text"]).metadata
    assert "kv_layout" not in metadata, "a ported model returns its layout under state_layout"
    converted = kv_layouts(model.declare_state(), metadata["state_layout"], {})
    assert converted == {KV_CACHE: {"main": LabelLayout(
        spans=(Span("ids", "prefill", 5, 5, "text_inputs"),), growth=(("decode_loop", k + 1),),
    )}}


class _Stub(_StubResource):
    """Answers what the layers and the submodule ask at bind: the KDA resource takes a layer's gates, and a pool
    counts its free slots."""

    num_free_slots = 4

    def bind_layer(self, **gates):
        pass


@pytest.mark.parametrize("k", [0, 3])
def test_the_prompt_length_rides_the_decode_step_s_metadata(k):
    """``process_prompt`` hands the walk plan the prompt's length, which the decode steps' stop checks and guard read
    from their metadata, and the data worker drops a client's value under that key."""
    model = _model(k=k, tokenizer_mode="byte")
    metadata = model.process_prompt("hello", ["text"], ["text"]).metadata
    prefill, decode = model.walk_plan("LLM", ["text"], ["text"], {}, {PROMPT_LEN: metadata[PROMPT_LEN]})
    assert PROMPT_LEN not in prefill.step_metadata and decode.step_metadata[PROMPT_LEN] == 5
    assert PROMPT_LEN in model.INTERNAL_KWARGS, "a client could set the length every stop check reads"


def _node(model: Glm5NextModel) -> Glm5NextLLMSubmodule:
    media = VISION if model.vision_config is not None else None
    node = Glm5NextLLMSubmodule(Glm5NextForCausalLM(model.config), model.config, media=media)
    resources = {spec.resource_key: _Stub() for spec in node_resources(model)}
    node.bind_node_state(node_handles(model, "LLM", resources))
    return node


@pytest.mark.parametrize("k", [0, 3])
@pytest.mark.parametrize("walk", ["prefill", "decode"])
def test_steps_equal_the_hand_written_ones_apart_from_the_seed(walk, k):
    model = _model("reduced", k, kda_conv_dtype=torch.float32)
    spans = (7, 3) if walk == "prefill" else (k + 1, k + 1)
    rows = [ARNodeInputs(input_ids=torch.arange(span), input_seq_len=span) for span in spans]
    prompt = {rid: row.input_ids for rid, row in zip([1, 2], rows, strict=True)} if walk == "prefill" else {}
    steps = {
        KV_CACHE: KVStep(), ATTN: AttentionStep(causal=True),
        SAMPLER: SamplerStep(apply_penalty=True, prefill_tracked_tokens=prompt),
        KDA_STATE: RecurrentStep(), KDA: LinearAttnStep(),
    }
    if k and walk == "decode":
        # the verify and the drafts are argmaxes in the forward
        del steps[SAMPLER]
        steps[KDA] = LinearAttnStep(speculative=True)
    if k:
        steps[MTP_SEED] = RecurrentStep()
    segments = [Segment(request_id=rid, label="main", span=span) for rid, span in zip([1, 2], spans, strict=True)]
    step = engine_step(_node(model), walk, [1, 2], rows)
    _assert_steps_equal(step, SubmoduleStep(segments=segments, steps=steps))


@pytest.mark.parametrize("k", [0, 3])
def test_only_a_decode_step_is_input_free(k):
    """Under async scheduling the pre-plan declares and admits each decode step over the capture's template rows. The
    GPU thread runs that step when the model says the step reads nothing else, rather than declaring and admitting it
    again before the launch."""
    node = _node(_model("reduced", k, kda_conv_dtype=torch.float32))
    template = ARNodeInputs(input_ids=torch.zeros(1, dtype=torch.long), input_seq_len=k + 1)
    row = ARNodeInputs(input_ids=torch.tensor([7]), input_seq_len=k + 1)
    declared, real = (node.declare_step("decode", ["a", "b"], [one, one]) for one in (template, row))
    assert (declared.segments, declared.state) == (real.segments, real.state)
    assert node.step_is_input_free("decode") and not node.step_is_input_free("prefill"), (
        "the GPU thread would declare and admit every decode step again before its launch"
    )


@pytest.mark.parametrize("k", [0, 3])
def test_a_decode_row_from_prepare_inputs_has_the_template_row_s_span(k):
    """The engine runs the step a pre-plan declared over the capture's template rows on the model's word that every
    real decode row has the template's span. Without MTP the span is the number of ids the row is fed, so a decode
    row fed two would run a step declared and admitted for one, and nothing would refuse it."""
    node = _node(_model("reduced", k, kda_conv_dtype=torch.float32))
    template = node.get_accelerator_graph_configs(torch.device("cpu"))[0].single_request_inputs
    info = SimpleNamespace(
        request_id="r", resource_configs={}, dynamic_loop_iter_counts={}, step_metadata={PROMPT_LEN: 5},
    )
    # under MTP the row's input token is in the seed, and the loop carries the count alone
    signals = {COUNT: [torch.tensor([5, 0, 16, 1, 5])]} if k else {"text_inputs": [torch.tensor([7])]}
    row = node.prepare_inputs("decode", info, signals)
    declared, real = (node.declare_step("decode", ["a"], [one]) for one in (template, row))
    assert (declared.segments, declared.state) == (real.segments, real.state), (
        "the pre-plan's step is not the one the forward would declare for this row"
    )
    if not k:
        with pytest.raises(RuntimeError, match="a decode row of 2 ids"):
            node.prepare_inputs("decode", info, {"text_inputs": [torch.tensor([7, 8])]})


def test_only_the_first_decode_step_reads_the_prompt_length():
    """The walk plan puts the prompt's length in the decode steps' metadata, and a verify step's stop and its context
    check both read it. The first decode step puts it on the count edge, where the steps after it read it."""
    node = _node(_model("reduced", 3, kda_conv_dtype=torch.float32))
    info = SimpleNamespace(
        request_id="r", resource_configs={}, dynamic_loop_iter_counts={}, step_metadata={PROMPT_LEN: 5},
    )
    signals = {COUNT: [torch.tensor([1, -1, 16, 1, -1])]}
    first = node.prepare_inputs("decode", info, signals)
    assert first.kwargs == {"emitted": 1, "max_tokens": 16, "ignore_eos": 1, "prompt_len": 5}
    info.step_metadata = {}
    later = node.prepare_inputs("decode", info, {**signals, COUNT: [torch.tensor([4, 0, 16, 1, 5])]})
    assert later.kwargs["prompt_len"] == 5, "a later step would read the prompt's length through its info again"


def test_an_mtp_decode_row_loops_back_its_count_alone():
    """The worker holds a tensor a row for each signal a step outputs. The verify step's input token stays in the
    seed, so a row outputs its tokens and its count, and loops back the count alone."""
    model = _model("reduced", 3, kda_conv_dtype=torch.float32)
    consumed = walk_runtime(model.get_graph_walk_graphs()).get_consumed_edges("LLM", "LLM", "decode")
    assert {name for name, _ in consumed} == {COUNT}, "the decode loop carries a second edge a row"
    node, row = _node(model), {"new_token": [torch.tensor([11, 12])], COUNT: [torch.tensor([3, 0, 16, 1, 5])]}
    node.postprocess("r", SimpleNamespace(), row)
    assert set(row) == {"new_token", COUNT}, f"a verify step's row outputs {sorted(row)}"


@pytest.mark.parametrize("k", [0, 3])
def test_a_media_prefill_step_equals_the_text_prefill_s(k):
    """The media walk prefills a whole prompt as the text walk does: the same state, and its pads and sentinels
    among the tokens the penalty counts."""
    node = _node(_model("reduced", k, kda_conv_dtype=torch.float32, vision=True))
    rows = [ARNodeInputs(input_ids=torch.arange(span), input_seq_len=span) for span in (7, 3)]
    text, media = (engine_step(node, walk, [1, 2], rows) for walk in ("prefill", VISION_WALK))
    _assert_steps_equal(media, text)


def test_a_media_row_is_checked_as_the_scaffold_s_node_checks_it():
    """The media walk takes its rows through the scaffold's `prompt_media`, so a row count that misses the pads fails
    the request with the scaffold node's ValueError."""
    node = _node(_model("reduced", kda_conv_dtype=torch.float32, vision=True))
    layout = {"offset": [1], "tokens": [2], "output": [VISION.output], "grid": [[1, 2, 4]]}
    info = SimpleNamespace(
        request_id="r", resource_configs={}, dynamic_loop_iter_counts={}, step_metadata={MEDIA_LAYOUT: layout},
    )
    ids = torch.tensor([0, 240, 240, 3])
    row = node.prepare_inputs(VISION_WALK, info, {"text_inputs": [ids], VISION.output: [torch.zeros(2, 8)]})
    assert row.tensor_inputs[MEDIA_MASK].tolist() == [False, True, True, False]
    with pytest.raises(ValueError, match="vision_embeds has 3 rows for the prompt's 2 pads"):
        node.prepare_inputs(VISION_WALK, info, {"text_inputs": [ids], VISION.output: [torch.zeros(3, 8)]})


def _vision_node() -> Glm5NextVisionEncoderSubmodule:
    """The tower's node, bound to its declared state on stub resources."""
    model = _model("reduced", vision=True)
    normalizer = BytePatchNormalizer(torch.zeros(1), torch.ones(1))
    node = Glm5NextVisionEncoderSubmodule(torch.nn.Linear(1, 1), model.vision_config, "vision_embeds", normalizer)
    resources = {spec.resource_key: _StubResource() for spec in node_resources(model)}
    node.bind_node_state(node_handles(model, VISION.node, resources))
    return node


def test_the_vision_step_equals_the_hand_written_one():
    """Each image and frame group is its own segment of the tower's one non-causal attention, as it was by hand."""
    inputs = [SimpleNamespace(resource_step_info={"main": lengths}) for lengths in ((4, 4), (8,))]
    step = engine_step(_vision_node(), graph_walk=VISION_WALK, request_ids=[1, 2], inputs=inputs)
    reference = SubmoduleStep(
        segments=[Segment(1, "main", 4), Segment(1, "main", 4), Segment(2, "main", 8)],
        steps={VISION_ATTN: AttentionStep(causal=False)},
    )
    _assert_steps_equal(step, reference)


def test_a_leased_vision_step_declares_none_as_it_did():
    leases = {VISION_BLOCK_LOOP: object()}
    step = engine_step(_vision_node(), graph_walk=VISION_WALK, request_ids=[1], inputs=[], piecewise_leases=leases)
    assert step is None, "a leased step's attention is its region's, which would plan it twice"


def test_the_vision_capture_check_reads_the_ceiling_in_effect():
    node = _vision_node()
    node.vision.reads[VISION_ATTN].max_segments_per_step = 2
    assert node._fits_replay(16, 2) and not node._fits_replay(16, 3), "a YAML override should hold"


def test_the_vision_block_loop_captures_in_the_towers_dtype():
    """The tower runs without autocast, where the engine hands a region float32 (`_build_piecewise_runners`). Its
    bf16 hidden states in a float32 buffer would fail the capture, and the block loop would run eager."""
    node = _vision_node()
    config = node.get_piecewise_accelerator_graph_configs(torch.device("cpu"), torch.float32)[VISION_BLOCK_LOOP]
    buffers = config.make_static_inputs(SimpleNamespace(total_tokens=16))
    assert {name: t.dtype for name, t in buffers.items()} == dict.fromkeys(("hidden", "cos", "sin"), torch.bfloat16)
