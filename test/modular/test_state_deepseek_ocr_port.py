"""DeepSeek-OCR builds the specs and steps it wrote by hand, field for field.

Nothing in the engine changes when a model moves to declarations, because it sees the same objects. The hand-written
specs and steps below are the reference, copied from the model as it stood before the port, so the adapter can't pass
by agreeing with itself. Its vision node keeps no state: DeepEncoder attends in plain torch, as it did.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, ".")
sys.path.insert(0, "test/modular")

import pytest
import torch
import yaml
from test_startup_graph_validation import _FACTORIES
from test_state_ports import _assert_equal_per_key, _assert_steps_equal, _bind

from mstar.engine.resources.attn.config import AttentionConfig, AttentionSpec, AttentionStep
from mstar.engine.resources.kv.config import KVSpec, KVStep, PagedKVConfig
from mstar.engine.resources.position.config import PositionConfig, PositionSpec, PositionStep
from mstar.engine.resources.sampler.config import SamplerSpec, SamplerStep
from mstar.engine.resources.spec import apply_yaml_overrides
from mstar.engine.resources.step import Segment, SubmoduleStep
from mstar.engine.state import SampleSettings
from mstar.engine.state.adapters import StateSetup
from mstar.engine.state.analysis import state_declaration_problems
from mstar.model.base import enabled_resources, serving_resources
from mstar.model.deepseek_ocr.components.language_model import DeepseekOCRLanguageModel
from mstar.model.deepseek_ocr.submodules import DeepseekOCRLLMSubmodule
from mstar.model.keys import MIXED
from mstar.model.multimodal_decoder import MIXED_SPLIT
from mstar.model.submodule_base import ARNodeInputs, engine_step

PUBLISHED = Path(__file__).parents[2] / "configs" / "deepseek_ocr.yaml"


def _deepseek_ocr(tmp_path, monkeypatch, **model_kwargs):
    return _FACTORIES["DeepseekOCRModel"]("deepseek_ocr", model_kwargs, tmp_path, monkeypatch)


def _reference(model) -> list:
    config = model.config
    return [
        KVSpec(resource_key="kv_cache", nodes={"LLM"}, config=PagedKVConfig(
            num_layers=config.num_hidden_layers, num_qo_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads, head_dim=config.head_dim, max_seq_len=model.max_seq_len,
        )),
        AttentionSpec(resource_key="attn", nodes={"LLM"}, config=AttentionConfig(
            kv_cache="kv_cache", splits=(MIXED_SPLIT,),
        )),
        PositionSpec(resource_key="rope", nodes={"LLM"}, config=PositionConfig(
            kv_cache="kv_cache", rotary_dim=config.head_dim, interleave=False, rope_theta=config.rope_theta,
            rope_table_dtype=torch.bfloat16,
        )),
        SamplerSpec(
            resource_key="sampler", nodes={"LLM"}, vocab_size=config.vocab_size, enable_repetition_penalty=True,
            enable_min_p=bool(model.sampling_defaults.get("min_p")),
        ),
    ]


@pytest.mark.parametrize("max_seq_len", [None, 4096], ids=["checkpoint", "shorter"])
def test_deepseek_ocr_specs_equal_the_hand_written_ones(tmp_path, monkeypatch, max_seq_len):
    """A shorter ``max_seq_len`` reaches the array, not the checkpoint's limit."""
    model = _deepseek_ocr(tmp_path, monkeypatch, **({} if max_seq_len is None else {"max_seq_len": max_seq_len}))
    assert model.max_seq_len == (max_seq_len or model.config.max_position_embeddings)
    _assert_equal_per_key(enabled_resources(model, {}, StateSetup()), _reference(model))
    assert state_declaration_problems(model) == []


def test_deepseek_ocr_specs_equal_the_hand_written_ones_on_its_published_config(tmp_path, monkeypatch):
    deployment = yaml.safe_load(PUBLISHED.read_text())
    model = _deepseek_ocr(
        tmp_path, monkeypatch, max_seq_len=deployment["max_seq_len"], **deployment["model_kwargs"],
    )
    expected = _reference(model)
    apply_yaml_overrides(expected, deployment)
    _assert_equal_per_key(serving_resources(model, deployment), expected)


def test_deepseek_ocr_writes_no_spec_by_hand(tmp_path, monkeypatch):
    assert _deepseek_ocr(tmp_path, monkeypatch).get_node_resources() == []


def test_deepseek_ocr_samples_through_the_contracts_settings(tmp_path, monkeypatch):
    configs = _deepseek_ocr(tmp_path, monkeypatch).get_request_resource_configs(
        ["image", "text"], ["text"], {"temperature": 0.5},
    )
    assert isinstance(configs["sampler"], SampleSettings), "the request would skip the sampler's name and draws checks"
    assert configs["sampler"].temperature == 0.5


def test_deepseek_ocr_layers_each_carry_their_own_kv_layer(tmp_path, monkeypatch):
    """The other CPU tests never step the LLM's layers, so a missing or wrong index would first fail on a GPU."""
    config = _deepseek_ocr(tmp_path, monkeypatch).config
    with torch.device("meta"):
        layers = DeepseekOCRLanguageModel(config).layers
    assert [None if layer.self_attn.layer is None else int(layer.self_attn.layer) for layer in layers] == list(
        range(config.num_hidden_layers),
    ), "a layer would add and read another layer's KV, or none"


def _llm(model) -> DeepseekOCRLLMSubmodule:
    return _bind(DeepseekOCRLLMSubmodule(None, model.config, model.encoders), model)


def _reference_step(rids, inputs, prefill_tokens, advance) -> SubmoduleStep:
    return SubmoduleStep(
        segments=[
            Segment(request_id=rid, label="main", span=inp.input_seq_len) for rid, inp in zip(rids, inputs, strict=True)
        ],
        steps={
            "kv_cache": KVStep(),
            "attn": AttentionStep(causal=True),
            "sampler": SamplerStep(apply_penalty=True, prefill_tracked_tokens=prefill_tokens),
            "rope": PositionStep(advance=advance),
        },
    )


def test_deepseek_ocr_decode_step_equals_the_hand_written_one(tmp_path, monkeypatch):
    llm = _llm(_deepseek_ocr(tmp_path, monkeypatch))
    rids, inputs = [1, 2], [ARNodeInputs(input_seq_len=1), ARNodeInputs(input_seq_len=1)]
    step = engine_step(llm, graph_walk="decode", request_ids=rids, inputs=inputs)
    _assert_steps_equal(step, _reference_step(rids, inputs, {}, None))


def test_deepseek_ocr_prefill_text_step_equals_the_hand_written_one(tmp_path, monkeypatch):
    llm = _llm(_deepseek_ocr(tmp_path, monkeypatch))
    rids = [1, 2]
    inputs = [ARNodeInputs(input_seq_len=n, input_ids=torch.arange(n)) for n in (5, 3)]
    step = engine_step(llm, graph_walk="prefill_text", request_ids=rids, inputs=inputs)
    _assert_steps_equal(step, _reference_step(rids, inputs, {1: inputs[0].input_ids, 2: inputs[1].input_ids}, None))


def test_deepseek_ocr_mixed_step_equals_the_hand_written_one(tmp_path, monkeypatch):
    llm = _llm(_deepseek_ocr(tmp_path, monkeypatch))
    rids = [1, 2]
    inputs = [
        ARNodeInputs(input_seq_len=1, graph_walk="decode"),
        ARNodeInputs(input_seq_len=3, input_ids=torch.arange(3), graph_walk="prefill_text"),
    ]
    step = engine_step(llm, graph_walk=MIXED, request_ids=rids, inputs=inputs)
    _assert_steps_equal(step, _reference_step(rids, inputs, {2: inputs[1].input_ids}, None))


def test_deepseek_ocr_prefill_vision_step_equals_the_hand_written_one(tmp_path, monkeypatch):
    """A page's prompt advances the position counter by its own length, its image rows included."""
    llm = _llm(_deepseek_ocr(tmp_path, monkeypatch))
    tokens = torch.arange(6)
    inputs = [ARNodeInputs(input_seq_len=6, input_ids=tokens, resource_step_info=6)]
    step = engine_step(llm, graph_walk="prefill_vision", request_ids=[1], inputs=inputs)
    _assert_steps_equal(step, _reference_step([1], inputs, {1: tokens}, (6,)))
