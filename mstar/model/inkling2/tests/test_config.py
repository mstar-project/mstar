"""Inkling 2's config from ``config.json``: a variant the port doesn't implement, or a field it reads that is
missing, fails at load; ``hf_quant_config.json`` sets the logits' precision. Needs the checkpoint's config.json in
the local Hugging Face cache."""

import json
import shutil

import pytest
from huggingface_hub import try_to_load_from_cache

from mstar.model.inkling2.config import _UNEMBED, Inkling2Config, _unembed_fp32
from mstar.model.inkling2.inkling2_model import Inkling2Model

CONFIG = try_to_load_from_cache("thinkingmachines/Inkling-2-Mini", "config.json")
QUANT = try_to_load_from_cache("thinkingmachines/Inkling-2-Mini", "hf_quant_config.json")
pytestmark = pytest.mark.skipif(not isinstance(CONFIG, str), reason="Inkling 2's config.json is not in the cache")


def _write(tmp_path, edit):
    raw = json.loads(open(CONFIG).read())
    edit(raw["text_config"])
    (tmp_path / "config.json").write_text(json.dumps(raw))
    return tmp_path


def test_the_checkpoint_config_loads(tmp_path):
    shutil.copy(CONFIG, tmp_path / "config.json")
    c = Inkling2Config.from_hf(tmp_path)
    assert (c.num_hidden_layers, c.num_visits, c.d_rel, c.rel_extent) == (24, 48, 16, 1024)
    # no hf_quant_config.json: the model's bf16
    assert not c.unembed_fp32


@pytest.mark.skipif(not isinstance(QUANT, str), reason="Inkling 2's hf_quant_config.json is not in the cache")
def test_hf_quant_config_sets_the_logits_precision(tmp_path):
    # every worker downloads it, so a fresh cache and a warm one serve the same head
    assert "hf_quant_config.json" in Inkling2Model.METADATA_FILES
    shutil.copy(CONFIG, tmp_path / "config.json")
    shutil.copy(QUANT, tmp_path / "hf_quant_config.json")
    assert Inkling2Config.from_hf(tmp_path).unembed_fp32
    # the unembedding's group; an fp32 forward output only where fwd_output_dtype says so
    group = next(g for g in json.loads(open(QUANT).read())["model"]["parameter_groups"] if _UNEMBED in g["tensors"])
    assert _unembed_fp32({"model": {"parameter_groups": [group]}})
    for edit in ({"fwd_output_dtype": "bfloat16"}, {"compute_dtype": "mxfp8", "fwd_output_dtype": None}):
        g = {k: v for k, v in {**group, **edit}.items() if v is not None}
        assert not _unembed_fp32({"model": {"parameter_groups": [g]}})
    with pytest.raises(ValueError, match="forward output of 'float16'"):
        _unembed_fp32({"model": {"parameter_groups": [{**group, "fwd_output_dtype": "float16"}]}})


@pytest.mark.parametrize("key,value", [("q_bias", True), ("n_shared_experts", 1), ("use_gate_bias", False)])
def test_a_variant_the_port_does_not_implement_is_refused(tmp_path, key, value):
    with pytest.raises(ValueError, match=f"text_config.{key} is"):
        Inkling2Config.from_hf(_write(tmp_path, lambda t: t.__setitem__(key, value)))


def test_a_loop_repeating_layer_0_is_refused(tmp_path):
    with pytest.raises(ValueError, match="repeats layer 0"):
        Inkling2Config.from_hf(_write(tmp_path, lambda t: t["loop_config"].__setitem__("core_start", 0)))


@pytest.mark.parametrize("key", ["d_rel", "loop_config", "sliding_window_size"])
def test_a_missing_field_is_named(tmp_path, key):
    with pytest.raises(ValueError, match=f"no '{key}'"):
        Inkling2Config.from_hf(_write(tmp_path, lambda t: t.pop(key)))


def test_the_node_precision_keeps_a_routers_score_bias_fp32(tmp_path):
    """bf16 weights, the convolutions' taps among them, but a router's score bias stays fp32 with the reference's
    fp32 parameter (the experts' own dtypes), beside its bf16 weight; on the meta device, so no memory."""
    import torch

    from mstar.engine.precision import apply_precision
    from mstar.model.inkling2.components.language_model import Inkling2ForCausalLM
    from mstar.model.inkling2.inkling2_model import Inkling2Model

    shutil.copy(CONFIG, tmp_path / "config.json")
    config = Inkling2Config.from_hf(tmp_path)
    # Inkling 2 Mini's: NVFP4 experts, MXFP8 in the last four layers
    formats = {layer: "nvfp4" if layer < 20 else "mxfp8" for layer in range(config.num_hidden_layers)}
    with torch.device("meta"):
        model = Inkling2ForCausalLM(config, formats)
    apply_precision(model, object.__new__(Inkling2Model).get_node_precision("LLM"))
    assert model.model.layers[0].attn_conv.weight.dtype == torch.bfloat16
    experts = model.model.layers[0].experts
    assert (experts.gate_weight.dtype, experts.gate_bias.dtype) == (torch.bfloat16, torch.float32)


def test_a_config_without_an_eos_is_refused(tmp_path):
    raw = json.loads(open(CONFIG).read())
    raw.pop("eos_token_id", None)
    raw["text_config"].pop("eos_token_id", None)
    (tmp_path / "config.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="no 'eos_token_id'"):
        Inkling2Config.from_hf(tmp_path)
