"""Inkling 2's config from ``config.json``: a variant the port doesn't implement, or a field it reads that is
missing, fails at load. Needs the checkpoint's config.json in the local Hugging Face cache."""

import json
import shutil

import pytest
from huggingface_hub import try_to_load_from_cache

from mstar.model.inkling2.config import Inkling2Config

CONFIG = try_to_load_from_cache("thinkingmachines/Inkling-2-Mini", "config.json")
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


@pytest.mark.parametrize("key,value", [("q_bias", True), ("n_shared_experts", 1), ("use_gate_bias", False)])
def test_a_variant_the_port_does_not_implement_is_refused(tmp_path, key, value):
    with pytest.raises(ValueError, match=f"text_config.{key} is"):
        Inkling2Config.from_hf(_write(tmp_path, lambda t: t.__setitem__(key, value)))


@pytest.mark.parametrize("key", ["d_rel", "loop_config", "sliding_window_size"])
def test_a_missing_field_is_named(tmp_path, key):
    with pytest.raises(ValueError, match=f"no '{key}'"):
        Inkling2Config.from_hf(_write(tmp_path, lambda t: t.pop(key)))


def test_the_node_precision_keeps_the_folded_taps_fp32(tmp_path):
    """bf16 weights, but the decode convolutions' folded taps stay fp32 with the reference's fp32 parameters
    (`_FP32_MODULES`), as the prompt steps compute the same taps in fp32; on the meta device, so no memory."""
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
    folded = {name: b.dtype for name, b in model.named_buffers() if name.endswith(".folded")}
    # every StaticConv: the attention and MoE outputs, and the static k and v
    assert len(folded) > 2 * 24 and set(folded.values()) == {torch.float32}
    assert model.model.layers[0].attn_conv.weight.dtype == torch.bfloat16


def test_a_config_without_an_eos_is_refused(tmp_path):
    raw = json.loads(open(CONFIG).read())
    raw.pop("eos_token_id", None)
    raw["text_config"].pop("eos_token_id", None)
    (tmp_path / "config.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="no 'eos_token_id'"):
        Inkling2Config.from_hf(tmp_path)
