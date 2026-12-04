"""The transformer loader and the snapshot's config reader, on a tiny random checkpoint:
no diffusers needed, so these run in CI's CPU job while the parity modules skip there."""

from __future__ import annotations

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from mstar.engine.precision import NodePrecision, apply_loaded_precision, apply_yaml_precision, fp32_names
from mstar.model.minimax_h3 import weight_loader
from mstar.model.minimax_h3.components.video_vae import H3VideoDecoder
from mstar.model.minimax_h3.config import DIT_NODE, PARTITION, H3Config
from mstar.model.minimax_h3.minimax_h3_model import H3Model
from mstar.model.minimax_h3.tests.tiny_checkpoint import CFG, random_checkpoint, write_snapshot_configs


def test_loader_refuses_a_partial_checkpoint(tmp_path):
    state = random_checkpoint(CFG)
    del state["blocks.1.mlp.fc2.weight"]
    (tmp_path / PARTITION / "transformer").mkdir(parents=True)
    save_file(state, str(tmp_path / PARTITION / "transformer" / "model.safetensors"))
    with pytest.raises(RuntimeError, match="unloaded"):
        weight_loader.build_transformer(
            H3Config(transformer=CFG), tmp_path, "cpu", precision=NodePrecision(torch.float32),
        )


def test_config_reads_the_checkpoint_json(tmp_path):
    write_snapshot_configs(tmp_path, CFG)
    config = H3Config.from_snapshot(tmp_path)
    assert config.transformer == CFG  # the unknown "_class_name" ignored, lists as tuples
    assert (config.video_shift, config.audio_shift) == (11.0, 2.5)
    assert config.image_token_id == 151655 and config.mrope_section == (24, 20, 20)
    assert config.text.hidden_size == 5120 and not config.text.fused_qkv
    assert config.text.max_sequence_length == config.text_max_positions == 262_144
    assert config.video_vae.latents_std == (2.0,) * 24 and config.video_vae.decoder_layers == 36
    assert config.video_encoder.channel_mult == (1, 2, 2, 4, 4, 8)
    assert config.audio_vae.sample_rate == 32000


def test_a_precision_block_that_widens_the_dit_loads_it_unrounded(tmp_path):
    """The modules a deployment widens are built fp32, so the checkpoint loads into them unrounded. The
    rest stays bf16, apart from the reference's own fp32 modules."""
    state = random_checkpoint(CFG)
    (tmp_path / PARTITION / "transformer").mkdir(parents=True)
    save_file(state, str(tmp_path / PARTITION / "transformer" / "model.safetensors"))
    model = H3Model(model_path_hf="unused", compile=False)
    model._snapshot = tmp_path
    model.set_config(H3Config(transformer=CFG))
    policy = apply_yaml_precision(
        model.get_node_precision(DIT_NODE), DIT_NODE, {"fp32_modules": ["transformer.blocks.0.*"]},
    )
    dit = apply_loaded_precision(model.get_submodule(DIT_NODE, precision=policy), policy).transformer
    widened, kept = dit.blocks[0].mlp.fc2.weight, dit.blocks[1].mlp.fc2.weight
    assert widened.dtype == torch.float32 and torch.equal(widened, state["blocks.0.mlp.fc2.weight"]), (
        "the block the deployment widened loaded rounded"
    )
    assert kept.dtype == torch.bfloat16 and torch.equal(kept, state["blocks.1.mlp.fc2.weight"].bfloat16()), (
        "a block the deployment left alone didn't load bf16"
    )
    assert dit.video_patch_proj.weight.dtype == torch.float32, "the reference's fp32 module loaded bf16"


def test_the_video_decoders_fp32_globs_match_every_norm_and_residual_scale():
    """The reference keeps every norm and residual scale in the decoder fp32. If a glob missed one, it
    would load bf16."""
    with torch.device("meta"):
        vae = H3VideoDecoder(H3Config().video_vae)
    expected = {name for name, module in vae.named_modules() if isinstance(module, (nn.RMSNorm, nn.LayerNorm))}
    expected |= {name for name, _ in vae.named_parameters() if name.rsplit(".", 1)[-1] in ("scale1", "scale2")}
    matched = fp32_names(vae, H3VideoDecoder.FP32_MODULES)
    missed, extra = sorted(expected - matched)[:3], sorted(matched - expected)[:3]
    assert matched == expected, f"the globs miss {missed} and add {extra}"
