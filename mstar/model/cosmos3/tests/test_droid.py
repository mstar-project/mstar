"""CPU-only structural checks for Cosmos3-Nano and Cosmos3-Nano-Policy-DROID.

The registry/config wiring checks always run. The checkpoint-structure checks
parse each checkpoint's JSON files and build the backbone on the ``meta``
device (shapes only, zero storage) — point ``COSMOS3_NANO_DIR`` /
``COSMOS3_DROID_DIR`` at local directories to run them (skipped otherwise).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from mstar.model.base import declared_resources
from mstar.model.cosmos3.components.transformer import Cosmos3OmniTransformer
from mstar.model.cosmos3.config import Cosmos3Config
from mstar.model.cosmos3.cosmos3_model import Cosmos3Model
from mstar.model.cosmos3.loader import (
    DROP_KEYS,
    cosmos3_name_remapper,
    read_transformer_weight_keys,
    read_transformer_weight_shapes,
    stacked_param_name,
    stacked_param_shapes,
)

NANO_DIR = Path(os.environ.get("COSMOS3_NANO_DIR", "/nonexistent-cosmos3-nano"))
DROID_DIR = Path(os.environ.get("COSMOS3_DROID_DIR", "/nonexistent-cosmos3-droid"))

needs_nano = pytest.mark.skipif(
    not NANO_DIR.exists(), reason="set COSMOS3_NANO_DIR to a Cosmos3-Nano dir"
)
needs_droid = pytest.mark.skipif(
    not DROID_DIR.exists(), reason="set COSMOS3_DROID_DIR to a Cosmos3-Nano-Policy-DROID dir"
)

# Nano has 36 layers * 22 + 22 non-layer == 814 index keys; DROID drops the five
# audio keys (modality embed + proj_in/out weight and bias): 814 - 5 == 809.
_NANO_FAMILY = [
    pytest.param(NANO_DIR, True, 814, 5, id="nano", marks=needs_nano),
    pytest.param(DROID_DIR, False, 809, 0, id="droid", marks=needs_droid),
]


def test_droid_registry_and_config_wiring() -> None:
    from mstar.api_server.openai.adapters import get_adapter
    from mstar.cli.main import DEFAULT_CONFIGS
    from mstar.model.registry import HF_MODELS, get_model_class

    assert get_model_class("cosmos3_droid") is Cosmos3Model
    assert HF_MODELS["cosmos3_droid"]["model_path_hf"] == "nvidia/Cosmos3-Nano-Policy-DROID"

    adapter = get_adapter("cosmos3_droid")
    assert adapter is not None and adapter.supports_images and adapter.supports_videos

    import mstar

    yaml_path = Path(mstar.__file__).resolve().parent.parent / "configs" / DEFAULT_CONFIGS["cosmos3_droid"]
    assert yaml_path.exists(), yaml_path

    import yaml

    cfg = yaml.safe_load(yaml_path.read_text())
    assert cfg["model"] == "cosmos3_droid"
    mk = cfg["model_kwargs"]
    # The released DROID policy sampling defaults, and the explicit statement
    # that this checkpoint serves no sound.
    assert mk["enable_sound"] is False
    assert mk["num_inference_steps_action"] == 4
    assert mk["guidance_scale_action"] == 3.0
    # The policy request defaults the empty checkpoint.json leaves out, and the
    # policy's 1 - gripper, as NVIDIA's RoboLab server serves it.
    assert mk["policy_action_chunk_size"] == 32 and mk["policy_conditioning_fps"] == 15.0
    assert mk["policy_domain_name"] == "droid_lerobot" and mk["inverted_action_dims"] == [7]
    # Every key is a config field (the model drops the others with a warning).
    assert set(mk) <= set(Cosmos3Config.__dataclass_fields__)
    node_names = {n for g in cfg["node_groups"] for n in g["node_names"]}
    assert "audio_decoder" not in node_names
    assert {"dit", "vae_encoder", "vae_decoder"} <= node_names


@pytest.mark.parametrize(("ckpt_dir", "has_sound", "_expected_keys", "_audio_keys"), _NANO_FAMILY)
def test_nano_family_config_roundtrip(ckpt_dir: Path, has_sound: bool, _expected_keys: int, _audio_keys: int) -> None:
    cfg = Cosmos3Config.from_pretrained(ckpt_dir)

    # Shared Nano-family transformer dimensions.
    assert cfg.num_hidden_layers == 36
    assert cfg.hidden_size == 4096
    assert cfg.num_attention_heads == 32
    assert cfg.num_key_value_heads == 8
    assert cfg.head_dim == 128
    assert cfg.intermediate_size == 12288

    # Action pathway + VAE + scheduler shared across Nano and DROID.
    assert cfg.action_gen is True
    assert cfg.max_action_dim == 64 and cfg.num_embodiment_domains == 32
    assert cfg.vae.z_dim == 48
    assert cfg.vae.scale_factor_spatial == 16 and cfg.vae.scale_factor_temporal == 4
    assert len(cfg.vae.latents_mean) == 48 and len(cfg.vae.latents_std) == 48
    assert cfg.scheduler.scheduler_type == "unipc"

    if has_sound:
        assert cfg.vocab_size == 151936 and cfg.rms_norm_eps == 1e-6
        assert tuple(cfg.rope_axes_dim) == (24, 20, 20) and cfg.mrope_interleaved is True
        assert cfg.rope_theta == 5_000_000.0
        assert cfg.unified_3d_mrope_temporal_modality_margin == 15000
        assert cfg.unified_3d_mrope_reset_spatial_ids is True
        assert cfg.base_fps == 24 and cfg.enable_fps_modulation is True
        assert cfg.latent_channel == 48 and cfg.latent_patch_size == 2 and cfg.patch_latent_dim == 192
        assert cfg.timestep_scale == 0.001 and cfg.joint_attn_implementation == "two_way"
        assert cfg.use_moe is True and cfg.qk_norm_for_diffusion is True and cfg.qk_norm_for_text is True
        assert cfg.sound_gen is True and cfg.sound_dim == 64
        assert cfg.scheduler.prediction_type == "flow_prediction" and cfg.scheduler.predict_x0 is True
        assert cfg.scheduler.solver_order == 2 and cfg.scheduler.solver_type == "bh2"
        assert cfg.scheduler.use_flow_sigmas is True and cfg.scheduler.use_karras_sigmas is True
    else:
        assert cfg.sound_gen is False and cfg.sound_dim is None
        assert cfg.scheduler.flow_shift == 1.0


@pytest.mark.parametrize(("ckpt_dir", "_has_sound", "expected_keys", "audio_keys"), _NANO_FAMILY)
def test_nano_family_loader_key_coverage(ckpt_dir: Path, _has_sound: bool, expected_keys: int, audio_keys: int) -> None:
    cfg = Cosmos3Config.from_pretrained(ckpt_dir)
    with torch.device("meta"):
        model = Cosmos3OmniTransformer(cfg)

    model_keys = set(model.state_dict().keys())
    index_keys = read_transformer_weight_keys(ckpt_dir)

    assert sum("audio" in k for k in index_keys) == audio_keys
    assert sum("audio" in k for k in model_keys) == audio_keys

    dropped = {k for k in index_keys if cosmos3_name_remapper(k) is None}
    assert dropped == set(DROP_KEYS), dropped

    mapped = {stacked_param_name(name) for k in index_keys if (name := cosmos3_name_remapper(k)) is not None}
    missing = model_keys - mapped
    unexpected = mapped - model_keys
    assert not missing, f"backbone params not covered by checkpoint: {sorted(missing)[:20]}"
    assert not unexpected, f"checkpoint keys with no backbone param: {sorted(unexpected)[:20]}"
    assert len(index_keys) == expected_keys, len(index_keys)


@pytest.mark.parametrize(("ckpt_dir", "_has_sound", "_expected_keys", "_audio_keys"), _NANO_FAMILY)
def test_nano_family_loader_shape_coverage(
    ckpt_dir: Path, _has_sound: bool, _expected_keys: int, _audio_keys: int,
) -> None:
    cfg = Cosmos3Config.from_pretrained(ckpt_dir)
    with torch.device("meta"):
        model = Cosmos3OmniTransformer(cfg)

    from safetensors import SafetensorError

    try:
        raw_shapes = read_transformer_weight_shapes(ckpt_dir)
    except (OSError, RuntimeError, ValueError, SafetensorError) as exc:
        pytest.skip(f"transformer shards unreadable: {exc}")
    ckpt_shapes = stacked_param_shapes(raw_shapes)

    model_shapes = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    mismatched = {
        k: {"model": s, "ckpt": ckpt_shapes.get(k)}
        for k, s in model_shapes.items()
        if s != ckpt_shapes.get(k)
    }
    assert not mismatched, mismatched


@needs_droid
def test_droid_sound_pathway_disabled() -> None:
    from mstar.engine.resources import KVSpec
    from mstar.model.cosmos3 import constants

    model = Cosmos3Model(model_path_hf=str(DROID_DIR))
    assert model.config.sound_gen is False
    assert model._sound_serving_enabled() is False

    # The sound walk and the audio_decoder node are not declared, so a config
    # without them serves every remaining walk.
    walks = model.get_graph_walk_graphs()
    assert constants.VIDEO_SOUND_GEN_WALK not in walks
    assert constants.ACTION_GEN_WALK in walks and constants.ACTION_VIDEO_GEN_WALK in walks
    # v1: the graph walks declare which nodes are served, and the DiT's paged
    # K/V shows up as a KVSpec among the declared resources rather than an engine type.
    served = {n for g in walks.values() for n in g.get_nodes()}
    assert "audio_decoder" not in served
    assert "dit" in served
    assert any(
        isinstance(s, KVSpec) and "dit" in s.nodes for s in declared_resources(model, {})
    )

    # A sound-requesting video request is rejected up front.
    with pytest.raises(ValueError, match="sound"):
        model._resolve_gen_params(
            {"num_frames": 17, "generate_sound": True}, ["text"], ["video"]
        )
