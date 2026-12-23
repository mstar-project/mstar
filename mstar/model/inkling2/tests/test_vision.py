"""Inkling 2's vision tower pieces on CPU: its config's checks, the loader filling the shared ViT attention's fused
q/k/v from the checkpoint's separate tensors in two files, and that attention, with Inkling's paired-channel rope,
against the formula it implements."""

import math

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from mstar.model.inkling2.components.vision import (
    Inkling2VisionConfig,
    PairedRopeAttention,
    VisionLayer,
)
from mstar.model.inkling2.weight_loader import load_inkling2_vision_weights

VISION = {"hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 4, "mlp_ratio": 2.0,
          "native_patch_size": 4, "adapter_merge_size": 2, "posemb_grid_size": 4, "projection_hidden_dim": 16,
          "text_hidden_size": 24}


def _config(**edits) -> Inkling2VisionConfig:
    return Inkling2VisionConfig.from_hf({"vision_config": {**VISION, **edits}, "text_config": {"hidden_size": 24}})


def test_left_out_fields_take_the_reference_defaults():
    c = _config()
    assert (c.intermediate_size, c.layer_norm_eps, c.projector_bias, c.rope_theta, c.hidden_act) == \
        (64, 1e-5, False, 10000.0, "gelu")


def test_the_names_and_values_the_reference_reads_too():
    """save_pretrained's canonical names, a top-level rope_theta and the "default" rope, as transformers reads them."""
    c = _config(patch_size=8, spatial_merge_size=1, rope_theta=500.0, rope_parameters={"rope_type": "default"})
    assert (c.patch_size, c.merge, c.rope_theta) == (8, 1, 500.0)


def test_the_served_tower_keeps_its_rope_frequencies_fp32():
    """The node's precision casts the tower to bf16 but for its rope frequencies, which bf16 would round."""
    from mstar.engine.precision import apply_precision
    from mstar.model.inkling2.components.vision import Inkling2VisionTower
    from mstar.model.inkling2.inkling2_model import Inkling2Model

    tower = apply_precision(Inkling2VisionTower(_config(), "s"),
                            object.__new__(Inkling2Model).get_node_precision("vision_encoder"))
    assert tower.rotary.inv_freq.dtype == torch.float32
    assert tower.layers[0].self_attn.qkv.weight.dtype == torch.bfloat16


@pytest.mark.parametrize("edits,error", [
    ({"hidden_act": "silu"}, "hidden_act"),
    ({"num_channels": 1}, "num_channels"),
    ({"rope_parameters": {"rope_type": "linear"}}, "axial"),
    ({"model_type": "siglip"}, "inkling2_vision"),
    ({"text_hidden_size": 48}, "text model's hidden size"),
])
def test_a_variant_the_port_does_not_implement_is_refused(edits, error):
    with pytest.raises(ValueError, match=error):
        _config(**edits)


class _Segment:
    """One image's attention, as the node's state array serves a layer: non-causal over every row added."""

    def __init__(self):
        self.k = self.v = None

    def add(self, layer, k, v):
        self.k, self.v = k, v

    def read(self, layer, q):
        scores = torch.einsum("thd,shd->hts", q.float(), self.k.float()) / math.sqrt(q.shape[-1])
        return torch.einsum("hts,shd->thd", scores.softmax(-1), self.v.float()).to(q.dtype)


def test_the_paired_rope_attention_is_its_formula():
    torch.manual_seed(0)
    c = _config()
    attn = PairedRopeAttention(c, attn_key="s", array="s", layer=0)
    attn.bind_state({"s": _Segment()})
    x = torch.randn(7, c.hidden_size)
    angles = torch.randn(7, c.head_dim // 2).repeat_interleave(2, dim=-1)
    cos, sin = angles.cos(), angles.sin()
    q, k, v = attn.qkv(x).view(7, 3, c.num_heads, c.head_dim).unbind(1)

    def rot(t: torch.Tensor) -> torch.Tensor:
        """Each adjacent pair (a, b) turned by its angle, as the complex number a + bi."""
        turned = torch.view_as_complex(t.unflatten(-1, (-1, 2))) * torch.polar(torch.ones(()), angles[:, None, ::2])
        return torch.view_as_real(turned).flatten(-2)

    want = attn.proj(_attend(rot(q), rot(k), v).reshape(7, -1))
    torch.testing.assert_close(attn(x, cos, sin), want)


def _attend(q, k, v):
    s = _Segment()
    s.add(0, k, v)
    return s.read(0, q)


def test_the_loader_fills_the_fused_qkv_from_separate_tensors_in_two_files(tmp_path):
    torch.manual_seed(0)
    c = _config()

    class _Tower(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([VisionLayer(c, 0, "s")])

    d, inter = c.hidden_size, c.intermediate_size
    pre = "model.visual.backbone.layers.0."
    tensors = {f"{pre}self_attn.{n}_proj.{p}": torch.randn(d, d) if p == "weight" else torch.randn(d)
               for n in ("q", "k", "v", "out") for p in ("weight", "bias")}
    tensors |= {f"{pre}mlp.c_fc.weight": torch.randn(inter, d), f"{pre}mlp.c_fc.bias": torch.randn(inter),
                f"{pre}mlp.c_proj.weight": torch.randn(d, inter), f"{pre}mlp.c_proj.bias": torch.randn(d)}
    tensors |= {f"{pre}{n}.{p}": torch.randn(d) for n in ("ln_1", "ln_2") for p in ("weight", "bias")}
    tensors |= {f"{pre}ls_1.gamma": torch.randn(d), f"{pre}ls_2.gamma": torch.randn(d)}
    keys = sorted(tensors)
    save_file({k: tensors[k] for k in keys[::2]}, str(tmp_path / "model-00001-of-00002.safetensors"))
    save_file({k: tensors[k] for k in keys[1::2]}, str(tmp_path / "model-00002-of-00002.safetensors"))
    tower = _Tower()
    filled = load_inkling2_vision_weights(tower, tmp_path)
    attn = tower.layers[0].self_attn
    want = torch.cat([tensors[f"{pre}self_attn.{n}_proj.weight"] for n in "qkv"])
    torch.testing.assert_close(attn.qkv.weight.data, want)
    torch.testing.assert_close(attn.qkv.bias.data, torch.cat([tensors[f"{pre}self_attn.{n}_proj.bias"] for n in "qkv"]))
    torch.testing.assert_close(tower.layers[0].mlp.linear_fc1.weight.data, tensors[f"{pre}mlp.c_fc.weight"])
    assert {"layers.0.self_attn.qkv.weight:q", "layers.0.self_attn.qkv.bias:v"} <= filled
    # a missing shard is named
    del tensors[f"{pre}self_attn.k_proj.bias"]
    for f in tmp_path.glob("*.safetensors"):
        f.unlink()
    save_file(tensors, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="qkv.bias:k"):
        load_inkling2_vision_weights(_Tower(), tmp_path)


def test_an_image_past_the_token_limit_is_refused_and_one_at_it_is_taken():
    """The limit counts whole tiles, so a partly filled one counts too."""
    from mstar.model.inkling2.inkling2_model import Inkling2Model
    from mstar.model.inkling2.processing import MAX_IMAGE_TOKENS

    model = object.__new__(Inkling2Model)
    model._image_settings = {"tile": 1, "mean": 0.5, "std": 0.5, "rescale": 1 / 255}
    taken = model._image_intake(torch.zeros(3, 64, 128, dtype=torch.uint8), {})
    assert taken.inputs["pixel_values"].shape[0] == MAX_IMAGE_TOKENS
    with pytest.raises(ValueError, match=f"at most {MAX_IMAGE_TOKENS} tokens per image"):
        model._image_intake(torch.zeros(3, 64, 129, dtype=torch.uint8), {})


def test_an_image_over_the_token_limit_is_refused_before_its_pixels_are_decoded(tmp_path, monkeypatch):
    import torchvision
    from PIL import Image, ImageFile

    from mstar.model.inkling2.inkling2_model import Inkling2Model
    from mstar.model.inkling2.processing import MAX_IMAGE_TOKENS

    model = object.__new__(Inkling2Model)
    model._image_settings = {"tile": 40}
    path = tmp_path / "thin.png"
    # one pixel into a tile past the limit, with few pixels, so only the token limit can refuse it
    Image.new("L", (MAX_IMAGE_TOKENS * 40 + 1, 1)).save(path)

    def decode(*args, **kwargs):
        pytest.fail("the pixels of an image over the limit were decoded")

    monkeypatch.setattr(ImageFile.ImageFile, "load", decode)
    monkeypatch.setattr(torchvision.io, "decode_image", decode)
    with pytest.raises(ValueError, match=f"tokens per image, and this one takes {MAX_IMAGE_TOKENS + 1}"):
        model.load_image(str(path), "cpu")
    path.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="not in a format this server can read"):
        model.load_image(str(path), "cpu")


def test_16bit_gray_png_with_trns_composites_on_checkerboard(tmp_path):
    """A 16-bit grayscale PNG with a tRNS color key scales down by >> 8 and blends transparent pixels onto the
    checkerboard instead of clipping >255 to white."""
    import numpy as np
    from PIL import Image

    from mstar.model.inkling2.processing import on_checkerboard
    from mstar.model.media_limits import read_image

    path = tmp_path / "gray16_trns.png"
    arr = np.full((16, 16), 0x4000, dtype=np.uint16)
    arr[0, 0] = 0x1234  # transparent color key
    Image.fromarray(arr).save(path, transparency=0x1234)
    rgb = read_image(str(path), rgb=True, composite=on_checkerboard)
    assert rgb.shape == (3, 16, 16) and rgb.dtype == torch.uint8
    assert rgb[:, 0, 0].tolist() == [204, 204, 204]
    assert rgb[:, 1, 1].tolist() == [0x40, 0x40, 0x40]


def test_vision_processor_and_tokenizer_validation(tmp_path):
    import json
    from types import SimpleNamespace

    from mstar.model.inkling2.processing import load_image_settings
    from mstar.model.inkling2.prompt import IMAGE_MARKER_ID, IMAGE_SLOT_ID

    vocab = {"<|content_image|>": IMAGE_MARKER_ID, "<|unused_200054|>": IMAGE_SLOT_ID}
    tok = SimpleNamespace(convert_tokens_to_ids=vocab.get)
    (tmp_path / "config.json").write_text(json.dumps({"image_token_id": IMAGE_SLOT_ID}))
    settings = {
        "image_token": "<|unused_200054|>",
        "image_processor": {
            "image_processor_type": "Inkling2ImageProcessor",
            "do_convert_rgb": True, "do_rescale": True, "do_normalize": True,
            "image_mean": [0.5] * 3, "image_std": [0.5] * 3, "rescale_factor": 1 / 255,
            "size": {"height": 40, "width": 40},
        },
    }
    proc_path = tmp_path / "processor_config.json"
    proc_path.write_text(json.dumps(settings))
    out = load_image_settings(tmp_path, tok, 40)
    assert out == {"tile": 40, "mean": 0.5, "std": 0.5, "rescale": 1 / 255}

    proc_path.write_text(json.dumps({**settings, "image_token": "<|content_image|>"}))
    with pytest.raises(ValueError, match="image_token"):
        load_image_settings(tmp_path, tok, 40)

    proc_path.write_text(json.dumps({
        **settings, "image_processor": {**settings["image_processor"], "size": {"height": 40, "width": 20}},
    }))
    with pytest.raises(ValueError, match="size"):
        load_image_settings(tmp_path, tok, 40)

    for key, value in (
        ("image_processor_type", "Other"), ("do_convert_rgb", False), ("do_rescale", False), ("do_normalize", False),
        ("image_mean", [0.0, 0.5, 0.5]), ("image_std", [0.0] * 3), ("rescale_factor", 0),
    ):
        proc_path.write_text(json.dumps({
            **settings, "image_processor": {**settings["image_processor"], key: value},
        }))
        with pytest.raises(ValueError, match=key):
            load_image_settings(tmp_path, tok, 40)

    proc_path.write_text(json.dumps(settings))
    with pytest.raises(ValueError, match="image marker"):
        load_image_settings(tmp_path, SimpleNamespace(convert_tokens_to_ids=lambda token: IMAGE_SLOT_ID), 40)

    (tmp_path / "config.json").write_text(json.dumps({"image_token_id": IMAGE_MARKER_ID}))
    with pytest.raises(ValueError, match="image_token_id"):
        load_image_settings(tmp_path, tok, 40)
