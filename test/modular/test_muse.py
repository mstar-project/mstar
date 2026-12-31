"""Muse Glimmer on CPU, no weights: config, layer math, vision index helpers,
weight routing, and the prompt's pad expansion.

The text stack runs against a plain transliteration of the reference's layer
(sandwich norms, gated attention, NoPE global layers, softcapped logits) with
stand-in attention, KV and RoPE resources, which checks the fused-residual
loop and the norm placement. The vision helpers are checked against
``F.grid_sample`` and against the reference's own index algorithms, ported
here verbatim.
"""

from __future__ import annotations

import json
import math

import pytest
import torch
import torch.nn.functional as F

from mstar.conductor.request_info import FINAL_PREFILL
from mstar.distributed.communication import CommGroup
from mstar.engine.resources.step import StepContext
from mstar.engine.state import Array, ArrayStep, Segment, SubmoduleStep
from mstar.engine.state.adapters import StateSetup, _resolve, build_handle, node_resources, sampling_configs
from mstar.model.components.distributed.linear import RowParallelLinear
from mstar.model.loader.base import apply_stacked
from mstar.model.muse.components.text import (
    GatedQKVParallelLinear,
    MuseGlimmerForCausalLM,
)
from mstar.model.muse.components.vision import (
    _interpolation,
    _merge_order,
    tower_inputs,
)
from mstar.model.muse.config import (
    ATTN_FULL,
    ATTN_SLIDING,
    KV_CACHE,
    ROPE,
    MuseGlimmerConfig,
    MuseGlimmerVisionConfig,
)
from mstar.model.muse.weight_loader import (
    _STACKED_PARAMS,
    _VISION_STACKED,
    text_name_remapper,
    vision_name_remapper,
)

N_LAYERS = 8


def unit_rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    """The reference's weightless RMSNorm, in fp32 (the test's own copy)."""
    xf = x.float()
    return (xf * torch.pow(xf.pow(2).mean(-1, keepdim=True) + eps, -0.5)).to(x.dtype)
SLIDING = ["sliding_attention"] * 3 + ["full_attention"]


def _raw_config(layers: int = N_LAYERS) -> dict:
    types = (SLIDING * layers)[:layers]
    return {
        "image_token_id": 9, "video_token_id": 8,
        "out_hidden_size": 64, "projector_hidden_size": 32,
        "text_config": {
            "num_hidden_layers": layers, "hidden_size": 64, "intermediate_size": 96,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
            "vocab_size": 64, "layer_types": types,
            "layer_rope_theta": [5e5 if t == "sliding_attention" else 0 for t in types],
            "sliding_window": 5, "max_position_embeddings": 128,
            "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8, "qk_scale_factor": 3.87,
            "output_multiplier": 0.25, "final_logit_softcapping": 20.0,
            "bos_token_id": 0, "eos_token_id": 1,
            "rope_parameters": {"rope_theta": 5e5, "rope_type": "default"},
        },
        "vision_config": {
            "hidden_size": 16, "intermediate_size": 32, "num_attention_heads": 2,
            "num_hidden_layers": 4, "patch_size": 14, "patch_temporal": 2, "merge_size": 2,
            "pos_emb_height": 4, "pos_emb_width": 4,
            "layer_types": ["window_attention"] * 3 + ["full_attention"],
            "rope_parameters": {"rope_theta": 10000.0},
        },
    }


@pytest.fixture
def ckpt_dir(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(_raw_config()))
    (tmp_path / "generation_config.json").write_text(json.dumps({
        "eos_token_id": [1, 7], "temperature": 1.0, "top_p": 0.95, "top_k": 64,
    }))
    return tmp_path


# --- config -------------------------------------------------------------------


def _write(tmp_path, raw):
    (tmp_path / "config.json").write_text(json.dumps(raw))
    return tmp_path


@pytest.mark.parametrize("key", ["num_experts", "n_routed_experts", "moe_intermediate_size"])
def test_a_mixture_of_experts_config_is_refused(tmp_path, key):
    raw = _raw_config()
    raw["text_config"][key] = 8
    with pytest.raises(ValueError, match="MoE"):
        MuseGlimmerConfig.from_hf(_write(tmp_path, raw))


@pytest.mark.parametrize("change", ["rotated full layer", "other theta"])
def test_rope_off_the_sliding_layers_or_at_another_theta_is_refused(tmp_path, change):
    raw = _raw_config()
    thetas = raw["text_config"]["layer_rope_theta"]
    if change == "rotated full layer":
        thetas[3] = 5e5
    else:
        thetas[0] = 1e4
    with pytest.raises(ValueError, match="rope theta"):
        MuseGlimmerConfig.from_hf(_write(tmp_path, raw))


@pytest.mark.parametrize("change, match", [
    ({"projector_hidden_act": "silu"}, "adapter's activation"),
    # the 30B's name for it
    ({"text_config": {"hidden_activation": "gelu"}}, "MLP's activation"),
    ({"text_config": {"layer_types": ["sliding_attention"] * N_LAYERS, "layer_rope_theta": [5e5] * N_LAYERS}},
     "sliding and full attention layers, both"),
    ({"text_config": {"rope_parameters": {"rope_theta": 5e5, "rope_type": "yarn", "factor": 8.0}}},
     "rope is a default one"),
    ({"vision_config": {"layer_types": ["window_attention"] * 3 + ["sliding_attention"]}},
     "window and full attention layers"),
    ({"text_config": {"num_hidden_layers": N_LAYERS + 1}}, "layer_types names"),
], ids=["projector act", "mlp act", "all sliding", "scaled rope", "vision layer kind", "layer count"])
def test_a_checkpoint_fact_the_port_builds_in_is_checked(tmp_path, change, match):
    raw = _raw_config()
    for key, value in change.items():
        raw[key] = {**raw[key], **value} if isinstance(value, dict) else value
    path = _write(tmp_path, raw)
    with pytest.raises(ValueError, match=match):
        MuseGlimmerVisionConfig.from_hf(path)
        MuseGlimmerConfig.from_hf(path)


def test_the_root_adapter_and_image_token_fields_are_required(tmp_path):
    for key in ("out_hidden_size", "projector_hidden_size", "image_token_id"):
        raw = _raw_config()
        del raw[key]
        with pytest.raises(KeyError, match=key):
            (MuseGlimmerVisionConfig if key != "image_token_id" else MuseGlimmerConfig).from_hf(
                _write(tmp_path, raw)
            )


def test_a_config_reads_as_the_reference_s(tmp_path, caplog):
    """An absent softcap, logit multiplier or query scale takes the reference
    config's default, the vision tower's last norm the text stack's eps, and
    a key this port does not read is named."""
    raw = _raw_config()
    for key in ("final_logit_softcapping", "output_multiplier", "qk_scale_factor"):
        del raw["text_config"][key]
    raw["text_config"]["rms_norm_eps"] = 1e-6
    raw["text_config"]["attn_logit_softcapping"] = 50.0
    with caplog.at_level("WARNING", logger="mstar.model.muse.config"):
        cfg = MuseGlimmerConfig.from_hf(_write(tmp_path, raw))
    assert "attn_logit_softcapping" in caplog.text
    assert cfg.attn_scale == pytest.approx(3.87 / 4)
    lm = MuseGlimmerForCausalLM(cfg)
    torch.nn.init.normal_(lm.lm_head.weight)
    x = torch.randn(3, 64)
    head = lm.lm_head(x).float() * 0.19611613513818404
    torch.testing.assert_close(lm.logits(x), 20.0 * torch.tanh(head / 20.0))
    assert MuseGlimmerVisionConfig.from_hf(tmp_path).text_rms_norm_eps == 1e-6


def test_config_reads_the_checkpoint(ckpt_dir):
    cfg = MuseGlimmerConfig.from_hf(ckpt_dir)
    assert cfg.is_sliding == [True, True, True, False] * 2
    assert cfg.sliding_window == 5
    assert cfg.attn_scale == pytest.approx(3.87 / 4)
    # the tokenizer's eos and generation_config's <|eot|>
    assert cfg.stop_token_ids == {1, 7}
    vision = MuseGlimmerVisionConfig.from_hf(ckpt_dir)
    assert (vision.head_dim, vision.window_patches, vision.text_hidden_size) == (8, 4, 64)


# --- text stack against the reference layer -------------------------------------


def _rope(x, pos, theta):
    dim = x.shape[-1]
    inv = 1.0 / theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim)
    freqs = pos[:, None].float() * inv
    emb = torch.cat([freqs, freqs], -1)
    cos, sin = emb.cos()[:, None], emb.sin()[:, None]
    half = dim // 2
    rot = torch.cat([-x[..., half:], x[..., :half]], -1)
    return x * cos + rot * sin


def _attend(q, k, v, scale, window_left):
    """Causal GQA over one sequence, optionally windowed."""
    n = q.shape[0]
    rep = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
    scores = torch.einsum("qhd,khd->hqk", q.float(), k.float()) * scale
    i = torch.arange(n)
    visible = i[None, :] <= i[:, None]
    if window_left >= 0:
        visible &= i[None, :] >= i[:, None] - window_left
    scores = scores.masked_fill(~visible, float("-inf"))
    return torch.einsum("hqk,khd->qhd", scores.softmax(-1), v.float()).to(q.dtype)


class _Attn:
    """Attends the step's own k and v, which a kernel that takes them at the read is handed."""

    requires_kv_write = False

    def __init__(self, scale, window_left):
        self.scale, self.window_left = scale, window_left

    def run(self, q, label=None, kv_cache_layer=None, k=None, v=None, layer_idx=None):
        return _attend(q, k, v, self.scale, self.window_left)


class _KV:
    """Holds no pages: a kept add's write lands nowhere, and the reads take k and v at the read."""

    def write_kv(self, k, v, layer_idx=None, label=None, tokens=None):
        pass

    def layer_view(self, i):
        return None

    def opens_label(self, rid, label):
        return True


class _Pos:
    def __init__(self, theta):
        self.theta = theta

    def apply_qk(self, q, k, label, rope_dtype=None):
        pos = torch.arange(q.shape[0])
        return _rope(q, pos, self.theta), _rope(k, pos, self.theta)


def _gemma(x, w, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * (1 + w.float())).to(x.dtype)


def _reference_logits(model: MuseGlimmerForCausalLM, ids: torch.Tensor, cfg: MuseGlimmerConfig):
    """The reference's forward, written as its modules are, from our weights."""
    lm = model.model
    h = unit_rms(lm.embed_tokens.weight[ids], cfg.rms_norm_eps)
    nh, nkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    for i, layer in enumerate(lm.layers):
        w = layer.self_attn.qkvg_proj.weight
        q_w, g_w, k_w, v_w = w.split([nh * hd, nh * hd, nkv * hd, nkv * hd])
        x = _gemma(h, layer.input_layernorm.weight, cfg.rms_norm_eps)
        q = unit_rms((x @ q_w.T).view(-1, nh, hd), cfg.rms_norm_eps) * cfg.qk_scale_factor
        k = unit_rms((x @ k_w.T).view(-1, nkv, hd), cfg.rms_norm_eps)
        v = (x @ v_w.T).view(-1, nkv, hd)
        if cfg.layer_rope_theta[i]:
            pos = torch.arange(ids.shape[0])
            q, k = _rope(q, pos, cfg.rope_theta), _rope(k, pos, cfg.rope_theta)
        window = cfg.sliding_window - 1 if cfg.is_sliding[i] else -1
        a = _attend(q, k, v, hd ** -0.5, window).reshape(-1, nh * hd)
        a = (a * torch.sigmoid(x @ g_w.T)) @ layer.self_attn.o_proj.weight.T
        h = h + _gemma(a, layer.post_attention_layernorm.weight, cfg.post_norm_eps)
        x = _gemma(h, layer.pre_feedforward_layernorm.weight, cfg.rms_norm_eps)
        gate, up = (x @ layer.mlp.gate_up_proj.weight.T).chunk(2, -1)
        m = (F.silu(gate) * up) @ layer.mlp.down_proj.weight.T
        h = h + _gemma(m, layer.post_feedforward_layernorm.weight, cfg.post_norm_eps)
    hf = h.float()
    h = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps) * lm.norm.weight).to(h.dtype)
    logits = (h @ model.lm_head.weight.T) * cfg.output_multiplier
    return cfg.final_logit_softcapping * torch.tanh(logits.float() / cfg.final_logit_softcapping)


class _SumOfOneGroup(CommGroup):
    """Two ranks whose partial sums are this one's and zeros: the reduce is the
    identity, and each call is counted, the norm-fused ones apart."""

    def __init__(self):
        super().__init__(my_global_rank=0, my_group_rank=0, group_members=[0, 1])
        self.reduces = 0
        self.norm_reduces = 0

    def all_reduce(self, input_):
        self.reduces += 1
        return input_

    def allreduce_rmsnorm(self, *args, **kwargs):
        self.norm_reduces += 1
        return super().allreduce_rmsnorm(*args, **kwargs)


def _kv_handle(model, resources):
    """The handle of ``model``'s declared KV cache, over ``resources``."""
    (array,) = [array for array in model.declare_state() if isinstance(array, Array) and array.name == KV_CACHE]
    return build_handle(array, resources, _resolve([array], StateSetup()))


@pytest.mark.parametrize("tp", [1, 2])
def test_the_text_stack_matches_the_reference_layer(model_dir, tp):
    from mstar.model.muse.glimmer_model import MuseGlimmerModel

    torch.manual_seed(0)
    cfg = MuseGlimmerConfig.from_hf(model_dir)
    model = MuseGlimmerForCausalLM(cfg).double()
    group = _SumOfOneGroup() if tp == 2 else None
    if group is not None:
        # every reduce goes through the group: the post-norms' and any the
        # row-parallel projections would make themselves
        model.model.comm_group = group
        for m in model.modules():
            if isinstance(m, RowParallelLinear):
                m.comm_group, m.tp_size = group, group.world_size
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.2)
    # the stand-ins take the scale, window and theta the model declares, so a wrong one fails against the reference
    muse = MuseGlimmerModel(str(model_dir))
    specs = {spec.resource_key: spec for spec in node_resources(muse)}
    sliding, full = specs[ATTN_SLIDING].config, specs[ATTN_FULL].config
    resources = {
        KV_CACHE: _KV(),
        ATTN_SLIDING: _Attn(sliding.sm_scale, sliding.sliding_window - 1),
        ATTN_FULL: _Attn(full.sm_scale, -1),
        ROPE: _Pos(specs[ROPE].config.rope_theta),
    }
    kv = _kv_handle(muse, resources)
    for module in model.modules():
        if hasattr(module, "bind_state"):
            module.bind_state({KV_CACHE: kv})
    # long enough that the 5-token window cuts the sliding layers off
    ids = torch.randint(0, cfg.vocab_size, (13,))
    step = SubmoduleStep(segments=[Segment(1, "main", len(ids))], state={KV_CACHE: ArrayStep()})
    step.set_ctx(StepContext((1,), "prefill_text", 0, False))
    kv.begin_step(step)
    hidden = model.model(model.model.embed(ids), label="main")
    ours = model.logits(hidden)
    ref = _reference_logits(model, ids, cfg)
    # the norms compute in fp32 on both sides; the rest is fp64
    assert torch.allclose(ours, ref, atol=1e-4, rtol=1e-4), (ours - ref).abs().max()
    if group is not None:
        # once a projection: in its post-norm, not also in the linear
        assert group.norm_reduces == group.reduces == 2 * cfg.num_hidden_layers


# --- vision index helpers ----------------------------------------------------------


def _vision_config():
    return MuseGlimmerVisionConfig(
        hidden_size=16, intermediate_size=32, num_attention_heads=2, num_hidden_layers=4,
        patch_size=14, patch_temporal=2, merge_size=2, pos_emb_height=4, pos_emb_width=4,
        layer_types=["window_attention"] * 3 + ["full_attention"],
        out_hidden_size=64, projector_hidden_size=32, text_hidden_size=64,
    )


GRIDS = [[(1, 6, 10)], [(1, 4, 4), (2, 8, 2)], [(1, 12, 8)]]


@pytest.mark.parametrize("grid", GRIDS, ids=str)
def test_the_position_resample_matches_grid_sample(grid):
    side = 4
    table = torch.randn(side * side, 3, dtype=torch.float64)
    idx, w = _interpolation(grid, side)
    ours = (table[idx] * w[:, :, None].double()).sum(1)
    refs = []
    for t, h, wd in grid:
        img = table.T.reshape(1, 3, side, side)
        ys = (torch.arange(h, dtype=torch.float64) + 0.5) / h * 2 - 1
        xs = (torch.arange(wd, dtype=torch.float64) + 0.5) / wd * 2 - 1
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        sample = F.grid_sample(
            img, torch.stack([gx, gy], -1)[None], mode="bilinear",
            padding_mode="zeros", align_corners=False,
        )
        refs.append(sample[0].reshape(3, -1).T.repeat(t, 1))
    assert torch.allclose(ours, torch.cat(refs), atol=1e-6)


def _reference_window_index(grid, window):
    """transformers' `get_vision_window_index` at spatial_merge_size 1."""
    window_index, cu, offset = [], [0], 0
    for t, h, w in grid:
        index = torch.arange(t * h * w).reshape(t, h, w)
        pad_h, pad_w = window - h % window, window - w % window
        nh, nw = (h + pad_h) // window, (w + pad_w) // window
        padded = F.pad(index, (0, pad_w, 0, pad_h), "constant", -100)
        padded = padded.reshape(t, nh, window, nw, window).permute(0, 1, 3, 2, 4)
        padded = padded.reshape(t, nh * nw, window, window)
        lens = (padded != -100).sum([2, 3]).reshape(-1)
        flat = padded.reshape(-1)
        window_index.append(flat[flat != -100] + offset)
        cu.extend((lens.cumsum(0) + cu[-1]).tolist())
        offset += t * h * w
    cu = torch.unique_consecutive(torch.tensor(cu))
    return torch.cat(window_index), tuple(torch.diff(cu).tolist())


def _reference_shuffle_index(grid, merge):
    """transformers' `get_vision_pixel_shuffle_index`."""
    out, offset = [], 0
    for t, h, w in grid:
        perm = torch.arange(h * w).view(h // merge, merge, w // merge, merge).permute(0, 2, 1, 3).reshape(-1)
        if t > 1:
            perm = (perm[None] + (torch.arange(t) * h * w)[:, None]).reshape(-1)
        out.append(perm + offset)
        offset += t * h * w
    return torch.cat(out)


@pytest.mark.parametrize("grid", GRIDS, ids=str)
def test_window_and_output_order_match_the_reference(grid):
    config = _vision_config()
    ti = tower_inputs(grid, config)
    ref_index, ref_lengths = _reference_window_index(grid, config.window_patches)
    assert torch.equal(ti.window_index, ref_index)
    assert ti.window_lengths == ref_lengths
    assert ti.frame_lengths == tuple(h * w for t, h, w in grid for _ in range(t))
    # the reference un-permutes with argsort, then shuffles
    x = torch.arange(len(ref_index))[ref_index]
    assert torch.equal(x[ti.output_index], x[torch.argsort(ref_index)][_reference_shuffle_index(grid, 2)])
    assert torch.equal(_merge_order(grid, 2), _reference_shuffle_index(grid, 2))
    # (w + 1, h + 1) in window order
    h0, w0 = grid[0][1], grid[0][2]
    first = ti.rope_positions[ti.window_index.argsort()][: h0 * w0]
    assert torch.equal(first[w0 + 1], torch.tensor([2, 2]))


def test_the_tower_s_indices_are_built_on_the_cpu():
    """`prepare_inputs` runs on the worker's main thread, where a tensor
    built on the device waits for the step in flight; `preprocess` moves them."""
    from types import SimpleNamespace

    from mstar.model.multimodal import MEDIA_LAYOUT
    from mstar.model.muse.submodules import VisionEncoderSubmodule

    encoder = object.__new__(VisionEncoderSubmodule)
    encoder.config = _vision_config()
    encoder.get_device = lambda: torch.device("meta")
    encoder.output = "vision_embeds"
    layout = {"offset": [1], "tokens": [6], "output": ["vision_embeds"], "grid": [[1, 4, 6]]}
    fwd_info = SimpleNamespace(step_metadata={MEDIA_LAYOUT: layout})
    out = encoder.prepare_inputs("prefill_vision", fwd_info, {"pixel_values": [torch.zeros(24, 1176)]})
    assert {t.device.type for t in out.tensor_inputs.values()} == {"cpu"}


def test_passes_of_whole_images_embed_a_prompt_as_one_pass_does(monkeypatch):
    """The tower's indices count from a prompt's first patch, and a pass starts at another one."""
    from types import SimpleNamespace

    from mstar.model.components.block_loop_encoder import VISION_BLOCK_LOOP
    from mstar.model.muse.components.vision import MuseGlimmerVisionModel
    from mstar.model.muse.config import VISION_FULL, VISION_WINDOW
    from mstar.model.muse.submodules import VisionEncoderSubmodule

    config, planned = _vision_config(), []
    encoder = VisionEncoderSubmodule(MuseGlimmerVisionModel(config).eval(), config, "vision_embeds")
    # attention reads the plan of its pass, so the block loop stands in as one that mixes no patches
    monkeypatch.setattr(encoder.model, "encode", lambda x, cos, sin: x * cos.sum(-1, keepdim=True))
    monkeypatch.setattr(encoder, "_replay_block_loop", lambda *args: planned.append(args[-1]))
    grid = [(1, 4, 6), (1, 8, 4), (1, 6, 6)]
    ti, patches = tower_inputs(grid, config), sum(t * h * w for t, h, w in grid)
    tensors = {name: value for name, value in ti._asdict().items() if isinstance(value, torch.Tensor)}
    tensors["pixel_values"] = torch.randn(patches, config.patch_dim)
    lengths = {VISION_WINDOW: ti.window_lengths, VISION_FULL: ti.frame_lengths}
    engine_inputs = SimpleNamespace(request_ids=["r"], piecewise_leases={VISION_BLOCK_LOOP: object()})

    def embeds():
        with torch.no_grad():
            out = encoder.forward("prefill_vision", engine_inputs, segment_lengths=lengths, **tensors)
        return out["vision_embeds"][0]

    whole = embeds()
    encoder.max_pass_patches = 75
    torch.testing.assert_close(embeds(), whole)  # on some CPUs a product rounds by its number of rows
    assert [spans[VISION_FULL] for spans in planned[1:]] == [[24, 32], [36]]
    assert [sum(spans[VISION_WINDOW]) for spans in planned[1:]] == [56, 36], "a pass holds its images' windows"


def test_an_image_compiles_no_part_of_the_tower_again():
    """The engine compiles `compile_regions` and warms them with its calls at start-up, on an accelerator only."""
    from torch._dynamo.testing import CompileCounter

    from mstar.model.muse.components.vision import MuseGlimmerVisionModel
    from mstar.model.muse.submodules import VisionEncoderSubmodule

    config = _vision_config()
    encoder = VisionEncoderSubmodule(MuseGlimmerVisionModel(config).eval(), config, "vision_embeds")
    regions, compiles = encoder.compile_regions(), CompileCounter()
    assert set(regions) == {"model.embed", "model.project"} | {f"model.layers.{i}" for i in range(4)}
    embed = torch.compile(encoder.model.embed, dynamic=True, backend=compiles)
    project = torch.compile(encoder.model.project, dynamic=True, backend=compiles)
    with torch.no_grad():
        for part, name in ((embed, "model.embed"), (project, "model.project")):
            for args in regions[name]:
                part(*args)
        warmed = compiles.frame_count
        for grid in (*GRIDS, [(1, 2, 2)]):
            tensors = {k: v for k, v in tower_inputs(grid, config)._asdict().items() if isinstance(v, torch.Tensor)}
            hidden, _, _ = embed(torch.zeros(sum(t * h * w for t, h, w in grid), config.patch_dim), **tensors)
            project(hidden, **tensors)
    assert compiles.frame_count == warmed


def test_the_vision_rope_frequencies_survive_a_cast_to_bf16():
    from mstar.model.muse.components.vision import MuseGlimmerVisionModel

    rope = MuseGlimmerVisionModel(_vision_config()).rotary_emb
    exact = rope.inv_freq.clone()
    rope.to(torch.bfloat16)
    assert rope.inv_freq.dtype == torch.float32
    assert torch.equal(rope.inv_freq, exact)


# --- weights ------------------------------------------------------------------------


def _checkpoint_text_names(layers: int):
    names = ["lm_head.weight", "model.language_model.embed_tokens.weight", "model.language_model.norm.weight"]
    for i in range(layers):
        p = f"model.language_model.layers.{i}."
        names += [p + s + ".weight" for s in (
            "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj",
            "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
            "input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        )]
    return names


def test_every_text_parameter_has_a_checkpoint_tensor(ckpt_dir):
    with torch.device("meta"):
        model = MuseGlimmerForCausalLM(MuseGlimmerConfig.from_hf(ckpt_dir))
    targets = {}
    for name in _checkpoint_text_names(N_LAYERS):
        target, shard = apply_stacked(text_name_remapper(name), _STACKED_PARAMS)
        targets.setdefault(target, set()).add(shard)
    params = {n for n, _ in model.named_parameters()}
    assert params == set(targets)
    # the attention gate does not land in the MLP's gate_up
    assert targets["model.layers.0.self_attn.qkvg_proj.weight"] == {"q", "gate", "k", "v"}
    assert targets["model.layers.0.mlp.gate_up_proj.weight"] == {0, 1}


def test_every_vision_parameter_has_a_checkpoint_tensor():
    from mstar.model.muse.components.vision import MuseGlimmerVisionModel

    config = _vision_config()
    with torch.device("meta"):
        tower = MuseGlimmerVisionModel(config)
    names = [
        "model.vision_tower.patch_embedder.patch_embedding.weight",
        "model.vision_tower.patch_embedder.position_embedding_table.weight",
        "model.vision_adapter.fc1.weight", "model.vision_adapter.fc2.weight",
        "model.vision_projection.weight",
    ] + [f"model.vision_tower.{n}.{p}" for n in ("ln_pre", "ln_post") for p in ("weight", "bias")]
    for i in range(config.num_hidden_layers):
        for mod in ("attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj",
                    "mlp.fc1", "mlp.fc2", "norm1", "norm2"):
            names += [f"model.vision_tower.layers.{i}.{mod}.{p}" for p in ("weight", "bias")]
    targets: dict[str, set] = {}
    for name in names:
        target, shard = apply_stacked(vision_name_remapper(name), _VISION_STACKED)
        targets.setdefault(target, set()).add(shard)
    assert set(targets) == {n for n, _ in tower.named_parameters()}
    # the split q/k/v land in the shared block's one fused projection
    assert targets["layers.0.attn.qkv.weight"] == {"q", "k", "v"}
    assert vision_name_remapper("model.language_model.norm.weight") is None


def test_the_vision_checkpoint_loads_and_refuses_a_tensor_with_no_parameter(tmp_path):
    """The checkpoint's split q/k/v land in the shared block's fused rows, and
    its MLP under the shared names. A weighted norm or a bias this port lacks
    would otherwise be dropped, and the tower would run without it."""
    from safetensors.torch import save_file

    from mstar.model.muse.components.vision import MuseGlimmerVisionModel
    from mstar.model.muse.weight_loader import load_vision_weights

    tower = MuseGlimmerVisionModel(_vision_config())
    prefixes = {
        "adapter_fc1.": "model.vision_adapter.fc1.", "adapter_fc2.": "model.vision_adapter.fc2.",
        "projection.": "model.vision_projection.",
    }

    def checkpoint_name(ours: str) -> str:
        for prefix, theirs in prefixes.items():
            if ours.startswith(prefix):
                return theirs + ours[len(prefix):]
        return "model.vision_tower." + ours

    # as the checkpoint stores them: q, k and v apart, the MLP as fc1/fc2
    tensors = {}
    for name, param in tower.named_parameters():
        name = checkpoint_name(name).replace(".mlp.linear_fc", ".mlp.fc")
        if ".attn.qkv." in name:
            for shard, part in zip("qkv", torch.randn_like(param).chunk(3), strict=True):
                tensors[name.replace(".attn.qkv.", f".attn.{shard}_proj.")] = part.contiguous()
        else:
            tensors[name] = param.detach().clone()
    save_file(tensors, str(tmp_path / "model.safetensors"))
    load_vision_weights(tower, tmp_path)
    split = [tensors[f"model.vision_tower.layers.0.attn.{s}_proj.weight"] for s in "qkv"]
    assert torch.equal(tower.layers[0].attn.qkv.weight, torch.cat(split))
    tensors["model.vision_tower.layers.0.attn.q_norm.weight"] = torch.ones(8)
    save_file(tensors, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="no parameter here"):
        load_vision_weights(tower, tmp_path)


@pytest.mark.parametrize("rank", [0, 1])
def test_the_fused_gate_is_sharded_with_its_queries(rank):
    heads, kv_heads, hd, hidden = 4, 2, 3, 5
    layer = GatedQKVParallelLinear(
        CommGroup(my_global_rank=rank, my_group_rank=rank, group_members=[0, 1]),
        hidden_size=hidden, head_size=hd, total_num_heads=heads, total_num_kv_heads=kv_heads,
    )
    sizes = {"q": heads, "gate": heads, "k": kv_heads, "v": kv_heads}
    full = {s: torch.randn(n * hd, hidden) for s, n in sizes.items()}
    for shard, w in full.items():
        layer.weight_loader(layer.weight, w, shard)
    q, g, k, v = layer.weight.split([2 * hd, 2 * hd, hd, hd])
    rows = slice(rank * 2 * hd, (rank + 1) * 2 * hd)
    assert torch.equal(q, full["q"][rows])
    assert torch.equal(g, full["gate"][rows])
    assert torch.equal(k, full["k"][rank * hd:(rank + 1) * hd])
    assert torch.equal(v, full["v"][rank * hd:(rank + 1) * hd])


# --- prompt ----------------------------------------------------------------------------

SPECIALS = [
    "<|begin_of_text|>", "<|end_of_text|>", "<|start|>", "<|message|>", "<|eot|>",
    "<|image_start|>", "<|image_end|>", "<|eom|>", "<|video|>", "<|patch|>",
]
TEMPLATE = (
    "{{- bos_token -}}<|start|>system<|message|>sys {{ reasoning_strength | default('high') }}<|eot|>"
    "{%- for m in messages -%}<|start|>{{ m.role }}<|message|>"
    "{%- for p in m.content -%}{%- if p.type == 'image' -%}<|patch|>"
    "{%- else -%}{{ p.text }}{%- endif -%}{%- endfor -%}<|eot|>{%- endfor -%}"
    "{%- if add_generation_prompt -%}<|start|>assistant{%- endif -%}"
)


@pytest.fixture
def model_dir(ckpt_dir):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    vocab = {t: i for i, t in enumerate(SPECIALS)}
    for word in ("system", "user", "assistant", "sys", "high", "low", "Describe", "this", "and", "[UNK]"):
        vocab[word] = len(vocab)
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens(SPECIALS)
    # as the checkpoint's: the post-processor prepends BOS by itself
    tok.post_processor = processors.TemplateProcessing(
        single="<|begin_of_text|> $A", special_tokens=[("<|begin_of_text|>", 0)],
    )
    tok.save(str(ckpt_dir / "tokenizer.json"))
    (ckpt_dir / "tokenizer_config.json").write_text(json.dumps({
        "bos_token": "<|begin_of_text|>", "eos_token": "<|end_of_text|>",
    }))
    (ckpt_dir / "chat_template.jinja").write_text(TEMPLATE)
    return ckpt_dir


@pytest.mark.parametrize("processor, match", [
    ({"image_processor": {"merge_size": 3}}, "processor_config.json's merge_size"),
    ({"image_processor": {"patch_size": 16}}, "processor_config.json's patch_size"),
    # flat, not under "image_processor"
    ({"temporal_patch_size": 1}, "processor_config.json's temporal_patch_size"),
    # a renamed token cap would fall back to 4096
    ({"image_processor": {"max_tokens": 1024}}, "processor_config.json's max_tokens"),
    # no processor change: a tokenizer without <|image_start|>
    (None, r"tokenizer has no \['<\|nope\|>'\]"),
], ids=str)
def test_a_checkpoint_intake_would_misread_is_refused(model_dir, monkeypatch, processor, match):
    from mstar.model.muse import glimmer_model

    if processor is None:
        monkeypatch.setattr(glimmer_model, "IMAGE_START", "<|nope|>")
    else:
        (model_dir / "processor_config.json").write_text(json.dumps(processor))
    with pytest.raises(ValueError, match=match):
        glimmer_model.MuseGlimmerModel(str(model_dir))


def test_the_tokenizer_s_eot_stops_without_a_generation_config(model_dir):
    from mstar.model.muse import glimmer_model

    (model_dir / "generation_config.json").unlink()
    # the config's eos and the tokenizer's <|eot|>
    assert glimmer_model.MuseGlimmerModel(str(model_dir)).config.stop_token_ids == {1, SPECIALS.index("<|eot|>")}


def test_a_processor_config_naming_its_classes_is_read(model_dir):
    """``processor_class`` and ``auto_map`` name the transformers classes, not
    a setting intake builds in."""
    from mstar.model.muse import glimmer_model

    (model_dir / "processor_config.json").write_text(json.dumps({
        "processor_class": "MuseGlimmerProcessor", "auto_map": {"AutoProcessor": "x.MuseGlimmerProcessor"},
        "max_image_tokens": 1024,
    }))
    assert glimmer_model.MuseGlimmerModel(str(model_dir))._processor["max_tokens"] == 1024


# `enable_thinking: false`, which the chat clients send, is the template's "low"
@pytest.mark.parametrize("low", [{"reasoning_effort": "low"}, {"enable_thinking": False}], ids=str)
def test_each_image_expands_to_its_tokens_with_one_bos(model_dir, low):
    """The template's one ``<|patch|>`` becomes ``<|image_start|>``, a pad per
    image token and ``<|image_end|>``, as the reference processor writes it."""
    from mstar.model.multimodal import MEDIA_LAYOUT
    from mstar.model.muse.glimmer_model import MuseGlimmerModel

    model = MuseGlimmerModel(str(model_dir))
    image = torch.rand(3, 30, 50)
    out = model.process_prompt(
        "Describe this", ["text", "image", "text"], ["text"],
        tensors={"image_inputs": [image]},
        prompt_parts=None, **low,
    )
    layout = out.metadata[MEDIA_LAYOUT]
    out = out.new_input_tensors
    (ids,) = out["text_inputs"]
    ids = ids.tolist()
    assert ids[0] == 0 and ids[1] != 0, "one BOS, not the template's plus the post-processor's"
    assert model.tokenizer.convert_tokens_to_ids("low") in ids
    ((t, h, w),) = layout["grid"]
    assert (t, h % 2, w % 2) == (1, 0, 0)
    assert "image_grid_thw" not in out
    assert out["pixel_values"][0].shape == (h * w, 2 * 3 * 14 * 14)
    # the raw image is spent: not held in the request's tensors for its life
    assert out["image_inputs"] == []
    (offset,), (n,) = layout["offset"], layout["tokens"]
    assert n == h * w // 4 and ids.count(9) == n
    assert ids[offset - 1:offset + n + 1] == [5] + [9] * n + [6]

    signals = {k: list(v) for k, v in out.items()}
    step = model._prefill_step(signals, layout)
    assert step.walk == "prefill_vision" and step.step_metadata == {MEDIA_LAYOUT: layout, FINAL_PREFILL: True}


def test_a_spelled_out_patch_is_a_bad_request(model_dir):
    from mstar.model.muse.glimmer_model import MuseGlimmerModel

    model = MuseGlimmerModel(str(model_dir))
    with pytest.raises(ValueError, match="placement mismatch"):
        model.process_prompt(
            "Describe <|patch|>", ["text", "image"], ["text"],
            tensors={"image_inputs": [torch.rand(3, 30, 50)]},
        )


def _sampling(model, **kwargs):
    """The sampler's request config the engine converts from the settings ``model`` returns."""
    from mstar.model.muse.config import SAMPLER

    return sampling_configs(model.get_request_resource_configs([], [], kwargs), model.declare_state())[SAMPLER]


def test_the_checkpoint_sampling_defaults_apply_under_the_request(model_dir):
    from mstar.model.muse.config import SAMPLER
    from mstar.model.muse.glimmer_model import MuseGlimmerModel

    model = MuseGlimmerModel(str(model_dir))
    cfg = _sampling(model, temperature=0.0, penalize_prompt=False)
    assert (cfg.temperature, cfg.top_p, cfg.top_k, cfg.penalize_prompt) == (0.0, 0.95, 64, False)
    specs = {spec.resource_key: spec for spec in node_resources(model)}
    cfg.validate(specs[SAMPLER])
    # the checkpoint sets no min_p, so the sampler has no min-p filter and a
    # request's min_p is refused at admission, not dropped
    with pytest.raises(ValueError, match="min_p"):
        _sampling(model, min_p=0.1).validate(specs[SAMPLER])
    # one that does turns the filter on, and a request's min_p overrides it
    gen = json.loads((model_dir / "generation_config.json").read_text())
    (model_dir / "generation_config.json").write_text(json.dumps({**gen, "min_p": 0.05}))
    model = MuseGlimmerModel(str(model_dir))
    (spec,) = [s for s in node_resources(model) if s.resource_key == SAMPLER]
    assert _sampling(model).min_p == 0.05
    cfg = _sampling(model, min_p=0.2)
    cfg.validate(spec)
    assert (spec.enable_min_p, cfg.min_p) == (True, 0.2)
    assert set(specs) == {KV_CACHE, ATTN_SLIDING, ATTN_FULL, ROPE, "sampler", "vision_attn"}
    assert set(model.get_graph_walk_graphs()) == {"prefill_text", "prefill_vision", "decode"}


def test_smart_resize_matches_the_reference_example():
    from mstar.model.muse.processing import smart_resize

    # transformers' integration test: COCO 39769 (640x480) -> grid [1, 34, 46]
    h, w = smart_resize(480, 640, 28, 4096)
    assert (h // 14, w // 14) == (34, 46)
    # the cap holds for any aspect ratio, a 1 x 89M-pixel image's too
    for size in ((4000, 3000), (1, 89_000_000), (89_000_000, 1)):
        assert math.prod(smart_resize(*size, 28, 4096)) // 28 ** 2 <= 4096


def test_the_kv_pool_keeps_only_the_window_of_the_sliding_layers(model_dir, monkeypatch):
    """At the checkpoint's layers (39 sliding and 13 full), the cache keeps only the
    window of the config's sliding layers (by stack index), and each layer of the
    stack attends through the attention over its own group of the cache."""
    import sys
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from mstar.engine.resources.attn.base import AttentionManager
    from mstar.engine.resources.base import EngineResourceInfo
    from mstar.engine.resources.spec import resolve_spec_dependencies
    from mstar.model.registry import get_model_class

    raw = _raw_config(52)
    model = get_model_class("muse_glimmer")(str(_write(model_dir, raw)))
    # resolved as a server resolves them, so the pool takes its windows from the attentions
    specs = resolve_spec_dependencies(node_resources(model))
    types = raw["text_config"]["layer_types"]
    assert specs[KV_CACHE].config.groups[-1].layers == tuple(
        i for i, t in enumerate(types) if t == "sliding_attention"
    )
    # the managers' plans need no kernels to tell which layers they read
    wrapper = MagicMock(side_effect=lambda *a, **kw: MagicMock())
    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(
        BatchPrefillWithPagedKVCacheWrapper=wrapper, BatchDecodeWithPagedKVCacheWrapper=wrapper,
    ))
    info = EngineResourceInfo(
        device=torch.device("cpu"), compute_dtype=torch.bfloat16, dependencies={KV_CACHE: specs[KV_CACHE]},
    )
    attn = {key: AttentionManager.build(specs[key], info) for key in (ATTN_SLIDING, ATTN_FULL)}
    lm = MuseGlimmerForCausalLM(model.config)
    kv = _kv_handle(model, {KV_CACHE: MagicMock(), ROPE: MagicMock(), **attn})
    for layer in lm.model.layers:
        i = int(layer.self_attn.layer)
        # the attention a layer reads through refuses a layer of the other group
        kv._attn[i]._check_layer(kv._pool_layer[i])


@pytest.mark.parametrize(
    "bad", [{"enable_thinking": "false"}, {"enable_thinking": 0}, {"current_date": 20261109}], ids=str,
)
def test_a_mistyped_template_switch_is_a_400(model_dir, bad):
    """A string ``"false"`` would leave reasoning on, so it is refused, as on Qwen3.5."""
    from mstar.model.muse.glimmer_model import MuseGlimmerModel

    with pytest.raises(ValueError, match=next(iter(bad))):
        MuseGlimmerModel(str(model_dir)).render_prompt([], **bad)
