"""Inkling's merged patch order, per-image ragged attention, and checkpoint packing."""

from __future__ import annotations

from contextlib import contextmanager

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from mstar.engine.resources import StepContext
from mstar.engine.resources.base import EngineResourceInfo
from mstar.engine.state import Array, ArrayStep, Attend, Block, KVEntry, Read, Segment, SubmoduleStep
from mstar.engine.state.adapters import StateSetup, _resolve, build_handle, build_specs, state_steps
from mstar.model.inkling2.components.vision import Inkling2VisionEncoder, load_vision_weights
from mstar.model.inkling2.config import VISION_ATTN, VISION_TOKENS

_SMALL = {
    "native_patch_size": 2, "adapter_merge_size": 2, "posemb_grid_size": 3,
    "hidden_size": 16, "num_hidden_layers": 2, "num_attention_heads": 2,
    "layer_norm_eps": 1e-5, "mlp_ratio": 2, "projection_hidden_dim": 24, "projector_bias": False,
}
# Inkling 2 Mini's head geometry (head_dim=64, 16 heads) for GPU RaggedAttentionSpec parity.
_REAL_HEAD_GEOM = {
    "native_patch_size": 2, "adapter_merge_size": 2, "posemb_grid_size": 3,
    "hidden_size": 1024, "num_hidden_layers": 2, "num_attention_heads": 16,
    "layer_norm_eps": 1e-5, "mlp_ratio": 2, "projection_hidden_dim": 64, "projector_bias": False,
}


def _vision_array(cfg: dict) -> Array:
    heads = cfg["num_attention_heads"]
    return Array(
        VISION_TOKENS, nodes={"vision_encoder"}, layers=frozenset(range(cfg["num_hidden_layers"])),
        entry=KVEntry(heads=heads, head_dim=cfg["hidden_size"] // heads), max_len=0,
        reads={VISION_ATTN: Read(mask=Block(), op=Attend(q_heads=heads))},
    )


class _SDPARaggedStandIn:
    """CPU stand-in for `RaggedAttnManager`: splits each packed step by planned segment lengths."""

    def __init__(self) -> None:
        self._lengths: list[int] = []

    def plan(self, step, ctx) -> None:
        self._lengths = [seg.span for seg in step.segments]

    def run(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, label: str = "main") -> torch.Tensor:
        del label
        parts = []
        for qi, ki, vi in zip(q.split(self._lengths), k.split(self._lengths), v.split(self._lengths), strict=True):
            attn = F.scaled_dot_product_attention(qi.transpose(0, 1), ki.transpose(0, 1), vi.transpose(0, 1))
            parts.append(attn.transpose(0, 1))
        return torch.cat(parts)


@contextmanager
def _bound_vision(model: Inkling2VisionEncoder, cfg: dict, grids: list[tuple[int, int, int]], resource):
    array = _vision_array(cfg)
    handle = build_handle(array, {VISION_ATTN: resource}, _resolve([array], StateSetup()))
    for module in model.modules():
        if hasattr(module, "bind_state"):
            module.bind_state({VISION_TOKENS: handle})
    m = cfg["adapter_merge_size"]
    step = state_steps(
        SubmoduleStep(
            segments=[Segment("r0", "main", h * m * w * m + 1) for _, h, w in grids],
            state={VISION_TOKENS: ArrayStep()},
        ),
        {VISION_TOKENS: handle},
        graph_walk="prefill_vision",
    )
    ctx = StepContext(request_ids=["r0"], graph_walk="prefill_vision", slot=0, capture=False)
    step.set_ctx(ctx)
    resource.plan(step.steps[VISION_ATTN], ctx)
    handle.begin_step(step)
    try:
        yield handle
    finally:
        handle.end_step(step)


def _encoder(cfg: dict = _SMALL, out_dim: int = 12) -> Inkling2VisionEncoder:
    model = Inkling2VisionEncoder(cfg, out_dim).requires_grad_(False)
    rng = torch.Generator().manual_seed(123)
    scale = 0.25 * (16 / cfg["hidden_size"]) ** 0.5
    for name, param in model.named_parameters():
        if ".ln_" in name and name.endswith(".weight"):
            param.fill_(1)
        else:
            param.uniform_(-scale, scale, generator=rng)
    return model


def _single(model: Inkling2VisionEncoder, pixels: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Independent eager calculation from a single spatial grid, without gather or pool indices."""
    b = model.backbone
    emb = b.embeddings
    p, m, g = model.patch_size, model.merge_size, model.posemb_grid_size
    hidden = emb.class_embedding.shape[0]
    attn0 = b.layers[0].self_attn
    heads, head_dim = attn0.num_heads, attn0.head_dim
    # A native patch is p x p, each input tile contains m x m such patches.
    raw = pixels.cpu().float().view(h, w, m, p, m, p, 3).permute(0, 2, 1, 4, 3, 5, 6)
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073])
    clip = ((raw / 255 - mean) / torch.tensor([0.26862954, 0.2613026, 0.2757771])).bfloat16()
    pe = 2 * (clip.float() * torch.tensor([0.26862954, 0.26130258, 0.27577711]) + mean) - 1
    patches = emb.patch_embedding.cpu()(pe.bfloat16().reshape(-1, p * p * 3))
    pos = emb.position_embedding.cpu().float().T.reshape(1, hidden, g, g)
    pos = F.interpolate(pos, size=(m * h, m * w), mode="bilinear", align_corners=False)
    cls = emb.class_embedding.cpu() + emb.cls_position_embedding.cpu()
    x = b.ln_pre.cpu()(torch.cat((cls[None], patches + pos.flatten(2)[0].T.bfloat16())))
    y_axis, x_axis = torch.meshgrid(torch.arange(1, m * h + 1), torch.arange(1, m * w + 1), indexing="ij")
    axes = torch.stack((x_axis, y_axis), -1).view(-1, 2)
    inv_freq = torch.tensor([10000.0 ** (-d / head_dim) for d in range(0, head_dim, 4)], dtype=torch.float32)
    angles = (axes[..., None] * inv_freq).reshape(-1, head_dim // 2)
    angles = F.pad(angles, (0, 0, 1, 0))
    phase = torch.polar(torch.ones_like(angles), angles)[:, None]

    def rotate(q):
        pairs = torch.view_as_complex(q.float().reshape(-1, heads, head_dim // 2, 2))
        return torch.view_as_real(pairs * phase).flatten(-2).bfloat16()

    for layer in b.layers:
        q, k, v = layer.self_attn.qkv_proj.cpu()(layer.ln_1.cpu()(x)).view(-1, 3, heads, head_dim).unbind(1)
        attn = F.scaled_dot_product_attention(*(t.transpose(0, 1) for t in (rotate(q), rotate(k), v)))
        x = x + layer.self_attn.out_proj.cpu()(attn.transpose(0, 1).reshape_as(x)) * layer.ls_1.gamma.cpu()
        x = x + layer.mlp.cpu()(layer.ln_2.cpu()(x)) * layer.ls_2.gamma.cpu()
    merged = x[1:].view(h, m, w, m, hidden).transpose(1, 2).reshape(h * w, m * m * hidden)
    return model.proj_out.cpu()(F.gelu(model.proj_in.cpu()(merged)))


def test_packed_stills_match_independent_rectangular_grids():
    model = _encoder()
    rgb = torch.arange(8 * 4 * 4 * 3).remainder(256).view(-1, 4, 4, 3).bfloat16()
    rgb[0, 0] = -1
    grids = [(1, 2, 3), (1, 2, 1)]
    with _bound_vision(model, _SMALL, grids, _SDPARaggedStandIn()):
        result = model(rgb, grids)
    expected = torch.cat((_single(model, rgb[:6], 2, 3), _single(model, rgb[6:], 2, 1)))
    assert result.shape == (8, 12) and result.dtype == torch.bfloat16
    torch.testing.assert_close(result, expected, atol=0.004, rtol=0.01)


def test_unbound_vision_encoder_refuses_forward():
    model = _encoder()
    rgb = torch.zeros(2, 4, 4, 3, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="no attention plan"):
        model(rgb, [(1, 1, 2)])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gpu_ragged_attention_spec_matches_independent_grids():
    """Real `RaggedAttentionSpec` (`FlashInferRaggedManager`) at Inkling's head_dim=64 matches SDPA reference."""
    model = _encoder(_REAL_HEAD_GEOM, out_dim=32)
    rgb_cpu = torch.arange(10 * 4 * 4 * 3).remainder(256).view(-1, 4, 4, 3).bfloat16()
    rgb_cpu[0, 0] = -1
    grids = [(1, 2, 3), (1, 2, 2)]
    expected = torch.cat((_single(model, rgb_cpu[:6], 2, 3), _single(model, rgb_cpu[6:], 2, 2)))

    model = model.to("cuda")
    array = _vision_array(_REAL_HEAD_GEOM)
    spec = next(s for s in build_specs([array]) if s.resource_key == VISION_ATTN)
    resource = spec.resource_class.build(
        spec, EngineResourceInfo(device=torch.device("cuda"), compute_dtype=torch.bfloat16),
    )
    with _bound_vision(model, _REAL_HEAD_GEOM, grids, resource):
        result = model(rgb_cpu.to("cuda"), grids).cpu()
    assert result.shape == (10, 32) and result.dtype == torch.bfloat16
    torch.testing.assert_close(result, expected, atol=2e-2, rtol=2e-2)


def test_load_visual_shards_and_refuse_incomplete_qkv(tmp_path):
    source, target = _encoder(), Inkling2VisionEncoder(_SMALL, 12)
    checkpoint = {}
    for name, param in source.named_parameters():
        key = "model.visual." + name
        if "qkv_proj" in key:
            for proj, value in zip(("q_proj", "k_proj", "v_proj"), param.chunk(3), strict=True):
                checkpoint[key.replace("qkv_proj", proj)] = value.clone()
        else:
            checkpoint[key] = param
    items = list(checkpoint.items())
    save_file(dict(items[::2]), tmp_path / "model-01.safetensors")
    save_file(dict(items[1::2], **{"model.llm.embed.weight": torch.ones(3)}), tmp_path / "model-02.safetensors")
    assert load_vision_weights(target, tmp_path) == set(source.state_dict())
    torch.testing.assert_close(source.state_dict(), target.state_dict(), atol=0, rtol=0)
    name = "model.visual.backbone.layers.0.self_attn.k_proj.bias"
    with pytest.raises(ValueError, match="duplicate"):
        target.load_weights([*items, (name, checkpoint[name])])
    with pytest.raises(ValueError, match="shape"):
        target.load_weights([(name, checkpoint[name][:1])])
    del checkpoint[name]
    with pytest.raises(ValueError, match="missing.*k_proj.bias"):
        target.load_weights(checkpoint.items())


def test_reject_invalid_patches():
    model = _encoder()
    pixels = torch.zeros(2, 4, 4, 3, dtype=torch.bfloat16)
    for bad in ([], [(2, 1, 2)], [(1, 1, 1)], [(1, 0, 1), (1, 1, 2)]):
        with pytest.raises(ValueError):
            model(pixels, bad)
    with pytest.raises(ValueError, match="bf16"):
        model(pixels.float(), [(1, 1, 2)])
