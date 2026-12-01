"""Gemma 4's text stack against transformers' on tiny random configs, the 31B's layout and the
26B-A4B's (experts beside the dense MLP): a prompt three windows long, then decode steps fed the
reference's own tokens, every position's logits compared. The stack runs through the declared
arrays' real handles, over attention and position doubles that keep every token; the doubles
apply the declared window and scale, as the paged kernels do."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("transformers.models.gemma4.modeling_gemma4")

from mstar.engine.resources.step import StepContext  # noqa: E402
from mstar.engine.state import ArrayStep, Segment, SubmoduleStep  # noqa: E402
from mstar.engine.state.adapters import node_handles  # noqa: E402
from mstar.model.components.gemma4 import Gemma4TextConfig  # noqa: E402
from mstar.model.gemma4.components.language_model import Gemma4ForCausalLM  # noqa: E402
from mstar.model.gemma4.config import GLOBAL_ATTN, GLOBAL_KV, KV_CACHE, SLIDING_ATTN  # noqa: E402
from mstar.model.gemma4.gemma4_model import Gemma4Model  # noqa: E402
from mstar.model.gemma4.weight_loader import load_text_tensors  # noqa: E402

WINDOW = 8
TINY = dict(
    vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=6, num_attention_heads=4,
    num_key_value_heads=2, head_dim=16, global_head_dim=32, num_global_key_value_heads=1, sliding_window=WINDOW,
    attention_k_eq_v=True, final_logit_softcapping=30.0, hidden_size_per_layer_input=0, max_position_embeddings=256,
    layer_types=["sliding_attention"] * 5 + ["full_attention"],
    rope_parameters={
        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25},
    },
)
MOE = dict(TINY, enable_moe_block=True, num_experts=4, top_k_experts=2, moe_intermediate_size=24)


class _KV:
    def __init__(self):
        self.cache = {}

    def layer_view(self, layer_idx):
        return torch.empty(0)

    def opens_label(self, rid, label):
        return True

    def write_kv(self, k, v, layer_idx, label):
        old = self.cache.get((label, layer_idx))
        self.cache[label, layer_idx] = (k, v) if old is None else (torch.cat([old[0], k]), torch.cat([old[1], v]))


class _Attention:
    requires_kv_write = True

    def __init__(self, kv, window=None):
        self.kv, self.window = kv, window

    def run(self, q, *, label, kv_cache_layer, k, v, layer_idx):
        keys, values = self.kv.cache[label, layer_idx]
        start = len(keys) - len(q)
        query = torch.arange(start, len(keys))[:, None]
        key = torch.arange(len(keys))[None, :]
        mask = key <= query
        if self.window is not None:
            mask &= key > query - self.window
        groups = q.shape[1] // keys.shape[1]
        keys, values = keys.repeat_interleave(groups, 1), values.repeat_interleave(groups, 1)
        out = F.scaled_dot_product_attention(
            q.transpose(0, 1), keys.transpose(0, 1), values.transpose(0, 1), attn_mask=mask, scale=1.0,
        )
        return out.transpose(0, 1).contiguous()


class _Positions:
    """Rotate-half RoPE over the whole head at ``theta``, at the positions the test sets."""

    def __init__(self, theta):
        self.theta, self.ids = theta, {}

    def pos_ids(self, label):
        return self.ids[label]

    def apply_qk(self, q, k, *, label, rope_dtype):
        dim = q.shape[-1]
        angles = self.ids[label].float()[:, None] * self.theta ** (-torch.arange(0, dim, 2).float() / dim)
        cos, sin = torch.cat([angles.cos()] * 2, -1)[:, None], torch.cat([angles.sin()] * 2, -1)[:, None]

        def rotate(x):
            half = torch.cat([-x[..., dim // 2:], x[..., :dim // 2]], -1)
            return (x * cos + half * sin).to(x.dtype)

        return rotate(q), rotate(k)


def _hf(cfg: dict):
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig as HFConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM as HFModel

    torch.manual_seed(0)
    model = HFModel(HFConfig(**cfg, attn_implementation="eager")).eval()
    # every weight the init leaves at one or zero, random, so a dropped or mis-read one shows
    with torch.no_grad():
        for name, tensor in [*model.named_parameters(), *model.named_buffers()]:
            if name.endswith(("norm.weight", "router.scale")):
                tensor.copy_(1 + 0.2 * torch.randn_like(tensor))
            elif name.endswith(("layer_scalar", "per_expert_scale")):
                tensor.uniform_(0.3, 1.2)
    return model


def _ours(hf, cfg: dict) -> tuple[Gemma4ForCausalLM, dict]:
    config = Gemma4TextConfig.from_dict(cfg)
    model = Gemma4ForCausalLM(config).eval()
    # the checkpoint's names: the multimodal model's text tower, its head tied
    state = {f"model.language_model.{k[len('model.'):]}": v for k, v in hf.state_dict().items()
             if k.startswith("model.")}
    load_text_tensors(model, state.items(), config)
    stub = SimpleNamespace(
        config=SimpleNamespace(text=config), _sampler_spec=lambda vocab: SimpleNamespace(enable_min_p=False),
    )
    arrays = [d for d in Gemma4Model.declare_state(stub) if d.name in (KV_CACHE, GLOBAL_KV)]
    sliding_kv, global_kv = _KV(), _KV()
    positions = _Positions(config.sliding_rope_theta)
    resources = {
        KV_CACHE: sliding_kv, "rope": positions, SLIDING_ATTN: _Attention(sliding_kv, WINDOW),
        GLOBAL_KV: global_kv, GLOBAL_ATTN: _Attention(global_kv),
    }
    handles = node_handles(SimpleNamespace(declare_state=lambda: arrays), "LLM", resources)
    for module in model.modules():
        if hasattr(module, "bind_state"):
            module.bind_state(handles)
    return model, {"handles": handles, "positions": positions}


def _step(model, state, ids: torch.Tensor, start: int) -> torch.Tensor:
    """One step of ``ids`` at positions from ``start``, as the engine brackets it; every token's logits."""
    pos = torch.arange(start, start + len(ids))
    state["positions"].ids["main"] = pos
    for handle in state["handles"].values():
        step = SubmoduleStep(segments=[Segment("r", "main", len(ids))], state={handle.name: ArrayStep()})
        step.set_ctx(StepContext(("r",), "walk", 0, False))
        handle.end_step(step)
        handle.begin_step(step)
    hidden = model(model.embed(ids), label="main", positions=pos)
    return model.logits(hidden)


@pytest.mark.parametrize("cfg", [TINY, MOE], ids=["dense", "moe"])
def test_prefill_past_the_window_then_decode_match_transformers(cfg):
    torch.manual_seed(1)
    hf = _hf(cfg)
    ours, state = _ours(hf, cfg)
    prompt = torch.randint(0, cfg["vocab_size"], (3 * WINDOW,))
    with torch.no_grad():
        # the reference's greedy continuation, then its logits over the whole sequence
        sequence = prompt
        for _ in range(4):
            next_id = hf(sequence[None]).logits[0, -1].argmax()
            sequence = torch.cat([sequence, next_id[None]])
        want = hf(sequence[None]).logits[0]
        got = [_step(ours, state, prompt, 0)]
        for i in range(len(prompt), len(sequence)):
            got.append(_step(ours, state, sequence[i:i + 1], i))
    got = torch.cat(got)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


def test_the_config_refuses_what_this_port_does_not_run(tmp_path):
    import json

    from mstar.model.gemma4.config import Gemma4Config

    raw = {"text_config": {**TINY, "hidden_size_per_layer_input": 256, "rope_parameters": {
        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        "full_attention": {"rope_type": "proportional", "rope_theta": 1e6, "partial_rotary_factor": 0.25},
    }}}
    (tmp_path / "config.json").write_text(json.dumps(raw))
    with pytest.raises(NotImplementedError, match="hidden_size_per_layer_input"):
        Gemma4Config.from_hf(tmp_path)
