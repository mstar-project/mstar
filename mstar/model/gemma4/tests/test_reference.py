"""Gemma 4's text stack against transformers' on tiny random configs, the 31B's layout and the
26B-A4B's (experts beside the dense MLP): a prompt three windows long, then decode steps fed the
reference's own tokens, every position's logits compared. The stack runs through the declared
arrays' real handles, over attention and position doubles that keep every token and apply the
window and scale the declarations resolve to, as the paged kernels do; the global layers' positions
come through the node's `decoder_kwargs`."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("transformers.models.gemma4.modeling_gemma4")

from mstar.engine.resources.step import StepContext  # noqa: E402
from mstar.engine.state import ArrayStep, Segment, SubmoduleStep  # noqa: E402
from mstar.engine.state.adapters import build_specs, node_handles  # noqa: E402
from mstar.model.components.gemma4 import Gemma4TextConfig, inv_freq_proportional  # noqa: E402
from mstar.model.gemma4.components.language_model import Gemma4ForCausalLM  # noqa: E402
from mstar.model.gemma4.config import (  # noqa: E402
    GLOBAL_ATTN,
    GLOBAL_KV,
    KV_CACHE,
    SAMPLER,
    SLIDING_ATTN,
    Gemma4Config,
)
from mstar.model.gemma4.gemma4_model import Gemma4Model  # noqa: E402
from mstar.model.gemma4.submodules import LLMSubmodule  # noqa: E402
from mstar.model.gemma4.weight_loader import load_text_tensors  # noqa: E402

WINDOW = 8
TINY = dict(
    vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=6, num_attention_heads=4,
    num_key_value_heads=2, head_dim=16, global_head_dim=32, num_global_key_value_heads=1, sliding_window=WINDOW,
    rms_norm_eps=1e-6,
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
    """Causal attention over every token the double keeps, masked to ``window`` at ``scale``, as an
    attention resource built from the spec would run it."""

    requires_kv_write = True

    def __init__(self, kv, config):
        self.kv, self.window, self.scale = kv, config.sliding_window, config.sm_scale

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
            q.transpose(0, 1), keys.transpose(0, 1), values.transpose(0, 1), attn_mask=mask, scale=self.scale,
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


def _ours(hf, cfg: dict) -> tuple[LLMSubmodule, _Positions]:
    """Our stack with ``hf``'s weights, as the node that runs it, bound to doubles of the resources
    its declarations resolve to."""
    config = Gemma4TextConfig.from_dict(cfg)
    model = Gemma4ForCausalLM(config).eval()
    # the checkpoint's names: the multimodal model's text tower, its head tied
    state = {f"model.language_model.{k[len('model.'):]}": v for k, v in hf.state_dict().items()
             if k.startswith("model.")}
    load_text_tensors(model, state.items(), config)
    stub = SimpleNamespace(
        config=SimpleNamespace(text=config), _sampler_spec=lambda vocab: SimpleNamespace(enable_min_p=False),
    )
    declared = Gemma4Model.declare_state(stub)
    specs = {spec.resource_key: spec for spec in build_specs(declared)}
    sliding_kv, global_kv = _KV(), _KV()
    # the theta the declared `Rope` resolves to, so a wrong one in `declare_state` shows
    positions = _Positions(specs["rope"].config.rope_theta)
    resources = {
        KV_CACHE: sliding_kv, "rope": positions, GLOBAL_KV: global_kv, SAMPLER: SimpleNamespace(),
        SLIDING_ATTN: _Attention(sliding_kv, specs[SLIDING_ATTN].config),
        GLOBAL_ATTN: _Attention(global_kv, specs[GLOBAL_ATTN].config),
    }
    node = LLMSubmodule(model, SimpleNamespace(stop_token_ids=(1,), hidden_size=config.hidden_size))
    node.bind_node_state(node_handles(SimpleNamespace(declare_state=lambda: declared), "LLM", resources))
    return node, positions


def _step(node: LLMSubmodule, positions: _Positions, ids: torch.Tensor, start: int) -> torch.Tensor:
    """One step of ``ids`` at positions from ``start``, as the engine brackets it; every token's logits."""
    positions.ids["main"] = torch.arange(start, start + len(ids))
    for handle in (node.state_handles[KV_CACHE], node.state_handles[GLOBAL_KV]):
        step = SubmoduleStep(segments=[Segment("r", "main", len(ids))], state={handle.name: ArrayStep()})
        step.set_ctx(StepContext(("r",), "walk", 0, False))
        handle.end_step(step)
        handle.begin_step(step)
    model = node.model
    hidden = model(model.embed(ids), label="main", **node.decoder_kwargs("prefill_text", None, len(ids)))
    return model.logits(hidden)


@pytest.mark.parametrize("cfg", [TINY, MOE], ids=["dense", "moe"])
def test_prefill_past_the_window_then_decode_match_transformers(cfg):
    torch.manual_seed(1)
    hf = _hf(cfg)
    node, positions = _ours(hf, cfg)
    prompt = torch.randint(0, cfg["vocab_size"], (3 * WINDOW,))
    with torch.no_grad():
        # the reference's greedy continuation, then its logits over the whole sequence
        sequence = prompt
        for _ in range(4):
            next_id = hf(sequence[None]).logits[0, -1].argmax()
            sequence = torch.cat([sequence, next_id[None]])
        want = hf(sequence[None]).logits[0]
        got = [_step(node, positions, prompt, 0)]
        for i in range(len(prompt), len(sequence)):
            got.append(_step(node, positions, sequence[i:i + 1], i))
    torch.testing.assert_close(torch.cat(got), want, rtol=1e-4, atol=1e-4)


def test_the_global_rope_frequencies_stay_fp32_through_the_engines_cast():
    """The engine casts a node to its dtype; bf16 frequencies would put a global angle off by radians
    a few thousand positions in."""
    config = Gemma4TextConfig.from_dict(TINY)
    model = Gemma4ForCausalLM(config).to(torch.bfloat16)
    want = inv_freq_proportional(config.global_head_dim, config.global_rope_theta, 0.25)[:4]
    assert model.model.global_inv_freq.dtype == torch.float32
    torch.testing.assert_close(model.model.global_inv_freq, want, rtol=0, atol=0)


def test_meta_construction_and_to_empty_keep_the_frequencies_and_the_tie():
    config = Gemma4TextConfig.from_dict(TINY)
    with torch.device("meta"):
        model = Gemma4ForCausalLM(config)
    model = model.to_empty(device="cpu")
    want = inv_freq_proportional(config.global_head_dim, config.global_rope_theta, 0.25)[:4]
    torch.testing.assert_close(model.model.global_inv_freq, want, rtol=0, atol=0)
    assert model.lm_head.weight is model.model.embed_tokens.weight


def test_the_softcap_runs_in_fp32_compiled_or_not():
    """The cap is computed in fp32 from the bf16 head (10 -> 9.6454; the reference's bf16 steps
    give 9.6875, see `Gemma4ForCausalLM.logits`), and a compiled head gives the same."""
    model = Gemma4ForCausalLM(Gemma4TextConfig.from_dict(TINY))
    head = torch.zeros(TINY["vocab_size"], TINY["hidden_size"], dtype=torch.bfloat16)
    head[0, 0] = 10.0
    head[1:] = torch.randn(TINY["vocab_size"] - 1, TINY["hidden_size"]).to(torch.bfloat16)
    model.lm_head.weight = torch.nn.Parameter(head)
    hidden = torch.randn(3, TINY["hidden_size"]).to(torch.bfloat16) * 4
    hidden[0] = 0.0
    hidden[0, 0] = 1.0
    eager = model.logits(hidden)
    assert eager.dtype == torch.float32
    assert eager[0, 0].item() == pytest.approx(30 * torch.tanh(torch.tensor(10 / 30)).item(), abs=1e-6)
    torch.testing.assert_close(torch.compile(model.logits, backend="inductor")(hidden), eager, rtol=1e-6, atol=1e-5)


def _global_layer_config(**text) -> dict:
    """``TINY`` as transformers writes it back: the global geometry in ``per_layer_config``."""
    cfg = {k: v for k, v in TINY.items() if k not in ("global_head_dim", "num_global_key_value_heads")}
    return {**cfg, **text}


_ABSENT = object()


@pytest.mark.parametrize("k_eq_v", [_ABSENT, False, True])
@pytest.mark.parametrize("per_layer", [
    _ABSENT, None, {}, {"05": {"head_dim": 64, "num_key_value_heads": 1}}, {"5": {"head_dim": 64}},
])
@pytest.mark.parametrize("global_fields", [True, False])
def test_the_global_geometry_resolves_as_transformers_resolves_it(k_eq_v, per_layer, global_fields):
    """Every way a config can carry the global layers' geometry (as written, or as transformers
    writes it back when it saves a checkpoint: a ``per_layer_config`` and no global fields)."""
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig as HFConfig

    cfg = dict(TINY) if global_fields else _global_layer_config()
    cfg.pop("attention_k_eq_v")
    if k_eq_v is not _ABSENT:
        cfg["attention_k_eq_v"] = k_eq_v
    if per_layer is not _ABSENT:
        cfg["per_layer_config"] = per_layer
    hf = HFConfig(**json.loads(json.dumps(cfg)))
    layer = hf.per_layer_config[5]
    ours = Gemma4TextConfig.from_dict(cfg)
    assert (ours.global_head_dim, ours.num_global_key_value_heads, ours.attention_k_eq_v) == (
        layer.head_dim, layer.num_key_value_heads, hf.attention_k_eq_v,
    )


def test_the_loader_refuses_a_projection_the_config_disagrees_with():
    hf = _hf(TINY)
    config = Gemma4TextConfig.from_dict({**TINY, "num_global_key_value_heads": 2})
    state = {f"model.language_model.{k[len('model.'):]}": v for k, v in hf.state_dict().items()
             if k.startswith("model.")}
    with pytest.raises(ValueError, match="layers.5.self_attn.k_proj"):
        load_text_tensors(Gemma4ForCausalLM(config), state.items(), config)


@pytest.mark.parametrize("field, value", [
    ("hidden_size_per_layer_input", 256), ("use_bidirectional_attention", "all"), ("tie_word_embeddings", False),
    ("attention_bias", True),
])
def test_the_config_refuses_what_this_port_does_not_run(tmp_path, field, value):
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {**TINY, field: value}}))
    with pytest.raises(NotImplementedError, match=field):
        Gemma4Config.from_hf(tmp_path)


@pytest.mark.parametrize("change, match", [
    # absent, transformers would fill a 512 window and per-layer embeddings, where the config class
    # holds LTX-2.5's 12B values
    (lambda c: c.pop("sliding_window"), "sliding_window"),
    (lambda c: c.pop("hidden_size_per_layer_input"), "hidden_size_per_layer_input"),
    (lambda c: c.update(enable_moe_block=True, num_experts=4), "top_k_experts"),
    (lambda c: c.update(layer_types=["full_attention"] + ["sliding_attention"] * 5), "last layer"),
    (lambda c: c["rope_parameters"]["full_attention"].update(factor=8.0), "factor"),
])
def test_the_config_refuses_what_transformers_would_read_differently(tmp_path, change, match):
    cfg = json.loads(json.dumps(TINY))
    change(cfg)
    (tmp_path / "config.json").write_text(json.dumps({"text_config": cfg}))
    with pytest.raises(NotImplementedError, match=match):
        Gemma4Config.from_hf(tmp_path)
