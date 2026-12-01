"""gpt-oss's pieces on CPU: the config, MXFP4 decoding, the experts and router against transformers' modules, the
attention sinks' scale against the softmax with a sink column, and the YaRN table against transformers'.
No checkpoint is read; the real-weights parity is `benchmark/gpt_oss/parity.py`."""

import json
import math
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from mstar.engine.resources.attn.sinks import apply_sinks_
from mstar.engine.resources.position.config import PositionConfig, YaRNConfig
from mstar.engine.resources.position.manager import RopeManager
from mstar.engine.state import Attend, Causal, KVEntry, Read, Window
from mstar.engine.state.contract import Array, Block
from mstar.model.components.mxfp4_moe import BF16, Mxfp4Experts
from mstar.model.gpt_oss.config import GptOssConfig
from mstar.utils.fused_moe import mxfp4

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def _threads():
    torch.set_num_threads(2)


def _config(**over) -> dict:
    raw = json.loads((FIXTURES / "gpt_oss_20b_config.json").read_text())
    raw.update(over)
    return raw


def test_config_reads_the_20b():
    c = GptOssConfig.from_dict(_config(), {"eos_token_id": [200002, 199999, 200012]})
    assert (c.num_hidden_layers, c.num_local_experts, c.num_experts_per_tok, c.head_dim) == (24, 32, 4, 64)
    assert c.is_sliding[:4] == (True, False, True, False) and c.sliding_window == 128
    assert c.stop_token_ids == (200002, 199999, 200012)
    assert c.yarn.factor == 32.0 and c.yarn.truncate is False
    assert YaRNConfig(**asdict(c.yarn)).amplitude == pytest.approx(0.1 * math.log(32.0) + 1.0)
    assert c.swiglu_limit == 7.0 and c.swiglu_alpha == 1.702


@pytest.mark.parametrize("change, match", [
    ({"quantization_config": None}, "MXFP4"),
    ({"rope_scaling": {"rope_type": "default"}}, "YaRN"),
    ({"attention_bias": False}, "attention_bias"),
    ({"layer_types": ["sliding_attention"] * 23 + ["chunked_attention"]}, "sliding and full"),
])
def test_config_refuses_what_it_does_not_build(change, match):
    with pytest.raises(ValueError, match=match):
        GptOssConfig.from_dict(_config(**change))


def _hf_dequant(blocks, scales):
    """transformers' ``convert_moe_packed_tensors`` before its transpose."""
    lut = torch.tensor(mxfp4.E2M1_VALUES, dtype=torch.bfloat16)
    *prefix, g, b = blocks.shape
    out = torch.empty(math.prod(prefix) * g, b * 2, dtype=torch.bfloat16)
    flat = blocks.reshape(-1, b)
    out[:, 0::2] = lut[(flat & 0x0F).long()]
    out[:, 1::2] = lut[(flat >> 4).long()]
    torch.ldexp(out, scales.reshape(-1, 1).to(torch.int32) - 127, out=out)
    return out.reshape(*prefix, g * b * 2)


def test_dequantize_matches_transformers():
    g = torch.Generator().manual_seed(0)
    blocks = torch.randint(0, 256, (3, 8, 4, 16), dtype=torch.uint8, generator=g)
    scales = torch.randint(118, 134, (3, 8, 4), dtype=torch.uint8, generator=g)
    assert torch.equal(mxfp4.dequantize_mxfp4(blocks, scales), _hf_dequant(blocks, scales))


def _random_experts(E=4, H=64, I=96, seed=0):
    g = torch.Generator().manual_seed(seed)
    experts = Mxfp4Experts(num_experts=E, hidden_size=H, intermediate_size=I, swiglu_alpha=1.702, swiglu_limit=7.0)
    with torch.no_grad():
        experts.gate_up_proj_blocks.copy_(torch.randint(0, 256, experts.gate_up_proj_blocks.shape, generator=g))
        experts.gate_up_proj_scales.copy_(torch.randint(122, 128, experts.gate_up_proj_scales.shape, generator=g))
        experts.down_proj_blocks.copy_(torch.randint(0, 256, experts.down_proj_blocks.shape, generator=g))
        experts.down_proj_scales.copy_(torch.randint(122, 128, experts.down_proj_scales.shape, generator=g))
        experts.gate_up_proj_bias.copy_(torch.randn(experts.gate_up_proj_bias.shape, generator=g))
        experts.down_proj_bias.copy_(torch.randn(experts.down_proj_bias.shape, generator=g))
    return experts


def test_experts_and_router_match_transformers():
    transformers = pytest.importorskip("transformers")
    from transformers.models.gpt_oss import modeling_gpt_oss as hf

    from mstar.model.gpt_oss.language_model import GptOssRouter

    E, H, I, k = 4, 64, 96, 2
    ours = _random_experts(E, H, I).float()
    hf_cfg = transformers.GptOssConfig(
        hidden_size=H, intermediate_size=I, num_local_experts=E, num_experts_per_tok=k, swiglu_limit=7.0,
    )
    ref = hf.GptOssExperts(hf_cfg).float()
    router_ref = hf.GptOssTopKRouter(hf_cfg).float()
    with torch.no_grad():
        # transformers keeps the dequantized experts as (E, in, out)
        w13 = mxfp4.dequantize_mxfp4(ours.gate_up_proj_blocks, ours.gate_up_proj_scales, torch.float32)
        w2 = mxfp4.dequantize_mxfp4(ours.down_proj_blocks, ours.down_proj_scales, torch.float32)
        ref.gate_up_proj.copy_(w13.transpose(1, 2))
        ref.gate_up_proj_bias.copy_(ours.gate_up_proj_bias)
        ref.down_proj.copy_(w2.transpose(1, 2))
        ref.down_proj_bias.copy_(ours.down_proj_bias)
        router_ref.weight.normal_(generator=torch.Generator().manual_seed(1))
        router_ref.bias.normal_(generator=torch.Generator().manual_seed(2))
    cfg = GptOssConfig.from_dict(_config(hidden_size=H, intermediate_size=I, num_local_experts=E,
                                         num_experts_per_tok=k))
    router = GptOssRouter(cfg).float()
    router.load_state_dict(router_ref.state_dict())
    assert ours.finalize(BF16) == BF16

    x = torch.randn(10, H, generator=torch.Generator().manual_seed(3))
    _, scores_ref, ids_ref = router_ref(x)
    scores, ids = router(x)
    assert torch.equal(ids, ids_ref)
    torch.testing.assert_close(scores, scores_ref.float())
    torch.testing.assert_close(ours(x, scores, ids), ref(x, ids_ref, scores_ref), rtol=1e-4, atol=1e-4)


def test_sinks_scale_is_the_softmax_with_a_sink_column():
    g = torch.Generator().manual_seed(0)
    tokens, heads, keys, dim = 5, 4, 7, 16
    scores = torch.randn(tokens, heads, keys, generator=g) * 3
    v = torch.randn(keys, dim, generator=g)
    sinks = torch.randn(heads, generator=g)
    # transformers' eager attention: the sink is a column of the softmax, then dropped
    probs = torch.softmax(torch.cat([scores, sinks.view(1, heads, 1).expand(tokens, heads, 1)], -1), -1)[..., :-1]
    want = probs @ v
    out = torch.softmax(scores, -1) @ v
    lse = torch.logsumexp(scores, -1)
    torch.testing.assert_close(apply_sinks_(out, lse, sinks), want)
    # a row that sees no key keeps no output
    empty = torch.ones(1, heads, dim)
    assert torch.equal(apply_sinks_(empty, torch.full((1, heads), -math.inf), sinks), torch.zeros(1, heads, dim))


def test_yarn_table_matches_transformers():
    pytest.importorskip("transformers")
    from transformers import GptOssConfig as HFConfig
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    raw = _config()
    cfg = GptOssConfig.from_dict(raw)
    hf_cfg = HFConfig(**{k: v for k, v in raw.items() if k != "quantization_config"})
    inv_freq, scaling = ROPE_INIT_FUNCTIONS["yarn"](hf_cfg, "cpu")
    positions = torch.tensor([0, 1, 127, 4096, 70000])
    angles = positions[:, None].float() * inv_freq[None]
    want = torch.cat([angles.cos() * scaling, angles.sin() * scaling], -1).to(torch.bfloat16).float()
    manager = RopeManager(
        PositionConfig(kv_cache="kv", rotary_dim=cfg.head_dim, rope_theta=cfg.rope_theta,
                       yarn=YaRNConfig(**asdict(cfg.yarn)), rope_table_dtype=torch.bfloat16),
        torch.device("cpu"), max_seq_len=70001, head_dim=cfg.head_dim,
    )
    assert torch.equal(manager.cos_sin_table[positions], want)


def test_yarn_amplitude_follows_transformers():
    # transformers' _compute_yarn_parameters: attention_factor, else the mscale ratio when both are named, else
    # get_mscale(factor)
    base = dict(factor=40.0, original_max_position_embeddings=4096)
    assert YaRNConfig(**base).amplitude == pytest.approx(0.1 * math.log(40.0) + 1.0)
    assert YaRNConfig(**base, mscale=1.0, mscale_all_dim=1.0).amplitude == 1.0
    assert YaRNConfig(**base, mscale=1.0, mscale_all_dim=0.707).amplitude == pytest.approx(
        (0.1 * math.log(40.0) + 1.0) / (0.0707 * math.log(40.0) + 1.0))
    assert YaRNConfig(**base, mscale=1.0, attention_factor=1.25).amplitude == 1.25


def test_a_reply_sent_back_keeps_its_final_message():
    from mstar.model.gpt_oss.gpt_oss_model import harmony_final

    reply = ("<|channel|>analysis<|message|>The user asks for a capital.<|end|><|start|>assistant"
             "<|channel|>final<|message|>Paris.<|return|>")
    assert harmony_final(reply) == "Paris."
    # without its stop token, as a client may strip it
    assert harmony_final(reply.removesuffix("<|return|>")) == "Paris."
    # cut off while reasoning: no final message to keep
    assert harmony_final("<|channel|>analysis<|message|>Thinking") == ""
    assert harmony_final("plain text") == "plain text"
    # text that only names the markers is not a reply
    about = "Harmony opens a message with <|channel|>, then the channel's name."
    assert harmony_final(about) == about
    # a tool call isn't served, before a final message or after one
    call = "<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{}<|call|>"
    with pytest.raises(ValueError, match="tool call"):
        harmony_final(call)
    with pytest.raises(ValueError, match="tool call"):
        harmony_final(reply.removesuffix("<|return|>") + "<|end|><|start|>assistant" + call)


def _array(reads):
    return Array("kv", nodes={"LLM"}, layers=frozenset({0, 1}), entry=KVEntry(heads=2, head_dim=16), max_len=256,
                 reads=reads)


def test_sinks_bind_to_the_paged_attention_and_are_refused_elsewhere():
    from mstar.engine.state.adapters import PagedAttend, RaggedAttend

    attend = Attend(q_heads=4, sinks=True)
    read = Read(mask=Window(8), op=attend, layers=frozenset({0}))
    (spec,) = PagedAttend().specs(_array({"a": read, "b": Read(mask=Causal(), op=attend, layers=frozenset({1}))}),
                                  "a", read)
    assert spec.config.sinks and spec.config.sliding_window == 8
    within = Read(mask=Block(), op=attend)
    with pytest.raises(ValueError, match="sinks"):
        RaggedAttend().check(_array({"a": within}), "a", within)
    with pytest.raises(ValueError, match="sinks must be a bool"):
        Attend(q_heads=4, sinks=1).check("op", KVEntry(heads=2, head_dim=16))
