"""CPU unit tests for TLP config, prompt encoding, prefix-cache layout, and LM readout."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from mstar.model.submodule_base import ARNodeInputs
from mstar.model.tlp.components.nemotron_h import TLPNemotronHLM
from mstar.model.tlp.config import (
    ENCODER_NODE,
    KV_CACHE,
    LLM_NODE,
    MAMBA_STATE,
    NUM_COLUMN_TOKENS,
    NUM_TABLE_TOKENS,
    PREDICT,
    PREDICT_ENCODED,
    PREFILL_PREFIX,
    TLPConfig,
)
from mstar.model.tlp.prompt import (
    PROMPT_PREFIX_TEMPLATE,
    PROMPT_SUFFIX_TEMPLATE,
    SoftTemplate,
    compute_percentiles,
    format_number,
)
from mstar.model.tlp.submodules import TLPLMSubmodule
from mstar.model.tlp.tlp_model import TLPModel


def _tiny_config() -> TLPConfig:
    return TLPConfig(
        num_views=4,
        max_classes=4,
        num_hidden_layers=3,
        hidden_size=32,
        intermediate_size=64,
        vocab_size=128,
        layers_block_type=("linear_attention", "full_attention", "mlp"),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        mamba_num_heads=4,
        mamba_head_dim=8,
        ssm_state_size=8,
        conv_kernel=4,
        n_groups=2,
    )


def _make_stub_model(cfg: TLPConfig | None = None, *, enable_encoder: bool = True) -> TLPModel:
    model = object.__new__(TLPModel)
    model.config = cfg or _tiny_config()
    model.enable_encoder = enable_encoder
    model.model_path_hf = "local-stub"
    model.cache_dir = None
    model.revision = None
    model.local_dir = "local-stub"
    model._submodule_cache = {}
    return model


def test_config_from_dir_parses_block_types_and_virtual_ids(tmp_path: Path):
    (tmp_path / "lm").mkdir()
    (tmp_path / "config.json").write_text(json.dumps({
        "num_views": 8,
        "max_classes": 8,
        "encoder": {"size": "large"},
    }))
    (tmp_path / "lm" / "config.json").write_text(json.dumps({
        "hidden_size": 64,
        "intermediate_size": 128,
        "vocab_size": 1000,
        "hybrid_override_pattern": "M*-M",
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "mamba_num_heads": 4,
        "mamba_head_dim": 16,
        "ssm_state_size": 16,
        "conv_kernel": 4,
        "n_groups": 2,
        "time_step_limit": [0.0, {"__float__": "inf"}],
    }))
    cfg = TLPConfig.from_dir(tmp_path)
    assert cfg.layer_types == ("mamba", "attention", "mlp", "mamba")
    assert cfg.mamba_layers == frozenset({0, 3})
    assert cfg.attention_layers == frozenset({1})
    assert cfg.table_token_ids == tuple(range(1000, 1000 + NUM_TABLE_TOKENS))
    assert cfg.column_token_ids == tuple(range(1004, 1004 + NUM_COLUMN_TOKENS))
    assert cfg.verdict_pad_id == 1008
    assert cfg.total_embed_rows == 1009
    assert cfg.time_step_limit == (0.0, float("inf"))


def test_soft_template_and_number_formatting():
    tmpl = SoftTemplate("Header <$table$> cols {{ n }} <$col$> end")
    ids = tmpl.encode_ids(
        tokenize_text=lambda s: [ord(ch) for ch in s],
        text_values={"n": 3},
        soft_ids={"table": (900, 901), "col": (902, 903)},
    )
    assert 900 in ids and 901 in ids and 902 in ids and 903 in ids
    assert ids.index(900) < ids.index(902)
    assert format_number(float("nan")) == "?"
    assert format_number(float("inf")) == "?"
    assert format_number(12.34) == "12.34"

    ctx = np.array([[0.0, 10.0, 20.0, 30.0]], dtype=np.float64)
    qry = np.array([[0.0], [15.0], [float("nan")]], dtype=np.float64)
    pct = compute_percentiles(ctx, qry)
    assert pct.tolist() == [[0], [50], [-1]]
    assert PROMPT_PREFIX_TEMPLATE is not None and PROMPT_SUFFIX_TEMPLATE is not None


def test_prefix_boundary_and_kv_layout():
    cfg = _tiny_config()
    model = _make_stub_model(cfg)
    col_ids = list(cfg.column_token_ids)
    verdict_ids = [cfg.verdict_pad_id] * cfg.num_views
    # [prefix tokens ... <$col$>] + [row tokens ...] + [<$verdict$>] + [reply tokens]
    prefix = [1, 2, *cfg.table_token_ids, 3, *col_ids, 4, *col_ids]
    suffix = [5, 6, 7, *verdict_ids, 8, 9]
    ids = torch.tensor(prefix + suffix, dtype=torch.long)

    assert model._prefix_boundary(ids) == len(prefix)
    parts = model._split_text_inputs(ids)
    assert len(parts) == 2
    assert parts[0].tolist() == prefix
    assert parts[1].tolist() == suffix

    layout = model._kv_layout_for(ids, PREDICT_ENCODED)[KV_CACHE]["main"]
    assert layout.keyed_spans == 1
    assert len(layout.spans) == 2
    assert layout.spans[0].length == len(prefix) and layout.spans[0].kind == "ids"
    assert layout.spans[1].length == len(suffix) and layout.spans[1].kind == "rows"

    # PREFILL_PREFIX appends one dummy token so full prefix pages checkpoint cleanly.
    out = model.process_prompt(None, ["text"], ["text"], mode=PREFILL_PREFIX, input_ids=prefix)
    assert len(out.new_input_tensors["text_inputs"]) == 2
    assert out.new_input_tensors["text_inputs"][0].tolist() == prefix
    assert out.new_input_tensors["text_inputs"][1].tolist() == [0]
    assert out.metadata["keyed_spans"] == {KV_CACHE: {"main": 1}}


def test_process_prompt_predict_encoded_and_postprocess():
    cfg = _tiny_config()
    model = _make_stub_model(cfg)
    prefix = [1, *cfg.table_token_ids, *cfg.column_token_ids]
    suffix = [5, *[cfg.verdict_pad_id] * cfg.num_views, 6]
    ids = prefix + suffix

    verdicts_bf16 = torch.randn(cfg.num_views, cfg.hidden_size, dtype=torch.bfloat16)
    b64_bf16 = base64.b64encode(verdicts_bf16.contiguous().view(torch.uint8).numpy().tobytes()).decode("ascii")
    out_bf16 = model.process_prompt(
        None, ["text"], ["text"],
        input_ids=ids, verdict_embeds_b64=b64_bf16, num_options=3, classes=["a", "b", "c"],
    )
    assert torch.equal(out_bf16.new_input_tensors["verdict_embeds"][0], verdicts_bf16)
    assert out_bf16.metadata["num_options"] == 3
    assert out_bf16.metadata["classes"] == ["a", "b", "c"]
    assert MAMBA_STATE in out_bf16.metadata["state_layout"]

    verdicts_fp32 = torch.randn(cfg.num_views, cfg.hidden_size, dtype=torch.float32)
    b64_fp32 = base64.b64encode(verdicts_fp32.numpy().tobytes()).decode("ascii")
    out_fp32 = model.process_prompt(None, ["text"], ["text"], input_ids=ids, verdict_embeds_b64=b64_fp32)
    torch.testing.assert_close(out_fp32.new_input_tensors["verdict_embeds"][0], verdicts_fp32.to(torch.bfloat16))

    # Postprocess slices [:num_options] and returns normalized probabilities + logprobs.
    raw = torch.tensor([2.0, 0.5, -1.0, 99.0])
    parsed = json.loads(
        model.postprocess(raw, "text", {"num_options": 3, "classes": ["a", "b", "c"]}).decode("utf-8")
    )
    assert parsed["classes"] == ["a", "b", "c"]
    assert len(parsed["probs"]) == 3 and len(parsed["logprobs"]) == 3
    assert abs(sum(parsed["probs"]) - 1.0) < 1e-5
    assert parsed["probs"][0] > parsed["probs"][1] > parsed["probs"][2]

    prefill_reply = json.loads(model.postprocess(torch.zeros(1), "text", {"mode": PREFILL_PREFIX}).decode("utf-8"))
    assert prefill_reply == {"prefilled": True}


def test_walk_plan_and_graph_structure():
    full_model = _make_stub_model(enable_encoder=True)
    walks = full_model.get_graph_walk_graphs()
    assert set(walks.keys()) == {PREDICT_ENCODED, PREDICT, PREFILL_PREFIX}
    assert full_model.walk_plan("p", ["text"], ["text"], {}, {"mode": PREFILL_PREFIX})[0].walk == PREFILL_PREFIX
    assert full_model.walk_plan("p", ["text"], ["text"], {"table_payload": []}, {})[0].walk == PREDICT
    assert full_model.walk_plan("p", ["text"], ["text"], {"verdict_embeds": []}, {})[0].walk == PREDICT_ENCODED

    llm_only = _make_stub_model(enable_encoder=False)
    assert set(llm_only.get_graph_walk_graphs().keys()) == {PREDICT_ENCODED, PREFILL_PREFIX}
    assert set(llm_only.kv_labels()[KV_CACHE]["main"].keys.walks) == {PREDICT_ENCODED, PREFILL_PREFIX}


def test_nemotron_h_verdict_splicing_and_option_logits():
    torch.manual_seed(0)
    cfg = _tiny_config()
    lm = TLPNemotronHLM(cfg).eval()
    ids = torch.tensor([1, cfg.table_token_ids[0], cfg.verdict_pad_id, 5, cfg.verdict_pad_id, 7], dtype=torch.long)
    verdicts = torch.randn(2, cfg.hidden_size)
    out = lm.embed_with_verdicts(ids, verdicts)
    torch.testing.assert_close(out[0], lm.embed_tokens.weight[1])
    torch.testing.assert_close(out[1], lm.embed_tokens.weight[cfg.table_token_ids[0]])
    torch.testing.assert_close(out[2], verdicts[0])
    torch.testing.assert_close(out[3], lm.embed_tokens.weight[5])
    torch.testing.assert_close(out[4], verdicts[1])
    torch.testing.assert_close(out[5], lm.embed_tokens.weight[7])

    hidden = torch.randn(3, cfg.hidden_size)
    option_ids = torch.tensor([10, 20, 30, 40], dtype=torch.long)
    sliced = lm.option_logits(hidden, option_ids)
    full = lm.lm_head(hidden)[:, option_ids].float()
    torch.testing.assert_close(sliced, full)


def test_submodule_split_inputs_cuts_verdicts_and_can_batch():
    cfg = _tiny_config()
    lm = TLPNemotronHLM(cfg).eval()
    sub = TLPLMSubmodule(lm, cfg, option_ids=[10, 20, 30, 40])
    verdicts = torch.arange(cfg.num_views * cfg.hidden_size, dtype=torch.float32).view(cfg.num_views, cfg.hidden_size)
    ids = torch.tensor([1, 2, 3, *[cfg.verdict_pad_id] * cfg.num_views, 9], dtype=torch.long)
    inp = ARNodeInputs(input_ids=ids, input_seq_len=len(ids), tensor_inputs={"verdict_embeds": verdicts})

    # Cutting off the pure-ID prefix keeps all verdict embeddings intact.
    cut_after_prefix = sub.split_inputs(PREDICT_ENCODED, None, inp, 3, len(ids))
    assert cut_after_prefix.input_seq_len == len(ids) - 3
    torch.testing.assert_close(cut_after_prefix.tensor_inputs["verdict_embeds"], verdicts)

    # Cutting strictly inside the verdict region slices only the remaining verdict rows.
    cut_mid = sub.split_inputs(PREDICT_ENCODED, None, inp, 5, len(ids))
    torch.testing.assert_close(cut_mid.tensor_inputs["verdict_embeds"], verdicts[2:])

    batch = SimpleNamespace(graph_walk=PREDICT_ENCODED)
    assert sub.can_batch(batch, [inp])
    assert not sub.can_batch(batch, [inp] * (sub.MAX_BATCH_SIZE + 1))


@pytest.mark.parametrize(
    "filename, expected_nodes, expected_encoder",
    [
        ("tlp.yaml", {LLM_NODE, ENCODER_NODE}, True),
        ("tlp_llm.yaml", {LLM_NODE}, False),
        ("tlp_disagg.yaml", {LLM_NODE, ENCODER_NODE}, True),
    ],
)
def test_deployment_configs_have_valid_structure(filename: str, expected_nodes: set[str], expected_encoder: bool):
    repo_root = Path(__file__).resolve().parents[4]
    cfg = yaml.safe_load((repo_root / "configs" / filename).read_text())
    assert cfg["model"] == "tlp"
    nodes = {n for group in cfg["node_groups"] for n in group["node_names"]}
    assert nodes == expected_nodes
    assert bool((cfg.get("model_kwargs") or {}).get("enable_encoder", True)) is expected_encoder
