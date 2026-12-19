"""CPU unit tests for TLP config, prompt encoding, prefix-cache layout, loader, and LM readout."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from safetensors.torch import save_file

from mstar.engine.precision import NodePrecision, materialize
from mstar.model.submodule_base import ARNodeInputs, NodeInputs
from mstar.model.tlp.components.nemotron_h import TLPNemotronHLM
from mstar.model.tlp.config import (
    ENCODE_TABLE,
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
    build_table_summary,
    compute_percentiles,
    format_number,
    render_rows,
)
from mstar.model.tlp.submodules import TLPEncoderSubmodule, TLPLMSubmodule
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


def _make_stub_model(
    cfg: TLPConfig | None = None,
    *,
    enable_encoder: bool = True,
    max_batch_size: int = 128,
) -> TLPModel:
    model = object.__new__(TLPModel)
    model.config = cfg or _tiny_config()
    model.enable_encoder = enable_encoder
    model.max_batch_size = max_batch_size
    model.max_table_rows = TLPModel.DEFAULT_MAX_TABLE_ROWS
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


def test_soft_template_prompt_and_number_formatting():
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

    classes, summary = build_table_summary(
        feature_stypes={"x": "numerical", "cat": "categorical"},
        target="y",
        target_categories=["no", "yes"],
        target_codes=np.array([0, 0, 1, 1], dtype=np.int64),
        num_rows=4,
        description="tlp",
        column_descriptions={"x": "value"},
    )
    assert classes == ["no", "yes"]
    assert summary["table_description"] == "tlp"
    assert summary["columns"][0]["name"] == "x"
    assert "A=no (50%) B=yes (50%)" == summary["options"]

    rows = render_rows(
        numerical=np.array([[15.0]], dtype=np.float64),
        numerical_columns=["x"],
        context_sorted=ctx,
        categorical_codes=np.array([[1]], dtype=np.int64),
        categorical_columns=["cat"],
        categorical_categories=[["a", "b"]],
        feature_columns=["x", "cat"],
    )
    assert rows == [" Query row: x=15 (p50) cat=b"]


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

    # PREFILL_PREFIX sends the exact prefix tokens with no dummy trailing token.
    out = model.process_prompt(None, ["text"], ["text"], mode=PREFILL_PREFIX, input_ids=prefix)
    assert len(out.new_input_tensors["text_inputs"]) == 1
    assert out.new_input_tensors["text_inputs"][0].tolist() == prefix
    assert out.metadata["keyed_spans"] == {KV_CACHE: {"main": 1}}


def test_verdict_pad_at_index_zero_is_never_keyed():
    """Custom input_ids starting with verdict_pad_id must set keyed_spans=0 so
    prefix cache cannot collide across requests with different verdicts."""
    cfg = _tiny_config()
    model = _make_stub_model(cfg)
    ids = torch.tensor([cfg.verdict_pad_id, 5, 6, 7], dtype=torch.long)
    layout = model._kv_layout_for(ids, PREDICT_ENCODED)[KV_CACHE]["main"]
    assert layout.keyed_spans == 0
    assert len(layout.spans) == 1 and layout.spans[0].kind == "rows"

    with pytest.raises(ValueError, match="verdict_pad_id"):
        model.process_prompt(None, ["text"], ["text"], mode=PREFILL_PREFIX, input_ids=ids.tolist())


def test_input_ids_bounds_validation():
    cfg = _tiny_config()
    model = _make_stub_model(cfg)
    verdicts = torch.zeros(cfg.num_views, cfg.hidden_size, dtype=torch.bfloat16)

    for bad in ([], [-1, 2], [1, cfg.total_embed_rows], [999999]):
        with pytest.raises(ValueError, match="input_ids"):
            model.process_prompt(None, ["text"], ["text"], mode=PREFILL_PREFIX, input_ids=bad)
        with pytest.raises(ValueError, match="input_ids"):
            model.process_prompt(None, ["text"], ["text"], input_ids=bad, verdict_embeds=verdicts)


def test_empty_x_query_is_rejected():
    """Empty x_query in the raw-table walk raises ValueError (HTTP 400)."""
    pytest.importorskip("pandas")
    cfg = _tiny_config()
    model = _make_stub_model(cfg)

    with pytest.raises(ValueError, match="x_query must contain at least 1 row"):
        model.process_prompt(
            "tlp",
            ["text"],
            ["text"],
            x_context={"a": [1.0, 2.0]},
            y_context={"y": ["c0", "c1"]},
            x_query={"a": []},
            target="y",
        )


def test_predict_and_predict_encoded_input_validation():
    """Malformed client kwargs raise ValueError (HTTP 400) rather than KeyError/RuntimeError."""
    cfg = _tiny_config()
    model = _make_stub_model(cfg)
    verdicts = torch.zeros(cfg.num_views, cfg.hidden_size, dtype=torch.bfloat16)
    valid_ids = [1, *cfg.table_token_ids, *cfg.column_token_ids, *[cfg.verdict_pad_id] * cfg.num_views, 6]

    # Mismatched verdict_pad_id count vs verdict_embeds rows.
    with pytest.raises(ValueError, match="verdict_pad_id tokens"):
        model.process_prompt(None, ["text"], ["text"], input_ids=[1, 2, 3], verdict_embeds=verdicts)

    # Bad base64 and wrong verdict_embeds shape.
    with pytest.raises(ValueError, match="Invalid verdict_embeds_b64"):
        model.process_prompt(None, ["text"], ["text"], input_ids=valid_ids, verdict_embeds_b64="!!!not-b64!!!")
    with pytest.raises(ValueError, match="elements, expected"):
        model.process_prompt(None, ["text"], ["text"], input_ids=valid_ids, verdict_embeds=[[1.0, 2.0]])

    # Invalid num_options / classes bounds and missing-both / mismatch checks.
    with pytest.raises(ValueError, match="requires num_options or classes"):
        model.process_prompt(None, ["text"], ["text"], input_ids=valid_ids, verdict_embeds=verdicts)
    for bad_opts in (0, -1, cfg.max_classes + 1):
        with pytest.raises(ValueError, match="num_options"):
            model.process_prompt(
                None, ["text"], ["text"], input_ids=valid_ids, verdict_embeds=verdicts, num_options=bad_opts,
            )
    for bad_opts in (1, 3):
        with pytest.raises(ValueError, match="must equal len\\(classes\\)"):
            model.process_prompt(
                None, ["text"], ["text"],
                input_ids=valid_ids, verdict_embeds=verdicts, classes=["a", "b"], num_options=bad_opts,
            )

    # Missing row_text with table_summary.
    with pytest.raises(ValueError, match="row_text"):
        model.process_prompt(None, ["text"], ["text"], table_summary={}, verdict_embeds=verdicts)

    # Missing required kwargs on predict walk.
    with pytest.raises(ValueError, match="missing required model_kwargs"):
        model.process_prompt(None, ["text"], ["text"], x_context={"a": [1.0]})

    # Raw table predict rejected when enable_encoder=False.
    llm_only = _make_stub_model(cfg, enable_encoder=False)
    with pytest.raises(ValueError, match="enable_encoder=True"):
        llm_only.process_prompt(
            None, ["text"], ["text"],
            x_context={"a": [1.0]}, y_context={"y": ["c0"]}, x_query={"a": [1.0]}, target="y",
        )


def test_categorical_only_prompt_rendering_with_missing_values():
    """Pure-categorical tables (0 numerical columns) with missing codes render cleanly."""
    classes, summary = build_table_summary(
        feature_stypes={"plan": "categorical", "tier": "categorical"},
        target="churn",
        target_categories=["0", "1"],
        target_codes=np.array([0, 1, 0, 0], dtype=np.int64),
        num_rows=4,
    )
    assert classes == ["0", "1"]
    rows = render_rows(
        numerical=np.empty((1, 0), dtype=np.float64),
        numerical_columns=[],
        context_sorted=np.empty((0, 4), dtype=np.float64),
        categorical_codes=np.array([[1, -1]], dtype=np.int64),
        categorical_columns=["plan", "tier"],
        categorical_categories=[["basic", "pro"], ["free", "paid"]],
        feature_columns=[c["name"] for c in summary["columns"][:-1]],
    )
    assert rows == [" Query row: plan=pro tier=?"]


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
    out_fp32 = model.process_prompt(
        None, ["text"], ["text"], input_ids=ids, verdict_embeds_b64=b64_fp32, num_options=cfg.max_classes,
    )
    torch.testing.assert_close(out_fp32.new_input_tensors["verdict_embeds"][0], verdicts_fp32.to(torch.bfloat16))

    # Postprocess slices [:num_options] and returns normalized 1D probabilities + logprobs.
    for raw in (torch.tensor([2.0, 0.5, -1.0, 99.0]), torch.tensor([[2.0, 0.5, -1.0, 99.0]])):
        parsed = json.loads(
            model.postprocess(raw, "text", {"num_options": 3, "classes": ["a", "b", "c"]}).decode("utf-8")
        )
        assert parsed["classes"] == ["a", "b", "c"]
        assert len(parsed["probs"]) == 3 and isinstance(parsed["probs"][0], float)
        assert len(parsed["logprobs"]) == 3 and isinstance(parsed["logprobs"][0], float)
        assert abs(sum(parsed["probs"]) - 1.0) < 1e-5
        assert parsed["probs"][0] > parsed["probs"][1] > parsed["probs"][2]

    prefill_reply = json.loads(model.postprocess(torch.zeros(1), "text", {"mode": PREFILL_PREFIX}).decode("utf-8"))
    assert prefill_reply == {"prefilled": True}

    raw_tensor_bytes = model.postprocess(verdicts_bf16, "tensor")
    decoded = torch.frombuffer(bytearray(raw_tensor_bytes), dtype=torch.bfloat16).view_as(verdicts_bf16)
    assert torch.equal(decoded, verdicts_bf16)


def test_walk_plan_and_graph_structure():
    full_model = _make_stub_model(enable_encoder=True)
    walks = full_model.get_graph_walk_graphs()
    assert set(walks.keys()) == {PREDICT_ENCODED, PREDICT, ENCODE_TABLE, PREFILL_PREFIX}
    assert full_model.walk_plan("p", ["text"], ["text"], {}, {"mode": PREFILL_PREFIX})[0].walk == PREFILL_PREFIX
    enc_step = full_model.walk_plan(
        "p", ["text"], ["tensor"], {},
        {"mode": ENCODE_TABLE, "table_schema": {"target": "y"}, "context_key": "abc", "seed": 5},
    )[0]
    assert enc_step.walk == ENCODE_TABLE
    assert enc_step.step_metadata == {"table_schema": {"target": "y"}, "context_key": "abc", "seed": 5}
    step = full_model.walk_plan(
        "p", ["text"], ["text"], {"x_ctx_num": []}, {"table_schema": {"target": "y"}, "context_key": "abc", "seed": 7},
    )[0]
    assert step.walk == PREDICT
    assert step.step_metadata == {"table_schema": {"target": "y"}, "context_key": "abc", "seed": 7}
    assert full_model.walk_plan("p", ["text"], ["text"], {"verdict_embeds": []}, {})[0].walk == PREDICT_ENCODED

    policies = full_model.get_chunking_policies()
    assert list(policies.keys()) == [LLM_NODE]
    assert len(policies[LLM_NODE]) == 1
    assert policies[LLM_NODE][0].chunkable is True
    assert policies[LLM_NODE][0].max_batch_tokens == TLPLMSubmodule.DEFAULT_MAX_BATCH_TOKENS
    assert set(policies[LLM_NODE][0].walks) == {PREDICT_ENCODED, PREDICT, PREFILL_PREFIX}

    llm_only = _make_stub_model(enable_encoder=False)
    assert set(llm_only.get_graph_walk_graphs().keys()) == {PREDICT_ENCODED, PREFILL_PREFIX}
    assert set(llm_only.kv_labels()[KV_CACHE]["main"].keys.walks) == {PREDICT_ENCODED, PREFILL_PREFIX}
    assert set(llm_only.get_chunking_policies()[LLM_NODE][0].walks) == {PREDICT_ENCODED, PREFILL_PREFIX}


def test_nemotron_h_verdict_splicing_option_logits_and_loader(tmp_path: Path):
    torch.manual_seed(0)
    cfg = _tiny_config()
    src = TLPNemotronHLM(cfg).eval()
    # Save a synthetic checkpoint in HF Nemotron-H layout and reload via meta -> materialize -> load_from_dir.
    (tmp_path / "lm").mkdir()
    lm_tensors: dict[str, torch.Tensor] = {}
    for name, param in src.named_parameters():
        if name == "embed_tokens.weight":
            lm_tensors["model.embeddings.weight"] = param.detach()[: cfg.vocab_size].contiguous()
        elif name.startswith("llm."):
            lm_tensors["model." + name[len("llm."):]] = param.detach().contiguous()
        else:
            lm_tensors[name] = param.detach().contiguous()
    table_tokens = torch.randn(NUM_TABLE_TOKENS, cfg.hidden_size)
    column_tokens = torch.randn(NUM_COLUMN_TOKENS, cfg.hidden_size)
    save_file(lm_tensors, str(tmp_path / "lm" / "model.safetensors"))
    save_file({"table_tokens": table_tokens, "column_tokens": column_tokens}, str(tmp_path / "tabular.safetensors"))

    with torch.device("meta"):
        lm = TLPNemotronHLM(cfg)
    lm = materialize(lm, NodePrecision(torch.float32), "cpu", at="model")
    lm.load_from_dir(tmp_path, device="cpu")
    lm.eval()

    torch.testing.assert_close(lm.embed_tokens.weight[: cfg.vocab_size], src.embed_tokens.weight[: cfg.vocab_size])
    torch.testing.assert_close(
        lm.embed_tokens.weight[cfg.vocab_size : cfg.vocab_size + NUM_TABLE_TOKENS], table_tokens,
    )
    torch.testing.assert_close(
        lm.embed_tokens.weight[cfg.vocab_size + NUM_TABLE_TOKENS : cfg.verdict_pad_id], column_tokens,
    )
    assert torch.all(lm.embed_tokens.weight[cfg.verdict_pad_id] == 0)

    ids = torch.tensor([1, cfg.table_token_ids[0], cfg.verdict_pad_id, 5, cfg.verdict_pad_id, 7], dtype=torch.long)
    verdicts = torch.randn(2, cfg.hidden_size)
    out = lm.embed_with_verdicts(ids, verdicts)
    torch.testing.assert_close(out[0], lm.embed_tokens.weight[1])
    torch.testing.assert_close(out[1], table_tokens[0])
    torch.testing.assert_close(out[2], verdicts[0])
    torch.testing.assert_close(out[3], lm.embed_tokens.weight[5])
    torch.testing.assert_close(out[4], verdicts[1])
    torch.testing.assert_close(out[5], lm.embed_tokens.weight[7])

    hidden = torch.randn(3, cfg.hidden_size)
    option_ids = torch.tensor([10, 20, 30, 40], dtype=torch.long)
    sliced = lm.option_logits(hidden, option_ids)
    full = lm.lm_head(hidden)[:, option_ids].float()
    torch.testing.assert_close(sliced, full)


def test_submodule_split_inputs_and_encoder_batching():
    cfg = _tiny_config()
    lm = TLPNemotronHLM(cfg).eval()
    sub = TLPLMSubmodule(lm, cfg, option_ids=[10, 20, 30, 40], max_batch_size=8)
    assert sub.max_batch_size(PREDICT_ENCODED) == 8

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
    seq_info = sub.get_input_sequence_len(PREDICT_ENCODED, None, {"text_inputs": [ids[:3], ids[3:]]})
    assert seq_info is not None and seq_info.seq_len == len(ids)

    # Encoder submodule groups concurrent rows sharing (context_key, seed, x_qry_categories) into one call.
    calls: list[tuple[int, int]] = []

    class _FakeEncoder:
        def encode_tensors(self, x_ctx_num, x_ctx_cat, y_ctx_cat, x_qry_num, x_qry_cat, schema, *, seed=0):
            calls.append((x_qry_num.shape[0], seed))
            return x_qry_num[:, :1].unsqueeze(-1).expand(-1, cfg.num_views, cfg.hidden_size).clone()

    enc_sub = TLPEncoderSubmodule(_FakeEncoder(), cfg)
    assert enc_sub.max_batch_size(PREDICT) == TLPEncoderSubmodule.DEFAULT_MAX_BATCH_SIZE

    def _row(val: float, ctx_key: str, seed: int = 0) -> NodeInputs:
        return NodeInputs(
            tensor_inputs={
                "x_ctx_num": torch.zeros(2, 1),
                "x_ctx_cat": torch.zeros(2, 0, dtype=torch.long),
                "y_ctx_cat": torch.tensor([0, 1], dtype=torch.long),
                "x_qry_num": torch.tensor([[val]]),
                "x_qry_cat": torch.zeros(1, 0, dtype=torch.long),
            },
            kwargs={"table_schema": {"x_qry_categories": []}, "context_key": ctx_key, "seed": seed},
        )

    rows = [_row(1.0, "tblA", 0), _row(2.0, "tblB", 0), _row(3.0, "tblA", 0), _row(4.0, "tblA", 1)]
    out = enc_sub.forward_batched(PREDICT, None, rows=rows).row_outputs["verdict_embeds"]
    assert out.shape == (4, cfg.num_views, cfg.hidden_size)
    assert calls == [(2, 0), (1, 0), (1, 1)]
    for i, expected in enumerate((1.0, 2.0, 3.0, 4.0)):
        assert float(out[i, 0, 0]) == expected


def test_align_query_categories_reuses_context_vocab_and_isolates_unseen():
    """Pure-Python unit test for _align_query_categories (runs in CI without sdm)."""
    from mstar.model.tlp.components.tabular_data import _align_query_categories

    ctx_specs = [{"kind": "str", "values": ["free", "pro", "team"]}]
    codes_seen, extra_seen = _align_query_categories(
        ctx_specs, torch.tensor([[0]], dtype=torch.int64), [{"kind": "str", "values": ["pro"]}],
    )
    assert codes_seen.tolist() == [[1]]
    assert extra_seen is None

    codes_miss, extra_miss = _align_query_categories(
        ctx_specs, torch.tensor([[-1]], dtype=torch.int64), [{"kind": "str", "values": []}],
    )
    assert codes_miss.tolist() == [[-1]]
    assert extra_miss is None

    codes_new, extra_new = _align_query_categories(
        ctx_specs, torch.tensor([[0]], dtype=torch.int64), [{"kind": "str", "values": ["enterprise"]}],
    )
    assert codes_new.tolist() == [[3]]
    assert extra_new == [{"kind": "str", "values": ["free", "pro", "team", "enterprise"]}]

    # Type mismatches raise ValueError (HTTP 400) rather than failing later on the GPU worker.
    int_ctx = [{"kind": "tensor", "dtype": "int64", "values": [15213, 94305]}]
    with pytest.raises(ValueError, match="zip.*kind=str.*expected tensor"):
        _align_query_categories(
            int_ctx, torch.tensor([[0]], dtype=torch.int64), [{"kind": "str", "values": ["15213"]}],
            col_names=["zip"],
        )
    with pytest.raises(ValueError, match="plan.*kind=tensor.*expected str"):
        _align_query_categories(
            ctx_specs, torch.tensor([[0]], dtype=torch.int64),
            [{"kind": "tensor", "dtype": "int64", "values": [15213]}],
            col_names=["plan"],
        )
    with pytest.raises(ValueError, match="zip.*non-integer"):
        _align_query_categories(
            int_ctx, torch.tensor([[0]], dtype=torch.int64),
            [{"kind": "tensor", "dtype": "float64", "values": [15213.5]}],
            col_names=["zip"],
        )
    with pytest.raises(ValueError, match="flag.*dtype=int64.*expected bool"):
        _align_query_categories(
            [{"kind": "tensor", "dtype": "bool", "values": [False, True]}],
            torch.tensor([[0]], dtype=torch.int64),
            [{"kind": "tensor", "dtype": "int64", "values": [1]}],
            col_names=["flag"],
        )
    # Int query value into a float context column is valid (JSON numbers).
    float_ctx = [{"kind": "tensor", "dtype": "float64", "values": [1.5, 2.5]}]
    codes_f, extra_f = _align_query_categories(
        float_ctx, torch.tensor([[0]], dtype=torch.int64),
        [{"kind": "tensor", "dtype": "int64", "values": [3]}],
        col_names=["score"],
    )
    assert codes_f.tolist() == [[2]]
    assert extra_f == [{"kind": "tensor", "dtype": "float64", "values": [1.5, 2.5, 3]}]


def test_missing_y_context_labels_are_rejected():
    """Null / NaN labels in y_context raise ValueError naming offending rows (HTTP 400)."""
    pytest.importorskip("pandas")
    pytest.importorskip("sdm", minversion="0.4.0")
    from mstar.model.tlp.components.tabular_data import prepare_table_request

    with pytest.raises(ValueError, match="null/NaN label.*\\[1, 3\\]"):
        prepare_table_request(
            x_context={"a": [1.0, 2.0, 3.0, 4.0]},
            y_context={"y": ["cat", None, "dog", float("nan")]},
            x_query={"a": [2.5]},
            target="y",
        )


def test_categorical_query_rows_align_to_context_vocab_and_batch():
    """Different seen categorical query values reuse x_ctx_categories and batch together; unseen values split."""
    pytest.importorskip("pandas")
    pytest.importorskip("sdm", minversion="0.4.0")
    from mstar.model.tlp.components.tabular_data import prepare_table_request

    x_ctx = {"plan": ["free", "pro", "free", "pro"], "spend": [10.0, 50.0, 20.0, 80.0]}
    y_ctx = {"churn": ["yes", "no", "yes", "no"]}
    p_free = prepare_table_request(x_ctx, y_ctx, {"plan": ["free"], "spend": [15.0]}, target="churn")
    p_pro = prepare_table_request(x_ctx, y_ctx, {"plan": ["pro"], "spend": [65.0]}, target="churn")
    p_new = prepare_table_request(x_ctx, y_ctx, {"plan": ["enterprise"], "spend": [200.0]}, target="churn")

    assert p_free.context_key == p_pro.context_key == p_new.context_key
    assert p_free.schema["x_qry_categories"] is None
    assert p_pro.schema["x_qry_categories"] is None
    assert p_free.x_qry_cat.item() != p_pro.x_qry_cat.item()
    assert p_new.schema["x_qry_categories"] is not None
    assert "enterprise" in p_new.schema["x_qry_categories"][0]["values"]

    cfg = _tiny_config()
    calls: list[int] = []

    class _FakeEncoder:
        def encode_tensors(self, x_ctx_num, x_ctx_cat, y_ctx_cat, x_qry_num, x_qry_cat, schema, *, seed=0):
            del x_ctx_num, x_ctx_cat, y_ctx_cat, x_qry_cat, schema, seed
            calls.append(int(x_qry_num.shape[0]))
            return x_qry_num[:, :1].unsqueeze(-1).expand(-1, cfg.num_views, cfg.hidden_size).clone()

    enc_sub = TLPEncoderSubmodule(_FakeEncoder(), cfg)
    rows = [
        NodeInputs(
            tensor_inputs={
                "x_ctx_num": p.x_ctx_num,
                "x_ctx_cat": p.x_ctx_cat,
                "y_ctx_cat": p.y_ctx_cat,
                "x_qry_num": p.x_qry_num,
                "x_qry_cat": p.x_qry_cat,
            },
            kwargs={"table_schema": p.schema, "context_key": p.context_key, "seed": 0},
        )
        for p in (p_free, p_pro, p_new)
    ]
    out = enc_sub.forward_batched(PREDICT, None, rows=rows).row_outputs["verdict_embeds"]
    assert calls == [2, 1]
    assert [float(out[i, 0, 0]) for i in range(3)] == [15.0, 65.0, 200.0]

    # String query value in an int categorical column raises ValueError (HTTP 400) in prepare_table_request.
    with pytest.raises(ValueError, match="zip.*kind=str.*expected tensor"):
        prepare_table_request(
            x_context={"zip": [15213, 94305, 15213], "spend": [10.0, 20.0, 30.0]},
            y_context={"churn": ["yes", "no", "yes"]},
            x_query={"zip": ["15213"], "spend": [15.0]},
            target="churn",
            stypes={"zip": "categorical", "spend": "numerical", "churn": "categorical"},
        )
    # Non-numeric string in a numerical column also raises ValueError (HTTP 400).
    with pytest.raises(ValueError):
        prepare_table_request(
            x_context={"spend": [10.0, 20.0, 30.0, 40.0, 50.0]},
            y_context={"churn": ["yes", "no", "yes", "no", "yes"]},
            x_query={"spend": ["not-a-number"]},
            target="churn",
        )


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


def test_whole_table_fanout_encoded_plan_and_limits():
    """plan_request_fanout splits batched predict_encoded into prefill_prefix + Q rows and enforces max_table_rows."""
    cfg = _tiny_config()
    model = _make_stub_model(cfg)
    model.max_table_rows = 4
    pfx = [1, 2, *cfg.table_token_ids, 3, *cfg.column_token_ids]
    rows = [
        pfx + [10, *[cfg.verdict_pad_id] * cfg.num_views, 20],
        pfx + [11, 12, 13, *[cfg.verdict_pad_id] * cfg.num_views, 21, 22],
        pfx + [14, *[cfg.verdict_pad_id] * cfg.num_views, 23],
    ]
    verdicts_bf16 = torch.randn(3, cfg.num_views, cfg.hidden_size, dtype=torch.bfloat16)
    b64 = base64.b64encode(verdicts_bf16.contiguous().view(torch.uint8).numpy().tobytes()).decode("ascii")

    assert model.needs_request_fanout({"input_ids": rows[0], "verdict_embeds_b64": b64}) is False
    assert model.needs_request_fanout({"x_context": {"a": [1]}, "x_query": {"a": [1]}}) is False
    assert model.needs_request_fanout({"x_context": {"a": [1]}, "x_query": {"a": [1, 2]}}) is True
    assert model.needs_request_fanout({"input_ids": rows, "verdict_embeds_b64": b64}) is True
    assert model.needs_request_fanout({"mode": PREFILL_PREFIX, "input_ids": rows}) is False
    assert model.needs_request_fanout(
        {"mode": ENCODE_TABLE, "x_context": {"a": [1]}, "x_query": {"a": [1, 2]}}
    ) is False

    plan = model.plan_request_fanout(
        None, ["text"], ["text"],
        {"input_ids": rows, "verdict_embeds_b64": b64, "classes": ["a", "b", "c"], "seed": 7},
    )
    assert plan is not None
    assert len(plan.warmup) == 1
    assert plan.warmup[0]["model_kwargs"]["mode"] == PREFILL_PREFIX
    assert plan.warmup[0]["model_kwargs"]["input_ids"] == pfx
    assert plan.build_items is None
    assert len(plan.items) == 3
    for i, item in enumerate(plan.items):
        mk = item["model_kwargs"]
        assert mk["input_ids"].tolist() == rows[i]
        assert torch.equal(mk["verdict_embeds"], verdicts_bf16[i])
        assert mk["seed"] == 7
        # Each item runs cleanly through standard single-row process_prompt with prefix caching.
        out = model.process_prompt(None, ["text"], ["text"], **mk)
        assert out.metadata["keyed_spans"][KV_CACHE]["main"] == 1
        assert MAMBA_STATE in out.metadata["state_layout"]

    # Gather merges Q single-row JSON replies into one 2D [Q, C] reply.
    row_replies = [
        json.dumps({"probs": [0.7, 0.2, 0.1], "logprobs": [-0.36, -1.61, -2.30], "classes": ["a", "b", "c"]}).encode()
        for _ in range(3)
    ]
    merged = json.loads(plan.gather(row_replies).decode("utf-8"))
    assert merged["classes"] == ["a", "b", "c"]
    assert len(merged["probs"]) == 3 and merged["probs"][0] == [0.7, 0.2, 0.1]
    assert len(merged["logprobs"]) == 3

    # prefix_cache=False skips the warmup prefill_prefix sub-request.
    plan_nocache = model.plan_request_fanout(
        None, ["text"], ["text"],
        {"input_ids": rows, "verdict_embeds_b64": b64, "num_options": 3, "prefix_cache": False},
    )
    assert plan_nocache is not None and plan_nocache.warmup == []

    # Mismatched prefixes across rows raise ValueError (HTTP 400).
    with pytest.raises(ValueError, match="do not share row 0"):
        model.plan_request_fanout(
            None, ["text"], ["text"],
            {"input_ids": [rows[0], [99, *rows[1][1:]]], "verdict_embeds": verdicts_bf16[:2], "num_options": 3},
        )

    # Exceeding max_table_rows raises ValueError (HTTP 400).
    too_many = rows + [rows[0], rows[1]]
    with pytest.raises(ValueError, match="exceeding max_table_rows=4"):
        model.plan_request_fanout(
            None, ["text"], ["text"],
            {"input_ids": too_many, "verdict_embeds": torch.zeros(5, cfg.num_views, cfg.hidden_size), "num_options": 3},
        )

    # Mismatched query_description list length raises ValueError (HTTP 400).
    with pytest.raises(ValueError, match="query_description list length"):
        model._normalize_query_descriptions(["only one"], 3)
    assert model._normalize_query_descriptions("shared", 3) == ["shared", "shared", "shared"]


def test_rust_frontend_bridge_fanout_execution_and_abort():
    """RustFrontendBridge._run_fanout runs warmup first, fans out items, gathers one reply, and aborts on cancel."""
    import asyncio

    from mstar.api_server.rust_frontend import RustFrontendBridge
    from mstar.model.base import RequestFanout

    order: list[str] = []
    sent: list[dict] = []
    aborted: list[str] = []

    class _FakeServer:
        max_concurrent_requests = 4

        def __init__(self, plan_fn):
            self.model = SimpleNamespace(plan_request_fanout=plan_fn)
            self._submitted: dict[str, dict] = {}

        def submit_request(self, *, request_id: str, **kwargs):
            self._submitted[request_id] = kwargs
            order.append("warmup" if "-w" in request_id else "item")

        async def collect_results(self, request_id: str):
            mk = self._submitted[request_id]["model_kwargs"]
            if mk.get("mode") == PREFILL_PREFIX:
                await asyncio.sleep(0.01)
                return [SimpleNamespace(modality="text", data=b'{"prefilled": true}')]
            if mk.get("mode") == ENCODE_TABLE:
                await asyncio.sleep(0.01)
                return [SimpleNamespace(modality="tensor", data=b"\x01\x02\x03")]
            if mk.get("hang"):
                await asyncio.sleep(10.0)
            idx = mk["idx"]
            payload = json.dumps({"probs": [float(idx), 1.0 - float(idx)], "logprobs": [0.0, -1.0]}).encode()
            return [SimpleNamespace(modality="text", data=payload)]

        def abort_request(self, request_id: str):
            aborted.append(request_id)

    def _make_bridge(plan_fn):
        bridge = object.__new__(RustFrontendBridge)
        bridge.server = _FakeServer(plan_fn)
        bridge._fanout_tasks = {}
        bridge._send = sent.append
        return bridge

    # 1. Parallel warmup (prefill_prefix + encode_table) -> build_items -> parallel fan-out + gather.
    def _ok_plan(prompt, in_m, out_m, mk):
        del prompt, in_m, out_m, mk
        return RequestFanout(
            warmup=[
                {"text": "", "input_modalities": ["text"], "output_modalities": ["text"],
                 "model_kwargs": {"mode": PREFILL_PREFIX}},
                {"text": "", "input_modalities": ["text"], "output_modalities": ["tensor"],
                 "model_kwargs": {"mode": ENCODE_TABLE}},
            ],
            items=[],
            build_items=lambda w_replies: [
                {"text": "", "input_modalities": ["text"], "output_modalities": ["text"],
                 "model_kwargs": {"idx": i, "tag": w_replies[1]}}
                for i in range(len(w_replies[1]))
            ],
            gather=lambda replies: json.dumps({
                "probs": [json.loads(r)["probs"] for r in replies],
                "classes": ["a", "b"],
            }).encode(),
        )

    async def _run_all():
        b1 = _make_bridge(_ok_plan)
        await b1._run_fanout("req-1", 1, {"rid": "req-1", "sub": 1, "output_modalities": ["text"]})
        assert order[:2] == ["warmup", "warmup"] and order[2:] == ["item", "item", "item"]
        assert len(sent) == 2 and sent[0]["t"] == "chunk" and sent[1]["t"] == "done"
        body = json.loads(sent[0]["data"].decode())
        assert body["probs"] == [[0.0, 1.0], [1.0, 0.0], [2.0, -1.0]]

        # 2. ValueError in plan_request_fanout refuses with HTTP 400.
        sent.clear()
        b2 = _make_bridge(lambda *_: (_ for _ in ()).throw(ValueError("too many rows")))
        await b2._run_fanout("req-2", 2, {"rid": "req-2", "sub": 2, "output_modalities": ["text"]})
        assert len(sent) == 1 and sent[0]["modality"] == "error" and sent[0]["metadata"]["status"] == 400

        # 3. Client abort cancels fan-out task and aborts in-flight sub-requests.
        aborted.clear()
        b3 = _make_bridge(lambda *_: RequestFanout(
            items=[{"text": "", "input_modalities": ["text"], "output_modalities": ["text"],
                    "model_kwargs": {"hang": True, "idx": i}} for i in range(2)],
            gather=lambda r: b"{}",
        ))
        task = asyncio.create_task(b3._run_fanout("req-3", 3, {"rid": "req-3", "sub": 3}))
        b3._fanout_tasks[3] = task
        await asyncio.sleep(0.02)
        b3._abort({"rid": "req-3", "sub": 3})
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(aborted) == 2

    asyncio.run(_run_all())


def test_multi_row_align_query_categories():
    """_align_query_categories aligns Q rows at once, deduplicating unseen values and validating types."""
    from mstar.model.tlp.components.tabular_data import _align_query_categories

    ctx_specs = [{"kind": "str", "values": ["free", "pro"]}]
    raw_qry_specs = [{"kind": "str", "values": ["enterprise", "free", "vip", "pro"]}]
    raw_codes = torch.tensor([[1], [0], [-1], [2], [0]], dtype=torch.int64)
    aligned, extra = _align_query_categories(ctx_specs, raw_codes, raw_qry_specs, col_names=["plan"])
    # free->0, enterprise->2, missing->-1, vip->3, enterprise->2 (reused)
    assert aligned.tolist() == [[0], [2], [-1], [3], [2]]
    assert extra == [{"kind": "str", "values": ["free", "pro", "enterprise", "vip"]}]

    # All-seen multi-row query keeps x_qry_categories=None.
    seen_codes = torch.tensor([[1], [3], [-1]], dtype=torch.int64)
    aligned_seen, extra_seen = _align_query_categories(ctx_specs, seen_codes, raw_qry_specs, col_names=["plan"])
    assert aligned_seen.tolist() == [[0], [1], [-1]]
    assert extra_seen is None

    # Int categorical column with None in a multi-row query (pandas promotes to float64, e.g. [15213.0, NaN]).
    int_ctx = [{"kind": "tensor", "dtype": "int64", "values": [10001, 15213]}]
    float_promoted_qry = [{"kind": "tensor", "dtype": "float64", "values": [15213.0, 94305.0]}]
    aligned_int, extra_int = _align_query_categories(
        int_ctx, torch.tensor([[0], [-1], [1]], dtype=torch.int64), float_promoted_qry, col_names=["zip"],
    )
    assert aligned_int.tolist() == [[1], [-1], [2]]
    assert extra_int == [{"kind": "tensor", "dtype": "int64", "values": [10001, 15213, 94305]}]


def test_multi_row_prepare_table_request_and_encode_table_fanout():
    """prepare_table_request parses Q rows once; encode_table runs 1 KumoTabular call -> Q predict_encoded rows."""
    pytest.importorskip("pandas")
    pytest.importorskip("sdm", minversion="0.4.0")
    from mstar.model.tlp.components.tabular_data import PreparedTable, prepare_table_request

    x_ctx = {"plan": ["free", "pro", "free", "pro"], "spend": [10.0, 50.0, 20.0, 80.0]}
    y_ctx = {"churn": ["yes", "no", "yes", "no"]}
    with pytest.raises(ValueError, match="at least 1 row"):
        prepare_table_request(x_ctx, y_ctx, {"plan": [], "spend": []}, target="churn")

    prepared = prepare_table_request(
        x_ctx, y_ctx,
        {"plan": ["free", "enterprise", "pro"], "spend": [15.0, 200.0, 65.0]},
        target="churn",
    )
    assert len(prepared.row_texts) == 3
    assert prepared.row_text == prepared.row_texts[0]
    assert tuple(prepared.x_qry_num.shape) == (3, 1)
    assert tuple(prepared.x_qry_cat.shape) == (3, 1)
    assert prepared.schema["x_qry_categories"] is not None

    cfg = _tiny_config()
    model = _make_stub_model(cfg)
    model._chat_parts = ([1], "A:")
    model._tokenize = lambda s: [10 + (ord(ch) % 20) for ch in s[:8]] or [10]
    plan = model.plan_request_fanout(
        "Customer churn", ["text"], ["text"],
        {
            "x_context": x_ctx,
            "y_context": y_ctx,
            "x_query": {"plan": ["free", "enterprise", "pro"], "spend": [15.0, 200.0, 65.0]},
            "target": "churn",
            "seed": 3,
        },
    )
    assert plan is not None and plan.build_items is not None
    assert len(plan.warmup) == 2
    assert plan.warmup[0]["model_kwargs"]["mode"] == PREFILL_PREFIX
    assert plan.warmup[1]["model_kwargs"]["mode"] == ENCODE_TABLE
    assert plan.warmup[1]["output_modalities"] == ["tensor"]
    assert isinstance(plan.warmup[1]["model_kwargs"]["_prepared_table"], PreparedTable)

    # Stage 1: encode_table runs 1 KumoTabular call for all 3 rows and emits raw BF16 bytes.
    calls: list[int] = []

    class _FakeEncoder:
        def encode_tensors(self, x_ctx_num, x_ctx_cat, y_ctx_cat, x_qry_num, x_qry_cat, schema, *, seed=0):
            del x_ctx_num, x_ctx_cat, y_ctx_cat, x_qry_cat, schema, seed
            calls.append(int(x_qry_num.shape[0]))
            return x_qry_num[:, :1].unsqueeze(-1).expand(-1, cfg.num_views, cfg.hidden_size).clone()

    enc_sub = TLPEncoderSubmodule(_FakeEncoder(), cfg)
    assert enc_sub.max_batch_size(ENCODE_TABLE) == 1
    assert enc_sub.can_batch(SimpleNamespace(graph_walk=ENCODE_TABLE), [NodeInputs()]) is False
    enc_in = model.process_prompt(None, ["text"], ["tensor"], **plan.warmup[1]["model_kwargs"])
    assert enc_in.metadata["mode"] == ENCODE_TABLE
    assert enc_in.metadata["state_layout"][KV_CACHE]["main"].spans == ()
    enc_row = NodeInputs(
        tensor_inputs={k: enc_in.new_input_tensors[k][0]
                       for k in ("x_ctx_num", "x_ctx_cat", "y_ctx_cat", "x_qry_num", "x_qry_cat")},
        kwargs={
            "table_schema": enc_in.metadata["table_schema"],
            "context_key": enc_in.metadata["context_key"],
            "seed": plan.warmup[1]["model_kwargs"]["seed"],
        },
    )
    verdicts_out = enc_sub.forward(ENCODE_TABLE, None, rows=[enc_row])["verdict_embeds"][0]
    assert calls == [3]
    assert tuple(verdicts_out.shape) == (3, cfg.num_views, cfg.hidden_size)
    verdicts_bytes = model.postprocess(verdicts_out, "tensor")

    # Stage 2: build_items slices [Q, V, H] into Q standard predict_encoded requests.
    items = plan.build_items([b'{"prefilled": true}', verdicts_bytes])
    assert len(items) == 3
    for i, expected in enumerate((15.0, 200.0, 65.0)):
        mk = items[i]["model_kwargs"]
        assert float(mk["verdict_embeds"][0, 0]) == expected
        p_out = model.process_prompt(None, ["text"], ["text"], **mk)
        assert p_out.metadata["keyed_spans"][KV_CACHE]["main"] == 1
        assert MAMBA_STATE in p_out.metadata["state_layout"]
