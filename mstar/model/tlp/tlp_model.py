"""TLPModel — ``nvidia/Kumo-Labs-Tabular-Language-Predictor`` in M*.

Multimodal LLM that treats tables as a native modality alongside text via a
two-node Walk Graph:

    tabular_encoder — KumoTabular (large, 8 views) + TLPProjector -> verdict_embeds [8, 3136]
    LLM             — Nemotron-H 4B hybrid (21 Mamba-2 + 4 NoPE GQA + 17 squared-ReLU MLP)
                      with the 8 static soft-prompt tokens baked into ``embed_tokens``,
                      paged KV cache + Mamba-2 recurrent prefix snapshot caching, and
                      direct option-letter log-softmax readout.

Four walks over the graph:

    predict_encoded — LLM only, taking pre-encoded ``verdict_embeds`` (base64 or list)
                      beside the rendered prompt or precomputed ``input_ids``; ideal when
                      the caller batches KumoTabular across all query rows of a table.
    predict         — Sequential([tabular_encoder, LLM]) for end-to-end single-row
                      table classification (supports GPU disaggregation in YAML).
    encode_table    — tabular_encoder only, batch-encoding Q query rows of one table in a
                      single KumoTabular call into a ``[Q, 8, 3136]`` BF16 tensor.
    prefill_prefix  — LLM only, warming the shared table/column prefix into KV + Mamba-2
                      prefix caches ahead of concurrent query-row fan-out.
"""

from __future__ import annotations

import base64
import binascii
import functools
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mstar.communication.tensors import NameToTensorList
from mstar.distributed.base import ShardingConfig
from mstar.engine.precision import NodePrecision, materialize
from mstar.engine.state import (
    Array,
    Attend,
    Causal,
    CausalConv,
    Entry,
    KVEntry,
    Layout,
    Mamba2,
    Read,
    TensorType,
    Value,
)
from mstar.graph.base import GraphEdge, GraphNode, GraphSection, Sequential, TensorPointerInfo
from mstar.graph.special_destinations import EMIT_TO_CLIENT
from mstar.model.base import (
    ChunkingPolicy,
    KVLabel,
    LabelLayout,
    Model,
    PrefixKeys,
    ProcessPromptOutput,
    RequestFanout,
    Span,
    WalkStep,
    state_layouts,
)
from mstar.model.loader import load_weights
from mstar.model.submodule_base import NodeSubmodule
from mstar.model.tlp.components.nemotron_h import TLPNemotronHLM
from mstar.model.tlp.components.tabular_data import PreparedTable, prepare_table_request
from mstar.model.tlp.components.tabular_encoder import TLPTabularEncoder
from mstar.model.tlp.config import (
    ATTN,
    DEFAULT_REVISION,
    ENCODE_TABLE,
    ENCODER_NODE,
    KV_CACHE,
    LLM_NODE,
    MAMBA,
    MAMBA_CONV,
    MAMBA_STATE,
    PREDICT,
    PREDICT_ENCODED,
    PREFILL_PREFIX,
    TLPConfig,
)
from mstar.model.tlp.prompt import (
    PROMPT_PREFIX_TEMPLATE,
    PROMPT_SUFFIX_TEMPLATE,
    option_token_ids,
    split_chat_wrapper,
)
from mstar.model.tlp.submodules import TLPEncoderSubmodule, TLPLMSubmodule
from mstar.model.utils import capture_ladder

logger = logging.getLogger(__name__)

# Request kwargs consumed in `process_prompt` (stripped before ZMQ control messages).
PREPROCESS_ONLY = (
    "verdict_embeds",
    "verdict_embeds_b64",
    "input_ids",
    "table_summary",
    "row_text",
    "row_texts",
    "query_description",
    "x_context",
    "y_context",
    "x_query",
    "stypes",
    "target",
    "description",
    "column_descriptions",
    "class_descriptions",
    "_prepared_table",
)

# Metadata keys produced only by `process_prompt` for `walk_plan` (dropped if sent by a client).
INTERNAL_KWARGS = ("table_schema", "context_key")

REQUEST_KWARGS = frozenset({
    *PREPROCESS_ONLY,
    "num_options",
    "classes",
    "mode",
    "prefix_cache",
    "seed",
})

_ENCODER_INPUT_NAMES = ["x_ctx_num", "x_ctx_cat", "y_ctx_cat", "x_qry_num", "x_qry_cat"]


def _gather_row_replies(replies: list[bytes], classes: list[str] | None) -> bytes:
    """Merge ``Q`` single-row JSON replies into one ``[Q, C]`` whole-table response."""
    parsed = [json.loads(raw.decode("utf-8")) for raw in replies]
    payload: dict[str, Any] = {
        "logprobs": [p["logprobs"] for p in parsed],
        "probs": [p["probs"] for p in parsed],
    }
    if classes is not None:
        payload["classes"] = list(classes)
    elif parsed and "classes" in parsed[0]:
        payload["classes"] = list(parsed[0]["classes"])
    return json.dumps(payload).encode("utf-8")


class TLPModel(Model):
    NAME = "TLP"
    PREPROCESS_ONLY_KWARGS = PREPROCESS_ONLY
    INTERNAL_KWARGS = INTERNAL_KWARGS
    METADATA_FILES = (
        "config.json",
        "lm/config.json",
        "lm/generation_config.json",
        "tokenizer/tokenizer.json",
        "tokenizer/tokenizer_config.json",
        "tokenizer/chat_template.jinja",
    )

    DEFAULT_MAX_TABLE_ROWS = 1024

    def __init__(
        self,
        model_path_hf: str,
        cache_dir: str | None = None,
        revision: str | None = DEFAULT_REVISION,
        enable_encoder: bool = True,
        max_batch_size: int = TLPLMSubmodule.DEFAULT_MAX_BATCH_SIZE,
        max_table_rows: int = DEFAULT_MAX_TABLE_ROWS,
        prefill_graphs: bool = True,
        prefill_capture_batch_sizes: list[int] | None = None,
        **kwargs: Any,
    ) -> None:
        del kwargs
        if not isinstance(prefill_graphs, bool):
            raise ValueError(f"prefill_graphs must be true or false, got {prefill_graphs!r}")
        self.model_path_hf = model_path_hf
        self.cache_dir = cache_dir
        self.revision = revision
        self.enable_encoder = bool(enable_encoder)
        self.max_batch_size = int(max_batch_size)
        self.max_table_rows = int(max_table_rows)
        self.prefill_graphs = prefill_graphs
        self.prefill_capture_batch_sizes = (
            capture_ladder("prefill_capture_batch_sizes", prefill_capture_batch_sizes)
            if prefill_capture_batch_sizes is not None
            else None
        )
        self.local_dir = self._resolve_metadata()
        self.config = TLPConfig.from_dir(self.local_dir)
        self._submodule_cache: dict[str, NodeSubmodule | None] = {}

    def _resolve_metadata(self) -> str:
        p = Path(self.model_path_hf)
        if p.is_dir():
            return str(p)
        from huggingface_hub import snapshot_download

        return snapshot_download(
            repo_id=self.model_path_hf,
            revision=self.revision,
            cache_dir=self.cache_dir,
            allow_patterns=list(self.METADATA_FILES),
        )

    def _resolve_weights(self) -> str:
        p = Path(self.model_path_hf)
        if p.is_dir():
            return str(p)
        from huggingface_hub import snapshot_download

        return snapshot_download(
            repo_id=self.model_path_hf,
            revision=self.revision,
            cache_dir=self.cache_dir,
        )

    def checkpoint_path(self) -> str:
        return self._resolve_weights()

    @functools.cached_property
    def tokenizer(self):
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(str(Path(self.local_dir) / "tokenizer"))

    @functools.cached_property
    def _chat_parts(self) -> tuple[list[int], str]:
        user_start, reply_start = split_chat_wrapper(self.tokenizer)
        user_start_ids = self.tokenizer(user_start, add_special_tokens=False)["input_ids"]
        return user_start_ids, reply_start

    @functools.cached_property
    def _option_ids(self) -> list[int]:
        return option_token_ids(self.tokenizer, self.config.max_classes)

    def _tokenize(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    # ------------------------------------------------------------------
    # State contract & prefix caching
    # ------------------------------------------------------------------

    def declare_state(self) -> list[Array | Value]:
        c = self.config
        ssm_dtype = getattr(torch, c.mamba_ssm_cache_dtype, torch.float32)
        return [
            Array(
                KV_CACHE,
                nodes={LLM_NODE},
                layers=c.attention_layers,
                entry=KVEntry(heads=c.num_key_value_heads, head_dim=c.head_dim),
                max_len=c.max_position_embeddings,
                reads={ATTN: Read(mask=Causal(), op=Attend(q_heads=c.num_attention_heads))},
            ),
            Value(
                MAMBA_STATE,
                nodes={LLM_NODE},
                layers=c.mamba_layers,
                entry=Entry({
                    "ssm": TensorType(
                        (c.mamba_num_heads, c.mamba_head_dim, c.ssm_state_size),
                        dtype=ssm_dtype,
                        shard=0,
                    ),
                    "conv": TensorType(
                        (c.conv_dim, c.conv_kernel - 1),
                        dtype=None,
                        shard=0,
                    ),
                }),
                updates={
                    MAMBA_CONV: CausalConv(),
                    MAMBA: Mamba2(time_step_limit=c.time_step_limit),
                },
            ),
        ]

    def kv_labels(self) -> dict[str, dict[str, KVLabel]]:
        # Key the discrete token-ID prefix (Span 0, before the verdict slot) across all active walks.
        walks = (PREDICT_ENCODED, PREDICT, PREFILL_PREFIX) if self.enable_encoder else (PREDICT_ENCODED, PREFILL_PREFIX)
        return {
            KV_CACHE: {
                "main": KVLabel(
                    growth=(),
                    keys=PrefixKeys("text_inputs", walks, growth=False),
                ),
            },
        }

    def get_chunking_policies(self) -> dict[str, tuple[ChunkingPolicy, ...]]:
        walks = (PREDICT_ENCODED, PREDICT, PREFILL_PREFIX) if self.enable_encoder else (PREDICT_ENCODED, PREFILL_PREFIX)
        return {
            LLM_NODE: (
                ChunkingPolicy(
                    walks=walks,
                    chunkable=True,
                    max_batch_tokens=TLPLMSubmodule.DEFAULT_MAX_BATCH_TOKENS,
                ),
            ),
        }

    def get_request_resource_configs(
        self, input_modalities: list[str], output_modalities: list[str], model_kwargs: dict,
    ) -> dict[str, Any]:
        del input_modalities, output_modalities, model_kwargs
        return {}

    def request_kwargs(self) -> frozenset[str]:
        return REQUEST_KWARGS

    def get_max_output_tokens(self, **model_kwargs) -> int:
        del model_kwargs
        return 1

    # ------------------------------------------------------------------
    # Walk Graph
    # ------------------------------------------------------------------

    def get_graph_walk_graphs(self) -> dict[str, GraphSection]:
        emit_probs = GraphEdge(
            next_node=EMIT_TO_CLIENT,
            name="option_logprobs",
            output_modality="text",
            persist=True,
        )
        predict_encoded = GraphNode(
            name=LLM_NODE,
            input_names=["text_inputs", "verdict_embeds"],
            outputs=[emit_probs],
        )
        predict = Sequential([
            GraphNode(
                name=ENCODER_NODE,
                input_names=_ENCODER_INPUT_NAMES,
                outputs=[GraphEdge(next_node=LLM_NODE, name="verdict_embeds")],
            ),
            GraphNode(
                name=LLM_NODE,
                input_names=["text_inputs", "verdict_embeds"],
                outputs=[emit_probs],
            ),
        ])
        encode_table = GraphNode(
            name=ENCODER_NODE,
            input_names=_ENCODER_INPUT_NAMES,
            outputs=[
                GraphEdge(
                    next_node=EMIT_TO_CLIENT,
                    name="verdict_embeds",
                    output_modality="tensor",
                    persist=True,
                )
            ],
        )
        prefill_prefix = GraphNode(
            name=LLM_NODE,
            input_names=["text_inputs"],
            outputs=[emit_probs],
        )
        walks: dict[str, GraphSection] = {
            PREDICT_ENCODED: predict_encoded,
            PREFILL_PREFIX: prefill_prefix,
        }
        if self.enable_encoder:
            walks[PREDICT] = predict
            walks[ENCODE_TABLE] = encode_table
        return walks

    def walk_plan(
        self,
        partition_name: str,
        input_modalities: list[str],
        output_modalities: list[str],
        input_signals: dict[str, list[TensorPointerInfo]],
        model_kwargs: dict,
    ) -> list[WalkStep]:
        del partition_name, input_modalities, output_modalities
        mk = model_kwargs or {}
        mode = mk.get("mode")
        if mode == PREFILL_PREFIX:
            return [WalkStep(PREFILL_PREFIX)]
        if mode == ENCODE_TABLE:
            return [
                WalkStep(
                    ENCODE_TABLE,
                    step_metadata={
                        "table_schema": mk["table_schema"],
                        "context_key": mk["context_key"],
                        "seed": int(mk.get("seed", 0)),
                    },
                )
            ]
        if "x_ctx_num" in input_signals:
            return [
                WalkStep(
                    PREDICT,
                    step_metadata={
                        "table_schema": mk["table_schema"],
                        "context_key": mk["context_key"],
                        "seed": int(mk.get("seed", 0)),
                    },
                )
            ]
        return [WalkStep(PREDICT_ENCODED)]

    # ------------------------------------------------------------------
    # Prompt encoding & intake
    # ------------------------------------------------------------------

    def encode_prefix_ids(self, summary: dict[str, Any]) -> list[int]:
        user_start_ids, _ = self._chat_parts
        prefix_ids = PROMPT_PREFIX_TEMPLATE.encode_ids(
            self._tokenize,
            text_values=summary,
            soft_ids={
                "table": self.config.table_token_ids,
                "col": self.config.column_token_ids,
            },
        )
        return user_start_ids + prefix_ids

    def encode_suffix_ids(
        self,
        summary: dict[str, Any],
        row_text: str,
        query_description: str | None = None,
    ) -> list[int]:
        _, reply_start = self._chat_parts
        suffix_ids = PROMPT_SUFFIX_TEMPLATE.encode_ids(
            self._tokenize,
            text_values=summary | {"row": row_text, "query_description": query_description},
            soft_ids={"verdict": [self.config.verdict_pad_id] * self.config.num_views},
        )
        reply_ids = self._tokenize(f"{reply_start}{summary['target']}=")
        return suffix_ids + reply_ids

    def encode_query_ids(
        self,
        summary: dict[str, Any],
        row_text: str,
        query_description: str | None = None,
    ) -> list[int]:
        return self.encode_prefix_ids(summary) + self.encode_suffix_ids(summary, row_text, query_description)

    @staticmethod
    def _normalize_query_descriptions(raw: Any, num_rows: int) -> list[str | None]:
        if raw is None or isinstance(raw, str):
            return [raw] * num_rows
        if isinstance(raw, list | tuple):
            if len(raw) != num_rows:
                raise ValueError(
                    f"query_description list length ({len(raw)}) must match number of query rows ({num_rows})"
                )
            return [None if item is None else str(item) for item in raw]
        raise ValueError(f"query_description must be a string, list of strings, or None (got {type(raw).__name__})")

    def _validate_options(self, kwargs: dict[str, Any]) -> tuple[list[str] | None, int]:
        classes = list(kwargs["classes"]) if kwargs.get("classes") is not None else None
        raw_num_options = kwargs.get("num_options")
        if classes is None and raw_num_options is None:
            raise ValueError("predict_encoded requires num_options or classes in model_kwargs")
        if classes is not None and not (1 <= len(classes) <= self.config.max_classes):
            raise ValueError(f"classes must have 1..{self.config.max_classes} entries, got {len(classes)}")
        num_options = int(raw_num_options) if raw_num_options is not None else len(classes)  # type: ignore[arg-type]
        if not (1 <= num_options <= self.config.max_classes):
            raise ValueError(f"num_options must be in [1, {self.config.max_classes}], got {num_options}")
        if classes is not None and len(classes) != num_options:
            raise ValueError(f"num_options ({num_options}) must equal len(classes) ({len(classes)})")
        return classes, num_options

    def _validate_input_ids(self, ids: torch.Tensor) -> None:
        if ids.numel() == 0:
            raise ValueError("input_ids must be non-empty")
        lo = int(ids.min().item())
        hi = int(ids.max().item())
        if lo < 0 or hi >= self.config.total_embed_rows:
            raise ValueError(
                f"input_ids out of range [0, {self.config.total_embed_rows - 1}]: "
                f"got min={lo}, max={hi}"
            )

    def _decode_verdicts(self, kwargs: dict[str, Any], *, num_rows: int | None = None) -> torch.Tensor:
        rows = 1 if num_rows is None else num_rows
        expected_shape = (
            (self.config.num_views, self.config.hidden_size)
            if num_rows is None
            else (rows, self.config.num_views, self.config.hidden_size)
        )
        expected_elems = rows * self.config.num_views * self.config.hidden_size
        if "verdict_embeds_b64" in kwargs and kwargs["verdict_embeds_b64"] is not None:
            try:
                raw = base64.b64decode(kwargs["verdict_embeds_b64"], validate=True)
            except (binascii.Error, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid verdict_embeds_b64 encoding: {exc}") from exc
            if len(raw) == expected_elems * 4:
                t = torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy()).view(
                    *expected_shape,
                ).to(torch.bfloat16)
            elif len(raw) == expected_elems * 2:
                t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).view(*expected_shape)
            else:
                raise ValueError(
                    f"verdict_embeds_b64 byte length {len(raw)} does not match "
                    f"{list(expected_shape)} in bf16 or fp32"
                )
            return t
        if "verdict_embeds" in kwargs and kwargs["verdict_embeds"] is not None:
            t = torch.as_tensor(kwargs["verdict_embeds"], dtype=torch.bfloat16)
            if t.numel() != expected_elems:
                raise ValueError(
                    f"verdict_embeds has {t.numel()} elements, expected {expected_elems} "
                    f"({list(expected_shape)})"
                )
            return t.reshape(*expected_shape)
        raise ValueError("predict_encoded requires verdict_embeds or verdict_embeds_b64 in model_kwargs")

    # ------------------------------------------------------------------
    # Server-level whole-table fan-out (prefill_prefix + Q rows of predict)
    # ------------------------------------------------------------------

    @staticmethod
    def _is_multi_row_x_query(x_query: Any) -> bool:
        if isinstance(x_query, dict):
            return any(isinstance(v, list | tuple) and len(v) > 1 for v in x_query.values())
        return isinstance(x_query, list | tuple) and len(x_query) > 1

    @staticmethod
    def _is_batched_input_ids(raw_ids: Any) -> bool:
        return (
            isinstance(raw_ids, list | tuple)
            and len(raw_ids) > 0
            and isinstance(raw_ids[0], list | tuple)
        )

    def needs_request_fanout(self, model_kwargs: dict[str, Any]) -> bool:
        if model_kwargs.get("mode") in (PREFILL_PREFIX, ENCODE_TABLE):
            return False
        if model_kwargs.get("x_context") is not None:
            return self._is_multi_row_x_query(model_kwargs.get("x_query"))
        return (
            model_kwargs.get("row_texts") is not None
            or self._is_batched_input_ids(model_kwargs.get("input_ids"))
        )

    def _check_table_row_limit(self, num_rows: int) -> None:
        if num_rows > self.max_table_rows:
            raise ValueError(
                f"Whole-table request has {num_rows} query rows, exceeding max_table_rows={self.max_table_rows}"
            )

    def _empty_state_layout(self) -> dict[str, Any]:
        """Zero-span KV layout for encoder-only ``encode_table`` requests (reserves 0 KV/Mamba slots)."""
        return state_layouts({KV_CACHE: {"main": LabelLayout()}}).state_layout

    def plan_request_fanout(
        self,
        prompt: str | None,
        input_modalities: list[str],
        output_modalities: list[str],
        model_kwargs: dict[str, Any],
    ) -> RequestFanout | None:
        del input_modalities
        if not self.needs_request_fanout(model_kwargs):
            return None
        if output_modalities != ["text"]:
            raise ValueError(f"Unsupported output modalities for TLP: {output_modalities!r}")

        shared_knobs: dict[str, Any] = {}
        if "seed" in model_kwargs and model_kwargs["seed"] is not None:
            shared_knobs["seed"] = model_kwargs["seed"]
        if "prefix_cache" in model_kwargs and model_kwargs["prefix_cache"] is not None:
            shared_knobs["prefix_cache"] = model_kwargs["prefix_cache"]
        use_prefix_cache = shared_knobs.get("prefix_cache") is not False

        # Raw-table whole-table request:
        #   Stage 1 (parallel warmup): `prefill_prefix` on LLM + `encode_table` on tabular_encoder
        #     (one KumoTabular call + one shm copy of x_context, overlapping encoder & prefix on 2 GPUs).
        #   Stage 2 (fan-out): Q lightweight `predict_encoded` rows on LLM (full prefix cache,
        #     ChunkingPolicy with serving max_batch_tokens, torch.compile, and interleaving).
        if model_kwargs.get("x_context") is not None:
            if not self.enable_encoder:
                raise ValueError(
                    "Raw table predict walk requires enable_encoder=True "
                    "(serve configs/tlp.yaml or configs/tlp_disagg.yaml)"
                )
            missing_req = [k for k in ("y_context", "x_query", "target") if model_kwargs.get(k) is None]
            if missing_req:
                raise ValueError(f"predict walk missing required model_kwargs: {missing_req}")
            description = model_kwargs.get("description")
            if description is None and prompt and prompt.strip():
                description = prompt.strip()
            prepared = prepare_table_request(
                model_kwargs["x_context"],
                model_kwargs["y_context"],
                model_kwargs["x_query"],
                target=model_kwargs["target"],
                stypes=model_kwargs.get("stypes"),
                max_classes=self.config.max_classes,
                description=description,
                column_descriptions=model_kwargs.get("column_descriptions"),
                class_descriptions=model_kwargs.get("class_descriptions"),
            )
            num_rows = len(prepared.row_texts)
            if num_rows == 1:
                return None
            self._check_table_row_limit(num_rows)
            q_descs = self._normalize_query_descriptions(model_kwargs.get("query_description"), num_rows)
            prefix_ids = self.encode_prefix_ids(prepared.summary)
            row_id_tensors: list[torch.Tensor] = []
            for rt, qd in zip(prepared.row_texts, q_descs, strict=True):
                row_ids = torch.tensor(
                    prefix_ids + self.encode_suffix_ids(prepared.summary, rt, qd), dtype=torch.long,
                )
                self._validate_input_ids(row_ids)
                row_id_tensors.append(row_ids)

            warmup: list[dict[str, Any]] = []
            if use_prefix_cache and prefix_ids:
                warmup.append({
                    "text": "",
                    "input_modalities": ["text"],
                    "output_modalities": ["text"],
                    "model_kwargs": {"mode": PREFILL_PREFIX, "input_ids": prefix_ids, **shared_knobs},
                })
            encode_idx = len(warmup)
            encode_mk: dict[str, Any] = {"mode": ENCODE_TABLE, "_prepared_table": prepared}
            if "seed" in shared_knobs:
                encode_mk["seed"] = shared_knobs["seed"]
            warmup.append({
                "text": "",
                "input_modalities": ["text"],
                "output_modalities": ["tensor"],
                "model_kwargs": encode_mk,
            })

            n_views = self.config.num_views
            hidden_size = self.config.hidden_size
            classes = prepared.classes

            def _build_encoded_items(warmup_replies: list[bytes]) -> list[dict[str, Any]]:
                raw_verdicts = warmup_replies[encode_idx]
                verdicts = torch.frombuffer(bytearray(raw_verdicts), dtype=torch.bfloat16).view(
                    num_rows, n_views, hidden_size,
                )
                return [
                    {
                        "text": "",
                        "input_modalities": ["text"],
                        "output_modalities": ["text"],
                        "model_kwargs": {
                            "input_ids": row_id_tensors[i],
                            "verdict_embeds": verdicts[i],
                            "num_options": len(classes),
                            "classes": classes,
                            **shared_knobs,
                        },
                    }
                    for i in range(num_rows)
                ]

            return RequestFanout(
                warmup=warmup,
                items=[],
                build_items=_build_encoded_items,
                gather=lambda replies, _cls=classes: _gather_row_replies(replies, _cls),
            )

        # Pre-encoded whole-table request: row_texts or batched input_ids -> prefill_prefix + Q predict_encoded rows.
        raw_ids = model_kwargs.get("input_ids")
        if self._is_batched_input_ids(raw_ids):
            row_tensors = [torch.as_tensor(r, dtype=torch.long).reshape(-1) for r in raw_ids]
            num_rows = len(row_tensors)
            self._check_table_row_limit(num_rows)
            pfx_end = self._prefix_boundary(row_tensors[0])
            prefix_t = row_tensors[0][:pfx_end].contiguous()
            for idx, row_t in enumerate(row_tensors):
                self._validate_input_ids(row_t)
                if int(row_t.numel()) < pfx_end or not torch.equal(row_t[:pfx_end], prefix_t):
                    raise ValueError(f"Row {idx} input_ids do not share row 0's table prefix")
            prefix_ids = prefix_t.tolist()
        elif model_kwargs.get("table_summary") is not None:
            row_texts = model_kwargs.get("row_texts")
            if not isinstance(row_texts, list | tuple) or len(row_texts) == 0:
                raise ValueError("row_texts must be a non-empty list of strings")
            num_rows = len(row_texts)
            self._check_table_row_limit(num_rows)
            q_descs = self._normalize_query_descriptions(model_kwargs.get("query_description"), num_rows)
            summary = model_kwargs["table_summary"]
            prefix_ids = self.encode_prefix_ids(summary)
            row_tensors = []
            for rt, qd in zip(row_texts, q_descs, strict=True):
                row_t = torch.tensor(
                    prefix_ids + self.encode_suffix_ids(summary, str(rt), qd), dtype=torch.long,
                )
                self._validate_input_ids(row_t)
                row_tensors.append(row_t)
        else:
            raise ValueError(
                "Whole-table predict_encoded requires input_ids (list of rows) or (table_summary, row_texts)"
            )

        verdicts = self._decode_verdicts(model_kwargs, num_rows=num_rows)
        for idx, row_t in enumerate(row_tensors):
            pad_count = int((row_t == self.config.verdict_pad_id).sum().item())
            if pad_count != self.config.num_views:
                raise ValueError(
                    f"Row {idx} input_ids contains {pad_count} verdict_pad_id tokens, "
                    f"expected {self.config.num_views}"
                )
        classes, num_options = self._validate_options(model_kwargs)

        items = []
        for idx, row_t in enumerate(row_tensors):
            item_mk: dict[str, Any] = {
                "input_ids": row_t,
                "verdict_embeds": verdicts[idx],
                "num_options": num_options,
                **shared_knobs,
            }
            if classes is not None:
                item_mk["classes"] = classes
            items.append({
                "text": "",
                "input_modalities": ["text"],
                "output_modalities": ["text"],
                "model_kwargs": item_mk,
            })
        warmup = (
            [
                {
                    "text": "",
                    "input_modalities": ["text"],
                    "output_modalities": ["text"],
                    "model_kwargs": {"mode": PREFILL_PREFIX, "input_ids": prefix_ids, **shared_knobs},
                }
            ]
            if use_prefix_cache and num_rows > 1 and prefix_ids
            else []
        )
        return RequestFanout(
            warmup=warmup,
            items=items,
            gather=lambda replies, _cls=classes: _gather_row_replies(replies, _cls),
        )

    def _prefix_boundary(self, ids: torch.Tensor) -> int:
        """Index right after the shared table/column prefix (last ``<$col$>`` virtual token),
        bounded by ``verdict_pad_id`` so only table-shared tokens are keyed in the prefix cache."""
        pad_positions = (ids == self.config.verdict_pad_id).nonzero(as_tuple=False).view(-1)
        limit = int(pad_positions[0].item()) if pad_positions.numel() > 0 else int(ids.numel())
        col_end_id = self.config.column_token_ids[-1]
        col_positions = (ids[:limit] == col_end_id).nonzero(as_tuple=False).view(-1)
        if col_positions.numel() > 0:
            return int(col_positions[-1].item()) + 1
        return limit

    def _split_text_inputs(self, ids: torch.Tensor) -> list[torch.Tensor]:
        """Split ``ids`` at the shared-prefix boundary so entry 0 matches the keyed prefix Span length."""
        pfx_end = self._prefix_boundary(ids)
        if pfx_end <= 0 or pfx_end >= int(ids.numel()):
            return [ids]
        return [ids[:pfx_end].contiguous(), ids[pfx_end:].contiguous()]

    def _kv_layout_for(self, ids: torch.Tensor, walk: str) -> dict[str, dict[str, LabelLayout]]:
        length = int(ids.numel())
        has_pad = bool((ids == self.config.verdict_pad_id).any().item())
        if walk == PREFILL_PREFIX:
            if has_pad:
                raise ValueError("prefill_prefix input_ids must not contain verdict_pad_id")
            return {
                KV_CACHE: {
                    "main": LabelLayout(
                        spans=(Span("ids", walk, length, length, "text_inputs"),),
                        growth=(),
                        keyed_spans=1 if length > 0 else 0,
                    ),
                },
            }
        # Only the shared table/column prefix (up to the last `<$col$>` virtual token, strictly
        # before any `verdict_pad_id`) is keyed for cross-request KV + Mamba-2 prefix caching.
        # Unique per-row suffix tokens + verdict + reply live in an unkeyed span so query rows
        # never collide in the prefix cache or split Mamba-2 snapshots, keeping batched suffix
        # prefill on the fused `mamba2_scan_batched` fast path.
        pfx_end = self._prefix_boundary(ids)
        if pfx_end <= 0:
            # E.g. verdict_pad_id at index 0: never key a span containing verdict pads.
            return {
                KV_CACHE: {
                    "main": LabelLayout(
                        spans=(Span("rows" if has_pad else "ids", walk, length, length, "text_inputs"),),
                        growth=(),
                        keyed_spans=0,
                    ),
                },
            }
        if pfx_end >= length:
            return {
                KV_CACHE: {
                    "main": LabelLayout(
                        spans=(Span("ids", walk, length, length, "text_inputs"),),
                        growth=(),
                        keyed_spans=0 if has_pad else 1,
                    ),
                },
            }
        return {
            KV_CACHE: {
                "main": LabelLayout(
                    spans=(
                        Span("ids", walk, pfx_end, pfx_end, "text_inputs"),
                        Span("rows", walk, length - pfx_end, length - pfx_end, "text_inputs", opens_step=False),
                    ),
                    growth=(),
                    keyed_spans=1,
                ),
            },
        }

    def process_prompt(
        self,
        prompt: str | None,
        input_modalities: list[str],
        output_modalities: list[str],
        tensors: NameToTensorList | None = None,
        prompt_parts: list | None = None,
        **kwargs: Any,
    ) -> ProcessPromptOutput:
        del input_modalities, output_modalities, tensors, prompt_parts
        mode = kwargs.get("mode")

        # Mode 1: explicit prefix warm walk.
        if mode == PREFILL_PREFIX:
            if "input_ids" in kwargs and kwargs["input_ids"] is not None:
                pfx_ids = torch.as_tensor(kwargs["input_ids"], dtype=torch.long).reshape(-1)
            elif "table_summary" in kwargs and kwargs["table_summary"] is not None:
                pfx_ids = torch.tensor(self.encode_prefix_ids(kwargs["table_summary"]), dtype=torch.long)
            else:
                raise ValueError("prefill_prefix requires input_ids or table_summary in model_kwargs")
            self._validate_input_ids(pfx_ids)
            layouts = state_layouts(self._kv_layout_for(pfx_ids, PREFILL_PREFIX))
            metadata: dict[str, Any] = {
                "state_layout": {**layouts.state_layout, MAMBA_STATE: {"main": Layout()}},
                "mode": PREFILL_PREFIX,
            }
            if layouts.keyed_spans:
                metadata["keyed_spans"] = layouts.keyed_spans
            return ProcessPromptOutput({"text_inputs": [pfx_ids.contiguous()]}, metadata)

        # Mode 1b: encoder-only `encode_table` walk (one KumoTabular pass for Q query rows).
        if mode == ENCODE_TABLE:
            if not self.enable_encoder:
                raise ValueError(
                    "encode_table walk requires enable_encoder=True "
                    "(serve configs/tlp.yaml or configs/tlp_disagg.yaml)"
                )
            prepared_obj = kwargs.get("_prepared_table")
            if isinstance(prepared_obj, PreparedTable):
                prepared = prepared_obj
            else:
                missing_req = [k for k in ("x_context", "y_context", "x_query", "target") if kwargs.get(k) is None]
                if missing_req:
                    raise ValueError(f"encode_table walk missing required model_kwargs: {missing_req}")
                prepared = prepare_table_request(
                    kwargs["x_context"],
                    kwargs["y_context"],
                    kwargs["x_query"],
                    target=kwargs["target"],
                    stypes=kwargs.get("stypes"),
                    max_classes=self.config.max_classes,
                )
                self._check_table_row_limit(len(prepared.row_texts))
            metadata = {
                "state_layout": self._empty_state_layout(),
                "mode": ENCODE_TABLE,
                "table_schema": prepared.schema,
                "context_key": prepared.context_key,
            }
            return ProcessPromptOutput(
                {
                    "x_ctx_num": [prepared.x_ctx_num],
                    "x_ctx_cat": [prepared.x_ctx_cat],
                    "y_ctx_cat": [prepared.y_ctx_cat],
                    "x_qry_num": [prepared.x_qry_num],
                    "x_qry_cat": [prepared.x_qry_cat],
                },
                metadata,
            )

        # Mode 2: end-to-end two-node `predict` walk (raw table -> tabular_encoder -> LLM).
        if "x_context" in kwargs and kwargs["x_context"] is not None:
            if not self.enable_encoder:
                raise ValueError(
                    "Raw table predict walk requires enable_encoder=True "
                    "(serve configs/tlp.yaml or configs/tlp_disagg.yaml)"
                )
            missing_req = [k for k in ("y_context", "x_query", "target") if kwargs.get(k) is None]
            if missing_req:
                raise ValueError(f"predict walk missing required model_kwargs: {missing_req}")
            description = kwargs.get("description")
            if description is None and prompt and prompt.strip():
                description = prompt.strip()
            prepared = prepare_table_request(
                kwargs["x_context"],
                kwargs["y_context"],
                kwargs["x_query"],
                target=kwargs["target"],
                stypes=kwargs.get("stypes"),
                max_classes=self.config.max_classes,
                description=description,
                column_descriptions=kwargs.get("column_descriptions"),
                class_descriptions=kwargs.get("class_descriptions"),
            )
            if len(prepared.row_texts) != 1:
                raise ValueError(
                    f"Single-request predict expects 1 query row (got {len(prepared.row_texts)}); "
                    "multi-row tables are expanded via plan_request_fanout on the server."
                )
            q_descs = self._normalize_query_descriptions(kwargs.get("query_description"), 1)
            ids = torch.tensor(
                self.encode_query_ids(prepared.summary, prepared.row_texts[0], q_descs[0]),
                dtype=torch.long,
            )
            self._validate_input_ids(ids)
            layouts = state_layouts(self._kv_layout_for(ids, PREDICT))
            metadata = {
                "state_layout": {**layouts.state_layout, MAMBA_STATE: {"main": Layout()}},
                "num_options": len(prepared.classes),
                "classes": prepared.classes,
                "table_schema": prepared.schema,
                "context_key": prepared.context_key,
            }
            if layouts.keyed_spans:
                metadata["keyed_spans"] = layouts.keyed_spans
            return ProcessPromptOutput(
                {
                    "text_inputs": self._split_text_inputs(ids),
                    "x_ctx_num": [prepared.x_ctx_num],
                    "x_ctx_cat": [prepared.x_ctx_cat],
                    "y_ctx_cat": [prepared.y_ctx_cat],
                    "x_qry_num": [prepared.x_qry_num],
                    "x_qry_cat": [prepared.x_qry_cat],
                },
                metadata,
            )

        # Mode 3: `predict_encoded` walk (pre-encoded verdict_embeds -> LLM).
        verdicts = self._decode_verdicts(kwargs)
        if "input_ids" in kwargs and kwargs["input_ids"] is not None:
            ids = torch.as_tensor(kwargs["input_ids"], dtype=torch.long).reshape(-1)
        elif "table_summary" in kwargs and kwargs["table_summary"] is not None:
            if kwargs.get("row_text") is None:
                raise ValueError("predict_encoded with table_summary also requires row_text")
            ids = torch.tensor(
                self.encode_query_ids(
                    kwargs["table_summary"],
                    kwargs["row_text"],
                    kwargs.get("query_description"),
                ),
                dtype=torch.long,
            )
        else:
            raise ValueError("predict_encoded requires input_ids or (table_summary, row_text)")
        self._validate_input_ids(ids)
        pad_count = int((ids == self.config.verdict_pad_id).sum().item())
        if pad_count != verdicts.shape[0]:
            raise ValueError(
                f"input_ids contains {pad_count} verdict_pad_id tokens, "
                f"but verdict_embeds has {verdicts.shape[0]} rows"
            )

        classes, num_options = self._validate_options(kwargs)
        layouts = state_layouts(self._kv_layout_for(ids, PREDICT_ENCODED))
        metadata = {
            "state_layout": {**layouts.state_layout, MAMBA_STATE: {"main": Layout()}},
            "num_options": num_options,
        }
        if classes is not None:
            metadata["classes"] = classes
        if layouts.keyed_spans:
            metadata["keyed_spans"] = layouts.keyed_spans
        return ProcessPromptOutput(
            {"text_inputs": self._split_text_inputs(ids), "verdict_embeds": [verdicts]},
            metadata,
        )

    def postprocess(
        self,
        output: torch.Tensor,
        modality: str,
        request_kwargs: dict | None = None,
    ) -> bytes:
        if modality == "tensor":
            return output.detach().to(torch.bfloat16).contiguous().view(torch.uint8).cpu().numpy().tobytes()
        if modality != "text":
            raise ValueError(f"Unsupported output modality for TLP: {modality!r}")
        rk = request_kwargs or {}
        if rk.get("mode") == PREFILL_PREFIX:
            return b'{"prefilled": true}'
        raw_logits = output.detach().to(torch.float32).reshape(-1)
        classes = rk.get("classes")
        n_opt = int(rk.get("num_options", len(classes) if classes is not None else raw_logits.numel()))
        sliced = raw_logits[:n_opt]
        log_probs = torch.log_softmax(sliced, dim=-1).cpu().tolist()
        probs = torch.softmax(sliced, dim=-1).cpu().tolist()
        payload: dict[str, Any] = {"logprobs": log_probs, "probs": probs}
        if classes is not None:
            payload["classes"] = list(classes)
        return json.dumps(payload).encode("utf-8")

    # ------------------------------------------------------------------
    # Precision, sharding & submodules
    # ------------------------------------------------------------------

    def get_node_precision(self, node_name: str) -> NodePrecision:
        if node_name == ENCODER_NODE:
            return NodePrecision(None)
        return NodePrecision(torch.bfloat16)

    def get_default_sharding_config(self) -> ShardingConfig:
        return ShardingConfig(groups=[], tp_enabled_nodes=set(), shard_dim={})

    def get_submodule(
        self,
        node_name: str,
        device: str = "cpu",
        tp_group=None,
        precision: NodePrecision = NodePrecision(torch.bfloat16),
    ) -> NodeSubmodule | None:
        del tp_group
        if node_name not in self._submodule_cache:
            self._submodule_cache[node_name] = self._create_submodule(node_name, device, precision)
        return self._submodule_cache[node_name]

    def _create_submodule(
        self,
        node_name: str,
        device: str,
        precision: NodePrecision,
    ) -> NodeSubmodule | None:
        weights_dir = Path(self._resolve_weights())
        if node_name == ENCODER_NODE:
            tab_path = weights_dir / "tabular.safetensors"
            if not tab_path.is_file():
                logger.info("TLP: no tabular.safetensors in %s, dummy mode", weights_dir)
                return None
            with torch.device("meta"):
                encoder = TLPTabularEncoder(
                    out_channels=self.config.hidden_size,
                    num_views=self.config.num_views,
                    encoder_size=self.config.encoder_size,
                )
            encoder = materialize(encoder, precision, device, at="encoder")
            load_weights(encoder, tab_path, device=device)
            encoder.requires_grad_(False).eval()
            return TLPEncoderSubmodule(encoder, self.config)

        if node_name == LLM_NODE:
            if not (weights_dir / "lm" / "model.safetensors").is_file():
                logger.info("TLP: no lm/model.safetensors in %s, dummy mode", weights_dir)
                return None
            with torch.device("meta"):
                lm = TLPNemotronHLM(self.config)
            lm = materialize(lm, precision, device, at="model")
            lm.load_from_dir(weights_dir, device=device)
            lm.requires_grad_(False).eval()
            return TLPLMSubmodule(
                lm,
                self.config,
                option_ids=self._option_ids,
                max_batch_size=self.max_batch_size,
                enable_encoder=self.enable_encoder,
                prefill_graphs=self.prefill_graphs,
                prefill_capture_batch_sizes=self.prefill_capture_batch_sizes,
            )

        return None
