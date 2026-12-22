"""Graph node submodules for TLP (``tabular_encoder`` and ``LLM``) in M*."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import torch

from mstar.communication.tensors import NameToTensorList
from mstar.conductor.request_info import CurrentForwardPassInfo
from mstar.engine.accelerator_graph_config import (
    AcceleratorGraphConfig,
    PackedAcceleratorGraphConfig,
)
from mstar.engine.state import ArrayStep, Segment, SubmoduleStep, at_last_token
from mstar.model.submodule_base import (
    ARNodeInputs,
    ARNodeSubmodule,
    BatchedModelOutput,
    InputSeqLenInfo,
    ModelInputsFromEngine,
    NodeInputs,
    NodeSubmodule,
)
from mstar.model.tlp.components.nemotron_h import TLPNemotronHLM
from mstar.model.tlp.components.tabular_encoder import TLPTabularEncoder
from mstar.model.tlp.config import (
    ENCODE_TABLE,
    KV_CACHE,
    MAMBA_STATE,
    PREDICT,
    PREDICT_ENCODED,
    PREFILL_PREFIX,
    TLPConfig,
)
from mstar.utils.h2d import to_device_nonblocking

_TABLE_TENSOR_INPUTS = (
    "x_ctx_num",
    "x_ctx_cat",
    "y_ctx_cat",
    "x_qry_num",
    "x_qry_cat",
)


class TLPEncoderSubmodule(NodeSubmodule):
    """Stateless ``tabular_encoder`` node: runs ``KumoTabular + TLPProjector``
    over plain numerical/categorical table tensors and emits ``verdict_embeds``
    (``[num_views, H]``) across the M* graph edge to ``LLM``."""

    disable_torch_compile = True
    DEFAULT_MAX_BATCH_SIZE = 64

    def __init__(self, encoder: TLPTabularEncoder, config: TLPConfig) -> None:
        super().__init__()
        self.encoder = encoder
        self.config = config

    def max_batch_size(self, graph_walk: str) -> int:
        if graph_walk == ENCODE_TABLE:
            return 1
        return self.DEFAULT_MAX_BATCH_SIZE

    def can_batch(self, batch, model_inputs: list[NodeInputs]) -> bool:
        return bool(model_inputs) and batch.graph_walk == PREDICT

    def prepare_inputs(
        self,
        graph_walk: str,
        fwd_info: CurrentForwardPassInfo,
        inputs: NameToTensorList,
        **kwargs: Any,
    ) -> NodeInputs:
        del graph_walk, kwargs
        meta = fwd_info.step_metadata
        return NodeInputs(
            tensor_inputs={name: inputs[name][0] for name in _TABLE_TENSOR_INPUTS},
            kwargs={
                "table_schema": meta["table_schema"],
                "context_key": meta.get("context_key", ""),
                "seed": int(meta.get("seed", 0)),
            },
        )

    def preprocess(
        self,
        graph_walk: str,
        engine_inputs: ModelInputsFromEngine,
        inputs: list[NodeInputs],
    ) -> dict[str, Any]:
        del graph_walk, engine_inputs
        return {"rows": inputs}

    def forward_batched(
        self,
        graph_walk: str,
        engine_inputs: ModelInputsFromEngine,
        rows: list[NodeInputs],
        **tensors: Any,
    ) -> BatchedModelOutput:
        """Encode rows sharing the same context table, query categories, and seed in one KumoTabular call."""
        del graph_walk, engine_inputs, tensors
        groups: dict[tuple[str, int, str], list[int]] = {}
        for idx, inp in enumerate(rows):
            schema = inp.kwargs["table_schema"]
            extra_qry_cats = schema.get("x_qry_categories")
            qry_cats = "" if extra_qry_cats is None else json.dumps(extra_qry_cats, sort_keys=True)
            ctx_key = str(inp.kwargs.get("context_key", "")) or f"__unkeyed_{idx}"
            key = (ctx_key, int(inp.kwargs.get("seed", 0)), qry_cats)
            groups.setdefault(key, []).append(idx)

        out: torch.Tensor | None = None
        for indices in groups.values():
            first = rows[indices[0]]
            ti = first.tensor_inputs
            x_qry_num = (
                ti["x_qry_num"]
                if len(indices) == 1
                else torch.cat([rows[i].tensor_inputs["x_qry_num"] for i in indices], dim=0)
            )
            x_qry_cat = (
                ti["x_qry_cat"]
                if len(indices) == 1
                else torch.cat([rows[i].tensor_inputs["x_qry_cat"] for i in indices], dim=0)
            )
            verdicts = self.encoder.encode_tensors(
                ti["x_ctx_num"],
                ti["x_ctx_cat"],
                ti["y_ctx_cat"],
                x_qry_num,
                x_qry_cat,
                first.kwargs["table_schema"],
                seed=int(first.kwargs.get("seed", 0)),
            ).to(torch.bfloat16)  # [G, V, H]
            if out is None:
                out = verdicts.new_empty((len(rows), *verdicts.shape[1:]))
            for pos, row_idx in enumerate(indices):
                out[row_idx] = verdicts[pos]

        assert out is not None
        return BatchedModelOutput(row_outputs={"verdict_embeds": out})

    def forward(
        self,
        graph_walk: str,
        engine_inputs: ModelInputsFromEngine,
        rows: list[NodeInputs],
        **tensors: Any,
    ) -> NameToTensorList:
        if graph_walk == ENCODE_TABLE:
            first = rows[0]
            ti = first.tensor_inputs
            verdicts = self.encoder.encode_tensors(
                ti["x_ctx_num"],
                ti["x_ctx_cat"],
                ti["y_ctx_cat"],
                ti["x_qry_num"],
                ti["x_qry_cat"],
                first.kwargs["table_schema"],
                seed=int(first.kwargs.get("seed", 0)),
            ).to(torch.bfloat16)  # [Q, V, H]
            return {"verdict_embeds": [verdicts]}
        out = self.forward_batched(graph_walk, engine_inputs, rows=rows, **tensors)
        assert out.row_outputs is not None
        return {"verdict_embeds": [out.row_outputs["verdict_embeds"][0]]}


class TLPLMSubmodule(ARNodeSubmodule):
    """Stateful ``LLM`` node for TLP: runs ``TLPNemotronHLM`` with paged KV cache
    (4 NoPE attention layers) + Mamba-2 recurrent state pool (21 Mamba-2 layers)
    with full cross-request prefix caching via baked static soft-prompt token IDs."""

    # Tell M* Engine our `split_inputs` cleanly cuts `verdict_embeds` alongside `input_ids`,
    # unlocking cross-request prefix caching on the table/schema prefix before the verdict.
    cuts_tensor_inputs = True

    DEFAULT_MAX_BATCH_SIZE = 128
    DEFAULT_MAX_BATCH_TOKENS = 32768
    PREFILL_CAPTURE_BATCH_SIZES: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
    # Fine-grained token buckets up to 12288 tokens so launch-bound steps replay with low
    # padding overhead, while larger compute-bound batches run eagerly with zero padding.
    PREFILL_TOKEN_BUCKETS: dict[int, list[int]] = {
        1: [256, 512, 768, 1024, 1536, 2048, 3072, 4096],
        2: [512, 1024, 1536, 2048, 3072, 4096],
        4: [1024, 1536, 2048, 3072, 4096, 6144],
        8: [2048, 3072, 4096, 6144, 8192],
        16: [4096, 6144, 8192, 12288],
        32: [8192, 10240, 12288],
    }

    def __init__(
        self,
        model: TLPNemotronHLM,
        config: TLPConfig,
        option_ids: list[int],
        *,
        max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
        enable_encoder: bool = True,
        prefill_graphs: bool = True,
        prefill_capture_batch_sizes: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.config = config
        self._max_batch_size = int(max_batch_size)
        self._enable_encoder = bool(enable_encoder)
        self.prefill_graphs = bool(prefill_graphs)
        self.prefill_capture_batch_sizes = (
            list(prefill_capture_batch_sizes)
            if prefill_capture_batch_sizes is not None
            else list(self.PREFILL_CAPTURE_BATCH_SIZES)
        )
        self._option_ids_list = list(option_ids)
        self._option_ids: torch.Tensor = torch.tensor(
            self._option_ids_list, dtype=torch.long, device=model.embed_tokens.weight.device,
        )
        self.kv = None
        self.mamba = None

    def get_accelerator_graph_configs(
        self, device: torch.device, tp_world_size: int = 1,
    ) -> list[AcceleratorGraphConfig]:
        """Capture packed prefill CUDA graphs shared by all LLM walks (``predict_encoded``,
        ``predict``, and ``prefill_prefix``). ``preprocess`` splices per-row verdicts into a
        single ``inputs_embeds`` tensor so every walk replays the same fixed-shape graphs."""
        del tp_world_size
        if not self.prefill_graphs:
            return []
        batch_sizes = [b for b in self.prefill_capture_batch_sizes if b <= self._max_batch_size]
        if not batch_sizes:
            return []
        replay_walks = (
            [PREDICT_ENCODED, PREDICT, PREFILL_PREFIX]
            if self._enable_encoder
            else [PREDICT_ENCODED, PREFILL_PREFIX]
        )
        return [
            PackedAcceleratorGraphConfig(
                capture_graph_walk=PREDICT_ENCODED,
                replay_graph_walks=replay_walks,
                capture_token_lengths=self.PREFILL_TOKEN_BUCKETS,
                make_node_input=lambda n: ARNodeInputs(
                    input_ids=torch.zeros(n, dtype=torch.long, device=device),
                    input_seq_len=n,
                ),
                capture_batch_sizes=batch_sizes,
                compile=True,
                caps_eager_batch_size=False,
                input_seq_dims={"inputs_embeds": 0},
            )
        ]

    def bind_state(self, handles: Mapping[str, Any]) -> None:
        self.kv = handles[KV_CACHE]
        self.mamba = handles[MAMBA_STATE]

    def _get_option_ids(self, device: torch.device) -> torch.Tensor:
        if self._option_ids.device != device:
            self._option_ids = self._option_ids.to(device)
        return self._option_ids

    def max_batch_size(self, graph_walk: str) -> int:
        del graph_walk
        return self._max_batch_size

    def can_batch(self, batch, model_inputs: list[NodeInputs]) -> bool:
        return bool(model_inputs) and batch.graph_walk in (PREDICT_ENCODED, PREDICT, PREFILL_PREFIX)

    def get_input_sequence_len(
        self,
        graph_walk: str,
        fwd_info: CurrentForwardPassInfo,
        inputs: NameToTensorList,
        **kwargs: Any,
    ) -> InputSeqLenInfo | None:
        del fwd_info, kwargs
        if graph_walk not in (PREDICT_ENCODED, PREDICT, PREFILL_PREFIX):
            return None
        parts = inputs.get("text_inputs")
        if not parts:
            return None
        return InputSeqLenInfo(sum(int(t.numel()) for t in parts))

    def prepare_inputs(
        self,
        graph_walk: str,
        fwd_info: CurrentForwardPassInfo,
        inputs: NameToTensorList,
        **kwargs: Any,
    ) -> ARNodeInputs:
        del fwd_info, kwargs
        parts = [t.reshape(-1) for t in inputs["text_inputs"]]
        ids = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
        tensor_inputs: dict[str, torch.Tensor] = {}
        if graph_walk != PREFILL_PREFIX and "verdict_embeds" in inputs and inputs["verdict_embeds"]:
            verdicts = inputs["verdict_embeds"][0]
            if verdicts.dim() == 3:
                verdicts = verdicts.reshape(-1, verdicts.shape[-1])
            tensor_inputs["verdict_embeds"] = verdicts
        return ARNodeInputs(
            input_ids=ids,
            input_seq_len=int(ids.numel()),
            tensor_inputs=tensor_inputs,
        )

    def split_inputs(
        self,
        graph_walk: str,
        fwd_info: CurrentForwardPassInfo,
        inputs: ARNodeInputs,
        start: int,
        end: int,
    ) -> ARNodeInputs:
        """Cut ``input_ids`` to ``[start, end)`` and slice ``verdict_embeds`` to match
        whichever ``verdict_pad_id`` slots remain inside ``[start, end)``."""
        tensors = inputs.tensor_inputs
        cut = super().split_inputs(
            graph_walk, fwd_info, replace(inputs, tensor_inputs={}), start, end,
        )
        cut.tensor_inputs = {}
        if "verdict_embeds" in tensors:
            verdicts = tensors["verdict_embeds"]
            pad_id = self.config.verdict_pad_id
            before = int((inputs.input_ids[:start] == pad_id).sum().item())
            inside = int((inputs.input_ids[start:end] == pad_id).sum().item())
            cut.tensor_inputs["verdict_embeds"] = verdicts[before : before + inside]
        return cut

    def declare_step(
        self,
        graph_walk: str,
        request_ids: list[str],
        inputs: list[ARNodeInputs],
        slot_lease=None,
        piecewise_leases=None,
        per_request_info: Mapping[int, CurrentForwardPassInfo] | None = None,
        **kwargs: Any,
    ) -> SubmoduleStep:
        del slot_lease, piecewise_leases, per_request_info, kwargs
        segments = [
            Segment(rid, "main", inp.input_seq_len)
            for rid, inp in zip(request_ids, inputs, strict=True)
        ]
        return SubmoduleStep(
            segments=segments,
            state={
                KV_CACHE: ArrayStep(),
                MAMBA_STATE: ArrayStep(),
            },
        )

    def preprocess(
        self,
        graph_walk: str,
        engine_inputs: ModelInputsFromEngine,
        inputs: list[ARNodeInputs],
    ) -> dict[str, Any]:
        del graph_walk, engine_inputs
        device = self.model.embed_tokens.weight.device
        ids = torch.cat([inp.input_ids for inp in inputs], dim=0)
        ids = to_device_nonblocking(ids.to(torch.long), device)

        # Concatenate CPU verdicts on host first for a single H2D copy per step;
        # verdicts arriving from a colocated GPU tabular_encoder stay on device.
        raw_verdicts = [
            v
            for inp in inputs
            if (v := inp.tensor_inputs.get("verdict_embeds")) is not None and v.numel() > 0
        ]
        if not raw_verdicts:
            verdict_embeds = torch.empty(
                0, self.config.hidden_size, dtype=self.model.embed_dtype, device=device,
            )
        elif all(v.device.type == "cpu" for v in raw_verdicts):
            verdict_embeds = to_device_nonblocking(torch.cat(raw_verdicts, dim=0), device)
        else:
            verdict_embeds = torch.cat(
                [v if v.device == device else to_device_nonblocking(v, device) for v in raw_verdicts],
                dim=0,
            )

        # Splice per-row dynamic verdict embeddings outside graph capture so
        # `forward_batched` takes one `[total_tokens, H]` tensor across all walks.
        embeds = self.model.embed_with_verdicts(ids, verdict_embeds)
        torch._dynamo.maybe_mark_dynamic(embeds, 0)
        return {"inputs_embeds": embeds}

    def forward_batched(
        self,
        graph_walk: str,
        engine_inputs: ModelInputsFromEngine,
        inputs_embeds: torch.Tensor,
        **kwargs: Any,
    ) -> BatchedModelOutput:
        del graph_walk, engine_inputs, kwargs
        hidden = self.model(inputs_embeds)
        last_hidden = at_last_token(self.kv, hidden)  # [B, H]
        option_ids = self._get_option_ids(last_hidden.device)
        logits = self.model.option_logits(last_hidden, option_ids)  # [B, max_classes] fp32
        return BatchedModelOutput(row_outputs={"option_logprobs": logits})

    def forward(
        self,
        graph_walk: str,
        engine_inputs: ModelInputsFromEngine,
        **tensors: Any,
    ) -> NameToTensorList:
        out = self.forward_batched(graph_walk, engine_inputs, **tensors)
        assert out.row_outputs is not None
        return {"option_logprobs": [out.row_outputs["option_logprobs"][0]]}
