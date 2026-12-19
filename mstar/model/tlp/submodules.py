"""Graph node submodules for TLP (``tabular_encoder`` and ``LLM``) in M*."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import torch

from mstar.communication.tensors import NameToTensorList
from mstar.conductor.request_info import CurrentForwardPassInfo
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
    KV_CACHE,
    MAMBA_STATE,
    PREDICT,
    PREDICT_ENCODED,
    PREDICT_ENCODED_TABLE,
    PREDICT_TABLE,
    PREFILL_PREFIX,
    TLPConfig,
)
from mstar.utils.h2d import to_device_nonblocking
from mstar.utils.mamba_ssm_kernels import run_eager_call

_WHOLE_TABLE_WALKS = (PREDICT_TABLE, PREDICT_ENCODED_TABLE)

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
        if graph_walk == PREDICT_TABLE:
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
        if graph_walk == PREDICT_TABLE:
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

    def __init__(
        self,
        model: TLPNemotronHLM,
        config: TLPConfig,
        option_ids: list[int],
        *,
        max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
    ) -> None:
        super().__init__()
        self.model = model
        self.config = config
        self._max_batch_size = int(max_batch_size)
        self._option_ids_list = list(option_ids)
        self._option_ids: torch.Tensor = torch.tensor(
            self._option_ids_list, dtype=torch.long, device=model.embed_tokens.weight.device,
        )
        self.kv = None
        self.mamba = None

    def bind_state(self, handles: Mapping[str, Any]) -> None:
        self.kv = handles[KV_CACHE]
        self.mamba = handles[MAMBA_STATE]

    def _get_option_ids(self, device: torch.device) -> torch.Tensor:
        if self._option_ids.device != device:
            self._option_ids = self._option_ids.to(device)
        return self._option_ids

    def max_batch_size(self, graph_walk: str) -> int:
        if graph_walk in _WHOLE_TABLE_WALKS:
            return 1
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
        if graph_walk in _WHOLE_TABLE_WALKS:
            prefix_ids, packed_suffix_ids, suffix_lens = inputs["text_inputs"]
            verdicts = inputs["verdict_embeds"][0]
            if verdicts.dim() == 2:
                verdicts = verdicts.unsqueeze(0)
            return ARNodeInputs(
                input_ids=packed_suffix_ids.reshape(-1),
                input_seq_len=int(packed_suffix_ids.numel()),
                tensor_inputs={
                    "prefix_ids": prefix_ids.reshape(-1),
                    "suffix_lens": suffix_lens.reshape(-1),
                    "verdict_embeds": verdicts,
                },
            )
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
    ) -> SubmoduleStep | None:
        del slot_lease, piecewise_leases, per_request_info, kwargs
        if graph_walk in _WHOLE_TABLE_WALKS:
            return None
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
        del engine_inputs
        device = self.model.embed_tokens.weight.device
        if graph_walk in _WHOLE_TABLE_WALKS:
            inp = inputs[0]
            prefix_ids = to_device_nonblocking(inp.tensor_inputs["prefix_ids"].to(torch.long), device)
            packed_suffix_ids = to_device_nonblocking(inp.input_ids.to(torch.long), device)
            verdicts = inp.tensor_inputs["verdict_embeds"]
            if verdicts.device != device:
                verdicts = to_device_nonblocking(verdicts, device)
            return {
                "prefix_ids": prefix_ids,
                "packed_suffix_ids": packed_suffix_ids,
                "suffix_lens": inp.tensor_inputs["suffix_lens"].to(torch.long).cpu(),
                "verdict_embeds": verdicts,
            }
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

        # Mark variable sequence/batch dims dynamic so torch.compile builds one graph
        # for all batch sizes and token lengths instead of recompiling per batch size.
        torch._dynamo.maybe_mark_dynamic(ids, 0)
        torch._dynamo.maybe_mark_dynamic(verdict_embeds, 0)
        return {
            "input_ids": ids,
            "verdict_embeds": verdict_embeds,
        }

    def forward_batched(
        self,
        graph_walk: str,
        engine_inputs: ModelInputsFromEngine,
        input_ids: torch.Tensor,
        verdict_embeds: torch.Tensor,
        **kwargs: Any,
    ) -> BatchedModelOutput:
        del engine_inputs, kwargs
        embeds = self.model.embed_with_verdicts(input_ids, verdict_embeds)
        hidden = self.model(embeds)
        last_hidden = at_last_token(self.kv, hidden)  # [B, H]

        if graph_walk == PREFILL_PREFIX:
            zeros = torch.zeros(last_hidden.shape[0], 1, dtype=torch.float32, device=last_hidden.device)
            return BatchedModelOutput(row_outputs={"option_logprobs": zeros})

        option_ids = self._get_option_ids(last_hidden.device)
        logits = self.model.option_logits(last_hidden, option_ids)  # [B, max_classes] fp32
        return BatchedModelOutput(row_outputs={"option_logprobs": logits})

    def _run_whole_table(
        self,
        prefix_ids: torch.Tensor,
        packed_suffix_ids: torch.Tensor,
        suffix_lens: torch.Tensor,
        verdict_embeds: torch.Tensor,
    ) -> torch.Tensor:
        option_ids = self._get_option_ids(packed_suffix_ids.device)
        return self.model.forward_whole_table(
            prefix_ids,
            packed_suffix_ids,
            suffix_lens.tolist(),
            verdict_embeds,
            option_ids,
            max_batch_tokens=self.DEFAULT_MAX_BATCH_TOKENS,
            max_batch_size=self._max_batch_size,
        )

    def forward(
        self,
        graph_walk: str,
        engine_inputs: ModelInputsFromEngine,
        **tensors: Any,
    ) -> NameToTensorList:
        if graph_walk in _WHOLE_TABLE_WALKS:
            logits = run_eager_call(
                self._run_whole_table,
                tensors["prefix_ids"],
                tensors["packed_suffix_ids"],
                tensors["suffix_lens"],
                tensors["verdict_embeds"],
            )
            return {"option_logprobs": [logits]}
        out = self.forward_batched(graph_walk, engine_inputs, **tensors)
        assert out.row_outputs is not None
        return {"option_logprobs": [out.row_outputs["option_logprobs"][0]]}
