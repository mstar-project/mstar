"""Graph node submodules for TLP (``tabular_encoder`` and ``LLM``) in M*."""

from __future__ import annotations

import io
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import torch

from mstar.communication.tensors import NameToTensorList
from mstar.conductor.request_info import CurrentForwardPassInfo
from mstar.engine.state import ArrayStep, Segment, SubmoduleStep
from mstar.model.submodule_base import (
    ARNodeInputs,
    ARNodeSubmodule,
    BatchedModelOutput,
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
    PREFILL_PREFIX,
    TLPConfig,
)
from mstar.utils.h2d import to_device_nonblocking


class TLPEncoderSubmodule(NodeSubmodule):
    """Stateless ``tabular_encoder`` node: runs ``KumoTabular + TLPProjector``
    over serialized table tensors and emits ``verdict_embeds`` (``[num_views, H]``)
    across the M* graph edge to ``LLM``."""

    disable_torch_compile = True

    def __init__(self, encoder: TLPTabularEncoder, config: TLPConfig) -> None:
        super().__init__()
        self.encoder = encoder
        self.config = config

    def can_batch(self, batch, model_inputs: list[NodeInputs]) -> bool:
        del batch, model_inputs
        return False

    def prepare_inputs(
        self,
        graph_walk: str,
        fwd_info: CurrentForwardPassInfo,
        inputs: NameToTensorList,
        **kwargs: Any,
    ) -> NodeInputs:
        del graph_walk, fwd_info, kwargs
        payload = inputs["table_payload"][0]
        return NodeInputs(tensor_inputs={"table_payload": payload})

    def preprocess(
        self,
        graph_walk: str,
        engine_inputs: ModelInputsFromEngine,
        inputs: list[NodeInputs],
    ) -> dict[str, Any]:
        del graph_walk, engine_inputs
        return {"table_payload": inputs[0].tensor_inputs["table_payload"]}

    def forward(
        self,
        graph_walk: str,
        engine_inputs: ModelInputsFromEngine,
        table_payload: torch.Tensor,
        **tensors: Any,
    ) -> NameToTensorList:
        del graph_walk, engine_inputs, tensors
        import pandas as pd
        import sdm
        import sdm.processing as sp

        raw_bytes = bytes(table_payload.cpu().numpy().tobytes())
        buf = io.BytesIO(raw_bytes)
        payload = torch.load(buf, map_location="cpu", weights_only=False)
        ctx_df = pd.DataFrame(payload["x_context"])
        y_df = pd.DataFrame(payload["y_context"])
        qry_df = pd.DataFrame(payload["x_query"])
        stypes = payload["stypes"]
        target_col = payload["target"]
        seed = int(payload.get("seed", 0))

        feat_stypes = {k: v for k, v in stypes.items() if k != target_col}
        x_context = sdm.TableTensor.from_pandas(ctx_df, stypes=feat_stypes, device=self.encoder.device)
        y_raw = sdm.TableTensor.from_pandas(y_df, stypes={target_col: "categorical"}, device=self.encoder.device)
        y_context = sp.AlignCategories(sort_by="value").fit(y_raw).transform(y_raw)
        x_query = sdm.TableTensor.from_pandas(qry_df, stypes=feat_stypes, device=self.encoder.device)

        verdicts = self.encoder.encode(x_context, y_context, x_query, seed=seed)  # [1, V, H]
        return {"verdict_embeds": [verdicts[0].to(torch.bfloat16)]}


class TLPLMSubmodule(ARNodeSubmodule):
    """Stateful ``LLM`` node for TLP: runs ``TLPNemotronHLM`` with paged KV cache
    (4 NoPE attention layers) + Mamba-2 recurrent state pool (21 Mamba-2 layers)
    with full cross-request prefix caching via baked static soft-prompt token IDs."""

    # Tell M* Engine our `split_inputs` cleanly cuts `verdict_embeds` alongside `input_ids`,
    # unlocking cross-request prefix caching on the table/schema prefix before the verdict.
    cuts_tensor_inputs = True

    MAX_BATCH_SIZE = 128
    MAX_BATCH_TOKENS = 32768

    def __init__(
        self,
        model: TLPNemotronHLM,
        config: TLPConfig,
        option_ids: list[int],
    ) -> None:
        super().__init__()
        self.model = model
        self.config = config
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
        del graph_walk
        return self.MAX_BATCH_SIZE

    def can_batch(self, batch, model_inputs: list[NodeInputs]) -> bool:
        if not model_inputs or len(model_inputs) > self.MAX_BATCH_SIZE:
            return False
        total = sum(getattr(inp, "input_seq_len", 0) for inp in model_inputs)
        if total > self.MAX_BATCH_TOKENS and len(model_inputs) > 1:
            return False
        # All rows in a batch must share the same walk.
        return batch.graph_walk in (PREDICT_ENCODED, PREDICT, PREFILL_PREFIX)

    def prepare_inputs(
        self,
        graph_walk: str,
        fwd_info: CurrentForwardPassInfo,
        inputs: NameToTensorList,
        **kwargs: Any,
    ) -> ARNodeInputs:
        del kwargs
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
        del graph_walk, slot_lease, piecewise_leases, per_request_info, kwargs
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

        verdict_parts: list[torch.Tensor] = []
        for inp in inputs:
            v = inp.tensor_inputs.get("verdict_embeds")
            if v is not None and v.numel() > 0:
                verdict_parts.append(to_device_nonblocking(v, device))
        verdict_embeds = (
            torch.cat(verdict_parts, dim=0)
            if verdict_parts
            else torch.empty(0, self.config.hidden_size, dtype=self.model.embed_dtype, device=device)
        )

        # End position of each row inside the packed token sequence.
        cu = []
        pos = 0
        for inp in inputs:
            pos += inp.input_seq_len
            cu.append(pos - 1)
        last_indices = to_device_nonblocking(torch.tensor(cu, dtype=torch.long), device)
        # Mark variable sequence/batch dims dynamic so torch.compile builds one graph
        # for all batch sizes and token lengths instead of recompiling per batch size.
        torch._dynamo.maybe_mark_dynamic(ids, 0)
        torch._dynamo.maybe_mark_dynamic(verdict_embeds, 0)
        torch._dynamo.maybe_mark_dynamic(last_indices, 0)
        return {
            "input_ids": ids,
            "verdict_embeds": verdict_embeds,
            "last_indices": last_indices,
        }

    def forward_batched(
        self,
        graph_walk: str,
        engine_inputs: ModelInputsFromEngine,
        input_ids: torch.Tensor,
        verdict_embeds: torch.Tensor,
        last_indices: torch.Tensor,
        **kwargs: Any,
    ) -> BatchedModelOutput:
        del engine_inputs, kwargs
        embeds = self.model.embed_with_verdicts(input_ids, verdict_embeds)
        hidden = self.model(embeds)
        last_hidden = hidden.index_select(0, last_indices)  # [B, H]

        if graph_walk == PREFILL_PREFIX:
            zeros = torch.zeros(last_hidden.shape[0], 1, dtype=torch.float32, device=last_hidden.device)
            return BatchedModelOutput(row_outputs={"option_logprobs": zeros})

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
