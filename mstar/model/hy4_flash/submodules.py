"""AR submodule for the Hy4-flash text backbone."""
from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from mstar.communication.tensors import NameToTensorList
from mstar.conductor.request_info import CurrentForwardPassInfo
from mstar.engine.accelerator_graph_config import AcceleratorGraphConfig, BatchedAcceleratorGraphConfig
from mstar.engine.engine import ExecutingBatch
from mstar.engine.state import (
    ArrayStep,
    SampleStep,
    Segment,
    SlotLease,
    SubmoduleStep,
    at_last_token,
    position,
    positions,
    sample,
)
from mstar.model.components import hyper_connection_kernels as hck
from mstar.model.hy4_flash.components.engram import next_history, ngram_ids
from mstar.model.hy4_flash.config import ENGRAM_HIST, INDEX, KV_SPARSE, KV_SWA, SAMPLER, Hy4FlashConfig
from mstar.model.submodule_base import (
    ARNodeInputs,
    ARNodeSubmodule,
    BatchedModelOutput,
    InputSeqLenInfo,
    ModelInputsFromEngine,
    NodeInputs,
    TokenStop,
)

logger = logging.getLogger(__name__)

_MAIN = "main"
# the Engram history's one layer
_HIST = 0
# the most tokens a prefill step holds (`Hy4FlashModel.get_chunking_policies`): ~12 GB of fused-MoE scratch per rank
# under EP8
PREFILL_TOKENS = 65536


class Hy4FlashLLMSubmodule(ARNodeSubmodule):
    """Embed, the decoder layers over iHC streams, the fp32 LM head and the sampler: one TP node.

    The compressed indexer's keys and the window reads past 512 tokens run on the paged DSA resources, which keep the
    keys on the sparse pool's pages."""

    # the fp32 parts (the LM head, the hyper-connections' mixes, the indexer's pooling and scores) in full fp32, as
    # the reference runs them, not the engine's TF32 default
    float32_matmul_precision = "highest"

    def __init__(self, language_model: nn.Module, config: Hy4FlashConfig):
        super().__init__()
        self.language_model = language_model
        self.config = config
        self.token_stop = TokenStop(
            loop="decode_loop", buffer="new_token", stop_ids=frozenset(config.eos_token_ids),
            sampler=SAMPLER, prefill_walks=frozenset({"prefill"}),
        )
        self.kv = self.hist = self.sampler = None

    # ── state ──

    def bind_state(self, handles: Mapping[str, Any]) -> None:
        self.kv = handles[KV_SPARSE]
        self.sampler = handles[SAMPLER]
        self.hist = handles.get(ENGRAM_HIST)
        if self.hist is not None:
            pad = self.config.engram_pad_id
            self.hist.set_start({"ids": torch.full((self.config.engram_max_ngram_size - 1,), pad, dtype=torch.long,
                                                   device=self.get_device())})

    def declare_step(
        self, graph_walk: str, request_ids: list[str], inputs: list[ARNodeInputs],
        slot_lease: SlotLease | None = None, piecewise_leases=None, **kwargs,
    ) -> SubmoduleStep | None:
        state = {KV_SPARSE: ArrayStep(), KV_SWA: ArrayStep(), INDEX: ArrayStep()}
        if self.hist is not None:
            state[ENGRAM_HIST] = ArrayStep()
        prompts = (
            {rid: inp.input_ids for rid, inp in zip(request_ids, inputs, strict=True)}
            if graph_walk == "prefill" else {}
        )
        state[SAMPLER] = SampleStep(apply_penalty=True, prompt_tokens=prompts)
        return SubmoduleStep(
            segments=[Segment(rid, _MAIN, inp.input_seq_len) for rid, inp in zip(request_ids, inputs, strict=True)],
            state=state,
        )

    def get_input_sequence_len(self, graph_walk: str, fwd_info: CurrentForwardPassInfo, inputs: NameToTensorList,
                               **kwargs) -> InputSeqLenInfo | None:
        """A prompt's length, which the prefill walk's token budget (`PREFILL_TOKENS`) packs steps by: a node that
        reports none is scheduled with no budget at all. A decode row is one token."""
        if graph_walk == "decode":
            return InputSeqLenInfo(1)
        if graph_walk == "prefill" and "text_inputs" in inputs:
            return InputSeqLenInfo(inputs["text_inputs"][0].shape[0])
        return None

    # ── capture ──

    def get_accelerator_graph_configs(self, device: torch.device, tp_world_size: int = 1
                                      ) -> list[AcceleratorGraphConfig]:
        """Decode replays a CUDA graph per batch bucket: one token per row, the indexer's selection and the window
        reads on the paged DSA resources' bucket buffers. Prefill runs eager. The reference experts' per-expert loop
        reads its experts on the host, so `kernels: reference` runs eager too."""
        if not (self.config.cuda_graphs and self.config.tuned_kernels):
            return []
        return [BatchedAcceleratorGraphConfig(
            capture_graph_walk="decode",
            single_request_inputs=ARNodeInputs(input_ids=torch.zeros(1, dtype=torch.long, device=device),
                                               input_seq_len=1),
            # the forward isn't compiled whole: the regions below are, once each, for every bucket
            compile=False,
        )]

    def compile_regions(self) -> dict[str, list[tuple]]:
        """The elementwise-heavy parts between the state calls, each compiled on its own (`graph_compile`): every
        layer's hyper-connection reads and writes with their norms, the router, the Engram block and the indexer's
        key and pooling. One code object per kind, so Dynamo traces each once and the layers reuse it; they compile
        in the decode capture's warm-up, or on first use without capture. Where the fused hyper-connection kernels
        serve (`Hy4DecoderLayer.fused_hc` on the GPU) they read the streams, and only the write before an Engram
        block compiles. Not the attention's output gate: compiled, ``out * sigmoid(gate)`` rounds once from fp32
        where the reference rounds the sigmoid and the product to bf16 each, and that moved the logits away from the
        reference's (6 layers, 58-token prompt: RMS 0.014 -> 0.046)."""
        if not self.config.graph_compile:
            return {}
        fused = self.config.tuned_kernels and hck.available(
            torch.empty(0, dtype=torch.bfloat16, device=self.get_device()))
        regions: dict[str, list[tuple]] = {} if fused else {"language_model.model.hc_head": []}
        for i, layer in enumerate(self.language_model.model.layers):
            at = f"language_model.model.layers.{i}"
            for name in ("mlp_out",) if fused else ("attn_in", "mlp_in", "mlp_out"):
                regions[f"{at}.{name}"] = []
            if hasattr(layer.mlp, "gate"):
                regions[f"{at}.mlp.gate"] = []
            if layer.engram_layer is not None:
                regions[f"{at}.engram_layer"] = []
            if layer.self_attn.compressed_indexer is not None:
                for name in ("token_keys", "pool"):
                    regions[f"{at}.self_attn.compressed_indexer.{name}"] = []
        return regions

    @property
    def disable_torch_compile(self) -> bool:
        return True

    def to(self, *args, **kwargs):
        """Honor device moves; per-parameter dtypes are fixed at load (the fp32 router, HC, sinks and LM head)."""
        device, dtype, non_blocking, _ = torch._C._nn._parse_to(*args, **kwargs)
        if device is not None:
            self.__dict__.pop("_device", None)
            return super().to(device=device, non_blocking=non_blocking)
        return self

    def get_device(self) -> torch.device:
        if "_device" not in self.__dict__:
            self._device = super().get_device()
        return self._device

    # ── per-step contract ──

    def prepare_inputs(self, graph_walk: str, fwd_info: CurrentForwardPassInfo, inputs: NameToTensorList,
                       **kwargs) -> ARNodeInputs:
        text_inputs = inputs["text_inputs"][0]
        if graph_walk == "prefill" and text_inputs.shape[0] > self.config.max_prompt_tokens:
            raise RuntimeError(f"request {fwd_info.request_id}: a prompt of {text_inputs.shape[0]} tokens exceeds "
                               f"the {self.config.max_prompt_tokens} served")
        return ARNodeInputs(input_ids=text_inputs, input_seq_len=text_inputs.shape[0])

    def preprocess(self, graph_walk: str, engine_inputs: ModelInputsFromEngine, inputs: list[ARNodeInputs]
                   ) -> dict[str, torch.Tensor | Any]:
        limit = self.config.max_seq_len
        for rid, inp in zip(engine_inputs.request_ids, inputs, strict=True):
            end = position(self.kv, rid, _MAIN) + inp.input_seq_len
            if end > limit:
                raise RuntimeError(f"request {rid}: context {end} exceeds the {limit}-token serving window")
        return {"input_ids": inputs[0].input_ids if len(inputs) == 1 else torch.cat([i.input_ids for i in inputs])}

    def _engram_inputs(self, input_ids: torch.Tensor, position_ids: torch.Tensor, decode: bool):
        """The step's n-gram ids and Engram mask, and the rows' next history, which this step writes."""
        if self.hist is None:
            return None, None
        history = self.hist.read(_HIST).fields["ids"]
        pad = self.config.engram_pad_id
        if decode:
            # a token per row: its n-gram is its history's latest ids then itself, and the history shifts it in
            back = torch.arange(1, history.shape[1] + 1, device=input_ids.device)
            earlier = history.flip(1).to(input_ids.dtype).masked_fill(position_ids[:, None] < back, pad)
            ngrams = torch.cat([input_ids[:, None], earlier], dim=1)
            self.hist.write(_HIST, ids=torch.cat([history[:, 1:], input_ids[:, None].to(history.dtype)], dim=1))
        else:
            n = input_ids.shape[0]
            index = torch.arange(n, device=input_ids.device)
            last = at_last_token(self.kv, index)                     # each row's last token
            starts = torch.cat([last.new_zeros(1), last[:-1] + 1])
            rows = torch.searchsorted(last, index)
            offsets = index - starts[rows]
            ngrams = ngram_ids(input_ids, history, rows, offsets, position_ids, pad)
            self.hist.write(_HIST, ids=next_history(input_ids, history, starts, last - starts + 1))
        # the pad and the image and video placeholders own no n-gram
        mask = input_ids != self.config.engram_pad_id
        for skip in self.config.engram_skip_ids:
            mask &= input_ids != skip
        return ngrams, mask

    def forward(self, graph_walk: str, engine_inputs: ModelInputsFromEngine, input_ids: torch.Tensor, **kwargs
                ) -> NameToTensorList:
        """One request's logits at its last token."""
        return {"logits": [self._logits(graph_walk, input_ids)[-1:]]}

    def _logits(self, graph_walk: str, input_ids: torch.Tensor) -> torch.Tensor:
        """fp32 logits of each row's last token on a prefill, of every row on a decode."""
        n = input_ids.shape[0]
        position_ids = positions(self.kv)[:n]
        ngrams, mask = self._engram_inputs(input_ids, position_ids, graph_walk == "decode")
        rows = at_last_token(self.kv, torch.arange(n, device=input_ids.device)) if graph_walk == "prefill" else None
        hidden = self.language_model.model(input_ids, position_ids, ngrams, mask, rows=rows)
        return self.language_model.logits(hidden)

    def can_batch(self, batch: ExecutingBatch, model_inputs: list[NodeInputs]) -> bool:
        return True

    def forward_batched(self, graph_walk: str, engine_inputs: ModelInputsFromEngine,
                        input_ids: torch.Tensor | None = None, **kwargs) -> BatchedModelOutput:
        if graph_walk not in ("prefill", "decode"):
            raise ValueError(f"Batched forward not supported for graph walk: {graph_walk!r}")
        new_tokens = sample(self.sampler, self._logits(graph_walk, input_ids))
        return BatchedModelOutput(row_outputs={"new_token": new_tokens}, check_stop_buffers={"new_token": new_tokens})

    def postprocess(self, request_id: str, request_info: CurrentForwardPassInfo,
                    outputs: dict[str, list[torch.Tensor]], **kwargs):
        if "new_token" in outputs:
            outputs.setdefault("text_inputs", outputs["new_token"])
