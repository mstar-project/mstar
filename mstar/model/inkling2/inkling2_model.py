"""Thinking Machines' Inkling 2 Mini: a looped mixture-of-experts language model. The checkpoint takes text and
images; this serves text in, text out.

24 stored decoder layers, the middle 12 run three times a token, 48 visits in all (see `config`).
Dense weights run in bf16; the checkpoint's NVFP4 and MXFP8 routed experts stay packed in their native
formats (`weight_loader`, `FusedExperts`).

State, per request:

- ``KV_CACHE``: k and v of every visit, read through an `Attend` with a per-query distance bias and
  sinks, causally by the 8 full-attention visits and through a 1024-token window by the 40
  sliding-window ones. One pool keeps every token of the first and a window of the second.
- ``SCONV``: each visit's four short-convolution states (key, value, after attention, after the
  MLP), the last ``kernel - 1`` inputs each, which the layers read whole and write back each step.
  A node with such a Value keeps no prefix keys, so the prefix cache is off.
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from typing import Any

import torch
from jinja2 import TemplateError
from transformers import AutoTokenizer

from mstar.engine.precision import NodePrecision
from mstar.engine.state import (
    Array,
    Attend,
    Bidirectional,
    Causal,
    DraftBlock,
    Entry,
    KVEntry,
    Layout,
    Positions,
    Read,
    Rope,
    Sampler,
    TensorType,
    Value,
    Window,
)
from mstar.model.base import KVLabel, ProcessPromptOutput
from mstar.model.inkling2.components.dspark import (
    DRAFT_ATTN_FULL,
    DRAFT_ATTN_SWA,
    DRAFT_KV,
    DRAFT_RNN,
    Inkling2DSpark,
    Inkling2DSparkConfig,
)
from mstar.model.inkling2.config import (
    ATTN_FULL,
    ATTN_SWA,
    KV_CACHE,
    SAMPLER,
    SCONV,
    Inkling2Config,
)
from mstar.model.keys import MIXED
from mstar.model.multimodal import PromptPart, messages_from_parts
from mstar.model.multimodal_decoder import DeclaredDecoderModel
from mstar.model.submodule_base import ChunkingPolicy, NodeSubmodule
from mstar.utils.fast_tokenize import encode_ids

logger = logging.getLogger(__name__)

# fp32 in the reference, and fp32 here: the attention residuals' queries and the message queries (fp32 in
# the checkpoint), the routers, and the message gates' output projections, which take an fp32 input; and the
# decode convolutions' folded taps (`StaticConv.finalize`), which the prompt steps compute in fp32
_FP32_MODULES = ("*.attention_input", "*.mlp_input", "*.final_input", "*.message_input", "*.router",
                 "*.gates.*.up_proj", "*.folded")


class Inkling2Model(DeclaredDecoderModel):
    NAME = "Inkling 2"
    METADATA_FILES = (
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    )

    def __init__(
        self, model_path_hf: str, cache_dir: str | None = None,
        draft: dict[str, Any] | None = None, **kwargs: Any,
    ):
        super().__init__(model_path_hf, cache_dir)
        config = Inkling2Config.from_hf(self.local_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(self.local_dir, cache_dir=cache_dir)
        # a chat turn ends on the tokenizer's eos, which config.json may not name
        eos = self.tokenizer.eos_token_id
        if eos is not None and eos not in config.stop_token_ids:
            config = replace(config, stop_token_ids=(*config.stop_token_ids, eos))
        self.config = config
        self._drafter: Inkling2DSpark | None = None
        self._k = 0
        if draft is not None:
            if not isinstance(draft, dict):
                raise ValueError(f"draft must be a mapping, got {type(draft).__name__}")
            method = draft.get("method", "dspark")
            if method != "dspark":
                raise ValueError(f"Inkling 2 supports draft.method='dspark' only, got {method!r}")
            dspark_cfg = Inkling2DSparkConfig.from_hf(self.local_dir)
            k = int(draft.get("num_draft_tokens", dspark_cfg.max_draft_tokens))
            if max(dspark_cfg.taps) > config.num_visits:
                raise ValueError(
                    f"DSpark target_layer_ids {dspark_cfg.taps} exceed Inkling 2's {config.num_visits} visits"
                )
            self._drafter = Inkling2DSpark(dspark_cfg, k, self.local_dir)
            self._k = k

    # -----------------------------------------------------------------------
    # State
    # -----------------------------------------------------------------------

    def declare_state(self) -> list[Array | Sampler]:
        c, k = self.config, self._k
        heads = dict(q_heads=c.num_attention_heads, sinks=True)
        conv = c.conv_kernel_size - 1
        kv_channels = c.num_key_value_heads * c.head_dim
        state: list[Array | Sampler] = [
            Array(
                KV_CACHE, nodes={"LLM"}, layers=frozenset(range(c.num_visits)),
                entry=KVEntry(heads=c.num_key_value_heads, head_dim=c.head_dim),
                max_len=c.max_position_embeddings, positions=Positions(),
                reads={
                    ATTN_FULL: Read(mask=Causal(), op=Attend(**heads, position_bias=(c.d_rel, c.rel_extent)),
                                    layers=c.full_visits),
                    ATTN_SWA: Read(mask=Window(c.sliding_window),
                                   op=Attend(**heads, position_bias=(c.d_rel, c.sliding_window)),
                                   layers=c.sliding_visits),
                },
                verify_span=k + 1,
            ),
            Value(
                SCONV, nodes={"LLM"}, layers=frozenset(range(c.num_visits)),
                entry=Entry({
                    "state": TensorType((2 * kv_channels + 2 * c.hidden_size, conv), dtype=torch.float32),
                }),
            ),
            Sampler(
                SAMPLER, nodes={"LLM"}, vocab_size=c.unpadded_vocab_size, penalty=not k, verify=k,
                min_p=self._sampler_spec(c.unpadded_vocab_size).enable_min_p,
            ),
        ]
        if self._drafter is not None:
            dc = self._drafter.config
            draft_attend = Attend(q_heads=dc.num_attention_heads)
            draft_reads: dict[str, Read] = {}
            if dc.full_layers:
                draft_reads[DRAFT_ATTN_FULL] = Read(
                    mask=Bidirectional(), op=draft_attend, layers=dc.full_layers,
                    walks=frozenset({"decode"}), scratch_only=True,
                )
            if dc.sliding_layers:
                # FlashInfer's causal=False, window_left=(window - 1) anchors the left edge per query
                # (so the anchor sees up to k extra older keys past kv_len > window; draft-only).
                draft_reads[DRAFT_ATTN_SWA] = Read(
                    mask=DraftBlock(hide_last=0, window=dc.draft_sliding_window), op=draft_attend,
                    layers=dc.sliding_layers, walks=frozenset({"decode"}), scratch_only=True,
                )
            state.extend([
                Array(
                    DRAFT_KV, nodes={"LLM"}, layers=frozenset(range(dc.num_layers)),
                    entry=KVEntry(heads=dc.num_key_value_heads, head_dim=dc.head_dim),
                    max_len=dc.max_position_embeddings, positions=Positions(rope=Rope(theta=dc.rope_theta)),
                    reads=draft_reads, verify_span=k + 1, lookahead=0,
                ),
                Value(
                    DRAFT_RNN, nodes={"LLM"}, layers=frozenset({0}),
                    entry=Entry({"f_rnn": TensorType((dc.hidden_size,), dtype=torch.bfloat16)}),
                    prefill_rewrites=True,
                ),
            ])
        return state

    def kernel_settings(self) -> dict[str, dict[str, Any]]:
        if not self._k:
            return super().kernel_settings()
        return {DRAFT_RNN: {"max_slots_of": KV_CACHE}}

    def get_chunking_policies(self) -> dict[str, tuple[ChunkingPolicy, ...]]:
        """A prompt is cut into steps of at most `LLMSubmodule.MAX_BATCH_TOKENS` tokens; the convolution states and
        the KV carry each row from one chunk to the next."""
        from mstar.model.inkling2.submodules import LLMSubmodule

        budget = LLMSubmodule.MAX_BATCH_TOKENS
        policies = [ChunkingPolicy(walks=(LLMSubmodule.PREFILL_WALK,), chunkable=True, max_batch_tokens=budget)]
        if not self._k:
            policies.append(ChunkingPolicy(walks=(MIXED,), max_batch_tokens=budget))
        return {"LLM": tuple(policies)}

    def kv_labels(self) -> dict[str, dict[str, KVLabel]]:
        # no prefix keys: the node's SCONV Value can't sit beside them
        labels = {KV_CACHE: {"main": KVLabel(growth=(("decode", "decode_loop"),))}}
        if self._k:
            labels[DRAFT_KV] = {"main": KVLabel(growth=(("decode", "decode_loop"),))}
        return labels

    def kv_layout(self, layout: dict, length: int) -> dict:
        # the base's, with no span keyed (`kv_labels`); mirror onto DRAFT_KV when drafting
        base = super().kv_layout(layout, length)
        out = {name: {"main": labels["main"]._replace(keyed_spans=0)} for name, labels in base.items()}
        if self._k:
            out[DRAFT_KV] = out[KV_CACHE]
        return out

    def process_prompt(self, *args: Any, **kwargs: Any) -> ProcessPromptOutput:
        out = super().process_prompt(*args, **kwargs)
        out.metadata["state_layout"][SCONV] = {"main": Layout()}
        if self._k:
            out.metadata["state_layout"][DRAFT_RNN] = {"main": Layout()}
        return out

    # -----------------------------------------------------------------------
    # Prompt
    # -----------------------------------------------------------------------

    # a chat's turns, tools and forced call's opening (`InklingChatAdapter`), read by `_prompt_ids` alone
    PREPROCESS_ONLY_KWARGS = ("messages", "tools", "reply_prefix")

    def request_kwargs(self) -> frozenset[str]:
        return super().request_kwargs() | {"reasoning_effort", "chat_template_kwargs", *self.PREPROCESS_ONLY_KWARGS}

    def _prompt_ids(self, parts: list[PromptPart], raw: dict[str, list[torch.Tensor]], **kwargs) -> torch.Tensor:
        """The chat template's prompt: a chat's ``messages`` (each turn in its role, past reasoning and calls)
        and ``tools`` where the chat route sends them, else the prompt's parts as turns; then ``reply_prefix``,
        a forced call's opening. ``reasoning_effort`` (a name, ``none`` to ``max``, or a number in
        [0, 0.99]) sets the thinking effort, the template's default where unset; ``enable_thinking=False``
        is effort ``none``. Either may also come in ``chat_template_kwargs``, as vLLM-style clients send
        template variables; a top-level one wins."""
        nested = kwargs.get("chat_template_kwargs") or {}
        if not isinstance(nested, dict):
            raise ValueError("chat_template_kwargs must be an object")
        kwargs = {**nested, **{k: v for k, v in kwargs.items() if v is not None}}
        effort = kwargs.get("reasoning_effort")
        if effort is None and kwargs.get("enable_thinking") is False:
            effort = "none"
        template_kwargs = {} if effort is None else {"reasoning_effort": effort}
        messages = kwargs.get("messages")
        if messages is not None and not isinstance(messages, list):
            raise ValueError("messages must be a list of chat messages")
        tools = kwargs.get("tools")
        try:
            text = self.tokenizer.apply_chat_template(
                _template_messages(messages) if messages else messages_from_parts(parts), tools=tools,
                tokenize=False, add_generation_prompt=True, **template_kwargs,
            )
        except TemplateError as exc:
            raise ValueError(f"Inkling 2's chat template refused the chat: {exc}") from exc
        except RecursionError:
            # tojson on a value a client sent nested past Python's recursion: the client's to fix, as a 400
            raise ValueError("the chat template could not render the chat: a value nests too deeply") from None
        prefix = kwargs.get("reply_prefix")
        if prefix is not None and not isinstance(prefix, str):
            raise ValueError("reply_prefix must be a string")
        return torch.tensor(encode_ids(self.tokenizer, text + (prefix or "")), dtype=torch.long)

    # -----------------------------------------------------------------------
    # Submodules
    # -----------------------------------------------------------------------

    def get_node_precision(self, node_name: str) -> NodePrecision:
        """bf16 weights, no autocast: each fp32 step is explicit in the layers, and `_FP32_MODULES` keep the
        parameters the reference keeps in fp32."""
        return NodePrecision(torch.bfloat16, fp32_modules=_FP32_MODULES if node_name == "LLM" else (),
                             autocast=False)

    def _create_submodule(
        self, node_name: str, device: str, precision: NodePrecision, tp_group,
    ) -> NodeSubmodule | None:
        if node_name != "LLM":
            return None
        if tp_group is not None and tp_group.world_size > 1:
            raise ValueError("Inkling 2 runs on one GPU: the LLM node has no tensor-parallel layers yet")
        from mstar.model.inkling2.components.language_model import Inkling2ForCausalLM
        from mstar.model.inkling2.submodules import LLMSubmodule
        from mstar.model.inkling2.weight_loader import detect_expert_formats, load_inkling2_weights

        c = self.config
        weights_dir = self._resolve_weights()
        expert_formats = detect_expert_formats(weights_dir)
        model = self._build(lambda: Inkling2ForCausalLM(c, expert_formats=expert_formats), precision, device, "model")
        load_inkling2_weights(model, weights_dir, device=device)
        from mstar.model.inkling2.components.language_model import StaticConv

        topk_kernel = torch.device(device).type == "cuda"
        for layer in model.model.layers:
            layer.router.finalize_weights(topk_kernel=topk_kernel)
        for module in model.modules():
            if isinstance(module, StaticConv):
                module.finalize()
        model.requires_grad_(False).eval()
        logger.info("Loaded Inkling 2 LLM onto %s", device)
        drafter = None
        if self._drafter is not None:
            drafter = self._drafter.build(device=torch.device(device), precision=precision)
            self._drafter.load(drafter, device=torch.device(device), target=model)
            logger.info("Loaded Inkling 2 DSpark drafter (k=%d) onto %s", self._k, device)
        return LLMSubmodule(model, self.config, drafter=drafter)


def _template_messages(messages: list) -> list:
    """``messages`` with each past call's ``arguments`` as the object the template iterates: both chat frontends
    pass on the JSON text a client sends (checked there, ``glm_chat.template_messages``), and the template
    writes each value back with ``tojson``."""
    out = []
    for m in messages:
        calls = m.get("tool_calls") if isinstance(m, dict) else None
        if isinstance(calls, list):
            m = {**m, "tool_calls": [_call_object(c) for c in calls]}
        out.append(m)
    return out


def _call_object(call):
    fn = call.get("function") if isinstance(call, dict) else None
    if not isinstance(fn, dict) or not isinstance(fn.get("arguments"), str):
        return call
    try:
        args = json.loads(fn["arguments"]) if fn["arguments"].strip() else {}
    except ValueError:
        raise ValueError(f"tool call arguments are not JSON: {fn['arguments']!r}") from None
    if not isinstance(args, dict):
        raise ValueError(f"tool call arguments must be a JSON object, got {fn['arguments']!r}")
    return {**call, "function": {**fn, "arguments": args}}

