"""Dense Qwen3 (Qwen3-8B and its siblings): text in, text out on one ``LLM``
node of the shared decoder scaffold, on the shared Qwen3 decoder, its state
declared on the state contract.

``model_kwargs.draft`` turns on speculative decoding with a DSpark drafter
(`mstar.model.components.dspark`) or an EAGLE-3 one
(`mstar.model.components.eagle3`): the drafter's layers follow the target's in
its KV array, and every decode step drafts ``num_draft_tokens`` tokens and
verifies them in the same step (`DeclaredTokenDecoder`). Without the block the
model is plain Qwen3.
"""
from __future__ import annotations

import functools
import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from jinja2 import TemplateError

from mstar.engine.precision import NodePrecision, materialize
from mstar.engine.state import (
    Array,
    Attend,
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
)
from mstar.graph.base import GraphSection
from mstar.model.base import KVLabel, PrefixKeys, ProcessPromptOutput
from mstar.model.keys import KV_CACHE, PREFILL_TEXT, SAMPLER
from mstar.model.multimodal import TEXT, PromptPart, chat_turns, media_walks
from mstar.model.multimodal_decoder import MIXED_SPLIT, DeclaredDecoderModel
from mstar.model.qwen3.config import ATTN, DRAFT, DRAFT_SEED, LLM_NODE, qwen3_lm_config
from mstar.model.rebuild import RebuildPolicy
from mstar.model.submodule_base import NodeSubmodule
from mstar.utils.fast_tokenize import encode_ids
from mstar.utils.hf_snapshot import resolve_snapshot_dir

logger = logging.getLogger(__name__)

# the draft block's keys, its methods, and its modes
DRAFT_KEYS = frozenset({"method", "model", "num_draft_tokens", "mode"})
DSPARK = "dspark"
EAGLE3 = "eagle3"
SYNCHRONOUS, ASYNCHRONOUS, AUTO = "synchronous", "asynchronous", "auto"


class Qwen3Model(DeclaredDecoderModel):
    NAME = "Qwen3"
    # the tokenizer prefers chat_template.jinja to tokenizer_config.json's template,
    # and some repos keep theirs nowhere else
    METADATA_FILES = (
        "config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja",
    )

    def __init__(self, model_path_hf: str, cache_dir: str | None = None, draft: Mapping[str, Any] | None = None):
        """``draft``: the deployment's ``model_kwargs.draft`` block, ``method`` (``dspark`` or ``eagle3``), the
        drafter checkpoint as ``model`` (a hub id or a directory), ``num_draft_tokens``, and ``mode``: ``synchronous``
        (the default) plans each verify step once the last one's run is cut, ``asynchronous`` while it runs, ``auto``
        while it runs where the engine's startup checks allow it and once it's cut elsewhere; None decodes plainly."""
        super().__init__(model_path_hf, cache_dir)
        hf = json.loads((Path(self.local_dir) / "config.json").read_text())
        self.config = qwen3_lm_config(hf)
        self.config.stop_token_ids = self._stop_token_ids(hf)
        # the draft block's method, which `_drafter` checks
        self.draft_method = None
        self.drafter = None if draft is None else self._drafter(draft)
        mode = SYNCHRONOUS if draft is None else draft.get("mode", SYNCHRONOUS)
        if mode not in (SYNCHRONOUS, ASYNCHRONOUS, AUTO):
            raise ValueError(f"draft.mode: {SYNCHRONOUS!r}, {ASYNCHRONOUS!r} or {AUTO!r}, got {mode!r}")
        # auto is built as asynchronous, so every process sizes and captures it alike: its rows read each anchor on the
        # device, and its loops leave 2k + 1 of room. Only the engine, after capture, knows whether it can plan ahead
        # (`Engine._plan_verify_ahead`), and plans each step once the last one is cut where it can't.
        self.asynchronous = mode != SYNCHRONOUS
        self.auto = mode == AUTO

    def _drafter(self, draft: Mapping[str, Any]):
        """The drafter the draft block names, from its checkpoint's config alone, refused where its layers can't join
        the target's array or its taps aren't what it was trained on."""
        if not isinstance(draft, Mapping) or set(draft) - DRAFT_KEYS:
            raise ValueError(f"draft: a block of {sorted(DRAFT_KEYS)}, got {draft!r}")
        if draft.get("method") not in (DSPARK, EAGLE3):
            raise ValueError(f"draft.method: Qwen3 drafts with {DSPARK!r} or {EAGLE3!r}, not {draft.get('method')!r}")
        k = draft.get("num_draft_tokens")
        if type(k) is not int or k < 1:
            raise ValueError(f"draft.num_draft_tokens must be an int >= 1, got {k!r}")
        if not draft.get("model"):
            raise ValueError("draft.model: name the drafter checkpoint, a hub id or a directory")
        self.draft_method = draft["method"]
        penalty = self.sampling_defaults.get("repetition_penalty", 1)
        if penalty not in (None, 1, 1.0):
            # every request's default, and a verify step draws without one
            raise ValueError(f"the checkpoint defaults repetition_penalty to {penalty}, which a drafting node can't "
                             "apply")
        directory = resolve_snapshot_dir(draft["model"], cache_dir=self.cache_dir, allow_patterns=["*.json"])
        hf = json.loads((directory / "config.json").read_text())
        # `checkpoint_dir`, where the block's `model` resolved, is what the weights load from and what the prefix
        # root names (`extra_checkpoints`)
        where = {"checkpoint": draft["model"], "checkpoint_dir": str(directory), "cache_dir": self.cache_dir}
        layers = self.config.num_hidden_layers
        if draft["method"] == DSPARK:
            from mstar.model.components.dspark import DSpark, DSparkConfig

            config = DSparkConfig.from_hf(hf)
            if max(config.taps) >= layers:
                # its checkpoint names the last layer's output, HF's hidden_states[L], which is after the final norm;
                # a tap is the stream entering a layer, before it
                raise ValueError(f"the DSpark drafter reads target layer {max(config.taps) - 1}'s output, the last "
                                 "layer's, which it was trained on after the final norm; taps read the stream before "
                                 "it")
            self._check_joins("DSpark", config)
            return DSpark(config, k, **where)
        from mstar.model.components.eagle3 import Eagle3, Eagle3Config, default_taps

        config = Eagle3Config.from_hf(hf)
        taps = config.taps or default_taps(layers)
        if not all(0 <= tap < layers for tap in taps):
            raise ValueError(f"the EAGLE-3 drafter reads the streams entering target layers {list(taps)}, and the "
                             f"target has {layers}")
        self._check_joins("EAGLE-3", config)
        return Eagle3(config, k, taps, **where)

    def _check_joins(self, name: str, drafter) -> None:
        """Refuse a drafter whose layers can't join the target's array, which has one entry shape, one query width
        and one RoPE, or that doesn't draft in the target's vocabulary from the target's streams."""
        cfg = self.config
        mismatched = {
            field: (theirs, ours) for field, theirs, ours in (
                ("num_key_value_heads", drafter.num_key_value_heads, cfg.num_key_value_heads),
                ("head_dim", drafter.head_dim, cfg.head_dim),
                ("num_attention_heads", drafter.num_attention_heads, cfg.num_attention_heads),
                ("rope_theta", drafter.rope_theta, cfg.rope_theta),
                ("vocab_size", drafter.vocab_size, cfg.vocab_size),
                ("target_hidden_size", drafter.target_hidden_size, cfg.hidden_size),
            ) if theirs != ours
        }
        if mismatched:
            raise ValueError(f"the {name} drafter's layers can't join the target's array: (drafter, target) "
                             f"{mismatched}")

    @property
    def _k(self) -> int:
        """The drafts a verify step checks; 0 without a drafter."""
        return 0 if self.drafter is None else self.drafter.k

    @property
    def _seeded(self) -> bool:
        """Whether the drafter carries a seed between steps beside its layers' entries (EAGLE-3)."""
        return self.draft_method == EAGLE3

    @functools.cached_property
    def tokenizer(self):
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(self.local_dir)

    def _stop_token_ids(self, hf: dict) -> frozenset[int]:
        """Every EOS the configs name, and the tokenizer's: a chat turn ends on
        ``<|im_end|>``, which ``config.json`` may not list."""
        local = Path(self.local_dir)
        generation = local / "generation_config.json"
        sources = [hf.get("eos_token_id")]
        if generation.is_file():
            sources.append(json.loads(generation.read_text()).get("eos_token_id"))
        if any((local / name).is_file() for name in ("tokenizer.json", "tokenizer_config.json")):
            sources.append(self.tokenizer.eos_token_id)
        ids = set()
        for source in sources:
            if source is not None:
                ids.update(source if isinstance(source, list) else [source])
        return frozenset(int(i) for i in ids)

    def request_kwargs(self) -> frozenset[str]:
        # /generate may nest enable_thinking as OpenAI clients send it
        return super().request_kwargs() | {"chat_template_kwargs"}

    def declare_state(self) -> list[Array | Sampler]:
        cfg, nodes, k = self.config, {LLM_NODE}, self._k
        target = frozenset(range(cfg.num_hidden_layers))
        attend = Attend(q_heads=cfg.num_attention_heads)
        reads = {ATTN: Read(mask=Causal(), op=attend, layers=target)}
        layers, lookahead, seed = target, 0, []
        if k:
            # the drafter's layers follow the target's
            drafter = frozenset(range(cfg.num_hidden_layers, cfg.num_hidden_layers + self.drafter.num_layers))
            layers = target | drafter
            # how far past its position a drafter's entry reads: DSpark's context at a position projects the taps
            # there, and EAGLE-3's layer reads the next token too
            lookahead = self.drafter.lookahead
        if k and not self._seeded:
            # DSpark's propose pass reads its block of scratch entries both ways, but the last
            reads[DRAFT] = Read(
                mask=DraftBlock(hide_last=1), op=attend, layers=drafter, walks=frozenset({"decode"}),
                scratch_only=True,
            )
        elif k:
            if self.get_chunking_policies():
                # a chunk's last row would read the next chunk's first token, which its step doesn't hold
                raise ValueError("EAGLE-3 drafts on a node that prefills each prompt in one step; this one chunks "
                                 "prompts")
            # EAGLE-3's layer reads causally, as the target's do, and its output at each row's last kept position
            # seeds the next verify step. Each prompt's last step writes it whole, so a prefix hit restores nothing
            reads[ATTN] = Read(mask=Causal(), op=attend, layers=layers)
            seed = [Value(
                DRAFT_SEED, nodes=nodes, layers=frozenset({0}),
                entry=Entry({"hidden": TensorType((self.drafter.config.hidden_size,), dtype=None)}),
                prefill_rewrites=True,
            )]
        return [
            Array(
                KV_CACHE, nodes=nodes, layers=layers,
                entry=KVEntry(heads=cfg.num_key_value_heads, head_dim=cfg.head_dim),
                max_len=cfg.max_position_embeddings, positions=Positions(rope=Rope(theta=cfg.rope_theta)),
                reads=reads, verify_span=k + 1, lookahead=lookahead,
            ),
            # a verify step draws once per row and can't penalize each draft by the ones before it
            Sampler(
                SAMPLER, nodes=nodes, vocab_size=cfg.vocab_size, penalty=not k, verify=k,
                min_p=self._sampler_spec(cfg.vocab_size).enable_min_p,
            ),
            *seed,
        ]

    def kernel_settings(self) -> dict[str, dict[str, Any]]:
        # a drafting node runs no mixed step, whose decode rows would be verify rows
        settings = {ATTN: {"splits": () if self._k else (MIXED_SPLIT,)}}
        if self._seeded:
            # each request's seed sits beside its KV, so the seed pool admits every request the KV pool can
            settings[DRAFT_SEED] = {"max_slots_of": KV_CACHE}
        return settings

    def process_prompt(self, *args: Any, **kwargs: Any) -> ProcessPromptOutput:
        out = super().process_prompt(*args, **kwargs)
        if self._seeded:
            out.metadata["state_layout"] = {**out.metadata["state_layout"], DRAFT_SEED: {"main": Layout()}}
        return out

    def get_combined_graph_walks(self) -> dict[str, dict[str, set[str]]]:
        return {} if self._k else super().get_combined_graph_walks()

    def get_graph_walk_graphs(self) -> dict[str, GraphSection]:
        if not self._k:
            return super().get_graph_walk_graphs()
        # synchronous: each step is planned once the last one's runs are cut and routed; asynchronous: while it runs,
        # from the anchor and the lengths it leaves on the device (`Engine._plan_verify_ahead`). The loop's bound
        # takes the scratch room a request's cap adds (`get_loop_caps`): the KV pool's room, not this bound, is what
        # fits a reply under the context.
        return media_walks(self.config.max_position_embeddings + self._scratch, self.encoders,
                           text=self.TEXT_PROMPTS, async_scheduling=self.asynchronous)

    def kv_labels(self) -> dict[str, dict[str, KVLabel]]:
        if not self._k:
            return super().kv_labels()
        # a verify step's entries past what it keeps are gone only at the next admit, so only the prompt is keyed
        return {KV_CACHE: {"main": KVLabel(
            growth=(("decode", "decode_loop"),), keys=PrefixKeys("text_inputs", (PREFILL_TEXT,), growth=False),
        )}}

    def rebuild_policies(self) -> dict[str, RebuildPolicy]:
        # a rebuild row reprefills one sampled id a decode step, and a verify step emits a run: a drafting node
        # never drops a request, and moves it to the host or asks again instead
        return {} if self._k else super().rebuild_policies()

    def get_loop_caps(self, **model_kwargs) -> dict[str, int]:
        """A verify step adds ``k + 1`` entries at positions past what the reply keeps, so the loop's room leaves
        ``k`` past the budget: a request near the context gets ``k`` fewer tokens, and no step reaches past it. A
        one-token reply ends at its prompt step and runs no verify step. Asynchronous, a step planned before the last
        one's run is cut can run past the reply's end, ``k + 1`` entries further."""
        caps = super().get_loop_caps(**model_kwargs)
        if not self._k or self.get_max_output_tokens(**model_kwargs) <= 1:
            return caps
        return {loop: cap + self._scratch for loop, cap in caps.items()}

    @property
    def _scratch(self) -> int:
        """Positions a drafting request's verify steps may write past its reply (`get_loop_caps`)."""
        if not self._k:
            return 0
        return 2 * self._k + 1 if self.asynchronous else self._k

    def extra_checkpoints(self) -> tuple[str, ...]:
        # a cached prompt page holds the drafter's entries too
        return () if self.drafter is None else (self.drafter.checkpoint_dir,)

    def _prompt_ids(
        self, parts: list[PromptPart], raw: dict[str, list[torch.Tensor]], **kwargs,
    ) -> torch.Tensor:
        """The chat through the checkpoint's template, the assistant turn opened.
        ``enable_thinking``, flat or in ``chat_template_kwargs``, reaches the template."""
        messages = [
            {"role": turn.role, "content": "\n".join(p.text or "" for p in turn.parts if p.modality == TEXT)}
            for turn in chat_turns(parts)
        ]
        template_kwargs = kwargs.get("chat_template_kwargs")
        if template_kwargs is not None and not isinstance(template_kwargs, dict):
            # a ValueError is a 400; anything else reaching the data worker is a 500
            raise ValueError("chat_template_kwargs must be an object")
        thinking = kwargs.get("enable_thinking")
        if thinking is None and template_kwargs is not None:
            thinking = template_kwargs.get("enable_thinking")
        if thinking is not None and not isinstance(thinking, bool):
            raise ValueError(f"enable_thinking must be a boolean; got {thinking!r}")
        extra = {} if thinking is None else {"enable_thinking": thinking}
        try:
            text = self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False, **extra,
            )
        except TemplateError as exc:
            raise ValueError(f"the chat template refused the chat: {exc}") from exc
        # the rendered text through the Rust backend in parallel chunks: a long prompt's
        # single-threaded encode would hold up the data worker
        return torch.tensor(encode_ids(self.tokenizer, text), dtype=torch.long)

    def get_node_precision(self, node_name: str) -> NodePrecision:
        """bf16 params under bf16 autocast, as the model has served and as its
        parity gate ran."""
        del node_name
        return NodePrecision(torch.bfloat16, autocast=True)

    def _create_submodule(
        self, node_name: str, device: str, precision: NodePrecision, tp_group,
    ) -> NodeSubmodule | None:
        if node_name != LLM_NODE:
            return None
        weights = Path(self._resolve_weights())
        if not any(weights.glob("*.safetensors")):
            logger.info("Qwen3: no weights in %s, dummy mode", weights)
            return None
        from mstar.model.loader.iterators import iter_safetensors_shards

        lm = self.build_lm(device, tp_group, precision)
        lm.load_weights(
            (key.removeprefix("model."), tensor) for key, tensor in iter_safetensors_shards(weights, device=device)
            if key.startswith(("model.", "lm_head."))
        )
        lm.requires_grad_(False).eval()
        return self.make_submodule(lm, device, tp_group, precision)

    def build_lm(self, device, tp_group=None, precision: NodePrecision = NodePrecision(torch.bfloat16)):
        """The decoder on ``device`` in ``precision``'s dtypes, weights unset."""
        from mstar.model.components.qwen3_lm import Qwen3DenseLM

        with torch.device("meta"):
            lm = Qwen3DenseLM(self.config, array=KV_CACHE, comm_group=tp_group)
        # the node holds it as `model`, the path the policy's globs name
        return materialize(lm, precision, device, at="model")

    def make_submodule(
        self, lm, device, tp_group=None, precision: NodePrecision = NodePrecision(torch.bfloat16),
    ) -> NodeSubmodule:
        """The node around a loaded target, with the drafter the draft block names, built in the node's precision,
        its layers after the target's in the array."""
        from mstar.model.qwen3.submodules import Qwen3LMSubmodule

        drafter = None if self.drafter is None else self.drafter.build(
            array=KV_CACHE, first_layer=self.config.num_hidden_layers, device=torch.device(device),
            precision=precision, comm_group=tp_group, target=lm, **({"seed": DRAFT_SEED} if self._seeded else {}),
        )
        return Qwen3LMSubmodule(lm, self.config, drafter=drafter, asynchronous=self.asynchronous, fallback=self.auto)
