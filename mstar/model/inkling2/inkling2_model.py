"""Thinking Machines' Inkling 2 Mini: a looped mixture-of-experts language model (text and images in, text out).

24 stored decoder layers, the middle 12 run three times a token, 48 visits in all (see `config`).
Served in bf16: the checkpoint's NVFP4 and MXFP8 experts are dequantized at load (`weight_loader`).

Nodes: ``LLM``, and ``vision_encoder``, the ViT (`components.vision`) on the shared VLM walks: a prompt
with images prefills on ``prefill_vision``, the tower's embeddings replacing its image tokens after the
embedding norm. The chat template writes each image as one ``<|unused_200054|>``, which intake expands to a
token per 40-pixel tile (`processing`).

State, per request:

- ``KV_CACHE``: k and v of every visit, read through an `Attend` with a per-query distance bias and
  sinks, causally by the 8 full-attention visits and through a 1024-token window by the 40
  sliding-window ones. One pool keeps every token of the first and a window of the second.
- ``SCONV``: each visit's four short-convolution states (key, value, after attention, after the
  MLP), the last ``kernel - 1`` inputs each, which the layers read whole and write back each step.
  A node with such a Value keeps no prefix keys, so the prefix cache is off.
- ``VISION_TOKENS``: the tower's k and v within its step; each image (its class token, then its patches)
  attends to itself alone.
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from jinja2 import TemplateError
from transformers import AutoTokenizer

from mstar.engine.precision import NodePrecision
from mstar.engine.state import (
    Array,
    Attend,
    Block,
    Causal,
    Entry,
    KVEntry,
    Layout,
    Positions,
    Read,
    Sampler,
    TensorType,
    Value,
    Window,
)
from mstar.model.base import KVLabel, ProcessPromptOutput, TensorAndMetadata
from mstar.model.inkling2.components.vision import Inkling2VisionConfig
from mstar.model.inkling2.config import (
    ATTN_FULL,
    ATTN_SWA,
    KV_CACHE,
    SAMPLER,
    SCONV,
    VISION_TOKENS,
    Inkling2Config,
)
from mstar.model.inkling2.processing import image_tiles, on_checkerboard
from mstar.model.keys import MIXED, VISION_ATTN
from mstar.model.media_limits import read_image
from mstar.model.multimodal import PromptPart, as_uint8_chw, media_walk_names, messages_from_parts, vision_encoder
from mstar.model.multimodal_decoder import DeclaredDecoderModel, MediaIntake, PreparedMedia
from mstar.model.submodule_base import ChunkingPolicy, NodeSubmodule
from mstar.utils.fast_tokenize import encode_ids

logger = logging.getLogger(__name__)

# fp32 in the reference, and fp32 here: the attention residuals' queries and the message queries (fp32 in
# the checkpoint), the routers, and the message gates' output projections, which take an fp32 input
_FP32_MODULES = ("*.attention_input", "*.mlp_input", "*.final_input", "*.message_input", "*.router",
                 "*.forget_proj", "*.gain_proj")
# The segments a captured block-loop replay plans: one per image, each at least 5 rows (a tile's 4 patches and
# the class token). A step with more images runs its requests one at a time, or the block loop eagerly.
_MAX_IMAGES_PER_STEP = 64


class Inkling2Model(DeclaredDecoderModel):
    NAME = "Inkling 2"
    METADATA_FILES = (
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "processor_config.json",
    )

    def __init__(self, model_path_hf: str, cache_dir: str | None = None, **kwargs: Any):
        super().__init__(model_path_hf, cache_dir)
        config = Inkling2Config.from_hf(self.local_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(self.local_dir, cache_dir=cache_dir)
        # a chat turn ends on the tokenizer's eos, which config.json may not name
        eos = self.tokenizer.eos_token_id
        if eos is not None and eos not in config.stop_token_ids:
            config = replace(config, stop_token_ids=(*config.stop_token_ids, eos))
        self.config = config
        raw = json.loads((Path(self.local_dir) / "config.json").read_text())
        self.vision_config = Inkling2VisionConfig.from_hf(raw)
        self._image_settings = self._read_image_settings()
        pad = self.tokenizer.convert_tokens_to_ids(self._image_settings["token"])
        if pad != raw.get("image_token_id", pad):
            raise ValueError(f"the processor's image token is id {pad}, and config.json's image_token_id is "
                             f"{raw['image_token_id']}")
        self.media = (MediaIntake("image", vision_encoder(), pad, self._image_intake),)

    def _read_image_settings(self) -> dict[str, Any]:
        """The checkpoint's ``processor_config.json``, as far as `processing.image_tiles` implements it."""
        settings = json.loads((Path(self.local_dir) / "processor_config.json").read_text())
        image = settings["image_processor"]
        size, mean, std = image["size"], image["image_mean"], image["image_std"]
        tile = self.vision_config.tile
        if (size["height"], size["width"]) != (tile, tile):
            raise ValueError(f"Inkling 2's processor tiles {size}, and its tower takes {tile} x {tile} tiles")
        if not (image["do_rescale"] and image["do_normalize"] and image["do_convert_rgb"]):
            raise ValueError("Inkling 2's image preprocessing rescales, normalizes and converts to RGB; the "
                             f"checkpoint's processor_config.json turns one off: {image}")
        if len(set(mean)) != 1 or len(set(std)) != 1:
            raise ValueError(f"Inkling 2's image preprocessing takes one mean and std for every channel, not {mean} "
                             f"and {std}")
        return {"token": settings["image_token"], "tile": tile, "mean": mean[0], "std": std[0],
                "rescale": image["rescale_factor"]}

    # -----------------------------------------------------------------------
    # State
    # -----------------------------------------------------------------------

    def declare_state(self) -> list[Array | Sampler]:
        c, v = self.config, self.vision_config
        heads = dict(q_heads=c.num_attention_heads, sinks=True)
        conv = c.conv_kernel_size - 1
        kv_channels = c.num_key_value_heads * c.head_dim
        return [
            Array(
                KV_CACHE, nodes={"LLM"}, layers=frozenset(range(c.num_visits)),
                entry=KVEntry(heads=c.num_key_value_heads, head_dim=c.head_dim),
                max_len=c.max_position_embeddings, positions=Positions(),
                reads={
                    ATTN_FULL: Read(mask=Causal(), op=Attend(**heads, distance_bias=c.rel_extent),
                                    layers=c.full_visits),
                    ATTN_SWA: Read(mask=Window(c.sliding_window),
                                   op=Attend(**heads, distance_bias=c.sliding_window), layers=c.sliding_visits),
                },
            ),
            Value(
                SCONV, nodes={"LLM"}, layers=frozenset(range(c.num_visits)),
                entry=Entry({
                    "k": TensorType((kv_channels, conv), dtype=torch.float32),
                    "v": TensorType((kv_channels, conv), dtype=torch.float32),
                    "attn": TensorType((c.hidden_size, conv), dtype=torch.float32),
                    "mlp": TensorType((c.hidden_size, conv), dtype=torch.float32),
                }),
            ),
            Sampler(
                SAMPLER, nodes={"LLM"}, vocab_size=c.unpadded_vocab_size, penalty=True,
                min_p=self._sampler_spec(c.unpadded_vocab_size).enable_min_p,
            ),
            Array(
                VISION_TOKENS, nodes={"vision_encoder"}, layers=frozenset(range(v.num_layers)),
                entry=KVEntry(heads=v.num_heads, head_dim=v.head_dim), max_len=0,
                reads={VISION_ATTN: Read(mask=Block(), op=Attend(q_heads=v.num_heads))},
            ),
        ]

    def kernel_settings(self) -> dict[str, dict[str, Any]]:
        return {VISION_ATTN: {"max_segments_per_step": _MAX_IMAGES_PER_STEP}}

    def get_chunking_policies(self) -> dict[str, tuple[ChunkingPolicy, ...]]:
        """A prompt, text or image, is cut into steps of at most `LLMSubmodule.MAX_BATCH_TOKENS` tokens; the
        convolution states and the KV carry each row from one chunk to the next."""
        from mstar.model.inkling2.submodules import LLMSubmodule

        budget = LLMSubmodule.MAX_BATCH_TOKENS
        prompts = (LLMSubmodule.PREFILL_WALK, *media_walk_names(self.encoders))
        return {"LLM": (
            ChunkingPolicy(walks=prompts, chunkable=True, max_batch_tokens=budget),
            ChunkingPolicy(walks=(MIXED,), max_batch_tokens=budget),
        )}

    def kv_labels(self) -> dict[str, dict[str, KVLabel]]:
        # no prefix keys: the node's SCONV Value can't sit beside them
        return {KV_CACHE: {"main": KVLabel(growth=(("decode", "decode_loop"),))}}

    def kv_layout(self, layout: dict, length: int) -> dict:
        # the base's, with no span keyed (`kv_labels`); a media prompt's already keys none
        main = super().kv_layout(layout, length)[KV_CACHE]["main"]
        return {KV_CACHE: {"main": main._replace(keyed_spans=0)}}

    def process_prompt(self, *args: Any, **kwargs: Any) -> ProcessPromptOutput:
        out = super().process_prompt(*args, **kwargs)
        out.metadata["state_layout"][SCONV] = {"main": Layout()}
        return out

    # -----------------------------------------------------------------------
    # Prompt
    # -----------------------------------------------------------------------

    def request_kwargs(self) -> frozenset[str]:
        return super().request_kwargs() | {"reasoning_effort", "chat_template_kwargs"}

    def _prompt_ids(self, parts: list[PromptPart], raw: dict[str, list[torch.Tensor]], **kwargs) -> torch.Tensor:
        """The chat template's prompt. ``reasoning_effort`` (a name, ``none`` to ``max``, or a number in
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
        try:
            text = self.tokenizer.apply_chat_template(
                messages_from_parts(parts), tokenize=False, add_generation_prompt=True, **template_kwargs,
            )
        except TemplateError as exc:
            raise ValueError(f"Inkling 2's chat template refused the chat: {exc}") from exc
        return torch.tensor(encode_ids(self.tokenizer, text), dtype=torch.long)

    # -----------------------------------------------------------------------
    # Images
    # -----------------------------------------------------------------------

    def load_image(self, filepath: str, device: str) -> TensorAndMetadata:
        # a transparent image on the reference's checkerboard, not on white
        image = read_image(filepath, rgb=True, composite=on_checkerboard)
        return TensorAndMetadata(image.to(device).float().div_(255.0))

    def _image_intake(self, image: torch.Tensor, metadata: dict) -> PreparedMedia:
        """One image's tiles, bf16 as the reference hands them to the tower, and a token per tile."""
        s = self._image_settings
        tiles, (rows, columns) = image_tiles(as_uint8_chw(image), s["tile"], s["mean"], s["std"], s["rescale"])
        return PreparedMedia({"pixel_values": tiles.to(torch.bfloat16)}, [rows * columns], [(1, rows, columns)])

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
        if tp_group is not None and tp_group.world_size > 1:
            raise ValueError("Inkling 2 runs on one GPU: its nodes have no tensor-parallel layers yet")
        if node_name == "vision_encoder":
            return self._create_vision(device, precision)
        if node_name != "LLM":
            return None
        from mstar.model.inkling2.components.language_model import Inkling2ForCausalLM
        from mstar.model.inkling2.submodules import LLMSubmodule
        from mstar.model.inkling2.weight_loader import load_inkling2_weights

        c = self.config
        model = self._build(lambda: Inkling2ForCausalLM(c), precision, device, "model")
        load_inkling2_weights(model, self._resolve_weights(), device=device)
        for layer in model.model.layers:
            layer.router.finalize_weights()
        model.requires_grad_(False).eval()
        logger.info("Loaded Inkling 2 LLM onto %s", device)
        return LLMSubmodule(model, self.config, encoders=self.encoders)

    def _create_vision(self, device: str, precision: NodePrecision) -> NodeSubmodule:
        from mstar.model.inkling2.components.vision import Inkling2VisionTower
        from mstar.model.inkling2.submodules import VisionEncoderSubmodule
        from mstar.model.inkling2.weight_loader import load_inkling2_vision_weights

        v = self.vision_config
        tower = self._build(lambda: Inkling2VisionTower(v, VISION_TOKENS), precision, device, "model")
        load_inkling2_vision_weights(tower, self._resolve_weights(), device=device)
        tower.requires_grad_(False).eval()
        logger.info("Loaded Inkling 2 vision tower onto %s", device)
        return VisionEncoderSubmodule(tower, v, self.encoder("vision_encoder").output)

