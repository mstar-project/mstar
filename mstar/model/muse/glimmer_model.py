"""Meta's Muse Glimmer 30B: a dense LLM with a windowed ViT perception encoder.

Two nodes, ``vision_encoder`` and ``LLM``. Text-only prompts prefill on
``prefill_text``; a prompt with images runs one ``prefill_vision`` walk that
encodes every image and prefills the whole interleaving as one row. Decode is a
loop over the LLM.
"""
import json
import logging
from pathlib import Path
from typing import Any

import torch
from jinja2 import TemplateError

from mstar.engine.precision import NodePrecision
from mstar.engine.resources.attn.config import AttentionConfig, AttentionSpec
from mstar.engine.resources.attn.ragged.config import (
    RaggedAttentionConfig,
    RaggedAttentionSpec,
)
from mstar.engine.resources.kv.config import KVSpec, PagedKVConfig
from mstar.engine.resources.position.config import PositionConfig, PositionSpec
from mstar.engine.resources.spec import NodeResourceSpec
from mstar.model.multimodal import PromptPart, messages_from_parts, vision_encoder
from mstar.model.multimodal_decoder import (
    MIXED_SPLIT,
    MediaIntake,
    MultimodalDecoderModel,
    PreparedMedia,
)
from mstar.model.muse.config import (
    ATTN_FULL,
    ATTN_SLIDING,
    KV_CACHE,
    ROPE,
    VISION_ATTN,
    MuseGlimmerConfig,
    MuseGlimmerVisionConfig,
)
from mstar.model.muse.processing import (
    EOT,
    IMAGE_END,
    IMAGE_PAD,
    IMAGE_START,
    load_tokenizer,
    preprocess_image,
)
from mstar.model.rebuild import RebuildPolicy
from mstar.model.submodule_base import NodeSubmodule
from mstar.utils.fast_tokenize import encode_ids

logger = logging.getLogger(__name__)

_REASONING_STRENGTHS = ("low", "medium", "high", "xhigh")
# what `preprocess_image` builds in, besides the patch geometry: RGB, Lanczos
# (PIL's 1), then (x / 255 - 0.5) / 0.5
_IMAGE_PROCESSOR = {
    "image_processor_type": "MuseGlimmerImageProcessor",
    "do_convert_rgb": True, "do_resize": True, "do_rescale": True, "do_normalize": True,
    "resample": 1, "rescale_factor": 1 / 255, "image_mean": [0.5] * 3, "image_std": [0.5] * 3,
}


class MuseGlimmerModel(MultimodalDecoderModel):
    NAME = "Muse Glimmer"
    METADATA_FILES = (
        "config.json", "processor_config.json",
        "tokenizer_config.json", "tokenizer.json", "chat_template.jinja",
    )

    def __init__(self, model_path_hf: str, cache_dir: str | None = None, **kwargs: Any):
        super().__init__(model_path_hf, cache_dir)
        self.config = MuseGlimmerConfig.from_hf(self.local_dir)
        self.vision_config = MuseGlimmerVisionConfig.from_hf(self.local_dir)
        self.tokenizer = load_tokenizer(self.local_dir)
        ids = {t: self.tokenizer.convert_tokens_to_ids(t) for t in (IMAGE_PAD, IMAGE_START, IMAGE_END)}
        unknown = [t for t, i in ids.items() if i is None or i == self.tokenizer.unk_token_id]
        if unknown:
            raise ValueError(f"the tokenizer has no {unknown}; this checkpoint cannot take images")
        self._image_pad_id, self._image_start_id, self._image_end_id = ids.values()
        eot = self.tokenizer.convert_tokens_to_ids(EOT)
        if eot is not None and eot != self.tokenizer.unk_token_id:
            self.config.eot_token_id = eot
        # the vision tower, whose output fills the images' pads in prompt order
        self.media = (MediaIntake(
            "image", vision_encoder(), self._image_pad_id, self._image_intake,
            sentinels=(self._image_start_id, self._image_end_id),
        ),)
        if self._image_pad_id != self.config.image_token_id:
            raise ValueError(
                f"tokenizer's {IMAGE_PAD} is {self._image_pad_id}, config's image "
                f"token {self.config.image_token_id}"
            )
        self._bos_id = self.tokenizer.bos_token_id
        self._processor = self._read_processor_config()

    def _read_processor_config(self) -> dict:
        """`preprocess_image`'s arguments: the patch geometry is the tower's,
        and the token cap the processor's, 4096 where it sets none. A
        ``processor_config.json`` key that disagrees with what intake builds
        in, or that it does not read, is refused."""
        vision = self.vision_config
        sizes = {
            "patch_size": vision.patch_size,
            "merge_size": vision.merge_size,
            "temporal_patch_size": vision.patch_temporal,
        }
        path = Path(self.local_dir) / "processor_config.json"
        raw = json.loads(path.read_text()) if path.exists() else {}
        # under "image_processor", or flat
        image = raw.get("image_processor", raw)
        ours = {**_IMAGE_PROCESSOR, **sizes}
        for key, value in image.items():
            # the token cap is read below; the others name the HF classes, not a setting
            if key in ("max_image_tokens", "processor_class", "auto_map"):
                continue
            if key not in ours:
                raise ValueError(f"processor_config.json's {key} is not one this port reads")
            if value != ours[key]:
                raise ValueError(f"processor_config.json's {key} is {value}, this port's {ours[key]}")
        return {**sizes, "max_tokens": image.get("max_image_tokens", 4096)}

    # -----------------------------------------------------------------------
    # Resources
    # -----------------------------------------------------------------------

    def rebuild_policies(self) -> dict[str, RebuildPolicy]:
        # not yet dropped: no drop and rebuild has run through its sliding-window KV pool
        return {}

    def get_node_precision(self, node_name: str) -> NodePrecision:
        """bf16 under bf16 autocast, as the model has served; the vision
        tower's rotary frequencies stay fp32 (``keep_fp32``)."""
        fp32 = ("model.rotary_emb",) if node_name == "vision_encoder" else ()
        return NodePrecision(torch.bfloat16, fp32_modules=fp32, autocast=True)

    def get_node_resources(self) -> list[NodeResourceSpec]:
        cfg = self.config
        vision = self.vision_config
        # Segments a captured block-loop replay plans under each label
        # (windows, frames). Every replay plans for this many, so it is sized
        # to real prompts rather than the worst case: the top bucket's patches
        # in whole windows, four times over for partial edge windows and
        # several images. A step with more runs the block loop eagerly
        # (`PackedBlockLoopEncoder._fits_capture`); YAML can raise it.
        from mstar.model.muse.submodules import VisionEncoderSubmodule

        top_bucket = VisionEncoderSubmodule.BLOCK_LOOP_PATCH_BUCKETS[-1]
        max_segments = 4 * (top_bucket // vision.window_patches ** 2)
        # each layer of the stack is the cache's layer at its stack index; the cache keeps
        # only the window of the ones the sliding attention runs
        sliding = tuple(i for i, s in enumerate(cfg.is_sliding) if s)
        return [
            KVSpec(
                resource_key=KV_CACHE, nodes={"LLM"},
                config=PagedKVConfig(
                    num_layers=cfg.num_hidden_layers,
                    num_kv_heads=cfg.num_key_value_heads,
                    head_dim=cfg.head_dim,
                    max_seq_len=cfg.max_position_embeddings,
                    num_qo_heads=cfg.num_attention_heads,
                ),
            ),
            AttentionSpec(
                resource_key=ATTN_SLIDING, nodes={"LLM"},
                config=AttentionConfig(
                    kv_cache=KV_CACHE, sliding_window=cfg.sliding_window, layers=sliding,
                    sm_scale=cfg.attn_scale, splits=(MIXED_SPLIT,),
                ),
            ),
            AttentionSpec(
                resource_key=ATTN_FULL, nodes={"LLM"},
                config=AttentionConfig(
                    kv_cache=KV_CACHE, sm_scale=cfg.attn_scale, splits=(MIXED_SPLIT,),
                ),
            ),
            PositionSpec(
                resource_key=ROPE, nodes={"LLM"},
                config=PositionConfig(kv_cache=KV_CACHE, rope_theta=cfg.rope_theta),
            ),
            self._sampler_spec(cfg.vocab_size),
            RaggedAttentionSpec(
                resource_key=VISION_ATTN, nodes={"vision_encoder"},
                config=RaggedAttentionConfig(
                    num_qo_heads=vision.num_attention_heads,
                    num_kv_heads=vision.num_attention_heads,
                    head_dim=vision.head_dim,
                    max_segments_per_step=max_segments,
                ),
            ),
        ]

    # -----------------------------------------------------------------------
    # I/O
    # -----------------------------------------------------------------------

    def _encode(self, text: str) -> torch.Tensor:
        """The rendered template opens with BOS; the tokenizer's own
        post-processor would add a second on the short-prompt path."""
        ids = encode_ids(self.tokenizer, text)
        if len(ids) >= 2 and ids[0] == ids[1] == self._bos_id:
            ids = ids[1:]
        return torch.tensor(ids, dtype=torch.long)

    def request_kwargs(self) -> frozenset[str]:
        return super().request_kwargs() | {"reasoning_strength", "reasoning_effort", "current_date"}

    def render_prompt(self, parts: list[PromptPart], **kwargs) -> str:
        template_kwargs = {}
        enable_thinking = kwargs.get("enable_thinking")
        if enable_thinking is not None and not isinstance(enable_thinking, bool):
            raise ValueError(f"enable_thinking must be a boolean; got {enable_thinking!r}")
        if kwargs.get("current_date") is not None and not isinstance(kwargs["current_date"], str):
            raise ValueError(f"current_date must be a string; got {kwargs['current_date']!r}")
        strength = kwargs.get("reasoning_strength") or kwargs.get("reasoning_effort")
        if strength is None and enable_thinking is False:
            # the chat adapters' switch: the template has no off, only "low"
            strength = "low"
        if strength is not None:
            if strength not in _REASONING_STRENGTHS:
                raise ValueError(
                    f"{self.NAME}'s reasoning strength is one of {_REASONING_STRENGTHS}, "
                    f"got {strength!r}"
                )
            template_kwargs["reasoning_strength"] = strength
        if kwargs.get("current_date") is not None:
            template_kwargs["current_date"] = kwargs["current_date"]
        try:
            return self.tokenizer.apply_chat_template(
                messages_from_parts(parts),
                tokenize=False,
                add_generation_prompt=True,
                **template_kwargs,
            )
        except TemplateError as exc:
            raise ValueError(f"Muse Glimmer's chat template refused the chat: {exc}") from exc

    def _prompt_ids(
        self, parts: list[PromptPart], raw: dict[str, list[torch.Tensor]], **kwargs,
    ) -> torch.Tensor:
        """Each attachment's placeholder (an image's ``<|patch|>``) is the
        template's; intake expands it between its sentinels, as the reference
        processor does."""
        return self._encode(self.render_prompt(parts, **kwargs))

    def _image_intake(self, image: torch.Tensor, metadata: dict) -> PreparedMedia:
        pixels, grid = preprocess_image(image, **self._processor)
        grid = torch.tensor(grid, dtype=torch.long)
        return PreparedMedia(
            {"pixel_values": pixels}, [int(grid.prod()) // self._processor["merge_size"] ** 2], [grid],
        )

    # -----------------------------------------------------------------------
    # Submodules
    # -----------------------------------------------------------------------

    def _create_submodule(
        self, node_name: str, device: str, precision: NodePrecision, tp_group,
    ) -> NodeSubmodule | None:
        from mstar.model.muse import weight_loader
        from mstar.model.muse.submodules import (
            LLMSubmodule,
            VisionEncoderSubmodule,
        )

        if node_name not in ("LLM", "vision_encoder"):
            return None
        weights_dir = self._resolve_weights()
        if node_name == "vision_encoder":
            from mstar.model.muse.components.vision import MuseGlimmerVisionModel

            tower = self._build(lambda: MuseGlimmerVisionModel(self.vision_config), precision, device, "model")
            weight_loader.load_vision_weights(tower, weights_dir, device=device)
            tower.requires_grad_(False).eval()
            logger.info("Loaded Muse Glimmer vision encoder onto %s", device)
            return VisionEncoderSubmodule(
                tower, self.vision_config, self.encoder(node_name).output,
            )

        from mstar.model.muse.components.text import MuseGlimmerForCausalLM

        model = self._build(lambda: MuseGlimmerForCausalLM(self.config, tp_group), precision, device, "model")
        weight_loader.load_text_weights(model, weights_dir, device=device)
        model.requires_grad_(False).eval()
        logger.info("Loaded Muse Glimmer LLM onto %s", device)
        return LLMSubmodule(model, self.config, self.encoders)
