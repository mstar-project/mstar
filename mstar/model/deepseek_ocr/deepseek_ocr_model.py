"""DeepSeek-OCR and Unlimited-OCR: page images in, text out, on the shared VLM scaffold and the state contract.

Two nodes: ``vision_encoder`` (DeepEncoder: SAM-B + CLIP-L + projector) turns
a request's image views into the rows of its ``<image>`` tokens, and ``LLM``
(a DeepSeek-V2 MoE decoder with plain attention, a `DeclaredTokenDecoder`)
splices them in and prefills the prompt as one row, then decodes. The views
are cut on the API server, as the model card's ``infer`` cuts them; see
``preprocessing``. The decoder's KV cache and sampler are declared in
`declare_state`; DeepEncoder keeps nothing between steps.

Unlimited-OCR (``baidu/Unlimited-OCR``) is the same network trained further,
whose decoder attends with R-SWA: a generated token sees the whole prompt and
the last ``sliding_window`` tokens (its read's `Window` with ``prompt``). Its
prompts put no newline after ``<image>``, a page takes up to 32 tiles, and a
request of several pages is its ``infer_multi``: one 1024 px view a page.
"""

import dataclasses
from itertools import chain
from typing import Any

import torch

from mstar.engine.precision import NodePrecision, materialize
from mstar.engine.state import Array, Attend, Causal, KVEntry, Positions, Read, Rope, Sampler, Window
from mstar.model.base import ProcessPromptOutput, TensorAndMetadata
from mstar.model.deepseek_ocr.config import ATTN, IMAGE_TOKEN, MODES, DeepseekOCRConfig
from mstar.model.deepseek_ocr.preprocessing import image_views, num_image_tokens, to_pil
from mstar.model.keys import KV_CACHE, SAMPLER
from mstar.model.multimodal import MediaEncoder, PromptPart
from mstar.model.multimodal_decoder import MIXED_SPLIT, DeclaredDecoderModel, MediaIntake, PreparedMedia
from mstar.model.submodule_base import NodeSubmodule

TEXT_WEIGHTS = ("model.embed_tokens.", "model.layers.", "model.norm.", "lm_head.")
VISION_WEIGHTS = ("model.sam_model.", "model.vision_model.", "model.projector.",
                  "model.image_newline", "model.view_seperator")
# room for the BOS and an OCR instruction ("Free OCR.", the grounding prompts) beside the image
PROMPT_TEXT_ROOM = 64
# Unlimited-OCR's ``infer`` tiles a page up to 32 times (``dynamic_preprocess``'s default)
UNLIMITED_MAX_CROPS = 32
# An image's loader metadata key marking it one page of several (`intake`). It rides on
# ``input_metadata`` since that is what `MediaIntake` hands each image's `_image_intake`
# beside the image, which is cut alone and can't count the request's images.
_PAGE_OF_MANY = "deepseek_ocr.page_of_many"


class DeepseekOCRModel(DeclaredDecoderModel):
    NAME = "DeepSeek-OCR"
    METADATA_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
    # The API server cuts a page's views with PIL (~100 ms a page, the GIL released);
    # one page at a time, that capped c=64 at 4.3 pages/s with the encoder starved.
    # process_prompt reads only its request and state set in __init__.
    PREPROCESS_PARALLEL = True

    def __init__(
        self, model_path_hf: str, cache_dir: str | None = None, max_seq_len: int | None = None,
        image_mode: str = "gundam", max_crops: int | None = None, **kwargs,
    ):
        super().__init__(model_path_hf, cache_dir)
        self.full_config = DeepseekOCRConfig.from_json(f"{self.local_dir}/config.json")
        text = self.full_config.text
        self.unlimited = self.full_config.unlimited
        if self.unlimited:
            self.NAME = "Unlimited-OCR"
        if image_mode not in MODES:
            raise ValueError(f"image_mode must be one of {sorted(MODES)}, got {image_mode!r}")
        mode = MODES[image_mode]
        if max_crops is not None:
            if not mode.crop_mode:
                raise ValueError(f"max_crops caps gundam's tiles; image_mode {image_mode!r} cuts none")
            if type(max_crops) is not int:
                raise ValueError(f"max_crops must be an int, got {max_crops!r}")
            mode = dataclasses.replace(mode, max_crops=max_crops)
        elif self.unlimited and mode.crop_mode:
            mode = dataclasses.replace(mode, max_crops=UNLIMITED_MAX_CROPS)
        self.image_mode = mode
        # Unlimited-OCR's ``infer_multi``: each page of a request of several is one 1024 px
        # view, the base mode's, whatever mode a single image is read in
        self.page_mode = MODES["base"] if self.unlimited else None
        limit = text.max_position_embeddings
        self.max_seq_len = limit if max_seq_len is None else max_seq_len
        if type(self.max_seq_len) is not int or not 0 < self.max_seq_len <= limit:
            raise ValueError(f"max_seq_len must be in 1..{limit}")

        # Not AutoTokenizer: it reads config.json, whose auto_map asks to run
        # the checkpoint's remote code.
        from transformers import PreTrainedTokenizerFast

        self.tokenizer = PreTrainedTokenizerFast.from_pretrained(self.local_dir)
        # a fine-tune may set the tokenizer's EOS apart from the config's
        eos = self.tokenizer.eos_token_id
        self.config = dataclasses.replace(text, extra_stop_token_ids=() if eos is None else (eos,))
        self.image_token_id = self.tokenizer.convert_tokens_to_ids(IMAGE_TOKEN)
        # one input per view size: an image smaller than a tile has no tiles
        encoder = MediaEncoder("vision", "vision_encoder", ("global_views", "tiles"), "vision_embeds")
        self.media = (MediaIntake("image", encoder, self.image_token_id, self._image_intake),)
        # The model cards decode greedily. DeepSeek-OCR ships no generation_config;
        # Unlimited-OCR's asks for an n-gram ban (no_repeat_ngram_size 35 over the last
        # 128 tokens), which M* doesn't have yet, so it decodes greedily without one.
        self.sampling_defaults = {"temperature": 0.0, **self.sampling_defaults}

    # ------------------------------------------------------------------
    # state

    def declare_state(self) -> list[Array | Sampler]:
        config, nodes = self.config, {"LLM"}
        # Unlimited-OCR's R-SWA: a token sees the prompt beside its window
        mask = Causal() if config.sliding_window is None else Window(config.sliding_window, prompt=True)
        return [
            Array(
                KV_CACHE, nodes=nodes, layers=frozenset(range(config.num_hidden_layers)),
                entry=KVEntry(heads=config.num_key_value_heads, head_dim=config.head_dim),
                max_len=self.max_seq_len,
                # Llama's rotate-half RoPE over the whole head, unscaled. The reference rotates with a bf16
                # cos/sin table (its rotary embedding casts it to the activations' dtype).
                positions=Positions(rope=Rope(
                    theta=config.rope_theta, rotary_dim=config.head_dim, table_dtype=torch.bfloat16,
                )),
                reads={ATTN: Read(mask=mask, op=Attend(q_heads=config.num_attention_heads))},
            ),
            Sampler(
                SAMPLER, nodes=nodes, vocab_size=config.vocab_size, penalty=True,
                min_p=self._sampler_spec(config.vocab_size).enable_min_p,
            ),
        ]

    def kernel_settings(self) -> dict[str, dict[str, Any]]:
        return {ATTN: {"splits": (MIXED_SPLIT,)}}

    def get_max_output_tokens(self, **model_kwargs):
        # Unlimited-OCR reads documents of many pages in one reply
        return model_kwargs.get("max_output_tokens", 8192 if self.unlimited else 4096)

    def rebuild_policies(self):
        # A prompt window can't run a rebuild's prefill of the replies, several queries
        # past the prompt (`Window.prompt`), so Unlimited-OCR never drops a request.
        return {} if self.unlimited else super().rebuild_policies()

    # ------------------------------------------------------------------
    # weights

    def _resolve_weights(self) -> str:
        """The files the loader reads (`iter_safetensors_shards`): the shards the index
        names, or ``model.safetensors`` where there is no index, and the metadata.
        Unlimited-OCR's repo also holds its weights a second time as ``model.safetensors``
        (6.7 GB), a demo GIF and an SGLang wheel."""
        import json
        from pathlib import Path

        if Path(self.model_path_hf).is_dir():
            return self.model_path_hf
        from huggingface_hub import hf_hub_download, snapshot_download
        from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

        index = "model.safetensors.index.json"
        try:
            weight_map = json.loads(Path(hf_hub_download(
                self.model_path_hf, index, cache_dir=self.cache_dir,
            )).read_text())["weight_map"]
            shards = sorted(set(weight_map.values()))
        except EntryNotFoundError as e:
            if isinstance(e, LocalEntryNotFoundError):
                # offline with no index cached: an unsharded checkpoint, if its weights are
                try:
                    hf_hub_download(self.model_path_hf, "model.safetensors", cache_dir=self.cache_dir,
                                    local_files_only=True)
                except LocalEntryNotFoundError:
                    raise e from None
            shards = ["model.safetensors"]
        return snapshot_download(
            repo_id=self.model_path_hf, cache_dir=self.cache_dir,
            allow_patterns=[*self.METADATA_FILES, index, *shards],
        )

    def get_node_precision(self, node_name: str) -> NodePrecision:
        """Both nodes in bf16 under bf16 autocast, as the model card's ``infer``
        runs and as the parity rows were measured: DeepEncoder's op order and
        its LayerNorms' dtypes follow the reference under autocast."""
        return NodePrecision(torch.bfloat16, autocast=True)

    def _create_submodule(
        self, node_name: str, device: str, precision: NodePrecision, tp_group,
    ) -> NodeSubmodule | None:
        if node_name not in ("LLM", "vision_encoder"):
            return None
        from mstar.model.deepseek_ocr.components.deepencoder import DeepEncoder
        from mstar.model.deepseek_ocr.components.language_model import DeepseekOCRLanguageModel
        from mstar.model.deepseek_ocr.submodules import DeepseekOCRLLMSubmodule, DeepseekOCRVisionSubmodule
        from mstar.model.loader import iter_safetensors_shards

        local_dir = self._resolve_weights()
        prefixes = TEXT_WEIGHTS if node_name == "LLM" else VISION_WEIGHTS
        weights = chain.from_iterable(
            iter_safetensors_shards(local_dir, device="cpu", prefix=prefix) for prefix in prefixes
        )
        # checkpoint names under ``model.`` drop it; ``lm_head`` has none
        weights = ((name.removeprefix("model."), tensor) for name, tensor in weights)
        if node_name == "vision_encoder":
            with torch.device("meta"):
                encoder = DeepEncoder(self.full_config.projector_input_dim, self.full_config.projector_dim)
            encoder = materialize(encoder, precision, device, at="encoder")
            _load_strict(encoder, weights, "DeepEncoder")
            return DeepseekOCRVisionSubmodule(
                encoder, self.encoder(node_name).output, view_sizes=self.view_sizes(),
            ).eval()
        with torch.device("meta"):
            language_model = DeepseekOCRLanguageModel(self.config, tp_group)
        language_model = materialize(language_model, precision, device, at="model")
        language_model.load_weights(weights)
        return DeepseekOCRLLMSubmodule(
            language_model.eval(), self.config, self.encoders, max_prompt_tokens=self.max_prompt_tokens(),
        ).eval()

    def view_sizes(self) -> tuple[int, ...]:
        """The side of every view this deployment cuts, each a capture region of the encoder:
        the mode's global view and tiles, and Unlimited-OCR's pages of a request of several."""
        mode = self.image_mode
        sizes = (mode.global_size, mode.image_size) if mode.crop_mode else (mode.global_size,)
        if self.page_mode is not None:
            sizes += (self.page_mode.global_size,)
        return tuple(sorted(set(sizes)))

    # ------------------------------------------------------------------
    # prompts

    def max_prompt_tokens(self) -> int:
        """An image prompt's tokens at most: the largest image the mode cuts,
        plus room for the BOS and a short instruction."""
        from mstar.model.deepseek_ocr.preprocessing import max_image_tokens

        return max_image_tokens(self.image_mode) + PROMPT_TEXT_ROOM

    def load_image(self, filepath: str, device: str) -> TensorAndMetadata:
        """The decoded RGB image, left uint8 ``(C, H, W)``: PIL cuts the views from bytes."""
        from mstar.model.media_limits import read_image

        return TensorAndMetadata(read_image(filepath, rgb=True))

    @staticmethod
    def render(
        parts: list[PromptPart], num_images: int, separator: str = "\n", pages_at_one: bool = False,
    ) -> str:
        """The prompt with ``<image>`` where each image goes.

        Text that places ``<image>`` itself is taken as written, but with
        ``pages_at_one`` a lone ``<image>`` before several images takes them
        all, as Unlimited-OCR's ``infer_multi`` reads ``<image>Multi page
        parsing.``. Otherwise the images lead, each as ``<image>`` and
        ``separator``, then the text, whatever order a chat sends its parts in:
        the model card's prompts (DeepSeek-OCR's ``<image>\\nFree OCR.``,
        Unlimited-OCR's ``<image>document parsing.`` with no separator), as
        vLLM places them. With the instruction before the page the model mostly
        loops (olmOCR-bench 33% against 75%).
        """
        text = "\n".join(p.text or "" for p in parts if p.modality == "text")
        if IMAGE_TOKEN in text:
            if pages_at_one and num_images > 1 and text.count(IMAGE_TOKEN) == 1:
                text = text.replace(IMAGE_TOKEN, IMAGE_TOKEN * num_images)
            return text.strip()
        return (f"{IMAGE_TOKEN}{separator}" * num_images + text).strip()

    def _prompt_ids(self, parts: list[PromptPart], raw: dict[str, list[torch.Tensor]], **kwargs) -> torch.Tensor:
        text = self.render(
            parts, len(raw.get("image", ())), "" if self.unlimited else "\n", pages_at_one=self.unlimited,
        )
        if not text:
            # with no image, the decoder would generate from BOS alone
            raise ValueError(f"{self.NAME} needs an image or text")
        # One call: ``<image>`` is an added token, so the text around it
        # encodes as the reference's per-piece encode does.
        ids = [self.config.bos_token_id, *self.tokenizer.encode(text, add_special_tokens=False)]
        return torch.tensor(ids, dtype=torch.long)

    def intake(self, prompt, input_modalities, tensors=None, prompt_parts=None, **kwargs):
        """Unlimited-OCR reads a request of several images as its ``infer_multi``
        reads a document: each page one view of ``page_mode``, no tiles."""
        pages = len((tensors or {}).get("image_inputs") or ())
        if self.page_mode is not None and pages > 1:
            loaded = dict(kwargs.get("input_metadata") or {})
            given = list(loaded.get("image_inputs") or ())
            loaded["image_inputs"] = [
                {**(given[i] if i < len(given) else {}), _PAGE_OF_MANY: True} for i in range(pages)
            ]
            kwargs["input_metadata"] = loaded
        return super().intake(prompt, input_modalities, tensors, prompt_parts, **kwargs)

    def _image_intake(self, image: torch.Tensor, metadata: dict) -> PreparedMedia:
        mode = self.page_mode if metadata.get(_PAGE_OF_MANY) else self.image_mode
        cut = image_views(to_pil(image), mode)
        inputs = {"global_views": cut.global_view}
        if cut.crops is not None:
            inputs["tiles"] = cut.crops
        tokens = num_image_tokens(mode, cut.cols, cut.rows)
        return PreparedMedia(inputs, [tokens], [(cut.cols, cut.rows)])

    def process_prompt(
        self, prompt, input_modalities, output_modalities, tensors=None, prompt_parts=None, **kwargs,
    ) -> ProcessPromptOutput:
        if output_modalities != ["text"]:
            raise ValueError(f"{self.NAME} produces text only")
        out = super().process_prompt(prompt, input_modalities, output_modalities, tensors, prompt_parts, **kwargs)
        length = out.new_input_tensors["text_inputs"][0].numel()
        max_output_tokens = self.get_max_output_tokens(**kwargs)
        if length + max_output_tokens > self.max_seq_len:
            raise ValueError(
                f"prompt ({length} tokens) + max_output_tokens ({max_output_tokens}) "
                f"exceeds max_seq_len ({self.max_seq_len})"
            )
        return out


def _load_strict(module: torch.nn.Module, weights, what: str) -> None:
    """Name-matched copy; raises on any parameter left unfilled."""
    params = dict(module.named_parameters())
    loaded = set()
    for name, tensor in weights:
        if name in params:
            params[name].data.copy_(tensor)
            loaded.add(name)
    missing = sorted(set(params) - loaded)
    if missing:
        raise RuntimeError(f"{what} left {len(missing)} parameter(s) unloaded, e.g. {missing[:5]}")
