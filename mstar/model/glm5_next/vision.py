"""GLM-5.3-Flash's vision_encoder node: the ViT over every image and video frame group of a step, packed.

The node runs on the VLM scaffold's media walk (``prefill_vision``): it reads ``pixel_values``, byte patches the
checkpoint's processors cut, and sends the LLM ``vision_embeds``, one row per ``<|image|>`` pad of the prompt in
prompt order. Each image, and each two-frame group of a video, is its own attention segment.
"""
from __future__ import annotations

from typing import Any

import torch

from mstar.communication.tensors import NameToTensorList
from mstar.conductor.request_info import CurrentForwardPassInfo
from mstar.model.components.block_loop_encoder import PackedBlockLoopEncoder
from mstar.model.components.qwen3_vit import vision_position_ids, vision_seq_lengths
from mstar.model.glm5_next.config import Glm5NextVisionConfig
from mstar.model.submodule_base import ModelInputsFromEngine, NodeInputs


class Glm5NextVisionEncoderSubmodule(PackedBlockLoopEncoder):
    """The tower's block loop replays as a captured region per patch bucket; the patch embed and the merge and
    projector run eagerly around it. A step's requests pack into one replay (`PackedBlockLoopEncoder`)."""

    # A replay's patch counts. An image of the processor's default 8000-token budget is 32000 patches, past the
    # top one, so it runs the block loop eagerly.
    BLOCK_LOOP_PATCH_BUCKETS = [256, 512, 1024, 2048, 4096, 8192, 16384]
    # Requests per step: their patches and position ids pack by concatenation, and the output is cut back apart
    # by `spatial_merge_size`.
    MAX_BATCH_SIZE = 8
    # Eager outside the captured block loop; the engine's compile of the whole forward would guard on each
    # step's request count.
    disable_torch_compile = True

    # the processors' smallest run, ``min_image_tokens``
    MIN_RUN_TOKENS = 16

    def __init__(
        self, model: torch.nn.Module, config: Glm5NextVisionConfig, output: str,
        pixel_normalizer: tuple[torch.Tensor, torch.Tensor],
    ):
        super().__init__(model, config, output)
        # per-column (mean, std) that turn byte patches into the processor's normalized pixels
        self._pixel_normalizer = pixel_normalizer

    @classmethod
    def max_segments(cls, config: Glm5NextVisionConfig) -> int:
        """Segments a captured block loop's plan holds: the top bucket's patches in runs of the smallest image. A
        video's frame groups may be smaller; a step with more segments runs the block loop eagerly
        (`PackedBlockLoopEncoder._fits_capture`)."""
        return cls.BLOCK_LOOP_PATCH_BUCKETS[-1] // (cls.MIN_RUN_TOKENS * config.spatial_merge_size ** 2)

    def prepare_inputs(
        self,
        graph_walk: str,
        fwd_info: CurrentForwardPassInfo,
        inputs: NameToTensorList,
        **kwargs: Any,
    ) -> NodeInputs:
        # a video's runs are its frame groups, each a one-frame grid
        grid = self.grids(fwd_info)
        patches = sum(t * h * w for t, h, w in grid)
        pixels = torch.cat(inputs["pixel_values"], dim=0)
        if pixels.shape[0] != patches:
            # fails this request alone, before a replay would read past its patches
            raise ValueError(f"{pixels.shape[0]} vision patches for the layout's {patches}")
        return NodeInputs(
            input_seq_len=patches,
            tensor_inputs={
                "pixel_values": pixels,
                # host values from the layout; `preprocess` packs and uploads them
                "position_ids": vision_position_ids(grid, self.config.spatial_merge_size),
            },
            # each image and frame group attends to itself alone
            resource_step_info={"main": vision_seq_lengths(grid)},
        )

    def preprocess(
        self,
        graph_walk: str,
        engine_inputs: ModelInputsFromEngine,
        inputs: list[NodeInputs],
    ) -> dict[str, Any]:
        out = super().preprocess(graph_walk, engine_inputs, inputs)
        out["pixel_values"] = self._normalize(out["pixel_values"])
        return out

    def _normalize(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Byte patches to the processor's float pixels, ``(x - mean) / std`` per column, which is its fused
        rescale and normalize element for element."""
        if pixel_values.dtype != torch.uint8:
            # the intake ships bytes; anything else would skip normalization
            raise ValueError(f"vision patches must be uint8, got {pixel_values.dtype}")
        mean, std = self._pixel_normalizer
        if mean.device != pixel_values.device:
            mean, std = mean.to(pixel_values.device), std.to(pixel_values.device)
            self._pixel_normalizer = (mean, std)
        return (pixel_values.to(torch.float32) - mean) / std


def pixel_normalizer(processor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-column mean and std of byte patches from ``processor`` (the checkpoint's image processor):
    ``mean / rescale`` and ``std / rescale``, a patch's columns being channel-major (C x T x P x P)."""
    scale = 1.0 / processor.rescale_factor
    mean = torch.tensor(processor.image_mean) * scale
    std = torch.tensor(processor.image_std) * scale
    per_channel = processor.temporal_patch_size * processor.patch_size ** 2
    return mean.repeat_interleave(per_channel), std.repeat_interleave(per_channel)


def video_frames_text(timestamps: list[float], image_pad: str) -> str:
    """A video's frame groups as the checkpoint's processor writes them inside ``<|begin_of_video|>`` and
    ``<|end_of_video|>``: each group one ``image_pad``, which intake expands to the group's tokens, between the
    image sentinels, then its time."""
    return "".join(f"<|begin_of_image|>{image_pad}<|end_of_image|>{t:.1f} seconds" for t in timestamps)


def frame_group_timestamps(frames_indices: list[int], fps: float | None, groups: int) -> list[float]:
    """Seconds per frame group, as ``Glm5NextProcessor.replace_video_token`` takes them: every second sampled
    frame's time, the first ``groups`` of them, the last repeated if they run short; 24 fps when the video's is
    unknown."""
    fps = 24 if fps is None else fps
    times = [int(i) / fps for i in frames_indices][::2][:groups]
    while len(times) < groups:
        times.append(times[-1] if times else 0)
    return times
