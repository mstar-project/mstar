"""GLM-5.3-Flash's vision_encoder node: the ViT over every image and video frame group of a step, packed.

The node runs on the VLM scaffold's media walk (``prefill_vision``): it reads ``pixel_values``, byte patches the
checkpoint's processors cut, and sends the LLM ``vision_embeds``, one row per ``<|image|>`` pad of the prompt in
prompt order. Each image, and each two-frame group of a video, is its own attention segment.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from mstar.communication.tensors import NameToTensorList
from mstar.conductor.request_info import CurrentForwardPassInfo
from mstar.engine.state import ArrayStep, SubmoduleStep, kernel_setting
from mstar.model.components.block_loop_encoder import PackedBlockLoopEncoder
from mstar.model.components.qwen3_vit import vision_position_ids, vision_seq_lengths
from mstar.model.glm5_next.config import VISION_TOKENS, Glm5NextVisionConfig
from mstar.model.keys import VISION_ATTN
from mstar.model.multimodal import BytePatchNormalizer, normalize_byte_patches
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
    # The tower is built bf16 and runs without autocast (`Glm5NextModel.get_node_precision`), where the engine
    # hands a region float32 buffers: the block loop's hold what `embed` hands it.
    BLOCK_LOOP_DTYPE = torch.bfloat16

    # the processors' smallest run, ``min_image_tokens``
    MIN_RUN_TOKENS = 16

    def __init__(
        self, model: torch.nn.Module, config: Glm5NextVisionConfig, output: str,
        pixel_normalizer: BytePatchNormalizer,
    ):
        super().__init__(model, config, output)
        # turns byte patches into the processor's normalized pixels; on the tower's device already, so no step
        # copies it there
        self._pixel_normalizer = pixel_normalizer

    @classmethod
    def max_segments(cls, config: Glm5NextVisionConfig) -> int:
        """Segments a captured block loop's plan holds: the top bucket's patches in runs of the smallest image. A
        video's frame groups may be smaller; a step with more segments runs the block loop eagerly
        (`PackedBlockLoopEncoder._fits_capture`)."""
        return cls.BLOCK_LOOP_PATCH_BUCKETS[-1] // (cls.MIN_RUN_TOKENS * config.spatial_merge_size ** 2)

    def bind_state(self, handles: Mapping[str, Any]) -> None:
        self.vision = handles[VISION_TOKENS]

    def _declare(
        self, rows: Sequence[tuple[Any, Mapping[str, Sequence[int]]]], attention: bool = True,
    ) -> SubmoduleStep:
        """Each row's segments, and the tower's attention as a step of ``VISION_TOKENS`` (none when the replayed
        block loop's region declares it)."""
        state = {VISION_TOKENS: ArrayStep()} if attention else {}
        return SubmoduleStep(segments=super()._declare(rows).segments, state=state)

    def max_segments_per_step(self) -> int:
        """The ceiling in effect, a YAML override of ``max_segments`` included."""
        return kernel_setting(self.vision, VISION_ATTN, "max_segments_per_step")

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
        out["pixel_values"] = normalize_byte_patches(out["pixel_values"], self._pixel_normalizer)
        return out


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
