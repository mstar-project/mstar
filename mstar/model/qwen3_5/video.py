"""Qwen3.5 video input: frame sampling, timestamps and the prompt layout.

Mirrors transformers' ``Qwen3VLProcessor`` / ``Qwen3VLVideoProcessor``, which
Qwen3.5 checkpoints name. Each temporal group of ``temporal_patch_size`` frames
renders as ``<{t:.1f} seconds><|vision_start|><|video_pad|>*n<|vision_end|>``.
The processor decides whether to retain the chat template's outer sentinels.
Only the pads are vision tokens: timestamps and every sentinel
take text positions, and each group is placed in MRoPE like a one-frame image.

Kept free of engine imports so the parts that must match transformers can be
tested without Triton.
"""
from __future__ import annotations

import os
from collections.abc import Sequence
from typing import NamedTuple

import torch

from mstar.model.media_limits import VideoBudget, decoding_upload, torchcodec_unavailable


class SampledVideo(NamedTuple):
    """What ``load_video`` hands ``process_prompt``: the sampled frames only."""

    # (frames, C, H, W) uint8 RGB, as transformers' torchcodec reader returns
    frames: torch.Tensor
    # `transformers.video_utils.VideoMetadata` fields, wire-safe
    metadata: dict


class ProcessedVideo(NamedTuple):
    """One video as the vision walk takes it."""

    # (t * h * w, C * temporal_patch_size * patch_size ** 2), as the processor packs it
    pixel_values: torch.Tensor
    # (3,): t temporal groups of an h x w patch grid
    grid: torch.Tensor
    # seconds per temporal group, written into the prompt before each group
    timestamps: list[float]


def sample_video(path: str, video_processor, name: str = "Qwen3.5") -> SampledVideo:
    """Decode the frames the checkpoint's video processor would sample.

    The same call transformers makes for a video path: torchcodec on the host
    (``seek_mode="exact"``), indices from the processor's own
    ``sample_frames`` (``fps`` per second; Qwen's clamped to ``[min_frames,
    max_frames]``, GLM-5.3-Flash's with no floor), and only those frames
    decoded; a video it samples no frame from is refused first. Not on the
    GPU: NVDEC's colour conversion need not match FFmpeg's, and there is no
    fallback decoder for the same reason. ``name`` names the model in errors.
    """
    # transformers' loader fetches URLs itself; the API server has already
    # resolved every attachment to a local file
    if not os.path.isfile(path):
        raise ValueError(f"{name} video input {path!r} is not a local file")
    try:
        from transformers.video_utils import load_video
    except ImportError as exc:
        raise RuntimeError(f"{name} video input needs transformers: {exc}") from exc
    if reason := torchcodec_unavailable():
        raise RuntimeError(
            f"{name} video input needs torchcodec with FFmpeg, the decoder "
            f"transformers uses; {reason}"
        )

    from mstar.model.components.media_io import video_metadata_dict

    budget = VideoBudget(bytes_per_pixel=3)

    def sampler(metadata, **kwargs):
        indices = video_processor.sample_frames(
            metadata, num_frames=video_processor.num_frames, fps=video_processor.fps, **kwargs,
        )
        # transformers samples from the header before decoding, so the cap
        # holds before any frame is in memory
        if not (metadata.height and metadata.width):
            raise ValueError(f"{name} video {path!r} has no frame size in its header")
        if len(indices) == 0:
            # a processor may sample none: GLM-5.3-Flash's from a video under 1 / fps seconds, any
            # processor's from a header of zero frames
            raise ValueError(f"{name} video {path!r} is too short: the processor samples no frame from it")
        budget.add(metadata.height, metadata.width, len(indices))
        return indices

    with decoding_upload(path, "the video"):
        frames, metadata = load_video(path, backend="torchcodec", sample_indices_fn=sampler)
    return SampledVideo(frames, video_metadata_dict(metadata))


def group_timestamps(
    frames_indices: Sequence[int], fps: float | None, temporal_patch_size: int,
) -> list[float]:
    """Seconds per temporal group: the mean of its first and last frame's time.

    ``Qwen3VLProcessor._calculate_timestamps``, including its padding of an
    uneven tail with the last index (the patchifier repeats the last frame
    the same way) and its 24 fps fallback.
    """
    fps = 24 if fps is None else fps
    # plain ints: transformers samples numpy, and these become prompt metadata
    indices = [int(i) for i in frames_indices]
    if pad := -len(indices) % temporal_patch_size:
        indices += [indices[-1]] * pad
    times = [i / fps for i in indices]
    return [
        (times[i] + times[i + temporal_patch_size - 1]) / 2
        for i in range(0, len(times), temporal_patch_size)
    ]


def expand_video_pads(text: str, processor, timestamps: Sequence[Sequence[float]]) -> str:
    """Write one pad per temporal group. `expand_media_pads` expands it to the group's tokens later.

    Qwen3VLProcessor keeps the template's outer video sentinels in transformers 5.17
    and removes them in 5.27. Delegate that choice without preprocessing any pixels.
    """
    pad = processor.video_token
    count = text.count(pad)
    if count != len(timestamps):
        raise ValueError(f"the rendered prompt has {count} video placeholders for {len(timestamps)} videos")
    group = processor.vision_start_token + pad + processor.vision_end_token
    replacements = ["".join(f"<{t:.1f} seconds>{group}" for t in times) for times in timestamps]
    (expanded,), _ = processor.get_text_with_replacements([text], videos_replacements=replacements)
    return expanded
