"""Bounded video readers for qwen-omni-utils' ``fetch_video``."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

import torch

from mstar.model.media_limits import VideoBudget

# the readers that decode only the frames fetch_video samples
SAMPLED_READERS = ("decord", "torchcodec", "media_io")
_RESIZE_CHUNK_FRAMES = 8

_header_charged: ContextVar[bool] = ContextVar("qwen3_omni_video_header_charged", default=False)


@contextmanager
def header_charged(charged: bool):
    """Within this, the sampled readers may run only if ``charged``: the
    loader counted the frames they will decode, from the clip's header."""
    token = _header_charged.set(charged)
    try:
        yield
    finally:
        _header_charged.reset(token)


def _after_header_charge(reader):
    @wraps(reader)
    def read(ele: dict):
        if not _header_charged.get():
            # fetch_video catches this and decodes with its torchvision reader,
            # which install_budgeted_readers made read_video_whole_budgeted
            raise ValueError("no header frame count to check the sampled frames against")
        return reader(ele)

    read.mstar_after_header_charge = True
    return read


def read_video_media_io(ele: dict) -> tuple[torch.Tensor, dict, float]:
    """Sampled reader backed by :mod:`mstar.model.components.media_io` (PyAV)
    when torchcodec isn't available, so ``fetch_video`` still decodes only the
    sampled frames without duplicating its resize math."""
    from qwen_omni_utils.v2_5 import vision_process as vp

    from mstar.model.components.media_io import sample_video

    path = ele["video"]
    if path.startswith("file://"):
        path = path[len("file://"):]
    picked: dict = {}

    def choose(metadata: dict) -> list[int]:
        fps, total = metadata["average_fps"], metadata["num_frames"]
        start, end, total = vp.calculate_video_frame_range(ele, total, fps)
        nframes = vp.smart_nframes(ele, total_frames=total, video_fps=fps)
        indices = torch.linspace(start, end, nframes).round().long()
        picked["fps"] = fps
        picked["total"] = total
        picked["indices"] = indices
        picked["sample_fps"] = nframes / max(total, 1e-6) * fps
        return indices.tolist()

    video = sample_video(path, choose, on_frames=VideoBudget(bytes_per_pixel=15).add).data
    metadata = dict(
        fps=picked["fps"],
        frames_indices=picked["indices"],
        total_num_frames=picked["total"],
        video_backend="media_io",
    )
    return video, metadata, picked["sample_fps"]


class _ChunkedResizeFunctional:
    """Limit temporary resize buffers to eight video frames at a time."""

    def __init__(self, functional):
        self._functional = functional

    def __getattr__(self, name):
        return getattr(self._functional, name)

    def resize(self, img, size, *args, **kwargs):
        if not isinstance(img, torch.Tensor) or img.ndim != 4 or img.shape[0] <= _RESIZE_CHUNK_FRAMES:
            return self._functional.resize(img, size, *args, **kwargs)

        first = self._functional.resize(img[:_RESIZE_CHUNK_FRAMES], size, *args, **kwargs)
        out = torch.empty((img.shape[0], *first.shape[1:]), dtype=first.dtype, device=first.device)
        out[:_RESIZE_CHUNK_FRAMES] = first
        del first
        for start in range(_RESIZE_CHUNK_FRAMES, img.shape[0], _RESIZE_CHUNK_FRAMES):
            end = start + _RESIZE_CHUNK_FRAMES
            out[start:end] = self._functional.resize(img[start:end], size, *args, **kwargs)
        return out


class _ChunkedResizeTransforms:
    """Scope chunked resize to the transforms used by fetch_video."""

    mstar_chunked_resize = True

    def __init__(self, transforms_mod):
        self._transforms = transforms_mod
        self.functional = _ChunkedResizeFunctional(transforms_mod.functional)

    def __getattr__(self, name):
        return getattr(self._transforms, name)


def install_budgeted_readers(backends: dict, vision_process=None) -> None:
    """Bound every reader in qwen-omni-utils' ``VIDEO_READER_BACKENDS``.

    The whole-clip one becomes :func:`read_video_whole_budgeted`. The sampled
    ones decode their frames with no count of their own, so they run only
    inside ``header_charged(True)``; a clip whose header gives no frame count
    (an MKV or WebM without one) goes to the whole-clip reader instead.

    When torchcodec cannot decode video in this process, registers
    :func:`read_video_media_io` under ``"media_io"`` (and ``"torchcodec"``)
    and points ``vision_process.get_video_reader_backend`` at ``"media_io"``
    unless ``FORCE_QWENVL_VIDEO_READER`` overrides it. The selector patch is
    only needed when ``torchcodec`` is not installed; otherwise
    ``qwen-omni-utils`` already selects ``"torchcodec"``, which maps to
    :func:`read_video_media_io`.
    """
    import os

    from mstar.model.components.media_io import uses_torchcodec

    if vision_process is not None:
        transforms_mod = getattr(vision_process, "transforms", None)
        functional_mod = getattr(transforms_mod, "functional", None)
        if (
            functional_mod is not None
            and callable(getattr(functional_mod, "resize", None))
            and not getattr(transforms_mod, "mstar_chunked_resize", False)
        ):
            vision_process.transforms = _ChunkedResizeTransforms(transforms_mod)

    if backends.get("torchvision") is not read_video_whole_budgeted:
        backends["torchvision"] = read_video_whole_budgeted
    if not uses_torchcodec():
        if getattr(backends.get("media_io"), "__wrapped__", None) is not read_video_media_io:
            backends["media_io"] = _after_header_charge(read_video_media_io)
        if getattr(backends.get("torchcodec"), "__wrapped__", None) is not read_video_media_io:
            backends["torchcodec"] = _after_header_charge(read_video_media_io)
        if vision_process is not None:
            selector = getattr(vision_process, "get_video_reader_backend", None)
            if selector is not None and not getattr(selector, "mstar_media_io_backend", False):
                def _select_backend():
                    return os.environ.get("FORCE_QWENVL_VIDEO_READER") or "media_io"

                _select_backend.mstar_media_io_backend = True
                vision_process.get_video_reader_backend = _select_backend
    for name in SAMPLED_READERS:
        reader = backends.get(name)
        if reader is not None and not getattr(reader, "mstar_after_header_charge", False):
            backends[name] = _after_header_charge(reader)


def read_video_whole_budgeted(ele: dict) -> tuple[torch.Tensor, dict, float]:
    """Drop-in for qwen-omni-utils' torchvision reader, which ``fetch_video``
    falls back to when torchcodec or decord raises and which decodes the whole
    clip. Same frames (``torchvision.io.read_video`` decodes with PyAV too) and
    the same sampling, but every frame is counted as it is decoded: a header
    can understate the clip, so checking it first would not bound this.

    The original no longer runs at all from torchvision 0.27, which removed
    ``torchvision.io.read_video``."""
    import av
    from qwen_omni_utils.v2_5.vision_process import smart_nframes

    from mstar.model.components.media_io import _RgbConverter

    path = ele["video"]
    if path.startswith("file://"):
        path = path[len("file://"):]
    start, end = ele.get("video_start", 0.0), ele.get("video_end")
    # Decoded frames hold uint8 RGB (3 B/px). Only sampled frames also get a float32 copy (12 B/px).
    budget = VideoBudget(bytes_per_pixel=3)
    frames = []
    with av.open(path) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate) if stream.average_rate else 0.0
        rgb = _RgbConverter(stream.time_base)
        for frame in container.decode(stream):
            if frame.time is not None and frame.time < start:
                continue
            if end is not None and frame.time is not None and frame.time > end:
                break
            budget.add(frame.height, frame.width)
            frames.append(rgb.to_tensor(frame))
    if not frames:
        raise ValueError("no video frames could be decoded")
    total = len(frames)
    nframes = smart_nframes(ele, total_frames=total, video_fps=fps)
    idx = torch.linspace(0, total - 1, nframes).round().long()
    sampled = [frames[i] for i in idx.tolist()]
    for frame in sampled:
        budget.add(frame.shape[1], frame.shape[2], bytes_per_pixel=12)
    del frames
    video = torch.stack(sampled)
    metadata = dict(fps=fps, frames_indices=idx, total_num_frames=total, video_backend="torchvision")
    return video, metadata, nframes / max(total, 1e-6) * fps
