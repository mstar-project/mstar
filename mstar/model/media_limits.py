"""Decoded-size caps for request media.

A compressed image or video can be tiny on the wire and enormous once decoded
(a flat PNG compresses about 1000:1, a still video far more), so the loaders
check what a file will decode to, not how big it is. A refusal is a
``ValueError``, which the data worker answers with a 400, as is a file its
decoder can't read (:func:`decoding_upload`).

The caps hold for a whole request: while the data worker loads
a request's files inside :class:`RequestMediaBudget`, every check also counts
against what the request's other files use, whether finished or still loading.
"""
import errno
import os
import struct
import threading
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from typing import NamedTuple

import torch

from mstar.utils import cpus


def video_decode_threads() -> int:
    """FFmpeg threads for one video decode. torchcodec decodes single-threaded
    by default, which dominates a long clip's request latency; frame threading
    is bit-identical. Bounded by 8 and by the CPUs the process's plan leaves
    unpinned, as ``CpuPlan.png_threads`` is. The bound is per decode:
    concurrent decodes each start this many threads. Not tied to torch's
    intra-op pool: FFmpeg's threads are its own, and that pool is kept small
    for fork-join ops a decode doesn't run."""
    return min(8, cpus.plan().left)


# PIL's DecompressionBombWarning threshold (about 9459 x 9459 RGB)
DEFAULT_MAX_IMAGE_PIXELS = 89_478_485
DEFAULT_MAX_VIDEO_BYTES = 3 * (1 << 30)
# the least a decoded frame counts against the video cap
MIN_FRAME_BYTES = 64 * 64 * 3
DEFAULT_MAX_MEDIA_FILES = 16
# twice the transcription endpoint's 30 min upload cap, so one such upload fits
# whatever its decoded length rounds to
DEFAULT_MAX_AUDIO_SECONDS = 60 * 60
# torchvision decodes JPEG and WebP, Pillow the others; anything else is a 400
IMAGE_FORMATS = ("PNG", "JPEG", "WEBP", "GIF")
# a loader that decodes with Pillow also reads the other image types the API accepts
PILLOW_IMAGE_FORMATS = IMAGE_FORMATS + ("BMP", "TIFF")
# what Pillow's lazy EXIF parse raises on a malformed block; the image is then read as stored
_MALFORMED_EXIF = (SyntaxError, struct.error, ValueError, TypeError)


def _positive_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer; got {raw!r}")
    return value


def max_image_pixels() -> int:
    """``MSTAR_MAX_IMAGE_PIXELS``: pixels a request's images may decode to,
    summed over them."""
    return _positive_int_env("MSTAR_MAX_IMAGE_PIXELS", DEFAULT_MAX_IMAGE_PIXELS)


def largest_image_patches(image_processor) -> int:
    """The most patches one image makes: what the processor resizes the largest to, or fewer under a lower
    ``MSTAR_MAX_IMAGE_PIXELS``."""
    return min(image_processor.size["longest_edge"], max_image_pixels()) // image_processor.patch_size ** 2


def max_video_bytes() -> int:
    """``MSTAR_MAX_VIDEO_BYTES``: bytes allowed for decoded frames across a request's videos."""
    return _positive_int_env("MSTAR_MAX_VIDEO_BYTES", DEFAULT_MAX_VIDEO_BYTES)


def max_media_files() -> int:
    """``MSTAR_MAX_MEDIA_FILES``: images, audio clips and videos one request
    may attach, together."""
    return _positive_int_env("MSTAR_MAX_MEDIA_FILES", DEFAULT_MAX_MEDIA_FILES)


def max_audio_seconds() -> int:
    """``MSTAR_MAX_AUDIO_SECONDS``: seconds a request's audio clips may decode
    to, summed over them."""
    return _positive_int_env("MSTAR_MAX_AUDIO_SECONDS", DEFAULT_MAX_AUDIO_SECONDS)


def check_media_limits() -> None:
    """Read the limits once at startup: a bad value then stops the server,
    instead of turning every media request into a 400 that blames the client.

    Also lifts Pillow's own bomb check to the image limit, which it would
    otherwise apply first (at about 179M pixels) whatever the limit is.
    """
    from PIL import Image

    limit = max_image_pixels()
    if os.environ.get("MSTAR_MAX_VIDEO_PIXELS", "").strip():
        raise ValueError(
            "MSTAR_MAX_VIDEO_PIXELS was replaced by MSTAR_MAX_VIDEO_BYTES; "
            "set MSTAR_MAX_VIDEO_BYTES and unset MSTAR_MAX_VIDEO_PIXELS"
        )
    max_video_bytes()
    max_media_files()
    max_audio_seconds()
    if Image.MAX_IMAGE_PIXELS is not None and limit > Image.MAX_IMAGE_PIXELS:
        Image.MAX_IMAGE_PIXELS = limit


class _LoadingFile(NamedTuple):
    budget: "RequestMediaBudget"
    charges: dict[str, float]


_loading_file: ContextVar[_LoadingFile | None] = ContextVar("mstar_request_loading_file", default=None)


class RequestMediaBudget:
    """Holds one request's media to the caps together, not file by file, so
    many files in one request cannot multiply them; refuses more than
    ``max_media_files()`` files before any is decoded.

    The data worker loads each file inside :meth:`file`; the image, video and
    audio checks charge the request through it."""

    # kind: what the refusal calls its files, their unit, the env var
    _LIMITS = {
        "image": ("images", "pixels", "MSTAR_MAX_IMAGE_PIXELS"),
        "video": ("videos", "bytes", "MSTAR_MAX_VIDEO_BYTES"),
        "audio": ("audio clips", "seconds", "MSTAR_MAX_AUDIO_SECONDS"),
    }

    def __init__(self, num_files: int) -> None:
        limit = max_media_files()
        if num_files > limit:
            raise ValueError(
                f"the request attaches {num_files} media files; the limit is {limit} (MSTAR_MAX_MEDIA_FILES)"
            )
        self.limits = {"image": max_image_pixels(), "video": max_video_bytes(), "audio": max_audio_seconds()}
        self.used = dict.fromkeys(self.limits, 0)
        # one entry per file being loaded: files of a request may load at once
        self._loading: list[dict[str, float]] = []
        self._lock = threading.Lock()

    @contextmanager
    def file(self):
        """Load one file. It is charged the most any single check counted for
        it, so a header estimate and the decode after it are not added up."""
        charges = dict.fromkeys(self.limits, 0)
        with self._lock:
            self._loading.append(charges)
        token = _loading_file.set(_LoadingFile(self, charges))
        try:
            yield
        finally:
            _loading_file.reset(token)
            with self._lock:
                self._loading = [file for file in self._loading if file is not charges]
                for kind, amount in charges.items():
                    self.used[kind] += amount

    def charge(self, charges: dict[str, float], kind: str, amount: float) -> None:
        with self._lock:
            charges[kind] = max(charges[kind], amount)
            loading = sum(file[kind] for file in self._loading)
            if self.used[kind] + loading > self.limits[kind]:
                files, unit, env = self._LIMITS[kind]
                raise ValueError(
                    f"the request's {files} decode to more than {self.limits[kind]} {unit} together; "
                    f"send fewer or smaller files (the limit is {env})"
                )


def _charge_request(kind: str, amount: float) -> None:
    file = _loading_file.get()
    if file is not None:
        file.budget.charge(file.charges, kind, amount)


def check_file_counts(counts: dict[str, int], model_limits: dict[str, int]) -> None:
    """Refuse more files of a modality than the model takes
    (:meth:`mstar.model.base.Model.max_input_files`), before any is decoded."""
    for modality, limit in model_limits.items():
        count = counts.get(modality, 0)
        if count > limit:
            raise ValueError(
                f"the request attaches {count} {modality} files; this model takes at most {limit}"
            )


def torchcodec_unavailable() -> str | None:
    """Why torchcodec can't decode in this process, or None if it can."""
    try:
        import torchcodec
        import torchcodec.decoders  # noqa: F401
    except (ImportError, RuntimeError, OSError) as exc:
        # torchcodec 0.9 and earlier raise here when FFmpeg is missing
        return f"it failed to load: {exc}"
    # 0.16 imports without FFmpeg and fails only at decode (0.8 has no
    # ffmpeg_major_version, and has already raised above)
    if getattr(torchcodec, "ffmpeg_major_version", 0) is None:
        return "it found no FFmpeg shared libraries"
    return None


def _pyav_unavailable() -> str | None:
    try:
        import av  # noqa: F401
    except (ImportError, RuntimeError, OSError) as exc:
        return f"PyAV failed to load: {exc}"
    return None


def ffmpeg_unavailable(modality: str = "video") -> str | None:
    """Why no FFmpeg-backed decoder (torchcodec or PyAV) can decode ``modality``
    (``"audio"`` or ``"video"``) in this process, or None if one can."""
    from mstar.model.components import media_io

    if modality == "audio":
        if media_io.uses_torchcodec_audio():
            return None
        return _pyav_unavailable()
    if media_io.uses_torchcodec():
        return None
    reason = torchcodec_unavailable()
    pyav_reason = _pyav_unavailable()
    if pyav_reason is None:
        return None
    return reason or pyav_reason


class UndecodableMediaError(ValueError):
    """A request file its decoder refused: the client's error, a 400."""


# what Pillow raises for a damaged file, in its header or its pixels (its UnidentifiedImageError is an OSError)
_PILLOW_REFUSALS = (OSError, SyntaxError, IndexError, AssertionError, struct.error)


def _out_of_memory(exc: BaseException) -> bool:
    # torch's CPU allocator raises a plain RuntimeError; it and FFmpeg put
    # ENOMEM's text in the message
    return isinstance(exc, torch.OutOfMemoryError) or os.strerror(errno.ENOMEM) in str(exc)


def _ffmpeg_missing(ffmpeg: bool | str) -> bool:
    if not ffmpeg:
        return False
    return bool(ffmpeg_unavailable("video" if ffmpeg is True else ffmpeg))


@contextmanager
def decoding_upload(filepath: str, what: str, *, ffmpeg: bool | str = False):
    """Around a loader's decode call: the decoder refusing ``filepath`` is the
    client's error, raised as :class:`UndecodableMediaError`.

    Decoders raise RuntimeError (torchvision, torchcodec, libsndfile) or
    ``_PILLOW_REFUSALS`` for a file they can't read, but also for the server's own
    faults, which are re-raised: a failed allocation, an upload our cleanup
    removed and, with ``ffmpeg`` (``"audio"``, ``"video"``, or ``True`` for
    video), no working FFmpeg decoder for that modality.
    """
    try:
        yield
    except (RuntimeError, *_PILLOW_REFUSALS) as exc:
        if _out_of_memory(exc) or not os.path.exists(filepath) or _ffmpeg_missing(ffmpeg):
            raise
        # the decoder's message can name the server path
        raise UndecodableMediaError(
            f"could not decode {what}: the file is corrupt or truncated, or not a format this server reads"
        ) from exc


# libsndfile reports 2**63 - 1 frames for a FLAC whose STREAMINFO has no sample
# count (a stream written to a pipe); anything this large is "unknown"
UNKNOWN_FRAMES = 1 << 62
# frames per read while counting a file whose header gives no length
_COUNT_BLOCK_FRAMES = 4096
# bits a sample of each libsndfile subtype takes in the file; the file-size
# bound below uses the smallest (4, an ADPCM nibble) for any it does not list
_SUBTYPE_BITS = {
    "PCM_S8": 8,
    "PCM_U8": 8,
    "PCM_16": 16,
    "PCM_24": 24,
    "PCM_32": 32,
    "FLOAT": 32,
    "DOUBLE": 64,
    "ULAW": 8,
    "ALAW": 8,
}
_MIN_SAMPLE_BITS = 4


def probe_audio_seconds(filepath: str) -> float | None:
    """The duration an audio file's header declares, or None when it declares
    none (a sample count of 0 or libsndfile's "unknown" value) or neither
    soundfile nor the loaders' FFmpeg decoders (torchcodec, else PyAV) can
    read it."""
    try:
        import soundfile

        info = soundfile.info(filepath)
        if 0 < info.frames < UNKNOWN_FRAMES and info.samplerate:
            return info.frames / info.samplerate
    except Exception:  # noqa: BLE001, S110 -- not a libsndfile container: try FFmpeg
        pass
    try:
        from mstar.model.components import media_io

        seconds = media_io.audio_header(filepath).duration
        if seconds:
            return float(seconds)
    except Exception:  # noqa: BLE001, S110 -- unreadable: the model's loader reports it
        pass
    return None


def _count_audio_seconds(filepath: str) -> None:
    """Charge the request a libsndfile file's length counted as it decodes, for
    a header that gives none; refuses as soon as the count passes the limit,
    so the decode stops there.

    Reads fixed blocks and charges the frames counted so far after each. A
    header-less FLAC cannot seek past its last block, so libsndfile raises on
    the read that returns it; that block is charged whole, which can overstate
    the length by under one block (0.26 s at 16 kHz). A file libsndfile reads
    as empty (a WAV whose data chunk length is 0) is charged from its size at
    its subtype's sample width (4 bits for one not in the table), an upper
    bound, since a loader that reads to the end of the file decodes what
    libsndfile does not count.
    """
    try:
        import soundfile
    except ImportError:
        return
    try:
        with soundfile.SoundFile(filepath) as sound:
            channels = max(sound.channels, 1)
            rate = sound.samplerate
            bits = _SUBTYPE_BITS.get(sound.subtype, _MIN_SAMPLE_BITS)
            frames = 0
            while True:
                try:
                    block = sound.read(_COUNT_BLOCK_FRAMES, dtype="int16", always_2d=True)
                except RuntimeError:  # soundfile.LibsndfileError
                    # the end of a header-less FLAC (or damage the loader will report)
                    frames += _COUNT_BLOCK_FRAMES
                    _charge_request("audio", frames / rate)
                    return
                frames += len(block)
                _charge_request("audio", frames / rate)
                if len(block) < _COUNT_BLOCK_FRAMES:
                    break
            if frames == 0:
                _charge_request("audio", os.path.getsize(filepath) * 8 / (bits * channels) / rate)
    except (RuntimeError, OSError):  # soundfile.LibsndfileError, a file it cannot open
        return  # not a libsndfile container: the loader's decode is charged instead


def check_audio_duration(filepath: str) -> None:
    """Charge the request what an audio file's header declares, before the
    model's loader decodes it; a file whose header declares nothing is counted
    as it decodes (:func:`_count_audio_seconds`)."""
    seconds = probe_audio_seconds(filepath)
    if seconds is not None:
        _charge_request("audio", seconds)
    else:
        _count_audio_seconds(filepath)


def charge_decoded_audio(audio: torch.Tensor, sample_rate: int) -> None:
    """Charge the request the samples a loader returned, as seconds at
    ``sample_rate``; a file whose header understated its length or could not be
    read is counted here."""
    _charge_request("audio", audio.numel() / sample_rate)


def charge_decoded_image(image: torch.Tensor) -> None:
    """Hold an image that arrived decoded (``[C, H, W]``) to the cap a file's
    header is held to, and charge the request its pixels."""
    height, width = image.shape[-2:]
    limit = max_image_pixels()
    if width * height > limit:
        raise ValueError(f"image is {width}x{height} ({width * height} pixels); the limit is {limit} pixels")
    _charge_request("image", width * height)


#: Which modalities a request may send as ``raw_inputs`` (tensors instead of files),
#: each with its size check: the check refuses an input over the limit (for images,
#: MSTAR_MAX_IMAGE_PIXELS) and counts it toward the request's total, as reading a
#: file's header does. The model then loads each with ``Model.load_decoded_<modality>``.
RAW_INPUT_CHARGES = {"image": charge_decoded_image}


def sound_file_seconds(frames: int, rate: int) -> float | None:
    """The length a libsndfile header declares, or None when it declares none
    (a sample count of 0 or libsndfile's "unknown" value)."""
    return frames / rate if 0 < frames < UNKNOWN_FRAMES and rate else None


def _sound_file_blocks(sound, max_seconds: float, dtype: str):
    """Blocks of an open ``soundfile.SoundFile`` until its end or just past
    ``max_seconds``, for a header that gives no sample count.

    A header-less FLAC cannot seek past its last block, so libsndfile raises on
    the read that reaches it; that read ends the clip, which loses its last
    FLAC frame (4096 samples from libsndfile's own encoder).
    """
    limit = max_seconds * sound.samplerate
    frames = 0
    while frames <= limit:
        try:
            block = sound.read(_COUNT_BLOCK_FRAMES, dtype=dtype, always_2d=True)
        except RuntimeError:  # soundfile.LibsndfileError
            return
        if len(block):
            yield block
        frames += len(block)
        if len(block) < _COUNT_BLOCK_FRAMES:
            return


def count_sound_file_seconds(filepath: str, max_seconds: float) -> float:
    """The length of a libsndfile file whose header gives none, counted as it
    decodes and keeping no samples; stops just past ``max_seconds``, so the
    caller's limit check refuses a longer clip without decoding all of it."""
    import soundfile

    with soundfile.SoundFile(filepath) as sound:
        frames = sum(len(block) for block in _sound_file_blocks(sound, max_seconds, "int16"))
        return frames / sound.samplerate


def read_sound_file(filepath: str, max_seconds: float):
    """``soundfile.read(filepath, dtype="float32", always_2d=True)`` for a
    header that gives no sample count, where ``soundfile.read`` would size its
    buffer from the header (libsndfile's 2**63 - 1 frames) and fail; decodes
    block by block and stops just past ``max_seconds``, so the caller's length
    check refuses a longer clip."""
    import numpy as np
    import soundfile

    with soundfile.SoundFile(filepath) as sound:
        blocks = list(_sound_file_blocks(sound, max_seconds, "float32"))
        empty = np.zeros((0, sound.channels), dtype=np.float32)
        return (np.concatenate(blocks) if blocks else empty), sound.samplerate


def check_image_size(filepath: str, formats: tuple[str, ...] = IMAGE_FORMATS) -> tuple[str, bool]:
    """Refuse an image whose header promises more than ``max_image_pixels()``
    or that is not in ``formats`` (the ones the caller's decoder reads);
    returns Pillow's name for the format and whether the file holds more than
    one frame.

    Reads the header only. The decoders allocate what the header declares, so
    it cannot understate the decode.
    """
    fmt, animated, _, _ = _check_image_header(filepath, formats)
    return fmt, animated


def _check_image_header(filepath: str, formats: tuple[str, ...]) -> tuple[str, bool, bool, int]:
    """:func:`check_image_size`, plus whether the file
    carries transparency (an alpha channel or a tRNS or GIF transparent color)
    and a static WebP's EXIF orientation (1, upright, for any other file)."""
    import warnings

    from PIL import ExifTags, Image

    limit = max_image_pixels()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(filepath, formats=formats) as image:
                width, height = image.size
                fmt = image.format or ""
                animated = bool(getattr(image, "is_animated", False))
                transparent = bool(image.has_transparency_data)
                orientation = 1
                if fmt == "WEBP" and not animated:
                    try:
                        orientation = image.getexif().get(ExifTags.Base.Orientation, 1)
                    except _MALFORMED_EXIF:
                        pass
    except Image.DecompressionBombError:
        raise ValueError(f"image is too large to decode; the limit is {limit} pixels") from None
    except _PILLOW_REFUSALS:
        # the decoder's message can name the server path; the client needs only this
        raise ValueError("the image is not in a format this server can read") from None
    if width * height > limit:
        raise ValueError(f"image is {width}x{height} ({width * height} pixels); the limit is {limit} pixels")
    _charge_request("image", width * height)
    return fmt, animated, transparent, orientation


@contextmanager
def open_upright_image(filepath: str, formats: tuple[str, ...] | None = None):
    """The image opened with Pillow and turned upright by its EXIF orientation,
    as transformers' and diffusers' ``load_image`` do. A malformed EXIF block
    leaves it as stored."""
    from PIL import Image, ImageOps

    with Image.open(filepath, formats=formats) as image:
        try:
            upright = ImageOps.exif_transpose(image)
        except _MALFORMED_EXIF:
            upright = image
        yield upright


def _on_white(image: torch.Tensor) -> torch.Tensor:
    """uint8 ``[4, H, W]`` RGBA composited on white, as ``[3, H, W]``."""
    rgb, alpha = image[:3].to(torch.int32), image[3:].to(torch.int32)
    return ((rgb * alpha + 255 * (255 - alpha) + 127) // 255).to(torch.uint8)


def _read_png(filepath: str, *, rgb: bool, transparent: bool) -> torch.Tensor:
    """A PNG as uint8 ``[C, H, W]``: RGB, or RGBA if it is ``transparent``, or without ``rgb`` its own channels."""
    import numpy as np

    with decoding_upload(filepath, "the image"), open_upright_image(filepath) as image:
        if image.mode.startswith("I"):
            # 16-bit gray: its high byte, as Pillow reads the other 16-bit PNGs
            values = np.asarray(image)
            gray = torch.from_numpy((values >> 8).astype(np.uint8))[None]
            key = image.info.get("transparency")
            if rgb and transparent and isinstance(key, int):
                alpha = torch.from_numpy(np.where(values == key, 0, 255).astype(np.uint8))[None]
                return torch.cat([gray, gray, gray, alpha])
            return gray.repeat(3, 1, 1) if rgb else gray
        if rgb or image.mode == "P":
            image = image.convert("RGBA" if transparent else "RGB")
        elif image.mode == "1":
            image = image.convert("L")
        array = np.array(image)
    return torch.from_numpy(array.reshape(*array.shape[:2], -1)).permute(2, 0, 1).contiguous()


def read_image(
    filepath: str, *, rgb: bool = False, composite: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """A request image as uint8 ``[C, H, W]``, refused first if it is too large
    and then if it does not decode.

    ``rgb`` forces three channels, with any transparency composited by
    ``composite`` (uint8 RGBA ``[4, H, W]`` to RGB), on white by default as the
    Qwen-VL reference preprocessing does for RGBA (dropping the alpha would
    turn a transparent background black); otherwise the file's own channels
    are kept, as ``torchvision.io.decode_image`` does. A PNG is read
    with Pillow: torchvision 0.29 crashes the process on one with damaged
    pixels. So is a GIF or an animated WebP, as its first frame in RGB:
    torchvision's GIF decoder is not safe on untrusted files before torchvision
    0.28, and its WebP decoder refuses animation and ignores EXIF, so a WebP
    stored rotated is read with Pillow too. The image is turned upright by its
    EXIF orientation (see :func:`open_upright_image`).
    """
    import torchvision

    fmt, animated, transparent, orientation = _check_image_header(filepath, IMAGE_FORMATS)
    if fmt == "PNG":
        image = _read_png(filepath, rgb=rgb, transparent=transparent)
        return (composite or _on_white)(image) if rgb and image.shape[0] == 4 else image
    if fmt == "GIF" or (fmt == "WEBP" and (animated or orientation != 1)):
        import numpy as np

        with decoding_upload(filepath, "the image"), open_upright_image(filepath) as image:
            array = np.array(image.convert("RGBA"))
        return (composite or _on_white)(torch.from_numpy(array).permute(2, 0, 1))
    if not rgb:
        mode = torchvision.io.ImageReadMode.UNCHANGED
    else:
        # only a file with transparency is read with alpha: a CMYK JPEG's
        # four channels are not RGBA
        mode = torchvision.io.ImageReadMode.RGB_ALPHA if transparent else torchvision.io.ImageReadMode.RGB
    with decoding_upload(filepath, "the image"):
        image = torchvision.io.decode_image(filepath, mode=mode, apply_exif_orientation=True)
    if rgb and image.shape[0] == 4:
        image = (composite or _on_white)(image)
    return image


def probe_video(filepath: str) -> tuple[int, float, int, int] | None:
    """``(num_frames, fps, height, width)`` from the container header, or None
    when neither torchcodec nor PyAV can read it."""
    try:
        from torchcodec.decoders import VideoDecoder

        # "exact" would scan every packet to count frames; the header is enough here
        meta = VideoDecoder(filepath, seek_mode="approximate").metadata
        # a forged or damaged header can give a negative count or length
        if (meta.num_frames or 0) > 0 and (meta.average_fps or 0) > 0 and meta.height and meta.width:
            return int(meta.num_frames), float(meta.average_fps), int(meta.height), int(meta.width)
    except Exception:  # noqa: BLE001, S110 -- missing or unable to read it: try PyAV
        pass
    try:
        import av

        with av.open(filepath) as container:
            stream = container.streams.video[0]
            rate = stream.average_rate or stream.guessed_rate or stream.base_rate
            fps = float(rate) if rate else 0.0
            if (stream.frames or 0) > 0:
                frames = stream.frames
            elif (stream.duration or 0) > 0 and stream.time_base:
                frames = int(float(stream.duration * stream.time_base) * fps)
            elif (container.duration or 0) > 0:
                frames = int((container.duration / av.time_base) * fps)
            else:
                frames = 0
            ctx = stream.codec_context
            if frames > 0 and fps > 0 and ctx.height and ctx.width:
                return int(frames), fps, int(ctx.height), int(ctx.width)
    except Exception:  # noqa: BLE001, S110 -- unreadable: the loader's own decoder reports it
        pass
    return None


def _validate_bytes_per_pixel(bytes_per_pixel: int) -> int:
    if isinstance(bytes_per_pixel, bool) or not isinstance(bytes_per_pixel, int) or bytes_per_pixel <= 0:
        raise ValueError("bytes_per_pixel must be a positive integer")
    return bytes_per_pixel


class VideoBudget:
    """Count decoded frame bytes, including copies the loader holds together.

    RGB costs 3 bytes per pixel as uint8, or 15 with a float32 copy.
    Charge at least ``MIN_FRAME_BYTES`` for the per-frame overhead of tiny frames."""

    def __init__(self, bytes_per_pixel: int = 3) -> None:
        self.bytes_per_pixel = _validate_bytes_per_pixel(bytes_per_pixel)
        self.limit = max_video_bytes()
        self.bytes = 0

    def add(self, height: int, width: int, frames: int = 1, *, bytes_per_pixel: int | None = None) -> None:
        bpp = self.bytes_per_pixel if bytes_per_pixel is None else _validate_bytes_per_pixel(bytes_per_pixel)
        self.bytes += max(int(height) * int(width) * bpp, MIN_FRAME_BYTES) * int(frames)
        if self.bytes > self.limit:
            raise ValueError(
                f"video decodes to more than {self.limit} bytes. Send a shorter "
                "or smaller clip (the limit is MSTAR_MAX_VIDEO_BYTES)"
            )
        _charge_request("video", self.bytes)
