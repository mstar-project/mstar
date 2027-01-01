"""Request media is refused by what it decodes to, before the decode allocates it."""
import importlib.util
import pathlib
import struct
import sys
import types
import zlib
from dataclasses import dataclass

import pytest
import torch

from mstar.model.base import Model
from mstar.model.components import media_io
from mstar.model.media_limits import (
    DEFAULT_MAX_IMAGE_PIXELS,
    MIN_FRAME_BYTES,
    RequestMediaBudget,
    VideoBudget,
    check_image_size,
    check_media_limits,
    largest_image_patches,
    probe_video,
    read_image,
)
from mstar.testing_utils.model import make_model
from mstar.utils.cpus import CpuPlan

# by path: importing the package would import the Qwen3-Omni model, which needs flashinfer
_spec = importlib.util.spec_from_file_location(
    "qwen3_omni_video_reader",
    pathlib.Path(__file__).parents[2] / "mstar" / "model" / "qwen3_omni" / "video_reader.py",
)
_video_reader = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_video_reader)
read_video_whole_budgeted = _video_reader.read_video_whole_budgeted


def _png(path, width, height, *, rows=None):
    """An RGB PNG; ``rows=0`` writes the header and no pixel data."""
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = (b"\x00" + b"\x00" * (width * 3)) * (height if rows is None else rows)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    return str(path)


def _png16(path, samples, color_type):
    """A 16-bit PNG of ``samples`` (``[H, W, C]`` uint16): color type 0 gray, 2 RGB."""
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    height, width = samples.shape[:2]
    raw = b"".join(b"\x00" + samples[y].astype(">u2").tobytes() for y in range(height))
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 16, color_type, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    return str(path)


def _gif_lzw(n_pixels):
    """``n_pixels`` of colour 0, coded with a clear code often enough that the code width stays 3 bits."""
    codes = []
    for i in range(n_pixels):
        if i % 2 == 0:
            codes.append(4)
        codes.append(0)
    codes.append(5)
    bits = nbits = 0
    out = bytearray()
    for code in codes:
        bits |= code << nbits
        nbits += 3
        while nbits >= 8:
            out.append(bits & 0xFF)
            bits >>= 8
            nbits -= 8
    if nbits:
        out.append(bits & 0xFF)
    blocks = bytearray([2])
    for at in range(0, len(out), 255):
        blocks += bytes([len(out[at:at + 255])]) + out[at:at + 255]
    return bytes(blocks + b"\x00")


def _gif(path, canvas, frame_sides):
    """A GIF with a ``canvas``-square logical screen and one frame per side in ``frame_sides``."""
    data = bytearray(b"GIF89a" + struct.pack("<HH", canvas, canvas) + bytes([0xF1, 0, 0]))
    data += b"\x00\x00\x00\xff\xff\xff" * 2
    for side in frame_sides:
        data += b"\x21\xf9\x04\x00\x05\x00\x00\x00"
        data += b"\x2c" + struct.pack("<HHHH", 0, 0, side, side) + b"\x00" + _gif_lzw(side * side)
    path.write_bytes(bytes(data + b"\x3b"))
    return str(path)


@pytest.fixture
def no_decode(monkeypatch):
    """Fail the test if the loader reaches torchvision's decoder or the PNG reader."""
    import torchvision

    from mstar.model import media_limits

    def refuse(*_args, **_kwargs):
        raise AssertionError("decoded a file that should not have reached the decoder")

    monkeypatch.setattr(torchvision.io, "decode_image", refuse)
    monkeypatch.setattr(media_limits, "_read_png", refuse)


def test_small_image_loads(tmp_path):
    out = Model.load_image(None, _png(tmp_path / "ok.png", 32, 24), "cpu")
    assert tuple(out.data.shape) == (3, 24, 32)


@pytest.mark.parametrize("side", [10_000, 30_000])
def test_header_over_the_limit_is_refused_before_decoding(tmp_path, no_decode, side):
    # 10000^2 is between Pillow's warning and error thresholds; 30000^2 is past both.
    path = _png(tmp_path / "bomb.png", side, side, rows=0)
    assert side * side > DEFAULT_MAX_IMAGE_PIXELS
    with pytest.raises(ValueError, match="limit"):
        Model.load_image(None, path, "cpu")


def test_limit_follows_the_env(tmp_path, no_decode, monkeypatch):
    monkeypatch.setenv("MSTAR_MAX_IMAGE_PIXELS", "10000")
    with pytest.raises(ValueError, match="10000 pixels"):
        Model.load_image(None, _png(tmp_path / "big.png", 200, 200), "cpu")


def test_the_largest_image_follows_the_processor_and_the_env(monkeypatch):
    processor = types.SimpleNamespace(size={"longest_edge": 4096 * 4096}, patch_size=16)
    assert largest_image_patches(processor) == 65536
    monkeypatch.setenv("MSTAR_MAX_IMAGE_PIXELS", str(1024 * 1024))
    assert largest_image_patches(processor) == 4096


def test_gif_is_read_by_pillow_as_its_first_frame(tmp_path, no_decode):
    out = Model.load_image(None, _gif(tmp_path / "anim.gif", 16, [16, 16, 16]), "cpu")
    assert tuple(out.data.shape) == (3, 16, 16)


def test_gif_frames_larger_than_the_screen_never_reach_torchvision(tmp_path, no_decode):
    path = _gif(tmp_path / "odd.gif", 16, [16, 64, 64])
    assert tuple(read_image(path).shape) == (3, 16, 16)
    assert tuple(read_image(path, rgb=True).shape) == (3, 16, 16)


def test_gif_first_frame_past_the_screen_is_counted(tmp_path, no_decode, monkeypatch):
    monkeypatch.setenv("MSTAR_MAX_IMAGE_PIXELS", "1000")
    with pytest.raises(ValueError, match="limit"):
        read_image(_gif(tmp_path / "wide.gif", 16, [64]))


def test_refused_image_reaches_the_client_as_a_400(tmp_path, no_decode):
    """The preprocess loop answers whatever ``_process_input`` raises with
    ``_fail_request``: a refused image becomes a 400 error chunk that states
    the limit, not the server path."""
    import queue

    from mstar.api_server.data_worker import PreprocessWorkerThread
    from mstar.api_server.request_types import PreprocessInput

    path = _png(tmp_path / "upload-name.png", 30_000, 30_000, rows=0)
    wt = PreprocessWorkerThread.__new__(PreprocessWorkerThread)
    wt.out_queue = queue.Queue()
    wt.in_flight_requests = set()
    wt.request_output_state = {}
    wt.device = "cpu"
    wt._keyed_labels = {}
    wt._live_requests = {}
    wt.model = make_model()
    request = PreprocessInput(
        request_id="r1", text="describe it", file_paths={"image": [path]},
        input_modalities=["image", "text"], output_modalities=["text"], model_kwargs={},
    )
    with pytest.raises(ValueError) as info:
        wt._process_input(request)
    wt._fail_request("r1", info.value, "preprocessing", abort=False, intake=True)
    chunk = wt.out_queue.get_nowait()
    assert chunk.modality == "error"
    assert chunk.metadata["status"] == 400
    assert b"the limit is" in chunk.data
    assert b"upload-name" not in chunk.data


def test_unreadable_image_is_a_client_error_without_the_path(tmp_path):
    path = tmp_path / "secret-name.png"
    path.write_bytes(b"not an image")
    with pytest.raises(ValueError) as info:
        check_image_size(str(path))
    assert "secret-name" not in str(info.value)


def test_model_image_loaders_check_the_header(tmp_path, no_decode):
    from mstar.model.flux2_klein.flux2_klein_model import Flux2KleinModel
    from mstar.model.lingbot_world.lingbot_world_model import LingBotWorldModel
    from mstar.model.waypoint.waypoint_model import WaypointModel

    path = _png(tmp_path / "bomb.png", 30_000, 30_000, rows=0)
    for cls in (WaypointModel, Flux2KleinModel, LingBotWorldModel):
        with pytest.raises(ValueError, match="limit"):
            cls.load_image(None, path, "cpu")


@pytest.mark.parametrize("value", ["0", "-1", "lots"])
def test_bad_env_value_is_an_error(monkeypatch, value):
    monkeypatch.setenv("MSTAR_MAX_VIDEO_BYTES", value)
    with pytest.raises(ValueError, match="MSTAR_MAX_VIDEO_BYTES must be a positive integer"):
        VideoBudget()


@pytest.mark.parametrize("name", ["MSTAR_MAX_IMAGE_PIXELS", "MSTAR_MAX_VIDEO_BYTES"])
def test_bad_env_value_stops_the_data_worker_at_startup(monkeypatch, name):
    from mstar.api_server.data_worker import PreprocessWorker

    monkeypatch.setenv(name, "lots")
    with pytest.raises(ValueError, match=name):
        PreprocessWorker(model=None)


def test_startup_rejects_the_retired_video_pixel_limit(monkeypatch):
    monkeypatch.setenv("MSTAR_MAX_VIDEO_PIXELS", "12345")
    with pytest.raises(ValueError, match="MSTAR_MAX_VIDEO_BYTES"):
        check_media_limits()
    monkeypatch.setenv("MSTAR_MAX_VIDEO_PIXELS", "  \t")
    check_media_limits()
    monkeypatch.delenv("MSTAR_MAX_VIDEO_PIXELS")
    check_media_limits()


@dataclass
class _Metadata:
    num_frames: int = 1000
    height: int | None = 64
    width: int | None = 64
    average_fps: float = 30.0


def _fake_torchcodec(monkeypatch, pulled, metadata=None, opened=None, key_frames=None):
    class FakeDecoder:
        def __init__(self, source=None, *_args, **kwargs):
            self.source = source
            self.metadata = metadata or _Metadata()
            if opened is not None:
                opened.append(kwargs)

        def __iter__(self):
            for i in range(self.metadata.num_frames):
                pulled.append(i)
                yield torch.zeros(3, 64, 64, dtype=torch.uint8)

        def __len__(self):
            return self.metadata.num_frames

        def __getitem__(self, i):
            pulled.append(i)
            return torch.zeros(3, 64, 64, dtype=torch.uint8)

        def get_frames_at(self, indices):
            if isinstance(self.source, str):
                pathlib.Path(self.source).read_bytes()  # a decoder on a path reads the file to decode
            pulled.extend(indices)
            # every pixel of a frame holds its index (mod 256), to tell the frames apart
            frames = (torch.tensor(indices, dtype=torch.int64) % 256).to(torch.uint8)
            return frames.view(-1, 1, 1, 1).expand(-1, 3, self.metadata.height, self.metadata.width)

    if key_frames is not None:  # what _get_key_frame_indices returns, or the exception it raises
        def _get_key_frame_indices(self):
            if isinstance(key_frames, Exception):
                raise key_frames
            return key_frames

        FakeDecoder._get_key_frame_indices = _get_key_frame_indices
    decoders = types.ModuleType("torchcodec.decoders")
    decoders.VideoDecoder = FakeDecoder
    monkeypatch.setitem(sys.modules, "torchcodec", types.ModuleType("torchcodec"))
    monkeypatch.setitem(sys.modules, "torchcodec.decoders", decoders)
    _media_io_with_torchcodec(monkeypatch)


def _media_io_with_torchcodec(monkeypatch):
    """The loaders' decoders where torchcodec works."""
    monkeypatch.setattr(
        media_io, "_decoders", lambda: media_io._Decoders(media_io._TorchcodecAudio(), media_io._TorchcodecVideo()),
    )


def _media_io_without_torchcodec(monkeypatch):
    """The loaders' decoders where torchcodec does not load (ROCm, no FFmpeg): PyAV."""
    monkeypatch.setitem(sys.modules, "torchcodec.decoders", None)
    monkeypatch.setattr(
        media_io, "_decoders", lambda: media_io._Decoders(media_io._FallbackAudio(), media_io._PyAVVideo()),
    )


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "3"])
def test_video_budget_requires_positive_integer_bytes_per_pixel(value):
    with pytest.raises(ValueError, match="bytes_per_pixel must be a positive integer"):
        VideoBudget(bytes_per_pixel=value)


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "3"])
def test_video_budget_rejects_invalid_bytes_per_pixel_override(value):
    budget = VideoBudget()
    with pytest.raises(ValueError, match="bytes_per_pixel must be a positive integer"):
        budget.add(64, 64, bytes_per_pixel=value)
    assert budget.bytes == 0


def test_default_video_budget_counts_the_float32_copy(monkeypatch):
    """1,000 frames at 720p fit as uint8 RGB alone, but exceed 3 GiB with the float32 copy."""
    monkeypatch.delenv("MSTAR_MAX_VIDEO_BYTES", raising=False)
    rgb = VideoBudget()
    rgb.add(720, 1280, 1000)
    assert rgb.bytes == 720 * 1280 * 1000 * 3
    budget = VideoBudget(bytes_per_pixel=15)
    assert budget.limit == 3 * (1 << 30)
    with pytest.raises(ValueError, match=rf"{budget.limit} bytes.*MSTAR_MAX_VIDEO_BYTES"):
        budget.add(720, 1280, 1000)


def test_base_video_loader_charges_both_rgb_tensors(monkeypatch):
    monkeypatch.delenv("MSTAR_MAX_VIDEO_BYTES", raising=False)
    _fake_torchcodec(monkeypatch, [], _Metadata(num_frames=1))
    budget = RequestMediaBudget(num_files=1)
    with budget.file():
        video = Model.load_video(None, "clip.mp4", "cpu")
    assert video.data.dtype == torch.float32
    assert budget.used["video"] == 64 * 64 * 15


def test_base_video_loader_stops_at_the_budget(monkeypatch):
    pulled = []
    _fake_torchcodec(monkeypatch, pulled)
    monkeypatch.setenv("MSTAR_MAX_VIDEO_BYTES", str(64 * 64 * 15 * 4))
    with pytest.raises(ValueError, match="MSTAR_MAX_VIDEO_BYTES"):
        Model.load_video(None, "clip.mp4", "cpu")
    assert len(pulled) == 5


def test_vjepa2_refuses_sampled_frames_over_the_budget_before_decoding(monkeypatch, tmp_path):
    from mstar.model.vjepa2.vjepa2_model import VJepa2Model

    pulled = []
    _fake_torchcodec(monkeypatch, pulled, _Metadata(num_frames=1000, height=64, width=64))
    model = object.__new__(VJepa2Model)
    model.config = types.SimpleNamespace(frames_per_clip=64)
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"encoded video")
    required = 64 * 64 * 6 * 64
    monkeypatch.setenv("MSTAR_MAX_VIDEO_BYTES", str(required - 1))
    with pytest.raises(ValueError, match="MSTAR_MAX_VIDEO_BYTES"):
        model.load_video(str(path), "cpu")
    monkeypatch.setenv("MSTAR_MAX_VIDEO_BYTES", str(required))
    assert len(model.load_video(str(path), "cpu").metadata["sampled_indices"]) == 64
    assert pulled == []


def test_vjepa2_refuses_a_video_without_load_video_metadata():
    """A video tensor it can't decode is an error, not a request without a video."""
    from mstar.model.vjepa2.vjepa2_model import VJepa2Model

    model = VJepa2Model("unused", skip_weight_loading=True)
    with pytest.raises(ValueError, match="load_video"):
        model.process_prompt(None, ["video"], ["video"], tensors={"video_inputs": [torch.zeros(8, 3, 64, 64)]})


@pytest.mark.parametrize("kwargs, decoded", [
    ({"rollout_horizon": 0}, 64),
    ({"rollout_horizon": 4}, 8),
    # the encoder-only walk encodes the whole clip, whatever horizon the request names
    ({"rollout_horizon": 4, "skip_predictor": True}, 64),
])
def test_vjepa2_ac_decodes_only_the_frames_its_walk_encodes(monkeypatch, tmp_path, kwargs, decoded):
    from mstar.model.vjepa2.vjepa2_model import VJepa2Model

    pulled = []
    _fake_torchcodec(monkeypatch, pulled, _Metadata(num_frames=1000, height=64, width=64))
    model = VJepa2Model("unused", skip_weight_loading=True, predictor_kind="ac")
    upload = tmp_path / "clip.mp4"
    upload.write_bytes(b"not decoded by the fake")
    loaded = model.load_video(str(upload), "cpu")
    assert pulled == []
    upload.unlink()  # the API server deletes an upload on a timer that doesn't wait for the decode
    out = model.process_prompt(
        None, ["video"], ["video"],
        tensors={"video_inputs": [loaded.data]}, input_metadata={"video_inputs": [loaded.metadata]},
        actions=[[0.0] * 7] * 4, states=[[0.0] * 7] * 4, **kwargs,
    ).new_input_tensors
    assert pulled == loaded.metadata["sampled_indices"][:decoded]
    assert out["video_frames"][0].shape[0] == decoded
    assert out["video_inputs"] == []


def _vjepa2_prompt(monkeypatch, tmp_path, **kwargs):
    """V-JEPA 2's masked-predictor process_prompt on a 1000-frame upload."""
    from mstar.model.vjepa2.vjepa2_model import VJepa2Model

    _fake_torchcodec(monkeypatch, [], _Metadata(num_frames=1000, height=64, width=64))
    model = VJepa2Model("unused", skip_weight_loading=True)
    model._preprocess_frames = lambda frames: frames.float()  # no HF processor without weights
    upload = tmp_path / "clip.mp4"
    upload.write_bytes(b"not decoded by the fake")
    loaded = model.load_video(str(upload), "cpu")
    return model.process_prompt(
        None, ["video"], ["video"],
        tensors={"video_inputs": [loaded.data]}, input_metadata={"video_inputs": [loaded.metadata]}, **kwargs,
    ).new_input_tensors


@pytest.mark.parametrize("masks", [
    {"target_mask": [[0, 1]]},  # alone, it was replaced by the full-coverage default
    {"context_mask": [[0, 1]]},
    {"context_mask": [[0, 1]], "target_mask": [[256]]},  # 2 frames are 256 tokens; the gather device-asserted
    {"context_mask": [[0, 1]], "target_mask": [["abc"]]},  # a TypeError: a 500
    {"context_mask": [[0.9, 1]], "target_mask": [[1]]},  # silently truncated to [[0, 1]]
])
def test_vjepa2_masks_come_together_and_index_the_clips_tokens(monkeypatch, tmp_path, masks):
    with pytest.raises(ValueError, match="mask"):
        _vjepa2_prompt(monkeypatch, tmp_path, num_frames=2, **masks)
    out = _vjepa2_prompt(monkeypatch, tmp_path, num_frames=2, context_mask=[[0, 255]], target_mask=[[1]])
    assert out["target_mask"][0].tolist() == [[1]]


@pytest.mark.parametrize("key_frames, decoders", [
    (torch.tensor([0, 10, 20, 30, 40]), 3),  # one per group of GOPs; the index's decoder decodes the first
    ([0, 10, 20, 30, 40], 3),  # the list torchcodec's annotation promises
    (RuntimeError("private API changed"), 1),  # an unusable index: one decoder, not an error
])
def test_gop_split_decode_returns_the_frames_in_the_order_asked(monkeypatch, key_frames, decoders):
    """Sampled frames grouped by keyframe interval decode on separate decoders, each frame
    once, and come back in the order asked for, duplicates included; without a usable
    keyframe index they decode on one decoder."""
    from mstar.model.components import video_decode

    pulled, opened = [], []
    _fake_torchcodec(monkeypatch, pulled, opened=opened, key_frames=key_frames)
    monkeypatch.setattr(video_decode, "_max_decoders", lambda: 3)
    indices = [41, 3, 22, 3, 15, 0, 35, 22, 8]
    frames = video_decode.decode_frames_at(torch.zeros(16, dtype=torch.uint8), indices)
    assert frames[:, 0, 0, 0].tolist() == indices
    assert sorted(pulled) == sorted(set(indices) if decoders > 1 else indices)
    assert len(opened) == decoders


def test_the_installed_torchcodec_still_has_the_keyframe_index():
    """The GOP split reads a private torchcodec method and falls back to one decoder
    without it, so a torchcodec bump that drops it would only show as slower decodes."""
    VideoDecoder = pytest.importorskip("torchcodec.decoders").VideoDecoder
    assert callable(getattr(VideoDecoder, "_get_key_frame_indices", None))


def _mp4(path, frames, side=64, *, options=None):
    av = pytest.importorskip("av")
    import numpy as np

    with av.open(str(path), "w", options=options) as out:
        stream = out.add_stream("mpeg4", rate=30)
        stream.width = stream.height = side
        stream.pix_fmt = "yuv420p"
        frame = av.VideoFrame.from_ndarray(np.zeros((side, side, 3), dtype=np.uint8), format="rgb24")
        for _ in range(frames):
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
    return str(path)


def test_probe_reads_the_header(tmp_path, monkeypatch):
    path = _mp4(tmp_path / "clip.mp4", frames=10)
    monkeypatch.setitem(sys.modules, "torchcodec.decoders", None)  # the PyAV path
    frames, fps, height, width = probe_video(path)
    assert (round(fps), height, width) == (30, 64, 64)
    assert 9 <= frames <= 11


def test_cosmos3_pyav_fallback_stops_at_the_budget(tmp_path, monkeypatch):
    from mstar.model.cosmos3.cosmos3_model import Cosmos3Model

    path = _mp4(tmp_path / "clip.mp4", frames=10)
    _media_io_without_torchcodec(monkeypatch)
    model = object.__new__(Cosmos3Model)
    monkeypatch.setenv("MSTAR_MAX_VIDEO_BYTES", str(64 * 64 * 15 * 4))
    with pytest.raises(ValueError, match="MSTAR_MAX_VIDEO_BYTES"):
        model.load_video(path, "cpu")
    monkeypatch.setenv("MSTAR_MAX_VIDEO_BYTES", str(64 * 64 * 15 * 10))
    assert model.load_video(path, "cpu").data.shape[0] == 10


def test_a_tiny_frame_counts_as_the_minimum(monkeypatch):
    """Even a 2x2 frame costs at least MIN_FRAME_BYTES."""
    monkeypatch.setenv("MSTAR_MAX_VIDEO_BYTES", str(MIN_FRAME_BYTES * 100))
    budget = VideoBudget()
    budget.add(2, 2, 100)
    with pytest.raises(ValueError, match="MSTAR_MAX_VIDEO_BYTES"):
        budget.add(2, 2)
    budget = VideoBudget()
    budget.add(64, 64, 100)  # a frame at the minimum counts as itself
    with pytest.raises(ValueError, match="MSTAR_MAX_VIDEO_BYTES"):
        budget.add(64, 64)


def test_cosmos3_pyav_fallback_counts_tiny_frames(tmp_path, monkeypatch):
    from mstar.model.cosmos3.cosmos3_model import Cosmos3Model

    path = _mp4(tmp_path / "tiny.mp4", frames=30, side=16)
    _media_io_without_torchcodec(monkeypatch)
    model = object.__new__(Cosmos3Model)
    # Each 16x16 frame costs less than the minimum even with the float32 copy.
    monkeypatch.setenv("MSTAR_MAX_VIDEO_BYTES", str(MIN_FRAME_BYTES * 20))
    with pytest.raises(ValueError, match="MSTAR_MAX_VIDEO_BYTES"):
        model.load_video(path, "cpu")


def test_qwen3_omni_chunks_only_large_video_resizes(monkeypatch):
    _media_io_with_torchcodec(monkeypatch)
    calls = []

    def resize(img, size, mode, *, antialias):
        calls.append(img.shape)
        batch = img.unsqueeze(0) if img.ndim == 3 else img
        out = torch.nn.functional.interpolate(batch.float(), size, mode=mode, antialias=antialias)
        return out[0] if img.ndim == 3 else out

    functional = types.SimpleNamespace(resize=resize, crop=object())
    transforms = types.SimpleNamespace(functional=functional, InterpolationMode=object())
    vp = types.SimpleNamespace(transforms=transforms)
    backends = {}
    _video_reader.install_budgeted_readers(backends, vp)
    proxy = vp.transforms
    _video_reader.install_budgeted_readers(backends, vp)
    assert vp.transforms is proxy
    assert proxy is not transforms and proxy.mstar_chunked_resize
    assert proxy.InterpolationMode is transforms.InterpolationMode
    assert proxy.functional.crop is functional.crop
    assert transforms.functional is functional and functional.resize is resize

    video = torch.arange(20, dtype=torch.uint8).view(20, 1, 1, 1).expand(20, 3, 16, 20)
    for img in (video, video[:8], video[:2], video[0]):
        expected = resize(img, (8, 10), "nearest", antialias=False)
        calls.clear()
        actual = proxy.functional.resize(img, (8, 10), "nearest", antialias=False)
        if img is video:
            assert [shape[0] for shape in calls] == [8, 8, 4]
        else:
            assert calls == [img.shape]
        assert actual.dtype == expected.dtype
        assert torch.equal(actual, expected)


def test_qwen3_omni_leaves_torchvision_transforms_unchanged(monkeypatch):
    transforms = pytest.importorskip("torchvision.transforms")
    _media_io_without_torchcodec(monkeypatch)
    functional = transforms.functional
    resize = functional.resize
    vp = types.SimpleNamespace(transforms=transforms)
    _video_reader.install_budgeted_readers({}, vp)
    assert vp.transforms is not transforms
    assert transforms.functional is functional
    assert functional.resize is resize
    assert not getattr(transforms, "mstar_chunked_resize", False)


def test_qwen3_omni_skips_missing_resize(monkeypatch):
    _media_io_with_torchcodec(monkeypatch)
    _video_reader.install_budgeted_readers({}, None)
    vp = types.SimpleNamespace()
    _video_reader.install_budgeted_readers({}, vp)
    assert not hasattr(vp, "transforms")
    transforms = types.SimpleNamespace(functional=types.SimpleNamespace(resize=None))
    vp.transforms = transforms
    _video_reader.install_budgeted_readers({}, vp)
    assert vp.transforms is transforms


def test_qwen3_omni_checks_sampled_frames_before_fetch_video(monkeypatch):
    try:
        from mstar.model.qwen3_omni import qwen3_omni_model
    except ImportError as exc:
        pytest.skip(f"Qwen3-Omni does not import here: {exc}")

    fetched = []

    def fetch_video(ele, **_kwargs):
        fetched.append(ele["video"])
        return torch.empty(0), 2.0

    vision = types.ModuleType("qwen_omni_utils.v2_5.vision_process")
    vision.fetch_video = fetch_video
    vision.smart_nframes = lambda ele, total_frames, video_fps: 64
    vision.VIDEO_READER_BACKENDS = {"torchvision": fetched.append}
    for name in ("qwen_omni_utils", "qwen_omni_utils.v2_5"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "qwen_omni_utils.v2_5.vision_process", vision)
    monkeypatch.setattr(qwen3_omni_model, "probe_video", lambda _path: (10_000, 30.0, 4320, 7680))
    _media_io_with_torchcodec(monkeypatch)
    required = 4320 * 7680 * 15 * 64
    monkeypatch.setenv("MSTAR_MAX_VIDEO_BYTES", str(required - 1))
    with pytest.raises(ValueError, match="MSTAR_MAX_VIDEO_BYTES"):
        qwen3_omni_model.Qwen3OmniModel.load_video(None, "clip.mp4", "cpu")
    assert fetched == []
    monkeypatch.setenv("MSTAR_MAX_VIDEO_BYTES", str(required))
    qwen3_omni_model.Qwen3OmniModel.load_video(None, "clip.mp4", "cpu")
    assert fetched == ["clip.mp4"]
    from mstar.model.qwen3_omni.video_reader import read_video_whole_budgeted as installed
    assert vision.VIDEO_READER_BACKENDS["torchvision"] is installed


def test_qwen3_omni_without_a_header_count_decodes_with_the_counting_reader(tmp_path, monkeypatch):
    """A clip whose header gives no frame count (an MKV without one) cannot be
    charged before a sampled reader decodes it, so that reader must not run:
    fetch_video's fallback, the whole-clip reader, counts every frame."""
    try:
        from mstar.model.qwen3_omni import qwen3_omni_model
    except ImportError as exc:
        pytest.skip(f"Qwen3-Omni does not import here: {exc}")

    sampled = []

    def decord(ele):
        sampled.append(ele["video"])  # decodes its sampled frames with no count of its own
        return torch.zeros(4, 3, 64, 64, dtype=torch.uint8), {}, 2.0

    def fetch_video(ele, **_kwargs):
        # qwen-omni-utils 0.0.9: the selected reader, else its torchvision reader
        try:
            video, _metadata, sample_fps = vision.VIDEO_READER_BACKENDS["decord"](ele)
        except Exception:  # noqa: BLE001
            video, _metadata, sample_fps = vision.VIDEO_READER_BACKENDS["torchvision"](ele)
        return video, sample_fps

    vision = types.ModuleType("qwen_omni_utils.v2_5.vision_process")
    vision.fetch_video = fetch_video
    vision.smart_nframes = lambda ele, total_frames, video_fps: 4
    vision.VIDEO_READER_BACKENDS = {"decord": decord, "torchvision": None}
    for name in ("qwen_omni_utils", "qwen_omni_utils.v2_5"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "qwen_omni_utils.v2_5.vision_process", vision)
    # fetch_video's readers run where torchcodec works; the probe still reads with PyAV
    _media_io_with_torchcodec(monkeypatch)
    monkeypatch.setitem(sys.modules, "torchcodec.decoders", None)

    mkv = _mp4(tmp_path / "clip.mkv", frames=10, options={"live": "1"})
    assert probe_video(mkv) is None
    load_video = qwen3_omni_model.Qwen3OmniModel.load_video
    sampled_bytes = 64 * 64 * 15 * 4
    monkeypatch.setenv("MSTAR_MAX_VIDEO_BYTES", str(sampled_bytes))
    with pytest.raises(ValueError, match="MSTAR_MAX_VIDEO_BYTES"):
        load_video(None, mkv, "cpu")
    monkeypatch.setenv("MSTAR_MAX_VIDEO_BYTES", str(64 * 64 * 15 * 10))
    assert tuple(load_video(None, mkv, "cpu").data.shape) == (4, 3, 64, 64)
    assert sampled == []

    # a header with a frame count is charged first, and the sampled reader then runs
    mp4 = _mp4(tmp_path / "clip.mp4", frames=10)
    assert probe_video(mp4) is not None
    monkeypatch.setenv("MSTAR_MAX_VIDEO_BYTES", str(sampled_bytes - 1))
    with pytest.raises(ValueError, match="MSTAR_MAX_VIDEO_BYTES"):
        load_video(None, mp4, "cpu")
    assert sampled == []
    monkeypatch.setenv("MSTAR_MAX_VIDEO_BYTES", str(sampled_bytes))
    load_video(None, mp4, "cpu")
    assert sampled == [mp4]
    assert vision.VIDEO_READER_BACKENDS["decord"].__wrapped__ is decord


def test_qwen3_omni_without_torchcodec_counts_the_frames_it_samples(tmp_path, monkeypatch):
    """Where torchcodec does not load, Qwen3-Omni's installed media_io reader
    samples frames through media_io and counts each frame as it decodes."""
    read_video_media_io = _video_reader.read_video_media_io

    vision = types.ModuleType("qwen_omni_utils.v2_5.vision_process")
    vision.calculate_video_frame_range = lambda ele, total, fps: (0, total - 1, total)
    vision.smart_nframes = lambda ele, total_frames, video_fps: 4
    for name in ("qwen_omni_utils", "qwen_omni_utils.v2_5"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "qwen_omni_utils.v2_5.vision_process", vision)
    _media_io_without_torchcodec(monkeypatch)
    path = _mp4(tmp_path / "clip.mp4", frames=10)
    required = 64 * 64 * 15 * 4
    monkeypatch.setenv("MSTAR_MAX_VIDEO_BYTES", str(required - 1))
    with pytest.raises(ValueError, match="MSTAR_MAX_VIDEO_BYTES"):
        read_video_media_io({"video": path})
    monkeypatch.setenv("MSTAR_MAX_VIDEO_BYTES", str(required))
    video, _, _ = read_video_media_io({"video": path})
    assert video.shape == (4, 3, 64, 64)


def test_the_whole_clip_reader_counts_frames_as_it_decodes(tmp_path, monkeypatch):
    """qwen-omni-utils' torchvision reader decodes the whole clip, not the
    sampled frames the Qwen3-Omni loader checks; its replacement stops at the
    budget whatever the header says."""
    path = _mp4(tmp_path / "clip.mp4", frames=10)
    vision = types.ModuleType("qwen_omni_utils.v2_5.vision_process")
    vision.smart_nframes = lambda ele, total_frames, video_fps: 4
    for name in ("qwen_omni_utils", "qwen_omni_utils.v2_5"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "qwen_omni_utils.v2_5.vision_process", vision)
    required = 64 * 64 * (10 * 3 + 4 * 12)
    monkeypatch.setenv("MSTAR_MAX_VIDEO_BYTES", str(required - 1))
    with pytest.raises(ValueError, match="MSTAR_MAX_VIDEO_BYTES"):
        read_video_whole_budgeted({"video": path})
    monkeypatch.setenv("MSTAR_MAX_VIDEO_BYTES", str(required))
    video, metadata, sample_fps = read_video_whole_budgeted({"video": f"file://{path}"})
    assert video.shape == (4, 3, 64, 64) and video.dtype == torch.uint8
    assert metadata["total_num_frames"] == 10 and metadata["frames_indices"].tolist() == [0, 3, 6, 9]
    assert round(metadata["fps"]) == 30 and sample_fps == pytest.approx(4 / 10 * metadata["fps"])


def test_whole_clip_reader_charges_decoded_and_sampled_frames_together(tmp_path, monkeypatch):
    path = _mp4(tmp_path / "clip.mp4", frames=10)
    vision = types.ModuleType("qwen_omni_utils.v2_5.vision_process")
    vision.smart_nframes = lambda ele, total_frames, video_fps: 2
    for name in ("qwen_omni_utils", "qwen_omni_utils.v2_5"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "qwen_omni_utils.v2_5.vision_process", vision)
    required = 10 * 64 * 64 * 3 + 2 * 64 * 64 * 12
    assert required < 10 * 64 * 64 * 15
    monkeypatch.setenv("MSTAR_MAX_VIDEO_BYTES", str(required))
    budget = RequestMediaBudget(num_files=1)
    with budget.file():
        video, metadata, _ = read_video_whole_budgeted({"video": path})
    assert video.shape == (2, 3, 64, 64)
    assert metadata["frames_indices"].tolist() == [0, 9]
    assert budget.used["video"] == required

    monkeypatch.setenv("MSTAR_MAX_VIDEO_BYTES", str(required - 1))
    with pytest.raises(ValueError, match="MSTAR_MAX_VIDEO_BYTES"):
        read_video_whole_budgeted({"video": path})


@pytest.mark.parametrize("fmt", ["BMP", "TIFF"])
def test_formats_torchvision_cannot_read_are_a_client_error(tmp_path, no_decode, fmt):
    from PIL import Image

    path = tmp_path / f"img.{fmt.lower()}"
    Image.new("RGB", (32, 24)).save(path, format=fmt)
    with pytest.raises(ValueError, match="not in a format"):
        Model.load_image(None, str(path), "cpu")


def _flux2():
    from mstar.model.flux2_klein.flux2_klein_model import Flux2KleinModel

    model = object.__new__(Flux2KleinModel)
    model._config = types.SimpleNamespace(ref_image_max_area=1024 * 1024, spatial_alignment=16)
    return model


@pytest.mark.parametrize("fmt", ["BMP", "TIFF"])
def test_flux2_still_reads_the_formats_pillow_decodes(tmp_path, fmt):
    """FLUX.2 klein decodes reference images with Pillow, so the API's BMP and
    TIFF uploads keep loading there; only the torchvision loaders refuse them."""
    from PIL import Image

    path = tmp_path / f"ref.{fmt.lower()}"
    Image.new("RGB", (64, 64), (200, 20, 30)).save(path, format=fmt)
    out = _flux2().load_image(str(path), "cpu")
    assert tuple(out.data.shape) == (3, 64, 64)
    assert out.data[:, 0, 0].mul(255).round().tolist() == [200, 20, 30]


@pytest.mark.parametrize("fmt", ["BMP", "TIFF"])
def test_flux2_checks_the_header_of_the_formats_pillow_decodes(tmp_path, monkeypatch, fmt):
    from PIL import Image

    path = tmp_path / f"ref.{fmt.lower()}"
    Image.new("RGB", (64, 64)).save(path, format=fmt)
    monkeypatch.setenv("MSTAR_MAX_IMAGE_PIXELS", str(64 * 64 - 1))
    with pytest.raises(ValueError, match="limit"):
        _flux2().load_image(str(path), "cpu")


def _lingbot():
    from mstar.model.lingbot_world.lingbot_world_model import LingBotWorldModel

    return object.__new__(LingBotWorldModel)


_IMAGE_LOADERS = pytest.mark.parametrize("load", [
    lambda path: read_image(path).float() / 255,
    lambda path: read_image(path, rgb=True).float() / 255,
    lambda path: _flux2().load_image(path, "cpu").data,
    lambda path: _lingbot().load_image(path, "cpu").data.float() / 255,
], ids=["read_image", "read_image_rgb", "flux2_pillow", "lingbot_pillow"])


def _left_half_white(path: str, exif: bytes) -> None:
    from PIL import Image

    stored = Image.new("RGB", (128, 64))
    stored.paste((255, 255, 255), (0, 0, 64, 64))
    stored.save(path, exif=exif, quality=100, lossless=True, dpi=(72, 72))


@_IMAGE_LOADERS
@pytest.mark.parametrize("ext", ["jpg", "webp"])
def test_an_image_is_read_upright_by_its_exif_orientation(tmp_path, load, ext):
    """A phone photo is stored sideways with an EXIF orientation; it reached the models rotated
    (torchvision's WebP decoder ignores the orientation)."""
    from PIL import Image

    exif = Image.Exif()
    exif[0x0112] = 6  # shown rotated 90 degrees clockwise: the stored left half is the top
    path = str(tmp_path / f"phone.{ext}")
    _left_half_white(path, exif.tobytes())
    out = load(path)
    assert tuple(out.shape) == (3, 128, 64)
    assert out[:, 16, 32].tolist() == pytest.approx([1, 1, 1], abs=0.05)
    assert out[:, 112, 32].tolist() == pytest.approx([0, 0, 0], abs=0.05)


@_IMAGE_LOADERS
@pytest.mark.parametrize("ext", ["jpg", "webp"])
def test_an_image_with_a_malformed_exif_block_is_read_as_stored(tmp_path, load, ext):
    """Pillow parses EXIF only when asked; a garbage block must not fail an image that decodes."""
    path = str(tmp_path / f"odd.{ext}")
    _left_half_white(path, b"Exif\0\0garbage!")
    out = load(path)
    assert tuple(out.shape) == (3, 64, 128)
    assert out[:, 32, 16].tolist() == pytest.approx([1, 1, 1], abs=0.05)
    assert out[:, 32, 112].tolist() == pytest.approx([0, 0, 0], abs=0.05)


def test_animated_webp_is_read_by_pillow_as_its_first_frame(tmp_path, no_decode):
    from PIL import Image

    path = tmp_path / "anim.webp"
    first, second = Image.new("RGB", (32, 24), (200, 0, 0)), Image.new("RGB", (32, 24), (0, 0, 200))
    first.save(path, save_all=True, append_images=[second], duration=100, lossless=True)
    out = read_image(str(path))
    assert tuple(out.shape) == (3, 24, 32)
    assert out[:, 0, 0].tolist() == [200, 0, 0]


def test_a_raised_image_limit_is_not_masked_by_pillow(tmp_path, monkeypatch):
    """Pillow refuses past twice its own limit (about 179M pixels) unless the
    startup check lifts it to ``MSTAR_MAX_IMAGE_PIXELS``."""
    from PIL import Image

    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", Image.MAX_IMAGE_PIXELS)
    path = _png(tmp_path / "wide.png", 20_000, 10_000, rows=0)
    monkeypatch.setenv("MSTAR_MAX_IMAGE_PIXELS", str(400_000_000))
    check_media_limits()
    assert Image.MAX_IMAGE_PIXELS == 400_000_000
    assert check_image_size(path) == ("PNG", False)


def test_a_lowered_image_limit_leaves_pillow_alone(monkeypatch):
    from PIL import Image

    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", Image.MAX_IMAGE_PIXELS)
    before = Image.MAX_IMAGE_PIXELS
    monkeypatch.setenv("MSTAR_MAX_IMAGE_PIXELS", "1000")
    check_media_limits()
    assert Image.MAX_IMAGE_PIXELS == before


def _preprocess_thread(model):
    import queue

    from mstar.api_server.data_worker import PreprocessWorkerThread

    wt = PreprocessWorkerThread.__new__(PreprocessWorkerThread)
    wt.out_queue = queue.Queue()
    wt.in_flight_requests = set()
    wt.request_output_state = {}
    wt.device = "cpu"
    wt._keyed_labels = {}
    wt._live_requests = {}
    wt.model = model
    return wt


def _image_request(paths):
    from mstar.api_server.request_types import PreprocessInput

    return PreprocessInput(
        request_id="r1", text="describe them", file_paths={"image": paths},
        input_modalities=["image", "text"], output_modalities=["text"], model_kwargs={},
    )


@pytest.fixture
def decoded(monkeypatch):
    """Stand in for the PNG reader and record each file it is given."""
    from mstar.model import media_limits

    paths = []

    def decode(path, *, rgb, transparent):
        paths.append(path)
        return torch.zeros(3, 1, 1, dtype=torch.uint8)

    monkeypatch.setattr(media_limits, "_read_png", decode)
    return paths


def test_images_in_one_request_share_the_image_limit(tmp_path, decoded):
    """Eight 9000x9000 images each fit the default limit; together they are
    refused at the second, before it is decoded."""
    paths = [_png(tmp_path / f"copy{i}.png", 9_000, 9_000, rows=0) for i in range(8)]
    wt = _preprocess_thread(make_model())
    with pytest.raises(ValueError, match="images decode to more than .* together") as info:
        wt._process_input(_image_request(paths))
    assert decoded == paths[:1]
    wt._fail_request("r1", info.value, "preprocessing", abort=False, intake=True)
    assert wt.out_queue.get_nowait().metadata["status"] == 400


def test_images_up_to_the_limit_together_all_load(tmp_path, decoded, monkeypatch):
    monkeypatch.setenv("MSTAR_MAX_IMAGE_PIXELS", str(3 * 64 * 64))
    paths = [_png(tmp_path / f"img{i}.png", 64, 64, rows=0) for i in range(3)]
    budget = RequestMediaBudget(num_files=3)
    for path in paths:
        with budget.file():
            Model.load_image(None, path, "cpu")
    assert decoded == paths and budget.used["image"] == 3 * 64 * 64


def test_too_many_files_are_refused_before_any_is_loaded(tmp_path, monkeypatch):
    monkeypatch.setenv("MSTAR_MAX_MEDIA_FILES", "2")
    loaded = []
    wt = _preprocess_thread(make_model(load_image=lambda p, device: loaded.append(p)))
    paths = [_png(tmp_path / f"img{i}.png", 8, 8) for i in range(3)]
    with pytest.raises(ValueError, match="attaches 3 media files; the limit is 2"):
        wt._process_input(_image_request(paths))
    assert loaded == []


def test_a_video_is_charged_its_largest_check_not_their_sum(monkeypatch):
    """A header estimate and the decode after it count the same frames: one
    file is charged the larger, and the next file adds to it."""
    monkeypatch.setenv("MSTAR_MAX_VIDEO_BYTES", str(MIN_FRAME_BYTES * 100))
    budget = RequestMediaBudget(num_files=2)
    with budget.file():
        VideoBudget().add(64, 64, 60)
        decode = VideoBudget()
        for _ in range(60):
            decode.add(64, 64)
    assert budget.used["video"] == MIN_FRAME_BYTES * 60
    with budget.file(), pytest.raises(ValueError, match="videos decode to more than .* bytes together"):
        VideoBudget().add(64, 64, 60)


def test_outside_a_request_each_file_is_checked_alone(monkeypatch):
    monkeypatch.setenv("MSTAR_MAX_VIDEO_BYTES", str(MIN_FRAME_BYTES * 100))
    for _ in range(3):
        VideoBudget().add(64, 64, 60)


def test_vjepa2_without_frame_size_in_the_header_decodes_one_frame_to_check(monkeypatch):
    from mstar.model.vjepa2.vjepa2_model import VJepa2Model

    pulled = []
    _fake_torchcodec(monkeypatch, pulled, _Metadata(num_frames=1000, height=None, width=None))
    monkeypatch.setenv("MSTAR_MAX_VIDEO_BYTES", str(MIN_FRAME_BYTES * 63))
    model = object.__new__(VJepa2Model)
    model.config = types.SimpleNamespace(frames_per_clip=64)
    with pytest.raises(ValueError, match="MSTAR_MAX_VIDEO_BYTES"):
        model.load_video("clip.mp4", "cpu")
    assert pulled == [0]


@pytest.mark.parametrize("plan,expected", [
    (CpuPlan(frozenset(range(1)), 1), 1),
    (CpuPlan(frozenset(range(3)), 3), 3),
    (CpuPlan(frozenset(range(64)), 64), 8),
    # step_thread_core pinned the API server's result thread to CPU 0
    (CpuPlan(frozenset(range(8)), 8, result=0), 7),
])
def test_video_decodes_thread_within_the_cpus_the_plan_leaves(monkeypatch, plan, expected):
    """FFmpeg threads per decode follow the CPUs the process's plan leaves
    unpinned, at most 8, and not the API server's small preprocessing pool."""
    from mstar.model.vjepa2.vjepa2_model import VJepa2Model
    from mstar.utils import cpus as cpu_plan

    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    monkeypatch.setattr(cpu_plan, "_plan", plan)
    monkeypatch.setenv("MSTAR_MAX_VIDEO_BYTES", str(MIN_FRAME_BYTES * 4))
    opened = []
    _fake_torchcodec(monkeypatch, [], opened=opened)
    vjepa2 = object.__new__(VJepa2Model)
    vjepa2.config = types.SimpleNamespace(frames_per_clip=64)
    for load in (lambda: Model.load_video(None, "clip.mp4", "cpu"), lambda: vjepa2.load_video("clip.mp4", "cpu")):
        with pytest.raises(ValueError, match="MSTAR_MAX_VIDEO_BYTES"):
            load()
    assert [kw["num_ffmpeg_threads"] for kw in opened] == [expected, expected]


def test_probe_reads_torchcodec_metadata_without_a_scan(monkeypatch):
    opened = []
    _fake_torchcodec(monkeypatch, [], _Metadata(num_frames=10), opened=opened)
    assert probe_video("clip.mp4") == (10, 30.0, 64, 64)
    assert opened == [{"seek_mode": "approximate"}]


@pytest.mark.parametrize("color_type,channels", [(2, 3), (0, 1)])
def test_a_16_bit_png_reads_as_uint8(tmp_path, color_type, channels):
    """read_image keeps the high byte of a 16-bit PNG, so the base loader's
    divide by 255 stays in [0, 1]."""
    import numpy as np
    from PIL import Image

    samples = np.random.default_rng(0).integers(0, 65536, size=(12, 20, channels), dtype=np.uint16)
    path = _png16(tmp_path / "deep.png", samples, color_type)
    image = read_image(path)
    assert image.dtype == torch.uint8 and image.shape == (channels, 12, 20)
    assert torch.equal(image, torch.from_numpy((samples >> 8).astype(np.uint8)).permute(2, 0, 1))
    if channels == 3:
        assert torch.equal(image, torch.from_numpy(np.asarray(Image.open(path).convert("RGB"))).permute(2, 0, 1))
    loaded = Model.load_image(None, path, "cpu").data
    assert 0.0 <= loaded.min() and loaded.max() <= 1.0


def test_cosmos3_retries_pyav_on_torchcodec_clip_decode_error(tmp_path, monkeypatch):
    """When torchcodec is selected for the process but refuses a specific clip,
    Cosmos3 retries through PyAV with a fresh budget, while keeping missing
    files, OOMs, budget refusals and missing-PyAV corrupt clips distinct."""
    import errno
    import os

    from mstar.model.cosmos3.cosmos3_model import Cosmos3Model
    from mstar.model.media_limits import UndecodableMediaError

    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"fake video bytes")
    model = object.__new__(Cosmos3Model)

    # 1. Clip-decode error in torchcodec retries PyAV and charges budget cleanly once
    pyav_calls = []

    def torchcodec_refuses(self, source, indices, device, on_frames=None):
        if on_frames is not None:
            on_frames(64, 64, 2)  # partial charge before failure
        raise RuntimeError("Unsupported codec in system FFmpeg")

    def pyav_succeeds(self, source, indices, device, on_frames=None):
        pyav_calls.append(source)
        for _ in range(4):
            if on_frames is not None:
                on_frames(64, 64, 1)
        data = torch.full((4, 3, 64, 64), 255, dtype=torch.uint8, device=device)
        return media_io.VideoFrames(data, {"num_frames": 4, "average_fps": 12.0})

    _media_io_with_torchcodec(monkeypatch)
    monkeypatch.setattr(media_io._TorchcodecVideo, "decode", torchcodec_refuses)
    monkeypatch.setattr(media_io._PyAVVideo, "decode", pyav_succeeds)
    monkeypatch.setenv("MSTAR_MAX_VIDEO_BYTES", str(64 * 64 * 15 * 4))

    req_budget = RequestMediaBudget(num_files=1)
    with req_budget.file():
        out = model.load_video(str(clip), "cpu")
    assert pyav_calls == [str(clip)]
    assert out.data.shape == (4, 3, 64, 64) and out.data.dtype == torch.float32
    assert float(out.data.min()) == 1.0 and out.metadata["average_fps"] == 12.0
    assert req_budget.used["video"] == 64 * 64 * 15 * 4

    # 2. Missing file does NOT retry PyAV
    pyav_calls.clear()
    missing = tmp_path / "missing.mp4"

    def raise_missing(*_args, **_kwargs):
        raise FileNotFoundError(str(missing))

    monkeypatch.setattr(media_io._TorchcodecVideo, "decode", raise_missing)
    with pytest.raises(FileNotFoundError):
        model.load_video(str(missing), "cpu")
    assert pyav_calls == []

    # 3. OOM (MemoryError / ENOMEM RuntimeError) does NOT retry PyAV
    for exc in (MemoryError("oom"), RuntimeError(os.strerror(errno.ENOMEM))):
        def raise_oom(*_args, _exc=exc, **_kwargs):
            raise _exc

        monkeypatch.setattr(media_io._TorchcodecVideo, "decode", raise_oom)
        with pytest.raises(type(exc)):
            model.load_video(str(clip), "cpu")
        assert pyav_calls == []

    # 4. Budget refusal (plain ValueError) does NOT retry PyAV
    def over_budget(self, source, indices, device, on_frames=None):
        on_frames(64, 64, 5)

    monkeypatch.setattr(media_io._TorchcodecVideo, "decode", over_budget)
    with pytest.raises(ValueError, match="MSTAR_MAX_VIDEO_BYTES"):
        model.load_video(str(clip), "cpu")
    assert pyav_calls == []

    # 5. If PyAV is not installed, a corrupt clip stays UndecodableMediaError (400)
    monkeypatch.setattr(media_io._TorchcodecVideo, "decode", torchcodec_refuses)

    def pyav_missing(*_args, **_kwargs):
        raise ModuleNotFoundError("No module named 'av'")

    monkeypatch.setattr(media_io._PyAVVideo, "decode", pyav_missing)
    with pytest.raises(UndecodableMediaError):
        model.load_video(str(clip), "cpu")


def _stub_pyav_for_read(monkeypatch, frame_specs):
    """Stub ``av`` with one packet decoding frames of ``(height, width, fill)``."""
    from fractions import Fraction

    import numpy as np

    class _FFmpegError(Exception):
        pass

    class _Frame:
        def __init__(self, height, width, fill):
            self.height = height
            self.width = width
            self.rotation = 0
            self.format = types.SimpleNamespace(name="rgb24")
            self.colorspace = 1
            self.color_range = 1
            self._fill = fill

        def to_ndarray(self):
            return np.full((self.height, self.width, 3), self._fill, dtype=np.uint8)

    class _Packet:
        pts = 0
        dts = 0
        size = 10
        is_discard = False
        duration = 1

        def decode(self):
            return [_Frame(h, w, fill) for h, w, fill in frame_specs]

    stream = types.SimpleNamespace(
        time_base=Fraction(1, 30),
        base_rate=Fraction(30, 1),
        sample_aspect_ratio=None,
        duration=len(frame_specs),
        start_time=0,
        index=0,
        frames=len(frame_specs),
        codec_context=types.SimpleNamespace(
            thread_count=1, bit_rate=None, codec=types.SimpleNamespace(canonical_name="h264"),
            name="h264", width=frame_specs[0][1], height=frame_specs[0][0],
            format=types.SimpleNamespace(name="yuv420p"),
        ),
    )

    class _Container:
        streams = types.SimpleNamespace(video=[stream])

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def demux(self, _stream):
            yield _Packet()

    fake_av = types.ModuleType("av")
    fake_av.FFmpegError = _FFmpegError
    fake_av.open = lambda *_a, **_kw: _Container()
    monkeypatch.setitem(sys.modules, "av", fake_av)
    return fake_av


def test_pyav_duplicate_indices_charge_full_output_count_before_allocating(monkeypatch):
    """_PyAVVideo decodes unique frames once but charges on_frames for all
    output repetitions before allocating the stacked tensor."""
    _stub_pyav_for_read(monkeypatch, [(64, 64, 10), (64, 64, 20), (64, 64, 30)])
    converted = []
    real_to_tensor = media_io._RgbConverter.to_tensor

    def spy_to_tensor(self, frame):
        converted.append(frame._fill)
        return real_to_tensor(self, frame)

    monkeypatch.setattr(media_io._RgbConverter, "to_tensor", spy_to_tensor)
    told = []
    out = media_io._PyAVVideo().decode("clip.mp4", indices=[0, 0, 1], device="cpu", on_frames=lambda *f: told.append(f))
    assert out.data.shape == (3, 3, 64, 64)
    assert out.data[:, 0, 0, 0].tolist() == [10, 10, 20]
    assert converted == [10, 20]
    assert told == [(64, 64, 2), (64, 64, 1)]
    assert sum(count for _, _, count in told) == 3

    # Budget with capacity 2 refuses [0, 0, 1] before allocating the 3-frame tensor
    monkeypatch.setenv("MSTAR_MAX_VIDEO_BYTES", str(MIN_FRAME_BYTES * 2))
    stacked = []
    real_stack = torch.stack
    monkeypatch.setattr(torch, "stack", lambda tensors: stacked.append(len(tensors)) or real_stack(tensors))
    with pytest.raises(ValueError, match="MSTAR_MAX_VIDEO_BYTES"):
        media_io._PyAVVideo().decode("clip.mp4", indices=[0, 0, 1], device="cpu", on_frames=VideoBudget().add)
    assert stacked == []


def test_pyav_on_frames_charges_each_frames_changed_dimensions(monkeypatch):
    """When frame dimensions change mid-stream, each kept frame (including
    duplicates) is charged at its own (height, width)."""
    _stub_pyav_for_read(monkeypatch, [(64, 64, 10), (96, 128, 20)])
    told = []
    out = media_io._PyAVVideo().decode("clip.mp4", indices=[1, 1], device="cpu", on_frames=lambda *f: told.append(f))
    assert out.data.shape == (2, 3, 96, 128)
    assert told == [(96, 128, 2)]

    # Budget fits two 64x64 frames but not two 96x128 frames
    monkeypatch.setenv("MSTAR_MAX_VIDEO_BYTES", str(MIN_FRAME_BYTES * 2))
    with pytest.raises(ValueError, match="MSTAR_MAX_VIDEO_BYTES"):
        media_io._PyAVVideo().decode("clip.mp4", indices=[1, 1], device="cpu", on_frames=VideoBudget().add)


def test_pyav_video_memory_error_propagates_directly(monkeypatch, tmp_path):
    """av.error.MemoryError (subclass of both av.FFmpegError and MemoryError)
    must propagate as MemoryError rather than RuntimeError."""
    from mstar.model.media_limits import decoding_upload

    class _FFmpegError(Exception):
        pass

    class _AvMemoryError(_FFmpegError, MemoryError):
        pass

    fake_av = types.ModuleType("av")
    fake_av.FFmpegError = _FFmpegError

    def raise_oom(*_args, **_kwargs):
        raise _AvMemoryError("Cannot allocate memory")

    fake_av.open = raise_oom
    monkeypatch.setitem(sys.modules, "av", fake_av)
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"fake")
    with pytest.raises(MemoryError):
        with decoding_upload(str(clip), "the video", ffmpeg="video"):
            media_io._PyAVVideo().decode(str(clip), indices=None, device="cpu")


def test_rgb_converter_passes_colorspace_and_range_to_buffer(monkeypatch):
    """_RgbConverter passes frame colorspace and color_range in the libavfilter
    buffer args and rebuilds the graph when either changes."""
    from fractions import Fraction

    import numpy as np

    added = []

    class _Node:
        def link_to(self, _other):
            pass

    class _Graph:
        def add(self, name, args=None):
            added.append((name, args))
            return _Node()

        def configure(self):
            pass

        def push(self, frame):
            self._frame = frame

        def pull(self):
            return types.SimpleNamespace(
                to_ndarray=lambda: np.zeros((self._frame.height, self._frame.width, 3), dtype=np.uint8),
            )

    fake_av = types.ModuleType("av")
    fake_av.filter = types.SimpleNamespace(Graph=_Graph)
    monkeypatch.setitem(sys.modules, "av", fake_av)

    conv = media_io._RgbConverter(Fraction(1, 30))
    f1 = types.SimpleNamespace(
        width=64, height=48, format=types.SimpleNamespace(name="yuv420p10le"),
        colorspace=1, color_range=1, rotation=0,
    )
    f2 = types.SimpleNamespace(
        width=64, height=48, format=types.SimpleNamespace(name="yuv420p10le"),
        colorspace=9, color_range=2, rotation=0,
    )
    assert conv.to_tensor(f1).shape == (3, 48, 64)
    assert conv.to_tensor(f1).shape == (3, 48, 64)  # cached
    assert conv.to_tensor(f2).shape == (3, 48, 64)  # rebuilt for new colorspace/range
    buffers = [args for name, args in added if name == "buffer"]
    assert len(buffers) == 2
    assert "colorspace=1" in buffers[0] and "range=1" in buffers[0]
    assert "colorspace=9" in buffers[1] and "range=2" in buffers[1]


@pytest.mark.parametrize(("frames", "stream_duration", "container_duration", "expected"), [
    (0, None, 2_000_000, 48),
    (-5, -1000, 2_000_000, 48),
    (0, -1000, -2_000_000, None),
    (-5, None, None, None),
], ids=["webm", "negative-stream", "negative-durations", "negative-count"])
def test_probe_video_pyav_counts_frames_from_the_first_positive_length(
    monkeypatch, frames, stream_duration, container_duration, expected,
):
    """Without a frame count (as in WebM) the length comes from the stream, then the container. A
    header's count or duration below zero is skipped, and with no other the file has no probe."""
    from fractions import Fraction

    monkeypatch.setitem(sys.modules, "torchcodec.decoders", None)
    stream = types.SimpleNamespace(
        average_rate=Fraction(24, 1), guessed_rate=None, base_rate=None,
        frames=frames, duration=stream_duration, time_base=Fraction(1, 1000),
        codec_context=types.SimpleNamespace(height=360, width=640),
    )

    class _Container:
        duration = container_duration
        streams = types.SimpleNamespace(video=[stream])

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    fake_av = types.ModuleType("av")
    fake_av.time_base = 1_000_000
    fake_av.open = lambda *_a, **_kw: _Container()
    monkeypatch.setitem(sys.modules, "av", fake_av)
    assert probe_video("clip.webm") == (expected and (expected, 24.0, 360, 640))


def test_probe_video_ignores_a_negative_torchcodec_frame_count(monkeypatch):
    monkeypatch.setitem(sys.modules, "av", None)
    _fake_torchcodec(monkeypatch, [], _Metadata(num_frames=-10))
    assert probe_video("clip.mp4") is None


def test_read_video_whole_budgeted_converts_through_rgb_converter(monkeypatch):
    """read_video_whole_budgeted converts frames via _RgbConverter instead of
    frame.to_ndarray(format='rgb24')."""
    from fractions import Fraction

    converted = []

    class _Frame:
        height = 48
        width = 64
        time = 0.0
        rotation = 0

        def to_ndarray(self, *args, **kwargs):
            raise AssertionError("must convert through _RgbConverter, not frame.to_ndarray(format='rgb24')")

    stream = types.SimpleNamespace(average_rate=Fraction(4, 1), time_base=Fraction(1, 4))

    class _Container:
        streams = types.SimpleNamespace(video=[stream])

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def decode(self, _stream):
            return [_Frame() for _ in range(4)]

    fake_av = types.ModuleType("av")
    fake_av.open = lambda *_a, **_kw: _Container()
    monkeypatch.setitem(sys.modules, "av", fake_av)
    monkeypatch.setattr(
        media_io._RgbConverter, "to_tensor",
        lambda self, frame: converted.append(frame) or torch.zeros(3, 48, 64, dtype=torch.uint8),
    )
    vision = types.ModuleType("qwen_omni_utils.v2_5.vision_process")
    vision.smart_nframes = lambda ele, total_frames, video_fps: 2
    for name in ("qwen_omni_utils", "qwen_omni_utils.v2_5"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "qwen_omni_utils.v2_5.vision_process", vision)

    video, meta, _ = read_video_whole_budgeted({"video": "clip.webm"})
    assert len(converted) == 4
    assert video.shape == (2, 3, 48, 64) and meta["total_num_frames"] == 4


def test_ffmpeg_unavailable_separates_audio_and_video_for_partial_installs(tmp_path, monkeypatch):
    """A host with video-only torchcodec and a broken (OSError) PyAV install
    reports FFmpeg available for video (400 on corrupt video) but unavailable
    for audio (500 on audio decode failure)."""
    from mstar.model.media_limits import UndecodableMediaError, decoding_upload, ffmpeg_unavailable

    def refuse(*_args, **_kwargs):
        raise RuntimeError("Invalid data found")

    decoders = types.ModuleType("torchcodec.decoders")
    decoders.AudioDecoder = refuse
    decoders.VideoDecoder = refuse
    tc = types.ModuleType("torchcodec")
    tc.decoders, tc.ffmpeg_major_version = decoders, 7
    monkeypatch.setitem(sys.modules, "torchcodec", tc)
    monkeypatch.setitem(sys.modules, "torchcodec.decoders", decoders)

    broken_av = tmp_path / "broken_av" / "av"
    broken_av.mkdir(parents=True)
    (broken_av / "__init__.py").write_text('raise OSError("libfoo.so: cannot open shared object file")\n')
    monkeypatch.syspath_prepend(str(tmp_path / "broken_av"))
    monkeypatch.delitem(sys.modules, "av", raising=False)
    media_io._decoders.cache_clear()
    try:
        assert ffmpeg_unavailable("video") is None
        assert ffmpeg_unavailable("audio") is not None

        clip = tmp_path / "clip.bin"
        clip.write_bytes(b"corrupt")
        with pytest.raises(UndecodableMediaError):
            with decoding_upload(str(clip), "the video", ffmpeg="video"):
                raise RuntimeError("Invalid data found")
        with pytest.raises(RuntimeError) as exc_info:
            with decoding_upload(str(clip), "the audio", ffmpeg="audio"):
                raise RuntimeError("could not decode audio")
        assert not isinstance(exc_info.value, UndecodableMediaError)
    finally:
        media_io._decoders.cache_clear()
