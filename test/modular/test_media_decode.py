"""media_io without torchcodec, as on ROCm. Runs the PyAV/soundfile
fallbacks on small generated clips and checks they return torchcodec's
layouts and metadata keys."""

import io
import sys
import types
import wave

import numpy as np
import pytest
import torch

av = pytest.importorskip("av")

from mstar.model.components import media_io  # noqa: E402

# torchcodec 0.16's VideoStreamMetadata fields
TORCHCODEC_VIDEO_KEYS = {
    "duration_seconds_from_header", "begin_stream_seconds_from_header", "bit_rate", "codec",
    "stream_index", "duration_seconds", "begin_stream_seconds", "begin_stream_seconds_from_content",
    "end_stream_seconds_from_content", "width", "height", "num_frames_from_header",
    "num_frames_from_content", "average_fps_from_header", "pixel_aspect_ratio", "rotation",
    "color_primaries", "color_space", "color_transfer_characteristic", "pixel_format",
    "end_stream_seconds", "num_frames", "average_fps",
}


@pytest.fixture(autouse=True)
def without_torchcodec(monkeypatch):
    """Pick the decoders again with torchcodec unimportable."""
    monkeypatch.setitem(sys.modules, "torchcodec", None)
    monkeypatch.setitem(sys.modules, "torchcodec.decoders", None)
    media_io._decoders.cache_clear()
    yield
    media_io._decoders.cache_clear()


def _clip(path, frames=8, fps=4, rotation=None, container_options=None):
    # a bar that grows 8 columns per frame to check order, and a white
    # square in the top-left corner to check orientation
    with av.open(str(path), "w", container_options=container_options) as out:
        stream = out.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        stream.options = {"threads": "1"}
        if rotation is not None:
            stream.set_display_rotation(rotation)
        for t in range(frames):
            img = np.zeros((48, 64, 3), np.uint8)
            img[16:, : 8 * (t + 1)] = 200
            img[:6, :6] = 255
            for packet in stream.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return str(path)


def _bar_widths(frames: torch.Tensor) -> list[int]:
    return (frames[:, :, 16:].float().mean(dim=(1, 2)) > 100).sum(dim=-1).tolist()


def _wav(rate=8000, seconds=1.0, channels=2) -> bytes:
    t = np.arange(int(rate * seconds)) / rate
    tone = 0.5 * np.sin(2 * np.pi * 440 * t)
    pcm = (np.repeat(tone[:, None], channels, axis=1) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_falls_back_without_torchcodec():
    assert not media_io.uses_torchcodec()
    assert media_io._decoders().audio.name == "pyav+soundfile"
    assert media_io._decoders().video.name == "pyav"


def test_uses_a_working_torchcodec(monkeypatch):
    calls = []

    class Samples:
        data = torch.zeros(1, 4)
        sample_rate = 16000

    class AudioDecoder:
        def __init__(self, source, sample_rate=None, num_channels=None):
            calls.append((source, sample_rate, num_channels))

        def get_all_samples(self):
            return Samples()

    fake = types.ModuleType("torchcodec.decoders")
    fake.AudioDecoder = AudioDecoder
    fake.VideoDecoder = object
    monkeypatch.setitem(sys.modules, "torchcodec", types.ModuleType("torchcodec"))
    monkeypatch.setitem(sys.modules, "torchcodec.decoders", fake)
    media_io._decoders.cache_clear()
    assert media_io.uses_torchcodec()
    out = media_io.decode_audio("x.wav", 16000, 1)
    assert calls[-1] == ("x.wav", 16000, 1) and out.data.shape == (1, 4)


def test_a_torchcodec_that_cannot_decode_is_not_used(monkeypatch):
    class AudioDecoder:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("Could not load libtorchcodec")

    fake = types.ModuleType("torchcodec.decoders")
    fake.AudioDecoder = AudioDecoder
    fake.VideoDecoder = object
    tc = types.ModuleType("torchcodec")
    tc.ffmpeg_major_version = 7
    monkeypatch.setitem(sys.modules, "torchcodec", tc)
    monkeypatch.setitem(sys.modules, "torchcodec.decoders", fake)
    media_io._decoders.cache_clear()
    # Video-only FFmpeg build: audio falls back to PyAV/soundfile while video keeps torchcodec.
    assert isinstance(media_io._decoders().audio, media_io._FallbackAudio)
    assert media_io.uses_torchcodec()
    # When torchcodec has no FFmpeg libraries at all, video falls back to PyAV too.
    tc.ffmpeg_major_version = None
    media_io._decoders.cache_clear()
    assert not media_io.uses_torchcodec()


def test_decode_video_all_frames(tmp_path):
    frames, metadata = media_io.decode_video(_clip(tmp_path / "a.mp4"))
    assert frames.shape == (8, 3, 48, 64) and frames.dtype == torch.uint8
    # lossy codec: the bar's edge may blur by a column
    assert all(abs(n - 8 * (t + 1)) <= 2 for t, n in enumerate(_bar_widths(frames)))
    assert set(metadata) == TORCHCODEC_VIDEO_KEYS
    assert metadata["num_frames"] == metadata["num_frames_from_content"] == 8
    assert metadata["average_fps"] == 4.0 and metadata["duration_seconds"] == 2.0
    assert (metadata["width"], metadata["height"]) == (64, 48)
    assert metadata["codec"] == "h264" and metadata["pixel_format"] == "yuv420p"


def test_metadata_alone_matches_a_full_decode(tmp_path):
    path = _clip(tmp_path / "a.mp4")
    assert media_io.video_metadata(path) == media_io.decode_video(path).metadata


def test_decode_video_at_indices(tmp_path):
    path = _clip(tmp_path / "a.mp4")
    everything = media_io.decode_video(path).data
    picked = media_io.decode_video(path, indices=[7, 0, 3, 3]).data
    assert torch.equal(picked, everything[[7, 0, 3, 3]])
    with pytest.raises(IndexError):
        media_io.decode_video(path, indices=[8])


def test_sample_video_chooses_from_metadata(tmp_path):
    path = _clip(tmp_path / "a.mp4")
    seen = []

    def choose(metadata):
        seen.append(metadata["num_frames"])
        return list(range(0, metadata["num_frames"], 3))

    frames = media_io.sample_video(path, choose)
    assert seen == [8] and frames.data.shape[0] == 3
    assert torch.equal(frames.data, media_io.decode_video(path).data[[0, 3, 6]])


def test_on_frames_hears_of_each_kept_frame_and_can_stop_the_decode(tmp_path):
    path = _clip(tmp_path / "a.mp4")
    told = []
    media_io.decode_video(path, on_frames=lambda *frames: told.append(frames))
    assert told == [(48, 64, 1)] * 8
    told.clear()
    media_io.sample_video(path, lambda _meta: [7, 0, 3, 3], on_frames=lambda *frames: told.append(frames))
    assert told == [(48, 64, 1), (48, 64, 2), (48, 64, 1)]
    assert sum(count for _, _, count in told) == 4

    def over_two(*frames):
        told.append(frames)
        if len(told) > 2:
            raise ValueError("over budget")

    told.clear()
    with pytest.raises(ValueError, match="over budget"):
        media_io.decode_video(path, on_frames=over_two)
    assert len(told) == 3


def test_duplicate_video_indices_charge_full_frame_count(tmp_path, monkeypatch):
    """Repeated indices decode each unique frame once, but on_frames charges
    the full output frame count (including duplicates) before allocating."""
    from mstar.model.media_limits import MIN_FRAME_PIXELS, VideoBudget

    path = _clip(tmp_path / "a.mp4")
    told = []
    out = media_io.decode_video(path, indices=[0, 0, 1], on_frames=lambda *f: told.append(f))
    assert out.data.shape == (3, 3, 48, 64)
    assert told == [(48, 64, 2), (48, 64, 1)]
    assert sum(count for _, _, count in told) == 3
    monkeypatch.setenv("MSTAR_MAX_VIDEO_PIXELS", str(MIN_FRAME_PIXELS * 2))
    with pytest.raises(ValueError, match="MSTAR_MAX_VIDEO_PIXELS"):
        media_io.decode_video(path, indices=[0, 0, 1], on_frames=VideoBudget().add)


def test_decode_video_from_bytes(tmp_path):
    path = _clip(tmp_path / "a.mp4")
    with open(path, "rb") as f:
        data = f.read()
    assert torch.equal(media_io.decode_video(data).data, media_io.decode_video(path).data)


def test_rotated_video_comes_out_upright(tmp_path):
    upright = media_io.decode_video(_clip(tmp_path / "a.mp4")).data
    frames, metadata = media_io.decode_video(_clip(tmp_path / "r.mp4", rotation=90))
    # rotated 90 degrees counter-clockwise like torchcodec does, so width and height swap
    assert frames.shape == (8, 3, 64, 48)
    assert metadata["rotation"] == 90.0 and (metadata["width"], metadata["height"]) == (48, 64)
    assert torch.equal(frames, torch.rot90(upright, 1, dims=(2, 3)))


def test_encode_video_round_trips(tmp_path):
    frames = media_io.decode_video(_clip(tmp_path / "a.mp4")).data
    media_io.encode_video(frames, 4.0, tmp_path / "b.mp4")
    again, metadata = media_io.decode_video(tmp_path / "b.mp4")
    assert again.shape == frames.shape and metadata["average_fps"] == 4.0
    assert (again.float() - frames.float()).abs().mean() < 4


def test_decode_audio_resamples_and_mixes_like_ffmpeg():
    samples = media_io.decode_audio(_wav(channels=2), sample_rate=16000, num_channels=1)
    assert samples.sample_rate == 16000 and samples.data.shape == (1, 16000)
    assert samples.data.dtype == torch.float32
    # FFmpeg's stereo-to-mono matrix weights each channel by 1/sqrt(2)
    assert abs(samples.data.abs().max().item() - 0.5 * 2 ** 0.5) < 0.01
    native = media_io.decode_audio(_wav(channels=2))
    assert native.sample_rate == 8000 and native.data.shape == (2, 8000)


def test_audio_needing_no_conversion_is_read_by_libsndfile(monkeypatch):
    pytest.importorskip("soundfile")
    decoders = media_io._decoders().audio
    used = []
    for name in ("_pyav", "_soundfile"):
        backend = getattr(decoders, name)
        monkeypatch.setattr(backend, "decode", lambda *a, _n=name, _f=backend.decode: used.append(_n) or _f(*a))
    as_is = media_io.decode_audio(_wav(rate=16000, channels=1), sample_rate=16000, num_channels=1)
    converted = media_io.decode_audio(_wav(rate=8000, channels=1), sample_rate=16000, num_channels=1)
    assert used == ["_soundfile", "_pyav"]
    assert as_is.data.shape == (1, 16000) and converted.data.shape == (1, 16000)


def test_a_libsndfile_failure_falls_through_to_pyav_without_its_text(monkeypatch):
    """A file read as is whose body libsndfile fails on goes to PyAV; when both
    fail, the error carries neither decoder's text, which can name the server path."""
    pytest.importorskip("soundfile")
    dec = media_io._FallbackAudio()
    wav = _wav(rate=16000, channels=1)

    def fails(*_args):
        raise RuntimeError("Error reading '/srv/uploads/alice/clip.wav': Internal psf_fseek() failed.")

    monkeypatch.setattr(dec._soundfile, "decode", fails)
    assert dec._as_is(wav, 16000, 1)
    assert dec.decode(wav, 16000, 1).data.shape == (1, 16000)
    monkeypatch.setattr(dec._pyav, "decode", fails)
    with pytest.raises(media_io._AudioDecodeError) as err:
        dec.decode(wav, 16000, 1)
    assert "/srv" not in str(err.value)


def test_without_av_libsndfile_converts_and_what_it_cannot_read_is_the_servers_error(monkeypatch):
    pytest.importorskip("soundfile")
    pytest.importorskip("torchaudio")
    monkeypatch.setitem(sys.modules, "av", None)
    dec = media_io._FallbackAudio()
    out = dec.decode(_wav(rate=8000, channels=2), 16000, 1)
    assert out.sample_rate == 16000 and out.data.shape == (1, 16000)
    # no FFmpeg for a container libsndfile can't open: a 500, not the file's 400
    with pytest.raises(ImportError):
        dec.decode(b"hello world" * 100, 16000, 1)


def test_an_out_of_range_header_rate_is_refused_before_decoding():
    """The frame limit scales with the rate, so a forged one is refused up
    front, as a refusal neither decoder retries."""
    from mstar.api_server.media_io import MAX_SAMPLE_RATE, AudioRefusedError

    forged = _wav(rate=MAX_SAMPLE_RATE + 1, seconds=0.01, channels=1)
    with pytest.raises(AudioRefusedError, match="unsupported sample rate"):
        media_io._PyAVAudio().decode(forged, None, None, max_seconds=1.0)
    with pytest.raises(AudioRefusedError, match="unsupported sample rate"):
        media_io.decode_audio_capped(forged, 1.0)


def test_pyav_decoding_nothing_lets_libsndfile_try():
    """FFmpeg can find an audio stream it decodes nothing from: an error the
    fallback answers with libsndfile, not an empty clip."""
    pytest.importorskip("soundfile")
    empty = _wav(seconds=0, channels=1)
    with pytest.raises(ValueError, match="no decodable audio frame"):
        media_io._PyAVAudio().decode(empty, 16000, 1)
    assert media_io._FallbackAudio().decode(empty, 16000, 1).data.shape == (1, 0)


def test_audio_header_reads_the_rate_and_length_without_decoding(monkeypatch):
    decoders = media_io._decoders().audio
    for name in ("_pyav", "_soundfile"):
        monkeypatch.setattr(getattr(decoders, name), "decode", lambda *a: pytest.fail("decoded"))
    assert media_io.audio_header(_wav(rate=8000, seconds=1.5)) == (8000, pytest.approx(1.5))


def test_a_header_without_a_sample_count_gives_no_length(tmp_path):
    """libsndfile reports 2**63 - 1 frames for a FLAC whose STREAMINFO has no
    sample count (one written to a pipe); that is no length, not an enormous one."""
    sf = pytest.importorskip("soundfile")
    path = tmp_path / "pipe.flac"
    sf.write(str(path), np.zeros(8000, np.int16), 8000, format="FLAC", subtype="PCM_16")
    data = bytearray(path.read_bytes())
    # STREAMINFO's 36-bit sample count ends at byte 25, then 16 bytes of MD5
    data[21] &= 0xF0
    data[22:42] = bytes(20)
    path.write_bytes(bytes(data))
    assert media_io.audio_header(str(path)) == (8000, None)


@pytest.mark.parametrize(("rate", "path"), [(8000, "_pyav"), (16000, "_soundfile")])
def test_a_bounded_decode_stops_at_max_seconds(monkeypatch, rate, path):
    """Through PyAV (resampled) and libsndfile (read as is) alike."""
    pytest.importorskip("soundfile")
    decoders = media_io._decoders().audio
    used = []
    backend = getattr(decoders, path)
    monkeypatch.setattr(backend, "decode", lambda *a, _f=backend.decode: used.append(path) or _f(*a))
    samples = media_io.decode_audio(
        _wav(rate=rate, seconds=5.0, channels=1), sample_rate=16000, num_channels=1, max_seconds=2.0,
    )
    assert used == [path] and samples.data.shape == (1, 32000)
    whole = media_io.decode_audio(_wav(rate=rate, seconds=1.0, channels=1), 16000, 1, max_seconds=2.0)
    assert whole.data.shape == (1, 16000)


def test_audio_only_libsndfile_reads_falls_through_to_soundfile():
    sf = pytest.importorskip("soundfile")
    if "MAT5" not in sf.available_formats():
        pytest.skip("this libsndfile cannot write MAT5")
    buf = io.BytesIO()
    sf.write(buf, np.zeros(800, np.float32), 8000, format="MAT5")
    samples = media_io.decode_audio(buf.getvalue(), sample_rate=16000, num_channels=1)
    assert samples.data.shape == (1, 1600)


def test_undecodable_audio_is_a_value_error(tmp_path):
    from mstar.model.base import Model
    from mstar.model.media_limits import UndecodableMediaError

    with pytest.raises(ValueError, match="could not decode audio"):
        media_io.decode_audio(b"hello world" * 100)

    corrupt = tmp_path / "corrupt.m4a"
    corrupt.write_bytes(b"\x00\x00\x00\x18ftypM4A " + b"not audio" * 100)
    model = types.SimpleNamespace(AUDIO_INPUT_RATE=16_000, MAX_AUDIO_SECONDS=60.0)
    with pytest.raises(UndecodableMediaError, match="could not decode the audio") as err:
        Model.load_audio(model, str(corrupt), "cpu")
    assert str(tmp_path) not in str(err.value)


def test_model_load_audio_and_video(tmp_path):
    from mstar.model.base import Model

    (tmp_path / "a.wav").write_bytes(_wav(channels=1))
    model = types.SimpleNamespace(AUDIO_INPUT_RATE=16_000, MAX_AUDIO_SECONDS=60.0)
    out = Model.load_audio(model, str(tmp_path / "a.wav"), "cpu")
    assert out.data.shape == (16000,) and out.data.dtype == torch.float32
    assert out.metadata == dict(sample_rate=16000, num_channels=1)

    out = Model.load_video(None, _clip(tmp_path / "a.mp4"), "cpu")
    assert out.data.shape == (8, 3, 48, 64) and out.data.dtype == torch.float32
    assert 0.0 <= out.data.min() and out.data.max() <= 1.0
    assert out.metadata["average_fps"] == 4.0


def test_vjepa2_samples_frames_uniformly(tmp_path):
    from mstar.model.vjepa2.vjepa2_model import VJepa2Model

    model = VJepa2Model.__new__(VJepa2Model)
    model.config = types.SimpleNamespace(frames_per_clip=4)
    out = model.load_video(_clip(tmp_path / "a.mp4"), "cpu")
    assert out.metadata["sampled_indices"] == [0, 2, 4, 6]
    assert out.metadata["original_num_frames"] == 8
    # load_video returns the file's bytes; process_prompt decodes the sampled frames from them
    from mstar.model.components.video_decode import decode_frames_at

    widths = _bar_widths(decode_frames_at(out.data, out.metadata["sampled_indices"]))
    assert all(abs(n - 8 * (t + 1)) <= 2 for t, n in zip([0, 2, 4, 6], widths, strict=True))


def test_qwen3_omni_video_matches_qwen_omni_utils(tmp_path, monkeypatch):
    """Our media_io reader gives the same frames through fetch_video as
    fetch_video's torchcodec reader, run here against a fake torchcodec backed
    by media_io."""
    vp = pytest.importorskip("qwen_omni_utils.v2_5.vision_process")
    from mstar.model.qwen3_omni.video_reader import header_charged, install_budgeted_readers

    path = _clip(tmp_path / "a.mp4", frames=24, fps=8)
    pyav_video = media_io._PyAVVideo()
    cached_meta = pyav_video.metadata(path)

    class VideoDecoder:
        def __init__(self, source, **kwargs):
            self.source = source
            self.metadata = types.SimpleNamespace(**cached_meta)

        def get_frames_at(self, indices):
            return types.SimpleNamespace(data=pyav_video.decode(self.source, indices=indices, device="cpu").data)

    fake = types.ModuleType("torchcodec.decoders")
    fake.VideoDecoder = VideoDecoder
    monkeypatch.setitem(sys.modules, "torchcodec", types.ModuleType("torchcodec"))
    monkeypatch.setitem(sys.modules, "torchcodec.decoders", fake)
    monkeypatch.setattr(vp, "get_video_reader_backend", lambda: "torchcodec")
    expected, expected_fps = vp.fetch_video(
        {"video": path}, return_video_sample_fps=True, image_patch_size=14, return_video_metadata=False,
    )

    backends = dict(vp.VIDEO_READER_BACKENDS)
    monkeypatch.setattr(media_io, "uses_torchcodec", lambda: False)
    install_budgeted_readers(backends)
    monkeypatch.setattr(vp, "VIDEO_READER_BACKENDS", backends)
    with header_charged(True):
        video, fps = vp.fetch_video(
            {"video": path}, return_video_sample_fps=True, image_patch_size=14, return_video_metadata=False,
        )
    assert fps == expected_fps
    assert video.shape == expected.shape and torch.equal(video, expected)


def _m4a(path, rate=16000, seconds=1.5) -> str:
    path = str(path)
    with av.open(path, "w", format="mp4") as out:
        stream = out.add_stream("aac", rate=rate, layout="mono")
        total = int(rate * seconds)
        for start in range(0, total, 1024):
            n = min(1024, total - start)
            t = np.arange(start, start + n, dtype=np.float32) / rate
            samples = (0.3 * np.sin(2 * np.pi * 440 * t)).reshape(1, -1)
            frame = av.AudioFrame.from_ndarray(samples, format="fltp", layout="mono")
            frame.sample_rate, frame.pts = rate, start
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    return path


def _video_only_ffmpeg(monkeypatch, *, force_audio: bool = False):
    """torchcodec imports and decodes video, while its FFmpeg lacks audio decoders.
    With ``force_audio=True``, ``_decoders()`` keeps ``_TorchcodecAudio`` selected
    so callers must avoid torchcodec on their own (e.g. via libsndfile)."""
    calls = []

    class AudioDecoder:
        def __init__(self, *args, **kwargs):
            calls.append(args[0] if args else None)
            raise RuntimeError("Invalid data found when processing input")

    fake = types.ModuleType("torchcodec.decoders")
    fake.AudioDecoder = AudioDecoder
    fake.VideoDecoder = object
    tc = types.ModuleType("torchcodec")
    tc.decoders = fake
    tc.ffmpeg_major_version = 7
    monkeypatch.setitem(sys.modules, "torchcodec", tc)
    monkeypatch.setitem(sys.modules, "torchcodec.decoders", fake)
    if force_audio:
        monkeypatch.setattr(media_io, "_torchcodec_audio_unusable", lambda: None)
    media_io._decoders.cache_clear()
    return calls


def test_video_only_ffmpeg_routes_audio_loaders_to_fallback(monkeypatch, tmp_path):
    """When video uses torchcodec and audio falls back to PyAV/soundfile, a
    valid M4A succeeds through decode_media_capped, Model.load_audio and
    _check_ref_audio_media without calling torchcodec's AudioDecoder."""
    from mstar.api_server import media_io as api_media
    from mstar.model.base import Model

    path = _m4a(tmp_path / "clip.m4a")
    calls = _video_only_ffmpeg(monkeypatch)
    assert media_io.uses_torchcodec()
    assert not media_io.uses_torchcodec_audio()
    calls.clear()

    capped = api_media.decode_media_capped(path, 16000, max_seconds=5.0)
    assert capped.ndim == 1 and capped.numel() > 16000

    model = types.SimpleNamespace(AUDIO_INPUT_RATE=16_000, MAX_AUDIO_SECONDS=60.0)
    loaded = Model.load_audio(model, path, "cpu")
    assert loaded.data.ndim == 1 and loaded.data.numel() > 16000

    api_media._check_ref_audio_media(path)
    assert calls == []


def _tone(rate, seconds=0.5, channels=1):
    t = np.arange(int(rate * seconds)) / rate
    mono = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    return np.stack([mono] * channels, axis=1)


@pytest.mark.parametrize(
    ("ext", "subtype"), [("wav", "PCM_16"), ("flac", "PCM_16"), ("ogg", "VORBIS"), ("mp3", "MPEG_LAYER_III")],
)
@pytest.mark.parametrize(("rate", "channels"), [(16_000, 1), (24_000, 2)])
def test_common_containers_decode_without_ffmpeg(tmp_path, monkeypatch, ext, subtype, rate, channels):
    from mstar.model.base import Model

    sf = pytest.importorskip("soundfile")
    if subtype not in sf.available_subtypes(ext.upper() if ext != "mp3" else "MP3"):
        pytest.skip(f"this libsndfile cannot write {subtype}")
    calls = _video_only_ffmpeg(monkeypatch, force_audio=True)
    path = tmp_path / f"clip.{ext}"
    sf.write(path, _tone(rate, channels=channels), rate, subtype=subtype)
    base = types.SimpleNamespace(AUDIO_INPUT_RATE=Model.AUDIO_INPUT_RATE, MAX_AUDIO_SECONDS=Model.MAX_AUDIO_SECONDS)

    out = Model.load_audio(base, str(path), "cpu")

    assert calls == []
    assert out.metadata == {"sample_rate": 16_000, "num_channels": 1}
    assert out.data.dtype == torch.float32 and out.data.dim() == 1
    assert abs(out.data.numel() - 8_000) <= 1_200  # MP3 adds encoder delay and padding
    assert 0.4 < out.data.abs().max().item() < 0.6


def test_16k_wav_samples_are_exact_and_other_containers_reach_torchcodec(tmp_path, monkeypatch):
    from mstar.model.base import Model

    sf = pytest.importorskip("soundfile")
    calls = _video_only_ffmpeg(monkeypatch, force_audio=True)
    base = types.SimpleNamespace(AUDIO_INPUT_RATE=Model.AUDIO_INPUT_RATE, MAX_AUDIO_SECONDS=Model.MAX_AUDIO_SECONDS)
    wav = tmp_path / "clip.wav"
    tone = _tone(16_000)
    sf.write(wav, tone, 16_000, subtype="FLOAT")

    out = Model.load_audio(base, str(wav), "cpu")
    assert calls == []
    assert torch.equal(out.data, torch.from_numpy(tone[:, 0]))

    m4a = tmp_path / "clip.m4a"
    m4a.write_bytes(b"\x00\x00\x00\x18ftypM4A " + b"\x00" * 64)
    with pytest.raises(ValueError, match="could not decode"):
        Model.load_audio(base, str(m4a), "cpu")
    assert calls == [str(m4a)]


def test_omnivoice_reads_a_wav_reference_without_ffmpeg(tmp_path, monkeypatch):
    """The cloning reference, end to end: the API check, then the loader at the codec rate."""
    import base64

    from mstar.api_server.openai import adapters
    from mstar.api_server.openai.protocol import SpeechRequest
    from mstar.model.omnivoice.omnivoice_model import OmniVoiceModel

    sf = pytest.importorskip("soundfile")
    calls = _video_only_ffmpeg(monkeypatch, force_audio=True)
    clip = tmp_path / "ref.wav"
    sf.write(clip, _tone(24_000, seconds=1.0), 24_000, subtype="PCM_16")
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    req = SpeechRequest(input="hi", ref_audio=base64.b64encode(clip.read_bytes()).decode(), ref_text="hi")
    (path,) = adapters.OmniVoiceAdapter().speech_to_request(req, uploads).file_paths["audio"]

    out = OmniVoiceModel("k2-fsa/OmniVoice").load_audio(path, "cpu")

    assert calls == []
    assert out.metadata == {"sample_rate": 24_000, "num_channels": 1}
    assert out.data.numel() == 24_000


def test_the_transcription_planner_reads_an_ffmpeg_header_without_torchcodec(tmp_path):
    """So a short upload libsndfile can't open is sent whole rather than
    decoded in the frontend first, as where torchcodec loads."""
    from mstar.api_server.openai.audio_windows import WindowPlanner, audio_duration_seconds

    path = _m4a(tmp_path / "clip.m4a", seconds=1.5)
    assert audio_duration_seconds(path) == pytest.approx(1.5, abs=0.2)
    assert not WindowPlanner(path, 30.0, tmp_path).decodes


def test_omnilingual_asr_uses_pyav_without_torchcodec_ffmpeg_and_500s_without_both(monkeypatch, tmp_path):
    """With torchcodec lacking FFmpeg: Omnilingual ASR decodes a valid M4A via
    PyAV when av is installed, and raises a server error (not ValueError/400)
    when av is missing too."""
    from mstar.model.omnilingual_asr import audio as omni_audio

    m4a = _m4a(tmp_path / "clip.m4a")
    garbage = tmp_path / "garbage.wav"
    garbage.write_bytes(b"RIFF\x24\x00\x00\x00WAVE" + b"not audio" * 400)

    def refuse(*args, **kwargs):
        raise RuntimeError("Could not load libtorchcodec")

    fake = types.ModuleType("torchcodec.decoders")
    fake.AudioDecoder = fake.VideoDecoder = refuse
    tc = types.ModuleType("torchcodec")
    tc.decoders = fake
    tc.ffmpeg_major_version = None
    monkeypatch.setitem(sys.modules, "torchcodec", tc)
    monkeypatch.setitem(sys.modules, "torchcodec.decoders", fake)
    media_io._decoders.cache_clear()

    # av installed: valid M4A decodes cleanly; corrupt file is a 400 (ValueError)
    data, sr = omni_audio.decode_file(m4a)
    assert sr == 16000 and data.numel() > 16000
    with pytest.raises(ValueError):
        omni_audio.decode_file(str(garbage))

    # neither torchcodec FFmpeg nor av: both raise ImportError (500), never ValueError (400)
    monkeypatch.setitem(sys.modules, "av", None)
    media_io._decoders.cache_clear()
    for path in (str(garbage), m4a):
        with pytest.raises(ImportError):
            omni_audio.decode_file(path)


def test_pyav_corrupt_and_truncated_video_give_scrubbed_undecodable_error(tmp_path):
    """Corrupt and truncated MP4s on PyAV raise the same scrubbed
    UndecodableMediaError message as torchcodec, leaking no raw FFmpeg text."""
    from mstar.model.base import Model
    from mstar.model.media_limits import UndecodableMediaError
    from mstar.model.vjepa2.vjepa2_model import VJepa2Model

    garbage = tmp_path / "garbage.mp4"
    garbage.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"not a video" * 400)
    good = _clip(tmp_path / "good.mp4", frames=8, fps=4)
    trunc = tmp_path / "trunc.mp4"
    raw = open(good, "rb").read()
    trunc.write_bytes(raw[: len(raw) // 2])

    vjepa2 = VJepa2Model.__new__(VJepa2Model)
    vjepa2.config = types.SimpleNamespace(frames_per_clip=4)

    for path in (str(garbage), str(trunc)):
        for loader in (lambda p: Model.load_video(None, p, "cpu"), lambda p: vjepa2.load_video(p, "cpu")):
            with pytest.raises(UndecodableMediaError) as exc_info:
                loader(path)
            msg = str(exc_info.value)
            assert "could not decode the video" in msg.lower()
            assert "InvalidDataError" not in msg and "Errno" not in msg and str(tmp_path) not in msg


def test_a_video_without_decodable_frames_is_refused(tmp_path, monkeypatch):
    """A valid header over no decodable frame (the mdat cut off after a
    faststart moov) is refused like a corrupt file, never read as an empty
    video whose frame count of 0 VJEPA2's sampling divides by."""
    from mstar.model.media_limits import UndecodableMediaError
    from mstar.model.vjepa2.vjepa2_model import VJepa2Model

    path = tmp_path / "cut.mp4"
    _clip(path, container_options={"movflags": "faststart"})
    data = path.read_bytes()
    path.write_bytes(data[: data.index(b"mdat", data.index(b"moov")) + 4])
    vjepa2 = VJepa2Model.__new__(VJepa2Model)
    vjepa2.config = types.SimpleNamespace(frames_per_clip=4)
    with pytest.raises(RuntimeError):
        media_io.video_metadata(str(path))
    with pytest.raises(UndecodableMediaError) as err:
        vjepa2.load_video(str(path), "cpu")
    assert str(tmp_path) not in str(err.value)
    # a header that counts no frames (torchcodec's metadata) is refused before sampling
    monkeypatch.setattr(media_io, "video_metadata", lambda _path: {"num_frames": 0, "height": 48, "width": 64})
    with pytest.raises(ValueError, match="no decodable frames") as err:
        vjepa2.load_video(str(path), "cpu")
    assert str(tmp_path) not in str(err.value)


def test_pyav_10bit_video_decodes_cleanly(tmp_path):
    """10-bit yuv420p10le converts through libavfilter's bicubic rgb24 path,
    not PyAV's direct bilinear swscale (which diverges at sharp colour edges)."""
    path = str(tmp_path / "tenbit.mp4")
    with av.open(path, "w") as out:
        stream = out.add_stream("libx264", rate=4)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p10le"
        stream.options = {"threads": "1", "crf": "0"}
        for t in range(4):
            img = np.zeros((48, 64, 3), np.uint8)
            img[:, :16] = [255, 0, 0]
            img[:, 16:32] = [0, 255, 0]
            img[:, 32:48] = [0, 0, 255]
            img[t * 8 : (t + 1) * 8, 48:] = 255
            for packet in stream.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    frames, meta = media_io.decode_video(path)
    assert frames.shape == (4, 3, 48, 64) and frames.dtype == torch.uint8
    assert meta["pixel_format"] == "yuv420p10le"
    # Red/green/blue stripes survived 10-bit conversion cleanly
    assert frames[0, 0, 24, 8] > 200 and frames[0, 1, 24, 24] > 200 and frames[0, 2, 24, 40] > 200

    # Colour-edge regression: reverting _RgbConverter.to_tensor to
    # frame.to_ndarray(format="rgb24") diverges from libavfilter's bicubic path
    # at the red/green and green/blue stripe boundaries.
    with av.open(path) as container:
        stream = container.streams.video[0]
        raw = next(container.decode(stream))
        swscale_rgb = torch.from_numpy(raw.to_ndarray(format="rgb24")).permute(2, 0, 1)
        graph = av.filter.Graph()
        src = graph.add_buffer(template=stream)
        scale = graph.add("scale", "flags=bicubic")
        fmt = graph.add("format", "rgb24")
        sink = graph.add("buffersink")
        src.link_to(scale)
        scale.link_to(fmt)
        fmt.link_to(sink)
        graph.configure()
        graph.push(raw)
        bicubic_rgb = torch.from_numpy(graph.pull().to_ndarray()).permute(2, 0, 1)
    # Confirm the clip itself separates bicubic from bilinear at the colour edge
    assert (bicubic_rgb[:, 24, 14:18].int() - swscale_rgb[:, 24, 14:18].int()).abs().max() > 5
    assert torch.equal(frames[0], bicubic_rgb)
    assert (frames[0, :, 24, 14:18].int() - swscale_rgb[:, 24, 14:18].int()).abs().max() > 5


def test_probe_video_mkv_falls_back_to_container_duration_and_whole_reader_uses_rgb_converter(tmp_path, monkeypatch):
    """Matroska/WebM leaves stream.duration empty while setting container.duration;
    probe_video falls back to container.duration, and read_video_whole_budgeted
    converts 10-bit frames through _RgbConverter matching media_io.decode_video."""
    from mstar.model.media_limits import probe_video
    from mstar.model.qwen3_omni.video_reader import read_video_whole_budgeted

    mkv = _clip(tmp_path / "clip.mkv", frames=8, fps=4)
    probed = probe_video(mkv)
    assert probed is not None
    probed_frames, probed_fps, probed_h, probed_w = probed
    assert (round(probed_fps), probed_h, probed_w) == (4, 48, 64)
    assert 7 <= probed_frames <= 9

    tenbit = str(tmp_path / "tenbit.mp4")
    with av.open(tenbit, "w") as out:
        stream = out.add_stream("libx264", rate=4)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p10le"
        stream.options = {"threads": "1", "crf": "0"}
        for _ in range(4):
            img = np.zeros((48, 64, 3), np.uint8)
            img[:, :16] = [255, 0, 0]
            img[:, 16:32] = [0, 255, 0]
            img[:, 32:48] = [0, 0, 255]
            for packet in stream.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)

    vision = types.ModuleType("qwen_omni_utils.v2_5.vision_process")
    vision.smart_nframes = lambda ele, total_frames, video_fps: 2
    for name in ("qwen_omni_utils", "qwen_omni_utils.v2_5"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "qwen_omni_utils.v2_5.vision_process", vision)

    whole_video, whole_meta, _ = read_video_whole_budgeted({"video": tenbit})
    expected = media_io.decode_video(tenbit, indices=whole_meta["frames_indices"].tolist()).data
    assert torch.equal(whole_video, expected)


def test_qwen3_omni_install_budgeted_readers_selects_media_io_without_torchcodec(tmp_path, monkeypatch):
    """Without torchcodec installed, install_budgeted_readers registers and
    selects media_io, and does not rewrite the backends dict on repeat calls."""
    from mstar.model.qwen3_omni.video_reader import header_charged, install_budgeted_readers, read_video_media_io

    path = _clip(tmp_path / "a.mp4", frames=8, fps=4)
    backends = {"torchvision": lambda ele: pytest.fail("should not use torchvision")}
    vp = types.SimpleNamespace(
        VIDEO_READER_BACKENDS=backends,
        get_video_reader_backend=lambda: "torchvision",
        calculate_video_frame_range=lambda ele, total, fps: (0, total - 1, total),
        smart_nframes=lambda ele, total_frames, video_fps: 4,
    )
    install_budgeted_readers(backends, vp)
    assert vp.get_video_reader_backend() == "media_io"
    first_media = backends["media_io"]
    first_selector = vp.get_video_reader_backend
    assert first_media.__wrapped__ is read_video_media_io

    # Repeat call is a no-op (no dict/attribute rewrites)
    install_budgeted_readers(backends, vp)
    assert backends["media_io"] is first_media
    assert vp.get_video_reader_backend is first_selector

    # And running the selected reader actually decodes through media_io
    for name in ("qwen_omni_utils", "qwen_omni_utils.v2_5"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "qwen_omni_utils.v2_5.vision_process", vp)
    with header_charged(True):
        video, meta, _ = backends[vp.get_video_reader_backend()]({"video": path})
    assert video.shape == (4, 3, 48, 64) and meta["video_backend"] == "media_io"


def test_missing_av_log_does_not_claim_pyav(monkeypatch, caplog):
    """When av is not installed, _decoders() does not log 'using PyAV'."""
    import logging

    monkeypatch.setitem(sys.modules, "av", None)
    media_io._decoders.cache_clear()
    with caplog.at_level(logging.INFO, logger=media_io.__name__):
        media_io._decoders()
    assert any("av is not installed" in rec.message for rec in caplog.records)
    assert not any("using PyAV" in rec.message for rec in caplog.records)


def test_fallback_audio_oom_is_not_swallowed_into_400(monkeypatch, tmp_path):
    """MemoryError and ENOMEM RuntimeError must propagate as 500, not UndecodableMediaError (400)."""
    import errno
    import os

    from mstar.model.media_limits import UndecodableMediaError, decoding_upload

    dec = media_io._FallbackAudio()
    monkeypatch.setattr(dec, "_as_is", lambda *a: False)
    path = tmp_path / "clip.m4a"
    path.write_bytes(b"fake")

    def raise_oom(*a, **kw):
        raise MemoryError("out of memory")

    monkeypatch.setattr(dec._pyav, "decode", raise_oom)
    with pytest.raises(MemoryError):
        with decoding_upload(str(path), "the audio", ffmpeg=True):
            dec.decode_capped(str(path), 30.0)

    def raise_enomem(*a, **kw):
        raise RuntimeError(os.strerror(errno.ENOMEM))

    monkeypatch.setattr(dec._pyav, "decode", raise_enomem)
    with pytest.raises(RuntimeError) as exc_info:
        with decoding_upload(str(path), "the audio", ffmpeg=True):
            dec.decode_capped(str(path), 30.0)
    assert not isinstance(exc_info.value, UndecodableMediaError)
