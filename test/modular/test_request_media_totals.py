"""A request's media is refused by what its files add up to, and by the
model's per-modality file count, before the data worker decodes the files."""
import ast
import importlib
import queue
import struct
import sys
import types
import wave
from pathlib import Path

import pytest
import torch

from mstar.model.base import TensorAndMetadata
from mstar.model.media_limits import UNKNOWN_FRAMES, RequestMediaBudget, check_file_counts, check_media_limits
from mstar.model.registry import MODEL_REGISTRY
from mstar.testing_utils.model import make_model

RATE = 16_000


def _wav(path, seconds, rate=RATE):
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(b"\x00\x00" * int(seconds * rate))
    return str(path)


@pytest.fixture
def headers(monkeypatch):
    """What each test file's header declares, by path: CI's install has neither
    soundfile nor torchcodec to read real ones."""
    from mstar.model import media_limits

    declared = {}
    monkeypatch.setattr(media_limits, "probe_audio_seconds", declared.get, raising=False)
    return declared


def _clips(tmp_path, seconds, headers, n):
    paths = []
    for i in range(n):
        path = tmp_path / f"clip{i}.wav"
        path.write_bytes(b"")
        headers[str(path)] = seconds
        paths.append(str(path))
    return paths


class _ReachedPromptError(Exception):
    """Raised by the fake ``process_prompt``: every file loaded."""


def _preprocess_thread(model):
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


def _audio_request(paths):
    from mstar.api_server.request_types import PreprocessInput

    return PreprocessInput(
        request_id="r1", text="say this", file_paths={"audio": paths},
        input_modalities=["audio", "text"], output_modalities=["audio"], model_kwargs={},
    )


def _recording_loader(loaded, seconds):
    """A ``load_audio`` that records each file and returns ``seconds`` of silence."""
    def load_audio(filepath, device):
        loaded.append(filepath)
        audio = torch.zeros(int(seconds * RATE))
        return TensorAndMetadata(data=audio, metadata={"sample_rate": RATE, "num_channels": 1})

    return load_audio


def _fake_model(loaded, seconds, max_input_files=None):
    def process_prompt(*_args, **_kwargs):
        raise _ReachedPromptError

    if max_input_files is None:
        max_input_files = {"image": None, "audio": None, "video": None}
    return make_model(
        load_audio=_recording_loader(loaded, seconds),
        max_input_files=lambda: dict(max_input_files),
        process_prompt=process_prompt,
    )


def _status(wt, error):
    wt._fail_request("r1", error, "preprocessing", abort=False, intake=True)
    return wt.out_queue.get_nowait().metadata["status"]


ONE_CLIP_MODELS = [
    ("mstar.model.canary.canary_model", "CanaryModel"),
    ("mstar.model.canary_qwen.canary_qwen_model", "CanaryQwenModel"),
    ("mstar.model.parakeet.parakeet_model", "ParakeetModel"),
    ("mstar.model.qwen3_asr.qwen3_asr_model", "Qwen3ASRModel"),
    ("mstar.model.omnilingual_asr.omnilingual_asr_model", "OmnilingualASRModel"),
    ("mstar.model.cosyvoice3.cosyvoice3_model", "CosyVoice3Model"),
    ("mstar.model.fish_s2_pro.fish_s2_pro_model", "FishS2ProModel"),
    ("mstar.model.voxcpm2.voxcpm2_model", "VoxCPM2Model"),
    ("mstar.model.qwen3_tts.qwen3_tts_model", "Qwen3TTSModel"),
    ("mstar.model.chatterbox.chatterbox_model", "ChatterboxModel"),
    ("mstar.model.whisper.whisper_model", "WhisperModel"),
    ("mstar.model.higgs_audio.higgs_audio_model", "HiggsAudioModel"),
    ("mstar.model.omnivoice.omnivoice_model", "OmniVoiceModel"),
]


@pytest.mark.parametrize("modality", ["image", "audio", "video"])
def test_empty_limits_refuse_all_uploads(modality):
    with pytest.raises(ValueError, match=f"attaches 1 {modality} files; this model takes at most 0"):
        check_file_counts({modality: 1}, {})


def test_uncapped_images_still_count_toward_the_request_limit(monkeypatch):
    monkeypatch.setenv("MSTAR_MAX_MEDIA_FILES", "2")
    check_file_counts({"image": 2}, {"image": None})
    RequestMediaBudget(num_files=2)
    with pytest.raises(ValueError, match="MSTAR_MAX_MEDIA_FILES"):
        RequestMediaBudget(num_files=3)


@pytest.mark.parametrize("modality", ["audio", "video"])
def test_uncapped_images_do_not_allow_other_files(modality):
    with pytest.raises(ValueError, match=f"attaches 1 {modality} files; this model takes at most 0"):
        check_file_counts({modality: 1}, {"image": None})


def test_nonpositive_counts_are_ignored():
    check_file_counts({"audio": 0}, {})
    check_file_counts({"audio": 0}, {"audio": 0})
    check_file_counts({"audio": -1}, {})


def _model_class(module, cls):
    """Read the class without importing its optional dependencies."""
    path = Path(__file__).resolve().parents[2].joinpath(*module.split(".")).with_suffix(".py")
    tree = ast.parse(path.read_bytes(), filename=str(path))
    return next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == cls)


def _defines_file_limits(node):
    return any(isinstance(item, ast.FunctionDef) and item.name == "max_input_files" for item in node.body)


def test_registered_models_declare_their_file_limits():
    no_files = {"Glm52Model", "KokoroModel", "LTX25Model", "OrpheusModel", "TLPModel", "ZImageModel"}
    inherited = {"VJepa2ACModel": "VJepa2Model"}
    decoder = _model_class("mstar.model.multimodal_decoder", "MultimodalDecoderModel")
    assert _defines_file_limits(decoder)

    for module, cls in sorted(set(MODEL_REGISTRY.values())):
        node = _model_class(module, cls)
        bases = {base.id for base in node.bases if isinstance(base, ast.Name)}
        defines = _defines_file_limits(node)
        if cls in no_files:
            assert "Model" in bases and not defines, cls
        elif cls in inherited:
            parent = inherited[cls]
            assert parent in bases and not defines, cls
            assert _defines_file_limits(_model_class(module, parent)), parent
        else:
            assert defines or decoder.name in bases, cls


def _one_clip_model(module, cls, loaded):
    model = object.__new__(getattr(importlib.import_module(module), cls))
    model.load_audio = _recording_loader(loaded, 1.0)

    def process_prompt(*_args, **_kwargs):
        raise _ReachedPromptError

    model.process_prompt = process_prompt
    return model


@pytest.mark.parametrize("module, cls", ONE_CLIP_MODELS)
def test_a_second_clip_is_refused_before_either_is_decoded(tmp_path, headers, module, cls):
    loaded = []
    wt = _preprocess_thread(_one_clip_model(module, cls, loaded))
    with pytest.raises(ValueError, match="attaches 2 audio files; this model takes at most 1") as info:
        wt._process_input(_audio_request(_clips(tmp_path, 1.0, headers, 2)))
    assert loaded == []
    assert _status(wt, info.value) == 400


@pytest.mark.parametrize("module, cls", ONE_CLIP_MODELS)
def test_one_ordinary_clip_still_loads(tmp_path, headers, module, cls):
    loaded = []
    paths = _clips(tmp_path, 1.0, headers, 1)
    with pytest.raises(_ReachedPromptError):
        _preprocess_thread(_one_clip_model(module, cls, loaded))._process_input(_audio_request(paths))
    assert loaded == paths


@pytest.mark.parametrize("module, cls, modality", [
    ("mstar.model.flux2_klein.flux2_klein_model", "Flux2KleinModel", "audio"),
    ("mstar.model.flux2_klein.flux2_klein_model", "Flux2KleinModel", "video"),
    ("mstar.model.omnivoice.omnivoice_model", "OmniVoiceModel", "image"),
    ("mstar.model.omnivoice.omnivoice_model", "OmniVoiceModel", "video"),
    ("mstar.model.qwen3_asr.qwen3_asr_model", "Qwen3ASRModel", "image"),
    ("mstar.model.kokoro.kokoro_model", "KokoroModel", "audio"),
    ("mstar.model.tlp.tlp_model", "TLPModel", "image"),
    ("mstar.model.tlp.tlp_model", "TLPModel", "audio"),
    ("mstar.model.tlp.tlp_model", "TLPModel", "video"),
    ("mstar.model.glm52.glm52_model", "Glm52Model", "image"),
    ("mstar.model.ltx2_5.ltx2_5_model", "LTX25Model", "image"),
    ("mstar.model.z_image.z_image_model", "ZImageModel", "image"),
    ("mstar.model.bagel.bagel_model", "BagelModel", "audio"),
    ("mstar.model.bagel.bagel_model", "BagelModel", "video"),
])
def test_a_file_the_model_cannot_use_is_refused_before_it_is_decoded(monkeypatch, module, cls, modality):
    loaded = []
    model = _one_clip_model(module, cls, loaded)
    monkeypatch.setattr(type(model), "config", types.SimpleNamespace(max_ref_images=4), raising=False)
    setattr(model, f"load_{modality}", _recording_loader(loaded, 1.0))
    wt = _preprocess_thread(model)
    request = _audio_request(["clip"])
    request.file_paths = {modality: ["clip"]}
    with pytest.raises(ValueError, match=f"attaches 1 {modality} files; this model takes at most 0") as info:
        wt._process_input(request)
    assert loaded == []
    assert _status(wt, info.value) == 400


def test_audio_clips_share_the_audio_limit(tmp_path, headers, monkeypatch):
    """Each 2 s clip fits a 3 s limit; the second is refused from its header
    before it is decoded."""
    monkeypatch.setenv("MSTAR_MAX_AUDIO_SECONDS", "3")
    paths = _clips(tmp_path, 2.0, headers, 3)
    loaded = []
    wt = _preprocess_thread(_fake_model(loaded, 2.0))
    with pytest.raises(ValueError, match="audio clips decode to more than 3 seconds together") as info:
        wt._process_input(_audio_request(paths))
    assert loaded == paths[:1]
    assert _status(wt, info.value) == 400


@pytest.mark.parametrize("header", [None, 1.0], ids=["unreadable", "understated"])
def test_audio_the_header_does_not_vouch_for_is_counted_once_decoded(tmp_path, headers, monkeypatch, header):
    monkeypatch.setenv("MSTAR_MAX_AUDIO_SECONDS", "3")
    paths = _clips(tmp_path, 1.0, headers, 2)
    headers[paths[0]] = header
    loaded = []
    wt = _preprocess_thread(_fake_model(loaded, 4.0))
    with pytest.raises(ValueError, match="MSTAR_MAX_AUDIO_SECONDS"):
        wt._process_input(_audio_request(paths))
    assert loaded == paths[:1]


def test_clips_within_the_limit_all_load(tmp_path, headers, monkeypatch):
    monkeypatch.setenv("MSTAR_MAX_AUDIO_SECONDS", "3")
    paths = _clips(tmp_path, 1.5, headers, 2)
    loaded = []
    with pytest.raises(_ReachedPromptError):
        _preprocess_thread(_fake_model(loaded, 1.5))._process_input(_audio_request(paths))
    assert loaded == paths


def test_a_clip_is_charged_its_header_or_its_decode_not_both(tmp_path, headers):
    from mstar.model.media_limits import charge_decoded_audio, check_audio_duration

    budget = RequestMediaBudget(num_files=1)
    with budget.file():
        check_audio_duration(_clips(tmp_path, 2.0, headers, 1)[0])
        charge_decoded_audio(torch.zeros(2 * RATE), RATE)
    assert budget.used["audio"] == pytest.approx(2.0)


def test_probe_reads_the_header(tmp_path):
    pytest.importorskip("soundfile")
    from mstar.model.media_limits import probe_audio_seconds

    assert probe_audio_seconds(_wav(tmp_path / "clip.wav", 2.5, rate=24_000)) == pytest.approx(2.5)
    junk = tmp_path / "junk.bin"
    junk.write_bytes(b"not audio")
    assert probe_audio_seconds(str(junk)) is None


def test_probe_reads_an_ffmpeg_header_without_torchcodec(tmp_path, monkeypatch):
    """Where torchcodec does not load, PyAV reads the header of a format
    libsndfile cannot (AAC in MP4), so the clip is still charged before the
    loader decodes it."""
    av = pytest.importorskip("av")
    np = pytest.importorskip("numpy")
    from mstar.model.components import media_io
    from mstar.model.media_limits import probe_audio_seconds

    monkeypatch.setattr(
        media_io, "_decoders", lambda: media_io._Decoders(media_io._FallbackAudio(), media_io._PyAVVideo()),
    )
    path = str(tmp_path / "clip.m4a")
    with av.open(path, "w", format="mp4") as out:
        stream = out.add_stream("aac", rate=RATE, layout="mono")
        for start in range(0, 2 * RATE, 1024):
            frame = av.AudioFrame.from_ndarray(np.zeros((1, 1024), dtype=np.float32), format="fltp", layout="mono")
            frame.sample_rate, frame.pts = RATE, start
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    assert probe_audio_seconds(path) == pytest.approx(2.0, abs=0.2)


def _flac_without_sample_count(path, seconds, rate=RATE):
    """A real FLAC whose STREAMINFO carries no sample count, as a stream
    written to a pipe is: libsndfile reports 2**63 - 1 frames for it."""
    np = pytest.importorskip("numpy")
    soundfile = pytest.importorskip("soundfile")
    samples = (np.sin(np.arange(int(seconds * rate)) / 20) * 8000).astype("int16")
    soundfile.write(str(path), samples, rate, format="FLAC", subtype="PCM_16")
    data = bytearray(path.read_bytes())
    # STREAMINFO starts at byte 8; its 36-bit sample count ends at byte 25 (the
    # low nibble of byte 21 holds its top bits), and 26..41 is the MD5
    data[21] &= 0xF0
    data[22:42] = bytes(20)
    path.write_bytes(bytes(data))
    assert soundfile.info(str(path)).frames >= UNKNOWN_FRAMES
    return str(path)


def _wav_with_data_length(path, seconds, data_length, *, rate=RATE, channels=1, subtype="PCM_16"):
    """A real WAV whose data chunk declares ``data_length`` bytes (0 or
    0xFFFFFFFF, as a streamed WAV does) instead of what it holds."""
    np = pytest.importorskip("numpy")
    soundfile = pytest.importorskip("soundfile")
    samples = np.zeros((int(seconds * rate), channels), dtype="int16")
    soundfile.write(str(path), samples, rate, subtype=subtype)
    data = bytearray(path.read_bytes())
    at = data.index(b"data")
    struct.pack_into("<I", data, 4, 0xFFFFFFFF if data_length else 0)
    struct.pack_into("<I", data, at + 4, data_length)
    path.write_bytes(bytes(data))
    return str(path)


def _charged(path):
    from mstar.model.media_limits import check_audio_duration

    budget = RequestMediaBudget(num_files=1)
    with budget.file():
        check_audio_duration(path)
    return budget.used["audio"]


@pytest.mark.parametrize("frames", [UNKNOWN_FRAMES, 2**63 - 1, 0], ids=["threshold", "libsndfile-sentinel", "zero"])
def test_a_header_with_no_sample_count_is_not_a_duration(monkeypatch, frames):
    """No soundfile or torchcodec needed: the probe answers None, and the
    request is charged by counting what decodes, not 2**63 / rate seconds."""
    from mstar.model.media_limits import probe_audio_seconds

    fake = types.SimpleNamespace(info=lambda _path: types.SimpleNamespace(frames=frames, samplerate=RATE))
    monkeypatch.setitem(sys.modules, "soundfile", fake)
    monkeypatch.setitem(sys.modules, "torchcodec", None)  # import fails: no second opinion
    assert probe_audio_seconds("clip.flac") is None


def test_a_flac_with_no_sample_count_is_charged_what_it_holds(tmp_path):
    """Served as 400 on every model before this: 2**63 frames charged."""
    path = _flac_without_sample_count(tmp_path / "pipe.flac", 3.0)
    assert 3.0 <= _charged(path) < 3.0 + 4096 / RATE


def test_a_flac_with_no_sample_count_loads_within_the_limit(tmp_path, monkeypatch):
    monkeypatch.setenv("MSTAR_MAX_AUDIO_SECONDS", "4")
    path = _flac_without_sample_count(tmp_path / "pipe.flac", 3.0)
    loaded = []
    with pytest.raises(_ReachedPromptError):
        _preprocess_thread(_fake_model(loaded, 3.0))._process_input(_audio_request([path]))
    assert loaded == [path]


def test_a_flac_with_no_sample_count_over_the_limit_is_refused_before_decoding(tmp_path, monkeypatch):
    monkeypatch.setenv("MSTAR_MAX_AUDIO_SECONDS", "2")
    path = _flac_without_sample_count(tmp_path / "pipe.flac", 3.0)
    loaded = []
    wt = _preprocess_thread(_fake_model(loaded, 3.0))
    with pytest.raises(ValueError, match="audio clips decode to more than 2 seconds together") as info:
        wt._process_input(_audio_request([path]))
    assert loaded == []
    assert _status(wt, info.value) == 400


def test_two_flacs_with_no_sample_count_share_the_limit(tmp_path, monkeypatch):
    monkeypatch.setenv("MSTAR_MAX_AUDIO_SECONDS", "4")
    paths = [_flac_without_sample_count(tmp_path / f"pipe{i}.flac", 2.0) for i in range(2)]
    loaded = []
    wt = _preprocess_thread(_fake_model(loaded, 2.0))
    with pytest.raises(ValueError, match="audio clips decode to more than 4 seconds together"):
        wt._process_input(_audio_request(paths))
    assert loaded == paths[:1]


@pytest.mark.parametrize(
    "channels, subtype", [(1, "PCM_16"), (2, "PCM_24")], ids=["mono-16-bit", "stereo-24-bit"]
)
def test_a_wav_with_no_data_length_is_charged_from_its_size(tmp_path, channels, subtype):
    """libsndfile reads such a WAV as empty, so nothing was charged before the
    loader decoded it to the end of the file."""
    path = _wav_with_data_length(tmp_path / "pipe.wav", 3.0, 0, channels=channels, subtype=subtype)
    assert 3.0 <= _charged(path) < 3.1


def test_a_wav_with_no_data_length_over_the_limit_is_refused_before_decoding(tmp_path, monkeypatch):
    monkeypatch.setenv("MSTAR_MAX_AUDIO_SECONDS", "2")
    path = _wav_with_data_length(tmp_path / "pipe.wav", 3.0, 0)
    loaded = []
    with pytest.raises(ValueError, match="audio clips decode to more than 2 seconds together"):
        _preprocess_thread(_fake_model(loaded, 3.0))._process_input(_audio_request([path]))
    assert loaded == []


def test_a_wav_streamed_with_an_unknown_data_length_is_counted(tmp_path):
    """A data length of 0xFFFFFFFF is read by libsndfile as the rest of the file."""
    path = _wav_with_data_length(tmp_path / "stream.wav", 3.0, 0xFFFFFFFF)
    assert _charged(path) == pytest.approx(3.0)


def test_a_file_libsndfile_cannot_read_is_left_to_the_loader(tmp_path):
    pytest.importorskip("soundfile")
    junk = tmp_path / "junk.bin"
    junk.write_bytes(b"not audio")
    assert _charged(str(junk)) == 0


def test_a_bad_audio_limit_stops_startup(monkeypatch):
    monkeypatch.setenv("MSTAR_MAX_AUDIO_SECONDS", "0")
    with pytest.raises(ValueError, match="MSTAR_MAX_AUDIO_SECONDS"):
        check_media_limits()
