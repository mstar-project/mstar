"""CPU contract tests for the Chatterbox model: registry, graph, partitions,
prompt processing, the conductor state machine and the T3 step declaration.
No weights are loaded: the model object is built without ``__init__``, or with
the checkpoint lookup and the tokenizer stubbed (``_no_checkpoint``)."""

import base64
import importlib.util
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from audio_requirements import requires_wav_decoder

from mstar.engine.accelerator_graph_config import BatchedAcceleratorGraphConfig, PackedAcceleratorGraphConfig
from mstar.engine.engine import ExecutingBatch
from mstar.engine.precision import NodePrecision
from mstar.engine.resources import StepContext, apply_yaml_overrides
from mstar.engine.resources.attn.config import AttentionSpec
from mstar.engine.resources.kv.config import KVSpec
from mstar.engine.resources.position.config import PositionSpec
from mstar.engine.resources.sampler.config import SamplerSpec
from mstar.engine.state import SampleSettings, host
from mstar.engine.state.adapters import node_handles, node_resources
from mstar.model.chatterbox.chatterbox_model import (
    PREV_TOKEN,
    REF_AUDIO,
    SPEECH_TOKENS,
    TEXT_INPUTS,
    VOICE_KEY,
    ChatterboxModel,
    voice_key_for,
)
from mstar.model.chatterbox.components.s3gen import ReferenceConditioning
from mstar.model.chatterbox.components.s3gen_graphs import EncoderGraphs, SolveGraphs, VocoderGraphs
from mstar.model.chatterbox.config import (
    COND_LABEL,
    S3GEN_STREAM,
    T3_ATTN,
    T3_KV,
    T3_POS,
    T3_SAMPLER,
    UNCOND_LABEL,
    ChatterboxConfig,
    T3Config,
)
from mstar.model.chatterbox.submodules import (
    BuiltinT3Voice,
    S3GenSubmodule,
    T3Submodule,
    VoiceCache,
)
from mstar.model.registry import HF_MODELS, get_model_class, model_init_kwargs
from mstar.model.submodule_base import END_PARTITION, InputMetadata, ModelInputsFromEngine, engine_step
from mstar.streaming.stream_buffer import StreamBuffer

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


class _TokenizerStub:
    def __init__(self, n=5):
        self.n = n
        self.last_text = None

    def __call__(self, text):
        self.last_text = text
        return torch.arange(1, self.n + 1, dtype=torch.long)


def _sampler_spec(model: ChatterboxModel) -> SamplerSpec:
    return next(s for s in node_resources(model) if isinstance(s, SamplerSpec))


def _make_model(variant: str = "chatterbox", voices_dir=None) -> ChatterboxModel:
    model = object.__new__(ChatterboxModel)
    model.config = ChatterboxConfig.from_variant(variant)
    model._t3_dtype = torch.bfloat16
    model.tokenizer = _TokenizerStub()
    model.voices_dir = voices_dir
    model.local_dir = "/nonexistent"
    model._submodule_cache = {}
    model._shared = {}
    return model


@pytest.fixture(autouse=True)
def _no_checkpoint(monkeypatch, tmp_path):
    """``__init__`` resolves the checkpoint snapshot for its tokenizer; without a
    cached one that downloads the whole repo. The config tests here need
    neither."""
    monkeypatch.setattr(
        "mstar.model.chatterbox.chatterbox_model.resolve_snapshot", lambda *args, **kwargs: str(tmp_path),
    )
    monkeypatch.setattr(ChatterboxModel, "_build_text_tokenizer", lambda self: _TokenizerStub())


def _step_context(graph_walk: str, request_ids: list[str]) -> StepContext:
    return StepContext(
        request_ids=tuple(request_ids), graph_walk=graph_walk,
        slot=None, capture=False, plan_results={},
    )


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------


def test_config_variants_match_the_checkpoints():
    en = ChatterboxConfig.chatterbox()
    assert en.t3.cond_len == 34 and en.t3.backbone.kind == "llama"
    assert en.t3.backbone.num_hidden_layers == 30 and en.t3.speech_vocab_size == 8194
    assert en.t3.text_pos_table_size == 2050 and en.t3.speech_pos_table_size == 4100
    assert en.generation.cfg_weight == 0.5 and en.generation.min_p == 0.05

    tb = ChatterboxConfig.turbo()
    assert tb.is_turbo and tb.t3.backbone.is_gpt2
    assert tb.t3.cond_len == 1 + 375 and tb.t3.speech_vocab_size == 6563
    assert tb.t3.backbone.num_hidden_layers == 24 and tb.t3.speech_head_bias
    assert not tb.t3.duplicate_bos_in_prefill and tb.s3gen.meanflow
    assert tb.generation.cfg_weight == 0.0 and tb.generation.n_cfm_timesteps == 2
    assert tb.trailing_silence_tokens == 3 and tb.s3gen.hift.upsample_factor == 480

    assert ChatterboxConfig.from_model_path("ResembleAI/chatterbox-turbo").is_turbo
    assert not ChatterboxConfig.from_model_path("ResembleAI/chatterbox").is_turbo
    with pytest.raises(ValueError):
        ChatterboxConfig.from_variant("nano")
    assert T3Config.turbo().backbone.max_position_embeddings == 8196


# ---------------------------------------------------------------------------
# registry, graph, partitions, yaml
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("key,repo,yaml_name", [
    ("chatterbox", "ResembleAI/chatterbox", "chatterbox.yaml"),
    ("chatterbox_turbo", "ResembleAI/chatterbox-turbo", "chatterbox_turbo.yaml"),
])
def test_registry_graph_and_yaml_are_consistent(key, repo, yaml_name):
    assert get_model_class(key) is ChatterboxModel
    assert HF_MODELS[key] == {"model_path_hf": repo}
    model = _make_model("turbo" if "turbo" in key else "chatterbox")

    walks = model.get_graph_walk_graphs()
    assert set(walks) == {"prefill", "prefill_voice", "decode", "s3gen_chunk", "s3gen_chunk_voice"}
    assert model.nodes == ["T3", "s3gen", "voice_encoder"]
    assert [p.name for p in model.get_partitions()] == ["T3", "S3Gen"]
    topo = model.get_partition_topology()
    assert topo.connections[0].edge_name == SPEECH_TOKENS
    policy = topo.connections[0].chunk_policy_factory()
    assert policy.is_ready(model.config.stream_first_chunk_tokens)
    assert not policy.is_ready(model.config.stream_first_chunk_tokens - 1)
    model.config.stream_chunk_tokens = 0
    offline = topo.connections[0].chunk_policy_factory()
    assert not offline.is_ready(model.config.t3.max_speech_tokens)  # flushes at producer done

    specs = node_resources(model)
    kv = next(s for s in specs if isinstance(s, KVSpec))
    assert kv.nodes == {"T3"} and kv.config.num_layers == model.config.t3.backbone.num_hidden_layers
    assert kv.config.head_dim == 64 and kv.config.num_kv_heads == 16
    pos = next(s for s in specs if isinstance(s, PositionSpec))
    if model.config.is_turbo:
        assert pos.config.llama31_params == {}
    else:
        assert pos.config.rope_scale == 8.0 and pos.config.old_context_len == 8192
    sampler = next(s for s in specs if isinstance(s, SamplerSpec))
    assert sampler.vocab_size == model.config.t3.speech_vocab_size
    assert next(s for s in specs if isinstance(s, AttentionSpec)).config.kv_cache == T3_KV

    serving = yaml.safe_load((CONFIGS / yaml_name).read_text(encoding="utf-8"))
    assert serving["model"] == key
    apply_yaml_overrides(specs, serving)
    # the pool the yaml sizes (and validate_config_yaml checks) is the one built
    assert kv.config.page_size == 64
    assert kv.config.max_num_pages == serving["resources"][T3_KV]["max_num_pages"]

    worker_graphs = model.get_worker_graphs(str(CONFIGS / yaml_name))
    by_walk = {next(iter(wg.graph_walks)): wg for wg in worker_graphs}
    assert set(by_walk) == set(walks)
    assert by_walk["s3gen_chunk"].consumes_stream and by_walk["s3gen_chunk_voice"].consumes_stream
    assert not by_walk["prefill_voice"].consumes_stream
    assert all(wg.ranks == [0] for wg in worker_graphs)


def _first_chunk_audio_s(cfg: ChatterboxConfig) -> float:
    """Audio the first streamed chunk carries: its tokens less the encoder's
    look-ahead, as mel frames, less the frames the vocoder holds back."""
    s3 = cfg.s3gen
    tokens = cfg.stream_first_chunk_tokens - s3.encoder.pre_lookahead_len
    frames = tokens * s3.token_mel_ratio - cfg.stream_mel_cache_frames
    return frames * s3.mel.hop_size / s3.sample_rate


def test_the_first_chunk_covers_the_wait_for_the_second():
    # At 4 to 8 streams the second chunk lands about 0.95 s after the first
    # (H200); the old 15-token first chunk carried 0.32 s and stalled there.
    english = ChatterboxConfig.from_variant("chatterbox")
    assert _first_chunk_audio_s(english) == pytest.approx(1.12)
    policy = _make_model("chatterbox").get_partition_topology().connections[0].chunk_policy_factory()
    assert policy.is_ready(35) and not policy.is_ready(34)
    # not measured on these two; they keep the old first chunk
    for variant in ("multilingual", "turbo"):
        assert ChatterboxConfig.from_variant(variant).stream_first_chunk_tokens == 15


def test_cli_adapter_and_benchmark_entries_are_registered():
    repo_root = str(Path(__file__).resolve().parents[2])
    sys.path.insert(0, repo_root)
    try:
        from benchmark.base import Chatterbox, ModelType, RequestType
        from mstar.api_server.openai.adapters import ADAPTER_REGISTRY, ChatterboxAdapter
        from mstar.cli.main import DEFAULT_CONFIGS, _next_steps

        assert DEFAULT_CONFIGS["chatterbox"] == "chatterbox.yaml"
        assert DEFAULT_CONFIGS["chatterbox_turbo"] == "chatterbox_turbo.yaml"
        assert DEFAULT_CONFIGS["chatterbox_multilingual"] == "chatterbox_multilingual.yaml"
        assert 'language_id="fr"' in _next_steps("chatterbox_multilingual", "0.0.0.0", 8000)
        assert isinstance(ADAPTER_REGISTRY["chatterbox"], ChatterboxAdapter)
        assert isinstance(ADAPTER_REGISTRY["chatterbox_turbo"], ChatterboxAdapter)
        assert 'voice="default"' in _next_steps("chatterbox", "0.0.0.0", 8000)
        bench = ModelType.CHATTERBOX.inst()
        assert isinstance(bench, Chatterbox)
        assert bench.get_supported_modalities() == {RequestType.T2S}
        assert bench.get_hf_url() == "ResembleAI/chatterbox"
    finally:
        sys.path.remove(repo_root)


def _wav_bytes(seconds: float = 0.5, rate: int = 24000) -> bytes:
    """A real mono 16-bit WAV of silence: the adapter opens reference clips."""
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(2 * int(seconds * rate)))
    return buf.getvalue()


REF_URL = "http://example.invalid/ref.wav"


def _speech_from_a_url(tmp_path, monkeypatch, fetched: list):
    """The adapter's request for a clip at ``REF_URL``, whose fetch is recorded in ``fetched``."""
    from mstar.api_server import media_io
    from mstar.api_server.openai.adapters import ChatterboxAdapter

    def fetch(url, upload_dir):
        fetched.append(url)
        clip = tmp_path / "fetched.wav"
        clip.write_bytes(_wav_bytes())
        return "audio", str(clip)

    monkeypatch.setattr(media_io, "save_remote_url", fetch)
    req = SimpleNamespace(
        input="Hi", voice=None, temperature=None, top_p=None, seed=None, model_extra={"ref_audio": REF_URL},
    )
    return ChatterboxAdapter().speech_to_request(req, tmp_path)


def test_speech_adapter_fetches_no_reference_url_unless_the_server_allows(tmp_path, monkeypatch):
    monkeypatch.delenv("MSTAR_ALLOW_REMOTE", raising=False)
    fetched = []
    with pytest.raises(ValueError, match="Remote media fetch is disabled"):
        _speech_from_a_url(tmp_path, monkeypatch, fetched)
    assert fetched == []


@requires_wav_decoder
def test_speech_adapter_fetches_a_reference_url_when_the_server_allows(tmp_path, monkeypatch):
    monkeypatch.setenv("MSTAR_ALLOW_REMOTE", "1")
    fetched = []
    args = _speech_from_a_url(tmp_path, monkeypatch, fetched)
    assert fetched == [REF_URL] and args.file_paths == {"audio": [str(tmp_path / "fetched.wav")]}


def test_speech_adapter_refuses_server_paths(tmp_path):
    from mstar.api_server.openai.adapters import ChatterboxAdapter

    uploads = tmp_path / "uploads"
    uploads.mkdir()
    elsewhere = tmp_path / "elsewhere.wav"
    elsewhere.write_bytes(b"RIFF")
    (uploads / "escape.wav").symlink_to(elsewhere)
    (uploads / "mine.wav").write_bytes(b"RIFF")

    def request(ref):
        req = SimpleNamespace(
            input="Hi", voice=None, temperature=None, top_p=None, seed=None, model_extra={"ref_audio": ref},
        )
        return ChatterboxAdapter().speech_to_request(req, uploads)

    for ref in ("/etc/hostname", str(elsewhere), str(uploads / ".." / "elsewhere.wav"), str(uploads / "escape.wav"),
                str(uploads / "mine.wav")):
        with pytest.raises(ValueError, match="server file paths are refused"):
            request(ref)


def test_speech_adapter_maps_voice_and_settings(tmp_path):
    from mstar.api_server.openai.adapters import ChatterboxAdapter

    req = SimpleNamespace(
        input="Hello", voice="default", temperature=0.7, top_p=0.9, seed=3,
        model_extra={"exaggeration": 0.8, "cfg_weight": 0.3, "speed": 1.2},
    )
    args = ChatterboxAdapter().speech_to_request(req, tmp_path)
    assert args.text == "Hello" and args.output_modalities == ["audio"]
    assert args.input_modalities == ["text"] and args.file_paths is None
    assert args.model_kwargs["voice"] == "default"
    assert args.model_kwargs["exaggeration"] == 0.8 and args.model_kwargs["cfg_weight"] == 0.3
    assert args.model_kwargs["temperature"] == 0.7 and args.model_kwargs["seed"] == 3


@requires_wav_decoder
def test_speech_adapter_saves_reference_audio(tmp_path):
    from mstar.api_server.openai.adapters import ChatterboxAdapter

    req = SimpleNamespace(
        input="Hi", voice=None, temperature=None, top_p=None, seed=None,
        model_extra={"ref_audio": "data:audio/wav;base64," + base64.b64encode(_wav_bytes()).decode()},
    )
    args = ChatterboxAdapter().speech_to_request(req, tmp_path)
    assert args.input_modalities == ["text", "audio"]
    (path,) = args.file_paths["audio"]
    assert path.startswith(str(tmp_path)) and open(path, "rb").read() == _wav_bytes()
    assert "ref_audio" not in args.model_kwargs


# ---------------------------------------------------------------------------
# prompt processing
# ---------------------------------------------------------------------------


def test_process_prompt_builtin_voice_emits_text_only():
    model = _make_model()
    out = model.process_prompt("hello", ["text"], ["audio"], voice="default").new_input_tensors
    assert set(out) == {TEXT_INPUTS}
    assert out[TEXT_INPUTS][0].tolist() == [1, 2, 3, 4, 5]
    out = model.process_prompt("hello", ["text"], ["audio"]).new_input_tensors
    assert set(out) == {TEXT_INPUTS}


def test_process_prompt_reference_audio_is_keyed_and_capped():
    model = _make_model()
    wav = torch.rand(40 * 24000) - 0.5
    out = model.process_prompt(
        "hello", ["text", "audio"], ["audio"], tensors={"audio_inputs": [wav]},
    ).new_input_tensors
    assert set(out) == {"audio_inputs", TEXT_INPUTS, REF_AUDIO, VOICE_KEY}
    assert out["audio_inputs"] == [], "the clip shares the upload's memory"
    assert out[REF_AUDIO][0].numel() == 30 * 24000  # capped at 30 s
    assert out[VOICE_KEY][0].dtype == torch.long
    assert torch.equal(out[VOICE_KEY][0], voice_key_for(wav[: 30 * 24000]))
    assert not torch.equal(out[VOICE_KEY][0], voice_key_for(wav[1 : 30 * 24000 + 1]))


def test_process_prompt_turbo_rejects_short_reference():
    model = _make_model("turbo")
    with pytest.raises(ValueError, match="longer than 5 s"):
        model.process_prompt(
            "hello", ["text", "audio"], ["audio"],
            tensors={"audio_inputs": [_tone(3.0)]},
        )


def _tone(seconds: float, sr: int = 24000) -> torch.Tensor:
    t = torch.arange(int(seconds * sr)) / sr
    return 0.3 * torch.sin(2 * torch.pi * 220 * t)


# Each of these crashed the voice encoder (500) or cloned noise with a 200
@pytest.mark.parametrize("wav,message", [
    (torch.full((2 * 24000,), float("nan")), "NaN or infinite"),
    (torch.full((2 * 24000,), float("inf")), "NaN or infinite"),
    (torch.cat([_tone(1.0), torch.tensor([float("nan")])]), "NaN or infinite"),
    (torch.tensor([0.1]), "s of sound once silence is trimmed"),
    (_tone(0.016), "s of sound once silence is trimmed"),
    (_tone(0.3), "s of sound once silence is trimmed"),
    # 6.2 s long, but the encoder's trim keeps only the burst (frame-rounded)
    (torch.cat([torch.zeros(3 * 24000), _tone(0.2), torch.zeros(3 * 24000)]), r"has 0\.\d+ s of sound"),
    # the trim is relative to the clip's peak, so it keeps all of these
    (torch.zeros(10 * 24000), "silent"),
    (torch.full((5 * 24000,), 0.05), "silent"),  # a DC offset is not sound
    (1e-4 * torch.randn(5 * 24000, generator=torch.Generator().manual_seed(0)), "silent"),
])
def test_process_prompt_rejects_unusable_reference(wav, message):
    with pytest.raises(ValueError, match=message):
        _make_model().process_prompt("hello", ["text", "audio"], ["audio"], tensors={"audio_inputs": [wav]})


def test_process_prompt_accepts_short_but_usable_reference():
    out = _make_model().process_prompt(
        "hello", ["text", "audio"], ["audio"], tensors={"audio_inputs": [_tone(0.6)]},
    ).new_input_tensors
    assert out[REF_AUDIO][0].numel() == int(0.6 * 24000)


def test_undecodable_reference_is_a_client_error(tmp_path):
    # torchcodec raises RuntimeError, not ImportError, on a node without
    # FFmpeg's shared libraries, which importorskip would not catch
    try:
        import torchcodec  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"torchcodec cannot load here: {exc}")
    bad = tmp_path / "ref.wav"
    bad.write_bytes(b"hello world" * 100)
    with pytest.raises(ValueError, match="could not decode the reference audio") as raised:
        ChatterboxModel._decode_audio(str(bad))
    # the message reaches the client, so it names no server path
    assert str(tmp_path) not in str(raised.value)


def test_empty_reference_is_a_client_error(tmp_path):
    pytest.importorskip("soundfile")
    import wave

    # a header and no frames, at a rate that needs resampling
    path = tmp_path / "empty.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
    with pytest.raises(ValueError, match="Reference audio is empty"):
        ChatterboxModel._decode_audio(str(path))


@pytest.mark.parametrize("prompt,inputs,outputs,kwargs,message", [
    ("", ["text"], ["audio"], {}, "non-empty"),
    ("   ", ["text"], ["audio"], {}, "non-empty"),
    ("hi", ["image", "text"], ["audio"], {}, "optional reference audio"),
    ("hi", ["text"], ["text"], {}, "audio output only"),
    ("hi", ["text"], ["audio"], {"voice": "nobody"}, "no voices_dir"),
])
def test_process_prompt_rejects_bad_requests(prompt, inputs, outputs, kwargs, message):
    with pytest.raises(ValueError, match=message):
        _make_model().process_prompt(prompt, inputs, outputs, **kwargs)


def test_process_prompt_enforces_text_limit():
    model = _make_model()
    model.tokenizer = _TokenizerStub(n=model.config.max_text_tokens + 1)
    with pytest.raises(ValueError, match="Split it"):
        model.process_prompt("long", ["text"], ["audio"])


def test_preset_voice_lookup(tmp_path):
    model = _make_model(voices_dir=tmp_path)
    (tmp_path / "amy.wav").write_bytes(b"")
    with pytest.raises(ValueError, match=r"presets: \['amy'\]"):
        model._preset_voice_path("bob")
    assert model._preset_voice_path("amy") == tmp_path / "amy.wav"
    # the file name other servers use for the same preset resolves too
    assert model._preset_voice_path("amy.wav") == tmp_path / "amy.wav"
    # but nothing outside the presets directory does
    (tmp_path.parent / "leak.wav").write_bytes(b"")
    with pytest.raises(ValueError, match="Unknown voice"):
        model._preset_voice_path("../leak")


# ---------------------------------------------------------------------------
# generation knobs and per-request resources
# ---------------------------------------------------------------------------


def test_generation_kwargs_defaults_and_turbo_guards():
    model = _make_model()
    knobs = model.resolve_generation_kwargs({})
    assert knobs["cfg_weight"] == 0.5 and knobs["exaggeration"] == 0.5
    assert knobs["min_p"] == 0.05 and knobs["repetition_penalty"] == 1.2
    assert knobs["max_new_tokens"] == 1000 and knobs["n_cfm_timesteps"] == 10
    assert model.get_max_output_tokens(max_output_tokens=42) == 42
    with pytest.raises(ValueError, match=r"max_output_tokens=5000 is outside \[1, 4096\]"):
        model.resolve_generation_kwargs({"max_output_tokens": 5000})

    configs = model.get_request_resource_configs([], [], {"cfg_weight": 0.3, "temperature": 0.5, "seed": 1})
    assert configs[T3_SAMPLER].temperature == 0.5
    assert configs[T3_SAMPLER].repetition_penalty == 1.2
    # the labels a request opens are the ones its layout names
    assert configs.keys() == {T3_SAMPLER}

    turbo = _make_model("turbo")
    knobs = turbo.resolve_generation_kwargs({"cfg_weight": 0, "exaggeration": 0.0, "min_p": 0})
    assert knobs["cfg_weight"] == 0.0 and knobs["exaggeration"] == 0.0 and knobs["min_p"] == 0.0
    for name, value in (("cfg_weight", 0.5), ("exaggeration", 0.7), ("min_p", 0.1)):
        with pytest.raises(ValueError, match=f"Chatterbox-Turbo has no {name}"):
            turbo.resolve_generation_kwargs({name: value})
    assert knobs["top_k"] == 1000 and knobs["top_p"] == 0.95


# Each of these hung a request for 600 s, failed its whole batch, or was
# served as a 200 with the wrong audio before the knobs were checked
@pytest.mark.parametrize("knobs,message", [
    ({"max_output_tokens": 0}, r"max_output_tokens=0 is outside"),
    ({"max_output_tokens": -5}, r"max_output_tokens=-5 is outside"),
    ({"max_output_tokens": 4097}, r"max_output_tokens=4097 is outside"),
    ({"max_output_tokens": "abc"}, "max_output_tokens must be an integer"),
    ({"max_output_tokens": 12.7}, "max_output_tokens must be an integer"),
    ({"top_p": 0}, r"top_p must be in \(0, 1\]"),
    ({"penalize_prompt": "no"}, "penalize_prompt must be true or false"),
    ({"temperature": -1}, r"temperature=-1.0 is outside"),
    ({"temperature": float("nan")}, "temperature must be a finite number"),
    ({"cfg_weight": 10**400}, "cfg_weight must be a finite number"),  # past float64: not an OverflowError
    # finite in float64 but past fp32 / int32, which fails the sampler for the whole batch
    ({"temperature": 1e39}, r"temperature=1e\+39 is outside \[0.0, 5.0\]"),
    ({"repetition_penalty": 1e39}, r"repetition_penalty=1e\+39 is outside"),
    ({"repetition_penalty": 1e-39}, r"repetition_penalty=1e-39 is outside \[1e-05, 2.0\]"),
    ({"cfg_weight": 1.5}, r"cfg_weight=1.5 is outside \[0.0, 1.0\]"),
    ({"exaggeration": 1e39}, r"exaggeration=1e\+39 is outside \[0.0, 2.0\]"),
    ({"top_p": 1.5}, r"top_p=1.5 is outside"),
    ({"top_k": -3}, r"top_k=-3 is outside"),
    ({"min_p": 2.0}, r"min_p=2.0 is outside"),
    ({"min_p": -0.5}, r"min_p=-0.5 is outside"),
    ({"repetition_penalty": 0}, r"repetition_penalty=0.0 is outside \[1e-05"),
    ({"repetition_penalty": -1}, "repetition_penalty=-1.0 is outside"),
    ({"cfg_weight": "x"}, "cfg_weight must be a finite number"),
    ({"cfg_weight": -1}, "cfg_weight=-1.0 is outside"),
    ({"cfg_weight": float("nan")}, "cfg_weight must be a finite number"),
    ({"exaggeration": float("nan")}, "exaggeration must be a finite number"),
    ({"exaggeration": float("inf")}, "exaggeration must be a finite number"),
    ({"n_cfm_timesteps": 0}, r"n_cfm_timesteps=0 is outside"),
    ({"n_cfm_timesteps": -2}, r"n_cfm_timesteps=-2 is outside"),
    ({"n_cfm_timesteps": 101}, r"n_cfm_timesteps=101 is outside \[1, 100\]"),
    ({"watermark": "false"}, "watermark must be true or false"),
    ({"ignore_eos": 1}, "ignore_eos must be true or false"),
    ({"seed": 2**63}, "seed=.* is outside"),
    ({"seed": -(2**63) - 1}, "seed=.* is outside"),
    ({"seed": True}, "seed must be an integer"),
    ({"temperature": True}, "temperature must be a finite number"),
])
def test_generation_kwargs_reject_bad_values(knobs, message):
    for variant in ("chatterbox", "turbo"):
        with pytest.raises(ValueError, match=message):
            _make_model(variant).resolve_generation_kwargs(knobs)
    # preprocessing checks them too, so the client gets a 400 before the conductor sees them
    with pytest.raises(ValueError, match=message):
        _make_model().process_prompt("hello", ["text"], ["audio"], **knobs)


def test_generation_kwargs_accept_boundary_values():
    model = _make_model()
    knobs = model.resolve_generation_kwargs({
        "max_output_tokens": 1, "temperature": 0, "top_p": 1, "top_k": 0, "min_p": 1,
        "cfg_weight": 0, "exaggeration": 0, "n_cfm_timesteps": 100, "seed": 0,
        "watermark": False, "ignore_eos": True,
    })
    assert knobs["max_new_tokens"] == 1 and isinstance(knobs["max_new_tokens"], int)
    assert knobs["temperature"] == 0.0 and knobs["n_cfm_timesteps"] == 100
    assert knobs["watermark"] is False and knobs["ignore_eos"] is True
    assert model.resolve_generation_kwargs({"max_output_tokens": 4096})["max_new_tokens"] == 4096
    top = model.resolve_generation_kwargs({
        "temperature": 5, "repetition_penalty": 2, "cfg_weight": 1, "exaggeration": 2,
        "top_k": model.config.t3.speech_vocab_size,
    })
    assert (top["temperature"], top["repetition_penalty"]) == (5.0, 2.0)
    assert (top["cfg_weight"], top["exaggeration"]) == (1.0, 2.0)
    # the conductor's seed is any int64
    for seed in (2**63 - 1, -1, -(2**63)):
        model.resolve_generation_kwargs({"seed": seed})
    # a vanishing temperature reaches the engine, which samples it greedily
    assert model.resolve_generation_kwargs({"temperature": 1e-39})["temperature"] == 1e-39
    # a top_k of the whole vocab or more is off, the same as 0
    vocab = model.config.t3.speech_vocab_size
    top_ks = [model.resolve_generation_kwargs({"top_k": k})["top_k"] for k in (vocab - 1, vocab, 2**31)]
    assert top_ks == [vocab - 1, 0, 0]
    # other request fields ride along in the same kwargs and are left alone
    out = model.process_prompt("hello", ["text"], ["audio"], voice="default", language_id=None, seed=7)
    assert set(out.new_input_tensors) == {TEXT_INPUTS}


def test_max_new_tokens_limit_bounds_requests_and_the_default():
    model = _make_model()
    model.config.max_new_tokens_limit = 1000
    assert model.resolve_generation_kwargs({"max_output_tokens": 1000})["max_new_tokens"] == 1000
    with pytest.raises(ValueError, match="over this deployment's limit of 1000"):
        model.resolve_generation_kwargs({"max_output_tokens": 1001})
    with pytest.raises(ValueError, match="over this deployment's limit"):
        model.process_prompt("hello", ["text"], ["audio"], max_output_tokens=4096)
    # a limit under the default lowers the default instead of refusing every request
    model.config.max_new_tokens_limit = 300
    assert model.resolve_generation_kwargs({})["max_new_tokens"] == 300
    assert model.get_max_output_tokens() == 300


@pytest.mark.parametrize("name", ["chatterbox", "chatterbox_multilingual", "chatterbox_turbo"])
def test_shipped_yaml_fits_its_request_cap_in_the_kv_pool(name, caplog):
    path = Path(__file__).parents[2] / "configs" / f"{name}.yaml"
    cfg = yaml.safe_load(path.read_text())
    model = _make_model(name)
    model.config.max_new_tokens_limit = cfg["model_kwargs"]["max_new_tokens_limit"]
    caplog.set_level(logging.INFO)
    model.validate_config_yaml(cfg, str(path))
    assert "wait there for pages" not in caplog.text, "the cap's requests at max_new_tokens_limit should all fit"
    # At the T3 table's 4096 tokens fewer requests fit. T3 has no rebuild and its pool no host pages, so each request
    # reserves its footprint at admission and the rest wait there: started, with a line that says so.
    model.config.max_new_tokens_limit = None
    model.validate_config_yaml(cfg, str(path))
    assert "wait there for pages" in caplog.text
    # without a cap nothing bounds the pool: started, with a warning
    model.validate_config_yaml({k: v for k, v in cfg.items() if k != "max_concurrent_requests"}, str(path))
    assert "sets no max_concurrent_requests" in caplog.text


def test_a_cap_past_the_s3gen_streams_slots_is_refused():
    """A request holds its S3Gen stream's slot until it is torn down. Past the pool's slots, a chunk step's admit
    waits for a slot where the conductor would have queued the request."""
    path = Path(__file__).parents[2] / "configs" / "chatterbox.yaml"
    cfg = yaml.safe_load(path.read_text())
    model = _make_model()
    model.config.max_new_tokens_limit = cfg["model_kwargs"]["max_new_tokens_limit"]
    cap = cfg["max_concurrent_requests"]
    cfg["resources"][S3GEN_STREAM] = {"max_slots": cap}
    with pytest.raises(ValueError, match=rf"need {cap} slots of resources\.{S3GEN_STREAM} .* leaves {cap - 1} of its"):
        model.validate_config_yaml(cfg, str(path))
    cfg["resources"][S3GEN_STREAM] = {"max_slots": cap + 1}
    model.validate_config_yaml(cfg, str(path))


def _fits(model, cap: int, max_num_pages: int) -> bool:
    cfg = {"max_concurrent_requests": cap, "resources": {"t3_kv": {"page_size": 64, "max_num_pages": max_num_pages}}}
    try:
        model.validate_config_yaml(cfg, "x.yaml")
    except ValueError as error:
        assert f"need {max_num_pages + 1} pages" in str(error)
        return False
    return True


def test_kv_fit_counts_a_request_and_the_sink_page():
    # T3 has no rebuild and its pool no host pages, so each request reserves its footprint at admission and the pool
    # holds one under any cap: 25 pages for each of its two CFG streams, and the sink page
    model = _make_model()
    model.config.max_new_tokens_limit = 1000
    assert _fits(model, 30, 51) and not _fits(model, 30, 50)
    # one stream of 30 pages
    turbo = _make_model("turbo")
    turbo.config.max_new_tokens_limit = 1000
    assert _fits(turbo, 50, 31) and not _fits(turbo, 50, 30)
    # T3 repeats the speech BOS, so 34 + 512 + 2 + 989 tokens take a 25th page
    model.config.max_new_tokens_limit = 989
    assert not _fits(model, 30, 50)


# ---------------------------------------------------------------------------
# walk plan
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("voice", [False, True])
def test_the_plan_picks_the_voice_walks_and_carries_each_partitions_knobs(voice):
    model = _make_model()
    signals = {name: [SimpleNamespace(name=name)] for name in (TEXT_INPUTS, *((REF_AUDIO, VOICE_KEY) * voice))}
    inputs = ["text", "audio"] if voice else ["text"]
    t3 = model.walk_plan("T3", inputs, ["audio"], signals, {"cfg_weight": 0.4})
    assert [(step.walk, dict(step.bind)) for step in t3] == [
        ("prefill_voice" if voice else "prefill", {}), ("decode", {PREV_TOKEN: SPEECH_TOKENS}),
    ]
    assert all(step.step_metadata == {"cfg_weight": 0.4, "exaggeration": 0.5, "min_p": 0.05} for step in t3)
    (s3,) = model.walk_plan("S3Gen", inputs, ["audio"], signals, {})
    assert s3.walk == ("s3gen_chunk_voice" if voice else "s3gen_chunk")
    assert s3.step_metadata == {"n_cfm_timesteps": 10, "watermark": True}


def test_t3_dtype_switch():
    from mstar.model.chatterbox.chatterbox_model import _parse_dtype

    model = _make_model()
    assert model.get_node_precision("T3") == NodePrecision(torch.bfloat16, autocast=False)
    assert model.get_node_precision("voice_encoder") == NodePrecision(torch.float32, autocast=False)
    assert model.get_node_precision("s3gen") == NodePrecision(None, autocast=False)
    assert _parse_dtype("float32") == torch.float32 and _parse_dtype("bf16") == torch.bfloat16
    with pytest.raises(ValueError, match="t3_dtype"):
        _parse_dtype("int8")
    # float32 would size the KV cache and plan the paged attention in fp32,
    # which FlashInfer cannot run: refused up front with a clear message
    with pytest.raises(ValueError, match="cannot be served"):
        ChatterboxModel(model_path_hf="ResembleAI/chatterbox", variant="chatterbox", t3_dtype="float32")
    assert ChatterboxModel(
        model_path_hf="ResembleAI/chatterbox", variant="chatterbox", t3_dtype="float16",
    ).get_node_precision("T3").param_dtype == torch.float16


# ---------------------------------------------------------------------------
# T3 submodule: step declaration, packing, batching, captures (no weights)
# ---------------------------------------------------------------------------


class _TinyT3(torch.nn.Module):
    """Stands in for T3Model: embedding tables and the methods the submodule calls."""

    def __init__(self, config: T3Config, dim: int = 8):
        super().__init__()
        self.config = config
        self.speech_emb = torch.nn.Embedding(config.speech_vocab_size, dim)
        self.speech_pos_emb = torch.nn.Embedding(config.speech_pos_table_size, dim)
        self.text_emb = torch.nn.Embedding(config.text_vocab_size, dim)

    def conditioning(self, speaker_emb, prompt_tokens, emotion_adv):
        return torch.zeros(1, self.config.cond_len, self.speech_emb.embedding_dim)

    def build_prefill_embeds(self, cond_emb, text_ids, *, uncond=False):
        text = torch.zeros_like(self.text_emb(text_ids)) if uncond else self.text_emb(text_ids)
        bos = self.speech_emb(torch.tensor([self.config.start_speech_token]))
        parts = [cond_emb, text, bos] + ([bos] if self.config.duplicate_bos_in_prefill else [])
        return torch.cat(parts)

    def embed_speech(self, ids, position):
        return self.speech_emb(ids) + self.speech_pos_emb.weight[position]


class _StubResource:
    """Stands in for a built resource the T3 handles hold."""

    def layer_view(self, i):
        return torch.empty(0)


def _t3_submodule(variant="chatterbox"):
    model = _make_model(variant)
    voice = BuiltinT3Voice(
        speaker_emb=torch.zeros(256), prompt_tokens=torch.zeros(3, dtype=torch.long),
    )
    sub = T3Submodule(_TinyT3(model.config.t3), model.config, builtin_voice=voice)
    resources = {spec.resource_key: _StubResource() for spec in node_resources(model)}
    sub.bind_node_state(node_handles(model, "T3", resources))
    return sub


def _fwd_info(rid, cfg_weight=0.5, temperature=0.8, max_new=1000):
    # the wire id differs from the handle, so state keyed by the wrong one shows
    return SimpleNamespace(
        request_id=f"wire-{rid}", rid_handle=rid,
        step_metadata={"cfg_weight": cfg_weight, "exaggeration": 0.5, "min_p": 0.05},
        resource_configs={T3_SAMPLER: SimpleNamespace(temperature=temperature, ignore_eos=False)},
        max_tokens=max_new, random_seed=0,
    )


def test_t3_prefill_inputs_and_cfg_step_declaration():
    sub = _t3_submodule()
    inputs = [
        sub.prepare_inputs("prefill", _fwd_info("a"), {TEXT_INPUTS: [torch.tensor([255, 5, 6, 0])]}),
        sub.prepare_inputs("prefill", _fwd_info("b"), {TEXT_INPUTS: [torch.tensor([255, 7, 0])]}),
    ]
    cond_len = sub.t3.cond_len
    assert inputs[0].input_seq_len == cond_len + 4 + 2  # cond | text | BOS BOS
    assert inputs[1].input_seq_len == cond_len + 3 + 2
    assert inputs[0].resource_step_info is True
    assert inputs[0].tensor_inputs["uncond_embeds"].shape == inputs[0].input_embeds.shape

    batch = ExecutingBatch(
        node_name="T3", step_context=_step_context("prefill", ["a", "b"]),
        per_request_input_tensors={}, per_request_info={},
    )
    assert sub.can_batch(batch, inputs)
    packed = sub.preprocess("prefill", ModelInputsFromEngine(request_ids=["a", "b"], per_request_info={}), inputs)
    total = inputs[0].input_seq_len + inputs[1].input_seq_len
    assert packed["input_embeds"].shape[0] == 2 * total  # main rows then uncond rows
    assert packed["requires_cfg"] is True
    assert packed["cfg_weight"].tolist() == [[0.5], [0.5]]
    # sampling knobs are the sampler resource's, not forward inputs
    assert set(packed) == {"input_embeds", "requires_cfg", "cfg_weight"}

    step = engine_step(sub, graph_walk="prefill", request_ids=["a", "b"], inputs=inputs)
    assert step.cg_key_info is True
    labels = [(s.request_id, s.label, s.span) for s in step.segments]
    assert labels == [
        ("a", COND_LABEL, inputs[0].input_seq_len), ("b", COND_LABEL, inputs[1].input_seq_len),
        ("a", UNCOND_LABEL, inputs[0].input_seq_len), ("b", UNCOND_LABEL, inputs[1].input_seq_len),
    ]
    assert step.steps[T3_KV].combined_labels == {(COND_LABEL, UNCOND_LABEL): "main+uncond"}
    assert step.steps[T3_ATTN].causal is True
    assert set(step.steps) == {T3_KV, T3_ATTN, T3_POS, T3_SAMPLER}
    tracked = step.steps[T3_SAMPLER].prefill_tracked_tokens
    assert tracked["a"].tolist() == [sub.t3.start_speech_token]


def test_t3_decode_inputs_track_speech_positions_and_no_cfg_is_single_stream():
    sub = _t3_submodule()
    info = _fwd_info("a", cfg_weight=0.0)

    def decode(token, iteration):
        loop = InputMetadata(dynamic_loop_iter_counts={"decode_loop": iteration})
        return sub.prepare_inputs("decode", info, {PREV_TOKEN: [torch.tensor([token])]}, input_metadata=loop)

    d1 = decode(17, 0)
    d2 = decode(18, 1)
    assert d1.input_seq_len == 1 and d1.resource_step_info is False
    expected = sub.model.speech_emb(torch.tensor([18])) + sub.model.speech_pos_emb(torch.tensor([2]))
    assert torch.allclose(d2.input_embeds, expected)
    with pytest.raises(ValueError, match="past the T3 table"):
        decode(18, sub.t3.speech_pos_table_size - 1)

    step = engine_step(sub, graph_walk="decode", request_ids=["a"], inputs=[d1])
    assert step.cg_key_info is False and step.steps[T3_KV].combined_labels == {}
    assert [(s.label, s.span) for s in step.segments] == [(COND_LABEL, 1)]
    assert step.steps[T3_SAMPLER].prefill_tracked_tokens == {}

    packed = sub.preprocess("decode", ModelInputsFromEngine(request_ids=["a"], per_request_info={}), [d1])
    assert packed["input_embeds"].shape == (1, 8) and packed["requires_cfg"] is False


def test_t3_batches_only_one_guidance_mode_and_captures_both():
    sub = _t3_submodule()
    on = sub.prepare_inputs("prefill", _fwd_info("a", cfg_weight=0.5), {TEXT_INPUTS: [torch.tensor([255, 0])]})
    off = sub.prepare_inputs("prefill", _fwd_info("b", cfg_weight=0.0), {TEXT_INPUTS: [torch.tensor([255, 0])]})
    batch = ExecutingBatch(
        node_name="T3", step_context=_step_context("prefill", ["a", "b"]),
        per_request_input_tensors={}, per_request_info={},
    )
    assert not sub.can_batch(batch, [on, off])
    assert sub.can_batch(batch, [on, on])
    assert sub.cg_key_info("decode", {"a": _fwd_info("a", 0.5), "b": _fwd_info("b", 0.5)}) is True
    assert sub.cg_key_info("decode", {"a": _fwd_info("a", 0.5), "b": _fwd_info("b", 0.0)}) is None
    # the engine passes the batch's input metadata too
    assert sub.cg_key_info("decode", {"a": _fwd_info("a", 0.5)}, per_request_input_metadata={}) is True

    configs = sub.get_accelerator_graph_configs(torch.device("cpu"))
    batched = [c for c in configs if isinstance(c, BatchedAcceleratorGraphConfig)]
    keys = {c.additional_key_info: c for c in batched}
    assert set(keys) == {True, False}
    assert keys[True].total_tokens_multiplier == 2 and keys[False].total_tokens_multiplier == 1
    assert keys[True].single_request_inputs.resource_step_info is True
    assert keys[True].capture_batch_sizes == [1, 2, 4, 8, 16, 32]
    assert all(c.capture_graph_walk == "decode" for c in batched)

    turbo = _t3_submodule("turbo")
    turbo_cfgs = [
        c for c in turbo.get_accelerator_graph_configs(torch.device("cpu"))
        if isinstance(c, BatchedAcceleratorGraphConfig)
    ]
    assert [c.additional_key_info for c in turbo_cfgs] == [False]
    assert turbo.cg_key_info("decode", {"a": _fwd_info("a", 0.5)}) is False


def test_t3_prefill_is_captured_as_packed_graphs_for_both_guidance_modes():
    """Prefill replays packed captures (token buckets x small batch sizes) under
    both prefill walks; the stand-in inputs carry the guidance branch's second
    embedding row set like ``prepare_inputs`` does. The knob turns it off."""
    sub = _t3_submodule()
    packed = [
        c for c in sub.get_accelerator_graph_configs(torch.device("cpu"))
        if isinstance(c, PackedAcceleratorGraphConfig)
    ]
    assert {c.additional_key_info for c in packed} == {True, False}
    for cfg in packed:
        assert cfg.capture_graph_walk == "prefill"
        assert cfg.replay_graph_walks == ["prefill", "prefill_voice"]
        assert cfg.capture_token_lengths == {1: T3Submodule.PREFILL_TOKEN_BUCKETS}
        assert cfg.capture_batch_sizes == T3Submodule.PREFILL_CAPTURE_BATCH_SIZES == [1, 2, 4, 8]
        assert cfg.caps_eager_batch_size is False and cfg.compile is False
        # the combined cond + uncond plan carries twice the input tokens
        assert cfg.total_tokens_multiplier == (2 if cfg.additional_key_info else 1)
        assert cfg.get_total_tokens(1) == [n * cfg.total_tokens_multiplier for n in T3Submodule.PREFILL_TOKEN_BUCKETS]
        stand_in = cfg.make_node_input(7)
        assert stand_in.input_seq_len == 7
        assert stand_in.input_embeds.shape == (7, sub.t3.hidden_size)
        assert stand_in.resource_step_info is cfg.additional_key_info
        assert ("uncond_embeds" in stand_in.tensor_inputs) is cfg.additional_key_info
        assert float(stand_in.tensor_inputs["cfg_weight"]) == (0.5 if cfg.additional_key_info else 0.0)
    prefill = ExecutingBatch(
        node_name="T3", step_context=_step_context("prefill_voice", ["a"]),
        per_request_input_tensors={}, per_request_info={},
    )
    inputs = [sub.prepare_inputs("prefill", _fwd_info("a"), {TEXT_INPUTS: [torch.tensor([255, 0])]})]
    assert sub.can_use_accelerator_graphs(prefill, inputs)

    sub.config.t3_prefill_graphs = False
    assert not any(
        isinstance(c, PackedAcceleratorGraphConfig)
        for c in sub.get_accelerator_graph_configs(torch.device("cpu"))
    )
    assert not sub.can_use_accelerator_graphs(prefill, inputs)


def test_sampler_min_p_goes_through_the_resource():
    """The reference applies min_p after the penalty and temperature; that
    order only exists inside the sampler, so the knob rides the request's
    SamplingReqConfig and the T3 node declares the capability."""
    model = _make_model()
    assert model.get_request_resource_configs([], [], {"seed": 1})[T3_SAMPLER].min_p == 0.05
    assert _sampler_spec(model).enable_min_p is True
    turbo = _make_model("turbo")
    assert turbo.get_request_resource_configs([], [], {"seed": 1})[T3_SAMPLER].min_p == 0.0
    with pytest.raises(ValueError, match="Chatterbox-Turbo has no min_p"):
        turbo.get_request_resource_configs([], [], {"min_p": 0.1, "seed": 1})
    assert _sampler_spec(turbo).enable_min_p is False


def test_t3_stop_on_eos():
    sub = _t3_submodule()
    info = _fwd_info("a", max_new=3)
    sub.prepare_inputs("prefill", info, {TEXT_INPUTS: [torch.tensor([255, 0])]})
    info.graph_walk = "decode"
    out = {SPEECH_TOKENS: [torch.tensor([12])]}
    sub.postprocess("a", info, out)
    assert torch.equal(out[PREV_TOKEN][0], out[SPEECH_TOKENS][0])
    assert sub.check_stop("a", info, out) == set()
    eos = {SPEECH_TOKENS: [torch.tensor([sub.t3.stop_speech_token])]}
    sub.postprocess("a", info, eos)
    assert sub.check_stop("a", info, eos) == {"decode_loop"}
    info.resource_configs[T3_SAMPLER].ignore_eos = True
    assert sub.check_stop("a", info, eos) == set()
    sub.postprocess("a", info, out)
    # 3 generated of max_new 3: the budget is the loop cap's to end
    assert sub.check_stop("a", info, out) == set()
    # a stop token at prefill ends the partition: there is no decode loop yet
    prefill = SimpleNamespace(**{**vars(_fwd_info("b")), "graph_walk": "prefill"})
    assert sub.check_stop("b", prefill, eos) == {END_PARTITION}


# ---------------------------------------------------------------------------
# S3Gen submodule: token filtering, references, voice cache
# ---------------------------------------------------------------------------


class _FakeS3Gen(torch.nn.Module):
    """Frame bookkeeping of the real S3Gen without its network: one token is
    two mel frames, one frame 480 samples; the mel carries the token id so the
    tests can see which frames a chunk re-synthesised."""

    dtype = torch.float32

    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.calls = []
        self.rows_calls = []
        self.buckets = []
        self.vocoder = SimpleNamespace(m_source=SimpleNamespace(draw_noise=lambda *args: None))

    def draw_noise(self, batch, prompt_len, gen_len, generator):
        return torch.zeros(batch, 80, prompt_len + gen_len)

    def tokens_to_mel(self, tokens, lens, ref, *, n_timesteps, generator=None, noise=None, finalize=True):
        self.calls.append(("mel", tokens.shape, int(lens[0]), n_timesteps, ref, finalize, noise is not None))
        frames = tokens.repeat_interleave(2, dim=1).float()[:, None]  # [1, 1, 2L]
        if not finalize:
            frames = frames[:, :, :-6]
        return frames.expand(-1, 80, -1).clone()

    def tokens_to_mel_rows(self, rows, *, n_timesteps, frame_bucket=0):
        self.buckets.append(frame_bucket)
        mels = [
            self.tokens_to_mel(
                row.tokens[None], torch.tensor([row.tokens.numel()]), row.ref, n_timesteps=n_timesteps,
                noise=row.noise, finalize=row.finalize,
            )
            for row in rows
        ]
        self.rows_calls.append(len(rows))  # kept apart so ``calls`` keeps its per-row order
        return mels

    def vocode(self, mel, *, generator=None, noise=None, cache_source=None, fade_in=True):
        self.calls.append(("vocode", mel.shape[-1], cache_source is not None, fade_in))
        wav = mel[:, 0].repeat_interleave(480, dim=1) / 10000.0
        return wav, torch.ones(1, 1, wav.shape[-1])

    def mel_to_wav(self, mel, *, generator=None, fade_in=True):
        return self.vocode(mel, generator=generator, fade_in=fade_in)[0]


def _s3_info(seed=7, watermark=False, rid="r"):
    return SimpleNamespace(
        request_id=f"wire-{rid}", rid_handle=rid, random_seed=seed,
        step_metadata={"n_cfm_timesteps": 4, "watermark": watermark},
    )


def _fake_resources():
    """``test/chatterbox/fake_resources.py``, loaded by path as `test_cosyvoice3_model` loads it."""
    path = Path(__file__).resolve().parents[1] / "chatterbox" / "fake_resources.py"
    spec = importlib.util.spec_from_file_location("chatterbox_test_fake_resources", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FAKES = _fake_resources()


def _bind_stream(sub: S3GenSubmodule) -> None:
    FAKES.FakeS3GenStream(sub)


def _s3_submodule(variant="chatterbox"):
    config = ChatterboxConfig.from_variant(variant)
    config.stream_context_tokens = 0  # these tests check the full-history bookkeeping
    fake = _FakeS3Gen()
    builtin = SimpleNamespace(num_prompt_tokens=4)
    sub = S3GenSubmodule(fake, s3_tokenizer=None, config=config, builtin_voice=builtin)
    _bind_stream(sub)
    return sub, fake


def _prepare(sub, inputs, rid="r", **kwargs):
    fields = sub.stream.host_fields
    if not fields.is_open(rid):
        fields.open(rid)
    return sub.prepare_inputs("s3gen_chunk", _s3_info(rid=rid), inputs, **kwargs)


_s3gen_step = FAKES.s3gen_step


def _run(sub, tokens, is_final=None, rid="r", edges=None):
    """``tokens`` is every token the stream has delivered, as the left-context edge hands them over."""
    inputs = {SPEECH_TOKENS: [tokens] if tokens is not None else [], **(edges or {})}
    kwargs = {} if is_final is None else {"is_final_stream_chunk": is_final}
    prepared = _prepare(sub, inputs, rid=rid, **kwargs)
    return prepared, _s3gen_step(sub, {rid: prepared})[rid]


def _held(sub, rid="r"):
    return host(sub.stream, rid, "main", 0)


def test_s3gen_offline_chunk_filters_control_tokens_and_uses_builtin_voice():
    sub, fake = _s3_submodule()
    tokens = torch.tensor([[6561], [10], [20], [6562]])  # BOS, speech, speech, EOS
    prepared, pcm = _run(sub, tokens, is_final=True)
    plan = prepared.kwargs["plan"]
    assert plan.tokens.tolist() == [10, 20] and plan.is_final is True
    assert prepared.kwargs["ref"] is sub.builtin_voice
    assert prepared.kwargs["n_timesteps"] == 4 and prepared.kwargs["watermark"] is False
    assert pcm.dtype == torch.int16 and pcm.numel() == 2 * 2 * 480
    assert fake.calls[0][1:4] == ((1, 2), 2, 4) and fake.calls[0][5] is True


def test_s3gen_stop_token_does_not_end_the_stream():
    # ignore_eos decodes past the stop token; only the engine's flag ends the stream
    sub, _ = _s3_submodule()
    prepared, a = _run(sub, torch.tensor([[10], [6562]]), is_final=False)
    assert prepared.kwargs["plan"].is_final is False
    prepared, b = _run(sub, torch.tensor([[10], [6562], [6562]]))  # no flag at all
    assert prepared.kwargs["plan"].is_final is False
    prepared, c = _run(sub, torch.tensor([[10], [6562], [6562], [30], [40]]), is_final=True)
    assert prepared.kwargs["plan"].is_final is True
    # the speech after the stop tokens is vocoded: as much audio as 10, 30, 40 in one chunk
    whole, _ = _s3_submodule()
    _, ref = _run(whole, torch.tensor([[10], [30], [40]]), is_final=True)
    assert a.numel() + b.numel() + c.numel() == ref.numel() > 0


def test_s3gen_turbo_appends_silence_and_empty_input_yields_no_audio():
    sub, fake = _s3_submodule("turbo")
    prepared, pcm = _run(sub, torch.tensor([[5], [6562]]), is_final=True)
    assert fake.calls[0][1] == (1, 4)  # 5 + three silence tokens
    assert pcm.numel() == 4 * 2 * 480

    sub, fake = _s3_submodule("turbo")
    _, pcm = _run(sub, torch.tensor([[6562]]), is_final=True)
    assert pcm.numel() == 0 and fake.calls == []
    sub, fake = _s3_submodule("turbo")
    _, pcm = _run(sub, None, is_final=True)  # empty final flush
    assert pcm.numel() == 0


def test_s3gen_streaming_holds_back_lookahead_and_vocoder_tail():
    sub, fake = _s3_submodule()
    spf = 2 * 480  # samples per token
    tail = sub.cache_samples  # 8 frames x 480

    # chunk 1: 15 tokens, not final -> 12 tokens decoded, 8 frames held back
    prepared, pcm1 = _run(sub, torch.arange(1, 16)[:, None], is_final=False)
    assert pcm1.numel() == 12 * spf - tail
    mel_call, voc_call = fake.calls[-2], fake.calls[-1]
    assert mel_call[1] == (1, 15) and mel_call[5] is False and mel_call[6] is True  # noise field passed
    assert voc_call == ("vocode", 24, False, True)  # 24 new frames, no source cache, utterance fade-in
    assert _held(sub)["token_offset"] == 12
    # prompt frames + every token the request may still produce
    assert prepared.kwargs["plan"].noise.shape[-1] == 2 * (4 + ChatterboxConfig.chatterbox().t3.max_speech_tokens)

    # chunk 2: 25 more tokens (40 total), still not final -> tokens 12..37 new
    _, pcm2 = _run(sub, torch.arange(1, 41)[:, None], is_final=False)
    assert pcm2.numel() == (37 - 12) * spf  # tail re-emitted, new tail withheld
    mel_call, voc_call = fake.calls[-2], fake.calls[-1]
    assert mel_call[1] == (1, 40) and mel_call[5] is False
    assert voc_call == ("vocode", 8 + 25 * 2, True, False)  # cache frames + new, source continued, no fade-in
    assert _held(sub)["token_offset"] == 37

    # a small chunk still moves the look-ahead window: 2 more tokens decoded
    _, pcm3 = _run(sub, torch.arange(1, 43)[:, None], is_final=False)
    assert pcm3.numel() == (39 - 37) * spf
    assert _held(sub)["token_offset"] == 39

    # final flush with EOS: everything left (43 tokens total) is decoded
    history = torch.cat([torch.arange(1, 44), torch.tensor([6562])])[:, None]
    _, pcm4 = _run(sub, history, is_final=True)
    assert pcm4.numel() == (43 - 39) * spf + tail
    assert fake.calls[-2][1] == (1, 43) and fake.calls[-2][5] is True
    assert _held(sub)["done"]
    total = pcm1.numel() + pcm2.numel() + pcm3.numel() + pcm4.numel()
    assert total == 43 * spf

    # after the end, further chunks are ignored
    _, pcm5 = _run(sub, torch.cat([history, torch.tensor([[1]])]), is_final=True)
    assert pcm5.numel() == 0


def test_s3gen_streaming_final_flush_without_new_tokens_releases_the_tail():
    sub, fake = _s3_submodule()
    history = torch.arange(1, 21)[:, None]
    _, pcm1 = _run(sub, history, is_final=False)  # 17 decoded
    _, pcm2 = _run(sub, torch.cat([history, torch.tensor([[6562]])]), is_final=True)  # EOS only: 20 total, 3 new
    assert pcm1.numel() + pcm2.numel() == 20 * 2 * 480
    sub, fake = _s3_submodule()
    _run(sub, history, is_final=False)
    # engine says final but no new tokens arrive: the look-ahead tokens still finish
    _, pcm = _run(sub, history, is_final=True)
    assert pcm.numel() == 3 * 2 * 480 + sub.cache_samples


def test_s3gen_streaming_turbo_adds_silence_only_at_the_end():
    sub, fake = _s3_submodule("turbo")
    _run(sub, torch.arange(1, 21)[:, None], is_final=False)
    assert fake.calls[0][1] == (1, 20)
    _run(sub, torch.arange(1, 22)[:, None], is_final=True)
    assert fake.calls[-2][1] == (1, 24)  # 21 tokens + 3 silence, finalised once


def test_s3gen_reference_is_cached_per_voice_key():
    sub, _ = _s3_submodule()
    calls = []
    sub.condition = lambda wav: calls.append(wav.numel()) or SimpleNamespace(num_prompt_tokens=3)  # noqa: E731
    inputs = {
        SPEECH_TOKENS: [torch.tensor([[1]])], REF_AUDIO: [torch.zeros(2400)], VOICE_KEY: [torch.tensor([99])],
    }
    first = _prepare(sub, inputs)
    second = _prepare(sub, inputs)
    assert first.kwargs["ref"] is second.kwargs["ref"]
    assert calls == [2400]
    assert first.kwargs["plan"].is_final is False  # no flag, no EOS, tokens present


def test_voice_cache_is_lru():
    cache = VoiceCache(2)
    cache.put(1, "a")
    cache.put(2, "b")
    assert cache.get(1) == "a"
    cache.put(3, "c")
    assert cache.get(2) is None and cache.get(1) == "a" and cache.get(3) == "c"


def test_load_audio_decodes_with_soundfile_to_24k_mono(tmp_path):
    sf = pytest.importorskip("soundfile")
    sr = 16000
    t = torch.arange(sr) / sr
    stereo = torch.stack([torch.sin(2 * torch.pi * 440 * t), torch.zeros(sr)], dim=1)
    sf.write(str(tmp_path / "ref.wav"), stereo.numpy(), sr)

    loaded = _make_model().load_audio(str(tmp_path / "ref.wav"), "cpu")

    assert loaded.metadata == {"sample_rate": 24000, "num_channels": 1}
    assert loaded.data.dtype == torch.float32 and loaded.data.ndim == 1
    # one second of audio, resampled to 24 kHz and averaged to mono (half amplitude)
    assert abs(loaded.data.shape[0] - 24000) <= 1
    assert 0.4 < loaded.data.abs().max() < 0.55


def test_s3gen_batches_requests_into_one_flow_solve_and_matches_sequential():
    """Two streams advanced together give exactly the audio each gets alone,
    while their flow solves go through one rows call."""
    batched, fake_b = _s3_submodule()
    single, fake_s = _s3_submodule()
    # handle 0 is a real request
    chunks = {0: [torch.arange(1, 21), torch.arange(21, 41), torch.tensor([41, 42])],
              1: [torch.arange(101, 116), torch.arange(116, 131), torch.tensor([])]}
    finals = [False, False, True]

    def history(rid, step):
        return torch.cat(chunks[rid][: step + 1]).long()

    expected = {rid: [] for rid in chunks}
    for rid in chunks:
        for step, final in enumerate(finals):
            expected[rid].append(_run(single, history(rid, step), is_final=final, rid=rid)[1])

    got = {rid: [] for rid in chunks}
    for step, final in enumerate(finals):
        prepared = {
            rid: _prepare(batched, {SPEECH_TOKENS: [history(rid, step)]}, rid=rid, is_final_stream_chunk=final)
            for rid in chunks
        }
        assert batched.can_batch(None, list(prepared.values()))
        packed = batched.preprocess("s3gen_chunk", None, list(prepared.values()))
        assert packed["rid"] == [0, 1] and [plan.is_final for plan in packed["plan"]] == [final, final]
        for rid, pcm in _s3gen_step(batched, prepared).items():
            got[rid].append(pcm)

    for rid in chunks:
        for mine, theirs in zip(got[rid], expected[rid], strict=True):
            assert torch.equal(mine, theirs)
    # every step solves both streams in one padded batch (1's empty final
    # flush still finalises its three withheld look-ahead tokens)
    assert fake_b.rows_calls == [2, 2, 2]
    assert set(fake_s.rows_calls) == {1}


def test_s3gen_batching_is_bounded_and_single_requests_keep_the_plain_path():
    sub, _ = _s3_submodule()
    one = [_prepare(sub, {SPEECH_TOKENS: [torch.tensor([1, 2])]}, rid="a")]
    assert not sub.can_batch(None, one)
    assert set(sub.preprocess("s3gen_chunk", None, one)) >= {"rid", "plan", "ref"}
    many = one * (sub.MAX_BATCH_SIZE + 1)
    assert not sub.can_batch(None, many) and sub.can_batch(None, one * 2)


def test_materialize_checkpointed_refuses_modules_with_computed_buffers():
    """A meta build + to_empty() would hand back uninitialised memory for a
    buffer computed in __init__ (the GPU HiFT window came out as garbage that
    way); such modules must be built for real."""
    from mstar.engine.precision import NodePrecision
    from mstar.model.chatterbox.loader import materialize_checkpointed

    class WithWindow(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(4, 4)
            self.register_buffer("window", torch.hann_window(16), persistent=False)

    with torch.device("meta"):
        bad = WithWindow()
        good = torch.nn.Linear(4, 4)
    with pytest.raises(ValueError, match="window"):
        materialize_checkpointed(bad, NodePrecision(torch.float32), "cpu")
    assert materialize_checkpointed(good, NodePrecision(torch.float32), "cpu").weight.device.type == "cpu"


def test_s3gen_context_window_bounds_the_solve_and_keeps_the_frame_bookkeeping():
    """With ``stream_context_tokens`` the flow sees only the prompt plus the
    last settled tokens, but the emitted audio must be the same as the full
    history run (the fake decoder's mel depends on nothing but the token ids,
    so any bookkeeping slip shows up as different or missing frames)."""
    full, fake_full = _s3_submodule()
    windowed, fake_win = _s3_submodule()
    windowed.context_tokens = 10
    chunks = [torch.arange(1, 21), torch.arange(21, 41), torch.arange(41, 61), torch.tensor([61, 62])]
    finals = [False, False, False, True]

    histories = [torch.cat(chunks[: k + 1]) for k in range(len(chunks))]
    out_full = [_run(full, h, is_final=f)[1] for h, f in zip(histories, finals, strict=True)]
    out_win = [_run(windowed, h, is_final=f)[1] for h, f in zip(histories, finals, strict=True)]

    for a, b in zip(out_full, out_win, strict=True):
        assert torch.equal(a, b)
    full_lens = [c[1][1] for c in fake_full.calls if c[0] == "mel"]
    win_lens = [c[1][1] for c in fake_win.calls if c[0] == "mel"]
    # chunk 1 settles 17 tokens (20 - 3 look-ahead); chunk 2's solve keeps the
    # last 10 of them (tokens 7..39 = 33), chunk 3 likewise (27..59 = 33) and
    # the final one starts at 57 - 10 = 47 of 62 tokens
    assert full_lens == [20, 40, 60, 62]
    assert win_lens == [20, 33, 33, 15]


def test_streaming_and_compile_knobs_reach_the_config():
    model = ChatterboxModel(
        model_path_hf="ResembleAI/chatterbox", variant="chatterbox",
        stream_context_tokens=25, s3gen_compile=True,
    )
    assert model.config.stream_context_tokens == 25 and model.config.s3gen_compile is True
    assert model.config.s3gen_graphs is False  # compile replaces the graphs
    assert _make_model().config.s3gen_compile is False


def test_a_first_stream_chunk_shorter_than_the_vocoder_cache_is_refused():
    """Chunk 1 vocodes its tokens past the 3-token look-ahead, 2 mel frames each; under the 8-frame
    vocoder cache, chunk 2's crossfade read a short tail and every streamed request failed there."""
    with pytest.raises(ValueError, match="stream_first_chunk_tokens"):
        ChatterboxModel(model_path_hf="ResembleAI/chatterbox", variant="chatterbox", stream_first_chunk_tokens=6)
    ChatterboxModel(model_path_hf="ResembleAI/chatterbox", variant="chatterbox", stream_first_chunk_tokens=7)
    # the offline decode has no first chunk
    ChatterboxModel(
        model_path_hf="ResembleAI/chatterbox", variant="chatterbox", stream_first_chunk_tokens=1, stream_chunk_tokens=0,
    )


def test_graph_and_precision_knobs_reach_the_config():
    model = ChatterboxModel(
        model_path_hf="ResembleAI/chatterbox", variant="chatterbox",
        s3gen_graphs=True, s3gen_estimator_dtype="bfloat16", t3_prefill_graphs=False,
    )
    assert model.config.s3gen_graphs is True
    assert model.config.s3gen_frame_bucket == 64  # graphs need a bucket; 0 becomes the default one
    assert model._s3gen_estimator_dtype == torch.bfloat16
    assert model.config.t3_prefill_graphs is False
    with pytest.raises(ValueError, match="alternatives"):
        ChatterboxModel(
            model_path_hf="ResembleAI/chatterbox", variant="chatterbox", s3gen_graphs=True, s3gen_compile=True,
        )
    default = _make_model().config
    assert default.s3gen_graphs is True and default.s3gen_estimator_dtype == "float16"
    assert default.t3_prefill_graphs is True and default.s3gen_frame_bucket == 64
    # asking for the older compile path turns the graphs off instead of erroring
    compiled = ChatterboxModel(model_path_hf="ResembleAI/chatterbox", variant="chatterbox", s3gen_compile=True)
    assert compiled.config.s3gen_compile is True and compiled.config.s3gen_graphs is False
    plain = ChatterboxModel(model_path_hf="ResembleAI/chatterbox", variant="chatterbox", s3gen_graphs=False)
    assert plain.config.s3gen_graphs is False and plain.config.s3gen_frame_bucket == 64


def test_graph_warmup_covers_the_built_in_voice_chunk_shapes():
    """One bucketed solve length per chunk size of the ramp: prompt frames plus
    2 x (left context + chunk + look-ahead), rounded up to the frame bucket."""
    model = _make_model()
    model.config.s3gen_frame_bucket = 64
    # 314 prompt frames; chunks 15 / 50 / 100 / 200 with 25 context and 3 look-ahead tokens
    assert ChatterboxModel._graph_warmup_frames(model, 314) == [448, 512, 576, 832]
    model.config.stream_chunk_tokens = 0  # whole-utterance mode: every utterance length is its own shape
    assert ChatterboxModel._graph_warmup_frames(model, 314) == []


# ---------------------------------------------------------------------------
# SolveGraphs: shape keys, row padding, reuse and eviction (no CUDA: a stand-in
# graph re-runs the solve on the static buffers when replayed)
# ---------------------------------------------------------------------------


class _FakeGraph:
    """Stands in for a captured CUDA graph: a replay recomputes the function on
    the static inputs into the static outputs (a tensor or a tuple of them)."""

    def __init__(self, run, output):
        self.run, self.output = run, output

    def replay(self):
        fresh = self.run()
        if isinstance(self.output, tuple):
            for static, value in zip(self.output, fresh, strict=True):
                static.copy_(value)
        else:
            self.output.copy_(fresh)


def _fake_solve(mu, mask, spks, cond, noise, n_timesteps):
    return (2 * mu + noise + spks[:, :, None] + cond) * mask * n_timesteps


def _solve_graphs_on_cpu(solve=_fake_solve, **kwargs) -> SolveGraphs:
    graphs = SolveGraphs(solve, **kwargs)
    graphs._capturable = lambda mu: True

    def record(run, device):
        del device
        out = run()
        return _FakeGraph(run, out), out

    graphs._record = record
    return graphs


def _solve_inputs(batch: int, frames: int, seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        "mu": torch.randn(batch, 3, frames, generator=g), "mask": torch.ones(batch, 1, frames),
        "spks": torch.randn(batch, 3, generator=g), "cond": torch.randn(batch, 3, frames, generator=g),
        "noise": torch.randn(batch, 3, frames, generator=g),
    }


def test_solve_graphs_pad_rows_reuse_shapes_and_match_eager():
    seen = []

    def solve(mu, mask, spks, cond, noise, n_timesteps):
        seen.append(mu.shape[0])
        return _fake_solve(mu, mask, spks, cond, noise, n_timesteps)

    graphs = _solve_graphs_on_cpu(solve, rows=(1, 2, 4), max_graphs=8)
    a = _solve_inputs(3, 16, 1)
    assert torch.equal(graphs(**a, n_timesteps=2), _fake_solve(**a, n_timesteps=2))
    assert graphs.keys() == [(4, 16, 2)] and graphs.captures == 1 and seen[-1] == 4  # 3 rows padded to 4
    b = _solve_inputs(4, 16, 2)
    assert torch.equal(graphs(**b, n_timesteps=2), _fake_solve(**b, n_timesteps=2))
    assert graphs.captures == 1 and graphs.replays == 2  # same shape, replayed
    c = _solve_inputs(5, 16, 3)  # more rows than captured: eager
    assert torch.equal(graphs(**c, n_timesteps=2), _fake_solve(**c, n_timesteps=2))
    assert graphs.captures == 1 and graphs.replays == 2
    graphs(**_solve_inputs(1, 32, 4), n_timesteps=2)
    graphs(**_solve_inputs(1, 16, 5), n_timesteps=3)
    assert graphs.captures == 3 and set(graphs.keys()) == {(4, 16, 2), (1, 32, 2), (1, 16, 3)}


def test_solve_graphs_fall_back_to_eager_when_a_capture_fails(caplog):
    graphs = _solve_graphs_on_cpu(rows=(1,))

    def failing(run, device):
        raise RuntimeError("operation not permitted when stream is capturing")

    graphs._record = failing
    a = _solve_inputs(1, 8, 0)
    with caplog.at_level("WARNING"):
        assert torch.equal(graphs(**a, n_timesteps=2), _fake_solve(**a, n_timesteps=2))
    assert graphs.disabled and graphs.captures == 0 and "eagerly" in caplog.text
    assert graphs.warmup([8, 16], n_timesteps=2, example=_solve_inputs(1, 16, 0)) == 0
    assert torch.equal(graphs(**a, n_timesteps=2), _fake_solve(**a, n_timesteps=2))  # still served


def test_solve_graphs_run_without_autograd():
    """Warm-up and replay are inference: with autograd on, the warm-up solves
    kept every activation of the 10-step estimator chain alive and ran the
    GPU out of memory at start-up (74 GB for two rows on an H100)."""
    grad_states = []

    def solve(mu, mask, spks, cond, noise, n_timesteps):
        grad_states.append(torch.is_grad_enabled())
        return _fake_solve(mu, mask, spks, cond, noise, n_timesteps)

    graphs = _solve_graphs_on_cpu(solve, rows=(1, 2))
    with torch.enable_grad():
        graphs.warmup([8], n_timesteps=1, example=_solve_inputs(1, 8, 0))
        out = graphs(**_solve_inputs(2, 8, 1), n_timesteps=1)
    assert grad_states and not any(grad_states)
    assert not out.requires_grad


def test_solve_graphs_drop_the_least_recently_used_shape():
    graphs = _solve_graphs_on_cpu(rows=(1,), max_graphs=2)
    for frames in (8, 16):
        graphs(**_solve_inputs(1, frames, 0), n_timesteps=1)
    graphs(**_solve_inputs(1, 8, 0), n_timesteps=1)  # 8 is recent again, 16 is the oldest
    graphs(**_solve_inputs(1, 24, 0), n_timesteps=1)
    assert graphs.keys() == [(1, 8, 1), (1, 24, 1)]


def test_solve_graphs_warmup_captures_the_grid_once():
    graphs = _solve_graphs_on_cpu(rows=(1, 2))
    example = _solve_inputs(1, 64, 0)
    assert graphs.warmup([32, 64], n_timesteps=2, example=example) == 4
    assert set(graphs.keys()) == {(1, 32, 2), (2, 32, 2), (1, 64, 2), (2, 64, 2)}
    assert graphs.warmup([32], n_timesteps=2, example=example) == 0
    out = graphs(**_solve_inputs(2, 32, 1), n_timesteps=2)
    assert out.shape == (2, 3, 32) and graphs.captures == 4


def _graphs_on_cpu(graphs):
    graphs._capturable = lambda tensors: True

    def record(run, device):
        del device
        out = run()
        return _FakeGraph(run, out), out

    graphs._record = record
    return graphs


def test_encoder_graphs_pad_rows_and_tokens_to_the_bucket_and_trim():
    seen = []

    def encoder(tokens, lens):
        seen.append((tuple(tokens.shape), lens.tolist()))
        # mu [B, 3, 2T] from the tokens, mask [B, 1, 2T] from the lengths
        mu = tokens.float().repeat_interleave(2, dim=1)[:, None, :].expand(-1, 3, -1) * (lens[:, None, None] > 0)
        mask = (torch.arange(2 * tokens.shape[1])[None, None, :] < 2 * lens[:, None, None])
        return mu, mask

    graphs = _graphs_on_cpu(EncoderGraphs(encoder, rows=(1, 2, 4), token_bucket=8))
    tokens = torch.arange(1, 3 * 11 + 1).view(3, 11)
    lens = torch.tensor([11, 7, 5])
    mu, mask = graphs(tokens, lens)
    assert seen[-1] == ((4, 16), [11, 7, 5, 0])  # 3 rows -> 4, 11 tokens -> 16
    assert mu.shape == (3, 3, 32) and mask.shape == (3, 1, 32)  # padding rows cut, frames stay bucketed
    assert mask[0, 0].sum() == 22 and mask[2, 0].sum() == 10
    assert torch.equal(mu[1, 0, :14], tokens[1, :7].float().repeat_interleave(2))
    graphs(tokens[:2, :5], lens[:2])
    assert graphs.captures == 2 and set(graphs.keys()) == {
        ((("tokens", (4, 16)), ("lens", (4,))), ()), ((("tokens", (2, 8)), ("lens", (2,))), ()),
    }
    with pytest.raises(ValueError):
        EncoderGraphs(encoder, token_bucket=0)


def test_vocoder_graphs_key_on_length_and_cache_presence():
    calls = []

    def spectrum(mel, phase, harmonic, cache):
        calls.append(cache is not None)
        magnitude = mel.sum(dim=1, keepdim=True).repeat_interleave(4, dim=-1) + phase.sum()
        return magnitude, torch.sin(magnitude), harmonic[:, :1]

    graphs = _graphs_on_cpu(VocoderGraphs(spectrum))  # captures a length on its second use
    mel = torch.randn(1, 3, 10)
    phase, harmonic = torch.rand(1, 9, 1), torch.randn(1, 9, 40)
    magnitude, out_phase, source = graphs(mel, phase, harmonic, None)
    assert magnitude.shape == (1, 1, 40) and source.shape == (1, 1, 40) and calls[-1] is False
    assert graphs.captures == 0  # first sight of this length: eager
    graphs(mel, phase, harmonic, torch.zeros(1, 1, 0))  # an empty cache counts as none: same shape, captured now
    assert graphs.captures == 1 and graphs.replays == 1
    graphs(mel, phase, harmonic, torch.zeros(1, 1, 8))
    assert graphs.captures == 1 and calls[-1] is True  # a cache changes the shape: eager on first sight
    graphs(mel, phase, harmonic, torch.zeros(1, 1, 8))
    assert graphs.captures == 2 and graphs.replays == 2
    expected, _, _ = spectrum(mel, phase, harmonic, None)
    assert torch.equal(magnitude, expected)


def test_shape_graphs_capture_after_a_shape_recurs():
    """With ``capture_after=2`` a shape runs eagerly the first time and is
    captured on its second use; one-off shapes never cost a capture."""
    calls = []

    def solve(mu, mask, spks, cond, noise, n_timesteps):
        calls.append(tuple(mu.shape))
        return _fake_solve(mu, mask, spks, cond, noise, n_timesteps)

    graphs = _solve_graphs_on_cpu(solve, rows=(1,))
    graphs.capture_after = 2
    a = _solve_inputs(1, 8, 0)
    assert torch.equal(graphs(**a, n_timesteps=1), _fake_solve(**a, n_timesteps=1))
    assert graphs.captures == 0 and graphs.replays == 0  # first sight: eager
    graphs(**a, n_timesteps=1)
    assert graphs.captures == 1 and graphs.replays == 1  # second sight: captured and replayed
    graphs(**_solve_inputs(1, 24, 0), n_timesteps=1)
    assert graphs.captures == 1  # a one-off length stays eager
    vocoder = VocoderGraphs(lambda *a: (a[0], a[0], a[0]))
    assert vocoder.capture_after == 2 and SolveGraphs(_fake_solve).capture_after == 1


def test_graph_stages_knob_selects_the_stages():
    from mstar.model.chatterbox.components.s3gen import S3Gen

    s3gen = object.__new__(S3Gen)
    s3gen.solve = lambda *a: a[0]
    s3gen.flow_encoder = lambda tokens, lens: (tokens, lens)
    s3gen.vocoder = SimpleNamespace(spectrum=lambda *a: (a[0], a[0], a[0]))
    S3Gen.enable_graphs(s3gen, rows=(1, 2), stages=("solve", "vocoder"), token_bucket=16)
    assert s3gen.solver is not None and s3gen.encoder_graphs is None and s3gen.vocoder_graphs is not None
    S3Gen.enable_graphs(s3gen, stages=("encoder",))
    assert s3gen.solver is None and s3gen.encoder_graphs.token_bucket == 32 and s3gen.vocoder_graphs is None
    model = ChatterboxModel(
        model_path_hf="ResembleAI/chatterbox", variant="chatterbox", s3gen_graphs=True,
        s3gen_graph_stages="solve, vocoder",
    )
    assert model._graph_stages == ("solve", "vocoder")
    with pytest.raises(ValueError, match="unknown s3gen_graph_stages"):
        ChatterboxModel(model_path_hf="ResembleAI/chatterbox", variant="chatterbox", s3gen_graph_stages="solve,hift")
    assert _make_model().config.s3gen_graph_stages == "solve,encoder,vocoder"


def test_s3gen_solves_go_through_the_solver_when_enabled():
    """``S3Gen.enable_graphs`` routes both the single and the batched path
    through the solver; without it the decoder is called directly."""
    from mstar.model.chatterbox.components.s3gen import S3Gen

    s3gen = object.__new__(S3Gen)
    s3gen.config = SimpleNamespace(meanflow=False)
    calls = []
    s3gen.decoder = SimpleNamespace(
        solve=lambda *a: calls.append(("decoder", a[-1])) or a[0],
        solve_meanflow=lambda *a: calls.append(("meanflow", a[-1])) or a[0],
    )
    s3gen.solver = None
    mu = torch.zeros(1, 2, 4)
    S3Gen._run_solve(s3gen, mu, mu, mu, mu, mu, 3)
    assert calls == [("decoder", 3)]
    s3gen.solver = lambda *a: calls.append(("graphs", a[-1])) or a[0]
    S3Gen._run_solve(s3gen, mu, mu, mu, mu, mu, 5)
    assert calls[-1] == ("graphs", 5)


# ---------------------------------------------------------------------------
# Multilingual variant: config, registry and the pure-Python text preprocessing
# ---------------------------------------------------------------------------


def test_multilingual_variant_config_and_registry():
    cfg = ChatterboxConfig.from_variant("chatterbox_multilingual")
    assert cfg.is_multilingual and not cfg.is_turbo
    assert cfg.t3.text_vocab_size == 2454 and cfg.t3.cond_len == 34  # the English T3 with a wider text table
    assert cfg.t3_weights == "t3_mtl23ls_v2.safetensors"
    assert cfg.text_tokenizer_file == "grapheme_mtl_merged_expanded_v1.json"
    assert cfg.cangjie_file == "Cangjie5_TC.json" and cfg.default_language == "en"
    assert cfg.s3gen_weights == ChatterboxConfig.chatterbox().s3gen_weights
    assert HF_MODELS["chatterbox_multilingual"] == {"model_path_hf": "ResembleAI/chatterbox", "variant": "multilingual"}
    assert get_model_class("chatterbox_multilingual") is ChatterboxModel
    yaml_cfg = yaml.safe_load((CONFIGS / "chatterbox_multilingual.yaml").read_text())
    assert yaml_cfg["model"] == "chatterbox_multilingual"


def test_registry_kwargs_build_the_multilingual_model():
    """The servers construct models from ``model_init_kwargs``; the variant has to arrive."""
    assert ChatterboxModel(**model_init_kwargs("chatterbox_multilingual")).config.is_multilingual


def test_language_id_reaches_the_multilingual_tokenizer_only():
    model = _make_model()
    model.config = ChatterboxConfig.multilingual()
    seen = []

    class _MtlStub:
        def __call__(self, text, language_id=None):
            seen.append(language_id)
            return torch.tensor([255, 5, 0])

    model.tokenizer = _MtlStub()
    ChatterboxModel._tokenize(model, "Hallo", "de")
    ChatterboxModel._tokenize(model, "Hello", None)  # falls back to the deployment default
    assert seen == ["de", "en"]
    english = _make_model()
    assert ChatterboxModel._tokenize(english, "Hello", "de").tolist() == english.tokenizer("Hello").tolist()
    # undeclared there, so the server reports it as ignored
    assert "language_id" not in english.request_kwargs()


def test_multilingual_text_preprocessing_steps(tmp_path):
    from mstar.model.chatterbox.components.text import CangjieConverter, decompose_hangul

    # Hangul syllables become jamo; other characters pass through
    assert decompose_hangul("한글 abc") == "\u1112\u1161\u11ab\u1100\u1173\u11af abc"
    # Cangjie: code letters as tokens, a terminator per character, an index for a shared code
    table = tmp_path / "cj.json"
    table.write_text(json.dumps(["你\tonf", "好\tvnd", "妳\tvnf", "奶\tvnd"]), encoding="utf-8")
    cj = CangjieConverter(table)
    cj.segmenter = None  # spacy_pkuseg, when installed, splits words first; check the spelling alone
    assert cj.encode_glyph("你") == "onf" and cj.encode_glyph("奶") == "vnd1" and cj.encode_glyph("a") is None
    assert cj("你好!") == "[cj_o][cj_n][cj_f][cj_.][cj_v][cj_n][cj_d][cj_.]!"
    # the multilingual punctuation table accepts CJK sentence enders
    from mstar.model.chatterbox.components.text import punc_norm

    assert punc_norm("今天天气很好。", multilingual=True) == "今天天气很好。"
    assert punc_norm("今天天气很好。") == "今天天气很好。."


def test_s3gen_batch_size_knob_and_graph_rows():
    """``s3gen_max_batch_size`` sizes the padded solve and the captured row counts."""
    from mstar.model.chatterbox.chatterbox_model import _graph_rows

    assert _graph_rows(8) == (1, 2, 4, 8)
    assert _graph_rows(16) == (1, 2, 4, 8, 16)
    assert _graph_rows(12) == (1, 2, 4, 8, 12)
    assert _graph_rows(1) == (1,)
    model = ChatterboxModel(model_path_hf="ResembleAI/chatterbox", variant="chatterbox", s3gen_max_batch_size=16)
    assert model.config.s3gen_max_batch_size == 16
    with pytest.raises(ValueError, match="at least 1"):
        ChatterboxModel(model_path_hf="ResembleAI/chatterbox", variant="chatterbox", s3gen_max_batch_size=0)
    config = ChatterboxConfig.chatterbox()
    config.s3gen_max_batch_size = 16
    sub = S3GenSubmodule(
        _FakeS3Gen(), s3_tokenizer=None, config=config, builtin_voice=SimpleNamespace(num_prompt_tokens=4),
    )
    _bind_stream(sub)
    assert sub.max_batch_size("s3gen_chunk") == 16
    one = [_prepare(sub, {SPEECH_TOKENS: [torch.tensor([1, 2])]}, rid="a")]
    assert sub.can_batch(None, one * 16) and not sub.can_batch(None, one * 17) and not sub.can_batch(None, one)


def test_s3gen_node_advertises_its_batch_size_to_the_scheduler():
    """The micro-scheduler only groups requests up to ``max_batch_size``; the
    base default is one, which would silently disable the batched flow solve."""
    sub, _ = _s3_submodule()
    assert sub.max_batch_size("s3gen_chunk") == sub.MAX_BATCH_SIZE == 8
    assert sub.max_batch_size("s3gen_chunk_voice") == 8


def _new_tokens_per_chunk(policy, tokens: int) -> list[int]:
    """The new tokens each chunk of a ``tokens``-long stream carries, T3 putting one token at a time."""
    buffer = StreamBuffer(request_id=0, edge_name=SPEECH_TOKENS, from_partition="T3", policy=policy)
    sizes = []
    for i in range(tokens):
        buffer.pre_read_register(str(i))
        buffer.put(str(i), torch.tensor([i]))
        while buffer.has_chunk_ready():
            chunk = buffer.pop_chunk()
            sizes.append(chunk.num_items - chunk.context_items)
    return sizes


def test_chunk_policy_growth_knobs_reach_the_ramp():
    model = ChatterboxModel(
        model_path_hf="ResembleAI/chatterbox", variant="chatterbox", stream_first_chunk_tokens=15,
        stream_chunk_tokens=25, stream_chunk_growth=2.0, stream_max_chunk_tokens=100,
    )
    assert _new_tokens_per_chunk(model._chunk_policy(), 290) == [15, 25, 50, 100, 100]
    # the shipped default: 35, then 50, 100, 200, 200 ... with a 25-token context window
    default = _make_model()
    assert default.config.stream_context_tokens == 25
    assert _new_tokens_per_chunk(default._chunk_policy(), 585) == [35, 50, 100, 200, 200]


def test_a_chunk_growth_below_one_is_refused():
    model = _make_model()
    model.config.stream_chunk_growth = 0.5
    with pytest.raises(ValueError, match=r"growth must be >= 1, got 0\.5"):
        model._chunk_policy()


def test_s3gen_keeps_the_reference_for_chunks_without_the_clip():
    """The clip rides with the first chunk only; later chunks arrive with
    signal-only voice edges and must reuse the conditioned reference, which
    the stream's Value holds, rather than fall back to the built-in voice."""
    sub, fake = _s3_submodule()
    clip = ReferenceConditioning(
        prompt_tokens=torch.tensor([[7, 8, 9]]), prompt_feat=torch.randn(1, 6, 80), embedding=torch.randn(1, 192),
    )
    sub.condition = lambda wav: clip  # noqa: E731
    voice = {REF_AUDIO: [torch.randn(2400)], VOICE_KEY: [torch.tensor([12345])]}

    a, _ = _run(sub, torch.tensor([1, 2, 3]), is_final=False, edges=voice)
    b, _ = _run(sub, torch.arange(1, 7), is_final=True, edges={REF_AUDIO: [], VOICE_KEY: []})
    assert a.kwargs["ref"] is clip and b.kwargs["ref"] is None
    used = fake.calls[-2][4]
    assert all(torch.equal(getattr(used, name), getattr(clip, name))
               for name in ("prompt_tokens", "prompt_feat", "embedding"))
    # another request without any clip still gets the built-in voice
    c = _prepare(sub, {SPEECH_TOKENS: [torch.tensor([7])]}, rid="other")
    assert c.kwargs["ref"] is sub.builtin_voice



# ── generation-input contract ───────────────────────────────────────────────

@pytest.mark.parametrize("variant", ["chatterbox", "multilingual", "turbo"])
def test_request_kwargs_cover_every_knob_read(variant):
    model = _make_model(variant)
    keys = model.request_kwargs()
    knobs = set(model.resolve_generation_kwargs({})) - {"max_new_tokens"}
    assert knobs | {"max_output_tokens", "seed", "voice"} <= keys
    # folded into max_output_tokens at the API; never read here
    assert not keys & {"max_new_tokens", "max_tokens", "do_sample", "speed", "ref_audio"}
    assert ("language_id" in keys) == (variant == "multilingual")


def test_max_output_tokens_limit_is_the_deployment_cap():
    model = _make_model()
    model.config.max_new_tokens_limit = 500
    assert model.get_max_output_tokens(max_output_tokens=500) == 500
    with pytest.raises(ValueError, match="limit of 500"):
        model.get_max_output_tokens(max_output_tokens=501)
    # the alias is folded at the API; the model reads max_output_tokens only
    assert model.get_max_output_tokens(max_new_tokens=7) == 500


def test_do_sample_is_not_a_greedy_switch():
    model = _make_model()
    assert model.resolve_generation_kwargs({"do_sample": False})["temperature"] == 0.8
    assert model.resolve_generation_kwargs({"temperature": 0})["temperature"] == 0.0


def test_null_is_the_default():
    model = _make_model()
    assert model.resolve_generation_kwargs({"temperature": None, "seed": None}) == (
        model.resolve_generation_kwargs({})
    )


@pytest.mark.parametrize("voice", ["", "   ", 3, True])
def test_bad_voice_is_a_client_error(voice):
    with pytest.raises(ValueError, match="voice must be a non-empty name"):
        _make_model().process_prompt("hello", ["text"], ["audio"], voice=voice)


def test_penalize_prompt_reaches_the_sampler():
    model = _make_model()
    cfg = model.get_request_resource_configs([], [], {})[T3_SAMPLER]
    assert isinstance(cfg, SampleSettings) and cfg.penalize_prompt is True
    cfg = model.get_request_resource_configs([], [], {"penalize_prompt": False})[T3_SAMPLER]
    assert cfg.penalize_prompt is False


def test_turbo_defaults_pass_and_absent_keys_take_them():
    turbo = _make_model("turbo")
    knobs = turbo.resolve_generation_kwargs({})
    assert (knobs["cfg_weight"], knobs["exaggeration"], knobs["min_p"]) == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="Chatterbox-Turbo has no min_p; send 0.0"):
        turbo.resolve_generation_kwargs({"min_p": 0.05})


def test_language_id_only_reaches_the_multilingual_tokenizer():
    seen = []
    model = _make_model()
    model.tokenizer = lambda text, **kwargs: seen.append(kwargs) or torch.arange(1, 6)
    model.process_prompt("hello", ["text"], ["audio"], language_id="fr")
    assert seen == [{}]
