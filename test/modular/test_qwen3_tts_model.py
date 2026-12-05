import copy
import importlib.util
import json
import logging
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from mstar.engine.engine import ExecutingBatch
from mstar.engine.resources import StepContext, apply_yaml_overrides
from mstar.engine.resources.attn.config import AttentionSpec
from mstar.engine.resources.attn.workspace import Workspace
from mstar.engine.resources.attn.wrappers import (
    FlashInferDecodeWrapper,
    FlashInferPrefillWrapper,
)
from mstar.engine.resources.kv.config import KVSpec
from mstar.engine.resources.position.config import PositionConfig
from mstar.engine.resources.sampler.config import SamplerSpec
from mstar.engine.state import Entry, TensorType
from mstar.engine.state.adapters import StateSetup, _resolve, build_handle, node_resources, sampling_configs
from mstar.engine.state.host_fields import HostFields
from mstar.model.audio_watermark import AudioWatermarkConfig
from mstar.model.base import ClientChunk
from mstar.model.components.code_predictor_kernels import ResidualCodePredictor
from mstar.model.qwen3_tts import qwen3_tts_model
from mstar.model.qwen3_tts.components.talker import Qwen3TTSTalkerModel
from mstar.model.qwen3_tts.config import (
    CODE_PRED_SAMPLER,
    CODEC_STATE,
    LANGUAGE_ID_KEY,
    LENGTH_BUDGET_KEY,
    PROMPT_LAYOUT_KEY,
    REF_CLIP_KEY,
    REF_SAMPLES_KEY,
    SPEAKER_ID_KEY,
    TALKER_ATTN,
    TALKER_MIXED,
    TALKER_SAMPLER,
    TALKER_TEXT,
    WATERMARK_STATE,
    Qwen3TTSCodecConfig,
    Qwen3TTSCodePredictorConfig,
    Qwen3TTSModelConfig,
    Qwen3TTSTalkerConfig,
)
from mstar.model.qwen3_tts.qwen3_tts_model import Qwen3TTSModel, clip_digest
from mstar.model.qwen3_tts.submodules import CodecSubmodule, TalkerSubmodule, text_stream_start
from mstar.model.registry import HF_MODELS, get_model_class
from mstar.model.submodule_base import (
    ARNodeInputs,
    BatchedModelOutput,
    BatchedStopCheck,
    HostRows,
    InputMetadata,
    ModelInputsFromEngine,
    NodeSubmodule,
    StopCheck,
    engine_step,
)
from mstar.streaming.chunk_policy import ScheduledLeftContextChunkPolicy
from mstar.streaming.stream_buffer import StreamBuffer, StreamChunkInfo
from mstar.validation.client_streams import check_client_streams

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "qwen3tts.yaml"


ASSISTANT_PREFIX = [151644, 77091, 198]
ASSISTANT_SUFFIX = [151645, 198, 151644, 77091, 198]
USER_PREFIX = [151644, 872, 198]
USER_SUFFIX = [151645, 198]


class _TokenizerStub:
    """Tokenizes the reference templates (fixed ChatML wrappers) and live text
    appends (bare), one id per word."""

    def __init__(self):
        self.texts = []

    @property
    def last_text(self):
        return self.texts[-1] if self.texts else None

    def __call__(self, text, **kwargs):
        self.texts.append(text)
        assert kwargs == {"return_tensors": "pt", "padding": True}
        if text.endswith("<|im_end|>\n<|im_start|>assistant\n"):
            # the assistant turn to synthesize
            body = text[len("<|im_start|>assistant\n"):-len("<|im_end|>\n<|im_start|>assistant\n")]
            prefix, suffix = ASSISTANT_PREFIX, ASSISTANT_SUFFIX
        elif text.startswith("<|im_start|>assistant\n"):
            # the reference transcript turn (voice clone)
            body = text[len("<|im_start|>assistant\n"):-len("<|im_end|>\n")]
            prefix, suffix = ASSISTANT_PREFIX, USER_SUFFIX
        elif text.startswith("<|im_start|>user\n"):
            body = text[len("<|im_start|>user\n"):-len("<|im_end|>\n")]
            prefix, suffix = USER_PREFIX, USER_SUFFIX
        else:
            body, prefix, suffix = text, [], []
        words = [1000 + i for i, _ in enumerate(body.split())]
        return {"input_ids": torch.tensor([prefix + words + suffix])}


def _make_model() -> Qwen3TTSModel:
    model = object.__new__(Qwen3TTSModel)
    model.config = Qwen3TTSModelConfig()
    model.tokenizer = _TokenizerStub()
    model._submodule_cache = {}
    model.codec_dtype = torch.float32
    return model



def _step_context(graph_walk: str, request_ids: list[str]) -> StepContext:
    """Minimal eager StepContext; ExecutingBatch reads its graph_walk off this."""
    return StepContext(
        request_ids=tuple(request_ids),
        graph_walk=graph_walk,
        slot=None,
        capture=False,
        plan_results={},
    )

def test_qwen3_tts_config_reads_checkpoint_json(tmp_path):
    (tmp_path / "speech_tokenizer").mkdir()
    (tmp_path / "config.json").write_text(json.dumps({
        "tts_model_type": "custom_voice",
        "talker_config": {
            "num_hidden_layers": 30,
            "num_code_groups": 16,
            "spk_id": {"test_voice": 42},
            "code_predictor_config": {"num_hidden_layers": 6},
        },
    }))
    (tmp_path / "generation_config.json").write_text(json.dumps({
        "temperature": 0.7,
        "max_new_tokens": 123,
    }))
    (tmp_path / "speech_tokenizer" / "config.json").write_text(json.dumps({
        "output_sample_rate": 22050,
        "decoder_config": {"num_quantizers": 16, "codebook_size": 1024},
    }))

    config = Qwen3TTSModelConfig.from_pretrained(tmp_path)

    assert config.talker.num_hidden_layers == 30
    assert config.talker.code_predictor.num_hidden_layers == 6
    assert config.talker.spk_id == {"test_voice": 42}
    assert config.generation.temperature == 0.7
    assert config.generation.min_new_tokens == 2
    assert config.generation.max_new_tokens == 123
    assert config.codec.output_sample_rate == 22050
    assert config.codec.codebook_size == 1024


def test_qwen3_tts_model_loads_tokenizer_with_correct_regex(
    tmp_path, monkeypatch
):
    (tmp_path / "speech_tokenizer").mkdir()
    (tmp_path / "config.json").write_text(json.dumps({
        "tts_model_type": "custom_voice",
        "talker_config": {},
    }))
    (tmp_path / "generation_config.json").write_text("{}")
    (tmp_path / "speech_tokenizer" / "config.json").write_text("{}")
    captured = {}

    def from_pretrained(path, **kwargs):
        captured["path"] = path
        captured.update(kwargs)
        return _TokenizerStub()

    monkeypatch.setattr(
        "mstar.model.qwen3_tts.qwen3_tts_model.AutoTokenizer.from_pretrained",
        from_pretrained,
    )
    Qwen3TTSModel(model_path_hf=str(tmp_path))

    assert captured["path"] == str(tmp_path)
    assert captured["fix_mistral_regex"] is True


@pytest.mark.parametrize("config, side", [
    ("qwen3tts_1p7b.yaml", ()),
    ("qwen3tts_1p7b_split.yaml", ()),
])
def test_the_codec_walk_runs_beside_the_talker_where_the_config_asks(config, side):
    from mstar.distributed.communication import WorkerParallelGroups
    from mstar.worker.engine_manager import _side_lane_keys, side_stream_nodes

    model = _make_model()
    groups = yaml.safe_load((CONFIG_PATH.parent / config).read_text(encoding="utf-8"))["node_groups"]
    assert CodecSubmodule.side_stream_walks == {"codec_chunk"}
    codec = CodecSubmodule.__new__(CodecSubmodule)
    for ranks in ({0}, {1}):
        nodes = [n for g in groups if set(g["ranks"]) & ranks for n in g["node_names"]]
        if "Codec" not in nodes:
            continue
        keys = _side_lane_keys(
            {n: codec if n == "Codec" else object() for n in nodes}, node_resources(model), model,
            nodes, side_stream_nodes(groups), WorkerParallelGroups(num_workers=1, global_rank=0), True,
        )
        assert keys == side


def test_the_side_lane_refuses_the_codec_for_its_state_pool():
    """The codec's windows read and write ``codec_state``, which the side lane
    can't admit or plan ahead, so asking for it fails at startup."""
    from mstar.distributed.communication import WorkerParallelGroups
    from mstar.worker.engine_manager import _side_lane_keys, side_stream_nodes

    model = _make_model()
    groups = yaml.safe_load((CONFIG_PATH.parent / "qwen3tts_1p7b.yaml").read_text(encoding="utf-8"))["node_groups"]
    for group in groups:
        if "Codec" in group["node_names"]:
            group["side_stream"] = True
    nodes = [n for g in groups for n in g["node_names"]]
    with pytest.raises(ValueError, match="codec_state"):
        _side_lane_keys(
            {n: CodecSubmodule.__new__(CodecSubmodule) if n == "Codec" else object() for n in nodes},
            node_resources(model), model, nodes, side_stream_nodes(groups),
            WorkerParallelGroups(num_workers=1, global_rank=0), True,
        )


def test_qwen3_tts_declares_talker_and_codec_graphs():
    model = _make_model()

    assert set(model.get_graph_walk_graphs()) == {
        "talker_prefill",
        "talker_decode",
        "codec_chunk",
    }
    assert [part.name for part in model.get_partitions()] == ["Talker", "Codec"]
    topology = model.get_partition_topology()
    assert topology.partitions == ["Talker", "Codec"]
    assert [c.edge_name for c in topology.connections] == ["text_in", "codec_tokens"]
    assert check_client_streams(model, {}) == []


def test_qwen3_tts_registry_engines_cache_and_yaml_are_consistent():
    model = _make_model()

    assert get_model_class("qwen3_tts") is Qwen3TTSModel
    assert HF_MODELS["qwen3_tts"] == {
        "model_path_hf": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
    }
    specs = node_resources(model)
    kv_specs = [spec for spec in specs if isinstance(spec, KVSpec)]
    assert len(kv_specs) == 1
    kv_spec = kv_specs[0]
    assert kv_spec.nodes == {"Talker"}
    kv = kv_spec.config
    assert kv.num_layers == model.config.talker.num_hidden_layers
    assert kv.num_kv_heads == model.config.talker.num_key_value_heads
    assert kv.num_qo_heads == model.config.talker.num_attention_heads
    assert kv.head_dim == model.config.talker.head_dim
    serving_config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    assert serving_config["resources"][TALKER_ATTN]["flashinfer_backend"] == "fa2"

    # the model default is "auto"; the deployment pins FA2 because the image
    # cannot build the FA3 JIT kernels, so the override has to reach attention
    attn = next(spec for spec in specs if isinstance(spec, AttentionSpec))
    assert attn.config.flashinfer_backend == "auto"
    apply_yaml_overrides(specs, serving_config)
    assert attn.config.flashinfer_backend == "fa2"
    assert attn.config.decode_tensor_cores is False  # two query heads per KV head: the CUDA-core decode kernel

    worker_graphs = model.get_worker_graphs(str(CONFIG_PATH))
    by_walk = {
        next(iter(worker_graph.graph_walks)): worker_graph
        for worker_graph in worker_graphs
    }
    assert set(by_walk) == {
        "talker_prefill",
        "talker_decode",
        "codec_chunk",
    }
    assert all(worker_graph.ranks == [0] for worker_graph in worker_graphs)
    assert by_walk["codec_chunk"].consumes_stream is True


QWEN3_TTS_VARIANTS = {
    "qwen3_tts_1p7b": ("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "qwen3tts_1p7b.yaml"),
    "qwen3_tts_voicedesign": ("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", "qwen3tts_voicedesign.yaml"),
    "qwen3_tts_base": ("Qwen/Qwen3-TTS-12Hz-1.7B-Base", "qwen3tts_base.yaml"),
}


def test_qwen3_tts_1p7b_variants_share_class_configs_and_adapter():
    from mstar.api_server.openai.adapters import Qwen3TTSAdapter, get_adapter
    from mstar.cli.main import DEFAULT_CONFIGS

    base_yaml = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    for key, (hf_id, yaml_name) in QWEN3_TTS_VARIANTS.items():
        assert get_model_class(key) is Qwen3TTSModel
        assert HF_MODELS[key] == {"model_path_hf": hf_id}
        assert DEFAULT_CONFIGS[key] == yaml_name
        deployment = yaml.safe_load(
            (CONFIG_PATH.parent / yaml_name).read_text(encoding="utf-8")
        )
        assert deployment["model"] == key
        # the same attention backend; pool sizes are per deployment
        assert deployment["resources"]["talker_attn"] == base_yaml["resources"]["talker_attn"]
        if key == "qwen3_tts_base":
            # The default keeps the 0.6B's layout, the RefEncoder beside the Talker; the split config
            # gives every node a worker of its own, all on one GPU under MPS, with the default's settings.
            ranks = {name: group["ranks"] for group in deployment["node_groups"] for name in group["node_names"]}
            base_ranks = {name: group["ranks"] for group in base_yaml["node_groups"] for name in group["node_names"]}
            assert ranks["Talker"] == base_ranks["Talker"] and ranks["Codec"] == base_ranks["Codec"]
            assert ranks["RefEncoder"] == ranks["Talker"]   # the clone prefill runs on the Talker's GPU
            assert not deployment.get("mps", False)
            split = yaml.safe_load((CONFIG_PATH.parent / "qwen3tts_base_split.yaml").read_text(encoding="utf-8"))
            devices = split.get("rank_devices", {})
            split_ranks = [rank for group in split["node_groups"] for rank in group["ranks"]]
            assert split["mps"] is True and {devices.get(rank, rank) for rank in split_ranks} == {0}
            assert len(set(split_ranks)) == 3
            shared = ("model", "max_seq_len", "model_kwargs", "resources", "knobs")
            assert {k: split.get(k) for k in shared} == {k: deployment.get(k) for k in shared}
        else:
            assert deployment["node_groups"] == base_yaml["node_groups"]
        assert isinstance(get_adapter(key), Qwen3TTSAdapter)
    assert isinstance(get_adapter("qwen3_tts"), Qwen3TTSAdapter)


def test_qwen3_tts_cli_and_benchmark_entries_are_registered():
    repo_root = str(Path(__file__).resolve().parents[2])
    sys.path.insert(0, repo_root)
    from benchmark.base import ModelType, Qwen3TTS, RequestType
    from mstar.cli.main import DEFAULT_CONFIGS, _next_steps

    assert DEFAULT_CONFIGS["qwen3_tts"] == "qwen3tts.yaml"
    benchmark_model = ModelType.QWEN3TTS.inst()
    assert isinstance(benchmark_model, Qwen3TTS)
    assert benchmark_model.get_hf_url() == (
        "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
    )
    assert benchmark_model.get_supported_modalities() == {RequestType.T2S}
    assert 'voice="Vivian"' in _next_steps("qwen3_tts", "0.0.0.0", 8000)
    sys.path.remove(repo_root)


def test_qwen3_tts_decoder_import_does_not_probe_sox():
    if importlib.util.find_spec("qwen_tts") is None:
        pytest.skip("qwen-tts optional dependency is not installed")
    script = """
import sys
import importlib.util
from mstar.model.qwen3_tts.qwen3_tts_model import _load_qwen3_tts_codec_classes
config_cls, decoder_cls, encoder_cls = _load_qwen3_tts_codec_classes()
print(config_cls.__name__, decoder_cls.__name__, encoder_cls.__name__)
print('sox_loaded=' + str('sox' in sys.modules))
print('public_qwen_tts_loaded=' + str(any(
    name == 'qwen_tts' or name.startswith('qwen_tts.') for name in sys.modules
)))
public_spec = importlib.util.find_spec('qwen_tts')
print('public_qwen_tts_origin=' + str(public_spec.origin))
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Qwen3TTSTokenizerV2DecoderConfig Qwen3TTSTokenizerV2Decoder Qwen3TTSTokenizerV2Encoder" in (
        result.stdout
    )
    assert "sox_loaded=False" in result.stdout
    assert "public_qwen_tts_loaded=False" in result.stdout
    assert "qwen_tts/__init__.py" in result.stdout
    assert "SoX could not be found" not in result.stderr


def test_flashinfer_wrappers_forward_explicit_kernel_backend(monkeypatch):
    captured = {}

    class _PrefillWrapper:
        def __init__(self, *args, **kwargs):
            captured["prefill"] = kwargs["backend"]

    class _DecodeWrapper:
        def __init__(self, *args, **kwargs):
            captured["decode"] = kwargs["backend"]

    monkeypatch.setitem(
        sys.modules,
        "flashinfer",
        SimpleNamespace(
            BatchPrefillWithPagedKVCacheWrapper=_PrefillWrapper,
            BatchDecodeWithPagedKVCacheWrapper=_DecodeWrapper,
        ),
    )
    common = {
        "workspace_buffer": Workspace(torch.empty(1), "test"),
        "num_qo_heads": 2,
        "num_kv_heads": 1,
        "head_dim": 8,
        "page_size": 16,
        "device": torch.device("cpu"),
        "backend": "fa2",
    }

    FlashInferPrefillWrapper(**common)
    FlashInferDecodeWrapper(**common)

    assert captured == {"prefill": "fa2", "decode": "fa2"}


def test_qwen3_tts_process_prompt_matches_official_template():
    model = _make_model()

    result = model.process_prompt(
        "你好",
        input_modalities=["text"],
        output_modalities=["audio"],
        voice="Vivian",
        language="Chinese",
    )

    assert model.tokenizer.last_text == (
        "<|im_start|>assistant\n你好<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    assert result.new_input_tensors["text_inputs"][0].tolist() == ASSISTANT_PREFIX + [1000] + ASSISTANT_SUFFIX
    assert result.new_input_tensors["text_in"] == []   # the prefill takes the whole text
    # CustomVoice default: whole text in the prefill (stream_text = 0); no
    # reference transcript or frames. Host values, for the prefill's step metadata.
    assert {key: value for key, value in result.metadata.items() if key != "state_layout"} == {
        PROMPT_LAYOUT_KEY: [0, 1, 0, 0, 0], SPEAKER_ID_KEY: 3065, LANGUAGE_ID_KEY: 2055,
    }


def test_qwen3_tts_process_prompt_drops_leading_whitespace():
    # the tokenizer merges "assistant\n" with a leading "\n" into one token, which changes the
    # ChatML prefix the text span is sized from (a 400); leading whitespace carries no speech
    model = _make_model()
    model.process_prompt("\n 你好", input_modalities=["text"], output_modalities=["audio"])
    assert model.tokenizer.last_text == "<|im_start|>assistant\n你好<|im_end|>\n<|im_start|>assistant\n"


def test_qwen3_tts_process_prompt_rejects_a_changed_chatml_wrapper(monkeypatch):
    model = _make_model()
    monkeypatch.setattr(
        "mstar.model.qwen3_tts.qwen3_tts_model.CHATML_ASSISTANT_SUFFIX_TOKEN_IDS", (151645, 198, 151644, 77091, 7)
    )
    with pytest.raises(ValueError, match="ChatML assistant suffix changed"):
        model.process_prompt("hello", input_modalities=["text"], output_modalities=["audio"])
    monkeypatch.setattr("mstar.model.qwen3_tts.qwen3_tts_model.CHATML_ASSISTANT_PREFIX_TOKEN_IDS", (1, 2, 3))
    with pytest.raises(ValueError, match="ChatML assistant prefix changed"):
        model.process_prompt("hello", input_modalities=["text"], output_modalities=["audio"])


def _variant_model(tts_model_type: str, tts_model_size: str = "1b7") -> Qwen3TTSModel:
    model = _make_model()
    talker = Qwen3TTSTalkerConfig(hidden_size=2048, intermediate_size=6144)
    if tts_model_type != "custom_voice":
        talker.spk_id = {}
        talker.spk_is_dialect = {}
    model.config = Qwen3TTSModelConfig(
        tts_model_type=tts_model_type, tts_model_size=tts_model_size, talker=talker
    )
    return model


def test_qwen3_tts_1p7b_custom_voice_prepends_instruction_turn():
    model = _variant_model("custom_voice")
    assert model.config.supports_instruct and not model.config.requires_instruct

    result = model.process_prompt(
        "hello big world",
        input_modalities=["text"],
        output_modalities=["audio"],
        voice="Ryan",
        instructions="speak slowly",
        non_streaming_mode=False,
    )

    instruct_ids = USER_PREFIX + [1000, 1001] + USER_SUFFIX
    assistant_ids = ASSISTANT_PREFIX + [1000, 1001, 1002] + ASSISTANT_SUFFIX
    assert model.tokenizer.texts[-1] == "<|im_start|>user\nspeak slowly<|im_end|>\n"
    assert result.new_input_tensors["text_inputs"][0].tolist() == instruct_ids + assistant_ids
    assert result.metadata[PROMPT_LAYOUT_KEY] == [len(instruct_ids), 3, 1, 0, 0]
    assert result.metadata[SPEAKER_ID_KEY] == 3061
    # streamed text: the prefill takes the first token, the decode the rest
    assert [t.tolist() for t in result.new_input_tensors["text_in"]] == [[1001], [1002]]


def test_qwen3_tts_voice_design_requires_instruct_and_has_no_speakers():
    model = _variant_model("voice_design")
    assert model.config.default_speaker is None
    assert model.config.requires_instruct

    result = model.process_prompt(
        "hello",
        input_modalities=["text"],
        output_modalities=["audio"],
        instruct="A deep, calm male voice",
    )
    assert result.metadata[SPEAKER_ID_KEY] == -1
    assert result.metadata[PROMPT_LAYOUT_KEY] == [3 + 5 + 2, 1, 0, 0, 0]

    with pytest.raises(ValueError, match="requires an 'instruct'"):
        model.process_prompt("hello", input_modalities=["text"], output_modalities=["audio"])
    with pytest.raises(ValueError, match="no built-in speakers"):
        model.process_prompt(
            "hello", input_modalities=["text"], output_modalities=["audio"],
            voice="vivian", instruct="x",
        )


def test_qwen3_tts_base_config_declares_speaker_encoder():
    model = _variant_model("base")
    assert model.config.supports_reference_audio
    assert model.config.speaker_encoder is not None
    assert model.config.speaker_encoder.enc_dim == 2048
    # Base feeds text one token per frame by default (reference default).
    assert model.config.default_non_streaming_mode is False


def test_qwen3_tts_base_process_prompt_builds_in_context_clone():
    model = _variant_model("base")
    clip = torch.zeros(24000 + 1)  # 1 s + 1 sample -> 13 codec frames at 1920 samples/frame
    result = model.process_prompt(
        "hello big world",
        input_modalities=["audio", "text"],
        output_modalities=["audio"],
        tensors={"audio_inputs": [clip]},
        ref_text="the reference says",
        language="English",
    )
    ref_ids = ASSISTANT_PREFIX + [1000, 1001, 1002] + USER_SUFFIX  # same <|im_end|>\n tail
    assistant_ids = ASSISTANT_PREFIX + [1000, 1001, 1002] + ASSISTANT_SUFFIX
    assert model.tokenizer.texts[-1] == "<|im_start|>assistant\nthe reference says<|im_end|>\n"
    # transcript + text + TTS EOS (7) fit beside codec BOS + 13 frames: nothing streams
    assert result.new_input_tensors["text_in"] == []
    assert result.new_input_tensors["text_inputs"][0].tolist() == assistant_ids + ref_ids
    assert {key: value for key, value in result.metadata.items() if key != "state_layout"} == {
        # [instruct_len, text_len, stream_text (Base default: streaming), ref_text_len, ref_frames]
        PROMPT_LAYOUT_KEY: [0, 3, 1, len(ref_ids), 13],
        SPEAKER_ID_KEY: -1,
        LANGUAGE_ID_KEY: model.config.talker.codec_language_id["english"],
        REF_CLIP_KEY: clip_digest(clip),
        REF_SAMPLES_KEY: clip.numel(),
        # All 13 reference frames lead the codec stream as context (fewer than left_context).
        "stream_lead_items": {"codec_tokens": 13},
        # 2 x (1.38 s + 0.39 s x 3 tokens) at 12.5 frames/s
        LENGTH_BUDGET_KEY: 64,
    }

    # a stereo clip counts its samples per channel, as the RefEncoder downmixes it
    stereo = model.process_prompt(
        "hello big world", input_modalities=["audio", "text"], output_modalities=["audio"],
        tensors={"audio_inputs": [torch.zeros(2, 24000 + 1)]}, ref_text="the reference says", language="English",
    )
    assert stereo.metadata[REF_SAMPLES_KEY] == 24001 and stereo.metadata[PROMPT_LAYOUT_KEY][4] == 13

    xvec = model.process_prompt(
        "hello", input_modalities=["audio", "text"], output_modalities=["audio"],
        tensors={"audio_inputs": [clip]}, x_vector_only_mode=True,
    )
    assert xvec.metadata[PROMPT_LAYOUT_KEY] == [0, 1, 1, 0, 0]
    assert xvec.metadata[REF_CLIP_KEY] == clip_digest(clip.clone())
    assert "stream_lead_items" not in xvec.metadata   # no stream lead
    assert xvec.metadata[LENGTH_BUDGET_KEY] == 45


def test_qwen3_tts_clone_length_budget_caps_the_default_only():
    model = _variant_model("base")
    clip = torch.zeros(24000 + 1)
    clone = model.process_prompt(
        "hello big world", input_modalities=["audio", "text"], output_modalities=["audio"],
        tensors={"audio_inputs": [clip]}, ref_text="the reference says", language="English",
    ).metadata
    assert model.get_max_output_tokens(**clone) == 64
    assert model.get_loop_caps(**clone) == {model.DECODE_LOOP: 63}
    # a request's own cap wins, above or below the budget
    assert model.get_max_output_tokens(**clone, max_output_tokens=500) == 500
    assert model.get_max_output_tokens(**clone, max_output_tokens=12) == 12
    # a budget past the checkpoint's default leaves the default
    assert model.get_max_output_tokens(**{LENGTH_BUDGET_KEY: 10**6}) == 8192
    # live text: the length isn't known at the prompt, so no budget
    live = model.process_prompt(
        "hello", input_modalities=["audio", "text"], output_modalities=["audio"],
        tensors={"audio_inputs": [clip]}, x_vector_only_mode=True, open_streams={"text_in"},
    ).metadata
    assert LENGTH_BUDGET_KEY not in live and model.get_max_output_tokens(**live) == 8192
    # no reference clip, no budget
    plain = _variant_model("custom_voice").process_prompt(
        "hello big world", input_modalities=["text"], output_modalities=["audio"], voice="vivian",
    ).metadata
    assert LENGTH_BUDGET_KEY not in plain

    with pytest.raises(ValueError, match="ref_text"):
        model.process_prompt(
            "hello", input_modalities=["audio", "text"], output_modalities=["audio"],
            tensors={"audio_inputs": [clip]},
        )
    with pytest.raises(ValueError, match="exactly one reference clip"):
        model.process_prompt("hello", input_modalities=["text"], output_modalities=["audio"])
    with pytest.raises(ValueError, match="no built-in speakers"):
        model.process_prompt(
            "hello", input_modalities=["audio", "text"], output_modalities=["audio"],
            tensors={"audio_inputs": [clip]}, ref_text="x", voice="vivian",
        )
    # Other variants refuse reference audio instead of ignoring it.
    with pytest.raises(ValueError, match="does not take reference audio"):
        _variant_model("custom_voice").process_prompt(
            "hello", input_modalities=["audio", "text"], output_modalities=["audio"],
            tensors={"audio_inputs": [clip]},
        )


@pytest.mark.parametrize("x_vector_only_mode", [False, True])
@pytest.mark.parametrize("seconds", [0.5, 31.0])
def test_qwen3_tts_base_rejects_reference_clips_outside_the_duration_bounds(seconds, x_vector_only_mode):
    model = _variant_model("base")
    clip = torch.zeros(int(seconds * 24000))
    with pytest.raises(ValueError, match="must be between 1 and 30 s"):
        model.process_prompt(
            "hello", input_modalities=["audio", "text"], output_modalities=["audio"],
            tensors={"audio_inputs": [clip]}, ref_text="x", x_vector_only_mode=x_vector_only_mode,
        )


def test_qwen3_tts_reference_bounds_are_inclusive():
    model = _variant_model("base")
    for seconds, frames in ((1, 13), (30, 375)):
        result = model.process_prompt(
            "hello", input_modalities=["audio", "text"], output_modalities=["audio"],
            tensors={"audio_inputs": [torch.zeros(seconds * 24000)]}, ref_text="x",
        )
        assert result.metadata[PROMPT_LAYOUT_KEY][-1] == frames
        # only the last left_context (72) frames lead the codec stream
        assert result.metadata["stream_lead_items"] == {"codec_tokens": min(frames, 72)}


def test_qwen3_tts_load_audio_rejects_a_long_clip_before_decoding(tmp_path, monkeypatch):
    soundfile = pytest.importorskip("soundfile")
    np = pytest.importorskip("numpy")
    model = _variant_model("base")
    path = tmp_path / "long.wav"
    soundfile.write(path, np.zeros(31 * 8000, dtype=np.float32), 8000)

    def no_decode(*args, **kwargs):
        raise AssertionError("the clip was decoded")

    monkeypatch.setattr(soundfile, "read", no_decode)
    with pytest.raises(ValueError, match="31.00 s"):
        model.load_audio(str(path), "cpu")

    monkeypatch.undo()
    ok = tmp_path / "ok.wav"
    soundfile.write(ok, np.zeros(2 * 8000, dtype=np.float32), 8000)
    assert model.load_audio(str(ok), "cpu").data.shape == (2 * 24000,)


def test_qwen3_tts_base_declares_clone_walks_and_plans_them_for_reference_audio():
    model = _variant_model("base")
    walks = model.get_graph_walk_graphs()
    assert "talker_prefill_clone" in walks and "codec_chunk_clone" not in walks
    assert "RefEncoder" in model.nodes
    partitions = {part.name: part for part in model.get_partitions()}
    assert "talker_prefill_clone" in partitions["Talker"].graph_walks
    assert partitions["Codec"].graph_walks == {"codec_chunk"}
    # Non-Base variants do not even declare the clone walks (config-driven).
    assert "talker_prefill_clone" not in _variant_model("voice_design").get_graph_walk_graphs()

    prompt = {
        PROMPT_LAYOUT_KEY: [0, 3, 1, 9, 13], SPEAKER_ID_KEY: -1, LANGUAGE_ID_KEY: -1,
        REF_CLIP_KEY: "clip", REF_SAMPLES_KEY: 24001,
    }
    talker = model.walk_plan("Talker", ["audio", "text"], ["audio"], {}, prompt)
    assert [step.walk for step in talker] == ["talker_prefill_clone", "talker_decode"]
    # The layout and the clip's key and length reach the RefEncoder and the Talker as step metadata.
    assert talker[0].step_metadata == prompt
    # the decode reads where its text stream ends from the layout
    assert talker[1].step_metadata == {PROMPT_LAYOUT_KEY: prompt[PROMPT_LAYOUT_KEY]}
    # The codec runs its one walk
    assert [step.walk for step in model.walk_plan("Codec", ["audio", "text"], ["audio"], {}, {})] == ["codec_chunk"]

    # The Base deployments, colocated and split (MPS), map the extra node and walks.
    for name in ("qwen3tts_base.yaml", "qwen3tts_base_split.yaml"):
        deployment = yaml.safe_load((CONFIG_PATH.parent / name).read_text(encoding="utf-8"))
        groups = {node: group for group in deployment["node_groups"] for node in group["node_names"]}
        assert "RefEncoder" in groups, name
        assert "talker_prefill_clone" in groups["RefEncoder"]["graph_walks"], name
        assert groups["Codec"]["graph_walks"] == ["codec_chunk"], name
        by_walk = {}
        for worker_graph in model.get_worker_graphs(str(CONFIG_PATH.parent / name)):
            by_walk.setdefault(next(iter(worker_graph.graph_walks)), worker_graph)
        assert {"talker_prefill_clone", "codec_chunk"} <= set(by_walk), name


def test_qwen3_tts_config_rejects_unknown_variant():
    with pytest.raises(ValueError, match="tts_model_type"):
        Qwen3TTSModelConfig(tts_model_type="duplex")


def test_qwen3_tts_validates_speaker_dialect_after_language_override():
    model = _make_model()

    result = model.process_prompt(
        "你好",
        input_modalities=["text"],
        output_modalities=["audio"],
        voice="Eric",
        language="auto",
    )
    assert result.metadata[LANGUAGE_ID_KEY] == 2062

    model.config.talker.spk_is_dialect["vivian"] = "missing_dialect"
    with pytest.raises(ValueError, match="missing_dialect"):
        model.process_prompt(
            "你好",
            input_modalities=["text"],
            output_modalities=["audio"],
            voice="Vivian",
            language="auto",
        )


@pytest.mark.parametrize(
    ("prompt", "inputs", "outputs", "kwargs", "message"),
    [
        ("", ["text"], ["audio"], {}, "non-empty"),
        ("hello", ["audio"], ["audio"], {}, "does not take reference audio"),
        ("hello", ["video", "text"], ["audio"], {}, "text input only"),
        ("hello", ["text"], ["text"], {}, "audio output only"),
        ("hello", ["text"], ["audio", "text"], {}, "audio output only"),
        ("hello", ["text"], ["audio"], {"voice": "unknown"}, "speaker"),
        (
            "hello",
            ["text"],
            ["audio"],
            {"language": "unknown"},
            "language",
        ),
        (
            "hello",
            ["text"],
            ["audio"],
            {"instruct": "speak slowly"},
            "does not support instructions",
        ),
    ],
)
def test_qwen3_tts_rejects_unsupported_requests(
    prompt, inputs, outputs, kwargs, message
):
    with pytest.raises(ValueError, match=message):
        _make_model().process_prompt(
            prompt,
            input_modalities=inputs,
            output_modalities=outputs,
            **kwargs,
        )


@pytest.mark.parametrize("kwargs, live", [
    ({}, True),
    ({"non_streaming_mode": True}, False),
    ({"ref_text": "the reference says"}, False),
])
def test_qwen3_tts_live_text_streams_one_item_per_token(kwargs, live):
    """An append's tokens join text_in, one item each; a live opening in a
    layout that puts the whole text in the prefill is a 400, and one-shot it
    is served."""
    model = _variant_model("base")
    clip = torch.zeros(24000 + 1)

    def opening(open_streams):
        return model.process_prompt(
            "hello", input_modalities=["audio", "text"], output_modalities=["audio"],
            tensors={"audio_inputs": [clip]}, x_vector_only_mode="ref_text" not in kwargs,
            open_streams=open_streams, **kwargs,
        )

    one_shot = opening(frozenset())
    if not live:
        with pytest.raises(ValueError, match="takes live text only"):
            opening(frozenset({"text_in"}))
        return
    opening(frozenset({"text_in"}))
    chunk = ClientChunk(
        text="big world", tensors={}, input_metadata={}, streams={}, model_kwargs={},
        request_kwargs=one_shot.metadata,
    )
    assert [t.tolist() for t in model.process_stream_chunk(chunk)["text_in"]] == [[1000], [1001]]


def _tiny_model_config() -> Qwen3TTSModelConfig:
    code_predictor = Qwen3TTSCodePredictorConfig(
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        hidden_size=16,
        intermediate_size=32,
        head_dim=16,
        vocab_size=32,
        num_code_groups=4,
    )
    talker = Qwen3TTSTalkerConfig(
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        hidden_size=16,
        intermediate_size=32,
        head_dim=8,
        vocab_size=64,
        text_hidden_size=16,
        text_vocab_size=128,
        num_code_groups=4,
        codec_pad_id=33,
        codec_bos_id=34,
        codec_eos_token_id=35,
        codec_think_id=36,
        codec_nothink_id=37,
        codec_think_bos_id=38,
        codec_think_eos_id=39,
        code_predictor=code_predictor,
    )
    return Qwen3TTSModelConfig(
        tts_pad_token_id=120,
        tts_bos_token_id=121,
        tts_eos_token_id=122,
        talker=talker,
        codec=_tiny_codec_config(chunk_schedule=(1,), chunk_frames=3, clone_lead_frames=2),
    )


def _code_predictor(config: Qwen3TTSModelConfig) -> ResidualCodePredictor:
    predictor = ResidualCodePredictor(
        config.code_predictor, config.talker.hidden_size, TalkerSubmodule.MAX_BATCH_SIZE, embed_sum_dtype=None,
    )
    predictor.depth.make(torch.float32, "cpu")
    return predictor


def test_qwen3_tts_talker_builds_official_streaming_prefill():
    config = _tiny_model_config()
    talker = Qwen3TTSTalkerModel(config)
    predictor = _code_predictor(config)
    submodule = TalkerSubmodule(talker, predictor, config)
    submodule.CHATML_ASSISTANT_PREFIX_TOKEN_IDS = (1, 2, 3)
    submodule.CHATML_ASSISTANT_SUFFIX_TOKEN_IDS = (8, 9, 10, 11, 12)

    # 3 prefix + 4 text + 5 suffix tokens, streaming text layout.
    embeds, lead = submodule._build_prefill(
        text_ids=torch.arange(1, 13),
        prompt_layout=[0, 4, 1, 0, 0],
        speaker_id=40,
        language_id=-1,
    )

    # role(3) + [nothink, think_bos, think_eos, speaker, pad](5) + first text token
    assert embeds.shape == (9, 16)
    assert lead is None, "only an in-context clone leads with reference frames"
    # the decode streams the other three, then TTS EOS
    assert text_stream_start([0, 4, 1, 0, 0]) == 1


def test_qwen3_tts_talker_builds_official_non_streaming_prefill():
    config = _tiny_model_config()
    submodule = TalkerSubmodule(
        Qwen3TTSTalkerModel(config), _code_predictor(config), config
    )
    submodule.CHATML_ASSISTANT_PREFIX_TOKEN_IDS = (1, 2, 3)
    submodule.CHATML_ASSISTANT_SUFFIX_TOKEN_IDS = (8, 9, 10, 11, 12)

    embeds, _ = submodule._build_prefill(
        text_ids=torch.arange(1, 13),
        prompt_layout=[0, 4, 0, 0, 0],
        speaker_id=40,
        language_id=41,
    )

    # role(3) + [think, think_bos, lang, think_eos, speaker, pad](6)
    # + (4 text + tts_eos) over codec pads (5) + (tts_pad + codec_bos)(1)
    assert embeds.shape == (15, 16)
    # nothing streams
    assert text_stream_start([0, 4, 0, 0, 0]) is None


@pytest.mark.parametrize("layout, first_empty", [
    ([0, 4, 1, 0, 0], "eos"),    # streamed text: TTS EOS follows the last token
    ([0, 4, 0, 0, 0], "pad"),    # the prefill took the text and TTS EOS
])
def test_qwen3_tts_decode_feeds_its_text_stream_then_eos_then_pad(layout, first_empty):
    """Each decode frame adds one text token: the stream's next one, then TTS
    EOS once past its end (unless the prefill took it), then TTS PAD. TTS EOS
    counts as fed only once its step commits, so a step prepared twice (an
    admit retry) adds the same token both times."""
    config = _tiny_model_config()
    submodule = TalkerSubmodule(Qwen3TTSTalkerModel(config), _code_predictor(config), config)
    text = next(declared for declared in _make_model().declare_state() if declared.name == TALKER_TEXT)
    fields = HostFields()
    setup = StateSetup(host_fields=fields)
    submodule.text = build_handle(text, {}, _resolve([text], setup), setup)
    fields.open(1)
    info = SimpleNamespace(
        request_id="r", rid_handle=1, graph_walk="talker_decode", step_metadata={PROMPT_LAYOUT_KEY: layout},
    )
    loop_back = {"talker_input_embeds": [torch.zeros(1, 16)]}

    def prepare(fed=()):
        return submodule.prepare_inputs("talker_decode", info, {**loop_back, "text_in": list(fed)})

    def ran(prepared):
        declared = submodule.declare_step("talker_decode", [1], [prepared])
        if TALKER_TEXT in declared.state:
            fields.commit(text, declared.state[TALKER_TEXT], [1])

    tokens = {"eos": config.tts_eos_token_id, "pad": config.tts_pad_token_id}
    # two tokens streamed, then the stream's empty chunks
    for token in (7, 8):
        step = prepare([torch.tensor([token])])
        assert int(step.kwargs["text_id"]) == token
        ran(step)
    retried, step = prepare(), prepare()
    assert int(retried.kwargs["text_id"]) == int(step.kwargs["text_id"]) == tokens[first_empty]
    ran(step)
    assert int(prepare().kwargs["text_id"]) == tokens["pad"]


def test_qwen3_tts_talker_prefill_prepends_instruction_without_speaker():
    config = _tiny_model_config()
    submodule = TalkerSubmodule(
        Qwen3TTSTalkerModel(config), _code_predictor(config), config
    )
    submodule.CHATML_ASSISTANT_PREFIX_TOKEN_IDS = (1, 2, 3)
    submodule.CHATML_ASSISTANT_SUFFIX_TOKEN_IDS = (8, 9, 10, 11, 12)
    instruct = torch.tensor([20, 21, 22, 23, 24, 25])
    text_ids = torch.cat([instruct, torch.arange(1, 13)])

    embeds, _ = submodule._build_prefill(
        text_ids=text_ids,
        prompt_layout=[6, 4, 1, 0, 0],
        speaker_id=-1,
        language_id=-1,
    )

    # instruct(6) + role(3) + [nothink, think_bos, think_eos, pad](4) + first text
    assert embeds.shape == (14, 16)
    # A layout whose text span disagrees with the token stream is rejected
    # even when the ChatML wrapper itself still lines up.
    with pytest.raises(ValueError, match="prompt layout disagrees"):
        submodule._build_prefill(
            text_ids=text_ids,
            prompt_layout=[6, 3, 1, 0, 0],
            speaker_id=-1,
            language_id=-1,
        )


def test_qwen3_tts_talker_builds_in_context_clone_prefill():
    config = _tiny_model_config()
    submodule = TalkerSubmodule(
        Qwen3TTSTalkerModel(config), _code_predictor(config), config
    )
    submodule.CHATML_ASSISTANT_PREFIX_TOKEN_IDS = (1, 2, 3)
    submodule.CHATML_ASSISTANT_SUFFIX_TOKEN_IDS = (8, 9, 10, 11, 12)
    assistant = torch.arange(1, 13)                      # 4 text tokens
    reference = torch.tensor([1, 2, 3, 50, 51, 8, 9])     # 2 transcript tokens + <|im_end|>\n
    text_ids = torch.cat([assistant, reference])
    ref_codes = torch.randint(0, 32, (5, config.talker.num_code_groups))
    speaker_embed = torch.randn(config.talker.hidden_size)

    def build(layout):
        return submodule._build_prefill(
            text_ids=text_ids, prompt_layout=layout,
            speaker_id=-1, language_id=-1, speaker_embed=speaker_embed, ref_codes=ref_codes,
        )

    # Streaming text (Base default): text (2 ref + 4 + eos = 7) longer than
    # codec (bos + 5 frames = 6) -> 6 in the prefill, TTS EOS streams.
    embeds, lead = build([0, 4, 1, 7, 5])
    # role(3) + [nothink, think_bos, think_eos, xvec, pad](5) + icl(6)
    assert embeds.shape == (3 + 5 + 6, 16)
    assert text_stream_start([0, 4, 1, 7, 5]) == 6
    assert torch.equal(lead, ref_codes[-config.codec.clone_lead_frames:])
    # The x-vector occupies the speaker slot right after the three think tags.
    tags = embeds[3:3 + 5]
    pad = submodule._special_text_embeds(tags.dtype)[2][0, 0]
    assert torch.allclose(tags[3], speaker_embed.to(tags.dtype) + pad, atol=1e-5)

    # Non-streaming: (text + eos) over codec pads, then (bos + frames) + tts pad.
    embeds, _ = build([0, 4, 0, 7, 5])
    assert embeds.shape == (3 + 5 + 7 + 6, 16)
    assert text_stream_start([0, 4, 0, 7, 5]) is None

    # Text shorter than the codec span: padded with TTS PAD, nothing trails.
    short = torch.cat([torch.tensor([1, 2, 3, 4, 8, 9, 10, 11, 12]), reference])
    embeds, _ = submodule._build_prefill(
        text_ids=short, prompt_layout=[0, 1, 1, 7, 5],
        speaker_id=-1, language_id=-1, speaker_embed=speaker_embed, ref_codes=ref_codes,
    )
    assert embeds.shape == (3 + 5 + 6, 16)
    assert text_stream_start([0, 1, 1, 7, 5]) is None

    # x-vector only: standard layout with the x-vector in the speaker slot.
    embeds, lead = submodule._build_prefill(
        text_ids=assistant, prompt_layout=[0, 4, 1, 0, 0],
        speaker_id=-1, language_id=-1, speaker_embed=speaker_embed, ref_codes=None,
    )
    assert embeds.shape == (3 + 5 + 1, 16)
    assert lead is None

    with pytest.raises(ValueError, match="reference frames"):
        build([0, 4, 1, 7, 9])


def test_qwen3_tts_clone_prefill_streams_reference_frames_first():
    config = _tiny_model_config()
    submodule = TalkerSubmodule(
        Qwen3TTSTalkerModel(config), _code_predictor(config), config
    )
    # Three reference frames, left context 2: the stream carries the last two
    # (all a window can use as context) ahead of the first generated frame.
    reference = torch.arange(12).view(3, 4)
    frame = torch.tensor([[9, 9, 9, 9]])   # a [1, groups] row of the step's output

    def stream(**row) -> list:
        outputs = {"codec_tokens": [frame]}
        submodule.postprocess("r", None, outputs, inputs=ARNodeInputs(kwargs=row))
        return [item.tolist() for item in outputs["codec_tokens"]]

    # every item has the decode rows' [1, groups] shape, so a stream's items stack
    assert stream(lead_frames=reference[-2:]) == [[[4, 5, 6, 7]], [[8, 9, 10, 11]], [[9, 9, 9, 9]]]
    assert stream(lead_frames=reference[:1]) == [[[0, 1, 2, 3]], [[9, 9, 9, 9]]]
    # Only the clone prefill leads with the reference; decode never does.
    assert stream() == [[[9, 9, 9, 9]]]


@pytest.mark.parametrize("min_frames, suppressed_steps", [(0, ()), (1, ()), (2, (0,)), (3, (0, 1))])
def test_qwen3_tts_suppresses_eos_by_the_frames_the_loop_counter_implies(min_frames, suppressed_steps):
    """The prefill makes frame 1 and decode iteration ``step`` makes frame ``step + 2``, so a decode row's count is
    ``step + 1``, whichever step reads it and however often."""
    config = _tiny_model_config()
    config.generation.min_new_tokens = min_frames
    submodule = TalkerSubmodule(Qwen3TTSTalkerModel(config), _code_predictor(config), config)
    hidden = config.talker.hidden_size

    def suppressed(iteration: int) -> bool:
        return submodule.prepare_inputs(
            "talker_decode", SimpleNamespace(request_id="r", rid_handle="r"),
            {"talker_input_embeds": [torch.zeros(1, hidden)], "text_in": [torch.tensor([5])]},
            input_metadata=InputMetadata(dynamic_loop_iter_counts={"talker_decode_loop": iteration}),
        ).kwargs["suppress_eos"]

    steps = (0, 0, 1, 1, 2, 3)
    assert [suppressed(step) for step in steps] == [step in suppressed_steps for step in steps]


def test_qwen3_tts_stops_on_eos_from_routed_codec_tokens():
    config = _tiny_model_config()
    submodule = TalkerSubmodule(
        Qwen3TTSTalkerModel(config),
        _code_predictor(config),
        config,
    )
    outputs = {"codec_tokens": [torch.tensor([
        config.talker.codec_eos_token_id, 1, 2, 3
    ])]}
    request_info = SimpleNamespace(
        graph_walk="talker_decode",
        step_metadata={},
        resource_configs={TALKER_SAMPLER: SimpleNamespace(ignore_eos=False)},
        max_tokens=8192,
    )

    submodule.postprocess("request", request_info, outputs)

    assert outputs["layer0_codes"][0].item() == config.talker.codec_eos_token_id
    assert submodule.check_stop("request", request_info, outputs) == StopCheck(
        {"talker_decode_loop"}, withheld=("codec_tokens",),
    )


@pytest.mark.parametrize("ignore_eos", [False, True])
def test_qwen3_tts_talker_withholds_eos_frames_from_the_codec_stream(ignore_eos):
    """EOS is not a codebook index, so its frame never reaches the codec,
    including under ``ignore_eos`` where the loop runs on past it. The stop
    check decides both off one read."""
    config = _tiny_model_config()
    submodule = TalkerSubmodule(Qwen3TTSTalkerModel(config), _code_predictor(config), config)
    request_info = SimpleNamespace(
        graph_walk="talker_decode",
        max_tokens=8192,
        resource_configs={TALKER_SAMPLER: SimpleNamespace(ignore_eos=ignore_eos)},
    )
    eos = config.talker.codec_eos_token_id

    def outputs(token):
        return {"layer0_codes": [torch.tensor(token)], "codec_tokens": [torch.tensor([token, 1, 2, 3])]}

    stops = set() if ignore_eos else {"talker_decode_loop"}
    assert submodule.check_stop("request", request_info, outputs(eos)) == StopCheck(stops, ("codec_tokens",))
    assert submodule.check_stop("request", request_info, outputs(eos - 1)) == set()
    assert submodule.check_stop("request", request_info, {}) == set()


def test_qwen3_tts_honors_ignore_eos_for_fixed_length_benchmarks():
    config = _tiny_model_config()
    submodule = TalkerSubmodule(
        Qwen3TTSTalkerModel(config),
        _code_predictor(config),
        config,
    )
    outputs = {"layer0_codes": [torch.tensor(
        config.talker.codec_eos_token_id
    )]}
    request_info = SimpleNamespace(
        graph_walk="talker_decode",
        step_metadata={},
        resource_configs={TALKER_SAMPLER: SimpleNamespace(ignore_eos=True)},
        max_tokens=8192,
    )

    submodule.postprocess("request", request_info, outputs)

    assert submodule.check_stop("request", request_info, outputs) == StopCheck(set(), ("codec_tokens",))


def test_qwen3_tts_batched_stop_check_agrees_with_the_per_request_one():
    """``check_stop_batched`` reads one host copy of the group-0 codes and
    must stop exactly the requests ``check_stop`` stops: EOS (unless
    ``ignore_eos``; a row at its frame limit is the loop cap's to end), rows
    matched by request id."""
    config = _tiny_model_config()
    submodule = TalkerSubmodule(Qwen3TTSTalkerModel(config), _code_predictor(config), config)
    eos = config.talker.codec_eos_token_id

    def info(ignore_eos: bool, limit: int) -> SimpleNamespace:
        return SimpleNamespace(
            graph_walk="talker_decode",
            step_metadata={},
            resource_configs={TALKER_SAMPLER: SimpleNamespace(ignore_eos=ignore_eos)},
            max_tokens=limit,
        )

    #          rid: (code, ignore_eos, limit)
    cases = {"eos": (eos, False, 100), "ignored": (eos, True, 100), "limit": (5, False, 4), "running": (5, False, 100)}
    infos = {rid: info(ignore, limit) for rid, (_, ignore, limit) in cases.items()}
    for rid, (code, _, _) in cases.items():
        submodule.postprocess(rid, infos[rid], {"layer0_codes": [torch.tensor(code)]})
    checks = {
        rid: submodule.check_stop(rid, infos[rid], {"layer0_codes": [torch.tensor([cases[rid][0]])]})
        for rid in cases
    }
    stops = {
        rid: s for rid, check in checks.items()
        if (s := check.stops if isinstance(check, StopCheck) else check)
    }
    withheld = {rid: check.withheld for rid, check in checks.items() if isinstance(check, StopCheck)}
    assert stops == {"eos": {"talker_decode_loop"}}
    # EOS frames stay out of the codec stream, ``ignore_eos`` or not
    assert withheld == {"eos": ("codec_tokens",), "ignored": ("codec_tokens",)}
    # Rows in forward order (reversed here), plus a padding row past the real ones.
    order = list(reversed(cases))
    codes = torch.tensor([cases[rid][0] for rid in order] + [eos])
    host_rows = HostRows(tuple(order), {"layer0_codes": codes})
    assert submodule.check_stop_batched(list(cases), infos, host_rows) == BatchedStopCheck(stops, withheld)


def test_qwen3_tts_talker_returns_row_outputs():
    """A decode, prefill or clone prefill step is one frame per row, handed back
    as batch tensors; the codec reads a ``[1, groups]`` row view as one frame."""
    config = _tiny_model_config()
    submodule = TalkerSubmodule(Qwen3TTSTalkerModel(config), _code_predictor(config), config)
    groups = config.talker.num_code_groups
    frame = {
        "talker_input_embeds": torch.zeros(2, 16),
        "codec_tokens": torch.arange(2 * groups).view(2, groups),
        "layer0_codes": torch.tensor([3, 4]),
    }
    submodule._run_frame = lambda *args: frame
    engine_inputs = ModelInputsFromEngine(request_ids=["a", "b"], per_request_info={})
    tensors = (torch.zeros(2, 16), torch.arange(2), torch.zeros(2, dtype=torch.bool))
    out = submodule.forward_batched("talker_decode", engine_inputs, *tensors)
    assert isinstance(out, BatchedModelOutput)
    assert out.row_outputs is frame
    # the stop check reads the row output's own clone: one copy of the codes a step
    rows = out.clone_row_outputs(2)
    assert out.clone_check_stop_buffers(reuse=rows)["layer0_codes"] is rows["layer0_codes"]
    # The clone prefill returns rows too; postprocess leads its codec items
    # with the reference tail, so the captured forward serves it as well.
    assert isinstance(submodule.forward_batched("talker_prefill_clone", engine_inputs, *tensors), BatchedModelOutput)
    reference = torch.arange(3 * groups).view(3, groups)
    left = config.codec.clone_lead_frames
    row = {"codec_tokens": [frame["codec_tokens"][0:1]], "layer0_codes": [frame["layer0_codes"][0:1]]}
    submodule.postprocess(
        "a", SimpleNamespace(graph_walk="talker_prefill_clone"), row,
        inputs=ARNodeInputs(kwargs={"lead_frames": reference[-left:]}),
    )
    assert [item.shape for item in row["codec_tokens"]] == [(1, groups)] * (min(left, 3) + 1)
    assert torch.equal(row["codec_tokens"][-1], frame["codec_tokens"][0:1])
    assert torch.equal(torch.cat(row["codec_tokens"][:-1]), reference[-left:])

    codec = _tiny_codec(config)
    window = torch.arange(3 * groups).view(3, 1, groups) % 7   # three [1, groups] row views
    prepared = codec.prepare_inputs(
        "codec_chunk", SimpleNamespace(request_id="r", rid_handle="r"), {"codec_tokens": [window]},
    )
    assert prepared.kwargs["frames"] == 3


def test_qwen3_tts_suppresses_eos_for_official_minimum_frames():
    config = _tiny_model_config()
    submodule = TalkerSubmodule(
        Qwen3TTSTalkerModel(config),
        _code_predictor(config),
        config,
    )
    inputs = [
        ARNodeInputs(kwargs={"suppress_eos": True}),
        ARNodeInputs(kwargs={"suppress_eos": False}),
    ]
    suppress_eos = submodule._get_batch_suppress_eos(inputs)
    eos = config.talker.codec_eos_token_id
    logits = submodule._mask_invalid_logits(
        torch.zeros(2, config.talker.vocab_size), suppress_eos
    )

    assert suppress_eos.tolist() == [True, False]
    assert torch.isneginf(logits[0, eos])
    assert logits[1, eos].item() == 0.0


def test_qwen3_tts_eos_suppression_ignores_graph_dummy_request_ids():
    config = _tiny_model_config()
    submodule = TalkerSubmodule(
        Qwen3TTSTalkerModel(config),
        _code_predictor(config),
        config,
    )
    hidden = config.talker.hidden_size
    prepared = submodule.prepare_inputs(
        "talker_decode",
        SimpleNamespace(request_id="real", rid_handle="real"),
        {"talker_input_embeds": [torch.zeros(1, hidden)], "text_in": [torch.tensor([5])]},
        input_metadata=InputMetadata(
            dynamic_loop_iter_counts={"talker_decode_loop": config.generation.min_new_tokens - 1},
        ),
    )
    packed = submodule.preprocess(
        "talker_decode",
        ModelInputsFromEngine(
            request_ids=["__graph_dummy__"],
            per_request_info={},
        ),
        [prepared],
    )

    eos = config.talker.codec_eos_token_id
    assert prepared.kwargs["suppress_eos"] is False
    assert packed["suppress_eos"].item() is False
    logits = submodule._mask_invalid_logits(
        torch.zeros(1, config.talker.vocab_size), packed["suppress_eos"]
    )
    assert logits[0, eos].item() == 0.0


def test_qwen3_tts_talker_batches_and_captures_decode():
    config = _tiny_model_config()
    submodule = TalkerSubmodule(
        Qwen3TTSTalkerModel(config),
        _code_predictor(config),
        config,
    )
    info = {
        request_id: SimpleNamespace(step_metadata={})
        for request_id in ("a", "b")
    }
    batch = ExecutingBatch(
        node_name="Talker",
        step_context=_step_context("talker_decode", ["a", "b"]),
        per_request_input_tensors={},
        per_request_info=info,
    )
    model_inputs = [
        ARNodeInputs(
            input_embeds=torch.zeros(1, 16),
            input_seq_len=1,
            kwargs={"suppress_eos": True, "text_id": torch.zeros(1, dtype=torch.long)},
        )
        for _ in range(2)
    ]

    assert submodule.disable_torch_compile is True
    assert submodule.can_batch(batch, model_inputs)
    packed = submodule.preprocess(
        "talker_decode",
        ModelInputsFromEngine(
            request_ids=["a", "b"],
            per_request_info=info,
        ),
        model_inputs,
    )
    assert packed["input_embeds"].shape == (2, 16)
    assert packed["last_token_indices"].tolist() == [0, 1]
    assert packed["suppress_eos"].tolist() == [True, True]
    configs = {c.capture_graph_walk: c for c in submodule.get_accelerator_graph_configs(torch.device("cpu"))}
    graph_config = configs["talker_decode"]
    # 128 rows a step: the top bucket is also the Talker's batch cap
    assert graph_config.capture_batch_sizes == [1, 2, 4, 8, 16, 32, 64, 96, 128]
    assert submodule.max_batch_size("talker_decode") == 128
    template_kwargs = graph_config.single_request_inputs.kwargs
    # padding rows add a text token, as a prepared decode row does
    assert set(template_kwargs) == {"suppress_eos", "text_id"}
    assert template_kwargs["suppress_eos"] is True
    assert not graph_config.single_request_inputs.tensor_inputs
    # Prefill replays a packed capture: token buckets, padding rows shaped like
    # a prepared prefill (embeds + the dynamic EOS-suppression key).
    prefill_config = configs["talker_prefill"]
    assert prefill_config.capture_token_lengths == {1: [32, 64, 128, 256, 512, 1024]}
    assert prefill_config.capture_batch_sizes == [1, 2, 4, 8]
    padding = prefill_config.make_node_input(7)
    assert padding.input_embeds.shape == (7, 16) and padding.input_seq_len == 7
    assert padding.kwargs == {"suppress_eos": True} and not padding.tensor_inputs
    # the clone prefill is the same forward: it replays the plain prefill's captures
    assert prefill_config.replay_graph_walks == ["talker_prefill", "talker_prefill_clone"]
    # Residual sampling params live in per-request sampler buffers, so requests
    # that disagree about them still batch.
    info["b"].step_metadata["subtalker_sampling"] = {"temperature": 0.7}
    assert submodule.can_batch(batch, model_inputs)


def _assert_same_tensor(new: torch.Tensor, old: torch.Tensor) -> None:
    assert new.dtype == old.dtype and new.shape == old.shape and torch.equal(new, old)


def _old_flags(flags: list[bool]) -> torch.Tensor:
    """The EOS flags as built before: one ``torch.tensor([flag])`` per row, concatenated."""
    rows = [torch.tensor([flag], dtype=torch.bool) for flag in flags]
    return (rows[0] if len(rows) == 1 else torch.cat(rows)).to(dtype=torch.bool)


def test_qwen3_tts_talker_preprocess_packs_the_tensors_the_per_row_device_copies_did():
    """``prepare_inputs`` carries host values; ``preprocess`` stages each batch's in one copy.

    The forward inputs equal what the per-row ``torch.tensor(..., device=...)``
    construction built: a mixed decode batch, a mixed prefill batch (plain,
    instruction, clone), both padded with their capture templates' rows, and
    the capture inputs themselves.
    """
    torch.manual_seed(0)
    config = _tiny_model_config()
    submodule = TalkerSubmodule(Qwen3TTSTalkerModel(config), _code_predictor(config), config)
    submodule.CHATML_ASSISTANT_PREFIX_TOKEN_IDS = (1, 2, 3)
    submodule.CHATML_ASSISTANT_SUFFIX_TOKEN_IDS = (8, 9, 10, 11, 12)
    hidden = config.talker.hidden_size
    min_frames = config.generation.min_new_tokens
    engine_inputs = ModelInputsFromEngine(request_ids=[], per_request_info={})

    def info(rid: str, **step_metadata) -> SimpleNamespace:
        return SimpleNamespace(request_id=rid, rid_handle=rid, step_metadata=step_metadata)

    def decode_row(rid: str, generated_frames: int) -> ARNodeInputs:
        return submodule.prepare_inputs(
            "talker_decode", info(rid),
            {"talker_input_embeds": [torch.randn(1, hidden)], "text_in": [torch.tensor([generated_frames])]},
            input_metadata=InputMetadata(dynamic_loop_iter_counts={"talker_decode_loop": generated_frames - 1}),
        )

    frames = [1, min_frames, 1, min_frames + 5, min_frames - 1]
    flags = [n < min_frames for n in frames]
    rows = [decode_row(f"d{i}", n) for i, n in enumerate(frames)]
    packed = submodule.preprocess("talker_decode", engine_inputs, rows)

    def text_conditions(decode_rows: list[ARNodeInputs]) -> torch.Tensor:
        # the rows' text_in tokens, projected in one call as preprocess does
        return submodule._project_text(torch.cat([row.kwargs["text_id"] for row in decode_rows]))

    # the forward projects the decode rows' text ids
    _assert_same_tensor(packed["text_ids"], torch.tensor(frames))
    _assert_same_tensor(packed["suppress_eos"], _old_flags(flags))
    _assert_same_tensor(packed["last_token_indices"], torch.arange(len(rows)))
    _assert_same_tensor(packed["input_embeds"], torch.cat([row.input_embeds for row in rows]))

    seen = []

    def main_input(input_embeds):
        seen.append(input_embeds)
        raise RuntimeError("the main Talker ran")

    # the decode forward adds the rows' text conditions before the main Talker
    submodule.model.forward = main_input
    with pytest.raises(RuntimeError, match="the main Talker ran"):
        submodule.forward_batched("talker_decode", engine_inputs, **packed)
    del submodule.model.forward
    _assert_same_tensor(seen[0], packed["input_embeds"] + text_conditions(rows))

    def prefill_row(rid, walk, text_ids, layout, speaker_id, language_id, **inputs) -> ARNodeInputs:
        metadata = {PROMPT_LAYOUT_KEY: layout, SPEAKER_ID_KEY: speaker_id, LANGUAGE_ID_KEY: language_id}
        return submodule.prepare_inputs(walk, info(rid, **metadata), {"text_inputs": [text_ids], **inputs})

    assistant = torch.arange(1, 13)   # 3 prefix + 4 text + 5 suffix tokens
    instruct = torch.tensor([20, 21, 22, 23, 24, 25])
    reference = torch.tensor([1, 2, 3, 50, 51, 8, 9])
    ref_codes = torch.randint(0, 32, (5, config.talker.num_code_groups))
    with torch.no_grad():
        prefill = [
            prefill_row("p0", "talker_prefill", assistant, [0, 4, 0, 0, 0], 40, 41),
            prefill_row("p1", "talker_prefill", torch.cat([instruct, assistant]), [6, 4, 1, 0, 0], -1, -1),
            prefill_row(
                "p2", "talker_prefill_clone", torch.cat([assistant, reference]), [0, 4, 1, 7, 5], -1, -1,
                speaker_embed=[torch.randn(hidden)], ref_codes=[ref_codes],
            ),
        ]
        # The built-in speaker's tag is looked up with the language tags now; a
        # lookup is a row gather, so the splice equals the separate lookup.
        codec = config.talker
        tags = (codec.codec_think_id, codec.codec_think_bos_id, 41, codec.codec_think_eos_id)
        old_ids = torch.tensor([[*tags, codec.codec_pad_id, codec.codec_bos_id]])
        old = submodule.model.model.codec_embedding(old_ids)
        old_speaker = submodule.model.model.codec_embedding(old_ids.new_tensor([[40]]))
        new = submodule.model.model.codec_embedding(
            submodule._device_ids((*tags, 40, codec.codec_pad_id, codec.codec_bos_id))
        )
    _assert_same_tensor(new, torch.cat([old[:, :4], old_speaker, old[:, 4:]], dim=1))
    seq_lens = [row.input_seq_len for row in prefill]
    assert seq_lens == [15, 14, 14]
    packed = submodule.preprocess("talker_prefill", engine_inputs, prefill)
    _assert_same_tensor(packed["last_token_indices"], torch.tensor(seq_lens).cumsum(0) - 1)
    _assert_same_tensor(packed["suppress_eos"], _old_flags([True, True, True]))
    _assert_same_tensor(packed["input_embeds"], torch.cat([row.input_embeds for row in prefill]))

    # A mixed step packs each row as its own walk would: a decode row with its
    # text condition, a prompt row as built.
    configs = {c.capture_graph_walk: c for c in submodule.get_accelerator_graph_configs(torch.device("cpu"))}
    mixed_rows = [rows[0], prefill[0], rows[1], prefill[2], *configs[TALKER_MIXED].get_node_inputs(2, 0)]
    walks = ["talker_decode", "talker_prefill", "talker_decode", "talker_prefill_clone"]
    for row, walk in zip(mixed_rows, walks, strict=False):
        row.graph_walk = walk  # the engine stamps a mixed step's rows with their own walk
    packed = submodule.preprocess(TALKER_MIXED, engine_inputs, mixed_rows)
    conditions = text_conditions([rows[0], rows[1]])
    _assert_same_tensor(packed["input_embeds"], torch.cat([
        rows[0].input_embeds + conditions[:1], prefill[0].input_embeds,
        rows[1].input_embeds + conditions[1:], prefill[2].input_embeds,
    ]))
    _assert_same_tensor(packed["last_token_indices"], torch.tensor([1, 15, 1, 14, 0, 0]).cumsum(0) - 1)
    _assert_same_tensor(packed["suppress_eos"], _old_flags([flags[0], True, flags[1], True, True, True]))

    decode_config, prefill_config = configs["talker_decode"], configs["talker_prefill"]
    # Replay pads with template rows (CudaGraphRunner.pad_inputs): EOS suppressed, zero-token prefills.
    padded = [rows[0], rows[1], *decode_config.get_node_inputs(2, 0)]
    packed = submodule.preprocess("talker_decode", engine_inputs, padded)
    _assert_same_tensor(packed["suppress_eos"], _old_flags([flags[0], flags[1], True, True]))
    _assert_same_tensor(packed["last_token_indices"], torch.arange(4))
    padded = [*prefill[:2], *prefill_config.get_node_inputs(2, 0)]
    packed = submodule.preprocess("talker_prefill", engine_inputs, padded)
    _assert_same_tensor(packed["last_token_indices"], torch.tensor([15, 14, 0, 0]).cumsum(0) - 1)
    _assert_same_tensor(packed["suppress_eos"], _old_flags([True] * 4))
    capture = submodule.preprocess("talker_decode", engine_inputs, decode_config.get_node_inputs(8, 0))
    _assert_same_tensor(capture["suppress_eos"], torch.ones(8, dtype=torch.bool))
    _assert_same_tensor(capture["last_token_indices"], torch.arange(8))
    capture = submodule.preprocess("talker_prefill", engine_inputs, prefill_config.get_node_inputs(3, 64))
    _assert_same_tensor(capture["last_token_indices"], torch.tensor([22, 21, 21]).cumsum(0) - 1)
    _assert_same_tensor(capture["suppress_eos"], torch.ones(3, dtype=torch.bool))


def _fake_cp_kernels(monkeypatch, calls=None):
    """The code predictor's attention kernel on CPU: k and v written into the
    cache without norm or rope, and SDPA over the depth positions so far."""
    import mstar.model.components.code_predictor_kernels as kernels

    def attend(qkv, wq, wk, kv_layer, cache_pos, seq_len, eps_q, eps_k, theta, hq, hkv, d):
        q, k, v = qkv.view(-1, seq_len, hq + 2 * hkv, d).split((hq, hkv, hkv), dim=2)
        kv_layer[:, 0, cache_pos:cache_pos + seq_len] = k
        kv_layer[:, 1, cache_pos:cache_pos + seq_len] = v
        n = cache_pos + seq_len
        if calls is not None:
            calls.append((q.shape, kv_layer[:, 0].shape, kv_layer[:, 1].shape, n))
        out = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), kv_layer[:, 0, :n].transpose(1, 2), kv_layer[:, 1, :n].transpose(1, 2),
            enable_gqa=True,
        ).transpose(1, 2)
        return out.reshape(-1, hq * d)

    monkeypatch.setattr(kernels, "cp_attend", attend)


def _cpu_predictor(monkeypatch, config=None, bs=2, calls=None):
    """A consolidated code predictor over the fake attention kernel, and one
    depth step's Talker-width input for ``bs`` rows."""
    config = config or _tiny_model_config()
    predictor = _code_predictor(config)
    predictor.consolidate_stacked_weights()
    _fake_cp_kernels(monkeypatch, calls)
    return predictor, torch.randn(bs, config.talker.hidden_size)


def _first_step(predictor, x, head=0):
    """Position 0 of the depth loop for ``x``: bind, project, run the layers."""
    partials = predictor.depth.partials
    predictor.depth.bind_step(0)
    step_in, n_part = predictor.depth_input(x, partials)
    return predictor.depth_step(step_in, partials, n_part, head=head)


def test_qwen3_tts_code_predictor_projects_wider_talker_inputs(monkeypatch):
    """1.7B: Talker width 2048 vs predictor width 1024 -> biased projection on
    every depth input; 0.6B (equal widths) -> identity, no extra parameters."""
    narrow = _tiny_model_config()
    assert isinstance(
        _code_predictor(narrow).small_to_mtp_projection, torch.nn.Identity
    )

    wide = _tiny_model_config()
    wide.talker.hidden_size = 32
    predictor, x = _cpu_predictor(monkeypatch, wide)
    projection = predictor.small_to_mtp_projection
    assert isinstance(projection, torch.nn.Linear)
    assert projection.weight.shape == (16, 32)
    assert projection.bias.shape == (16,)
    # Residual embedding tables stay in the Talker width: their sum feeds the
    # next Talker step, only the predictor input is projected.
    assert predictor.model.codec_embedding[0].weight.shape == (32, 32)
    assert {"small_to_mtp_projection.weight", "small_to_mtp_projection.bias"} <= set(
        dict(predictor.named_parameters())
    )
    # every embedding table a later depth step reads, already projected
    assert [tuple(t.shape) for t in predictor.input_tables] == [(32, 16)] * (wide.talker.num_code_groups - 2)

    out = _first_step(predictor, x)
    assert out.shape == (2, wide.talker.code_predictor.vocab_size)


def test_qwen3_tts_code_predictor_leaves_its_input_alone(monkeypatch):
    """A step updates its residual stream in place, and on 0.6B the
    predictor's input projection is the identity: the stream must not be the
    caller's tensor, which the Talker's captured step reads again."""
    predictor, inputs = _cpu_predictor(monkeypatch)
    assert isinstance(predictor.small_to_mtp_projection, torch.nn.Identity)
    before = inputs.clone()
    _first_step(predictor, inputs)
    assert torch.equal(inputs, before)


def test_qwen3_tts_code_predictor_uses_the_shared_kernels(monkeypatch):
    # cp_attend is CUDA-only, so replace it without changing attention geometry.
    config, calls = _tiny_model_config(), []
    predictor, x = _cpu_predictor(monkeypatch, config, bs=1, calls=calls)
    output = _first_step(predictor, x)

    query_shape, key_shape, value_shape, cache_len = calls[0]
    assert output.shape == (1, config.talker.code_predictor.vocab_size)
    assert query_shape[2] == config.talker.code_predictor.num_attention_heads
    assert key_shape[2] == config.talker.code_predictor.num_key_value_heads
    assert value_shape[2] == config.talker.code_predictor.num_key_value_heads
    assert key_shape[1] == config.talker.num_code_groups
    assert cache_len == 1
    assert len(calls) == config.talker.code_predictor.num_hidden_layers


def test_code_predictor_depth_step_is_bound_once_per_pass(monkeypatch):
    """A pass whose step was not bound must fail, not write and attend over
    the previous step's depth positions."""
    predictor, x = _cpu_predictor(monkeypatch)
    _first_step(predictor, x)
    with pytest.raises(ValueError, match="bind_step"):
        predictor.depth_step(x.clone(), predictor.depth.partials)


def test_code_predictor_attention_keeps_its_depth_kv_when_the_node_binds(monkeypatch):
    """The engine binds the node's resources into every module; the code
    predictor's attention attends through its own ``DepthKV`` regardless."""
    predictor, x = _cpu_predictor(monkeypatch)
    NodeSubmodule.bind_node_resources(predictor, {"attn": object(), "kv": object(), "rope": object()})
    assert all(layer.self_attn.attend is predictor.depth for layer in predictor.model.layers)
    _first_step(predictor, x)


@torch.compiler.disable
def _opaque_launch(*args, **kwargs):
    pass


class _OpaqueKernel:
    """A Triton kernel as Dynamo sees its launch: a call it cannot trace."""

    def __getitem__(self, grid):
        return _opaque_launch


@torch.compiler.disable
def _fake_embed_accumulate(tokens, weight, emb_sum, codes, group, inputs=None, partials=None):
    """``cp_embed_accumulate`` on CPU."""
    codes[:, group] = tokens
    emb = weight[tokens]
    emb_sum.add_(emb)
    return emb if inputs is None else inputs[tokens]


def _depth_loop(monkeypatch, groups=4):
    """A consolidated code predictor of ``groups`` codec groups over the
    attention kernel's opaque launch, and ``(fn, args)``: its depth loop over
    one frame."""
    import mstar.model.components.code_predictor_kernels as kernels

    monkeypatch.setattr(kernels, "_cp_attend_kernel", _OpaqueKernel())
    monkeypatch.setattr(kernels, "cp_embed_accumulate", _fake_embed_accumulate)
    config = _tiny_model_config()
    config.talker.code_predictor.num_code_groups = groups
    predictor = _code_predictor(config)
    predictor.consolidate_stacked_weights()
    bs, hidden = 2, config.talker.hidden_size

    def depth_loop(last_hidden, layer0_codes, layer0_embed):
        return predictor.depth_loop(last_hidden, layer0_codes, layer0_embed, lambda logits: logits.argmax(-1))

    return predictor, depth_loop, (torch.randn(bs, hidden), torch.zeros(bs, dtype=torch.long), torch.randn(bs, hidden))


def test_code_predictor_depth_loop_compiles_no_frame_per_position(monkeypatch, dynamo_counts):
    """The engine compiles a captured forward with static ints, so a compiled
    frame that holds a depth step's ``cache_pos`` recompiles at every depth
    position (and batch bucket) until the recompile limit: a frame of four
    passes over the layers must compile no more frames than one of two."""
    _, fn4, args4 = _depth_loop(monkeypatch, groups=5)
    _, fn2, args2 = _depth_loop(monkeypatch, groups=3)
    assert dynamo_counts(fn4, *args4).compiles == dynamo_counts(fn2, *args2).compiles


class _IdentityNorm(torch.nn.Module):
    """A CPU stand-in for the FlashInfer RMSNorm, fused residual add included:
    like FlashInfer's, the add updates the residual stream in place."""

    def forward(self, hidden_states):
        return hidden_states.clone()

    def forward_residual(self, hidden_states, residual, comm_group=None):
        if residual is None:
            return hidden_states.clone(), hidden_states
        residual.add_(hidden_states)
        return residual.clone(), residual


class _HalveAttention(torch.nn.Module):
    """Stands in for the paged attention: the residual stream is what's under test."""

    def __init__(self):
        super().__init__()
        self.attend = SimpleNamespace(bind_step=lambda label: None, set_layer_idx=lambda idx: None)

    def forward(self, hidden_states):
        return 0.5 * hidden_states


def test_qwen3_tts_talker_leaves_its_input_alone():
    """The fused add + norm writes the residual stream in place, and a replay's
    input is a static buffer: a packed replay never restages the rows past its
    real ones, so a stream started at that input would accumulate into them."""
    config = _tiny_model_config()
    model = Qwen3TTSTalkerModel(config).model
    for layer in model.layers:
        layer.self_attn = _HalveAttention()
        layer.mlp = torch.nn.Identity()
        layer.input_layernorm = _IdentityNorm()
        layer.post_attention_layernorm = _IdentityNorm()
    model.norm = _IdentityNorm()
    embeds = torch.randn(3, config.talker.hidden_size)
    before = embeds.clone()
    with torch.no_grad():
        model(embeds)
    assert torch.equal(embeds, before)


def test_qwen3_tts_talker_declares_the_rope_theta_its_kernel_reads():
    """``Qwen3Attention``'s kernel reads the theta off the declared rope, and the position resource's default is not
    the checkpoint's."""
    model = _make_model()
    position = next(spec for spec in node_resources(model) if spec.resource_key == "talker_pos")
    assert position.config.rope_theta == model.config.talker.rope_theta != PositionConfig(kv_cache="kv").rope_theta


def test_qwen3_tts_per_request_sampler_configs_drive_code_predictor():
    """Residual groups are configured through the code predictor's own sampler
    resource, which the engine opens per-request buffers for."""
    model = _make_model()
    generation = model.config.generation

    default = model.get_request_resource_configs([], [], {})[CODE_PRED_SAMPLER]
    assert default.temperature == generation.subtalker_temperature
    assert default.top_k == generation.subtalker_top_k
    assert default.top_p == generation.subtalker_top_p
    # No penalty on the depth loop.
    assert default.repetition_penalty == 1

    overridden = model.get_request_resource_configs(
        [], [],
        {"code_predictor_temperature": 0.5, "code_predictor_top_k": 3, "code_predictor_top_p": 0.25},
    )[CODE_PRED_SAMPLER]
    assert (overridden.temperature, overridden.top_k, overridden.top_p) == (0.5, 3, 0.25)

    # Greedy is temperature 0; a client do_sample switch is not read.
    greedy = model.get_request_resource_configs(
        [], [], {"code_predictor_temperature": 0.0, "subtalker_dosample": False, "do_sample": False}
    )
    assert greedy[CODE_PRED_SAMPLER].temperature == 0.0
    assert greedy[TALKER_SAMPLER].temperature == generation.temperature

    # Two samplers, one per head; only the Talker's carries a vocab for the
    # repetition penalty (see declare_state).
    configs = sampling_configs(model.get_request_resource_configs([], [], {}), model.declare_state())
    assert set(configs) == {TALKER_SAMPLER, CODE_PRED_SAMPLER}
    specs = {
        spec.resource_key: spec for spec in node_resources(model)
        if isinstance(spec, SamplerSpec)
    }
    assert specs[TALKER_SAMPLER].vocab_size is not None
    assert specs[CODE_PRED_SAMPLER].enable_repetition_penalty is False

    # The conductor seeds each stream; they are seeded independently.
    configs[TALKER_SAMPLER].apply_conductor_config(seed=99)
    assert configs[TALKER_SAMPLER].seed == 99
    assert configs[CODE_PRED_SAMPLER].seed != 99


def test_qwen3_tts_checkpoint_min_p_turns_the_capability_on():
    model = _make_model()
    model._generation_defaults_cache = {
        **model._generation_defaults(), "min_p": 0.05, "code_predictor_min_p": 0.1,
    }
    specs = {
        spec.resource_key: spec for spec in node_resources(model)
        if isinstance(spec, SamplerSpec)
    }
    assert specs[TALKER_SAMPLER].enable_min_p and specs[CODE_PRED_SAMPLER].enable_min_p
    # a plain request takes those defaults and is not refused
    configs = sampling_configs(model.get_request_resource_configs([], [], {}), model.declare_state())
    for key, config in configs.items():
        config.validate(specs[key])
    # without them the capability stays off
    plain = {
        spec.resource_key: spec for spec in node_resources(_make_model())
        if isinstance(spec, SamplerSpec)
    }
    assert not plain[TALKER_SAMPLER].enable_min_p and not plain[CODE_PRED_SAMPLER].enable_min_p



def test_the_reference_audio_encoder_loads_the_flat_mimi_checkpoint(tmp_path):
    """transformers 5.21 made the Mimi submodules qwen-tts' encoder sets to ``None`` read-only and
    nested the encoder half's weights; the encoder still builds and takes the checkpoint's flat names."""
    if importlib.util.find_spec("qwen_tts") is None:
        pytest.skip("qwen-tts optional dependency is not installed")
    from safetensors.torch import save_file
    from transformers import MimiConfig

    from mstar.model.qwen3_tts.components.speaker_encoder import Qwen3TTSSpeakerEncoder
    from mstar.model.qwen3_tts.config import Qwen3TTSSpeakerEncoderConfig
    from mstar.model.qwen3_tts.qwen3_tts_model import Qwen3TTSModel, _load_qwen3_tts_codec_classes

    encoder_config = {
        "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2,
        "num_key_value_heads": 2, "head_dim": 16, "num_filters": 4, "codebook_size": 16, "codebook_dim": 16,
        "num_quantizers": 4, "upsample_groups": 32,
    }
    speaker_config = Qwen3TTSSpeakerEncoderConfig(
        enc_dim=16, enc_channels=(16, 16, 16, 16, 48), enc_se_channels=8, enc_attention_channels=8,
    )
    torch.manual_seed(0)
    _, _, encoder_cls = _load_qwen3_tts_codec_classes()
    reference = encoder_cls(MimiConfig(**encoder_config)).state_dict()
    flat_names = {"encoder.encoder_seanet.": "encoder.", "encoder.encoder_transformer.": "encoder_transformer.",
                  "encoder.downsample.": "downsample."}
    checkpoint = {}
    for name, tensor in reference.items():
        for nested, flat in flat_names.items():
            name = name.replace(nested, flat)
        checkpoint["encoder." + name] = tensor
    (tmp_path / "speech_tokenizer").mkdir()
    save_file(checkpoint, str(tmp_path / "speech_tokenizer" / "model.safetensors"))
    speaker = Qwen3TTSSpeakerEncoder(speaker_config).state_dict()
    save_file({"speaker_encoder." + k: v for k, v in speaker.items()}, str(tmp_path / "model.safetensors"))

    config = SimpleNamespace(
        supports_reference_audio=True, speaker_encoder=speaker_config,
        codec=SimpleNamespace(encoder_config=encoder_config, num_quantizers=4, encode_downsample_rate=1920),
    )
    submodule = Qwen3TTSModel._create_ref_encoder_submodule(
        SimpleNamespace(config=config, local_dir=str(tmp_path)), "cpu",
    )
    loaded = submodule.codec_encoder.state_dict()
    assert loaded.keys() == reference.keys()
    assert all(torch.equal(loaded[name], tensor) for name, tensor in reference.items())


def _tiny_decoder(config, seed: int = 0) -> torch.nn.Module:
    """The real 12 Hz decoder at ``config.codec``'s tiny widths, with weights that say something."""
    if importlib.util.find_spec("qwen_tts") is None:
        pytest.skip("qwen-tts optional dependency is not installed")
    from mstar.model.qwen3_tts.qwen3_tts_model import _load_qwen3_tts_codec_classes

    decoder_config_cls, decoder_cls, _ = _load_qwen3_tts_codec_classes()
    torch.manual_seed(seed)
    decoder = decoder_cls(decoder_config_cls(**config.codec.decoder_kwargs())).eval()
    _randomize_codec(decoder)
    return decoder


def _tiny_codec(config=None) -> CodecSubmodule:
    config = config or _tiny_model_config()
    return CodecSubmodule(_tiny_decoder(config), config)


class _CodecDriver:
    """The codec node with its state pools, driven as the engine drives a step:
    declare, admit, plan, preprocess, forward, ``after_forward``, commit,
    postprocess. ``captured`` runs a step as a replay does: padded to the
    smallest of ``buckets`` that fits it, the padding rows on the pools' sinks.
    A stream is ingested once, on its first step, and ``remove`` ends it, as the
    worker does. With the watermark on, ``runners`` are its captures, and
    ``watermark`` replaces the declared Value of its caches."""

    BUCKETS = (1, 2, 4, 8)

    def __init__(
        self, submodule: CodecSubmodule, max_slots: int = 8, runners=None, watermark=None,
        buckets: tuple[int, ...] = BUCKETS,
    ):
        from mstar.engine.resources.base import EngineResourceInfo
        from mstar.engine.resources.recurrent.pool import RecurrentStatePool
        from mstar.engine.resources.runner import StepRunner
        from mstar.engine.state import Value
        from mstar.engine.state.adapters import build_handle, build_specs
        from mstar.model.qwen3_tts.components.incremental_codec import codec_state_entry

        self.node = submodule
        entry = codec_state_entry(submodule.config.codec, torch.float32)
        arrays = [Value(CODEC_STATE, nodes={"Codec"}, layers={0}, entry=entry)]
        if submodule.watermarker is not None:
            caches = Entry({"caches": TensorType((submodule.watermarker.cache_size,), dtype=torch.float32)})
            arrays.append(watermark or Value(WATERMARK_STATE, nodes={"Codec"}, layers={0}, entry=caches))
        info = EngineResourceInfo(device=torch.device("cpu"))
        self.pools, handles = {}, {}
        for array in arrays:
            (spec,) = build_specs([array], kernel_settings={array.name: {"max_slots": max_slots}})
            pool = self.pools[array.name] = RecurrentStatePool.build(spec, info)
            handles[array.name] = build_handle(array, {array.name: pool}, _resolve([array], StateSetup()))
        self.pool = self.pools[CODEC_STATE]
        self.runner = StepRunner(self.pools)
        self.node.bind_node_state(handles)
        self.runners = runners or {}
        self.streams: set[str] = set()
        self.buckets = buckets

    def remove(self, rid: str) -> None:
        for pool in self.pools.values():
            pool.remove_request(rid)
        self.streams.discard(rid)

    def step(
        self, items: dict[str, ARNodeInputs], captured: bool = False, single: bool = False, postprocess: bool = True,
    ) -> dict:
        from mstar.engine.resources.step import BucketKey, SlotLease

        rids, inputs = list(items), list(items.values())
        ctx = StepContext(request_ids=tuple(rids), graph_walk="codec_chunk", slot=0, capture=False)
        rows = list(rids)
        if captured:
            bs = next(b for b in self.buckets if b >= len(rids))
            rows += [f"pad{i}" for i in range(bs - len(rids))]
            width = max(self.node._row_bucket(item) for item in inputs)
            ctx.slot_lease = SlotLease(slot=0, bucket=BucketKey("codec_chunk", bs, bs, width))
            ctx.set_padded_rids(tuple(rows))
            inputs = inputs + [inputs[0]] * (bs - len(rids))
        for rid in rids:
            if rid not in self.streams:
                for pool in self.pools.values():
                    pool.ingest_request(rid)
                self.streams.add(rid)
        step = engine_step(self.node, "codec_chunk", rows, inputs)
        step.set_ctx(ctx)
        assert self.runner.admit(step).ok
        self.runner.plan(step)
        engine_inputs = ModelInputsFromEngine(request_ids=rows, per_request_info={}, resources={}, step=step)
        packed = self.node.preprocess("codec_chunk", engine_inputs, inputs)
        step.begin_calls()
        with torch.no_grad():
            forward = self.node.forward if single else self.node.forward_batched
            raw = forward("codec_chunk", engine_inputs, **packed)
            self.node.after_forward(raw, {rid: None for rid in rids}, inputs[:len(rids)], self.runners)
        step.check_calls()
        step.end_calls()
        self.runner.commit(step)
        audio = raw.row_outputs["audio_chunk"]
        out = {}
        for i, rid in enumerate(rids):
            out[rid] = {"audio_chunk": [audio[i]]}   # the engine's per-row views
            if postprocess:
                self.node.postprocess(rid, None, out[rid], inputs=items[rid])
        return out


def test_qwen3_tts_codec_trims_reported_context_audio():
    submodule = _tiny_codec()
    # the ramp's chunk (1 frame), then 3 new frames a chunk: no chunk repeats a frame
    assert submodule.windows == [1, 3] and submodule.max_window == 3

    first = {"audio_chunk": [torch.arange(12)]}
    submodule.postprocess("request", None, first, inputs=_geometry(frames=3, context=0))
    assert first["audio_chunk"][0].tolist() == list(range(12))

    # A clone's first chunk leads with reference frames: their audio is dropped.
    # The geometry travels with the pass's inputs.
    clone = {"audio_chunk": [torch.arange(12)]}
    submodule.postprocess("request", None, clone, inputs=_geometry(frames=3, context=2))
    assert clone["audio_chunk"][0].tolist() == list(range(8, 12))

    # Padding frames of a bucket never reach the client.
    padded = {"audio_chunk": [torch.arange(12)]}
    submodule.postprocess("request", None, padded, inputs=_geometry(frames=2, context=0))
    assert padded["audio_chunk"][0].tolist() == list(range(8))


def _geometry(frames: int, context: int) -> ARNodeInputs:
    return ARNodeInputs(kwargs={"frames": frames, "context": context})


def test_qwen3_tts_codec_postprocess_uses_its_own_pass_geometry():
    """Speculative scheduling prepares a request's next chunk before the
    current one is postprocessed; the trim must follow the pass, not the
    request's latest state."""
    submodule = _tiny_codec()   # upsample 4, widths [1, 3]
    fwd_info = SimpleNamespace(request_id="request", rid_handle="request")

    def prepare(codes, context):
        chunk = StreamChunkInfo(
            start_offset=0, context_items=context, num_items=codes.shape[0], is_final=False,
        )
        return submodule.prepare_inputs(
            "codec_chunk", fwd_info, {"codec_tokens": [codes]},
            input_metadata=InputMetadata(stream_chunks={"codec_tokens": chunk}),
        )

    first = prepare(torch.ones(3, 4, dtype=torch.long), 2)   # a clone's first chunk
    second = prepare(torch.ones(1, 4, dtype=torch.long), 0)
    assert (first.kwargs, second.kwargs) == (
        {"frames": 3, "bucket": 3, "context": 2, "is_final": False},
        {"frames": 1, "bucket": 1, "context": 0, "is_final": False},
    )

    out_first = {"audio_chunk": [torch.arange(12)]}
    submodule.postprocess("request", None, out_first, inputs=first)
    assert out_first["audio_chunk"][0].tolist() == list(range(8, 12))
    out_second = {"audio_chunk": [torch.arange(4)]}
    submodule.postprocess("request", None, out_second, inputs=second)
    assert out_second["audio_chunk"][0].tolist() == [0, 1, 2, 3]


def _watermarked_model() -> Qwen3TTSModel:
    pytest.importorskip("audioseal")
    from mstar.model.audio_watermark import watermark_geometry

    model = _make_model()
    model.audio_watermark = AudioWatermarkConfig(enabled=True, message=0xBEEF)
    model.watermark_geometry = watermark_geometry(model.audio_watermark)
    return model


def _watermark_codec_config() -> Qwen3TTSModelConfig:
    """The tiny model with a codec of 320 samples a frame, whole generator frames as Qwen3-TTS's 1,920 are: a ramp
    of 1 and 3 frames, then 4."""
    config = _tiny_model_config()
    config.codec = _tiny_codec_config(
        upsample_rates=(8, 10), upsampling_ratios=(2, 2), decode_upsample_rate=320,
        chunk_schedule=(1, 3), chunk_frames=4,
    )
    return config


def _watermark_codec(config, watermark: bool = True) -> CodecSubmodule:
    from test_audio_watermark import _watermarker

    watermarker = _watermarker(message=0xBEEF) if watermark else None
    return CodecSubmodule(_tiny_decoder(config), config, watermarker=watermarker)


def _stream_codec(driver: _CodecDriver, frames: dict[str, torch.Tensor], captured: bool = False) -> dict[str, list]:
    """Each stream's frames through the codec chunk by chunk, as the Talker streams them: the emitted chunks."""
    codec = driver.node.config.codec
    streams = {}
    for rid, items in frames.items():
        stream = StreamBuffer(request_id=rid, edge_name="codec_tokens", from_partition="Talker",
                              policy=ScheduledLeftContextChunkPolicy(codec.chunk_schedule, codec.chunk_frames, 0))
        for i in range(items.shape[0]):
            stream.pre_read_register(f"t{i}")
            stream.put(f"t{i}", items[i])
        stream.signal_done(items.shape[0])
        streams[rid] = stream
    audio = {rid: [] for rid in frames}
    while streams:
        items = {}
        for rid, stream in list(streams.items()):
            if not stream.has_chunk_ready():
                del streams[rid]
                continue
            chunk = stream.pop_chunk()
            data = chunk.data["data"]
            item = driver.node.prepare_inputs(
                "codec_chunk", SimpleNamespace(request_id=rid, rid_handle=rid),
                {"codec_tokens": [] if data is None else [data.reshape(-1, 4)]},
                input_metadata=InputMetadata(stream_chunks={"codec_tokens": chunk.info}),
            )
            if item is not None:
                items[rid] = item
            if chunk.is_final:
                del streams[rid]
        if items:
            for rid, out in driver.step(items, captured=captured).items():
                audio[rid].append(out["audio_chunk"][0].clone())
    return audio


def test_qwen3_tts_watermark_runs_inside_the_codec_step():
    """With the watermark on, the graph and the partitions are the watermark-off ones, and the stream state is a Value
    of the generator's size on the Codec, which its step reads and writes after the forward. The stock config
    validates as it is."""
    from mstar.engine.state import ArrayStep, Value
    from mstar.graph.base import GraphEdge
    from mstar.graph.special_destinations import EMIT_TO_CLIENT
    from mstar.validation import validate_deployment

    model = _watermarked_model()
    (emit,) = model.get_graph_walk_graphs()["codec_chunk"].outputs
    assert type(emit) is GraphEdge and emit.next_node == EMIT_TO_CLIENT
    assert [part.name for part in model.get_partitions()] == ["Talker", "Codec"]
    (state,) = [a for a in model.declare_state() if a.name == WATERMARK_STATE]
    assert state == Value(
        WATERMARK_STATE, nodes={"Codec"}, layers={0},
        entry=Entry({"caches": TensorType((model.watermark_geometry.cache_size,), dtype=torch.float32)}),
    )
    assert model.kernel_settings()[WATERMARK_STATE] == {"max_slots_of": CODEC_STATE}
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    validate_deployment(model, config, str(CONFIG_PATH))

    codec_config = _watermark_codec_config()
    for watermark in (True, False):
        codec = _watermark_codec(codec_config, watermark)
        item = ARNodeInputs(tensor_inputs={"codec_tokens": torch.zeros(1, 4, dtype=torch.long)}, kwargs={"bucket": 1})
        state = codec.declare_step("codec_chunk", ["a"], [item]).state
        assert state.get(WATERMARK_STATE) == (ArrayStep(eager_add=True) if watermark else None)


_FROM_PAGES = {"max_slots_of": "talker_kv"}


@pytest.mark.parametrize("resources, slots", [
    ({}, Qwen3TTSModel.MAX_CODEC_STREAMS + 1),
    ({CODEC_STATE: {"max_slots": 65}}, 65),
    ({"talker_kv": {"max_num_pages": 64}, CODEC_STATE: _FROM_PAGES, WATERMARK_STATE: _FROM_PAGES}, 65),
], ids=["default", "the_codec_s", "another_pool_s"])
def test_qwen3_tts_watermark_pool_takes_the_codec_pools_size(resources, slots):
    """Every codec step reads and writes both pools for each row, so a config that sizes the codec's sizes both. One
    that sizes the codec's from another pool names that pool for both, since a size comes from a pool sized on its
    own."""
    specs = {spec.resource_key: spec for spec in node_resources(_watermarked_model())}
    apply_yaml_overrides(list(specs.values()), {"resources": resources})
    assert specs[WATERMARK_STATE].config.max_slots == specs[CODEC_STATE].config.max_slots == slots
    if CODEC_STATE in resources and WATERMARK_STATE in resources:
        specs = {spec.resource_key: spec for spec in node_resources(_watermarked_model())}
        with pytest.raises(ValueError, match="max_slots_of names 'codec_state', which takes its own size from"):
            apply_yaml_overrides(list(specs.values()), {"resources": {CODEC_STATE: resources[CODEC_STATE]}})


def test_qwen3_tts_watermark_refuses_a_codec_frame_it_would_split(monkeypatch):
    """The tiny codec's 4-sample frames aren't whole 320-sample generator frames, so a stream would carry a partial
    frame from one chunk to the next, which its caches don't hold: refused when the model is built."""
    pytest.importorskip("audioseal")
    monkeypatch.setattr(qwen3_tts_model, "_resolve_model_metadata", lambda *args: "unused")
    monkeypatch.setattr(Qwen3TTSModelConfig, "from_pretrained", classmethod(lambda cls, path: _tiny_model_config()))
    with pytest.raises(ValueError, match="320 samples, which don't divide the codec's 4 samples per frame"):
        Qwen3TTSModel("tiny", audio_watermark={"enabled": True})


@pytest.mark.parametrize("captured", [False, True])
def test_qwen3_tts_codec_watermarks_each_stream_like_the_whole_utterance(captured):
    """Two streams through the codec chunk by chunk, starting together and ending on remainders, each against the
    offline watermark of its unmarked audio: the marking inside the step, with the caches in the Value, gives one
    stream's mark per stream. ``captured`` pads every step to a bucket of 4, whose padding rows keep their caches."""
    config = _watermark_codec_config()
    frames = {rid: torch.randint(0, 32, (n, 4), generator=torch.Generator().manual_seed(n)) for rid, n in
              (("a", 11), ("b", 6))}
    plain = _stream_codec(_CodecDriver(_watermark_codec(config, watermark=False), buckets=(4,)), frames, captured)
    codec = _watermark_codec(config)
    marked = _stream_codec(_CodecDriver(codec, buckets=(4,)), frames, captured)
    for rid in frames:
        unmarked, got = torch.cat(plain[rid]), torch.cat(marked[rid])
        assert unmarked.float().std() > 1000, "a real signal, not silence or clipping"
        expected = (codec.watermarker.offline(unmarked.float() / 32767).clamp(-1, 1) * 32767).to(torch.int16)
        assert not torch.equal(got, unmarked), "the stream went out unmarked"
        assert got.shape == expected.shape and (got.int() - expected.int()).abs().max() <= 1, rid


def test_qwen3_tts_codec_watermark_replays_its_captures_like_the_eager_calls():
    """With the captures, each step's chunks of one length replay one capture, and the samples are the eager ones."""
    from test_audio_watermark import _ReplayingRunner

    config = _watermark_codec_config()
    frames = {rid: torch.randint(0, 32, (n, 4), generator=torch.Generator().manual_seed(n)) for rid, n in
              (("a", 11), ("b", 6))}
    eager = _stream_codec(_CodecDriver(_watermark_codec(config)), frames)
    codec = _watermark_codec(config)
    configs = codec.get_piecewise_accelerator_graph_configs(torch.device("cpu"), torch.float32)
    runners = {label: _ReplayingRunner(c, [1, 2, 4]) for label, c in configs.items()}
    replayed = _stream_codec(_CodecDriver(codec, runners=runners), frames)
    for rid in frames:
        want, got = torch.cat(eager[rid]), torch.cat(replayed[rid])
        assert got.shape == want.shape and (got.int() - want.int()).abs().max() <= 1, rid
    assert runners[codec.watermarker.capture_label(320)].calls == [(2, 2)], "both streams' first chunks in one replay"


def test_qwen3_tts_codec_captures_each_watermark_chunk_length():
    config = _watermark_codec_config()
    configs = _watermark_codec(config).get_piecewise_accelerator_graph_configs(torch.device("cpu"), torch.float32)
    assert sorted(configs) == sorted(f"watermark_{f * 320}" for f in (1, 3, 4))
    assert all(c.capture_batch_sizes == CodecSubmodule.WATERMARK_BATCH_SIZES for c in configs.values())


def test_qwen3_tts_watermark_state_of_another_size_is_refused_at_load():
    """The declaration sizes the caches from the generator's card, and the codec's start is the built generator's
    fresh caches: a size that differs fails the bind."""
    from mstar.engine.state import Value

    codec = _watermark_codec(_watermark_codec_config())
    caches = TensorType((codec.watermarker.cache_size + 1,), dtype=torch.float32)
    array = Value(WATERMARK_STATE, nodes={"Codec"}, layers={0}, entry=Entry({"caches": caches}))
    with pytest.raises(ValueError, match="start of field 'caches'"):
        _CodecDriver(codec, watermark=array)


def test_qwen3_tts_clone_reference_tail_is_the_first_windows_context():
    """A clone's stream leads with reference frames: primed as context, they
    ride the first chunk only (more of them than later chunks carry, which is
    none), and the codec trims their audio."""
    config = _tiny_model_config()   # upsample 4, schedule (1,), chunk 3, clone lead 2
    codec = config.codec
    stream = StreamBuffer(
        request_id="clone", edge_name="codec_tokens", from_partition="Talker",
        policy=ScheduledLeftContextChunkPolicy(codec.chunk_schedule, codec.chunk_frames, 0),
    )
    stream.prime_context(2)
    for i in range(2 + 4):   # two reference frames, then generated frames 2..5
        stream.pre_read_register(f"t{i}")
        stream.put(f"t{i}", torch.full((4,), i))
    first = stream.pop_chunk()
    assert (first.context_items, first.num_items) == (2, 3)   # [r0, r1 | f2]

    submodule = _tiny_codec(config)
    prepared = submodule.prepare_inputs(
        "codec_chunk", SimpleNamespace(request_id="clone", rid_handle="clone"),
        {"codec_tokens": [first.data["data"]]},
        input_metadata=InputMetadata(stream_chunks={"codec_tokens": first.info}),
    )
    out = {"audio_chunk": [torch.arange(12)]}
    submodule.postprocess("clone", None, out, inputs=prepared)
    assert out["audio_chunk"][0].tolist() == [8, 9, 10, 11]   # only f2's audio

    second = stream.pop_chunk()
    assert (second.context_items, second.num_items) == (0, 3)   # [f3, f4, f5]
    assert second.data["data"][:, 0].tolist() == [3, 4, 5]

    # Base captures the width of a full reference tail's first chunk as well.
    base_config = _tiny_model_config()
    base_config.tts_model_type = "base"
    base_config.codec = _tiny_codec_config(chunk_schedule=(1,), chunk_frames=3, clone_lead_frames=4)
    assert _tiny_codec(base_config).windows == [1, 3, 5]


def _randomize_codec(decoder: torch.nn.Module) -> None:
    """Weights that make a fresh decoder say something: as built, its codebooks
    and biases are zero and it outputs silence, which every comparison passes."""
    with torch.no_grad():
        for name, param in decoder.named_parameters():
            param.normal_(std=0.3 if name.endswith(("alpha", "beta")) else 0.1)
        for name, buffer in decoder.named_buffers():
            if name.endswith("cluster_usage"):
                buffer.fill_(1.0)
            elif name.endswith("embedding_sum"):
                buffer.normal_()


def _tiny_codec_config(**overrides) -> Qwen3TTSCodecConfig:
    """A small real 12 Hz decoder geometry (4 samples per frame)."""
    values = dict(
        num_quantizers=4, codebook_size=64, codebook_dim=16, latent_dim=32, hidden_size=32,
        intermediate_size=64, head_dim=16, num_attention_heads=2, num_key_value_heads=2,
        num_hidden_layers=2, sliding_window=40, decoder_dim=32, upsample_rates=(2,),
        upsampling_ratios=(2,), decode_upsample_rate=4, chunk_schedule=(4,), chunk_frames=4,
    )
    values.update(overrides)
    return Qwen3TTSCodecConfig(**values)


@pytest.mark.parametrize("captured", [False, True])
def test_qwen3_tts_streamed_codec_audio_matches_one_whole_decode(captured):
    """Streams decoded chunk by chunk from the state pool (StreamBuffer and
    policy -> prepare / declare / preprocess / forward / commit / postprocess,
    batched together, a clone's reference lead included) emit what decoding
    each stream's frames in one call gives. ``captured`` pads every step to a
    batch bucket, as a replay does."""
    config = _tiny_model_config()
    config.tts_model_type = "base"   # clone lead widths too
    config.codec = _tiny_codec_config(chunk_schedule=(1, 3, 8, 20, 5), chunk_frames=6, clone_lead_frames=5)
    decoder = _tiny_decoder(config)
    reference = copy.deepcopy(decoder)
    submodule = CodecSubmodule(decoder, config)
    names = {type(m).__name__ for m in submodule.decoder.modules()}
    assert "FusedSnakeBeta" in names and "SnakeBeta" not in names
    driver = _CodecDriver(submodule)
    up = submodule.total_upsample
    codec = config.codec
    eos = config.talker.codec_eos_token_id

    lengths, leads = {"a": 60, "b": 37, "c": 9}, {"a": 0, "b": 0, "c": 3}
    frames = {rid: torch.randint(0, 32, (n, 4)) for rid, n in lengths.items()}   # below the codec EOS (35)
    streams = {}
    for rid in lengths:
        stream = StreamBuffer(request_id=rid, edge_name="codec_tokens", from_partition="Talker",
                              policy=ScheduledLeftContextChunkPolicy(codec.chunk_schedule, codec.chunk_frames, 0))
        if leads[rid]:
            stream.prime_context(leads[rid])
        items = frames[rid]   # the Talker withholds its EOS frame (TokenStop.withhold)
        for i in range(items.shape[0]):
            stream.pre_read_register(f"t{i}")
            stream.put(f"t{i}", items[i])
        stream.signal_done(items.shape[0])
        streams[rid] = stream
    audio = {rid: [] for rid in lengths}
    while streams:
        items = {}
        for rid, stream in list(streams.items()):
            if not stream.has_chunk_ready():
                del streams[rid]
                continue
            chunk = stream.pop_chunk()
            data = chunk.data["data"]
            item = submodule.prepare_inputs(
                "codec_chunk", SimpleNamespace(request_id=rid, rid_handle=rid),
                {"codec_tokens": [] if data is None else [data.reshape(-1, 4)]},
                input_metadata=InputMetadata(stream_chunks={"codec_tokens": chunk.info}),
            )
            # a drained stream's frameless final flush is declined: no step, no audio
            assert (item is None) == (data is None)
            if item is not None:
                items[rid] = item
            if chunk.is_final:
                del streams[rid]
        if items:
            for rid, out in driver.step(items, captured=captured).items():
                audio[rid].append(out["audio_chunk"][0])
    with torch.no_grad():
        for rid in lengths:
            whole = reference(frames[rid].t()[None]).clamp(-1, 1)[0, 0, leads[rid] * up:]
            expected = (whole * 32767).to(torch.int16)
            got = torch.cat(audio[rid])
            assert expected.float().std() > 1000   # a real signal, not silence or clipping
            assert got.shape == expected.shape, (rid, got.shape, expected.shape)
            assert (got.int() - expected.int()).abs().max().item() <= 1, rid


def test_qwen3_tts_codec_state_is_the_declared_pool_and_released_with_the_request():
    """The decoder's state fields are the ones the model declares for the
    codec node (built before any weights load), and a finished stream's slot
    goes back zeroed: a new stream on it decodes as a fresh one."""
    config = _tiny_model_config()
    submodule = _tiny_codec(config)
    from mstar.model.qwen3_tts.components.incremental_codec import codec_state_entry

    assert submodule.incremental.state_entry() == codec_state_entry(config.codec, torch.float32)
    driver = _CodecDriver(submodule, max_slots=2)   # one usable slot: the second stream reuses it

    def first_chunk(rid, codes):
        item = submodule.prepare_inputs("codec_chunk", SimpleNamespace(request_id=rid, rid_handle=rid),
                                        {"codec_tokens": [codes]})
        return driver.step({rid: item})[rid]["audio_chunk"][0]

    codes = torch.randint(0, 32, (3, 4))
    fresh = first_chunk("a", codes)
    first_chunk("a", torch.randint(0, 32, (3, 4)))   # a's state moves on
    driver.remove("a")
    assert torch.equal(first_chunk("b", codes), fresh)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fused kernel runs on CUDA")
def test_qwen3_tts_fused_snake_matches_the_reference_activation():
    from mstar.model.qwen3_tts.components.snake import FusedSnakeBeta

    snake = SimpleNamespace(
        alpha=torch.randn(6) * 0.3, beta=torch.randn(6) * 0.3, no_div_by_zero=1e-9,
    )
    fused = FusedSnakeBeta(snake).cuda()
    # large activations too, where an approximate hardware sine drifts from torch.sin
    scale = torch.tensor([1.0, 1.0, 1.0, 50.0, 50.0, 300.0], device="cuda")[:, None]
    x = torch.randn(3, 6, 1000, device="cuda") * scale
    alpha = torch.exp(snake.alpha).cuda()[None, :, None]
    beta = torch.exp(snake.beta).cuda()[None, :, None]
    expected = x + (1.0 / (beta + snake.no_div_by_zero)) * torch.pow(torch.sin(x * alpha), 2)
    torch.testing.assert_close(fused(x), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fused kernel runs on CUDA")
def test_qwen3_tts_fused_snake_channels_last_matches_the_contiguous_form():
    from mstar.model.qwen3_tts.components.snake import FusedSnakeBeta

    snake = SimpleNamespace(
        alpha=torch.randn(6) * 0.3, beta=torch.randn(6) * 0.3, no_div_by_zero=1e-9,
    )
    fused = FusedSnakeBeta(snake).cuda()
    # large activations too, where an approximate hardware sine drifts from torch.sin
    scale = torch.tensor([1.0, 1.0, 1.0, 50.0, 50.0, 300.0], device="cuda")[:, None]
    x = torch.randn(3, 6, 1000, device="cuda") * scale
    channels_last = fused(x.unsqueeze(2).contiguous(memory_format=torch.channels_last))
    assert channels_last.is_contiguous(memory_format=torch.channels_last)
    assert torch.equal(channels_last.squeeze(2), fused(x))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fused kernel runs on CUDA")
def test_qwen3_tts_fused_snake_reads_a_4d_input_in_any_layout():
    from mstar.model.qwen3_tts.components.snake import FusedSnakeBeta

    snake = SimpleNamespace(
        alpha=torch.randn(6) * 0.3, beta=torch.randn(6) * 0.3, no_div_by_zero=1e-9,
    )
    fused = FusedSnakeBeta(snake).cuda()
    x = torch.randn(3, 6, 1000, device="cuda")
    want = fused(x).unsqueeze(2)
    assert torch.equal(fused(x.unsqueeze(2)), want)
    strided = x.unsqueeze(2).contiguous(memory_format=torch.channels_last)[..., ::2]
    assert not strided.is_contiguous(memory_format=torch.channels_last)
    assert torch.equal(fused(strided), want[..., ::2])


def test_qwen3_tts_codec_takes_every_item_as_a_frame_and_pads_to_capture_shape():
    config = _tiny_model_config()
    submodule = _tiny_codec(config)
    codes = torch.tensor([
        [1, 2, 3, 4],
        [5, 6, 7, 8],
        [9, 10, 11, 12],
    ])

    prepared = submodule.prepare_inputs(
        "codec_chunk",
        SimpleNamespace(request_id="request", rid_handle="request"),
        {"codec_tokens": [codes]},
        input_metadata=InputMetadata(stream_chunks={"codec_tokens": StreamChunkInfo(
            start_offset=1, context_items=1, num_items=3, is_final=True,
        )}),
    )

    # Three frames take the smallest captured width (3), the one
    # `cg_key_info` picks from the chunk info alone; preprocess lays the
    # batch out as [B, quantizers, width].
    assert prepared.tensor_inputs["codec_tokens"].tolist() == codes.tolist()
    assert prepared.kwargs == {"frames": 3, "bucket": 3, "context": 1, "is_final": True}
    packed = submodule.preprocess(
        "codec_chunk", ModelInputsFromEngine(request_ids=[], per_request_info={}), [prepared],
    )["codec_tokens"]
    assert packed.shape == (1, 4, 3)
    assert packed[0].t().tolist() == codes.tolist()
    assert submodule.cg_key_info("codec_chunk", {"request": None}, {
        "request": InputMetadata(stream_chunks={"codec_tokens": StreamChunkInfo(1, 1, 3, True)}),
    }) == 3

    # A single frame lands in the first ramp bucket; too many frames is an error.
    one = submodule.prepare_inputs(
        "codec_chunk", SimpleNamespace(request_id="one", rid_handle="one"), {"codec_tokens": [codes[:1]]},
    )
    assert one.tensor_inputs["codec_tokens"].shape == (1, 4) and one.kwargs["bucket"] == 1
    with pytest.raises(ValueError, match="maximum is 3"):
        submodule.prepare_inputs(
            "codec_chunk", SimpleNamespace(request_id="big", rid_handle="big"),
            {"codec_tokens": [torch.ones(4, 4, dtype=torch.long)]},
        )


def test_qwen3_tts_streaming_policy_ramps_and_flushes_only_new_tail_audio():
    config = _tiny_model_config()
    stream = StreamBuffer(
        request_id="request",
        edge_name="codec_tokens",
        from_partition="Talker",
        policy=ScheduledLeftContextChunkPolicy(
            schedule=config.codec.chunk_schedule, chunk=config.codec.chunk_frames, left_context=0,
        ),
    )
    chunks = []
    for i in range(5):
        tensor_id = str(i)
        stream.pre_read_register(tensor_id)
        stream.put(tensor_id, torch.tensor([i]))
        while stream.has_chunk_ready():
            chunks.append(stream.pop_chunk())
    # First audio after a single frame, then 3 new frames; no frame repeats.
    assert [c.data["data"].flatten().tolist() for c in chunks] == [[0], [1, 2, 3]]
    assert [c.context_items for c in chunks] == [0, 0]

    stream.signal_done()
    assert stream.has_chunk_ready()
    tail = stream.pop_chunk()
    assert tail.data["data"].flatten().tolist() == [4]
    assert (tail.context_items, tail.is_final) == (0, True)

    # The tail takes the 1-frame bucket and the codec emits all of it.
    codec = _tiny_codec(config)
    prepared = codec.prepare_inputs(
        "codec_chunk", SimpleNamespace(request_id="request", rid_handle="request"),
        {"codec_tokens": [tail.data["data"].view(1, 1).expand(1, 4)]},
        input_metadata=InputMetadata(stream_chunks={"codec_tokens": tail.info}),
    )
    assert prepared.tensor_inputs["codec_tokens"].shape == (1, 4) and prepared.kwargs["bucket"] == 1
    outputs = {"audio_chunk": [torch.arange(4)]}
    codec.postprocess("request", None, outputs, inputs=prepared)
    assert outputs["audio_chunk"][0].tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize("num_frames", [0, 1, 2, 3, 4, 5, 6, 7, 8])
def test_qwen3_tts_codec_stream_carries_no_eos_and_ends_on_the_last_frames(num_frames, monkeypatch):
    """The Talker's stop check withholds its EOS frame, so the codec's windows
    hold only frames and each frame's audio comes out once. The final chunk
    carries the last frames; when the stream's first frame was EOS it carries
    none, and the codec declines it before building any tensor."""
    config = _tiny_model_config()
    talker = TalkerSubmodule(Qwen3TTSTalkerModel(config), _code_predictor(config), config)
    info = SimpleNamespace(
        graph_walk="talker_decode", max_tokens=8192,
        resource_configs={TALKER_SAMPLER: SimpleNamespace(ignore_eos=False)},
    )
    eos = config.talker.codec_eos_token_id
    codec_config = config.codec
    stream = StreamBuffer(
        request_id="r", edge_name="codec_tokens", from_partition="Talker",
        policy=ScheduledLeftContextChunkPolicy(
            codec_config.chunk_schedule, codec_config.chunk_frames, 0,
        ),
    )
    for i, token in enumerate([*range(1, num_frames + 1), eos]):
        frame = torch.tensor([token, 1, 2, 3])
        result = talker.check_stop("r", info, {"layer0_codes": [torch.tensor(token)], "codec_tokens": [frame]})
        if isinstance(result, StopCheck) and "codec_tokens" in result.withheld:
            continue
        stream.pre_read_register(f"t{i}")
        stream.put(f"t{i}", frame)
    assert result == StopCheck({"talker_decode_loop"}, ("codec_tokens",))
    stream.signal_done(num_frames)

    codec = _tiny_codec(config)
    driver = _CodecDriver(codec)
    if num_frames == 0:
        def no_device():
            raise AssertionError("the codec built a device tensor")
        monkeypatch.setattr(codec, "get_device", no_device)
    fwd = SimpleNamespace(request_id="r", rid_handle="r")
    windows, declined = [], False
    while stream.has_chunk_ready():
        chunk = stream.pop_chunk()
        data = chunk.data["data"]
        # an empty chunk reaches the node as an edge with no tensors
        inputs = {"codec_tokens": [data.reshape(-1, 4)]} if data is not None else {}
        item = codec.prepare_inputs(
            "codec_chunk", fwd, inputs, input_metadata=InputMetadata(stream_chunks={"codec_tokens": chunk.info}),
        )
        if item is None:   # declined: no forward, and the stream still ends
            assert chunk.is_final and chunk.num_items == chunk.context_items
            windows.append((chunk.info, 0))
            declined = True
            continue
        assert item.kwargs["frames"] == chunk.num_items
        assert (item.tensor_inputs["codec_tokens"][:chunk.num_items, 0] != eos).all()
        row = driver.step({"r": item})["r"]
        windows.append((chunk.info, row["audio_chunk"][0].numel()))

    final, final_samples = windows[-1]
    assert final.is_final
    assert sum(samples for _, samples in windows) == num_frames * codec.total_upsample
    assert final_samples == (final.num_items - final.context_items) * codec.total_upsample
    assert declined == (final_samples == 0) == (num_frames == 0)
    if num_frames == 0:
        assert windows == [(StreamChunkInfo(0, 0, 0, True), 0)]


def test_qwen3_tts_codec_batches_and_declares_accelerator_graphs():
    submodule = _tiny_codec()   # widths [1, 3]
    model_inputs = [
        ARNodeInputs(tensor_inputs={"codec_tokens": torch.zeros(3, 4, dtype=torch.long)})
        for _ in range(2)
    ]
    batch = ExecutingBatch(
        node_name="Codec",
        step_context=_step_context("codec_chunk", ["a", "b"]),
        per_request_input_tensors={},
        per_request_info={},
    )

    assert submodule.can_batch(batch, model_inputs)
    packed = submodule.preprocess(
        "codec_chunk",
        ModelInputsFromEngine(request_ids=["a", "b"], per_request_info={}),
        model_inputs,
    )
    assert packed["codec_tokens"].shape == (2, 4, 3)
    assert packed["lengths"].tolist() == [3, 3]   # inputs without geometry (capture) are full rows
    # Every row reads and writes its stream's state; the step's key is its widest bucket.
    step = submodule.declare_step("codec_chunk", ["a", "b"], model_inputs)
    assert set(step.state) == {CODEC_STATE} and step.cg_key_info == 3
    assert [seg.request_id for seg in step.segments] == ["a", "b"]
    # One capture per chunk width, keyed by the width.
    graph_configs = submodule.get_accelerator_graph_configs(torch.device("cpu"))
    assert [c.additional_key_info for c in graph_configs] == [1, 3]
    for graph_config in graph_configs:
        assert graph_config.capture_graph_walk == "codec_chunk"
        assert set(graph_config.replay_graph_walks) == {"codec_chunk"}
        assert graph_config.capture_batch_sizes == [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 28, 32]
        assert graph_config.single_request_inputs.tensor_inputs["codec_tokens"].shape == (
            graph_config.additional_key_info, 4,
        )
    assert submodule.max_batch_size("codec_chunk") == 32
    # The batch's capture key is the bucket its requests pad to, read off the
    # stream chunk info before prepare_inputs. A row without it gives none.
    def chunks(num_items):
        return InputMetadata(stream_chunks={"codec_tokens": StreamChunkInfo(
            start_offset=0, context_items=0, num_items=num_items, is_final=False,
        )})

    infos = {"a": None, "b": None}
    assert submodule.cg_key_info("codec_chunk", infos, {"a": chunks(2), "b": chunks(3)}) == 3
    assert submodule.cg_key_info("codec_chunk", infos, {"a": chunks(1), "b": chunks(3)}) == 3
    assert submodule.cg_key_info("codec_chunk", {"a": None, "b": None}) is None
    assert submodule.cg_key_info("codec_chunk", infos, {"b": chunks(3)}) == 3

    mixed = model_inputs + [ARNodeInputs(tensor_inputs={"codec_tokens": torch.ones(1, 4, dtype=torch.long)},
                                         kwargs={"frames": 1})]
    assert submodule.can_batch(batch, mixed)
    packed = submodule.preprocess(
        "codec_chunk", ModelInputsFromEngine(request_ids=["a", "b", "c"], per_request_info={}), mixed,
    )
    assert packed["codec_tokens"].shape == (3, 4, 3)
    assert packed["codec_tokens"][2].tolist() == [[1, 0, 0]] * 4   # 1-frame chunk padded on the right
    assert packed["lengths"].tolist() == [3, 3, 1]
    oversized = model_inputs * 17
    assert len(oversized) == 34
    assert not submodule.can_batch(batch, oversized)


def test_qwen3_tts_codec_preprocess_stages_lengths_in_one_copy():
    """One pinned copy per batch, with capture template rows (no geometry) full width."""
    submodule = _tiny_codec()
    engine_inputs = ModelInputsFromEngine(request_ids=[], per_request_info={})

    def chunk(width: int, frames: int) -> ARNodeInputs:
        return ARNodeInputs(tensor_inputs={"codec_tokens": torch.randint(0, 32, (frames, 4))},
                            kwargs={"frames": frames, "bucket": width, "context": 0})

    (template,) = [
        c for c in submodule.get_accelerator_graph_configs(torch.device("cpu")) if c.additional_key_info == 3
    ]
    for rows in (
        [chunk(3, 3), chunk(1, 1), chunk(3, 2)],
        [chunk(3, 2), *template.get_node_inputs(3, 0)],
        template.get_node_inputs(8, 0),
    ):
        packed = submodule.preprocess("codec_chunk", engine_inputs, rows)
        old = torch.tensor([row.kwargs.get("frames", 3) for row in rows], dtype=torch.long)
        _assert_same_tensor(packed["lengths"], old)
        assert packed["codec_tokens"].shape == (len(rows), 4, 3)


def test_qwen3_tts_codec_single_forward_yields_one_request_samples():
    """The eager single-request path must hand postprocess a ``[samples]``
    tensor: slicing a ``[1, samples]`` batch on its first axis emitted empty
    chunks whenever a chunk carried context (the truncation seen at c=8)."""
    submodule = _tiny_codec()
    driver = _CodecDriver(submodule)
    chunk = ARNodeInputs(tensor_inputs={"codec_tokens": torch.ones(3, 4, dtype=torch.long)},
                         kwargs={"frames": 3, "context": 2})
    raw = driver.step({"r": chunk}, single=True, postprocess=False)["r"]
    assert raw["audio_chunk"][0].shape == (12,)
    submodule.postprocess("r", None, raw, inputs=chunk)
    assert raw["audio_chunk"][0].shape == (4,)   # frame 2 of 3

    # A batch-shaped chunk is flattened rather than sliced on the batch axis;
    # too few samples for the chunk is an error, never a silent cut.
    batched = {"audio_chunk": [torch.arange(12).view(1, 12)]}
    submodule.postprocess("r", None, batched, inputs=chunk)
    assert batched["audio_chunk"][0].tolist() == list(range(8, 12))
    with pytest.raises(ValueError, match="samples"):
        submodule.postprocess("r", None, {"audio_chunk": [torch.arange(8)]}, inputs=chunk)


def _tiny_mimi(seed: int = 0) -> torch.nn.Module:
    """transformers' Mimi at tiny widths, with distinct codebook entries (they start equal)."""
    from transformers import MimiConfig, MimiModel

    torch.manual_seed(seed)
    codec = MimiModel(MimiConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        head_dim=16, num_filters=4, codebook_size=64, codebook_dim=16, num_quantizers=4, upsample_groups=32,
        vector_quantization_hidden_dimension=16,
    )).eval()
    with torch.no_grad():
        for name, buffer in codec.named_buffers():
            if name.endswith("embed_sum"):
                buffer.normal_()
    return codec


def _ref_encoder(config) -> tuple[torch.nn.Module, list[int]]:
    """A RefEncoder over a tiny ECAPA and a tiny Mimi, and a count of its codec encodes."""
    from mstar.model.qwen3_tts.components.speaker_encoder import Qwen3TTSSpeakerEncoder, speaker_mel
    from mstar.model.qwen3_tts.config import Qwen3TTSSpeakerEncoderConfig
    from mstar.model.qwen3_tts.submodules import RefEncoderSubmodule

    speaker_config = Qwen3TTSSpeakerEncoderConfig(
        enc_dim=config.talker.hidden_size, enc_channels=(16, 16, 16, 16, 48),
        enc_se_channels=8, enc_attention_channels=8,
    )
    codec = _tiny_mimi()
    speaker = Qwen3TTSSpeakerEncoder(speaker_config).eval()
    submodule = RefEncoderSubmodule(speaker, speaker_mel(speaker_config), codec, config)
    calls = [0]
    encode = submodule.padded_codec.forward

    def counted(*args, **kwargs):
        calls[0] += 1
        return encode(*args, **kwargs)

    submodule.padded_codec.forward = counted
    return submodule, calls


def _ref_info(rid: str, clip: torch.Tensor, layout: list[int]) -> SimpleNamespace:
    """The clone prefill's request info: ``process_prompt``'s layout, clip key and sample count in step metadata."""
    from mstar.model.qwen3_tts.config import mono_samples

    return SimpleNamespace(request_id=rid, rid_handle=rid, step_metadata={
        PROMPT_LAYOUT_KEY: layout, REF_CLIP_KEY: clip_digest(clip), REF_SAMPLES_KEY: mono_samples(clip),
    })


def _ref_step(submodule, infos: dict, clips: dict, captured: bool, padding=()) -> dict:
    """One RefEncoder step over ``clips`` through prepare / preprocess / forward /
    postprocess: eager, or with ``captured`` the inputs a replay stages (``padding``:
    the bucket's template rows) and the forward it captured."""
    walk = "talker_prefill_clone"
    rids = list(clips)
    inputs = [submodule.prepare_inputs(walk, infos[rid], {"audio_inputs": [clips[rid]]}) for rid in rids]
    engine_inputs = ModelInputsFromEngine(request_ids=rids, per_request_info={}, captured=captured)
    preprocessed = submodule.preprocess(walk, engine_inputs, [*inputs, *padding])
    with torch.inference_mode():
        if captured:
            rows = submodule.forward_padded(walk, engine_inputs, **preprocessed).row_outputs
            outputs = {rid: {name: [value[i:i + 1]] for name, value in rows.items()} for i, rid in enumerate(rids)}
        else:
            outputs = submodule.forward_batched(walk, engine_inputs, **preprocessed).per_rid_outputs
    for rid, item in zip(rids, inputs, strict=True):
        submodule.postprocess(rid, infos[rid], outputs[rid], inputs=item)
    return {rid: (out["speaker_embed"][0], out["ref_codes"][0]) for rid, out in outputs.items()}


def test_qwen3_tts_ref_encoder_emits_xvector_and_reference_frames():
    config = _tiny_model_config()
    submodule, calls = _ref_encoder(config)
    clip = torch.randn(2, 12000) * 0.1   # stereo, averaged to mono
    info = _ref_info("clone", clip, [0, 2, 1, 5, 7])
    prepared = submodule.prepare_inputs("talker_prefill_clone", info, {"audio_inputs": [clip]})
    assert prepared.tensor_inputs["waveform"].shape == (12000,)
    assert prepared.kwargs == {
        "ref_frames": 7, "clip_key": (clip_digest(clip), 7), "samples": 12000, "bucket_frames": 32,
    }
    embed, codes = _ref_step(submodule, {"clone": info}, {"clone": clip}, captured=False)["clone"]
    assert embed.shape == (config.talker.hidden_size,)
    assert codes.shape == (7, config.codec.num_quantizers)
    with torch.inference_mode():
        unpadded = submodule.codec_encoder.encode(clip.mean(dim=0).view(1, 1, -1), num_quantizers=4)
    assert torch.equal(codes, unpadded.audio_codes[0].t())
    assert calls[0] == 1

    # x-vector only: the codec encoder is skipped and a placeholder frame rides the edge.
    info = _ref_info("xvec", clip[0], [0, 2, 1, 0, 0])
    embed, codes = _ref_step(submodule, {"xvec": info}, {"xvec": clip[0]}, captured=False)["xvec"]
    assert codes.shape == (1, config.codec.num_quantizers) and not codes.any()
    assert calls[0] == 1


def test_qwen3_tts_ref_encoder_memoises_conditioning_by_clip_content():
    config = _tiny_model_config()
    submodule, calls = _ref_encoder(config)

    def encode(rid: str, clip: torch.Tensor, ref_frames: int):
        info = _ref_info(rid, clip, [0, 2, 1, ref_frames, ref_frames])
        return _ref_step(submodule, {rid: info}, {rid: clip}, captured=False)[rid]

    clip_a = torch.randn(12000) * 0.1
    first = encode("a1", clip_a, 7)
    assert calls[0] == 1
    # The same samples again (a fresh tensor, as an upload produces) cost no encoder pass
    # and yield the same conditioning.
    again = encode("a2", clip_a.clone(), 7)
    assert calls[0] == 1
    assert torch.equal(again[0], first[0]) and torch.equal(again[1], first[1])
    # Other content, or the same clip used x-vector-only, is a different entry.
    encode("b1", torch.randn(12000) * 0.1, 7)
    assert calls[0] == 2
    xvec = encode("a3", clip_a, 0)
    assert calls[0] == 2 and xvec[1].shape == (1, config.codec.num_quantizers)
    assert len(submodule._conditioning) == 3
    # The memo is bounded, oldest first.
    submodule.CONDITIONING_CACHE_SIZE = 2
    encode("c1", torch.randn(12000) * 0.1, 7)
    assert calls[0] == 3 and len(submodule._conditioning) == 2
    encode("a4", clip_a, 7)   # evicted, so encoded again
    assert calls[0] == 4


def test_qwen3_tts_padded_codec_encode_gives_each_clip_its_unpadded_codes():
    """Clips zero-padded to one width encode to their own unpadded codes, the last
    frame included, whatever fills the padding. Read as running to the width
    (what plain zero padding does), a clip's last frames encode the padding."""
    from mstar.model.qwen3_tts.components.codec_encoder import PaddedCodecEncoder

    codec = _tiny_mimi()
    padded = PaddedCodecEncoder(codec, num_quantizers=4)
    assert padded.hop == 1920
    torch.manual_seed(1)
    lengths = [5 * 1920 + 37, 7 * 1920 - 900, 3 * 1920 + 1, 4 * 1920 + 950, 6 * 1920 - 1, 2 * 1920 + 400]
    width = 8 * 1920
    clips = [torch.randn(n) * 0.3 for n in lengths]
    batch = torch.stack([torch.nn.functional.pad(clip, (0, width - clip.numel())) for clip in clips])
    batch += torch.randn_like(batch) * (torch.arange(width) >= torch.tensor(lengths).unsqueeze(1))
    with torch.inference_mode():
        codes = padded(batch, torch.tensor(lengths))
        naive = padded(batch, torch.full((len(clips),), width))
        references = [codec.encode(clip.view(1, 1, -1), num_quantizers=4).audio_codes[0].t() for clip in clips]
        latents = padded.latents(batch, torch.tensor(lengths))
        naive_latents = padded.latents(batch, torch.full((len(clips),), width))
    assert codes.shape == (len(clips), 8, 4)
    for row, reference in enumerate(references):
        frames = -(-lengths[row] // 1920)
        assert reference.shape[0] == frames
        assert torch.equal(codes[row, :frames], reference)
        # the negative control: the same frames but the last agree
        assert torch.allclose(naive_latents[row, :, :frames - 1], latents[row, :, :frames - 1])
        assert not torch.allclose(naive_latents[row, :, frames - 1], latents[row, :, frames - 1], atol=1e-3)
    assert any(not torch.equal(naive[row, :ref.shape[0]], ref) for row, ref in enumerate(references))


def test_qwen3_tts_padded_codec_encode_refuses_a_pad_mode_it_does_not_reproduce():
    """A reflect conv would pad about the bucket's end, not the clip's."""
    from transformers.models.mimi.modeling_mimi import MimiConv1d

    from mstar.model.qwen3_tts.components.codec_encoder import PaddedCodecEncoder

    codec = _tiny_mimi()
    next(m for m in codec.encoder.modules() if isinstance(m, MimiConv1d)).pad_mode = "reflect"
    with pytest.raises(TypeError, match="pad_mode 'reflect'"):
        PaddedCodecEncoder(codec, num_quantizers=4)


def test_qwen3_tts_padded_speaker_encoder_gives_each_clip_its_unpadded_xvector():
    """Clips padded to one width get their own unpadded log-mel frames, and
    their own x-vector whatever fills the frames past them. The negative
    controls drop the mel's per-row reflect padding, then the encoder's masking."""
    from mstar.model.qwen3_tts.components.speaker_encoder import Qwen3TTSSpeakerEncoder, speaker_mel
    from mstar.model.qwen3_tts.config import Qwen3TTSSpeakerEncoderConfig

    config = Qwen3TTSSpeakerEncoderConfig(
        enc_dim=16, enc_channels=(16, 16, 16, 16, 48), enc_se_channels=8, enc_attention_channels=8,
    )
    torch.manual_seed(0)
    encoder = Qwen3TTSSpeakerEncoder(config).eval().double()
    mel = speaker_mel(config).double()
    lengths = torch.tensor([24000 + 517, 30000, 48000 - 3])
    width = 48000
    clips = [torch.randn(n, dtype=torch.double) * 0.1 for n in lengths.tolist()]
    batch = torch.stack([torch.nn.functional.pad(clip, (0, width - clip.numel())) for clip in clips])
    noisy = batch + torch.randn_like(batch) * (torch.arange(width) >= lengths.unsqueeze(1))
    frames = mel.num_frames(lengths)
    with torch.inference_mode():
        references = [encoder(mel(clip[None]).transpose(1, 2))[0] for clip in clips]
        mels = mel(noisy, lengths)
        past = torch.arange(mels.shape[-1]) >= frames.unsqueeze(1)
        garbage = mels + torch.randn_like(mels) * past.unsqueeze(1)
        embeds = encoder(garbage.transpose(1, 2), frames)
        unreflected = encoder(mel(noisy).transpose(1, 2), frames)
        unmasked = encoder(garbage.transpose(1, 2))
    for row, (clip, reference) in enumerate(zip(clips, references, strict=True)):
        unpadded = mel(clip[None])[0]
        assert unpadded.shape[1] == frames[row]
        torch.testing.assert_close(mels[row, :, :frames[row]], unpadded, rtol=0, atol=1e-12)
        torch.testing.assert_close(embeds[row], reference, rtol=0, atol=1e-9)
    # the full-width row needs neither; the others differ without them
    for row in range(2):
        assert (unreflected[row] - references[row]).abs().max() > 1e-4
        assert (unmasked[row] - references[row]).abs().max() > 1e-2


def test_qwen3_tts_ref_encoder_replay_gives_the_eager_conditioning():
    """The engine's capture of a frame bucket: its configs and keys, and the
    inputs a replay stages (the step's clips padded to the bucket, with a
    template padding row) give each request the eager conditioning."""
    from mstar.model.qwen3_tts.submodules import RefBucket, RefEncoderSubmodule

    config = _tiny_model_config()
    submodule, calls = _ref_encoder(config)
    buckets = RefEncoderSubmodule.FRAME_BUCKETS
    configs = submodule.get_accelerator_graph_configs(torch.device("cpu"))
    assert [c.additional_key_info for c in configs] == [RefBucket(f, codes) for f in buckets for codes in (True, False)]
    assert all(c.capture_forward_method == "forward_padded" and not c.compile for c in configs)
    by_key = {c.additional_key_info: c for c in configs}

    torch.manual_seed(2)
    clips = {"a": torch.randn(30000) * 0.1, "b": torch.randn(41000) * 0.1, "x": torch.randn(20000) * 0.1}
    layouts = {"a": [0, 2, 1, 5, 16], "b": [0, 2, 1, 5, 22], "x": [0, 2, 1, 0, 0]}
    infos = {rid: _ref_info(rid, clip, layouts[rid]) for rid, clip in clips.items()}
    walk = "talker_prefill_clone"
    assert submodule.cg_key_info(walk, {r: infos[r] for r in "ab"}) == RefBucket(32, True)
    assert submodule.cg_key_info(walk, {"x": infos["x"]}) == RefBucket(32, False)
    # a step of two buckets, or a clip past the ladder, runs eager
    assert submodule.cg_key_info(walk, infos) is None
    long_clip = torch.zeros(buckets[-1] * 1920 + 1)
    assert submodule.cg_key_info(walk, {"l": _ref_info("l", long_clip, [0, 2, 1, 5, buckets[-1] + 1])}) is None
    assert submodule.split_batches_by_capture_key(walk)

    eager = _ref_step(submodule, {r: infos[r] for r in "ab"}, {r: clips[r] for r in "ab"}, captured=False)
    eager |= _ref_step(submodule, {"x": infos["x"]}, {"x": clips["x"]}, captured=False)
    # memoised now, so eager again
    assert submodule.cg_key_info(walk, {r: infos[r] for r in "ab"}) is None
    submodule._conditioning.clear()
    replayed = _ref_step(
        submodule, {r: infos[r] for r in "ab"}, {r: clips[r] for r in "ab"}, captured=True,
        padding=by_key[RefBucket(32, True)].get_node_inputs(2, 0),
    )
    replayed |= _ref_step(
        submodule, {"x": infos["x"]}, {"x": clips["x"]}, captured=True,
        padding=by_key[RefBucket(32, False)].get_node_inputs(1, 0),
    )
    assert calls[0] == 3   # two eager encodes, then one replay pass for both clips
    for rid in clips:
        (embed, codes), (eager_embed, eager_codes) = replayed[rid], eager[rid]
        assert codes.shape == eager_codes.shape == (max(layouts[rid][4], 1), config.codec.num_quantizers)
        assert torch.equal(codes, eager_codes)
        torch.testing.assert_close(embed, eager_embed, rtol=0, atol=1e-5)
    # the replay memoised the clips too
    assert submodule.cg_key_info(walk, {"x": infos["x"]}) is None


def test_qwen3_tts_node_precision_keeps_ref_encoder_islands_fp32():
    """The engine casts each node by its policy at load. RefEncoder's speaker
    encoder runs in bf16, its mel front end and codec encoder stay fp32 (and
    the globs name real modules: one that matched nothing would fail the
    load)."""
    from mstar.engine.precision import apply_precision
    from mstar.model.qwen3_tts.components.speaker_encoder import (
        Qwen3TTSSpeakerEncoder,
        speaker_mel,
    )
    from mstar.model.qwen3_tts.config import Qwen3TTSSpeakerEncoderConfig
    from mstar.model.qwen3_tts.submodules import RefEncoderSubmodule

    model = Qwen3TTSModel.__new__(Qwen3TTSModel)
    config = _tiny_model_config()
    speaker_config = Qwen3TTSSpeakerEncoderConfig(
        enc_dim=config.talker.hidden_size, enc_channels=(16, 16, 16, 16, 48),
        enc_se_channels=8, enc_attention_channels=8,
    )
    submodule = apply_precision(RefEncoderSubmodule(
        Qwen3TTSSpeakerEncoder(speaker_config), speaker_mel(speaker_config),
        _tiny_mimi(), config,
    ), model.get_node_precision("RefEncoder"))
    assert {t.dtype for t in submodule.speaker_encoder.state_dict().values()} == {torch.bfloat16}
    for island in (submodule.mel_front_end, submodule.codec_encoder):
        tensors = [t for t in (*island.parameters(), *island.buffers()) if t.is_floating_point()]
        assert tensors and {t.dtype for t in tensors} == {torch.float32}

    clip = torch.randn(4000) * 0.1
    engine_inputs = ModelInputsFromEngine(request_ids=["clone"], per_request_info={})
    prepared = submodule.prepare_inputs(
        "talker_prefill_clone", _ref_info("clone", clip, [0, 2, 1, 5, 7]), {"audio_inputs": [clip]},
    )
    out = submodule.forward("talker_prefill_clone", engine_inputs, **submodule.preprocess(
        "talker_prefill_clone", engine_inputs, [prepared]))
    assert out["speaker_embed"][0].dtype == torch.bfloat16


def test_qwen3_tts_codec_dtype_option():
    from mstar.model.qwen3_tts.qwen3_tts_model import codec_dtype

    assert codec_dtype("float32") is torch.float32
    assert codec_dtype("bfloat16") is torch.bfloat16
    assert codec_dtype(torch.float16) is torch.float16
    with pytest.raises(ValueError, match="codec_dtype"):
        codec_dtype("int8")



# ── generation-input contract ───────────────────────────────────────────────

CONTRACT_GENERATION_CONFIG = {
    "do_sample": True, "repetition_penalty": 1.05, "temperature": 0.9, "top_p": 1.0,
    "top_k": 50, "subtalker_dosample": True, "subtalker_temperature": 0.9,
    "subtalker_top_p": 1.0, "subtalker_top_k": 50, "max_new_tokens": 8192,
}


def _contract_model(local_dir=None) -> Qwen3TTSModel:
    model = object.__new__(Qwen3TTSModel)
    model.config = Qwen3TTSModelConfig()
    model.local_dir = str(local_dir) if local_dir is not None else None
    model._submodule_cache = {}
    return model


def _contract_with_generation_config(tmp_path, **overrides) -> Qwen3TTSModel:
    (tmp_path / "generation_config.json").write_text(
        json.dumps({**CONTRACT_GENERATION_CONFIG, **overrides})
    )
    model = _contract_model(tmp_path)
    # as __init__ does; the other checkpoint files are optional
    model.config = Qwen3TTSModelConfig.from_pretrained(tmp_path)
    return model


def test_released_defaults():
    configs = _contract_model().get_request_resource_configs([], [], {})
    talker, code_pred = configs[TALKER_SAMPLER], configs[CODE_PRED_SAMPLER]
    assert (talker.temperature, talker.top_k, talker.top_p, talker.repetition_penalty) == (
        0.9, 50, 1.0, 1.05,
    )
    assert (code_pred.temperature, code_pred.top_k, code_pred.top_p) == (0.9, 50, 1.0)
    assert code_pred.repetition_penalty == 1


def test_checkpoint_do_sample_false_is_a_temperature_zero_default(tmp_path):
    model = _contract_with_generation_config(
        tmp_path, do_sample=False, subtalker_dosample=False, top_k=20, max_new_tokens=100,
    )
    configs = model.get_request_resource_configs([], [], {})
    assert configs[TALKER_SAMPLER].temperature == 0.0
    assert configs[TALKER_SAMPLER].top_k == 20
    assert configs[CODE_PRED_SAMPLER].temperature == 0.0
    assert model.get_max_output_tokens() == 100
    # a request still samples by naming a temperature
    configs = model.get_request_resource_configs([], [], {"temperature": 0.5, "code_predictor_temperature": 0.6})
    assert configs[TALKER_SAMPLER].temperature == 0.5
    assert configs[CODE_PRED_SAMPLER].temperature == 0.6


def test_client_do_sample_switches_are_not_read():
    model = _contract_model()
    configs = model.get_request_resource_configs([], [], {"do_sample": False, "subtalker_dosample": False})
    assert configs[TALKER_SAMPLER].temperature == 0.9
    assert configs[CODE_PRED_SAMPLER].temperature == 0.9
    assert "do_sample" not in model.request_kwargs()
    assert "subtalker_dosample" not in model.request_kwargs()


def test_stage_prefixed_key_wins_over_plain():
    configs = _contract_model().get_request_resource_configs([], [], {
        "temperature": 0.3, "talker_temperature": 0.4, "top_k": 9, "penalize_prompt": False,
    })
    talker = configs[TALKER_SAMPLER]
    assert (talker.temperature, talker.top_k, talker.penalize_prompt) == (0.4, 9, False)
    # plain keys stay on the Talker
    assert configs[CODE_PRED_SAMPLER].top_k == 50


def test_subtalker_is_a_deprecated_alias(caplog, monkeypatch):
    monkeypatch.setattr(qwen3_tts_model, "_warned_deprecated", set())
    model = _contract_model()
    with caplog.at_level(logging.WARNING, logger=qwen3_tts_model.__name__):
        old = model.get_request_resource_configs([], [], {"subtalker_top_k": 7})
        model.get_request_resource_configs([], [], {"subtalker_top_k": 7})
    assert old[CODE_PRED_SAMPLER].top_k == 7
    assert sum("deprecated" in r.message for r in caplog.records) == 1
    both = model.get_request_resource_configs([], [], {"subtalker_top_k": 7, "code_predictor_top_k": 3})
    assert both[CODE_PRED_SAMPLER].top_k == 3


def test_frame_default_and_request_cap():
    model = _contract_model()
    assert model.get_max_output_tokens() == 8192
    assert model.get_max_output_tokens(max_output_tokens=12) == 12
    # the API folds max_new_tokens into max_output_tokens; the model reads only the latter
    assert model.get_max_output_tokens(max_new_tokens=12) == 8192


@pytest.mark.parametrize("voice", ["", 3])
@pytest.mark.parametrize("key", ["voice", "speaker"])
def test_empty_or_non_string_voice_is_a_400(key, voice):
    with pytest.raises(ValueError, match="voice must be a non-empty name"):
        _contract_model()._resolve_speaker({key: voice})


def test_absent_voice_is_the_default_and_unknown_is_a_400():
    model = _contract_model()
    assert model._resolve_speaker({})[0] == model.config.default_speaker
    with pytest.raises(ValueError, match="Unsupported Qwen3-TTS speaker"):
        model._resolve_speaker({"voice": "alloy"})


@pytest.mark.parametrize("key", ["non_streaming_mode", "x_vector_only_mode"])
def test_boolean_knobs_are_strict(key):
    with pytest.raises(ValueError, match=key):
        qwen3_tts_model._flag({key: "false"}, key, False)
    assert qwen3_tts_model._flag({key: True}, key, False) is True
    assert qwen3_tts_model._flag({}, key, False) is False


@pytest.mark.parametrize("key", ["language", "instruct", "ref_text"])
def test_string_knobs_are_strict(key):
    with pytest.raises(ValueError, match=key):
        qwen3_tts_model._text({key: 5}, key, "")


def test_request_kwargs_spot_checks():
    declared = _contract_model().request_kwargs()
    for key in (
        "temperature", "top_p", "top_k", "min_p", "repetition_penalty", "penalize_prompt",
        "talker_temperature", "code_predictor_temperature", "code_predictor_top_k",
        "subtalker_top_p", "ignore_eos", "max_output_tokens", "seed", "voice", "speaker",
        "language", "instruct", "instructions", "non_streaming_mode", "ref_text",
        "x_vector_only_mode",
    ):
        assert key in declared, key
    assert "max_new_tokens" not in declared


def test_qwen3_tts_ref_encoder_eager_encode_past_the_ladder_and_multi_pass_steps_match_unpadded():
    """A clip past the bucket ladder runs the padded encode eagerly, and a step whose
    rows need several codec passes concatenates them in order: both give each clip's
    unpadded codes."""
    config = _tiny_model_config()
    submodule, _ = _ref_encoder(config)
    submodule.FRAME_BUCKETS = (2,)
    torch.manual_seed(3)
    clip = torch.randn(5 * 1920 + 333) * 0.1
    info = _ref_info("long", clip, [0, 2, 1, 5, 6])
    assert submodule.cg_key_info("talker_prefill_clone", {"long": info}) is None
    _, codes = _ref_step(submodule, {"long": info}, {"long": clip}, captured=False)["long"]
    with torch.inference_mode():
        reference = submodule.codec_encoder.encode(clip.view(1, 1, -1), num_quantizers=4).audio_codes[0].t()
    assert torch.equal(codes, reference[:6])

    submodule.CODEC_PASS_FRAMES = 1   # one row a pass
    clips = [torch.randn(n) * 0.1 for n in (1920 + 7, 2 * 1920 - 5)]
    batch = torch.stack([torch.nn.functional.pad(c, (0, 2 * 1920 - c.numel())) for c in clips])
    with torch.inference_mode():
        out = submodule.forward_padded("", None, batch, torch.tensor([c.numel() for c in clips]), True)
        for row, c in enumerate(clips):
            ref = submodule.codec_encoder.encode(c.view(1, 1, -1), num_quantizers=4).audio_codes[0].t()
            assert torch.equal(out.row_outputs["ref_codes"][row, :ref.shape[0]], ref)


def test_qwen3_tts_ref_encoder_buckets_by_sample_count_and_refreshes_its_memo_on_a_hit():
    config = _tiny_model_config()
    submodule, calls = _ref_encoder(config)
    hop = config.codec.encode_downsample_rate
    bucket = submodule.FRAME_BUCKETS[0]
    assert submodule._bucket_frames({REF_SAMPLES_KEY: bucket * hop}) == bucket
    assert submodule._bucket_frames({REF_SAMPLES_KEY: bucket * hop + 1}) == submodule.FRAME_BUCKETS[1]
    assert submodule._bucket_frames({REF_SAMPLES_KEY: submodule.FRAME_BUCKETS[-1] * hop + 1}) is None

    def encode(rid, clip):
        info = _ref_info(rid, clip, [0, 2, 1, 5, 7])
        return _ref_step(submodule, {rid: info}, {rid: clip}, captured=False)[rid]

    submodule.CONDITIONING_CACHE_SIZE = 2
    a, b, c = (torch.randn(12000) * 0.1 for _ in range(3))
    encode("a1", a)
    encode("b1", b)
    encode("a2", a)   # a hit makes a the newest entry
    encode("c1", c)   # so b is the one evicted
    assert calls[0] == 3
    encode("a3", a)
    assert calls[0] == 3
    encode("b2", b)
    assert calls[0] == 4


@pytest.mark.parametrize("shape, samples", [((100,), 100), ((2, 100), 100), ((100, 2), 100), ((3, 3), 3)])
def test_qwen3_tts_reference_clip_samples_are_counted_as_the_downmix_gives_them(shape, samples):
    from mstar.model.qwen3_tts.config import mono_clip, mono_samples

    clip = torch.randn(shape)
    assert mono_clip(clip).numel() == mono_samples(clip) == samples


def test_qwen3_tts_reference_clip_of_more_than_two_axes_is_refused():
    from mstar.model.qwen3_tts.config import mono_samples

    with pytest.raises(ValueError, match="channels, samples"):
        mono_samples(torch.zeros(1, 2, 100))
