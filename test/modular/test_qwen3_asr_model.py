"""CPU tests for the Qwen3-ASR integration (1.7B and the 0.6B realtime checkpoint).

Config reading from the checkpoint JSON, the reference SDK's prompt layout
(placeholder count, forced-language prefix), audio-token arithmetic, the
encoder submodule's window declaration and packing, the LLM submodule's
captures and stop rules, the request state machine, and the
registry/CLI/benchmark wiring.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

sys.path.insert(0, ".")

from mstar.conductor.request_info import FINAL_PREFILL  # noqa: E402
from mstar.engine.resources import KVSpec, RaggedAttentionSpec, SlotLease  # noqa: E402
from mstar.engine.state import ArrayStep  # noqa: E402
from mstar.engine.state.adapters import node_handles, node_resources  # noqa: E402
from mstar.model.base import WalkStep  # noqa: E402
from mstar.model.components.audio_features import LogMelSpectrogram  # noqa: E402
from mstar.model.components.aut_encoder import AuTEncoder, AuTEncoderConfig  # noqa: E402
from mstar.model.components.aut_submodule import AUT_ENCODE  # noqa: E402
from mstar.model.components.qwen3_lm import Qwen3LMConfig  # noqa: E402
from mstar.model.components.sampled_token_decoder import MEDIA_EMBEDS  # noqa: E402
from mstar.model.multimodal import MEDIA_LAYOUT  # noqa: E402
from mstar.model.multimodal_decoder import MediaIntake  # noqa: E402
from mstar.model.qwen3_asr.config import (  # noqa: E402
    ASR_TEXT_TAG,
    AUT_ATTN,
    AUT_TOKENS,
    ENCODER_NODE,
    KV_CACHE,
    LLM_NODE,
    Qwen3ASRModelConfig,
)
from mstar.model.qwen3_asr.qwen3_asr_model import Qwen3ASRModel, audio_encoder  # noqa: E402
from mstar.model.qwen3_asr.submodules import Qwen3ASREncoderSubmodule, Qwen3ASRLLMSubmodule  # noqa: E402
from mstar.model.qwen3_omni.config import AUDIO_TOKENS  # noqa: E402
from mstar.model.qwen3_omni.submodules import AudioEncoderSubmodule  # noqa: E402
from mstar.model.registry import HF_MODELS, get_model_class  # noqa: E402
from mstar.model.submodule_base import (  # noqa: E402
    END_PARTITION,
    HostRows,
    ModelInputsFromEngine,
    NodeInputs,
)
from mstar.worker.rebuild import Rebuilds  # noqa: E402

REPO = Path(__file__).resolve().parents[2]

IM_START, IM_END, EOT = 151644, 151645, 151643
AUDIO_START, AUDIO_END, AUDIO_PAD, ASR_TEXT = 151669, 151670, 151676, 151704
# the scaffold's walks: the whole prompt with its clip, then the decode loop
PREFILL_WALK, DECODE_WALK = "prefill", "decode"


class _FakeTokenizer:
    """Whole-word tokenizer with the checkpoint's special ids."""

    SPECIALS = {
        "<|im_start|>": IM_START, "<|im_end|>": IM_END, "<|endoftext|>": EOT,
        "<|audio_start|>": AUDIO_START, "<|audio_end|>": AUDIO_END, "<|audio_pad|>": AUDIO_PAD,
        "<asr_text>": ASR_TEXT,
    }

    def __init__(self):
        self.all_special_ids = sorted(v for k, v in self.SPECIALS.items() if k != "<asr_text>")
        self._words: dict[str, int] = {}
        self._ids: dict[int, str] = {v: k for k, v in self.SPECIALS.items()}

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        import re

        ids = []
        for piece in re.split(r"(<\|[a-z_]+\|>|<asr_text>)", text):
            if not piece:
                continue
            if piece in self.SPECIALS:
                ids.append(self.SPECIALS[piece])
                continue
            for word in re.findall(r"\S+|\s+", piece):
                if word not in self._words:
                    self._words[word] = 1000 + len(self._words)
                    self._ids[self._words[word]] = word.replace(" ", "Ġ").replace("\n", "Ċ")
                ids.append(self._words[word])
        return ids

    def convert_ids_to_tokens(self, ids):
        if isinstance(ids, int):
            return self._ids[ids]
        return [self._ids[i] for i in ids]


def _tiny_config() -> Qwen3ASRModelConfig:
    return Qwen3ASRModelConfig(
        audio=AuTEncoderConfig(
            d_model=64, encoder_layers=2, encoder_attention_heads=4, encoder_ffn_dim=128, num_mel_bins=16,
            n_window=50, n_window_infer=200, downsample_hidden_size=8, output_dim=32,
        ),
        text=Qwen3LMConfig(
            hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            intermediate_size=48, vocab_size=151936,
        ),
        support_languages=["Chinese", "English", "German"],
        num_mel_bins=16,
    )


def _make_model(config: Qwen3ASRModelConfig | None = None) -> Qwen3ASRModel:
    model = object.__new__(Qwen3ASRModel)
    model.config = config or _tiny_config()
    model.tokenizer = _FakeTokenizer()
    model.log_mel = LogMelSpectrogram(
        num_mel_bins=model.config.num_mel_bins, sampling_rate=model.config.sampling_rate,
        n_fft=model.config.n_fft, hop_length=model.config.hop_length,
    )
    from mstar.model.utils import ByteLevelDetokenizer

    model._detokenizer = ByteLevelDetokenizer(model.tokenizer)
    model._submodule_cache = {}
    pad = model.config.audio_token_id
    model.media = (MediaIntake("audio", audio_encoder(), pad, model._audio_intake),)
    return model


def _engine_inputs(rids):
    return ModelInputsFromEngine(request_ids=list(rids), per_request_info={})


# --------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------


def _snapshot(repo: str):
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(repo, allow_patterns=["*.json"], local_files_only=True))
    except Exception:  # noqa: BLE001
        return None


@pytest.mark.parametrize("repo,d_model,enc_layers,hidden,ffn", [
    ("Qwen/Qwen3-ASR-1.7B", 1024, 24, 2048, 6144),
    ("Qwen/Qwen3-ASR-0.6B", 896, 18, 1024, 3072),
])
def test_config_reads_both_checkpoints(repo, d_model, enc_layers, hidden, ffn):
    snap = _snapshot(repo)
    if snap is None:
        pytest.skip(f"{repo} not in the local HF cache")
    cfg = Qwen3ASRModelConfig.from_pretrained(snap)
    assert cfg.audio.d_model == d_model and cfg.audio.encoder_layers == enc_layers
    assert cfg.audio.output_dim == hidden == cfg.text.hidden_size
    assert cfg.text.intermediate_size == ffn and cfg.text.num_hidden_layers == 28
    assert cfg.text.num_key_value_heads == 8 and cfg.text.head_dim == 128
    assert cfg.text.rope_theta == 1_000_000 and cfg.text.tie_word_embeddings is True
    assert (cfg.audio_start_token_id, cfg.audio_end_token_id, cfg.audio_token_id) == (AUDIO_START, AUDIO_END, AUDIO_PAD)
    assert "English" in cfg.support_languages and len(cfg.support_languages) == 30
    assert cfg.num_mel_bins == 128 and cfg.stop_token_ids == {IM_END, EOT}
    assert cfg.audio.window_tokens == 104 and cfg.num_audio_tokens(16_000 * 10) == 130


def test_language_names():
    cfg = _tiny_config()
    assert cfg.language_name(None) is None and cfg.language_name("") is None
    assert cfg.language_name("en") == "English" and cfg.language_name("english") == "English"
    assert cfg.language_name("de") == "German" and cfg.language_name("zh") == "Chinese"
    with pytest.raises(ValueError, match="Unsupported"):
        cfg.language_name("fr")  # not in this tiny checkpoint's list


# --------------------------------------------------------------------------
# prompt + features
# --------------------------------------------------------------------------


def test_prompt_layout_matches_reference_template():
    model = _make_model()
    text = model.prompt_text(3, context="", language=None)
    assert text == (
        "<|im_start|>system\n<|im_end|>\n"
        "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_pad|><|audio_pad|><|audio_end|><|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    assert model.prompt_text(1, context="ctx", language="English").endswith(
        f"<|im_start|>assistant\nlanguage English{ASR_TEXT_TAG}"
    )


@pytest.mark.parametrize("max_tokens", [1, 64, 8192])
def test_the_decode_loop_holds_any_cap_the_context_does(max_tokens):
    """The graph's decode loop runs to the context, so a length past the default
    cap is served rather than refused at intake."""
    model = _make_model()
    cap = model.get_loop_caps(max_output_tokens=max_tokens)["decode_loop"]
    assert cap <= model.get_graph_walk_graphs()[DECODE_WALK].max_iters


def test_process_prompt_builds_features_and_prompt():
    """The ids are the reference template's with the clip's placeholders, as
    tokenizing the whole template gives them; the clip is the prompt's one
    media run, prefilled with it as one row on the audio walk."""
    model = _make_model()
    wave = torch.randn(16_000 * 3 + 40)
    n_tokens = model.config.audio.tokens_for_frames(wave.numel() // 160)  # one frame per hop, unpadded

    def ids_of(out):
        return out.new_input_tensors["text_inputs"][0].tolist()

    for text, kwargs, context, language, prefix in [
        (None, {"language": "en"}, "", "English", ""),
        # the model reports the language itself
        ("hot words", {}, "hot words", None, ""),
        ("hot words", {"initial_prompt": "names: Ada"}, "names: Ada", None, ""),
        # streaming continues from the stable part of the previous hypothesis
        (None, {"language": "de", "assistant_prefix": " so far"}, "", "German", " so far"),
    ]:
        out = model.process_prompt(text, ["audio", "text"], ["text"], {"audio_inputs": [wave]}, **kwargs)
        ids = ids_of(out)
        assert ids == model.tokenizer.encode(model.prompt_text(n_tokens, context, language, prefix))
        layout = out.metadata[MEDIA_LAYOUT]
        assert (layout["offset"], layout["tokens"], layout["output"]) == (
            [ids.index(AUDIO_PAD)], [n_tokens], ["audio_embeds"],
        )
        # the prefill writes every id in one row: the text around the audio run as ids, the run as rows
        spans = out.metadata["state_layout"][KV_CACHE]["main"].spans
        assert [(span.kind, span.walk) for span in spans] == [
            ("ids", PREFILL_WALK), ("rows", PREFILL_WALK), ("ids", PREFILL_WALK),
        ]
        pre = ids.index(AUDIO_PAD)
        assert [span.length for span in spans] == [pre, n_tokens, len(ids) - pre - n_tokens]
        assert set(out.metadata) == {MEDIA_LAYOUT, "state_layout", "keyed_spans"}
    assert torch.equal(out.new_input_tensors["audio"][0], wave)  # samples as they are; the encoder makes the mel

    # the request's layout and any other attachment are ignored, as they always were
    other = model.process_prompt(
        None, ["image", "audio", "audio"], ["text"], {"audio_inputs": [wave], "image_inputs": [torch.zeros(3, 4, 4)]},
        language="en",
    )
    assert ids_of(other) == model.tokenizer.encode(model.prompt_text(n_tokens, "", "English"))
    assert model.max_input_files() == {}

    short = model.process_prompt(None, ["audio"], ["text"], {"audio_inputs": [torch.randn(1600)]})
    assert short.new_input_tensors["audio"][0].numel() == 8000  # padded to 0.5 s
    with pytest.raises(ValueError, match="at most"):
        model.process_prompt(None, ["audio"], ["text"],
                             {"audio_inputs": [torch.zeros(model.config.max_audio_samples + 16_000)]})
    # a text-only request, or one with nothing, is refused for its missing clip
    for text, modalities in (("hello", ["text"]), (None, ["audio"]), (None, ["text"])):
        with pytest.raises(ValueError, match=r"^Qwen3-ASR expects one audio input per request, got 0\.$"):
            model.process_prompt(text, modalities, ["text"], {"audio_inputs": []})
    # a placeholder in the client's text would take the audio's slot
    with pytest.raises(ValueError, match="must not contain <\\|audio_pad\\|>"):
        model.process_prompt("hello <|audio_pad|> world", ["audio", "text"], ["text"], {"audio_inputs": [wave]})


def test_postprocess_keeps_asr_text_tag_and_drops_specials():
    model = _make_model()
    ids = model.tokenizer.encode("language English<asr_text> hello world") + [IM_END]
    text = model.postprocess(torch.tensor(ids), "text").decode("utf-8")
    assert text == "language English<asr_text> hello world"


# --------------------------------------------------------------------------
# submodules
# --------------------------------------------------------------------------


def _encoder_submodule(cfg):
    encoder = AuTEncoder(cfg.audio, array=AUT_TOKENS)
    torch.manual_seed(0)
    state = {k: torch.randn_like(v) * 0.05 for k, v in encoder.state_dict().items()}
    with torch.no_grad():
        for name, param in encoder.named_parameters():
            param.copy_(state[name])
    encoder.reset_buffers()
    # no handle bound: SDPA per window, the CPU path
    return Qwen3ASREncoderSubmodule(encoder, cfg).eval()


def test_encoder_submodule_declares_windows_and_packs_requests():
    cfg = _tiny_config()
    sub = _encoder_submodule(cfg)
    fwd = type("F", (), {"request_id": "a"})()
    # samples in (one mel frame per hop), features made on the fly
    rows = [sub.prepare_inputs(PREFILL_WALK, fwd, {"audio": [torch.randn(n * cfg.hop_length)]})
            for n in (230, 150, 305)]
    assert [r.tensor_inputs["audio_features"].shape for r in rows] == [(cfg.num_mel_bins, n) for n in (230, 150, 305)]
    assert [r.input_seq_len for r in rows] == [cfg.audio.tokens_for_frames(n) for n in (230, 150, 305)]
    step = sub.declare_step(PREFILL_WALK, ["a", "b", "c"], rows)
    assert step.state == {AUT_TOKENS: ArrayStep()}, "a read with Block is bidirectional within each window"
    expected = [(rid, w) for rid, r in zip("abc", rows, strict=True) for w in cfg.audio.window_lengths(r.input_seq_len)]
    assert [(s.request_id, s.span) for s in step.segments] == expected
    assert all(s.label == "main" for s in step.segments)

    batch = sub.preprocess(PREFILL_WALK, _engine_inputs("abc"), rows)
    with torch.no_grad():
        out = sub.forward_batched(PREFILL_WALK, _engine_inputs("abc"), **batch)
        alone = sub.preprocess(PREFILL_WALK, _engine_inputs("b"), rows[1:2])
        single = sub.forward(PREFILL_WALK, _engine_inputs("b"), **alone)
    assert [out[r]["audio_embeds"][0].shape[0] for r in "abc"] == [r.input_seq_len for r in rows]
    assert out["a"]["audio_embeds"][0].shape[1] == cfg.audio.output_dim
    assert torch.allclose(out["b"]["audio_embeds"][0], single["audio_embeds"][0], atol=1e-5)
    assert sub.max_batch_size(PREFILL_WALK) == sub.MAX_BATCH_SIZE and sub.can_batch(None, [])


class _WindowedAttention:
    """The ragged attention resource's answer: each planned window attends only to itself."""

    runs_sdpa = False

    def __init__(self, spans: list[int]):
        self.spans = spans

    def add(self, layer, k, v):
        self.held = k, v

    def read(self, layer, q):
        k, v = self.held
        return torch.cat([
            torch.nn.functional.scaled_dot_product_attention(*(t.transpose(0, 1) for t in qkv)).transpose(0, 1)
            for qkv in zip(q.split(self.spans), k.split(self.spans), v.split(self.spans), strict=True)
        ])


class _Replay:
    """The captured stack's answer: the layers over the windows the replay was handed."""

    def __init__(self, sub):
        self.sub = sub

    def run(self, static_inputs, request_ids, seq_lens, real_bs):
        self.seq_lens = seq_lens
        self.sub.bind_node_state({AUDIO_TOKENS: _WindowedAttention(seq_lens)})
        return {"embeds": self.sub.encoder.encode(static_inputs["hidden"], None)}


@pytest.mark.parametrize("leased", [False, True], ids=["eager", "replayed"])
def test_packed_clips_split_by_the_encoder_s_own_window(leased):
    """Each clip of a packed step, over several conv chunks and attention
    windows, comes back as HF's encoder gives it alone, whether the step
    replays the captured stack or runs it under its own plan. Qwen3-Omni's
    ``n_window`` of 52 makes a 104-frame clip 13 embeddings, where the
    default window's count would claim 14."""
    hf_config = pytest.importorskip("transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe")
    hf_modeling = pytest.importorskip("transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe")
    config = hf_config.Qwen3OmniMoeAudioEncoderConfig(
        encoder_layers=1, d_model=32, encoder_attention_heads=2, encoder_ffn_dim=64, output_dim=16,
        downsample_hidden_size=8, n_window=52,
    )
    hf = hf_modeling.Qwen3OmniMoeAudioEncoder._from_config(config, attn_implementation="sdpa").eval()
    encoder = AuTEncoder(AuTEncoderConfig.from_hf(config.to_dict()), array=AUDIO_TOKENS).eval()
    encoder.load_weights(list(hf.state_dict().items()))
    sub = AudioEncoderSubmodule(encoder, config=None)  # Qwen3-Omni's node, fed log-mel features

    rids = ["a", "b", "c"]
    # one chunk; under one chunk; ten chunks over two attention windows
    clips = (torch.randn(128, 104), torch.randn(128, 60), torch.randn(128, 1000))
    rows = [sub.prepare_inputs(PREFILL_WALK, None, {"audio_features": [clip]}) for clip in clips]
    windows = [segment.span for segment in sub.declare_step(PREFILL_WALK, rids, rows).segments]
    sub.bind_node_state({AUDIO_TOKENS: _WindowedAttention(windows)})
    runner = _Replay(sub)
    # the forward replays the region only on a step that leased it
    engine_inputs = _engine_inputs(rids)
    engine_inputs.piecewise_runners[AUT_ENCODE] = runner
    if leased:
        engine_inputs.piecewise_leases = {AUT_ENCODE: SlotLease(slot=0, bucket=None)}
    with torch.no_grad():
        packed = sub.forward_batched(PREFILL_WALK, engine_inputs, **sub.preprocess(PREFILL_WALK, engine_inputs, rows))
        alone = [hf(clip, feature_lens=torch.tensor([clip.shape[-1]])).last_hidden_state for clip in clips]

    assert len(windows) == 4, "the long clip was not split over two attention windows"
    if leased:
        assert runner.seq_lens == windows, "the replay attended over windows other than the step's"
    assert [packed[rid]["audio_embeds"][0].shape for rid in rids] == [a.shape for a in alone], (
        "a packed clip's embeddings were split at a window other than the encoder's"
    )
    for rid, ref in zip(rids, alone, strict=True):
        torch.testing.assert_close(packed[rid]["audio_embeds"][0], ref, rtol=1e-4, atol=1e-4)


def test_encoder_replays_exactly_when_leased():
    """The forward replays when its step leased the region and runs eagerly
    otherwise, whatever the runner's buckets allow: ``can_lease`` may have
    refused a batch that fits one."""
    from mstar.model.components.aut_submodule import AUT_ENCODE

    class Runner:
        def can_run(self, batch_size, total_tokens):
            return True

        def run(self, **kwargs):
            self.ran = kwargs
            return {"embeds": "replayed"}

    sub, runner = object.__new__(Qwen3ASREncoderSubmodule), Runner()

    def replay(leases):
        engine_inputs = SimpleNamespace(
            piecewise_runners={AUT_ENCODE: runner}, piecewise_leases=leases, request_ids=["a", "b"],
        )
        return sub._replay_encode(engine_inputs, torch.zeros(12, 8), [4, 8])

    assert replay({}) is None
    assert not hasattr(runner, "ran")
    assert replay({AUT_ENCODE: object()}) == "replayed"
    assert runner.ran["seq_lens"] == [4, 8] and runner.ran["real_bs"] == 2


def test_encoder_packs_a_step_only_up_to_its_largest_capture():
    """Past the largest captured token count a step runs its clips one by one,
    so an eager step's activations are one clip's, not the whole batch's."""
    model = _make_model()
    sub = _encoder_submodule(model.config)
    # the windows a row holds, as the model sizes its resource (a step's windows gate it too)
    (ragged,) = (s for s in node_resources(model) if isinstance(s, RaggedAttentionSpec))
    resource = SimpleNamespace(
        max_segments_per_request=ragged.config.max_segments_per_request, run=lambda q, k, v, label: q,
    )
    sub.bind_node_state(node_handles(model, "audio_encoder", {AUT_ATTN: resource}))
    top = sub.ENCODE_TOKEN_BUCKETS[-1]

    def rows(*lens):
        return [NodeInputs(input_seq_len=n) for n in lens]

    assert sub.can_batch(None, rows(top - 100, 100))
    assert not sub.can_batch(None, rows(top - 100, 101))
    assert sub.can_batch(None, rows(5 * top))


def _llm_submodule(cfg):
    return Qwen3ASRLLMSubmodule(
        SimpleNamespace(embed_dtype=torch.float32), cfg, (audio_encoder(),), text_prompts=False,
    )


def test_llm_captures_decode_and_the_whole_prompt_only():
    """Every prompt carries its clip: decode and the audio prefill capture, no
    text-only or mixed step. A captured prefill is capped by its capture and
    an eager one not at all, as before the scaffold."""
    cfg = _tiny_config()
    sub = _llm_submodule(cfg)
    configs = sub.get_accelerator_graph_configs(torch.device("cpu"))
    assert {walk for c in configs for walk in c.replay_graph_walks} == {DECODE_WALK, PREFILL_WALK}
    assert set(_make_model().get_graph_walk_graphs()) == {DECODE_WALK, PREFILL_WALK}
    (prefill,) = [c for c in configs if PREFILL_WALK in c.replay_graph_walks]
    assert prefill.make_node_input(7).tensor_inputs[MEDIA_EMBEDS].shape == (7, cfg.text.hidden_size)
    assert prefill.caps_eager_batch_size and sub.max_batch_size(PREFILL_WALK) is None


def test_llm_check_stop():
    cfg = _tiny_config()
    sub = _llm_submodule(cfg)

    class _Cfg:
        ignore_eos = False

    def info(walk, decoded, max_tokens=4096):
        # the walk plan marks the prefill, the step before decode, FINAL_PREFILL
        return type("I", (), {"graph_walk": walk, "max_tokens": max_tokens,
                              "resource_configs": {"sampler": _Cfg()},
                              "dynamic_loop_iter_counts": {"decode_loop": decoded},
                              "step_metadata": {FINAL_PREFILL: walk == PREFILL_WALK}})()

    word, im_end, eot = ({"new_token": [torch.tensor([t])]} for t in (1234, IM_END, EOT))
    # a stop token first ends the request: there is no decode loop yet
    assert sub.check_stop("r", info(PREFILL_WALK, 0), im_end) == {END_PARTITION}
    # any other walk outside the loop may be followed by one the transition runs
    assert sub.check_stop("r", info("detect_language", 0), im_end) == set()
    # a budget of 1 ends at the prefill, before the loop exists to cap it
    assert sub.check_stop("r", info(PREFILL_WALK, 0, max_tokens=1), word) == {END_PARTITION}
    assert sub.check_stop("r", info(DECODE_WALK, 0), im_end) == {"decode_loop"}
    assert sub.check_stop("r", info(DECODE_WALK, 0), eot) == {"decode_loop"}
    assert sub.check_stop("r", info(DECODE_WALK, 0), word) == set()
    # the budget is the loop cap's to end
    assert sub.check_stop("r", info(DECODE_WALK, 9, max_tokens=10), word) == set()


def test_llm_check_stop_batched_agrees_with_per_request():
    cfg = _tiny_config()
    sub = _llm_submodule(cfg)

    def info(walk, decoded, max_tokens=4096, ignore_eos=False):
        return type("I", (), {"graph_walk": walk, "max_tokens": max_tokens,
                              "resource_configs": {"sampler": type("C", (), {"ignore_eos": ignore_eos})()},
                              "dynamic_loop_iter_counts": {"decode_loop": decoded},
                              "step_metadata": {FINAL_PREFILL: walk == PREFILL_WALK}})()

    # rows in forward order, plus a padding row a replay leaves at the end
    tokens = torch.tensor([IM_END, 1234, EOT, IM_END, IM_END, 0])
    row_rids = ("im_end", "word", "eot", "ignored", "prefill")
    infos = {
        "im_end": info(DECODE_WALK, 0),
        "word": info(DECODE_WALK, 0),
        "eot": info(DECODE_WALK, 0),
        "ignored": info(DECODE_WALK, 0, ignore_eos=True),
        "prefill": info(PREFILL_WALK, 0),
    }
    check = list(reversed(row_rids))  # not forward order
    host_rows = HostRows(row_rids, {"new_token": tokens})
    batched = sub.check_stop_batched(check, infos, host_rows)
    per_request = {}
    for i, rid in enumerate(row_rids):
        got = sub.check_stop(rid, infos[rid], {"new_token": [tokens[i:i + 1]]})
        if got:
            per_request[rid] = got
    assert batched == per_request == {
        "im_end": {"decode_loop"}, "eot": {"decode_loop"}, "prefill": {END_PARTITION},
    }
    assert sub.check_stop_batched(["word"], infos, HostRows(("word",), {})) is None


def test_engine_stop_check_takes_the_batched_path():
    """The engine's stop check reaches the batched path rather than falling
    back to one ``check_stop`` per row."""
    from mstar.testing_utils.engine import make_engine, make_mgmt

    sub = _llm_submodule(_tiny_config())

    def per_request(*args):
        raise AssertionError("fell back to the per-request stop check")

    sub.check_stop = per_request
    infos = {
        rid: type("I", (), {
            "graph_walk": DECODE_WALK, "max_tokens": 4096,
            "resource_configs": {"sampler": type("C", (), {"ignore_eos": False})()},
            "dynamic_loop_iter_counts": {"decode_loop": 0},
        })()
        for rid in ("end", "word")
    }
    failures = {}
    batch = SimpleNamespace(
        node_name="llm", request_ids=["end", "word"], per_request_info_wrapped=infos,
        register_failure=failures.setdefault,
    )
    engine = make_engine(_submodules={"llm": make_mgmt(submodule=sub)})
    tokens = torch.tensor([[IM_END], [1234]])
    stops = engine.check_stop_for_batch(batch, {}, host_rows=HostRows(("end", "word"), {"new_token": tokens}),
    )
    assert stops == {"end": {"decode_loop"}} and not failures


# --------------------------------------------------------------------------
# model: graph, resources, walk plan
# --------------------------------------------------------------------------


def test_graph_resources_and_walk_plan():
    model = _make_model()
    walks = model.get_graph_walk_graphs()
    assert set(walks) == {PREFILL_WALK, DECODE_WALK} and model.nodes == [LLM_NODE, ENCODER_NODE]
    # no text walk to rebuild a dropped request on, so the worker starts with no rebuild policy
    Rebuilds(model.rebuild_policies(), walks)
    specs = node_resources(model)
    ragged = next(s for s in specs if isinstance(s, RaggedAttentionSpec))
    assert ragged.nodes == {ENCODER_NODE} and ragged.config.num_qo_heads == 4 and ragged.config.head_dim == 16
    cfg = model.config
    frames = cfg.max_audio_samples // cfg.hop_length
    expected = -(-frames // cfg.audio.n_window_infer)  # windows, rounded up
    assert ragged.config.max_segments_per_request == model.max_windows_per_request == expected
    kv = next(s for s in specs if isinstance(s, KVSpec))
    assert kv.nodes == {LLM_NODE} and kv.config.num_kv_heads == 2 and kv.config.max_num_pages == model.KV_PAGES
    (attn,) = [s for s in specs if hasattr(getattr(s, "config", None), "decode_tensor_cores")]
    assert attn.config.decode_tensor_cores is False  # narrow GQA: the CUDA-core decode kernel
    assert model.get_max_output_tokens() == 4096 and model.get_max_output_tokens(max_output_tokens=8) == 8

    layout = {"offset": [5], "tokens": [37], "output": ["audio_embeds"], "grid": [[]]}
    # the prefill splices the audio where process_prompt put its placeholders
    assert model.walk_plan(
        "default", ["audio", "text"], ["text"], {"audio": [object()], "text_inputs": [object()]},
        {MEDIA_LAYOUT: layout},
    ) == [
        WalkStep(PREFILL_WALK, step_metadata={MEDIA_LAYOUT: layout, FINAL_PREFILL: True}),
        WalkStep(DECODE_WALK, bind={"text_inputs": "new_token"}),
    ]


def test_llm_weight_remap():
    remap = Qwen3ASRModel._llm_remap
    assert remap("thinker.model.layers.3.self_attn.q_proj.weight") == "layers.3.self_attn.q_proj.weight"
    assert remap("thinker.model.embed_tokens.weight") == "embed_tokens.weight"
    assert remap("thinker.lm_head.weight") == "lm_head.weight"
    assert remap("thinker.audio_tower.conv2d1.weight") is None


# --------------------------------------------------------------------------
# wiring
# --------------------------------------------------------------------------


@pytest.mark.parametrize("key,repo", [
    ("qwen3_asr", "Qwen/Qwen3-ASR-1.7B"),
    ("qwen3_asr_realtime", "Qwen/Qwen3-ASR-0.6B"),
])
def test_registry_cli_config_and_benchmark_entries_agree(key, repo):
    from benchmark.base import ModelType, RequestType
    from mstar.cli.main import DEFAULT_CONFIGS, _next_steps

    assert get_model_class(key) is Qwen3ASRModel
    assert HF_MODELS[key] == {"model_path_hf": repo}
    assert DEFAULT_CONFIGS[key] == f"{key}.yaml"
    serving = yaml.safe_load((REPO / "configs" / f"{key}.yaml").read_text())
    assert serving["model"] == key and serving["node_groups"][0]["node_names"] == [ENCODER_NODE, LLM_NODE]
    assert set(serving["resources"]) == {KV_CACHE}
    bench = ModelType(key).inst()
    assert bench.get_hf_url() == repo and bench.get_supported_modalities() == {RequestType.A2T}
    assert "transcribe(" in _next_steps(key, "0.0.0.0", 8000)


# --------------------------------------------------------------------------
# OpenAI adapter
# --------------------------------------------------------------------------


def test_openai_adapter_parses_language_line_and_continues_hypotheses():
    from mstar.api_server.openai import adapters
    from mstar.api_server.openai.protocol import TranscriptionRequest

    for key in ("qwen3_asr", "qwen3_asr_realtime", "whisper_large_v3_turbo"):
        assert adapters.get_adapter(key).supports_transcriptions
    ad = adapters.get_adapter("qwen3_asr")
    assert ad.supports_realtime_transcription and ad.max_audio_seconds == 1200.0
    # no Whisper-style retry: a long window's text compresses past 2.4 anyway
    assert ad.compression_ratio_threshold is None
    with pytest.raises(ValueError, match="audio_pad"):
        ad.transcription_to_request(TranscriptionRequest(prompt="a <|audio_pad|> b"), "/tmp/a.wav")

    req = TranscriptionRequest(language="en", prompt="names: Ada")
    sa = ad.transcription_to_request(req, "/tmp/a.wav")
    assert sa.model_kwargs == {"language": "en", "initial_prompt": "names: Ada"}
    step = ad.realtime_step_request(req, "/tmp/a.wav", "language English<asr_text> so far")
    assert step.model_kwargs["assistant_prefix"] == "language English<asr_text> so far"

    free = TranscriptionRequest()
    t = ad.parse_transcript("language English<asr_text> Hello there.", free)
    assert (t.text, t.language) == ("Hello there.", "en")  # ISO code, like Whisper's language token
    assert ad.parse_transcript("language Cantonese<asr_text> x", free).language == "yue"
    assert ad.parse_transcript("language Klingon<asr_text> x", free).language == "Klingon"
    assert ad.parse_transcript("language None<asr_text>", free).language is None
    assert ad.parse_transcript(" plain words ", req).text == "plain words"
    # a repetition loop is collapsed in the finished transcript, as the
    # reference SDK does; the partial parse a realtime step holds text back by
    # is left as it is, so a longer hypothesis still parses to a longer text
    looped = "language English<asr_text>yes" + " no" * 40
    parsed = ad.parse_transcript(looped, free)
    assert parsed.text == "yes" + " no" * 40 and parsed.language == "en"
    assert ad.final_text(parsed.text) == "yes no"
    # merging a window's text applies the same cut and keeps the language
    from mstar.api_server.openai.audio_windows import Window
    from mstar.api_server.openai.transcription_driver import merge_windows

    merged = merge_windows([Window(path="w.wav", offset=0.0, duration=5.0, raw_text=looped)], ad, free)
    assert merged.text == "yes no" and merged.language == "en"
    assert ad.parse_transcript(" plain words ", req).language == "en"
    # the stream shows nothing until the language line has closed, then only the text after the tag
    assert ad.stream_text("language") == "" and ad.stream_text("language English") == ""
    assert ad.stream_text("language English<asr_text> Hello") == " Hello"
    assert ad.stream_text(" Hello there") == " Hello there"  # forced language, no line to hide


def test_config_yaml_needs_a_concurrency_cap_the_pages_can_hold():
    model = _make_model()
    with pytest.raises(ValueError, match="max_concurrent_requests"):
        model.validate_config_yaml({"model": "qwen3_asr"}, "x.yaml")
    with pytest.raises(ValueError, match="max_num_pages"):
        model.validate_config_yaml(
            {"max_concurrent_requests": 64, "resources": {"kv_cache": {"max_num_pages": 32}}}, "x.yaml",
        )
    model.validate_config_yaml(
        {"max_concurrent_requests": 64, "resources": {"kv_cache": {"max_num_pages": 2048}}}, "x.yaml",
    )


def test_request_kwargs_are_checked_before_the_conductor_reads_them():
    """The API normalized numeric strings already; the model coerces nothing."""
    model = _make_model()
    assert model.get_max_output_tokens(max_output_tokens=32) == 32
    for bad in ("32", "abc"):
        with pytest.raises(ValueError, match="max_output_tokens"):
            model.get_max_output_tokens(max_output_tokens=bad)
    cfgs = model.get_request_resource_configs([], [], {"temperature": 0.5, "ignore_eos": True})
    assert cfgs["sampler"].temperature == 0.5 and cfgs["sampler"].ignore_eos is True
    for key, bad in (("top_p", "abc"), ("temperature", "0.5"), ("ignore_eos", "true")):
        with pytest.raises(ValueError, match=key):
            model.get_request_resource_configs([], [], {key: bad})


def test_decode_loop_emits_its_one_signal_inline_and_loops_it_back_on_the_device(monkeypatch):
    """A decode step routes one signal, the sampled token: back to the LLM and to
    the client. With slot masters the node keeps the loop-back on the device and
    the worker sends the batch's tokens inline, so the step stores no tensor per
    request and nothing accumulates for the end of the loop."""
    from mstar.graph.special_destinations import EMIT_TO_CLIENT
    from mstar.model.qwen3_asr.config import SAMPLER

    model = _make_model()
    decode = model.get_graph_walk_graphs()[DECODE_WALK]
    assert [(e.next_node, e.name) for e in decode.section.outputs] == [
        (LLM_NODE, "text_inputs"), (EMIT_TO_CLIENT, "text_inputs"),
    ]
    assert not decode.accumulated_outputs

    cfg = _tiny_config()
    sub = _llm_submodule(cfg)
    sub.node_resources = {SAMPLER: type("S", (), {"has_slot_masters": True})()}
    assert sub.device_loopback_signals(DECODE_WALK) == frozenset({"text_inputs"})
    assert sub.device_loopback_signals(PREFILL_WALK) == frozenset()
    assert sub.inline_signals(DECODE_WALK) == {"text_inputs": "new_token"}
    assert sub.inline_signals(PREFILL_WALK) == {}
    # a loop-back row brings no ids; preprocess reads them off the sampler
    row = sub.prepare_inputs(DECODE_WALK, None, {}, has_loopback=True)
    assert row.input_ids is None and row.input_seq_len == 1
    assert sub.uniform_row_inputs(DECODE_WALK, has_loopback=True).input_seq_len == 1
    routed = sub.prepare_inputs(DECODE_WALK, None, {"text_inputs": [torch.tensor([7])]})
    # the last token is a padding row's, past the batch's inputs
    resource = type("S", (), {"loopback_tokens": staticmethod(lambda rids: torch.tensor([11, 12, 13, 14]))})()
    sub.bind_state({KV_CACHE: None, SAMPLER: SimpleNamespace(_open=True, rows=("a", "b", "c", "d"), resource=resource)})
    ids = sub.preprocess(DECODE_WALK, _engine_inputs("abc"), [row, routed, row])["input_ids"]
    assert ids.tolist() == [11, 7, 13, 14], "a row from elsewhere brings its token, and a replay keeps its padding rows"
    # without slot masters (or MSTAR_DEVICE_LOOPBACK=0) the tensor path stays
    monkeypatch.setenv("MSTAR_DEVICE_LOOPBACK", "0")
    assert sub.device_loopback_signals(DECODE_WALK) == frozenset()


def test_the_transcription_route_sees_the_keys_qwen3_asr_reads():
    """The long-form route carries earlier windows' text only to a model that reads
    ``initial_prompt``, and logs any key a model doesn't declare as ignored."""
    declared = _make_model().request_kwargs()
    assert {"initial_prompt", "language", "assistant_prefix"} <= declared
    assert "timestamps" not in declared
    from mstar.api_server.openai.transcription_driver import _reads

    api = SimpleNamespace(model=_make_model())
    assert all(_reads(api, key) for key in ("initial_prompt", "language", "assistant_prefix"))
    assert not _reads(api, "timestamps")
