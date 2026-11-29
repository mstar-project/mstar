"""CPU tests for the Kokoro integration: tiny random weights, no checkpoint.

Covers the pieces that must hold for a padded batch to equal single requests
(masked BiLSTM, per-row STFT, the whole synthesizer), the checkpoint name
mapping and weight-norm folding, voice blends, sentence chunking, the model
contract (graph, state machine, prompt tensors) and the synthesis submodule's
loop iteration.
"""

from __future__ import annotations

import collections
import importlib.machinery
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
import yaml

sys.path.insert(0, ".")

from mstar.conductor.request_info import CurrentForwardPassInfo, WalkStep  # noqa: E402
from mstar.graph.base import GraphNode, Loop  # noqa: E402
from mstar.graph.special_destinations import EMIT_TO_CLIENT  # noqa: E402
from mstar.model.kokoro import g2p  # noqa: E402
from mstar.model.kokoro.components import KokoroTTS  # noqa: E402
from mstar.model.kokoro.components.lstm import MaskedBiLSTM  # noqa: E402
from mstar.model.kokoro.components.stft import RealSTFT  # noqa: E402
from mstar.model.kokoro.config import (  # noqa: E402
    AUDIO_CHUNK,
    BOUNDARY_TOKEN_ID,
    CHUNK_LENGTHS,
    CHUNK_LOOP,
    PHONEME_IDS,
    REF_STYLE,
    SPEED,
    SYNTH_NODE,
    SYNTH_WALK,
    KokoroBertConfig,
    KokoroISTFTNetConfig,
    KokoroModelConfig,
)
from mstar.model.kokoro.g2p import Chunk, G2PFrontend  # noqa: E402
from mstar.model.kokoro.kokoro_model import KokoroModel  # noqa: E402
from mstar.model.kokoro.submodules import KokoroSynthSubmodule, noise_key  # noqa: E402
from mstar.model.kokoro.voices import VoiceRegistry  # noqa: E402
from mstar.model.kokoro.weight_loader import fold_weight_norm, remap_name  # noqa: E402
from mstar.model.registry import HF_MODELS, get_model_class  # noqa: E402
from mstar.model.submodule_base import ModelInputsFromEngine  # noqa: E402

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "kokoro.yaml"
VOCAB = {c: i + 1 for i, c in enumerate("abcdefghij .,!?")}


def tiny_config() -> KokoroModelConfig:
    return KokoroModelConfig(
        n_token=len(VOCAB) + 1,
        hidden_dim=16,
        style_dim=8,
        n_layer=1,
        max_dur=6,
        vocab=VOCAB,
        plbert=KokoroBertConfig(
            hidden_size=16, num_attention_heads=2, intermediate_size=32, max_position_embeddings=32,
            num_hidden_layers=2, embedding_size=8,
        ),
        istftnet=KokoroISTFTNetConfig(
            upsample_kernel_sizes=[4, 8], upsample_rates=[2, 4], gen_istft_hop_size=5, gen_istft_n_fft=20,
            resblock_dilation_sizes=[[1, 3], [1, 3]], resblock_kernel_sizes=[3, 5], upsample_initial_channel=16,
        ),
        decoder_hidden=24,
        asr_res_dim=4,
        chunk_target_phonemes=12,
        max_chunks=8,
    )


def tiny_model(seed: int = 0) -> KokoroTTS:
    torch.manual_seed(seed)
    model = KokoroTTS(tiny_config()).eval()
    model.fuse_lstm_directions()
    model.decoder.generator.m_source.deterministic = True
    return model


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).norm() / b.norm().clamp(min=1e-12)).item()


# --------------------------------------------------------------------------
# components
# --------------------------------------------------------------------------


def test_masked_bilstm_matches_packed_bidirectional():
    torch.manual_seed(0)
    ref = torch.nn.LSTM(6, 5, batch_first=True, bidirectional=True)
    ours = MaskedBiLSTM(6, 5)
    state = ref.state_dict()
    ours.fwd.load_state_dict({k: v for k, v in state.items() if not k.endswith("_reverse")})
    ours.bwd.load_state_dict({k[: -len("_reverse")]: v for k, v in state.items() if k.endswith("_reverse")})
    x = torch.randn(3, 7, 6)
    lengths = torch.tensor([7, 4, 1])
    packed = torch.nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
    expected, _ = torch.nn.utils.rnn.pad_packed_sequence(ref(packed)[0], batch_first=True, total_length=7)
    # both directions run as one block-diagonal LSTM
    ours.fuse()
    out = ours(x, lengths)
    assert torch.allclose(out, expected, atol=1e-6)
    assert out[1, 4:].abs().sum() == 0 and out[2, 1:].abs().sum() == 0
    # the fused LSTM is in the module tree, so a later dtype or device move reaches it
    ours.double()
    assert torch.allclose(ours(x.double(), lengths), expected.double(), atol=1e-6)


def test_real_stft_inverse_matches_torch_istft_per_row():
    stft = RealSTFT(20, 5)
    torch.manual_seed(0)
    frames = torch.tensor([41, 25])
    magnitude = torch.rand(2, 11, 41) * 0.2
    phase = torch.rand(2, 11, 41) * 6.2 - 3.1
    out = stft.inverse(magnitude, phase, frames)
    window = torch.hann_window(20, periodic=True)
    for row, n in enumerate(frames.tolist()):
        z = magnitude[row, :, :n] * torch.exp(1j * phase[row, :, :n])
        expected = torch.istft(z, 20, hop_length=5, win_length=20, window=window)
        assert torch.allclose(out[row, : expected.numel()], expected, atol=1e-6)


def test_real_stft_transform_matches_torch_stft_per_row():
    stft = RealSTFT(20, 5)
    torch.manual_seed(0)
    lengths = torch.tensor([300, 120])
    x = torch.randn(2, 300)
    x[1, 120:] = 0
    magnitude, phase, frame_lengths = stft.transform(x, lengths)
    window = torch.hann_window(20, periodic=True)
    for row, n in enumerate(lengths.tolist()):
        z = torch.stft(x[row, :n], 20, hop_length=5, win_length=20, window=window, return_complex=True)
        m = int(frame_lengths[row])
        assert m == z.shape[-1]
        # a batched FFT and a single-row FFT differ in the last bit, so compare
        # magnitudes with a tolerance and phases modulo a full turn
        assert torch.allclose(magnitude[row, :, :m], z.abs(), atol=1e-5)
        wrapped = (phase[row, :, :m] - z.angle() + torch.pi) % (2 * torch.pi) - torch.pi
        assert wrapped.abs().max() < 1e-4
        assert magnitude[row, :, m:].abs().sum() == 0


def test_synthesizer_batch_equals_single_requests():
    model = tiny_model()
    ids = [torch.tensor([0, 1, 5, 3, 9, 2, 0]), torch.tensor([0, 4, 4, 0]), torch.tensor([0, 7, 1, 2, 8, 6, 3, 5, 0])]
    styles = torch.randn(3, 16)
    speeds = torch.tensor([1.0, 0.8, 1.4])
    padded = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=BOUNDARY_TOKEN_ID)
    lengths = torch.tensor([len(x) for x in ids])
    with torch.no_grad():
        audio, frame_lengths, pred_dur = model(padded, lengths, styles, speeds)
        for row, x in enumerate(ids):
            single_audio, single_frames, single_dur = model(x[None], lengths[row : row + 1], styles[row : row + 1],
                                                            speeds[row : row + 1])
            assert torch.equal(pred_dur[row, : len(x)], single_dur[0])
            assert pred_dur[row, len(x) :].sum() == 0
            assert int(frame_lengths[row]) == int(single_frames[0]) == int(single_dur.sum())
            n = int(single_frames[0]) * model.config.samples_per_frame
            assert single_audio.shape[-1] == n
            assert rel_l2(audio[row, :n], single_audio[0]) < 5e-3
            assert audio[row, n:].abs().sum() == 0


def test_speed_scales_durations():
    model = tiny_model()
    ids = torch.tensor([[0, 1, 5, 3, 9, 2, 0]])
    lengths = torch.tensor([7])
    style = torch.randn(1, 16)
    with torch.no_grad():
        _, _, slow = model.encode_text(ids, lengths, style, torch.tensor([0.5]))
        _, _, fast = model.encode_text(ids, lengths, style, torch.tensor([2.0]))
    assert slow.sum() > fast.sum()


# --------------------------------------------------------------------------
# weights
# --------------------------------------------------------------------------


def test_fold_weight_norm_matches_torch():
    torch.manual_seed(0)
    conv = torch.nn.utils.weight_norm(torch.nn.Conv1d(4, 6, 3), dim=0)
    folded = fold_weight_norm(conv.weight_g.data, conv.weight_v.data)
    assert torch.allclose(folded, conv.weight, atol=1e-7)


@pytest.mark.parametrize(
    ("checkpoint_key", "expected"),
    [
        (
            "bert.encoder.albert_layer_groups.0.albert_layers.0.attention.query.weight",
            "bert.layer.attention.query.weight",
        ),
        ("bert.encoder.albert_layer_groups.0.albert_layers.0.ffn.weight", "bert.layer.ffn.linear_in.weight"),
        ("bert.encoder.albert_layer_groups.0.albert_layers.0.ffn_output.bias", "bert.layer.ffn.linear_out.bias"),
        ("bert.encoder.embedding_hidden_mapping_in.weight", "bert.mapping_in.weight"),
        ("bert.embeddings.LayerNorm.weight", "bert.embeddings.LayerNorm.weight"),
        ("bert.pooler.weight", None),
        ("predictor.text_encoder.lstms.0.weight_ih_l0_reverse", "predictor.text_encoder.lstms.0.bwd.weight_ih_l0"),
        ("predictor.shared.bias_hh_l0", "predictor.shared.fwd.bias_hh_l0"),
        ("predictor.duration_proj.linear_layer.weight", "predictor.duration_proj.weight"),
        ("text_encoder.cnn.1.1.gamma", "text_encoder.cnn.1.1.gamma"),
        ("decoder.generator.resblocks.2.alpha1.0", "decoder.generator.resblocks.2.alpha1.0"),
    ],
)
def test_remap_name(checkpoint_key, expected):
    assert remap_name(checkpoint_key) == expected


def test_remapped_checkpoint_names_cover_every_parameter():
    """Every parameter of the M* module is reachable from a checkpoint key
    written in the upstream naming, and vice versa (modulo the pooler)."""
    # the checkpoint loads before the LSTM directions fuse
    model = KokoroTTS(tiny_config())
    params = set(dict(model.named_parameters()))
    # Invert the mapping for the names that differ, then check round trip.
    inverse = {
        "bert.mapping_in.": "bert.encoder.embedding_hidden_mapping_in.",
        "bert.layer.ffn.linear_in.": "bert.encoder.albert_layer_groups.0.albert_layers.0.ffn.",
        "bert.layer.ffn.linear_out.": "bert.encoder.albert_layer_groups.0.albert_layers.0.ffn_output.",
        "bert.layer.": "bert.encoder.albert_layer_groups.0.albert_layers.0.",
        "predictor.duration_proj.": "predictor.duration_proj.linear_layer.",
    }
    for name in params:
        upstream = name
        for ours, theirs in inverse.items():
            if upstream.startswith(ours):
                upstream = theirs + upstream[len(ours) :]
                break
        upstream = upstream.replace(".fwd.", ".").replace(".bwd.", ".")
        if ".bwd." in name:
            upstream += "_reverse"
        if ".attention.qkv." in name:
            continue  # fused from query/key/value by the stacked rules
        assert remap_name(upstream) == name, (upstream, name)


# --------------------------------------------------------------------------
# voices
# --------------------------------------------------------------------------


@pytest.fixture
def voices_dir(tmp_path):
    torch.manual_seed(0)
    for name in ("af_heart", "af_sky", "am_adam"):
        torch.save(torch.randn(510, 1, 16), tmp_path / f"{name}.pt")
    return tmp_path


def test_voice_registry_blends(voices_dir):
    registry = VoiceRegistry(voices_dir, pack_rows=510, style_dim=8)
    assert registry.names == ["af_heart", "af_sky", "am_adam"]
    heart, sky, adam = (registry.pack(n) for n in registry.names)
    assert registry.parse_blend("af_heart(2)+af_sky") == [("af_heart", 2.0), ("af_sky", 1.0)]
    assert registry.parse_blend("af_heart-am_adam(0.5)") == [("af_heart", 1.0), ("am_adam", -0.5)]
    assert torch.allclose(registry.resolve("af_heart(2)+af_sky"), (2 * heart + sky) / 3, atol=1e-6)
    assert torch.allclose(registry.resolve("af_heart,af_sky"), (heart + sky) / 2, atol=1e-6)
    assert torch.allclose(registry.resolve("af_heart-am_adam(0.5)"), (heart - 0.5 * adam) / 1.5, atol=1e-6)
    assert torch.equal(registry.style("af_sky", 37), sky[36])
    assert torch.equal(registry.style("af_sky", 0), sky[0]) and torch.equal(registry.style("af_sky", 9999), sky[509])
    assert registry.language_of("am_adam+af_sky") == "a"
    with pytest.raises(ValueError, match="Unknown Kokoro voice"):
        registry.resolve("bf_nobody")
    with pytest.raises(ValueError):
        registry.resolve("")


@pytest.mark.parametrize(
    "spec",
    [
        "-af_heart",  # negated style: 40 s of near-full-scale noise on the real model
        "af_heart-af_heart",  # cancels to a zero style
        "af_heart(1)-af_sky(2)",
        "af_heart(" + "9" * 400 + ")+af_sky",  # parses to inf, normalizes to NaN
    ],
)
def test_voice_registry_rejects_degenerate_blends(voices_dir, spec):
    registry = VoiceRegistry(voices_dir, pack_rows=510, style_dim=8)
    with pytest.raises(ValueError):
        registry.resolve(spec)


def test_voice_registry_blend_cache_is_bounded(voices_dir, monkeypatch):
    from mstar.model.kokoro import voices

    monkeypatch.setattr(voices, "MAX_CACHED_BLENDS", 4)
    registry = VoiceRegistry(voices_dir, pack_rows=510, style_dim=8)
    for i in range(10):
        registry.resolve(f"af_heart({i + 1})+af_sky")
    assert list(registry._blends) == [f"af_heart({i + 1})+af_sky" for i in range(6, 10)]
    registry.resolve("af_heart(7)+af_sky")  # a hit moves to the back of the eviction order
    registry.resolve("am_adam+af_sky")
    assert "af_heart(7)+af_sky" in registry._blends and "af_heart(8)+af_sky" not in registry._blends
    # single voices come from the pack cache and never take a blend slot
    assert registry.resolve("af_sky") is registry.pack("af_sky") and "af_sky" not in registry._blends


# --------------------------------------------------------------------------
# G2P chunking
# --------------------------------------------------------------------------


def _tok(phonemes, text=None, whitespace=" "):
    return SimpleNamespace(phonemes=phonemes, text=text or phonemes, whitespace=whitespace)


def _sentence(words, end="."):
    tokens = [_tok(w) for w in words]
    tokens[-1].whitespace = ""
    tokens.append(_tok(end, whitespace=" "))
    return tokens


def test_split_sentences_and_pack():
    quoted = _sentence(["ef"], end="?")
    quoted[-1].whitespace = ""  # the question mark closes against the quote
    tokens = _sentence(["ab", "cd"]) + quoted + [_tok("”", whitespace=" ")] + _sentence(["gh", "ij"])
    sentences = g2p.split_sentences(tokens)
    assert [g2p._tokens_phonemes(s) for s in sentences] == ["ab cd.", "ef?”", "gh ij."]
    chunks = g2p.chunk_tokens(tokens, target=12, hard_max=510)
    assert [c.phonemes for c in chunks] == ["ab cd. ef?”", "gh ij."]
    assert chunks[0].text == "ab cd. ef?”"


def test_long_sentence_is_split_at_clauses_then_words():
    tokens = _sentence(["aaaa", "bbbb"], end=",") + _sentence(["cccc", "dddd"], end=";") + _sentence(["eeee", "ffff"])
    chunks = g2p.chunk_tokens(tokens, target=8, hard_max=16)
    assert all(len(c.phonemes) <= 16 for c in chunks)
    assert " ".join(c.phonemes for c in chunks) == "aaaa bbbb, cccc dddd; eeee ffff."
    # a single word longer than the window is cut to fit rather than dropped
    huge = [_tok("x" * 40, whitespace="")]
    assert [len(c.phonemes) for c in g2p.chunk_tokens(huge, target=8, hard_max=16)] == [16, 16, 8]


def test_no_chunk_exceeds_the_window():
    # a spelled-out long number is one token with spaces inside: cut at the last space that fits
    number = _sentence(["naɪn " * 12])
    chunks = g2p.chunk_tokens(_sentence(["ab"]) + number, target=8, hard_max=16)
    assert all(len(c.phonemes) <= 16 for c in chunks)
    assert " ".join(c.phonemes for c in chunks).split() == ["ab."] + ["naɪn"] * 12 + ["."]
    assert g2p.split_phonemes("aaaa bbbb cccc", 9) == ["aaaa bbbb", "cccc"]
    assert g2p.split_phonemes("  ", 9) == []
    # the string-level G2P (espeak, ja, zh) splits too instead of truncating
    chunks = g2p.chunk_phoneme_strings([("A.", "a" * 20), ("B.", "bb.")], target=8, hard_max=8)
    assert [c.phonemes for c in chunks] == ["a" * 8, "a" * 8, "aaaa bb."]
    assert [c.text for c in chunks] == ["A.", "A.", "A. B."]


def test_chunk_phoneme_strings_packs_sentences():
    pairs = [("A.", "aa."), ("B.", "bb."), ("C.", "cc."), ("D.", "dd.")]
    chunks = g2p.chunk_phoneme_strings(pairs, target=7, hard_max=510)
    assert [c.phonemes for c in chunks] == ["aa. bb.", "cc. dd."]
    chunks = g2p.chunk_phoneme_strings(pairs, target=11, hard_max=510, first_target=3)
    assert [c.phonemes for c in chunks] == ["aa.", "bb. cc. dd."]


def test_first_chunk_stays_short_for_time_to_first_audio():
    tokens = _sentence(["ab"]) + _sentence(["cd", "ef"]) + _sentence(["gh"]) + _sentence(["ij"])
    chunks = g2p.chunk_tokens(tokens, target=100, hard_max=510, first_target=5)
    assert [c.phonemes for c in chunks] == ["ab.", "cd ef. gh. ij."]
    # without a first-chunk target everything packs under the main target
    assert [c.phonemes for c in g2p.chunk_tokens(tokens, target=100, hard_max=510)] == ["ab. cd ef. gh. ij."]


def test_missing_spacy_model_gives_an_install_hint(monkeypatch):
    import types

    fake_en = types.SimpleNamespace(G2P=lambda **kwargs: (_ for _ in ()).throw(OSError("[E050] Can't find model")))
    monkeypatch.setitem(sys.modules, "misaki", types.SimpleNamespace(en=fake_en))
    monkeypatch.setitem(sys.modules, "misaki.en", fake_en)
    frontend = G2PFrontend(chunk_target=40, max_phonemes=510, espeak_fallback=False)
    with pytest.raises(ImportError, match="spacy download en_core_web_sm"):
        frontend.backend("a")


def test_misaki_english_g2p_if_available():
    pytest.importorskip("misaki")
    pytest.importorskip("spacy")
    frontend = G2PFrontend(chunk_target=40, max_phonemes=510, espeak_fallback=False)
    try:
        chunks = frontend.chunk("Hello world. This is a test! Another sentence here?", "a")
    except (ImportError, OSError) as exc:  # spaCy model not downloaded
        pytest.skip(f"misaki English G2P unavailable: {exc}")
    assert len(chunks) >= 2 and all(0 < len(c.phonemes) <= 510 for c in chunks)
    assert chunks[0].phonemes.startswith("h")


# --------------------------------------------------------------------------
# model contract
# --------------------------------------------------------------------------


class _StubG2P:
    def __init__(self, chunks, unavailable=()):
        self.chunks = chunks
        self.calls = []
        self.backends = []
        self.unavailable = set(unavailable)

    def available(self, lang):
        return lang not in self.unavailable

    def backend(self, lang):
        self.backends.append(lang)

    def chunk(self, text, lang):
        if lang in self.unavailable:
            raise ImportError(f"Kokoro G2P for language {lang!r} needs `pip install 'misaki[zh]'`")
        self.calls.append((text, lang))
        return self.chunks

    def chunk_phonemes(self, phonemes):
        return [Chunk("", phonemes)]


def make_model(voices_dir, chunks=None) -> KokoroModel:
    model = object.__new__(KokoroModel)
    model.config = tiny_config()
    model.default_lang = None
    model.voices = VoiceRegistry(voices_dir, pack_rows=510, style_dim=8)
    model.g2p = _StubG2P(chunks or [Chunk("Hello.", "ab cd."), Chunk("Bye!", "efg!")])
    model._submodule_cache = {}
    return model


def test_deployment_overrides_reach_the_config(voices_dir, tmp_path, monkeypatch):
    import json

    from mstar.model.kokoro import kokoro_model as km

    (tmp_path / "config.json").write_text(json.dumps({"vocab": VOCAB, "n_token": len(VOCAB) + 1}))
    (tmp_path / "voices").mkdir()
    for name in ("af_heart", "bf_alice"):
        torch.save(torch.randn(510, 1, 256), tmp_path / "voices" / f"{name}.pt")
    monkeypatch.setattr(km, "_resolve_snapshot", lambda repo, cache, patterns: str(tmp_path))
    model = KokoroModel(
        str(tmp_path), lang_code="b", frame_buckets=[64, 128], max_batch_frames=512, default_voice="bf_alice"
    )
    assert model.config.frame_buckets == [64, 128] and model.config.max_batch_frames == 512
    assert model.get_default_voice() == "bf_alice" and model.default_lang == "b"
    with pytest.raises(ValueError, match="Unknown Kokoro option"):
        KokoroModel(str(tmp_path), hidden_dim=3)


def test_registry_and_config(voices_dir):
    assert get_model_class("kokoro") is KokoroModel
    assert HF_MODELS["kokoro"]["model_path_hf"] == "hexgrad/Kokoro-82M"
    config = yaml.safe_load(CONFIG_PATH.read_text())
    assert config["model"] == "kokoro"
    model = make_model(voices_dir)
    assert set(config["node_groups"][0]["node_names"]) == set(model.nodes) == {SYNTH_NODE}
    assert config["node_groups"][0]["graph_walks"] == [SYNTH_WALK]


def test_graph_is_one_streaming_loop(voices_dir):
    model = make_model(voices_dir)
    walks = model.get_graph_walk_graphs()
    loop = walks[SYNTH_WALK]
    assert isinstance(loop, Loop) and loop.name == CHUNK_LOOP and loop.max_iters == model.config.max_chunks
    node = loop.section
    assert isinstance(node, GraphNode) and node.name == SYNTH_NODE
    assert node.input_names == {PHONEME_IDS, REF_STYLE, SPEED}
    assert node.enable_async_scheduling is False
    emits = [e for e in node.outputs if e.next_node == EMIT_TO_CLIENT]
    assert [(e.name, e.output_modality) for e in emits] == [(AUDIO_CHUNK, "audio")]
    assert model.get_node_resources() == []


def test_process_prompt_tensors(voices_dir):
    model = make_model(voices_dir)
    out = model.process_prompt("Hello. Bye!", ["text"], ["audio"], voice="af_sky(2)+af_heart", speed=1.25)
    tensors = out.new_input_tensors
    ids, style, speed = tensors[PHONEME_IDS][0], tensors[REF_STYLE][0], tensors[SPEED][0]
    assert ids.shape == (2, 8) and out.metadata[CHUNK_LENGTHS] == [8, 6]  # "ab cd." -> 6 ids + bos/eos; "efg!" -> 4 + 2
    assert ids[0, 0] == BOUNDARY_TOKEN_ID and ids[0, 7] == BOUNDARY_TOKEN_ID and ids[1, 6:].tolist() == [0, 0]
    assert ids[0, 1:7].tolist() == [VOCAB[c] for c in "ab cd."]
    assert style.shape == (2, 16)
    assert torch.equal(style[0], model.voices.style("af_sky(2)+af_heart", 6))
    assert torch.equal(style[1], model.voices.style("af_sky(2)+af_heart", 4))
    assert speed.tolist() == [1.25]
    assert model.g2p.calls == [("Hello. Bye!", "a")]


def test_process_prompt_validation(voices_dir):
    model = make_model(voices_dir)
    with pytest.raises(ValueError, match="speed"):
        model.process_prompt("Hi", ["text"], ["audio"], speed=9.0)
    with pytest.raises(ValueError, match="Unknown Kokoro voice"):
        model.process_prompt("Hi", ["text"], ["audio"], voice="zz_nobody")
    with pytest.raises(ValueError, match="non-empty"):
        model.process_prompt("   ", ["text"], ["audio"])
    with pytest.raises(ValueError, match="audio"):
        model.process_prompt("Hi", ["text"], ["text"])
    model.g2p = _StubG2P([])
    with pytest.raises(ValueError, match="speakable"):
        model.process_prompt("...", ["text"], ["audio"])
    model.g2p = _StubG2P([Chunk("", "a")] * 9)
    with pytest.raises(ValueError, match="chunks"):
        model.process_prompt("many", ["text"], ["audio"])
    # a chunk past the PL-BERT window never reaches the worker, whatever the G2P did
    model.g2p = _StubG2P([Chunk("", "a" * (model.config.max_phonemes + 1))])
    with pytest.raises(ValueError, match="window"):
        model.process_prompt("long", ["text"], ["audio"])


def test_voices_and_requests_follow_the_installed_g2p(voices_dir):
    torch.save(torch.randn(510, 1, 16), voices_dir / "zf_xiaobei.pt")
    model = make_model(voices_dir)
    model.g2p = _StubG2P([Chunk("Hi.", "ab.")], unavailable={"z"})
    assert model.get_voices() == ["af_heart", "af_sky", "am_adam"]
    with pytest.raises(ValueError, match="does not have.*misaki\\[zh\\].*audio/voices"):
        model.process_prompt("你好", ["text"], ["audio"], voice="zf_xiaobei")
    model.g2p.unavailable.clear()
    assert model.get_voices() == ["af_heart", "af_sky", "am_adam", "zf_xiaobei"]
    out = model.process_prompt("你好", ["text"], ["audio"], voice="zf_xiaobei")
    assert out.metadata[CHUNK_LENGTHS] == [5]  # <bos> a b . <eos>


def test_missing_language_backend_is_reported_once(monkeypatch):
    monkeypatch.setitem(sys.modules, "misaki.ja", None)  # `from misaki import ja` -> ImportError
    frontend = G2PFrontend(chunk_target=40, max_phonemes=510, espeak_fallback=False)
    assert frontend.available("j") is False
    assert "j" in frontend._unavailable
    monkeypatch.delitem(sys.modules, "misaki.ja")
    assert frontend.available("j") is False  # cached: not retried
    with pytest.raises(ImportError, match="misaki\\[ja\\]"):
        frontend.backend("j")
    has_misaki_en = importlib.util.find_spec("misaki") is not None and importlib.util.find_spec("misaki.en") is not None
    assert frontend.available("a") is has_misaki_en


_VersionInfo = collections.namedtuple("_VersionInfo", "major minor micro releaselevel serial")


def _on_python(monkeypatch, minor):
    """What ``g2p`` reads as ``sys.version_info``: 3.<minor>, for g2p only."""
    monkeypatch.setattr(g2p, "sys", SimpleNamespace(version_info=_VersionInfo(3, minor, 0, "final", 0)))


def _validate(model):
    from mstar.validation import validate_deployment

    return validate_deployment(model, yaml.safe_load(CONFIG_PATH.read_text()), str(CONFIG_PATH))


@pytest.fixture
def no_misaki(monkeypatch):
    monkeypatch.setitem(sys.modules, "misaki", None)  # find_spec("misaki") -> None


@pytest.mark.parametrize("minor", [13, 14])
def test_kokoro_on_python_3_13_up_without_misaki_is_refused_before_any_worker_starts(
    minor, voices_dir, no_misaki, monkeypatch
):
    """misaki declares Requires-Python <3.13, so [kokoro] leaves it out there. The conductor
    refuses with that reason and the fixes, instead of starting a server that turns away every
    text request."""
    from mstar.validation import DeploymentError

    _on_python(monkeypatch, minor)
    with pytest.raises(DeploymentError, match="no worker was started") as refused:
        _validate(make_model(voices_dir))
    [problem] = [p for p in refused.value.problems if "misaki" in p]
    assert "declares Requires-Python <3.13" in problem and f"leaves it out on Python 3.{minor}." in problem
    assert "Serve Kokoro from a Python 3.12 environment" in problem
    assert "uv pip install 'misaki>=0.9.4'" in problem


def test_kokoro_on_python_3_12_without_misaki_is_refused_with_the_extra(voices_dir, no_misaki, monkeypatch):
    from mstar.validation import DeploymentError

    _on_python(monkeypatch, 12)
    with pytest.raises(DeploymentError, match="no worker was started") as refused:
        _validate(make_model(voices_dir))
    [problem] = [p for p in refused.value.problems if "misaki" in p]
    assert "pip install 'mstar-ai[kokoro]'" in problem and "Python 3.12 environment" not in problem


@pytest.mark.parametrize("minor", [12, 13, 14])
def test_kokoro_with_misaki_passes_the_check(minor, voices_dir, monkeypatch):
    """Whatever the Python, a misaki that is there is used (on 3.13+, one installed past its cap)."""
    found = ModuleType("misaki")
    found.__spec__ = importlib.machinery.ModuleSpec("misaki", None)
    monkeypatch.setitem(sys.modules, "misaki", found)
    _on_python(monkeypatch, minor)
    assert g2p.misaki_problem() is None
    make_model(voices_dir).validate_config_yaml(yaml.safe_load(CONFIG_PATH.read_text()), str(CONFIG_PATH))


def test_warmup_builds_the_default_language_backend(voices_dir):
    model = make_model(voices_dir)
    model.warmup_preprocess()
    assert model.g2p.backends == ["a"]  # af_heart -> American English
    model.default_lang = "b"
    model.warmup_preprocess()
    assert model.g2p.backends[-1] == "b"


def test_process_prompt_language_and_phonemes(voices_dir):
    model = make_model(voices_dir)
    model.process_prompt("Hola", ["text"], ["audio"], voice="am_adam", lang_code="es")
    assert model.g2p.calls[-1] == ("Hola", "es")
    out = model.process_prompt(None, ["text"], ["audio"], phonemes="ab cd")
    assert out.new_input_tensors[PHONEME_IDS][0].shape == (1, 7) and model.g2p.calls[-1][0] == "Hola"


def test_walk_plan_carries_the_chunk_lengths(voices_dir):
    model = make_model(voices_dir)
    kwargs = {CHUNK_LENGTHS: [8, 6]}
    assert model.walk_plan("default", ["text"], ["audio"], {}, kwargs) == [WalkStep(SYNTH_WALK, step_metadata=kwargs)]


def test_postprocess(voices_dir):
    model = make_model(voices_dir)
    pcm = torch.tensor([1, -2, 32767], dtype=torch.int16)
    assert model.postprocess(pcm, "audio") == pcm.numpy().tobytes()
    expected = torch.tensor([16383, -32767], dtype=torch.int16).numpy().tobytes()
    assert model.postprocess(torch.tensor([0.5, -2.0]), "audio") == expected  # scaled, truncated, clamped
    assert model.postprocess(torch.zeros(0), "audio") == b""
    full_scale = torch.tensor([32767], dtype=torch.int16).numpy().tobytes()
    assert model.postprocess(torch.ones(1, dtype=torch.bfloat16), "audio") == full_scale  # no bf16 wrap
    with pytest.raises(ValueError, match="'image'"):
        model.postprocess(pcm, "image")
    assert model.get_output_sample_rate() == model.config.sample_rate == 24000
    assert model.get_voices() == ["af_heart", "af_sky", "am_adam"] and model.get_default_voice() == "af_heart"


# --------------------------------------------------------------------------
# submodule
# --------------------------------------------------------------------------


HANDLES = {"r1": 1, "r2": 2}


def _keys(n: int, seed: int = 0) -> torch.Tensor:
    return torch.stack([noise_key(seed, i) for i in range(n)])


def _fwd_info(rid: str, iteration: int, seed: int = 0) -> CurrentForwardPassInfo:
    info = CurrentForwardPassInfo(
        request_id=rid, graph_walk=SYNTH_WALK, fwd_index=0, random_seed=seed, max_tokens=0,
        rid_handle=HANDLES.setdefault(rid, len(HANDLES) + 1),
        step_metadata={CHUNK_LENGTHS: {"r1": [4, 5], "r2": [3], "a": [5], "b": [7]}[rid]},
    )
    info.dynamic_loop_iter_counts[CHUNK_LOOP] = iteration
    return info


def test_submodule_iterates_chunks_and_stops():
    config = tiny_config()
    submodule = KokoroSynthSubmodule(tiny_model(), config)
    torch.manual_seed(0)
    requests = {
        "r1": {PHONEME_IDS: [torch.tensor([[0, 1, 2, 0, 0], [0, 3, 4, 5, 0]])],
               REF_STYLE: [torch.randn(2, 16)], SPEED: [torch.tensor([1.0])]},
        "r2": {PHONEME_IDS: [torch.tensor([[0, 7, 0]])],
               REF_STYLE: [torch.randn(1, 16)], SPEED: [torch.tensor([1.5])]},
    }
    prepared = {
        rid: submodule.prepare_inputs(SYNTH_WALK, _fwd_info(rid, 0), tensors) for rid, tensors in requests.items()
    }
    assert prepared["r1"].input_seq_len == 4 and prepared["r1"].tensor_inputs["input_ids"].tolist() == [0, 1, 2, 0]
    assert prepared["r2"].input_seq_len == 3 and prepared["r2"].tensor_inputs["speed"].item() == 1.5
    # iteration 1 exists only for r1; iteration 2 for nobody
    assert submodule.prepare_inputs(SYNTH_WALK, _fwd_info("r1", 1), requests["r1"]).input_seq_len == 5
    assert submodule.prepare_inputs(SYNTH_WALK, _fwd_info("r2", 1), requests["r2"]) is None
    assert submodule.check_stop(HANDLES["r1"], _fwd_info("r1", 0), {}) == set()
    assert submodule.check_stop(HANDLES["r1"], _fwd_info("r1", 1), {}) == {CHUNK_LOOP}
    assert submodule.check_stop(HANDLES["r2"], _fwd_info("r2", 0), {}) == {CHUNK_LOOP}

    engine_inputs = ModelInputsFromEngine(request_ids=["r1", "r2"], per_request_info={})
    batch = submodule.preprocess(SYNTH_WALK, engine_inputs, [prepared["r1"], prepared["r2"]])
    assert batch["input_ids"].shape == (2, 4) and batch["lengths"].tolist() == [4, 3]
    assert batch["input_ids"][1].tolist() == [0, 7, 0, BOUNDARY_TOKEN_ID]
    with torch.no_grad():
        out = submodule.forward_batched(SYNTH_WALK, engine_inputs, **batch)
        _, _, pred_dur = submodule.model(batch["input_ids"], batch["lengths"], batch["style"], batch["speed"])
    for row, rid in enumerate(["r1", "r2"]):
        pcm = out[rid][AUDIO_CHUNK][0]
        assert pcm.dtype == torch.int16
        assert pcm.numel() == int(pred_dur[row].sum()) * config.samples_per_frame
    batch_r2 = submodule.preprocess(SYNTH_WALK, engine_inputs, [prepared["r2"]])
    with torch.no_grad():
        single = submodule.forward(SYNTH_WALK, engine_inputs, **batch_r2)[AUDIO_CHUNK][0]
    # the same chunk alone and inside a padded batch agree to rounding
    assert single.shape == out["r2"][AUDIO_CHUNK][0].shape
    assert rel_l2(single.float(), out["r2"][AUDIO_CHUNK][0].float()) < 5e-3


def test_openai_adapter_maps_speech_request():
    pytest.importorskip("pydantic")
    from mstar.api_server.openai.adapters import get_adapter
    from mstar.api_server.openai.protocol import SpeechRequest

    adapter = get_adapter("kokoro")
    assert adapter is not None and adapter.supports_speech
    req = SpeechRequest(input="Hello", voice="af_bella+af_sky", speed=1.2, lang_code="b", temperature=0.7)
    args = adapter.speech_request(req, Path("/tmp"))
    assert args.text == "Hello" and args.output_modalities == ["audio"] and args.input_modalities == ["text"]
    assert args.model_kwargs["voice"] == "af_bella+af_sky" and args.model_kwargs["speed"] == 1.2
    assert args.model_kwargs["lang_code"] == "b" and "temperature" not in args.model_kwargs


# --------------------------------------------------------------------------
# CUDA-graph buckets (the capture functions run eagerly on CPU here)
# --------------------------------------------------------------------------


def test_bucket_selection_and_grouping():
    from mstar.model.kokoro.submodules import group_by_bucket, pick_bucket

    buckets = [48, 64, 96, 128]
    assert pick_bucket(1, buckets) == 48 and pick_bucket(64, buckets) == 64 and pick_bucket(65, buckets) == 96
    assert pick_bucket(129, buckets) is None
    groups = group_by_bucket([100, 10, 64, 500, 90], buckets)
    assert groups == [(48, [1]), (64, [2]), (96, [4]), (128, [0]), (None, [3])]
    assert group_by_bucket([100, 10, 64, 500, 90], buckets, "single") == [(128, [0, 1, 2, 4]), (None, [3])]
    with pytest.raises(ValueError, match="frame_grouping"):
        group_by_bucket([1], buckets, "weird")


def test_bf16_decoder_keeps_source_and_head_in_fp32():
    config = tiny_config()
    config.decoder_dtype = "bfloat16"
    torch.manual_seed(0)
    model = KokoroTTS(config).eval()
    model.fuse_lstm_directions()
    model.decoder.generator.m_source.deterministic = True
    ids = torch.tensor([[0, 1, 5, 3, 9, 2, 0]])
    lengths = torch.tensor([7])
    style = torch.randn(1, 16)
    with torch.no_grad():
        audio, frame_lengths, _ = model(ids, lengths, style, torch.tensor([1.0]))
        config32 = tiny_config()
        ref = KokoroTTS(config32).eval()
        ref.fuse_lstm_directions()
        ref.load_state_dict(model.state_dict())
        ref.decoder.generator.m_source.deterministic = True
        audio32, _, _ = ref(ids, lengths, style, torch.tensor([1.0]))
    # mechanics only: the fp32 head returns fp32 audio of the same shape and it
    # is finite; the quality of a bf16 trunk is judged on real weights (WER)
    assert audio.dtype == torch.float32 and audio.shape == audio32.shape
    assert torch.isfinite(audio).all()
    assert model.decoder.autocast_dtype is torch.bfloat16 and ref.decoder.autocast_dtype is None


def test_piecewise_regions_match_the_eager_halves():
    """Each captured half, run as the runner would run it (padded to its bucket,
    padding rows zeroed), reproduces the eager computation on the real rows."""
    from mstar.engine.accelerator_graph_config import PiecewiseCallInputs, PiecewiseCaptureShape
    from mstar.model.kokoro.submodules import frame_region, text_region
    from mstar.model.submodule_base import ModelInputsFromEngine

    config = tiny_config()
    config.text_buckets = [8, 16]
    config.frame_buckets = [16, 32, 64]
    config.capture_batch_sizes = [1, 2, 4]
    config.max_batch_frames = 128
    submodule = KokoroSynthSubmodule(tiny_model(), config)
    regions = submodule.get_piecewise_accelerator_graph_configs(torch.device("cpu"), torch.float32)
    assert set(regions) == {text_region(8), text_region(16)} | {frame_region(f) for f in (16, 32, 64)}
    assert regions[text_region(16)].seq_len == 16 and regions[text_region(16)].capture_batch_sizes == [1, 2, 4]
    # bs * frames <= max_batch_frames caps the decoder's batch per bucket
    assert regions[frame_region(64)].capture_batch_sizes == [1, 2]
    assert regions[frame_region(16)].capture_batch_sizes == [1, 2, 4]

    torch.manual_seed(1)
    ids = [torch.tensor([0, 1, 5, 3, 9, 2, 0]), torch.tensor([0, 4, 4, 0])]
    style = torch.randn(2, 16)
    speed = torch.tensor([1.0, 0.8])
    padded = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=BOUNDARY_TOKEN_ID)
    lengths = torch.tensor([7, 4])
    engine_inputs = ModelInputsFromEngine(request_ids=["a", "b", "pad", "pad"], per_request_info={})
    with torch.no_grad():
        d_ref, t_ref, dur_ref = submodule.model.encode_text(padded, lengths, style, speed)
        # text region: bucket T=8, batch padded to 4 rows of zeros
        shape = PiecewiseCaptureShape(bs=4, seq_lens=[8] * 4, total_tokens=32)
        static = regions[text_region(8)].make_static_inputs(shape)
        static["input_ids"][:2, :7] = padded
        static["lengths"][:2] = lengths
        static["style"][:2] = style
        static["speed"][:2] = speed
        out = regions[text_region(8)].capture_fn(PiecewiseCallInputs(static_inputs=static, engine_inputs=engine_inputs))
        assert out["d"].shape == (4, 8, 24) and out["t_en"].shape == (4, 16, 8) and out["pred_dur"].shape == (4, 8)
        assert torch.equal(out["pred_dur"][:2, :7], dur_ref)
        assert rel_l2(out["d"][:2, :7], d_ref) < 1e-4 and rel_l2(out["t_en"][:2, :, :7], t_ref) < 1e-4
        assert torch.isfinite(out["d"]).all()  # padding rows stay finite

        # frame region: bucket F=32, one real row
        num_frames = int(dur_ref[1].sum())
        assert num_frames <= 32
        en, asr, frame_lengths = submodule.model.align(d_ref[1:2], t_ref[1:2], dur_ref[1:2], 32)
        key = _keys(1)
        audio_ref, _ = submodule.model.synthesize_frames(
            d_ref[1:2], t_ref[1:2], dur_ref[1:2], style[1:2], num_frames, key
        )
        shape = PiecewiseCaptureShape(bs=2, seq_lens=[32, 32], total_tokens=64)
        static = regions[frame_region(32)].make_static_inputs(shape)
        static["en"][:1] = en
        static["asr"][:1] = asr
        static["frame_lengths"][:1] = frame_lengths
        static["style"][:1] = style[1:2]
        static["noise_key"][:1] = key
        call = PiecewiseCallInputs(static_inputs=static, engine_inputs=engine_inputs)
        out = regions[frame_region(32)].capture_fn(call)
        n = num_frames * config.samples_per_frame
        assert out["audio"].shape == (2, 32 * config.samples_per_frame)
        assert rel_l2(out["audio"][0, :n], audio_ref[0]) < 5e-3 and out["audio"][0, n:].abs().sum() == 0


def test_synthesize_uses_runners_when_they_fit():
    """A fake runner stands in for a captured graph: the submodule routes
    through it per bucket and slices each row to its own length."""
    from mstar.model.kokoro.submodules import text_region

    config = tiny_config()
    config.text_buckets = [8]
    config.frame_buckets = [16, 64]
    submodule = KokoroSynthSubmodule(tiny_model(), config)
    regions = submodule.get_piecewise_accelerator_graph_configs(torch.device("cpu"), torch.float32)

    class FakeRunner:
        def __init__(self, config):
            self.config = config
            self.calls = []

        def can_run(self, bs):
            return bs <= max(self.config.capture_batch_sizes)

        def run(self, static_inputs, real_bs):
            from mstar.engine.accelerator_graph_config import PiecewiseCallInputs, PiecewiseCaptureShape

            bs = next(b for b in self.config.capture_batch_sizes if b >= real_bs)
            seq_len = self.config.seq_len
            shape = PiecewiseCaptureShape(bs=bs, seq_lens=[seq_len] * bs, total_tokens=bs * seq_len)
            static = self.config.make_static_inputs(shape)
            for k, v in static_inputs.items():
                static[k][:real_bs] = v
            self.calls.append((self.config.seq_len, real_bs))
            out = self.config.capture_fn(PiecewiseCallInputs(static_inputs=static, engine_inputs=None))
            return {k: v[:real_bs] for k, v in out.items()}

    runners = {name: FakeRunner(cfg) for name, cfg in regions.items()}
    torch.manual_seed(2)
    ids = [torch.tensor([0, 1, 5, 3, 9, 2, 0]), torch.tensor([0, 4, 4, 0]), torch.tensor([0, 7, 1, 8, 0])]
    padded = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=BOUNDARY_TOKEN_ID)
    lengths = torch.tensor([7, 4, 5])
    style = torch.randn(3, 16)
    speed = torch.tensor([1.0, 1.0, 1.0])
    with torch.no_grad():
        eager = submodule._synthesize(padded, lengths, style, speed, _keys(3), {})
        captured = submodule._synthesize(padded, lengths, style, speed, _keys(3), runners)
    assert runners[text_region(8)].calls == [(8, 3)]
    frame_calls = [c for name, r in runners.items() if name.startswith("frames") for c in r.calls]
    assert sum(bs for _, bs in frame_calls) == 3  # every row went through exactly one frame bucket
    for a, b in zip(eager, captured, strict=True):
        assert a.shape == b.shape and rel_l2(a.float(), b.float()) < 5e-3


def test_frame_batches_stay_within_the_captured_budget():
    config = tiny_config()
    config.capture_batch_sizes = [1, 2, 4]
    config.frame_buckets = [16, 32]
    config.max_batch_frames = 64
    submodule = KokoroSynthSubmodule(tiny_model(), config)
    assert submodule.frame_capture_sizes(16) == [1, 2, 4] and submodule.frame_capture_sizes(32) == [1, 2]
    assert submodule.frame_capture_sizes(128) == [1]
    # a bucketed group is cut at the bucket's largest captured batch, so every slice can replay
    assert submodule._frame_batches(16, list(range(7)), [10] * 7) == [[0, 1, 2, 3], [4, 5, 6]]
    assert submodule._frame_batches(32, [0, 1, 2], [20] * 3) == [[0, 1], [2]]
    # rows past every bucket go eager, longest first, at most max_batch_frames padded frames per call
    sizes = [40, 70, 20, 30, 10]
    batches = submodule._frame_batches(None, list(range(5)), sizes)
    assert batches == [[1], [0], [3, 2], [4]]
    assert all(len(b) * max(sizes[r] for r in b) <= 64 or len(b) == 1 for b in batches)


def _recording_submodule():
    """Captured batch sizes [1, 2] and a 64-frame budget; records the batch of every half's call."""
    config = tiny_config()
    config.capture_batch_sizes = [1, 2]
    config.frame_buckets = [16, 64]
    config.max_batch_frames = 64
    submodule = KokoroSynthSubmodule(tiny_model(), config)
    model, text_calls, frame_calls = submodule.model, [], []
    encode, synth = model.encode_text, model.synthesize_frames
    model.encode_text = lambda ids, *a: text_calls.append(ids.shape[0]) or encode(ids, *a)
    model.synthesize_frames = lambda d, *a: frame_calls.append((d.shape[0], a[3])) or synth(d, *a)
    return submodule, text_calls, frame_calls


def _random_batch(seed: int, lengths: tuple[int, ...]):
    torch.manual_seed(seed)
    ids = [torch.randint(1, len(VOCAB), (n,)) for n in lengths]
    padded = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=BOUNDARY_TOKEN_ID)
    return padded, torch.tensor(lengths), torch.randn(len(lengths), 16)


def test_oversized_batch_is_sliced_and_matches_one_pass():
    """A batch past the captured sizes runs in slices, and each row's audio is
    what one unsliced pass gives."""
    submodule, text_calls, _ = _recording_submodule()
    padded, lengths, style = _random_batch(3, (7, 4, 9, 5, 8))
    speed = torch.tensor([1.0, 0.5, 0.8, 1.2, 0.6])
    with torch.no_grad():
        sliced = submodule._synthesize(padded, lengths, style, speed, _keys(5), {})
        text_calls.clear()
        audio, frame_lengths, _ = submodule.model(padded, lengths, style, speed, _keys(5))
    assert text_calls == [5]  # the reference really is one pass
    for row, pcm in enumerate(sliced):
        n = int(frame_lengths[row]) * submodule.config.samples_per_frame
        ref = (audio[row, :n].clamp(-1, 1) * 32767).to(torch.int16)
        assert pcm.shape == ref.shape and rel_l2(pcm.float(), ref.float()) < 5e-3


def test_oversized_batch_calls_stay_bounded():
    submodule, text_calls, frame_calls = _recording_submodule()
    padded, lengths, style = _random_batch(4, (7, 4, 9, 5, 8, 6, 9))
    with torch.no_grad():
        # speed 0.3 pushes four rows past the 64-frame bucket, onto the eager path
        pcm = submodule._synthesize(padded, lengths, style, torch.full((7,), 0.3), _keys(7), {})
    assert len(pcm) == 7 and all(p.numel() > 0 for p in pcm)
    assert text_calls == [2, 2, 2, 1]
    assert sum(bs for bs, _ in frame_calls) == 7
    assert any(frames > 64 for _, frames in frame_calls)
    assert all(bs * frames <= submodule.config.max_batch_frames or bs == 1 for bs, frames in frame_calls)


# --------------------------------------------------------------------------
# generation-input contract
# --------------------------------------------------------------------------


def test_request_kwargs_cover_the_adapter_and_the_prompt(voices_dir):
    model = make_model(voices_dir)
    assert model.request_kwargs() == {"voice", "speed", "lang_code", "language", "phonemes"}


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"speed": 0}, "speed must be within"),
        ({"speed": -1.0}, "speed must be within"),
        ({"speed": "1.0"}, "speed must be a number"),
        ({"speed": True}, "speed must be a number"),
        ({"voice": ""}, "voice must be a non-empty name"),
        ({"voice": 3}, "voice must be a non-empty name"),
        ({"lang_code": ""}, "lang_code must be a non-empty string"),
        ({"language": "  "}, "language must be a non-empty string"),
        ({"phonemes": ""}, "phonemes must be a non-empty string"),
    ],
)
def test_bad_request_values_are_400s(voices_dir, kwargs, match):
    model = make_model(voices_dir)
    with pytest.raises(ValueError, match=match):
        model.process_prompt("Hi", ["text"], ["audio"], **kwargs)


def test_absent_knobs_take_the_defaults(voices_dir):
    model = make_model(voices_dir)
    out = model.process_prompt("Hi", ["text"], ["audio"]).new_input_tensors
    assert out[SPEED][0].tolist() == [model.config.default_speed]
    assert torch.equal(out[REF_STYLE][0][0], model.voices.style(model.config.default_voice, 6))
    assert model.process_prompt("Hi", ["text"], ["audio"], speed=2).new_input_tensors[SPEED][0].tolist() == [2.0]


def test_keyed_noise_is_standard_normal_and_batch_independent():
    from mstar.model.kokoro.components.decoder import keyed_normal

    keys = _keys(3, seed=7)
    a = keyed_normal(keys, 4000, 9)
    assert a.shape == (3, 4000, 9)
    assert abs(a.mean().item()) < 0.02 and abs(a.std().item() - 1) < 0.02
    # a row is a function of its key and position only: no batch, no padding
    assert torch.equal(keyed_normal(keys[1:2], 100, 9)[0], a[1, :100])
    assert not torch.equal(a[0], a[1])
    assert not torch.equal(keyed_normal(_keys(1, seed=8), 100, 9), keyed_normal(_keys(1, seed=7), 100, 9))
    assert torch.equal(noise_key(-1, 0), noise_key(2**64 - 1, 0))  # a negative int64 seed is its unsigned bits


def _synth_one(submodule, requests, rids, seeds):
    prepared = [
        submodule.prepare_inputs(SYNTH_WALK, _fwd_info(rid, 0, seed), requests[rid])
        for rid, seed in zip(rids, seeds, strict=True)
    ]
    engine_inputs = ModelInputsFromEngine(request_ids=list(rids), per_request_info={})
    batch = submodule.preprocess(SYNTH_WALK, engine_inputs, prepared)
    with torch.no_grad():
        out = submodule.forward_batched(SYNTH_WALK, engine_inputs, **batch)
    for rid in rids:
        submodule.cleanup_request(rid)
    return {rid: out[rid][AUDIO_CHUNK][0] for rid in rids}


def test_source_noise_follows_the_request_seed_not_the_global_rng():
    model = tiny_model()
    model.decoder.generator.m_source.deterministic = False
    submodule = KokoroSynthSubmodule(model, tiny_config())
    torch.manual_seed(0)
    requests = {
        "a": {PHONEME_IDS: [torch.tensor([[0, 1, 2, 3, 0]])],
              REF_STYLE: [torch.randn(1, 16)], SPEED: [torch.tensor([1.0])]},
        "b": {PHONEME_IDS: [torch.tensor([[0, 7, 4, 5, 6, 8, 0]])],
              REF_STYLE: [torch.randn(1, 16)], SPEED: [torch.tensor([0.8])]},
    }
    state = torch.get_rng_state()
    first = _synth_one(submodule, requests, ["a"], [11])["a"]
    assert torch.equal(torch.get_rng_state(), state)  # the global RNG is never drawn
    torch.manual_seed(123)
    again = _synth_one(submodule, requests, ["a"], [11])["a"]
    assert torch.equal(first, again)
    assert not torch.equal(first, _synth_one(submodule, requests, ["a"], [12])["a"])
    # beside another request, the same seed drives the same excitation; the
    # STFT phase of the noise floor amplifies padding rounding, so compare there
    sources = []
    hook = model.decoder.generator.m_source.register_forward_hook(lambda m, i, o: sources.append(o))
    _synth_one(submodule, requests, ["a"], [11])
    _synth_one(submodule, requests, ["b", "a"], [99, 11])
    hook.remove()
    alone, batched = sources
    assert (batched[1, : alone.shape[1]] - alone[0]).abs().max() < 1e-6
    assert batched[1, alone.shape[1] :].abs().sum() == 0
