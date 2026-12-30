"""Canary-Qwen's loading on fake inputs: the NeMo encoder names, the LLM from
the checkpoint's PEFT names with its LoRA merged, the config read from NeMo's
and the base LLM's ``config.json``, the prompt and the OpenAI adapter. The
LLM's forward is ``test_qwen3_lm.py``'s, against HF's, and its splice the
shared ``SampledTokenDecoder``'s."""

import json
import logging
import re
from types import SimpleNamespace

import pytest
import torch

from mstar.api_server.openai.adapters import CanaryQwenAdapter
from mstar.api_server.openai.protocol import TranscriptionRequest
from mstar.model.canary_qwen.canary_qwen_model import PREFILL_WALK, CanaryQwenModel, audio_encoder, merge_lora
from mstar.model.canary_qwen.config import CanaryQwenModelConfig
from mstar.model.components.fastconformer import FastConformerConfig, FastConformerEncoder, nemo_to_hf_name
from mstar.model.multimodal import MEDIA_LAYOUT


def test_merge_lora():
    torch.manual_seed(0)
    base, a, b = torch.randn(6, 4), torch.randn(2, 4), torch.randn(6, 2)
    weights = [
        ("layers.0.self_attn.q_proj.base_layer.weight", base),
        ("layers.0.self_attn.k_proj.weight", torch.ones(3, 4)),
        ("layers.0.self_attn.q_proj.lora_A.default.weight", a),
        ("layers.0.self_attn.q_proj.lora_B.default.weight", b),
        ("norm.weight", torch.ones(4)),
    ]
    out = dict(merge_lora(weights, scale=2.0))
    assert set(out) == {"layers.0.self_attn.q_proj.weight", "layers.0.self_attn.k_proj.weight", "norm.weight"}
    assert torch.allclose(out["layers.0.self_attn.q_proj.weight"], base + 2.0 * b @ a)
    with pytest.raises(KeyError):
        list(merge_lora(weights[:3], scale=2.0))


def test_nemo_names_map_onto_hf_names():
    assert nemo_to_hf_name("pre_encode.conv.5.weight") == "subsampling.layers.5.weight"
    assert nemo_to_hf_name("pre_encode.out.bias") == "subsampling.linear.bias"
    assert nemo_to_hf_name("layers.3.self_attn.linear_pos.weight") == "layers.3.self_attn.relative_k_proj.weight"
    assert nemo_to_hf_name("layers.3.self_attn.pos_bias_u") == "layers.3.self_attn.bias_u"
    assert nemo_to_hf_name("layers.3.self_attn.linear_out.bias") == "layers.3.self_attn.o_proj.bias"
    assert nemo_to_hf_name("layers.0.conv.batch_norm.running_var") == "layers.0.conv.norm.running_var"
    assert nemo_to_hf_name("layers.0.feed_forward1.linear1.weight") == "layers.0.feed_forward1.linear1.weight"


def _nemo_perception(encoder: FastConformerEncoder) -> dict[str, torch.Tensor]:
    """``encoder``'s weights, a projection and filters under the names NeMo's
    perception module saves them with, BatchNorm statistics included."""
    hf_to_nemo = [(hf, nemo) for nemo, hf in [
        ("pre_encode.conv.", "subsampling.layers."), ("pre_encode.out.", "subsampling.linear."),
        (".self_attn.linear_q.", ".self_attn.q_proj."), (".self_attn.linear_k.", ".self_attn.k_proj."),
        (".self_attn.linear_v.", ".self_attn.v_proj."), (".self_attn.linear_out.", ".self_attn.o_proj."),
        (".self_attn.linear_pos.", ".self_attn.relative_k_proj."), (".self_attn.pos_bias_u", ".self_attn.bias_u"),
        (".self_attn.pos_bias_v", ".self_attn.bias_v"), (".conv.batch_norm.", ".conv.norm."),
    ]]
    nemo = {}
    for name, p in encoder.named_parameters():
        p = torch.randn_like(p) * 0.2
        if name.endswith("qkv_proj.weight") or name.endswith("qkv_proj.bias"):
            for i, s in enumerate("qkv"):
                nemo[name.replace("qkv_proj", f"linear_{s}")] = p.chunk(3)[i]
            continue
        if ".conv.pointwise_conv" in name and name.endswith("weight"):
            p = p[..., None]
        elif ".conv.depthwise_conv" not in name:
            for hf, n in hf_to_nemo:
                name = name.replace(hf, n)
        nemo[name] = p
    c = encoder.config.hidden_size
    for i in range(encoder.config.num_layers):
        for stat, (lo, hi) in (("weight", (0.8, 1.2)), ("bias", (-0.2, 0.2)), ("running_mean", (-0.5, 0.5)),
                               ("running_var", (0.5, 2.0))):
            nemo[f"layers.{i}.conv.batch_norm.{stat}"] = torch.empty(c).uniform_(lo, hi)
    mels = encoder.config.num_mel_bins
    return {
        **{f"encoder.{k}": v for k, v in nemo.items()},
        "proj.weight": torch.randn(24, c), "proj.bias": torch.randn(24),
        "preprocessor.featurizer.fb": torch.rand(1, mels, 257),
        "preprocessor.featurizer.window": torch.hann_window(400, periodic=False),
    }


def test_perception_loads_the_encoder_canary_loads():
    """Canary-Qwen's NeMo-named perception (``from_nemo``, ``load_nemo_perception``)
    is, bit for bit, the encoder an HF-named checkpoint of the same weights
    loads (``from_hf``, ``load_hf_weights``, Canary's path): the same config,
    every parameter reached, the BatchNorm folded alike; and it carries the
    checkpoint's projection and filters."""
    from mstar.model.components.audio_features import NemoLogMel
    from mstar.model.components.fastconformer import load_nemo_perception

    nemo_config = {
        "d_model": 32, "n_layers": 2, "n_heads": 4, "ff_expansion_factor": 2, "conv_kernel_size": 9,
        "feat_in": 16, "subsampling_factor": 8, "subsampling_conv_channels": 8,
        "self_attention_model": "rel_pos", "subsampling": "dw_striding", "att_context_size": [-1, -1],
    }
    hf_config = dict(
        model_type="parakeet_encoder", hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=64, conv_kernel_size=9, num_mel_bins=16, subsampling_factor=8,
        subsampling_conv_channels=8, subsampling_conv_kernel_size=3, subsampling_conv_stride=2,
        attention_bias=True, convolution_bias=True, scale_input=True,   # NeMo's xscaling default
    )
    config = FastConformerConfig.from_nemo(nemo_config)
    assert config == FastConformerConfig.from_hf(hf_config)
    torch.manual_seed(0)
    weights = _nemo_perception(FastConformerEncoder(config))
    encoder, proj, log_mel = load_nemo_perception(config, 24, weights.items(), device="cpu")
    hf = FastConformerEncoder(config).eval()
    hf.load_hf_weights((nemo_to_hf_name(k.removeprefix("encoder.")), v) for k, v in weights.items()
                       if k.startswith("encoder."))
    wave = torch.randn(5000) * 0.1
    feats = log_mel(wave)[None]
    with torch.no_grad():
        assert torch.equal(encoder(feats)[0], hf(feats)[0])
    assert torch.equal(proj.weight, weights["proj.weight"]) and torch.equal(proj.bias, weights["proj.bias"])
    own = NemoLogMel(num_mel_bins=16, mel_filters=weights["preprocessor.featurizer.fb"],
                     window=weights["preprocessor.featurizer.window"])
    assert torch.equal(feats[0], own(wave))
    # a weight the loader doesn't place (a modality adapter's, say) is refused, not skipped
    with pytest.raises(ValueError, match="modality_adapter"):
        load_nemo_perception(config, 24, [*weights.items(), ("modality_adapter.weight", torch.ones(1))],
                             device="cpu")


def test_config(tmp_path):
    nemo = {
        "pretrained_llm": "Qwen/Qwen3-1.7B", "audio_locator_tag": "<|audioplaceholder|>",
        "lora": {"r": 128, "lora_alpha": 256},
        "perception": {"encoder": {
            "d_model": 1024, "n_layers": 32, "n_heads": 8, "ff_expansion_factor": 4, "conv_kernel_size": 9,
            "feat_in": 128, "subsampling_factor": 8, "subsampling_conv_channels": 256, "xscaling": False,
            "self_attention_model": "rel_pos", "subsampling": "dw_striding", "att_context_size": [-1, -1],
        }, "preprocessor": {
            "sample_rate": 16000, "features": 128, "n_fft": 512, "window_size": 0.025, "window_stride": 0.01,
            "window": "hann", "normalize": "per_feature", "log": True, "frame_splicing": 1, "pad_to": 0,
            "dither": 1e-05,
        }},
    }
    qwen = {"hidden_size": 2048, "num_hidden_layers": 28, "num_attention_heads": 16, "num_key_value_heads": 8,
            "head_dim": 128, "intermediate_size": 6144, "vocab_size": 151936, "rope_theta": 1000000,
            "tie_word_embeddings": True}
    (tmp_path / "nemo").mkdir()
    (tmp_path / "qwen").mkdir()
    (tmp_path / "nemo" / "config.json").write_text(json.dumps(nemo))
    (tmp_path / "qwen" / "config.json").write_text(json.dumps(qwen))
    cfg = CanaryQwenModelConfig.from_pretrained(tmp_path / "nemo", tmp_path / "qwen")
    assert cfg.lora_scale == 2.0 and cfg.llm_repo == "Qwen/Qwen3-1.7B"
    assert cfg.encoder.num_layers == 32 and cfg.encoder.intermediate_size == 4096 and not cfg.encoder.causal
    assert cfg.llm.tie_word_embeddings and cfg.llm.num_key_value_heads == 8
    assert not cfg.encoder.scale_input
    # NeMo's default when the key is absent
    del nemo["perception"]["encoder"]["xscaling"]
    (tmp_path / "nemo" / "config.json").write_text(json.dumps(nemo))
    assert CanaryQwenModelConfig.from_pretrained(tmp_path / "nemo", tmp_path / "qwen").encoder.scale_input
    for section, key, value in (("encoder", "att_context_size", [70, 13]), ("preprocessor", "window_size", 0.02),
                                ("preprocessor", "normalize", "all_features"), ("preprocessor", "features", 80),
                                # NemoLogMel's fixed settings, which NeMo's config leaves out as defaults
                                ("preprocessor", "mag_power", 1.0), ("preprocessor", "preemph", 0.5),
                                # one part of the encoder causal, the rest not: not one this encoder runs
                                ("encoder", "conv_norm_type", "layer_norm"),
                                ("encoder", "causal_downsampling", True)):
        bad = json.loads(json.dumps(nemo))
        bad["perception"][section][key] = value
        (tmp_path / "nemo" / "config.json").write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            CanaryQwenModelConfig.from_pretrained(tmp_path / "nemo", tmp_path / "qwen")


def test_adapter():
    adapter = CanaryQwenAdapter()
    # OpenAI's prompt is context (or the last window's text), not an instruction
    args = adapter.transcription_to_request(TranscriptionRequest(model="canary_qwen", prompt="ZyntriQix"), "a")
    assert args.text == "" and "initial_prompt" not in args.model_kwargs
    assert adapter.transcription_to_request(TranscriptionRequest(model="canary_qwen", language="en-US"), "")
    for bad in (TranscriptionRequest(model="canary_qwen", language="de"),
                TranscriptionRequest(model="canary_qwen", task="translate"),
                TranscriptionRequest(model="canary_qwen", timestamp_granularities=["segment"])):
        with pytest.raises(ValueError):
            adapter.transcription_to_request(bad, "")


def _model_with_word_tokenizer() -> CanaryQwenModel:
    """``prompt_ids`` over a stand-in tokenizer: one id per special token,
    word or whitespace run."""
    vocab: dict[str, int] = {}

    def encode(text, add_special_tokens=False):
        return [vocab.setdefault(piece, len(vocab)) for piece in re.findall(r"<\|\w+\|>|\w+|[^\w\s]|\s+", text)]

    model = object.__new__(CanaryQwenModel)
    model.config = SimpleNamespace(audio_locator_tag="<|audio|>")
    model.tokenizer = SimpleNamespace(encode=encode)
    model.audio_token_id = encode("<|audio|>")[0]
    model.audio_encoder = audio_encoder()
    return model


def test_prompt_ids():
    model = _model_with_word_tokenizer()
    ids = model.prompt_ids().tolist()
    at = ids.index(model.audio_token_id)
    assert ids.count(model.audio_token_id) == 1
    assert model.tokenizer.encode("<|im_start|>user\nTranscribe the following: ") == ids[:at]
    assert model.tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n") == ids[at + 1:]
    for bad in ("say <|audio|> twice", "word " * CanaryQwenModel.MAX_TEXT_TOKENS):
        with pytest.raises(ValueError):
            model.prompt_ids(bad)
    # /generate's text (the ASR harnesses send a generic one) leaves the
    # trained instruction alone; model_kwargs' ``instruction`` replaces it
    model.config.encoder = SimpleNamespace(output_lengths=lambda n: 3)
    tensors = {"audio_inputs": [torch.zeros(16000)]}
    generic = "Transcribe the speech in this audio clip."

    def ids(**kwargs):
        out = model.process_prompt(generic, ["audio", "text"], ["text"], tensors=tensors, **kwargs)
        row = out.new_input_tensors["text_inputs"][0].tolist()
        assert out.new_input_tensors["audio_inputs"] == [], "the samples share the upload's memory"
        # the prompt holds the clip's frames, so it's laid out as rows (never keyed for prefix reuse)
        span, = out.metadata["state_layout"]["kv_cache"]["main"].spans
        assert (span.kind, span.walk, span.length) == ("rows", PREFILL_WALK, len(row))
        # where the encoder's frames go, for the LLM's splice
        layout = out.metadata[MEDIA_LAYOUT]
        assert (layout["offset"], layout["tokens"], layout["output"]) == (
            [row.index(model.audio_token_id)], [3], ["encoder_states"],
        )
        return row

    def expanded(template: list[int]) -> list[int]:
        # the placeholder repeated once per audio frame, as before the scaffold
        at = template.index(model.audio_token_id)
        return template[:at] + [model.audio_token_id] * 3 + template[at + 1:]

    assert ids() == expanded(model.prompt_ids().tolist())
    instruction = "Write down what is said:"
    assert ids(instruction=instruction) == expanded(model.prompt_ids(instruction).tolist())


def test_output_and_request_limits(caplog):
    model = object.__new__(CanaryQwenModel)
    model.config = SimpleNamespace(llm=SimpleNamespace(
        num_hidden_layers=1, num_key_value_heads=1, head_dim=8, num_attention_heads=1, rope_theta=1e6, vocab_size=16,
    ))
    limit = CanaryQwenModel.MAX_OUTPUT_TOKENS
    assert model.get_max_output_tokens_limit() == limit
    assert model.get_max_output_tokens(max_output_tokens=None) == limit
    assert model.get_max_output_tokens(max_output_tokens=5) == 5
    # The shipped pool holds 64 requests at MAX_SEQ_LEN and the sink, no more. Each reserves its pages at admission,
    # so past that the rest wait there.
    caplog.set_level(logging.INFO)
    model.validate_config_yaml({"max_concurrent_requests": 64}, "canary_qwen.yaml")
    assert "wait there for pages" not in caplog.text
    model.validate_config_yaml({"max_concurrent_requests": 65}, "canary_qwen.yaml")
    assert "resources.kv_cache holds fewer" in caplog.text


def test_llm_loads_from_the_checkpoints_names(tmp_path):
    """NeMo keeps the token embedding outside the LLM and the q/v LoRA
    adapters unmerged under PEFT names; through ``_llm_weights`` the LLM gets
    exactly the parameters the merged HF names would give it."""
    transformers = pytest.importorskip("transformers")
    from safetensors.torch import save_file

    from mstar.model.components.qwen3_lm import Qwen3DenseLM, Qwen3LMConfig

    tiny = dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                intermediate_size=48, vocab_size=97, tie_word_embeddings=True)
    torch.manual_seed(0)
    hf = transformers.Qwen3ForCausalLM(transformers.Qwen3Config(**tiny)).eval()
    merged, nemo = {}, {}
    for name, tensor in hf.model.state_dict().items():
        merged[name] = tensor
        if name == "embed_tokens.weight":
            nemo[name] = tensor
        elif re.search(r"self_attn\.[qv]_proj\.weight$", name):
            stem = "llm.base_model.model.model." + name.removesuffix(".weight")
            a, b = torch.randn(2, tensor.shape[1]), torch.randn(tensor.shape[0], 2)
            nemo |= {f"{stem}.base_layer.weight": tensor, f"{stem}.lora_A.default.weight": a,
                     f"{stem}.lora_B.default.weight": b}
            merged[name] = tensor + 2.0 * b @ a
        else:
            nemo[f"llm.base_model.model.model.{name}"] = tensor
    save_file({k: v.contiguous() for k, v in nemo.items()}, str(tmp_path / "model.safetensors"))

    model = object.__new__(CanaryQwenModel)
    model.local_dir, model.config = tmp_path, SimpleNamespace(lora_scale=2.0)
    config = Qwen3LMConfig.from_hf(tiny)
    from_checkpoint = Qwen3DenseLM(config, array="kv")
    from_checkpoint.load_weights(model._llm_weights("cpu"))
    from_merged = Qwen3DenseLM(config, array="kv")
    from_merged.load_weights(merged.items())
    expected = dict(from_merged.named_parameters())
    for name, param in from_checkpoint.named_parameters():
        assert torch.allclose(param, expected[name], atol=1e-6), name


def test_llm_node_caps_captures_and_names():
    """What the shared SampledTokenDecoder gives the LLM node: prefill batches
    capped, only decode captured, both stop tokens, and the walk, loop and
    sampler names of Canary-Qwen's graph."""
    from mstar.model.canary_qwen.config import SAMPLER
    from mstar.model.canary_qwen.submodules import CanaryQwenLLMSubmodule
    from mstar.model.components.qwen3_lm import Qwen3DenseLM, Qwen3LMConfig

    config = Qwen3LMConfig.from_hf(dict(hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                                        num_key_value_heads=1, head_dim=8, intermediate_size=32, vocab_size=20))
    llm = Qwen3DenseLM(config, array="kv")
    stops = SimpleNamespace(stop_token_ids=frozenset({11, 12}))
    node = CanaryQwenLLMSubmodule(llm, stops, (audio_encoder(),), text_prompts=False)
    assert node.max_batch_size(PREFILL_WALK) == 16 and node.max_batch_size("decode") is None
    (capture,) = node.get_accelerator_graph_configs(torch.device("cpu"))
    assert capture.capture_graph_walk == "decode" and capture.capture_batch_sizes == [1, 2, 4, 8, 16, 32, 64]
    info = SimpleNamespace(
        graph_walk="decode", resource_configs={SAMPLER: SimpleNamespace(ignore_eos=False)},
        dynamic_loop_iter_counts={}, max_tokens=100,
    )
    assert [node.check_stop("a", info, {"new_token": [torch.tensor([t])]}) for t in (11, 12, 3)] == [
        {"decode_loop"}, {"decode_loop"}, set(),
    ]
    walks = object.__new__(CanaryQwenModel).get_graph_walk_graphs()
    assert walks[node.DECODE_WALK].name == node.DECODE_LOOP and node.SAMPLER == SAMPLER
    # the walk names configs and metrics read
    assert set(walks) == {PREFILL_WALK, node.DECODE_WALK} == {"prefill", "decode"}


def _qwen_tokenizer():
    """A tiny byte-level BPE with Qwen3's end-of-turn tokens, as the base LLM's repo ships them."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(["the cat sat on the mat"], trainers.BpeTrainer(
        vocab_size=300, special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    ))
    return PreTrainedTokenizerFast(
        tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>", clean_up_tokenization_spaces=False,
    )


def test_a_transcript_passes_the_data_worker_with_its_stop_ids(tmp_path, monkeypatch):
    """The data worker drops the stop ids Canary-Qwen's ``text_output`` declares from the
    transcript, and tags the chunk that ends it."""
    pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    import queue

    from mstar.api_server.data_worker import InlineTokens, PreprocessWorkerThread, RequestOutputState

    tokenizer = _qwen_tokenizer()
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: tokenizer)
    monkeypatch.setattr(
        CanaryQwenModelConfig, "from_pretrained",
        lambda *a: SimpleNamespace(audio_locator_tag="<|audioplaceholder|>", llm=SimpleNamespace(vocab_size=1 << 20)),
    )
    (tmp_path / "llm").mkdir()
    (tmp_path / "config.json").write_text(json.dumps({"pretrained_llm": str(tmp_path / "llm")}))
    model = CanaryQwenModel(str(tmp_path))

    wt = PreprocessWorkerThread.__new__(PreprocessWorkerThread)
    wt.out_queue, wt.model, wt.request_model_kwargs = queue.Queue(), model, {}
    wt._draining_rids, wt._reads_done_sent, wt.in_flight_requests = set(), set(), set()
    wt.request_output_state = {"r": RequestOutputState()}
    tokens = [*tokenizer.encode(" the cat", add_special_tokens=False), tokenizer.convert_tokens_to_ids("<|im_end|>")]
    for token in tokens:  # one frame per decode step
        wt._emit_inline_tokens(InlineTokens(["r"], [token], "text"))
    chunks = [wt.out_queue.get_nowait() for _ in tokens]
    assert [c.modality for c in chunks] == ["text"] * len(tokens)
    assert b"".join(c.data for c in chunks) == b" the cat"
    assert [c.stopped for c in chunks] == [False] * (len(tokens) - 1) + [True]
