"""A model's token ids are the ones its checkpoint's ``tokenizer.json`` gives.

transformers 5 builds a tokenizer class with its own constructor (``GPT2TokenizerFast``,
``LlamaTokenizerFast``) from the file's vocabulary and merges alone, with the class's
pre-tokenizer and normalizer in place of the file's. Tiny tokenizers with the two
checkpoints' own splitting rules stand in for them here."""

import json

import pytest
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

# Phi-4-multimodal's pre-tokenizer pattern (GPT-4o's)
O200K_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
PHI4MM_TEXTS = ["Yes.\nNo", "Hello!\n\nThanks!", "it's", "f(x);\n\n\nreturn"]
PHI4MM_CONFIG = {
    "hidden_size": 3072, "intermediate_size": 8192, "num_hidden_layers": 2, "num_attention_heads": 24,
    "num_key_value_heads": 8, "vocab_size": 1024, "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
    "partial_rotary_factor": 0.75, "max_position_embeddings": 131072, "original_max_position_embeddings": 4096,
    "rope_scaling": {"type": "longrope", "short_factor": [1.0] * 48, "long_factor": [1.0] * 48},
}
PHI4MM_TEMPLATE = (
    "{% for message in messages %}{{ '<|' + message['role'] + '|>' + message['content'] + '<|end|>' }}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|assistant|>' }}{% endif %}"
)


@pytest.mark.parametrize("text", PHI4MM_TEXTS)
def test_phi4mm_prompt_ids_are_tokenizer_jsons(tmp_path, monkeypatch, text):
    from mstar.model.multimodal import PromptPart
    from mstar.model.phi4mm.components.audio import Phi4MMAudioConfig
    from mstar.model.phi4mm.components.vision import Phi4MMVisionConfig
    from mstar.model.phi4mm.phi4mm_model import Phi4MMModel

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(O200K_PATTERN), behavior="removed", invert=True),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(PHI4MM_TEXTS * 4, trainers.BpeTrainer(
        vocab_size=400, special_tokens=["<|endoftext|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    ))
    turn_marks = ("<|user|>", "<|end|>", "<|assistant|>")
    tok.add_special_tokens([AddedToken(mark, rstrip=True, normalized=False) for mark in turn_marks])
    tok.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "GPT2TokenizerFast", "eos_token": "<|endoftext|>", "chat_template": PHI4MM_TEMPLATE,
    }))
    (tmp_path / "config.json").write_text(json.dumps(PHI4MM_CONFIG))
    # the towers' many settings have no part in the ids
    monkeypatch.setattr(Phi4MMVisionConfig, "from_dir", classmethod(lambda cls, path: cls()))
    monkeypatch.setattr(Phi4MMAudioConfig, "from_hf", classmethod(lambda cls, hf: cls()))

    ids = Phi4MMModel(str(tmp_path))._prompt_ids([PromptPart("text", text=text)], {})

    assert ids.tolist() == tok.encode(f"<|user|>{text}<|end|><|assistant|>").ids


def test_voxcpm2_ids_are_tokenizer_jsons(tmp_path, monkeypatch):
    from mstar.model.voxcpm2.config import VoxCPM2Config
    from mstar.model.voxcpm2.voxcpm2_model import VoxCPM2Model

    vocab = {token: i for i, token in enumerate(["<unk>", "<s>", "</s>", "\u2581", "h", "e", "l", "o"])}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>", fuse_unk=True, byte_fallback=True))
    tok.normalizer = normalizers.Sequence([normalizers.Prepend("\u2581"), normalizers.Replace(" ", "\u2581")])
    tok.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "LlamaTokenizerFast"}))
    (tmp_path / "config.json").write_text("{}")
    monkeypatch.setattr(VoxCPM2Config, "from_pretrained", classmethod(lambda cls, path: cls()))

    assert VoxCPM2Model(str(tmp_path)).tokenize(" hello") == tok.encode(" hello").ids
