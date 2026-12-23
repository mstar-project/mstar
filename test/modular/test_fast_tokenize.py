"""Chunked tokenization: cuts only at the start of a whitespace run, chunks
concatenate to the text, and the ids are identical to one encode (checked
against the real Qwen tokenizer when it is in the local cache)."""
import json
import os
import sys

import pytest

from mstar.utils import fast_tokenize
from mstar.utils.fast_tokenize import cut_points, encode_ids, split_at


def test_cuts_start_whitespace_runs_and_chunks_rebuild_the_text():
    text = ("word " * 300 + "a   b  \n\n  c. \n d" + " tail " * 300) * 4
    cuts = cut_points(text, chunk_chars=512, max_chunks=8)
    assert 1 <= len(cuts) <= 7
    for c in cuts:
        assert text[c] == " " and not text[c - 1].isspace()
    assert "".join(split_at(text, cuts)) == text
    assert cut_points("short text", chunk_chars=4096) == []
    assert cut_points("x" * 10000, chunk_chars=4096) == []  # no space: no safe cut


def test_a_short_text_or_a_slow_tokenizer_takes_the_plain_path():
    class _Slow:
        def __call__(self, text, add_special_tokens=True):
            assert add_special_tokens is False

            class _R:
                input_ids = [len(text)]
            return _R()

    assert encode_ids(_Slow(), "x" * 10000) == [10000]


def test_a_bos_adding_tokenizer_gets_one_bos_short_or_long():
    """A rendered chat template already opens with BOS. A tokenizer whose
    post-processor prepends one too (Llama 3, Muse Glimmer) must not add it
    on the short path when the chunked path does not."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.WordLevel({"<bos>": 0, "hello": 1, "world": 2, "[UNK]": 3}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens(["<bos>"])
    tok.post_processor = processors.TemplateProcessing(single="<bos> $A", special_tokens=[("<bos>", 0)])
    hf = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<bos>")

    short, long = "<bos>hello world", "<bos>hello" + " world" * 200
    assert cut_points(short, chunk_chars=64) == [] and cut_points(long, chunk_chars=64)
    for text in (short, long):
        ids = encode_ids(hf, text, chunk_chars=64)
        assert ids[:2] == [0, 1], ids[:3]
        assert ids == hf(text, add_special_tokens=False).input_ids


def _tokenizer():
    cache = os.environ.get("MSTAR_TEST_HF_HOME")
    if not cache:
        pytest.skip("set MSTAR_TEST_HF_HOME to a cache holding Qwen/Qwen3.5-0.8B for the identity check")
    os.environ.setdefault("HF_HOME", cache)
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")


@pytest.mark.parametrize("backend", ["fastokens", "tokenizers"])
def test_chunked_ids_are_identical_to_one_encode_on_the_benchmark_prompts(backend, monkeypatch):
    tok = _tokenizer()
    if backend == "tokenizers":
        monkeypatch.setitem(fast_tokenize._FASTOKENS_CACHE, tok, None)
    assert (fast_tokenize._fastokens_backend(tok) is None) == (backend == "tokenizers")
    prompts = os.environ.get("MSTAR_TEST_PROMPTS")
    texts = []
    if prompts and os.path.exists(prompts):
        d = json.load(open(prompts))
        for key in ("long8k", "long", "short"):
            texts += [x if isinstance(x, str) else x.get("prompt", "") for x in d.get(key, [])]
    texts += [
        "a   b  \n\n  c. \n d" * 2000, ("<|im_start|>user\nhello   world<|im_end|>\n" * 400),
        "x,y;z!! \n\nq" * 1500, "tab\tsep  arated\r\nlines " * 1200, "数字 123 456  文本 " * 1000,
    ]
    for t in texts:
        whole = tok(t, add_special_tokens=False).input_ids
        assert encode_ids(tok, t, chunk_chars=2048, max_chunks=8) == whole
        assert encode_ids(tok, t, chunk_chars=512, max_chunks=16) == whole


def test_chunked_encode_turns_the_crate_parallelism_on(monkeypatch):
    """The Rust backend only runs a batch in parallel while
    TOKENIZERS_PARALLELISM reads true; a serving environment that exported
    it false gets it flipped before the batch, unless the knob says no."""
    from mstar.utils.fast_tokenize import encode_ids

    class _Enc:
        def __init__(self, ids):
            self.ids = ids

    class _Backend:
        def encode_batch(self, parts, add_special_tokens=False):
            return [_Enc([len(p)]) for p in parts]

    class _Tok:
        backend_tokenizer = _Backend()

        def __call__(self, text):
            raise AssertionError("the chunked path was expected")

    text = "word " * 4000
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    monkeypatch.delenv("MSTAR_TOKENIZE_PARALLEL", raising=False)
    ids = encode_ids(_Tok(), text, chunk_chars=4096, max_chunks=8)
    assert sum(ids) == len(text) and os.environ["TOKENIZERS_PARALLELISM"] == "true"

    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    monkeypatch.setenv("MSTAR_TOKENIZE_PARALLEL", "0")
    encode_ids(_Tok(), text, chunk_chars=4096, max_chunks=8)
    assert os.environ["TOKENIZERS_PARALLELISM"] == "false"


def _byte_bpe(**end_token):
    """A small byte-level BPE tokenizer that fastokens loads, whose special token ``<|end|>`` takes ``end_token``."""
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    bpe = Tokenizer(models.BPE(
        vocab={"<|end|>": 0, "<": 1, "|": 2, "e": 3, "n": 4, "d": 5, ">": 6, "h": 7, "i": 8, "Ġ": 9},
        merges=[],
    ))
    bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bpe.decoder = decoders.ByteLevel()
    bpe.add_special_tokens([AddedToken("<|end|>", special=True, **end_token)])
    return PreTrainedTokenizerFast(tokenizer_object=bpe)


def test_fastokens_takes_a_long_text_whole(monkeypatch):
    """A cut right after a special token that strips the spaces behind it, as Phi-4-MM's do, would keep them."""
    pytest.importorskip("fastokens")
    hf = _byte_bpe(rstrip=True)
    text = "<|end|>  hi" * 2000
    (cut, *_) = cut_points(text)
    assert text[:cut].endswith("<|end|>")
    want = hf(text, add_special_tokens=False).input_ids
    hf.backend_tokenizer.encode_special_tokens = True
    want_plain = hf.backend_tokenizer.encode(text, add_special_tokens=False).ids
    assert fast_tokenize._fastokens_backend(hf) is not None

    assert encode_ids(hf, text) == want
    # split as plain text, the ids are the same cut or whole
    monkeypatch.setattr(fast_tokenize, "cut_points", lambda *args: pytest.fail("cut a text fastokens encodes"))
    assert fast_tokenize.encode_texts(hf, [text, "hi"]) == [want_plain, [7, 8]]


def test_a_broken_fastokens_install_is_logged(monkeypatch, caplog):
    hf = _byte_bpe()
    monkeypatch.setitem(sys.modules, "fastokens", None)  # `import fastokens` raises ImportError

    with caplog.at_level("INFO", logger="mstar.utils.fast_tokenize"):
        assert encode_ids(hf, "<|end|>hi") == [0, 7, 8]

    assert "falling back to HuggingFace tokenizers" in caplog.text


def test_fastokens_matches_tokenizers_and_falls_back_on_unsupported(caplog):
    """fastokens gives identical ids to HuggingFace tokenizers for both encode_ids (special tokens active)
    and encode_texts (special tokens split as plain text), and falls back once on unsupported models."""
    import logging

    pytest.importorskip("fastokens")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from mstar.utils.fast_tokenize import _FASTOKENS_CACHE, _fastokens_backend, encode_texts

    hf_bpe = _byte_bpe()

    assert _fastokens_backend(hf_bpe) is not None
    sample = "<|end|>hi <|end|>"
    assert encode_ids(hf_bpe, sample) == hf_bpe(sample, add_special_tokens=False).input_ids
    hf_bpe.backend_tokenizer.encode_special_tokens = True
    want_plain = [hf_bpe.backend_tokenizer.encode(sample, add_special_tokens=False).ids]
    assert encode_texts(hf_bpe, [sample]) == want_plain
    assert encode_ids(hf_bpe, sample) != want_plain[0]

    wl = Tokenizer(models.WordLevel({"[UNK]": 0, "hi": 1}, unk_token="[UNK]"))
    wl.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    hf_wl = PreTrainedTokenizerFast(tokenizer_object=wl)
    with caplog.at_level(logging.INFO, logger="mstar.utils.fast_tokenize"):
        assert _fastokens_backend(hf_wl) is None
        assert encode_ids(hf_wl, "hi") == [1]
        assert encode_texts(hf_wl, ["hi"]) == [[1]]
    assert len(caplog.records) == 1
    assert _FASTOKENS_CACHE.get(hf_wl) is None
