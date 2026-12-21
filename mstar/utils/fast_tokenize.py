"""Tokenize a long prompt as parallel chunks, byte-identical to one encode.

An 8k-token prompt costs the fast tokenizer ~15 ms single-threaded, a quarter
of the request's time to first token. The Rust backend encodes a batch in
parallel, so a long text is cut into chunks and encoded as one batch; the
cuts are chosen so every pre-token stays whole, which keeps the BPE merges,
and so the ids, identical to encoding the whole text.

The cut rule assumes a GPT-style pre-tokenizer (the Qwen2 family, GPT-2,
Llama 3): a space starts a pre-token unless it sits inside a run of
whitespace, so a cut is placed only right before a space whose previous
character is not whitespace. Runs of whitespace, newline runs and the
punctuation-plus-newline pre-tokens are never cut, and special-token strings
contain no space. The identity is checked by test/modular/test_fast_tokenize.py
against the real tokenizer over the benchmark prompts.
"""
from __future__ import annotations

import logging
import os
import weakref

logger = logging.getLogger(__name__)

# Below this many characters a single encode is as fast; above it chunking
# pays. ~4 KB of text is roughly 1k tokens.
DEFAULT_CHUNK_CHARS = int(os.environ.get("MSTAR_TOKENIZE_CHUNK_CHARS", "4096"))
DEFAULT_MAX_CHUNKS = int(os.environ.get("MSTAR_TOKENIZE_MAX_CHUNKS", "8"))

# tokenizer -> fastokens.Tokenizer, or None when fastokens is unavailable or cannot load its JSON.
# Keyed weakly on the Python tokenizer wrapper so multiprocessing pickles don't carry a Rust handle.
_FASTOKENS_CACHE: weakref.WeakKeyDictionary[object, object | None] = weakref.WeakKeyDictionary()
_MISSING = object()


def _fastokens_backend(tokenizer):
    """Cached ``fastokens.Tokenizer`` built from ``tokenizer.backend_tokenizer``, or None to fall back to
    HuggingFace ``tokenizers``. Chosen once per tokenizer instance and logged on fallback."""
    try:
        cached = _FASTOKENS_CACHE.get(tokenizer, _MISSING)
    except TypeError:
        return None
    if cached is not _MISSING:
        return cached
    backend = getattr(tokenizer, "backend_tokenizer", None)
    to_str = getattr(backend, "to_str", None)
    if to_str is None:
        _FASTOKENS_CACHE[tokenizer] = None
        return None
    try:
        import fastokens

        ft = fastokens.Tokenizer.from_json_str(to_str())
    except ImportError:
        ft = None
    except Exception as exc:  # noqa: BLE001 — unsupported tokenizer.json falls back cleanly to tokenizers
        logger.info(
            "fastokens could not load %s (%s); falling back to HuggingFace tokenizers",
            getattr(tokenizer, "name_or_path", type(tokenizer).__name__), exc,
        )
        ft = None
    _FASTOKENS_CACHE[tokenizer] = ft
    return ft


def cut_points(
    text: str, chunk_chars: int = DEFAULT_CHUNK_CHARS, max_chunks: int = DEFAULT_MAX_CHUNKS,
) -> list[int]:
    """Indices where ``text`` may be cut: each is a space that starts a
    whitespace run, at or after the next chunk target. Empty when the text is
    short or no safe cut exists."""
    n = len(text)
    if chunk_chars <= 0 or n <= chunk_chars:
        return []
    want = min(max_chunks, max(2, n // chunk_chars))
    size = n // want
    cuts: list[int] = []
    at = 0
    for _ in range(want - 1):
        target = at + size
        if target >= n:
            break
        i = text.find(" ", target)
        while i > 0 and text[i - 1].isspace():
            i = text.find(" ", i + 1)
        if i <= 0 or i >= n - 1:
            break
        cuts.append(i)
        at = i
    return cuts


def split_at(text: str, cuts: list[int]) -> list[str]:
    parts = []
    at = 0
    for c in cuts:
        parts.append(text[at:c])
        at = c
    parts.append(text[at:])
    return parts


def _parallelism_on() -> None:
    """The Rust backend encodes a batch on its thread pool only while
    ``TOKENIZERS_PARALLELISM`` reads true; serving environments often export
    it false (to silence the fork warning), which makes the chunked encode
    no faster than one encode (18 vs 19 ms for 8.8k tokens on H200 hosts).
    ``MSTAR_TOKENIZE_PARALLEL=0`` leaves the variable alone."""
    if os.environ.get("MSTAR_TOKENIZE_PARALLEL", "1") != "1":
        return
    if os.environ.get("TOKENIZERS_PARALLELISM", "").lower() not in ("true", "1"):
        os.environ["TOKENIZERS_PARALLELISM"] = "true"


def encode_ids(
    tokenizer, text: str, chunk_chars: int = DEFAULT_CHUNK_CHARS,
    max_chunks: int = DEFAULT_MAX_CHUNKS,
) -> list[int]:
    """Token ids of ``text`` as written: special tokens only where the text
    spells them, never the post-processor's (a rendered chat template already
    opens with its BOS), as ``apply_chat_template(tokenize=True)`` encodes.
    Uses ``fastokens`` when available and supported by the tokenizer; otherwise
    runs HuggingFace's Rust backend over parallel chunks for long texts."""
    split_special = bool(getattr(tokenizer, "split_special_tokens", False))
    ft = _fastokens_backend(tokenizer)
    if ft is not None:
        cuts = cut_points(text, chunk_chars, max_chunks)
        if not cuts:
            return list(ft.encode(text, add_special_tokens=False, split_special_tokens=split_special).ids)
        ids: list[int] = []
        for enc in ft.encode_batch(split_at(text, cuts), add_special_tokens=False, split_special_tokens=split_special):
            ids.extend(enc.ids)
        return ids
    backend = getattr(tokenizer, "backend_tokenizer", None)
    cuts = cut_points(text, chunk_chars, max_chunks) if backend is not None else []
    if not cuts:
        return list(tokenizer(text, add_special_tokens=False).input_ids)
    _parallelism_on()
    # as ``tokenizer`` sets it on each call: an unpickled backend forgets it
    backend.encode_special_tokens = split_special
    encodings = backend.encode_batch(split_at(text, cuts), add_special_tokens=False)
    ids: list[int] = []
    for enc in encodings:
        ids.extend(enc.ids)
    return ids


def encode_texts(tokenizer, texts: list[str]) -> list[list[int]]:
    """Each text's token ids as plain text: a special token's spelling is its characters, never its id,
    whatever ``split_special_tokens`` the tokenizer was loaded or unpickled with, and no post-processor
    tokens. Uses ``fastokens`` when available and supported, falling back to HuggingFace ``tokenizers``."""
    if not texts:
        return []
    pieces: list[str] = []
    owners: list[int] = []
    for i, text in enumerate(texts):
        for piece in split_at(text, cut_points(text)):
            pieces.append(piece)
            owners.append(i)
    ft = _fastokens_backend(tokenizer)
    if ft is not None:
        encodings = ft.encode_batch(pieces, add_special_tokens=False, split_special_tokens=True)
    else:
        backend = tokenizer.backend_tokenizer
        _parallelism_on()
        backend.encode_special_tokens = True
        encodings = backend.encode_batch(pieces, add_special_tokens=False)
    out: list[list[int]] = [[] for _ in texts]
    for i, enc in zip(owners, encodings, strict=True):
        out[i].extend(enc.ids)
    return out
