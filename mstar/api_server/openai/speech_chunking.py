"""Sentence chunking for ``/v1/audio/speech``.

Long inputs are split into sentence groups that are synthesized as separate
requests and played back in order. This keeps every autoregressive
text-to-speech request inside the length its model was trained for, lets the
engine batch the pieces of one long input like independent requests, and
starts the second piece while the first is still streaming (see
``serving_speech``). Splitting is purely textual and model-agnostic.
"""

from __future__ import annotations

import re
from bisect import bisect_right

from .unicode_marks import MARK_RANGES

_MARK_STARTS = tuple(low for low, _ in MARK_RANGES)

# One sentence: a lazy body up to a Latin terminator (with any closing quotes
# or brackets) that precedes whitespace or the end, a CJK terminator, a
# paragraph break, or the end of the text.
_SENTENCE = re.compile(
    r""".+?(?:
        [.!?;]["'”’)\]]*(?=\s|\Z)
      | [。！？；]
      | (?=\n[ \t]*\n)
      | \Z
    )""",
    re.VERBOSE | re.DOTALL,
)
# Soft break points inside an over-long sentence, most preferred first. A Latin
# clause mark breaks only before whitespace, so "4,500,000" and "9:45" stay whole.
_SOFT_BREAKS = (
    re.compile(r"(?<=[,;:])\s+|(?<=[，；：])\s*"),
    re.compile(r"\s+"),
)


def _is_mark(c: str) -> bool:
    code = ord(c)
    after = bisect_right(_MARK_STARTS, code)
    return after > 0 and code <= MARK_RANGES[after - 1][1]


def _cut_evenly(text: str, max_chars: int) -> list[str]:
    """Near-equal pieces of at most ``max_chars``, none starting on a combining mark."""
    pieces: list[str] = []
    start = 0
    while len(text) - start > max_chars:
        left = len(text) - start
        n = -(-left // max_chars)  # pieces still needed
        end = cut = start + -(-left // n)
        while cut > start and _is_mark(text[cut]):
            cut -= 1
        if cut == start:  # nothing but marks: cut anyway
            cut = end
        pieces.append(text[start:cut])
        start = cut
    pieces.append(text[start:])
    return pieces


def _hard_wrap(sentence: str, max_chars: int) -> list[str]:
    """Split one over-long sentence at clause boundaries, then at spaces, then
    (for text with neither, such as Thai or Chinese without punctuation) into
    near-equal pieces of at most ``max_chars``."""
    pieces = [sentence]
    for pattern in _SOFT_BREAKS:
        wrapped: list[str] = []
        for piece in pieces:
            if len(piece) <= max_chars:
                wrapped.append(piece)
                continue
            current = ""
            for part in (p.strip() for p in pattern.split(piece)):
                if not part:
                    continue
                candidate = f"{current} {part}" if current else part
                if current and len(candidate) > max_chars:
                    wrapped.append(current)
                    current = part
                else:
                    current = candidate
            if current:
                wrapped.append(current)
        pieces = wrapped
    return [q for p in pieces for q in (_cut_evenly(p, max_chars) if len(p) > max_chars else [p])]


def _join(left: str, right: str) -> str:
    """Two sentences of one chunk: a space after a Latin sentence, none after a CJK one."""
    return left + right if left[-1] in "。！？；" else f"{left} {right}"


def split_sentences(text: str, max_chars: int = 400, min_chars: int = 24) -> list[str]:
    """Group ``text`` into sentence chunks of at most ``max_chars`` characters.

    Sentences are never cut unless one alone exceeds ``max_chars`` (then it is
    wrapped at clause boundaries, then spaces, then by length). A trailing
    fragment shorter than ``min_chars`` is merged into its predecessor so the
    model is not asked to voice a lone "Okay." Returns ``[text]`` when nothing
    needs splitting and ``[]`` for blank input.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    sentences: list[str] = []
    for match in _SENTENCE.finditer(text):
        piece = " ".join(match.group(0).split())
        if not piece:
            continue
        sentences.extend(_hard_wrap(piece, max_chars) if len(piece) > max_chars else [piece])

    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + 1 + len(sentence) > max_chars:
            chunks.append(current)
            current = sentence
        else:
            current = _join(current, sentence) if current else sentence
    if current:
        chunks.append(current)

    if (
        len(chunks) > 1
        and len(chunks[-1]) < min_chars
        and len(chunks[-2]) + 1 + len(chunks[-1]) <= max_chars * 5 // 4
    ):
        chunks[-2:] = [_join(chunks[-2], chunks[-1])]
    return chunks
