"""Grapheme-to-phoneme front end and sentence chunking for Kokoro.

Runs on the CPU in the API data worker (``process_prompt``). English uses
``misaki``'s lexicon G2P with, when the optional ``misaki[en]`` extra (which
bundles espeak-ng) is installed, its espeak fallback for out-of-dictionary
words; Japanese and Mandarin use ``misaki[ja]`` / ``misaki[zh]``; the other
languages Kokoro ships voices for go through espeak-ng.

Text is cut into chunks at sentence boundaries. A chunk never exceeds the
model's 510-phoneme window; sentences are packed up to a target size so the
first chunk is small (time-to-first-audio) while later ones amortize per-step
cost.
"""

from __future__ import annotations

import importlib.util
import logging
import re
import sys
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Kokoro voice-name prefixes -> espeak / misaki language, as the reference pipeline maps them.
LANG_ALIASES = {
    "en-us": "a", "en-gb": "b", "es": "e", "fr-fr": "f", "hi": "h", "it": "i", "pt-br": "p", "ja": "j", "zh": "z",
}
LANG_NAMES = {
    "a": "American English", "b": "British English", "e": "es", "f": "fr-fr", "h": "hi", "i": "it", "p": "pt-br",
    "j": "Japanese", "z": "Mandarin Chinese",
}
ESPEAK_LANGS = {"e", "f", "h", "i", "p"}

SENTENCE_END = set("!.?…")
# Kokoro-FastAPI / KPipeline cut long sentences at these, in order of preference.
CLAUSE_WATERFALL = (":;", ",—")
CLOSERS = {")", "”"}
PARAGRAPH_SPLIT = re.compile(r"\n+")
TEXT_SENTENCE_SPLIT = re.compile(r"(?<=[.!?…。！？])\s+")


def normalize_lang_code(lang: str) -> str:
    lang = lang.lower()
    lang = LANG_ALIASES.get(lang, lang)
    if lang not in LANG_NAMES:
        raise ValueError(f"Unsupported Kokoro language {lang!r}; supported: {sorted(LANG_NAMES)}")
    return lang


@dataclass(frozen=True)
class Chunk:
    """One synthesis unit: the source text and its phoneme string."""

    text: str
    phonemes: str


def _tokens_phonemes(tokens) -> str:
    return "".join((t.phonemes or "") + (" " if t.whitespace else "") for t in tokens).strip()


def _tokens_text(tokens) -> str:
    return "".join(t.text + t.whitespace for t in tokens).strip()


def split_sentences(tokens) -> list[list]:
    """Group misaki tokens into sentences, keeping closing quotes/brackets
    with the sentence they end."""
    sentences: list[list] = []
    current: list = []
    for i, token in enumerate(tokens):
        current.append(token)
        ends = token.phonemes in SENTENCE_END
        if ends and i + 1 < len(tokens) and tokens[i + 1].phonemes in CLOSERS:
            continue
        closes = token.phonemes in CLOSERS and len(current) > 1 and current[-2].phonemes in SENTENCE_END
        if ends or closes:
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)
    return sentences


def _split_long(tokens: list, hard_max: int) -> list[list]:
    """Cut a sentence longer than ``hard_max`` phonemes: at the last clause
    mark that fits, else at the last whitespace, else hard."""
    if len(_tokens_phonemes(tokens)) <= hard_max:
        return [tokens]
    for marks in CLAUSE_WATERFALL:
        cut = None
        for i in range(len(tokens) - 1, 0, -1):
            if tokens[i].phonemes in marks and len(_tokens_phonemes(tokens[: i + 1])) <= hard_max:
                cut = i + 1
                break
        if cut is not None:
            return [tokens[:cut]] + _split_long(tokens[cut:], hard_max)
    cut = None
    for i in range(len(tokens) - 1, 0, -1):
        if tokens[i - 1].whitespace and len(_tokens_phonemes(tokens[:i])) <= hard_max:
            cut = i
            break
    if cut is None:
        cut = 1
    return [tokens[:cut]] + _split_long(tokens[cut:], hard_max)


def split_phonemes(phonemes: str, hard_max: int) -> list[str]:
    """Cut a phoneme string into pieces of at most ``hard_max``: at the last
    space that fits, else hard. For a single word too long for the window
    (a long number, an ID, a hyphenated compound)."""
    pieces = []
    phonemes = phonemes.strip()
    while len(phonemes) > hard_max:
        cut = phonemes.rfind(" ", 1, hard_max + 1)
        if cut <= 0:
            cut = hard_max
        pieces.append(phonemes[:cut].strip())
        phonemes = phonemes[cut:].strip()
    if phonemes:
        pieces.append(phonemes)
    return pieces


def pack_pieces(pieces: list[list], target: int, first_target: int | None = None) -> list[list]:
    """Greedily merge consecutive pieces while the phoneme count stays within
    ``target`` (``first_target`` for the first chunk); a single piece may
    exceed it."""
    chunks: list[list] = []
    current: list = []
    limit = target if first_target is None else first_target
    for piece in pieces:
        if current and len(_tokens_phonemes(current + piece)) > limit:
            chunks.append(current)
            current = []
            limit = target
        current = current + piece
    if current:
        chunks.append(current)
    return chunks


def chunk_tokens(tokens, target: int, hard_max: int, first_target: int | None = None) -> list[Chunk]:
    pieces: list[list] = []
    for sentence in split_sentences(tokens):
        pieces.extend(_split_long(sentence, hard_max))
    chunks = []
    for group in pack_pieces(pieces, target, first_target):
        # only a lone token can still exceed the window: _split_long cuts between tokens
        text = _tokens_text(group)
        chunks.extend(Chunk(text=text, phonemes=ps) for ps in split_phonemes(_tokens_phonemes(group), hard_max))
    return chunks


def chunk_phoneme_strings(
    pairs: list[tuple[str, str]], target: int, hard_max: int, first_target: int | None = None
) -> list[Chunk]:
    """Pack (text, phonemes) sentences produced by a string-level G2P."""
    chunks: list[Chunk] = []
    cur_text: list[str] = []
    cur_ps: list[str] = []
    limit = target if first_target is None else first_target
    for text, sentence_ps in pairs:
        for piece, ps in enumerate(split_phonemes(sentence_ps, hard_max)):
            if cur_ps and len(" ".join(cur_ps + [ps])) > limit:
                chunks.append(Chunk(" ".join(cur_text), " ".join(cur_ps)))
                cur_text, cur_ps = [], []
                limit = target
            if piece == 0 or not cur_text:
                cur_text.append(text.strip())
            cur_ps.append(ps)
    if cur_ps:
        chunks.append(Chunk(" ".join(cur_text), " ".join(cur_ps)))
    return chunks


def install_hint(lang: str) -> str:
    extra = {"j": "misaki[ja]", "z": "misaki[zh]"}.get(lang, "misaki[en]")
    return f"pip install '{extra}'"


def misaki_problem() -> str | None:
    """Why this environment can't run Kokoro's G2P, with the fix; None when it can.

    Every language goes through misaki. Each misaki release declares Requires-Python
    <3.13, so on 3.13+ the [kokoro] extra leaves it out (an environment marker; without
    one pip backtracks to an older mstar-ai). Installed past that cap (uv doesn't
    enforce it), its English G2P runs on 3.13 and 3.14, so one that is there is used.
    """
    if importlib.util.find_spec("misaki") is not None:
        return None
    if sys.version_info >= (3, 13):
        return (
            "Kokoro needs misaki for its G2P, and every misaki release declares Requires-Python <3.13, "
            f"so mstar-ai[kokoro] leaves it out on Python {sys.version_info.major}.{sys.version_info.minor}. "
            "Serve Kokoro from a Python 3.12 environment (uv venv --python 3.12, then install "
            "mstar-ai[kokoro] there), or install misaki here past its cap: uv pip install 'misaki>=0.9.4' "
            "(pip needs --ignore-requires-python)"
        )
    return "Kokoro needs misaki for its G2P: pip install 'mstar-ai[kokoro]' (from a checkout, '.[kokoro]')"


class G2PFrontend:
    """Lazily constructed per-language phonemizers plus chunking."""

    def __init__(
        self, chunk_target: int, max_phonemes: int, espeak_fallback: bool = True, first_chunk_target: int | None = None
    ):
        self.chunk_target = chunk_target
        self.first_chunk_target = first_chunk_target
        self.max_phonemes = max_phonemes
        self.espeak_fallback = espeak_fallback
        self._backends: dict[str, object] = {}
        # languages whose optional backend failed to import, with the reason:
        # a stream of requests for one of them must not retry the import each time
        self._unavailable: dict[str, str] = {}

    def available(self, lang: str) -> bool:
        """Whether this process can phonemize ``lang``.

        English is judged by the presence of ``misaki.en`` (its backend loads
        spaCy, which the process answering ``/v1/audio/voices`` never needs);
        the other languages by constructing their backend, which is cheap.
        """
        if lang in self._backends:
            return True
        if lang in self._unavailable:
            return False
        if lang in ("a", "b"):
            try:
                present = importlib.util.find_spec("misaki.en") is not None
            except ImportError:
                present = False
            if not present:
                self._unavailable[lang] = f"Kokoro G2P for language {lang!r} needs `{install_hint(lang)}`"
            return present
        try:
            self.backend(lang)
        except ImportError:
            return False
        return True

    def _english_fallback(self, british: bool):
        if not self.espeak_fallback:
            return None
        try:
            from misaki import espeak

            return espeak.EspeakFallback(british=british)
        except Exception as exc:  # noqa: BLE001 — optional dependency
            logger.warning("espeak fallback unavailable (%s); out-of-dictionary words will be skipped", exc)
            return None

    def backend(self, lang: str):
        backend = self._backends.get(lang)
        if backend is not None:
            return backend
        if lang in self._unavailable:
            raise ImportError(self._unavailable[lang])
        try:
            if lang in ("a", "b"):
                from misaki import en

                british = lang == "b"
                backend = en.G2P(trf=False, british=british, fallback=self._english_fallback(british), unk="")
            elif lang == "j":
                from misaki import ja

                backend = ja.JAG2P()
            elif lang == "z":
                from misaki import zh

                backend = zh.ZHG2P(version=None)
            else:
                from misaki import espeak

                backend = espeak.EspeakG2P(language=LANG_NAMES[lang])
        except ImportError as exc:
            self._unavailable[lang] = f"Kokoro G2P for language {lang!r} needs `{install_hint(lang)}`: {exc}"
            raise ImportError(self._unavailable[lang]) from exc
        except OSError as exc:
            # spaCy raises OSError when its tagger model is not installed; misaki
            # only downloads it when it has network access.
            raise ImportError(
                "Kokoro English G2P needs the spaCy tagger: `python -m spacy download en_core_web_sm` "
                f"({exc})"
            ) from exc
        self._backends[lang] = backend
        return backend

    def chunk(self, text: str, lang: str) -> list[Chunk]:
        """Phonemize ``text`` and cut it into synthesis chunks."""
        lang = normalize_lang_code(lang)
        backend = self.backend(lang)
        chunks: list[Chunk] = []
        for paragraph in PARAGRAPH_SPLIT.split(text.strip()):
            if not paragraph.strip():
                continue
            if lang in ("a", "b"):
                _, tokens = backend(paragraph)
                chunks.extend(chunk_tokens(tokens, self.chunk_target, self.max_phonemes, self.first_chunk_target))
            else:
                sentences = [s for s in TEXT_SENTENCE_SPLIT.split(paragraph) if s.strip()]
                pairs = [(s, backend(s)[0]) for s in sentences]
                chunks.extend(
                    chunk_phoneme_strings(pairs, self.chunk_target, self.max_phonemes, self.first_chunk_target)
                )
        return chunks

    def chunk_phonemes(self, phonemes: str) -> list[Chunk]:
        """Caller-supplied phonemes bypass G2P; still bounded by the window."""
        phonemes = phonemes.strip()
        if not phonemes:
            return []
        if len(phonemes) > self.max_phonemes:
            raise ValueError(f"Phoneme string has {len(phonemes)} characters; the model window is {self.max_phonemes}")
        return [Chunk(text="", phonemes=phonemes)]
