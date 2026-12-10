"""Pure-Python unit tests for ``/v1/audio/speech`` sentence chunking and Unicode mark tables."""

from __future__ import annotations

import re
import runpy
import sys
import types
import unicodedata
from pathlib import Path

import pytest

from mstar.api_server.openai.speech_chunking import _cut_evenly, _is_mark, split_sentences
from mstar.api_server.openai.unicode_marks import MARK_RANGES, UCD_VERSION

REPO_ROOT = Path(__file__).resolve().parents[2]
MARK_TABLE = REPO_ROOT / "rust/server/src/unicode_marks.rs"
PYTHON_MARK_TABLE = REPO_ROOT / "mstar/api_server/openai/unicode_marks.py"
GENERATOR = REPO_ROOT / "scripts/gen_unicode_marks.py"

LONG_TEXT = (
    "The train to the coast leaves at seven tomorrow morning, so please pack your bag tonight. "
    "She opened the window and let the cool evening air drift into the kitchen. "
    "Our meeting has been moved to Thursday afternoon because the room is being repainted! "
    "A gentle rain fell over the harbor while the fishing boats returned one by one. "
    "Remember to water the tomatoes twice a week during the hottest part of the summer? "
    "The museum's new exhibit traces the history of printing from wooden blocks to modern presses."
)


def test_short_text_is_one_chunk():
    assert split_sentences("Hello there. How are you?", max_chars=400) == ["Hello there. How are you?"]
    assert split_sentences("   ", max_chars=400) == []


def test_sentences_are_grouped_up_to_max_chars_and_never_cut():
    chunks = split_sentences(LONG_TEXT, max_chars=200)
    assert len(chunks) == 3
    assert all(len(c) <= 200 for c in chunks)
    assert " ".join(chunks) == " ".join(LONG_TEXT.split())
    # every chunk ends where a sentence ends
    assert all(c[-1] in ".!?" for c in chunks)


def test_cjk_terminators_and_paragraph_breaks_split():
    text = "今天天气很好。我们去公园散步吧！你觉得怎么样？\n\nSecond paragraph here."
    chunks = split_sentences(text, max_chars=9, min_chars=1)
    assert chunks[:3] == ["今天天气很好。", "我们去公园散步吧！", "你觉得怎么样？"]
    assert " ".join(chunks[3:]) == "Second paragraph here."

    paragraphs = split_sentences("First paragraph no period\n\nsecond paragraph no period", max_chars=30, min_chars=1)
    assert paragraphs == ["First paragraph no period", "second paragraph no period"]


def test_cjk_sentences_in_one_chunk_are_joined_without_a_space():
    text = "今天天气很好。我们去公园散步吧！你觉得怎么样？" * 2
    chunks = split_sentences(text, max_chars=30, min_chars=1)
    assert "".join(chunks) == text and all(" " not in c for c in chunks)
    assert split_sentences("Hi there. 你好。Bye now.", max_chars=12, min_chars=1) == ["Hi there.", "你好。Bye now."]


def test_quotes_after_terminators_stay_with_their_sentence():
    text = 'He said "Wait!" Then she left. "Really?" she asked. Yes.'
    chunks = split_sentences(text, max_chars=20, min_chars=1)
    assert chunks[0] == 'He said "Wait!"'
    assert chunks[1] == "Then she left."
    assert chunks[2] == '"Really?" she asked.'


def test_overlong_sentence_is_wrapped_at_clauses_then_spaces():
    sentence = "alpha beta gamma, delta epsilon zeta, eta theta iota, kappa lambda mu nu xi omicron"
    chunks = split_sentences(sentence, max_chars=30, min_chars=1)
    assert all(len(c) <= 30 for c in chunks)
    assert " ".join(chunks).replace(" ,", ",") == sentence
    assert chunks[0] == "alpha beta gamma,"


def test_tiny_trailing_fragment_merges_into_previous_chunk():
    text = (
        "A sentence that is fairly long and goes on for a while to fill the chunk nicely. "
        "Yes."
    )
    chunks = split_sentences(text, max_chars=90, min_chars=24)
    assert chunks == [" ".join(text.split())]


def test_max_chars_must_be_positive():
    with pytest.raises(ValueError):
        split_sentences("a. b.", max_chars=0)


def test_an_even_cut_uses_the_checked_in_mark_set():
    """U+0897 changes category in UCD 16, but the checked-in table keeps
    the cut at the UCD 15 position on every supported interpreter."""
    text = "a" * 267 + "\u0897" + "b" * 533
    chunks = split_sentences(text, max_chars=400, min_chars=24)
    assert UCD_VERSION == "15.0.0"
    assert [len(c) for c in chunks] == [267, 267, 267]
    assert "".join(chunks) == text


def test_even_cut_uses_checked_in_marks_when_interpreter_categories_move(monkeypatch):
    original_category = unicodedata.category
    monkeypatch.setattr(
        unicodedata,
        "category",
        lambda c: "Mn" if c == "\u0897" else original_category(c),
    )
    text = "a" * 267 + "\u0897" + "b" * 533
    chunks = split_sentences(text, max_chars=400, min_chars=24)
    assert [len(c) for c in chunks] == [267, 267, 267]


def test_cut_evenly_falls_back_when_piece_is_all_marks():
    marks = "\u0301" * 10
    pieces = _cut_evenly(marks, max_chars=4)
    assert "".join(pieces) == marks
    assert all(len(p) <= 4 for p in pieces)


def test_both_frontends_use_the_same_generated_mark_table():
    source = MARK_TABLE.read_text()
    ranges = [
        (int(low, 16), int(high, 16))
        for low, high in re.findall(r"\(0x([0-9a-f]+), 0x([0-9a-f]+)\)", source)
    ]
    assert len(ranges) > 100, f"no table parsed out of {MARK_TABLE}"
    assert ranges == list(MARK_RANGES)
    assert all(high + 1 < next_low for (_, high), (next_low, _) in zip(ranges, ranges[1:], strict=False))
    generator = runpy.run_path(str(GENERATOR))
    assert source == generator["render"](ranges, UCD_VERSION)
    assert PYTHON_MARK_TABLE.read_text() == generator["render_python"](ranges, UCD_VERSION)
    if unicodedata.unidata_version == UCD_VERSION:
        assert ranges == generator["mark_ranges"]()


def test_generator_refuses_an_unintended_ucd_change(tmp_path, monkeypatch):
    generator = runpy.run_path(str(GENERATOR))
    globals_ = generator["main"].__globals__
    python_table = tmp_path / "unicode_marks.py"
    rust_table = tmp_path / "unicode_marks.rs"
    python_table.write_text('UCD_VERSION = "15.0.0"\n')
    rust_table.write_text("old Rust table\n")
    monkeypatch.setitem(globals_, "PYTHON_TABLE", python_table)
    monkeypatch.setitem(globals_, "RUST_TABLE", rust_table)
    monkeypatch.setitem(globals_, "mark_ranges", lambda: [(0x300, 0x301)])
    monkeypatch.setitem(globals_, "unicodedata", types.SimpleNamespace(unidata_version="14.0.0"))
    monkeypatch.setattr(sys, "argv", ["gen_unicode_marks.py"])

    with pytest.raises(SystemExit, match="--allow-version-change"):
        generator["main"]()
    assert python_table.read_text() == 'UCD_VERSION = "15.0.0"\n'
    assert rust_table.read_text() == "old Rust table\n"

    generator["main"](["--allow-version-change"])
    assert 'UCD_VERSION = "14.0.0"' in python_table.read_text()
    assert "Source UCD 14.0.0" in rust_table.read_text()


@pytest.mark.parametrize(
    "text",
    [
        "你好" * 300,
        "สวัสดี" * 200,
        "x" * 1000,
        "x" * 410,
        "x" * 401 + ". " + "y" * 399 + ".",
    ],
    ids=["cjk-600", "thai-1200", "latin-1000", "latin-410-short-leftover", "latin-401-then-sentence"],
)
def test_text_with_no_break_points_is_still_cut_to_max_chars(text):
    chunks = split_sentences(text, max_chars=400)
    assert len(chunks) > 1
    assert max(len(c) for c in chunks) <= 400
    assert min(len(c) for c in chunks) >= 24
    assert not any(_is_mark(c[0]) for c in chunks)
    assert "".join(chunks).replace(" ", "") == text.replace(" ", "")


def test_orpheus_splits_an_input_longer_than_its_output_cap():
    """2,048 output tokens are about 25 s of speech; a longer input came back cut short with a 200."""
    pytest.importorskip("pydantic")
    from mstar.api_server.openai import adapters

    adapter = adapters.OrpheusAdapter()
    text = "The quick brown fox jumps over the lazy dog. " * 22
    assert adapter.speech_chunk_min_chars is not None and len(text) >= adapter.speech_chunk_min_chars
    assert len(adapter.split_speech_text(text)) > 1
