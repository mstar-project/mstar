"""Agent-facing docs name only paths and code symbols that exist.

AGENTS.md, the skills and the review prompt point readers at files, functions,
classes and env vars. When the code under them is renamed or removed the prose
keeps pointing at it, and an agent following it searches for something that
isn't there. This test resolves every such reference against the tree.
"""

from __future__ import annotations

import functools
import os
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

DOCS = sorted(
    [REPO / "AGENTS.md", REPO / "CONTRIBUTING.md", REPO / ".github/review/review-prompt.md"]
    + list((REPO / ".claude/skills").rglob("*.md"))
)

_SKIP_DIRS = {".git", "target", "node_modules", "__pycache__", ".venv", "build", "dist", "ref"}
_CODE_EXT = {".py", ".rs", ".sh", ".toml", ".yaml", ".yml", ".json", ".pyi", ".cfg", ".ini"}

# Names from outside this repo (torch, CUDA, other projects, shell) and paths a
# skill tells the reader to create.
EXTERNAL = {
    "TORCH_LOGS", "make_graphed_callables", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES",
    "FLASH_ATTENTION_DISABLE_PAGEDKV", "results/report.md", "results/harness-notes.md", "media/README.md",
}


@functools.cache
def _files() -> tuple[list[str], set[str], set[str]]:
    """(repo paths, basenames with and without extension, identifiers in code)."""
    paths, names, idents = [], set(), set()
    for root, dirs, files in os.walk(REPO):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS and not d.startswith(".") or d in {".claude", ".github"}]
        for name in files:
            full = Path(root) / name
            rel = full.relative_to(REPO).as_posix()
            paths.append(rel)
            names.add(name)
            names.add(full.stem)
            if full.suffix in _CODE_EXT:
                try:
                    idents.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", full.read_text(errors="ignore")))
                except OSError:
                    pass
    return paths, names, idents


def _path_exists(target: str, doc: Path) -> bool:
    target = target.split(":", 1)[0].rstrip("/")
    if (REPO / target).exists() or (doc.parent / target).exists():
        return True
    # Docs often name a file by its tail (`kv/manager.py`); accept a tail that
    # names exactly one file or directory.
    paths, _, _ = _files()
    return any(p == target or p.endswith("/" + target) or ("/" + target + "/") in ("/" + p) for p in paths)


_LINK = re.compile(r"\]\(([^)\s#]+)(?:#[^)]*)?\)")
_TICK = re.compile(r"`([^`\n]+)`")
# A bare file name (`results.json`) is usually something a run writes; only a
# token with a directory in it is checked as a path.
_PATH = re.compile(r"^[A-Za-z0-9_.\-]*/[A-Za-z0-9_.\-/]+\.(?:py|rs|rst|md|mdx|yaml|yml|toml|sh|json)(?::\d+)?$")
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*(?:\(\))?$")


def _looks_like_code(part: str) -> bool:
    """A name an author would only write if it existed: snake_case, CamelCase, or an UPPER_SNAKE knob."""
    if len(part) <= 3:
        return False
    return "_" in part.strip("_") or re.search(r"[a-z][A-Z]", part) is not None


def _in_a_file_name(part: str) -> bool:
    _, names, _ = _files()
    return part in names or any(part in name for name in names)


def _dangling(doc: Path) -> list[str]:
    _, names, idents = _files()
    text = doc.read_text()
    bad = []
    for m in _LINK.finditer(text):
        target = m.group(1)
        if target.startswith(("http:", "https:", "mailto:")) or target in EXTERNAL:
            continue
        if not _path_exists(target, doc):
            bad.append(f"link {target}")
    for m in _TICK.finditer(text):
        token = m.group(1).strip()
        if token in EXTERNAL or "<" in token or "*" in token:
            continue
        if _PATH.match(token):
            if not _path_exists(token, doc):
                bad.append(f"path {token}")
        elif _IDENT.match(token) and "/" not in token:
            for part in token.removesuffix("()").split("."):
                if _looks_like_code(part) and part not in EXTERNAL and part not in idents and not _in_a_file_name(part):
                    bad.append(f"symbol {part} (in `{token}`)")
    return bad


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.relative_to(REPO).as_posix())
def test_agent_doc_names_only_what_exists(doc):
    bad = _dangling(doc)
    assert not bad, (
        f"{doc.relative_to(REPO)} names things that aren't in the tree:\n  " + "\n  ".join(bad)
        + "\nFix the reference, delete the sentence, or (for a name from outside this repo) add it to EXTERNAL."
    )
