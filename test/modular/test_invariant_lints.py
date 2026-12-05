"""Static checks for the AGENTS.md invariants that a scan of the source can decide.

Each check names its invariant. A ``KNOWN`` map holds the violations that were
already on ``main`` when the check landed, as per-file counts: it may only
shrink. A new violation fails, and so does a count that has dropped, so the
entry is lowered in the same change that fixes it.
"""

from __future__ import annotations

import ast
import collections
import functools
import re
from collections.abc import Iterator
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
MODEL = REPO / "mstar" / "model"


def _sources(base: Path) -> Iterator[Path]:
    """Serving code under ``base``: tests and test helpers excluded."""
    for path in sorted(base.rglob("*.py")):
        rel = path.relative_to(REPO).as_posix()
        if "/tests/" in rel or path.name.startswith("test_") or path.name == "conftest.py":
            continue
        yield path


@functools.cache
def _tree(path: Path) -> ast.AST:
    return ast.parse(path.read_text())


def _rel(path: Path) -> str:
    return path.relative_to(REPO).as_posix()


def _dotted(node: ast.AST) -> str | None:
    """``torch.cuda.graph`` for the attribute chain ``torch.cuda.graph``, else None."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _check(found: dict[str, int], known: dict[str, int], what: str, fix: str) -> None:
    new = {f: n for f, n in found.items() if n > known.get(f, 0)}
    fixed = {f: (known[f], found.get(f, 0)) for f in known if found.get(f, 0) < known[f]}
    msgs = []
    if new:
        lines = "\n".join(f"  {f}: {n} (allowed {known.get(f, 0)})" for f, n in sorted(new.items()))
        msgs.append(f"{what}:\n{lines}\n{fix}")
    if fixed:
        lines = "\n".join(f"  {f}: {was} -> {now}" for f, (was, now) in sorted(fixed.items()))
        msgs.append(f"fewer {what} than KNOWN allows; lower the entries:\n{lines}")
    assert not msgs, "\n\n".join(msgs)


# --- Invariant 1: models declare, the engine executes ------------------------

_CAPTURE_ATTRS = {"CUDAGraph", "XPUGraph", "graph_pool_handle", "make_graphed_callables"}
_CAPTURE_DOTTED = {"torch.cuda.graph", "torch.xpu.graph"}
_CAPTURE_IMPORTS = {"capture_into_graph", "CUDAGraph", "XPUGraph", "make_graphed_callables"}

# Chatterbox's S3Gen captures per-shape graphs through the engine's capture
# helper rather than declaring an AcceleratorGraphConfig.
KNOWN_MODEL_CAPTURE = {"mstar/model/chatterbox/components/s3gen_graphs.py": 2}


def _count_capture(tree: ast.AST) -> int:
    n = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if node.attr in _CAPTURE_ATTRS or _dotted(node) in _CAPTURE_DOTTED:
                n += 1
        elif isinstance(node, ast.ImportFrom):
            n += sum(alias.name in _CAPTURE_IMPORTS for alias in node.names)
    return n


def test_model_code_does_not_capture_accelerator_graphs():
    found = {}
    for path in _sources(MODEL):
        n = _count_capture(_tree(path))
        if n:
            found[_rel(path)] = n
    _check(found, KNOWN_MODEL_CAPTURE, "raw accelerator graph capture under mstar/model/",
           "Declare an AcceleratorGraphConfig (mstar/engine/accelerator_graph_config.py); the engine captures it.")


_DEVICE_NS = {"torch", "torch.cuda", "torch.xpu", "torch.accelerator"}
_STREAM_CTORS = {"Stream", "Event"}
_STREAM_FUNCS = {"synchronize", "stream", "set_stream", "current_stream"}
_STREAM_METHODS = {"synchronize", "wait_stream", "record_stream", "wait_event"}

KNOWN_MODEL_STREAMS = {
    "mstar/model/chatterbox/components/s3gen_graphs.py": 3,
    "mstar/model/kokoro/submodules.py": 2,
}


def _count_streams(tree: ast.AST) -> int:
    n = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        base = _dotted(node.value)
        if base in _DEVICE_NS and node.attr in _STREAM_CTORS | _STREAM_FUNCS:
            n += 1
        elif base not in _DEVICE_NS and node.attr in _STREAM_METHODS:
            n += 1
    return n


def test_model_code_does_not_manage_streams_or_synchronize():
    found = {}
    for path in _sources(MODEL):
        n = _count_streams(_tree(path))
        if n:
            found[_rel(path)] = n
    _check(found, KNOWN_MODEL_STREAMS, "stream, event or synchronize calls under mstar/model/",
           "Streams and synchronization belong to the worker and engine.")


_RESOURCE_INTERNALS = {"PageArena", "PageAllocator", "CacheStream", "CPUPagePool", "WorkspacePool"}


def test_model_code_does_not_touch_resource_internals():
    found = {}
    for path in _sources(MODEL):
        n = 0
        for node in ast.walk(_tree(path)):
            if isinstance(node, ast.Name):
                n += node.id in _RESOURCE_INTERNALS
            elif isinstance(node, ast.Attribute):
                n += node.attr in _RESOURCE_INTERNALS
            elif isinstance(node, ast.ImportFrom):
                n += sum(alias.name in _RESOURCE_INTERNALS for alias in node.names)
        if n:
            found[_rel(path)] = n
    _check(found, {},"resource storage used directly under mstar/model/",
           "Declare state in Model.declare_state() and each step's effect in NodeSubmodule.declare_step().")


# --- Invariants 3 and 7: no host syncs in a forward ---------------------------

_HOST_SYNCS = {"item", "tolist", "numpy", "cpu"}
KNOWN_FORWARD_SYNCS = {
    "mstar/model/cosmos3/submodules.py": 1,
    "mstar/model/kokoro/components/synthesizer.py": 1,
    "mstar/model/vjepa2/submodules.py": 3,
}


def test_forwards_under_mstar_model_do_not_sync_the_host():
    found = {}
    for path in _sources(MODEL):
        n = 0
        for fn in ast.walk(_tree(path)):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and fn.name in ("forward", "forward_batched"):
                n += sum(
                    isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr in _HOST_SYNCS
                    for c in ast.walk(fn)
                )
        if n:
            found[_rel(path)] = n
    _check(found, KNOWN_FORWARD_SYNCS, "host syncs (.item/.tolist/.numpy/.cpu) inside forward/forward_batched",
           "Host values travel in step_metadata; stopping decisions go in check_stop, which gets CPU tensors.")


# --- Invariant 8: vendor checks go through mstar.platforms --------------------


def test_vendor_checks_go_through_current_platform():
    found = collections.Counter()
    for path in _sources(REPO / "mstar"):
        if _rel(path).startswith("mstar/platforms/"):
            continue
        for node in ast.walk(_tree(path)):
            if isinstance(node, ast.Attribute) and _dotted(node) == "torch.version.hip":
                found[_rel(path)] += 1
    _check(dict(found), {}, "torch.version.hip outside mstar/platforms/",
           "Ask mstar.platforms.current_platform (is_rocm(), arch(), has_cuda_capability()).")


# --- Invariant 11: subgroup creation is a collective --------------------------


def test_gloo_subgroups_synchronize_locally():
    found = collections.Counter()
    for path in _sources(REPO / "mstar"):
        for node in ast.walk(_tree(path)):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "new_group"):
                continue
            kw = {k.arg: k.value for k in node.keywords if k.arg}
            backend = kw.get("backend")
            if not (isinstance(backend, ast.Constant) and backend.value == "gloo"):
                continue
            local = kw.get("use_local_synchronization")
            if not (isinstance(local, ast.Constant) and local.value is True):
                found[_rel(path)] += 1
    _check(dict(found), {}, "gloo new_group() calls without use_local_synchronization=True",
           "With a device-bound NCCL default group, ranks outside `ranks` hang in ncclCommSplit.")


# --- Invariant 9: MSTAR_* knobs are documented --------------------------------

_ENV = re.compile(r"^MSTAR_[A-Z0-9_]*[A-Z0-9]$")
# Read on main before this check landed, and documented in neither page.
KNOWN_UNDOCUMENTED = {
    "MSTAR_DEPLOYMENT_TOKEN_MINTED", "MSTAR_DRAIN_TTL_S", "MSTAR_FLEX_BACKEND", "MSTAR_KOKORO_STEP_LOG",
    "MSTAR_NUM_SLOTS", "MSTAR_PY_SWITCH_INTERVAL_SEC", "MSTAR_QWEN35_PREFILL_TOKEN_BUCKETS", "MSTAR_SERVER_HOST",
    "MSTAR_TOKENIZE_CHUNK_CHARS", "MSTAR_TOKENIZE_MAX_CHUNKS", "MSTAR_VIT_ACCELERATOR_GRAPH_TOKEN_BUCKETS",
}


def _env_names_in_code() -> set[str]:
    names = set()
    for path in _sources(REPO / "mstar"):
        for node in ast.walk(_tree(path)):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and _ENV.match(node.value):
                names.add(node.value)
    return names


@pytest.mark.parametrize("page", ["docs/environment_variables.rst", "docs/mintlify/environment_variables.mdx"])
def test_mstar_env_vars_are_documented(page):
    documented = set(re.findall(r"MSTAR_[A-Z0-9_]+", (REPO / page).read_text()))
    in_code = _env_names_in_code()
    missing = sorted(in_code - documented - KNOWN_UNDOCUMENTED)
    assert not missing, (
        f"MSTAR_* names in mstar/ with no entry in {page}: {missing}. "
        "Add a row with the default, the meaning and the function that reads it, in the .rst and the .mdx."
    )
    stale = sorted(name for name in KNOWN_UNDOCUMENTED if name in documented or name not in in_code)
    if page.endswith(".rst"):
        assert not stale, f"documented or no longer read; remove from KNOWN_UNDOCUMENTED: {stale}"


# --- Invariants 2 and 15: migration lists only shrink -------------------------


def _literal(path: str, name: str):
    for node in ast.walk(_tree(REPO / path)):
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        if any(isinstance(t, ast.Name) and t.id == name for t in targets) and node.value is not None:
            if isinstance(node.value, ast.Call) and not node.value.args:  # set()
                return set()
            return set(ast.literal_eval(node.value))
    raise AssertionError(f"{name} not found in {path}")


# The packages not yet on the state contract when this check landed.
UNPORTED_CEILING = {
    "mstar/model/cosmos3", "mstar/model/cosyvoice3", "mstar/model/glm52", "mstar/model/glm5_next",
    "mstar/model/lingbot_world", "mstar/model/minicpm_o", "mstar/model/waypoint",
}


def test_unported_state_contract_list_only_shrinks():
    unported = _literal("test/modular/test_state_lint.py", "UNPORTED")
    added = sorted(unported - UNPORTED_CEILING)
    assert not added, f"UNPORTED gained {added}: a new model package declares its state (Model.declare_state)."


def test_python_only_http_surfaces_list_stays_empty():
    not_ported = _literal("test/rust/test_rust_openai_adapters.py", "NOT_PORTED")
    assert not not_ported, f"NOT_PORTED gained {sorted(not_ported)}: a new HTTP surface lands in rust/server/ too."
