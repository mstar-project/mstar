"""Which AITER release the kernels are, and whether the packages a feature needs are there (`mstar.utils.aiter`).

Every gate on an AITER release (such as the captured chunked GDN prefill's) reads
it through `imported_aiter_release`, so each one gets its provenance check; a guard keeps any other module from
reading amd-aiter's metadata or aiter/_version.py on its own.
"""

from __future__ import annotations

import ast
import importlib.metadata
import importlib.util
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from mstar.utils import aiter as aiter_utils
from mstar.utils.aiter import UnknownAiterReleaseError, imported_aiter_release, require_aiter, require_flydsl

REPO = Path(__file__).resolve().parents[2]

# the release wheel: its distribution's version, and the one its aiter/_version.py records (setuptools-scm's
# spelling of the same local part)
WHEEL_VERSION = "0.1.25+rocm7.2.manylinux.2.28"
WHEEL_RECORDS = "0.1.25+rocm7.2.manylinux_2_28"
TREE = "/src/aiter/aiter/__init__.py"


def wheel(version=WHEEL_VERSION, requires=("packaging", "flydsl==0.3.4.1")):
    """An installed amd-aiter, as `importlib.metadata` describes it."""
    return SimpleNamespace(version=version, requires=list(requires), files=None)


@pytest.fixture
def installed(monkeypatch):
    """Set the installed amd-aiter (None for none), the release the aiter Python imports records, and the tree
    that shadows the distribution's copy (None where it is that copy)."""

    def use(dist, recorded, shadow=None):
        monkeypatch.setattr(aiter_utils, "_installed_dist", lambda: dist)
        monkeypatch.setattr(aiter_utils, "_recorded_version", lambda: recorded)
        monkeypatch.setattr(aiter_utils, "_shadowing_tree", lambda dist: shadow)

    return use


@pytest.mark.parametrize(("dist", "recorded", "public"), [
    (wheel(), WHEEL_RECORDS, "0.1.25"),
    (None, "0.1.26.dev3+g1a2b3c4", "0.1.26.dev3"),
    (wheel("0.1.26.dev3+g1a2b3c4"), "0.1.26.dev3+g1a2b3c4", "0.1.26.dev3"),
], ids=["wheel", "tree-without-distribution", "editable"])
def test_the_release_is_the_one_the_imported_package_records(installed, dist, recorded, public):
    """The wheel's two spellings of its local part are one release; a built source tree with no distribution, or
    an editable install, has only its own record to go by."""
    installed(dist, recorded)
    assert imported_aiter_release().public == public


@pytest.mark.parametrize(("dist", "recorded", "shadow", "says"), [
    (wheel(), WHEEL_RECORDS, TREE, f"the aiter Python imports ({TREE}) is not the installed amd-aiter's copy"),
    (wheel(), "0.1.26.dev3+g1a2b3c4", None,
     f"the aiter Python imports records 0.1.26.dev3+g1a2b3c4, not the installed amd-aiter's {WHEEL_VERSION}"),
    (wheel(), None, None,
     f"the aiter Python imports records no release, not the installed amd-aiter's {WHEEL_VERSION}"),
    (None, None, None, "the aiter Python imports records no release, and no amd-aiter is installed to name one"),
    (None, "garbage", None, "the aiter Python imports records 'garbage', and no amd-aiter is installed to name one"),
], ids=["stale-tree", "another", "unrecorded", "nothing", "unparsable"])
def test_an_aiter_whose_release_cannot_be_trusted_says_why(installed, dist, recorded, shadow, says):
    """A tree ahead on the path runs its own kernels whatever its aiter/_version.py says, which is rewritten only
    when the tree is built, so it is refused even where it records the wheel's release. Otherwise the record must
    name a release, the installed distribution's where there is one."""
    installed(dist, recorded, shadow)
    with pytest.raises(UnknownAiterReleaseError, match=re.escape(says)):
        imported_aiter_release()


def test_an_aiter_ahead_of_the_installed_wheel_is_found_whatever_release_it_records(monkeypatch, tmp_path):
    """The wheel's own copy is the one its RECORD lists; an aiter imported from anywhere else is a tree ahead on the
    path. An editable install lists none of the package's files, so it can't be told from its own tree."""
    site, tree = tmp_path / "site-packages", tmp_path / "src"
    for root in (site, tree):
        (root / "aiter").mkdir(parents=True)
        (root / "aiter" / "__init__.py").touch()

    class Wheel:
        files = [importlib.metadata.PackagePath(f"aiter/{name}") for name in ("__init__.py", "_version.py")]

        def locate_file(self, path):
            return site / path

    imported = SimpleNamespace(origin=str(site / "aiter" / "__init__.py"))
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: imported)
    assert aiter_utils._shadowing_tree(Wheel()) is None
    imported.origin = str(tree / "aiter" / "__init__.py")
    assert aiter_utils._shadowing_tree(Wheel()) == str((tree / "aiter" / "__init__.py").resolve())
    Wheel.files = [importlib.metadata.PackagePath("__editable__.amd_aiter-0.1.25.pth")]
    assert aiter_utils._shadowing_tree(Wheel()) is None


def test_a_missing_package_is_named_with_the_release_to_install(monkeypatch):
    """The FlyDSL error names the flydsl release the installed amd-aiter requires, from its metadata, and a generic
    hint where no distribution lists one (a source tree)."""
    monkeypatch.setattr(aiter_utils, "_installed", lambda name: name != "flydsl")
    monkeypatch.setattr(aiter_utils, "_import", lambda name: None)
    pinned = wheel("0.1.30", ("flydsl==0.4.0; sys_platform != 'win32'",))
    monkeypatch.setattr(aiter_utils, "_installed_dist", lambda: pinned)
    require_aiter("the X backend")
    with pytest.raises(ImportError, match=re.escape(
        "the X backend needs FlyDSL (the flydsl package), which is not installed. Install the release amd-aiter "
        "0.1.30 requires: flydsl==0.4.0"
    )):
        require_flydsl("the X backend")
    monkeypatch.setattr(aiter_utils, "_installed_dist", lambda: None)
    with pytest.raises(ImportError, match="Install the flydsl release your AITER build requires"):
        require_flydsl("the X backend")
    monkeypatch.setattr(aiter_utils, "_installed", lambda name: name != "aiter")
    require_flydsl("the X backend")
    with pytest.raises(ImportError, match=re.escape("the X backend needs AMD's aiter package (amd-aiter)")):
        require_aiter("the X backend")


def test_a_package_whose_import_fails_preserves_the_cause(monkeypatch):
    """Finding a spec alone misses a broken extension or missing shared library; probing the import fails
    immediately with the underlying cause attached."""
    monkeypatch.setattr(aiter_utils, "_installed", lambda name: True)
    cause = OSError("libflydsl.so: cannot open shared object file")

    def boom(name):
        raise cause

    monkeypatch.setattr(aiter_utils.importlib, "import_module", boom)
    with pytest.raises(ImportError, match="needs FlyDSL .* failed to import") as flydsl_exc:
        require_flydsl("the X backend")
    assert flydsl_exc.value.__cause__ is cause
    with pytest.raises(ImportError, match="needs AMD's aiter package .* failed to import") as aiter_exc:
        require_aiter("the X backend")
    assert aiter_exc.value.__cause__ is cause


def _reads_aiter_release(node: ast.AST) -> bool:
    """Whether ``node`` names amd-aiter's distribution or imports aiter/_version.py."""
    if isinstance(node, ast.Constant):
        return node.value in ("amd-aiter", "amd_aiter")
    if isinstance(node, ast.ImportFrom):
        return node.module == "aiter._version" or (
            node.module == "aiter" and any(alias.name == "_version" for alias in node.names)
        )
    if isinstance(node, ast.Import):
        return any(alias.name == "aiter._version" for alias in node.names)
    return False


def test_only_one_module_reads_which_aiter_is_installed():
    """A gate that read amd-aiter's metadata or aiter/_version.py itself would pass a tree that shadows the wheel,
    so every gate goes through `imported_aiter_release`."""
    owner = REPO / "mstar" / "utils" / "aiter.py"
    found = []
    for path in sorted((REPO / "mstar").rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        if path == owner or "aiter" not in source:
            continue
        found += [
            f"{path.relative_to(REPO)}:{node.lineno}" for node in ast.walk(ast.parse(source, str(path)))
            if _reads_aiter_release(node)
        ]
    assert not found, f"read the AITER release through mstar.utils.aiter.imported_aiter_release: {found}"
