"""AMD's AITER (the ``amd-aiter`` distribution, imported as ``aiter``): which
release its kernels are, and whether the packages a feature needs are there.

A feature that relies on how one AITER release behaves gates on
`imported_aiter_release`, the release of the package Python imports, checked
against the installed distribution rather than read from its metadata: a
source tree ahead on the path shadows the installed wheel, whose metadata then
names a release whose kernels never run. Each feature keeps the release it was
checked against.
"""

from __future__ import annotations

import functools
import importlib
import importlib.metadata
import importlib.util
from pathlib import Path
from typing import TYPE_CHECKING

from mstar.kernels.registry import on_reset
from mstar.platforms import current_platform

if TYPE_CHECKING:
    from packaging.version import Version

_DIST = "amd-aiter"


@functools.cache
def unavailable_reason(module: str, symbols: tuple[str, ...] = ()) -> str | None:
    """Why ``module`` (and each of ``symbols`` on it) cannot be used in this
    process, or None when it is ready.

    Returns immediately off ROCm without importing anything; on ROCm imports
    ``module`` so broken wheels or missing shared libraries fail with the
    underlying error (unlike ``importlib.util.find_spec``). Cached per
    ``(module, symbols)`` and cleared on ``mstar.kernels.registry.reset_lookups()``.
    """
    if not current_platform.is_rocm():
        return f"AITER requires ROCm, not {current_platform!r}"
    try:
        mod = importlib.import_module(module)
        for symbol in symbols:
            if not hasattr(mod, symbol):
                return f"AttributeError: module {module!r} has no attribute {symbol!r}"
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    return None


on_reset(unavailable_reason.cache_clear)


class UnknownAiterReleaseError(Exception):
    """Which release the aiter Python imports is can't be told; the message says why."""


def imported_aiter_release() -> Version:
    """The release of the aiter package Python imports: what its
    ``aiter/_version.py`` records (setuptools-scm writes it into every
    release's wheel, from 0.1.19 on, and into a built source tree). Its local
    part (``+rocm7.2...``) is kept; `Version.public` drops it.

    Raises `UnknownAiterReleaseError` where that can't be trusted: the package
    is not the installed amd-aiter's own copy (a source tree ahead on the path,
    whatever release it records), or it records no release, or another one
    than the installed amd-aiter's.
    """
    from packaging.version import InvalidVersion, Version

    dist = _installed_dist()
    if dist is not None and (tree := _shadowing_tree(dist)) is not None:
        raise UnknownAiterReleaseError(
            f"the aiter Python imports ({tree}) is not the installed {_DIST}'s copy, so its kernels may be "
            "another release's"
        )
    recorded = _recorded_version()
    try:
        release = Version(recorded) if recorded is not None else None
    except InvalidVersion:
        release = None
    if dist is not None and (release is None or release.public != Version(dist.version).public):
        # the wheel's _version.py spells its local part apart from its metadata (manylinux_2_28 against
        # manylinux.2.28), so only the public releases are compared
        raise UnknownAiterReleaseError(
            f"the aiter Python imports records {recorded or 'no release'}, not the installed {_DIST}'s "
            f"{dist.version}, so its kernels may be another release's"
        )
    if release is None:
        raise UnknownAiterReleaseError(
            f"the aiter Python imports records {repr(recorded) if recorded else 'no release'}, and no {_DIST} "
            "is installed to name one"
        )
    return release


def require_aiter(purpose: str) -> None:
    """Raise an ImportError naming ``purpose`` where the aiter package is not
    installed or fails to import."""
    if not _installed("aiter"):
        raise ImportError(f"{purpose} needs AMD's aiter package ({_DIST}), which is not installed")
    try:
        _import("aiter")
    except Exception as exc:
        raise ImportError(f"{purpose} needs AMD's aiter package ({_DIST}), which failed to import: {exc}") from exc


def require_flydsl(purpose: str) -> None:
    """Raise an ImportError naming ``purpose`` where FlyDSL (the ``flydsl``
    package) is not installed or fails to import. When missing, the error names
    the flydsl release the installed amd-aiter requires, from its metadata."""
    if not _installed("flydsl"):
        from packaging.requirements import Requirement

        dist = _installed_dist()
        pins = [
            req for req in map(Requirement, (dist.requires or []) if dist is not None else [])
            if req.name.lower() == "flydsl"
        ]
        raise ImportError(
            f"{purpose} needs FlyDSL (the flydsl package), which is not installed. Install "
            + (f"the release {_DIST} {dist.version} requires: flydsl{pins[0].specifier}" if pins
               else "the flydsl release your AITER build requires")
        )
    try:
        _import("flydsl")
    except Exception as exc:
        raise ImportError(
            f"{purpose} needs FlyDSL (the flydsl package), which failed to import: {exc}"
        ) from exc


def _installed(name: str) -> bool:
    """Whether a top-level package has an import spec, without importing it."""
    return importlib.util.find_spec(name) is not None


def _import(name: str) -> None:
    """Import ``name`` so broken extensions or transitive dependencies fail at build time."""
    importlib.import_module(name)


def _installed_dist() -> importlib.metadata.Distribution | None:
    try:
        return importlib.metadata.distribution(_DIST)
    except importlib.metadata.PackageNotFoundError:
        return None


def _recorded_version() -> str | None:
    """The version the aiter package Python imports records (``aiter/_version.py``), None where it records none."""
    try:
        from aiter._version import __version__
    except ImportError:
        return None
    return __version__


def _shadowing_tree(dist: importlib.metadata.Distribution) -> str | None:
    """Where the aiter Python imports lives, where that is not ``dist``'s own
    copy: a source tree ahead on the path, whatever release its
    ``aiter/_version.py`` (written when the tree was last built) records. None
    where it is that copy, or where the distribution lists no files of the
    package (an editable install, which points at its tree)."""
    init = next((f for f in dist.files or () if f.as_posix() == "aiter/__init__.py"), None)
    if init is None:
        return None
    spec = importlib.util.find_spec("aiter")
    if spec is None or spec.origin is None:
        return None
    imported = Path(spec.origin).resolve()
    return None if imported == Path(dist.locate_file(init)).resolve() else str(imported)
