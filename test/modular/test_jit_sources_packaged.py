"""The wheel ships every C, C++ and CUDA source M* builds at run time: each one under ``mstar/`` matches a
``[tool.setuptools.package-data]`` glob, which are kept by hand per directory, so a new header beside a kernel can't
miss the wheel without this failing."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_SOURCES = ("*.c", "*.cc", "*.cpp", "*.cu", "*.cuh", "*.h", "*.hpp")


def test_every_jit_source_is_package_data():
    sources = {path for pattern in _SOURCES for path in (ROOT / "mstar").rglob(pattern)}
    assert sources
    with (ROOT / "pyproject.toml").open("rb") as file:
        package_data = tomllib.load(file)["tool"]["setuptools"]["package-data"]
    # what setuptools copies: each package's globs, from its directory
    packaged = {path for package, globs in package_data.items() for pattern in globs
                for path in (ROOT / package.replace(".", "/")).glob(pattern)}
    assert sorted(str(path.relative_to(ROOT)) for path in sources - packaged) == []
