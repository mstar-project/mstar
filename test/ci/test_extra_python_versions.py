"""Every extra resolves with this release on each Python the classifiers list. A
requirement that can't install on some of them carries a marker that leaves it out
there. Without the marker pip doesn't fail: it backtracks to an older mstar-ai whose
extra it can satisfy (0.2.1, for [all] and [kokoro] on 3.13 and 3.14)."""

import re
import tomllib
import unittest
from pathlib import Path

try:
    from packaging.requirements import Requirement
except ImportError:
    try:  # the build job installs only ruff, and pip vendors packaging
        from pip._vendor.packaging.requirements import Requirement
    except ImportError as exc:
        raise unittest.SkipTest("needs packaging, or pip, which vendors it") from exc

REPO_ROOT = Path(__file__).resolve().parents[2]
# the newest Python each of these packages installs on, and why
NEWEST_PYTHON = {
    "misaki": ((3, 12), "every misaki release (0.8.3 to 0.9.4) declares Requires-Python <3.13"),
    "tensordict": ((3, 13), "tensordict 0.10.0, which world_engine pins, has wheels up to cp313 and no sdist"),
}


def project():
    return tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]


def supported_pythons(proj):
    """The CPython minors the classifiers list, as (3, minor)."""
    found = (re.fullmatch(r"Programming Language :: Python :: 3\.(\d+)", c) for c in proj["classifiers"])
    return [(3, int(m.group(1))) for m in found if m]


def installs_on(requirement, python):
    version = f"{python[0]}.{python[1]}"
    env = {"python_version": version, "python_full_version": f"{version}.0"}
    return requirement.marker is None or requirement.marker.evaluate(env)


def capped(raws, python):
    """The NEWEST_PYTHON packages among ``raws`` that install on ``python``."""
    reqs = (Requirement(raw) for raw in raws)
    return {r.name for r in reqs if r.name in NEWEST_PYTHON and installs_on(r, python)}


class ExtraPythonVersionsTests(unittest.TestCase):
    def test_the_classifiers_list_3_12_to_3_14(self):
        self.assertEqual(supported_pythons(project()), [(3, 12), (3, 13), (3, 14)])

    def test_each_capped_package_is_left_out_exactly_above_its_newest_python(self):
        proj = project()
        groups = {"dependencies": proj["dependencies"], **proj["optional-dependencies"]}
        for group, raws in groups.items():
            for raw in raws:
                req = Requirement(raw)
                if req.name not in NEWEST_PYTHON:
                    continue
                newest, why = NEWEST_PYTHON[req.name]
                for python in supported_pythons(proj):
                    with self.subTest(group=group, requirement=raw, python=python):
                        self.assertEqual(installs_on(req, python), python <= newest, why)

    def test_kokoro_waypoint_and_all_per_python(self):
        extras = project()["optional-dependencies"]
        expected = {
            (3, 12): {"kokoro": {"misaki"}, "waypoint": {"tensordict"}, "all": {"misaki", "tensordict"}},
            (3, 13): {"kokoro": set(), "waypoint": {"tensordict"}, "all": {"tensordict"}},
            (3, 14): {"kokoro": set(), "waypoint": set(), "all": set()},
        }
        for python, per_extra in expected.items():
            for extra, packages in per_extra.items():
                with self.subTest(extra=extra, python=python):
                    self.assertEqual(capped(extras[extra], python), packages)


if __name__ == "__main__":
    unittest.main()
