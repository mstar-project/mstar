"""CI's versions live in scripts/ci/constraints.txt only: ci.yml and the local runner's
install.sh install through it and name packages without versions, so a version changes
in one line and the two runners can't drift apart."""

import re
import unittest
from pathlib import Path

import yaml
from packaging.requirements import Requirement

REPO_ROOT = Path(__file__).resolve().parents[2]
CONSTRAINTS = REPO_ROOT / "scripts" / "ci" / "constraints.txt"
CI_YML = REPO_ROOT / ".github" / "workflows" / "ci.yml"
INSTALL_SH = REPO_ROOT / "scripts" / "ci" / "install.sh"
VERSIONED = re.compile(r"[\w.\-\]\"'](==|>=|<=|~=|!=|<|>)\s*\d")


def install_lines(path):
    """Each pip or uv install command in ``path``, continuation lines joined, comments dropped."""
    text = path.read_text().replace("\\\n", " ")
    lines = (line.split(" #")[0].strip() for line in text.splitlines())
    return [line for line in lines if "pip install" in line and not line.startswith("#")]


class CiConstraintsTests(unittest.TestCase):
    def test_every_constraint_names_a_version(self):
        lines = [line.split("#")[0].strip() for line in CONSTRAINTS.read_text().splitlines()]
        requirements = [Requirement(line) for line in lines if line]
        self.assertTrue(requirements)
        for requirement in requirements:
            self.assertTrue(requirement.specifier, f"{requirement.name} has no version")
        names = [r.name for r in requirements]
        self.assertEqual(len(names), len(set(names)), names)

    def test_both_runners_install_through_the_constraints(self):
        env = yaml.safe_load(CI_YML.read_text())["env"]
        for variable in ("PIP_CONSTRAINT", "UV_CONSTRAINT"):
            self.assertEqual(env[variable], "${{ github.workspace }}/scripts/ci/constraints.txt")
        self.assertIn('export PIP_CONSTRAINT="$repo_root/scripts/ci/constraints.txt"',
                      INSTALL_SH.read_text())

    def test_install_lines_name_no_versions(self):
        for path in (CI_YML, INSTALL_SH):
            lines = install_lines(path)
            self.assertTrue(lines, path.name)
            for line in lines:
                self.assertIsNone(VERSIONED.search(line), f"{path.name}: {line}")


if __name__ == "__main__":
    unittest.main()
