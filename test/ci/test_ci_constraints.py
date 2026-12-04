"""CI installs the versions in scripts/ci/constraints.txt (UV_CONSTRAINT, PIP_CONSTRAINT in ci.yml)."""

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CI_YML = REPO_ROOT / ".github" / "workflows" / "ci.yml"
CI_DIR = REPO_ROOT / "scripts" / "ci"
# installs with --no-deps outside the resolve: its metadata pins transformers 4
UNCONSTRAINED = {"qwen-tts"}
# install options whose value is the next word
TAKES_VALUE = {"-e", "-r", "-c", "--index-url", "--extra-index-url", "--torch-backend"}


def _name(requirement):
    return re.split(r"[=<>!~\[; ]", requirement, maxsplit=1)[0].lower().replace("_", "-")


def constraints():
    """Each constrained package's exact version."""
    pins = {}
    for line in (CI_DIR / "constraints.txt").read_text().splitlines():
        if line and not line.startswith((" ", "#")):
            name, version = line.split("==")
            pins[name.lower()] = version
    return pins


def installed_requirements():
    """Every requirement an install command in ci.yml names, continuation lines joined."""
    lines = [line for line in CI_YML.read_text().splitlines() if not line.strip().startswith("#")]
    requirements = []
    for command in "\n".join(lines).replace("\\\n", " ").splitlines():
        words = command.split()
        if "install" not in words or "pip" not in words:
            continue
        skip = False
        for word in words[words.index("install") + 1:]:
            if skip or word.startswith("-"):
                skip = word in TAKES_VALUE
                continue
            word = word.strip("\"'")
            if "/" not in word and word != ".":  # a path: the built wheel, the repo
                requirements.append(word)
    return requirements


class CiConstraintTests(unittest.TestCase):
    def test_every_package_ci_yml_installs_is_constrained_at_its_pin(self):
        pins = constraints()
        requirements = [r for r in installed_requirements() if _name(r) not in UNCONSTRAINED]
        self.assertIn("torch==2.10.0", requirements)
        for requirement in requirements:
            with self.subTest(requirement):
                self.assertTrue(_name(requirement) in pins, f"{requirement} isn't in constraints.txt")
                if "==" in requirement:
                    self.assertEqual(pins[_name(requirement)].split("+")[0], requirement.split("==")[1])

    def test_torch_is_the_cpu_build(self):
        pins = constraints()
        for name in ("torch", "torchvision", "torchaudio"):
            self.assertTrue(pins[name].endswith("+cpu"), f"{name}=={pins[name]}")

    def test_every_package_requirements_in_names_is_constrained(self):
        pins = constraints()
        for line in (CI_DIR / "requirements.in").read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                with self.subTest(line):
                    self.assertTrue(_name(line) in pins, f"{line} isn't in constraints.txt")


if __name__ == "__main__":
    unittest.main()
