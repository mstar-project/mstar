"""CI installs from scripts/ci/requirements/ at the versions in scripts/ci/constraints.txt.

The build job's scripts/ci/lock.sh --check recompiles the constraints to catch a file out
of date with its inputs; these checks need no network.
"""

import re
import tomllib
import unittest
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
CI_DIR = REPO_ROOT / "scripts" / "ci"
REQUIREMENTS = CI_DIR / "requirements"
LOCK_SH = (CI_DIR / "lock.sh").read_text()
# installs with --no-deps outside the resolve: its metadata pins transformers 4
UNCONSTRAINED = {"qwen-tts"}
INSTALLERS = (["pip", "install"], ["python", "-m", "pip", "install"], ["uv", "pip", "install"])
# install options whose value is the next word, under one name each
OPTIONS = {"-r": "-r", "--requirement": "-r", "-e": "-e", "--editable": "-e", "-c": "-c",
           "--constraint": "-c", "--index-url": "", "--extra-index-url": "", "--torch-backend": ""}


def _name(requirement):
    return re.split(r"[=<>!~\[; ]", requirement, maxsplit=1)[0].lower().replace("_", "-")


def _lines(text):
    return [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#")]


def constraints():
    """Each constrained package's exact version."""
    pins = {}
    for line in (CI_DIR / "constraints.txt").read_text().splitlines():
        if line and not line.startswith((" ", "#")):
            name, version = line.split("==")
            pins[name.lower()] = version
    return pins


def steps(workflow="ci.yml"):
    for job in yaml.safe_load((WORKFLOWS / workflow).read_text())["jobs"].values():
        yield from job.get("steps", [])


def installs():
    """Each install command ci.yml runs: {"-r": files, "-e": targets, "names": requirements}."""
    for step in steps():
        script = step.get("run", "").replace("\\\n", " ")
        for line in _lines(script):
            words = line.split()
            installer = next((i for i in INSTALLERS if words[:len(i)] == i), None)
            if not installer:
                continue
            found, option = {"-r": [], "-e": [], "names": []}, None
            for word in (w.strip("\"'") for w in words[len(installer):]):
                if option is not None:
                    found.setdefault(option, []).append(word)
                    option = None
                elif word in OPTIONS:
                    option = OPTIONS[word]
                elif not word.startswith("-") and "/" not in word and word != ".":  # a path: the wheel
                    found["names"].append(word)
            yield found


class CiConstraintTests(unittest.TestCase):
    def test_every_package_an_install_names_is_in_the_lock(self):
        pins = constraints()
        for found in installs():
            for requirement in found["names"]:
                if _name(requirement) not in UNCONSTRAINED:
                    with self.subTest(requirement):
                        self.assertTrue(_name(requirement) in pins, f"{requirement} isn't in constraints.txt")

    def test_every_extra_an_install_takes_is_locked(self):
        locked = set(re.findall(r"--extra (\S+)", LOCK_SH))
        for found in installs():
            for target in found["-e"]:
                extras = re.findall(r"\[(.*)\]", target)
                for extra in extras[0].split(",") if extras else []:
                    with self.subTest(extra):
                        self.assertIn(extra, locked, f"lock.sh doesn't compile the {extra} extra")

    def test_every_requirement_file_entry_is_in_the_lock(self):
        pins = constraints()
        for path in REQUIREMENTS.glob("*.in"):
            for line in _lines(path.read_text()):
                if not line.startswith("-r "):
                    with self.subTest(f"{path.name}: {line}"):
                        self.assertTrue(_name(line) in pins, f"{line} isn't in constraints.txt")

    def test_every_requirement_file_is_installed(self):
        installed = [REPO_ROOT / path for found in installs() for path in found["-r"]]
        included = [path.parent / line.split()[1]
                    for path in REQUIREMENTS.glob("*.in") for line in _lines(path.read_text())
                    if line.startswith("-r ")]
        for path in REQUIREMENTS.glob("*.in"):
            with self.subTest(path.name):
                self.assertIn(path.resolve(), {p.resolve() for p in installed + included})

    def test_the_build_requirements_are_locked(self):
        requires = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["build-system"]["requires"]
        tools = {_name(line) for line in _lines((REQUIREMENTS / "tools.in").read_text())}
        for requirement in requires:
            with self.subTest(requirement):
                self.assertIn(_name(requirement), tools, "tools.in should list pyproject's build requirements")

    def test_torch_is_the_cpu_build(self):
        pins = constraints()
        for name in ("torch", "torchvision", "torchaudio"):
            self.assertTrue(pins[name].endswith("+cpu"), f"{name}=={pins[name]}")

    def test_lock_sh_uses_the_uv_ci_installs(self):
        lock_uv = re.search(r"^UV_VERSION=(\S+)$", LOCK_SH, re.M).group(1)
        for workflow in WORKFLOWS.glob("*.yml"):
            for step in steps(workflow.name):
                if step.get("uses", "").startswith("astral-sh/setup-uv@"):
                    with self.subTest(workflow.name):
                        self.assertEqual(str(step["with"]["version"]), lock_uv)


if __name__ == "__main__":
    unittest.main()
