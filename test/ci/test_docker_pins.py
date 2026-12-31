"""Keep the two Dockerfiles' pins consistent with each other and with pyproject.toml."""

import re
import tomllib
import unittest
from pathlib import Path

from packaging.requirements import Requirement

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKER_DIR = REPO_ROOT / "mstar/integrations/dynamo/docker"
DOCKERFILES = [DOCKER_DIR / "Dockerfile", DOCKER_DIR / "Dockerfile.dynamo-base"]
PIN_ARGS = ("TORCH_INDEX", "TORCH_VERSION", "TORCHVISION_VERSION", "TORCHAUDIO_VERSION",
            "TORCHCODEC_VERSION", "FLASH_ATTN_WHEEL", "MOONCAKE_PACKAGE")
# the extras whose models decode or encode audio or video with torchcodec
MEDIA_EXTRAS = {"all", "asr", "bagel", "bagel_xpu", "chatterbox", "cosmos3", "cosyvoice3", "glm", "minicpm_o",
                "qwen3_omni", "vjepa2", "vjepa2_ac"}
# Mooncake's wheel per CUDA major; the extras name the CUDA 12 one (#480)
MOONCAKE_WHEELS = {"12": "mooncake-transfer-engine", "13": "mooncake-transfer-engine-cuda13"}


def version(text):
    return tuple(int(p) for p in re.findall(r"\d+", text))


def build_args(path):
    return dict(re.findall(r"^ARG (\w+)=(\S*)$", path.read_text(), re.MULTILINE))


def cuda_12_overrides(path):
    """The build args the header comment sets for a CUDA 12 image."""
    header = "\n".join(line for line in path.read_text().splitlines() if line.startswith("#"))
    return dict(re.findall(r"--build-arg (\w+)=(\S+)", header))


def mstar_install(path):
    """The `uv pip install ... -e ".[all...]"` RUN step, continuation lines joined."""
    text = path.read_text().replace("\\\n", " ")
    match = re.search(r'^RUN uv pip install [^\n]*-e "\.\[all[^\n]*$', text, re.MULTILINE)
    if match is None:
        raise AssertionError(f"{path.name}: no -e .[all] install step")
    return match.group(0)


def cuda_major(args):
    return re.search(r"cu(\d+?)\d$", args["TORCH_INDEX"]).group(1)


class DockerPinTests(unittest.TestCase):
    def test_both_dockerfiles_pin_the_same_torch_stack(self):
        first, second = (build_args(p) for p in DOCKERFILES)
        for name in PIN_ARGS:
            self.assertIn(name, first)
            self.assertEqual(first[name], second.get(name), name)

    def test_torch_stack_matches_the_pyproject_floor_and_itself(self):
        args = build_args(DOCKERFILES[0])
        deps = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]["dependencies"]
        floor = next(d for d in deps if d.startswith("torch>="))
        self.assertGreaterEqual(version(args["TORCH_VERSION"]), version(floor.split(">=")[1].split(",")[0]))

    def test_runtime_setuptools_meets_the_build_floor(self):
        # torch pulls setuptools from the torch index, whose copy is older than the build floor
        requires = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["build-system"]["requires"]
        build_floor = version(next(r for r in requires if r.startswith("setuptools>=")).split(">=")[1])
        for path in DOCKERFILES:
            pin = re.search(r'"setuptools>=([\d.]+)"', mstar_install(path))
            self.assertIsNotNone(pin, f"{path.name}: no setuptools floor in the .[all] install")
            self.assertGreaterEqual(version(pin.group(1)), build_floor, path.name)

    def test_torchcodec_loads_beside_this_torch(self):
        # torchcodec declares no torch requirement. 0.12 is the oldest release checked with PyTorch 2.14
        extras = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
        ranges = {name: req.specifier for name, deps in extras.items()
                  for req in map(Requirement, deps) if req.name == "torchcodec"}
        self.assertLessEqual(MEDIA_EXTRAS, ranges.keys())
        # the floor, and the images' pins, the CUDA 12 override's included
        checked = {"0.12.0", cuda_12_overrides(DOCKERFILES[0])["TORCHCODEC_VERSION"],
                   *(build_args(path)["TORCHCODEC_VERSION"] for path in DOCKERFILES)}
        for name, accepted in ranges.items():
            self.assertNotIn("0.11.0", accepted, name)
            self.assertEqual({v for v in checked if v not in accepted}, set(), name)

    def test_no_requirement_names_triton(self):
        # CUDA torch pins the Triton it was built with; a bare "triton" beside it let uv's
        # --torch-backend=auto pick the newest Triton and a CPU torch for [glm], [pi05] and [all]
        project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]
        for group, reqs in ({"dependencies": project["dependencies"]} | project["optional-dependencies"]).items():
            self.assertFalse([r for r in reqs if re.match(r"triton\b", r, re.I)], group)

    def test_every_pillow_requirement_has_the_same_floor(self):
        extras = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
        pins = {name: d for name, deps in extras.items() for d in deps if re.match(r"pillow\b", d, re.I)}
        # GLM-5.3-Flash decodes uploaded images: keep Pillow in [glm] alongside the other image extras
        self.assertIn("glm", pins)
        floors = set(pins.values())
        self.assertEqual(len(floors), 1, pins)
        self.assertEqual(Requirement(floors.pop()).specifier, Requirement("Pillow>=13.0.0").specifier)

    def test_glm_extra_declares_its_core_dependencies(self):
        extras = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
        glm = {Requirement(raw).name.lower() for raw in extras["glm"]}
        self.assertLessEqual(
            {"flashinfer-python", "huggingface-hub", "pillow", "safetensors", "transformers"},
            glm,
        )

    def test_every_flashinfer_requirement_pins_a_direct_plan_version(self):
        # captured attention wrappers call FlashInfer's planner directly only on the versions that
        # call was checked against; an extra resolving another version plans each step with plan()
        source = (REPO_ROOT / "mstar/engine/resources/attn/wrappers.py").read_text()
        checked = re.search(r"^DIRECT_PLAN_FLASHINFER_VERSIONS = frozenset\(\{(.*)\}\)$", source, re.MULTILINE)
        allowed = {f"flashinfer-python=={v}" for v in re.findall(r'"([^"]+)"', checked.group(1))}
        extras = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
        pins = {name: d for name, deps in extras.items() for d in deps if re.match(r"flashinfer-python\b", d)}
        self.assertTrue(pins)
        self.assertEqual({name: d for name, d in pins.items() if d not in allowed}, {})

    def test_alias_packages_share_the_setuptools_build_floor(self):
        def floor(path):
            requires = tomllib.loads(path.read_text())["build-system"]["requires"]
            return version(next(r for r in requires if r.startswith("setuptools>=")).split(">=")[1])

        root = floor(REPO_ROOT / "pyproject.toml")
        aliases = sorted((REPO_ROOT / "packaging/aliases").glob("*/pyproject.toml"))
        self.assertTrue(aliases)
        for path in aliases:
            self.assertEqual(floor(path), root, path.parent.name)

    def test_mooncake_wheel_matches_the_cuda_major(self):
        for path in DOCKERFILES:
            args = build_args(path)
            self.assertEqual(args["MOONCAKE_PACKAGE"], MOONCAKE_WHEELS[cuda_major(args)], path.name)
            text = path.read_text().replace("\\\n", " ")
            install = text.index(mstar_install(path))
            swap = re.search(r'^RUN if \[ "\$\{MOONCAKE_PACKAGE\}" != mooncake-transfer-engine \][^\n]*$',
                             text, re.MULTILINE)
            self.assertIsNotNone(swap, f"{path.name}: no Mooncake swap step")
            self.assertGreater(swap.start(), install, f"{path.name}: the swap must follow the .[all] install")
            step = swap.group(0)
            self.assertIn("uv pip uninstall --python /opt/mstar/venv/bin/python mooncake-transfer-engine", step)
            # same version as the extras resolved, without letting the resolver near the torch pins
            self.assertIn('--no-deps "${MOONCAKE_PACKAGE}==${v}"', step)
            # a re-run after another .[all] install must rewrite the shared mooncake/ files
            self.assertIn('--reinstall --no-deps "${MOONCAKE_PACKAGE}', step)
            self.assertIn("m.version('mooncake-transfer-engine')", step)

    def test_the_cuda_base_image_gets_mooncakes_system_libraries(self):
        # Mooncake's engine links libibverbs, libmlx5 and libcurl; the CUDA -devel base has none
        # of them (the Dynamo runtime base ships them)
        text = DOCKERFILES[0].read_text().replace("\\\n", " ")
        apt = re.search(r"^RUN apt-get update && apt-get install [^\n]*$", text, re.MULTILINE).group(0)
        for package in ("libibverbs1", "ibverbs-providers", "libcurl4"):
            self.assertIn(package, apt.split())

    def test_the_cuda_12_override_names_every_cuda_dependent_arg(self):
        overrides = cuda_12_overrides(DOCKERFILES[0])
        self.assertTrue(overrides["TORCH_INDEX"].endswith("/cu126"))  # torch 2.14's only CUDA 12 build
        self.assertEqual(overrides["MOONCAKE_PACKAGE"], MOONCAKE_WHEELS["12"])
        self.assertIn("CUDA_IMAGE", overrides)


if __name__ == "__main__":
    unittest.main()
