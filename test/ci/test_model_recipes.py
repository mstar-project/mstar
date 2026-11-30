"""Check the published Recipes against the launcher, deployment files and request APIs."""

import ast
import json
import re
import shlex
import tomllib
import unittest
from itertools import takewhile
from pathlib import Path
from urllib.parse import urlsplit

from packaging.requirements import Requirement

from mstar.cli.main import DEFAULT_CONFIGS, build_parser

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "docs/mintlify"
LOCAL_LINK = re.compile(r'(?:\]\(|href=")/([^)"\s]+)')
SECTION = re.compile(r"^### ([^\n]+) \{#([\w-]+)\}\n(.*?)(?=^#{1,3} |\Z)", re.M | re.S)

# Families without a dedicated extra use one of the shared dependency sets.
SHARED_EXTRAS = {
    "asr": ("whisper_large", "qwen3_asr", "higgs_audio", "canary", "parakeet", "nemotron_asr"),
    "audio": ("omnilingual_asr",),
    "bagel": ("qwen3_5", "qwen3_8", "muse_glimmer", "ripple_65b"),
    "all": ("phi4mm", "nemotron_duplex", "ltx2_5", "minimax_h3"),
    "glm": ("glm52", "glm5_next"),
    "flux2_klein": ("z_image_turbo",),
}

# The SDK forwards **model_kwargs without checking them. These are the model
# options used by the examples, including the adapter spelling on OpenAI routes.
MODEL_OPTIONS = {
    "cosmos3": {"size", "num_frames"},
    "cosmos3_droid": {"robot_state", "size"},
    "cosmos3_edge_droid": {"robot_state", "size"},
    "cosyvoice3": {"ref_text"}, "fish_s2_pro": {"ref_text"},
    "ltx2_5": {"width", "height", "num_frames"}, "minimax_h3": {"width", "height"},
    "wan22": {"width", "height", "num_frames"},
    "pi05": {"robot_state"}, "waypoint": {"actions"},
    "lingbot_world": {"camera_poses", "intrinsics", "num_frames"},
    "vjepa2": {"skip_predictor"}, "vjepa2_ac": {"rollout_horizon", "actions", "states"},
    "qwen3_5": {"enable_thinking", "max_output_tokens"}, "qwen3_8": {"enable_thinking", "max_output_tokens"},
    "qwen3_tts": {"language", "voice"}, "qwen3_tts_voicedesign": {"language", "instruct", "instructions"},
    "qwen3_tts_base": {"x_vector_only_mode"},
    "kokoro": {"voice"}, "orpheus": {"voice"}, "voxcpm2": {"instruct", "instructions"},
    "whisper_large": {"language"}, "qwen3_asr": {"language"}, "canary": {"language"},
    "parakeet": {"language"}, "nemotron_asr": {"language"},
}


def family(name, candidates):
    """Match the most specific family, e.g. vjepa2_ac before vjepa2."""
    return max((key for key in candidates if name == key or name.startswith(key + "_")), key=len, default=None)


def install_extras(name, declared):
    if name == "chatterbox_multilingual":
        return {"chatterbox", "chatterbox_multilingual"}
    for extra, families in SHARED_EXTRAS.items():
        if family(name, families):
            return {extra}
    return {family(name, declared)}


def gpu_count(path):
    # CI has no YAML dependency. Read only the integer lists/maps used for
    # placement, bounded by the top-level YAML key that owns each field.
    lines = (line.partition("#")[0].rstrip() for line in path.read_text().splitlines())
    source = "\n".join(line for line in lines if line)
    groups = re.search(r"^node_groups:\n(.*?)(?=^\w|\Z)", source, re.M | re.S)[1]
    ranks = set()
    for inline, items in re.findall(r"^ +(?:- )?ranks:[ \t]*([^\n]*)((?:\n +-[ \t]+\d+[ \t]*(?=\n|$))*)",
                                    groups, re.M):
        listed = ast.literal_eval(inline) if inline else [int(rank) for rank in re.findall(r"\d+", items)]
        if not listed:
            raise ValueError(f"{path}: expected a list of integer ranks")
        ranks.update(listed)
    if not ranks:
        raise ValueError(f"{path}: missing node group ranks")
    mapping = re.search(r"^rank_devices:[ \t]*([^\n]*)((?:\n +\d+: *\d+)*)", source, re.M)
    devices = {}
    if mapping:
        devices = (ast.literal_eval(mapping[1]) if mapping[1]
                   else {int(k): int(v) for k, v in re.findall(r"(\d+): *(\d+)", mapping[2])})
    return len({devices.get(rank, rank) for rank in ranks})


def pages(entries):
    for entry in entries:
        if isinstance(entry, str):
            yield entry
        else:
            yield from pages(entry["pages"])


def commands(section):
    """Tokenize just the documented shell invocations, leaving pipes and heredoc data alone."""
    for block in re.findall(r"(?ms)^```(?:bash|sh)\n(.*?)^```", section):
        for line in block.replace("\\\n", "").splitlines():
            if re.match(r"^(?:uv|pip|mstar|curl|cp|hf)\s", line):
                lexer = shlex.shlex(line, posix=True, punctuation_chars="|>")
                lexer.whitespace_split = True
                yield list(takewhile(lambda token: token not in {"|", ">"}, lexer))


def nodes(path):
    return ast.parse((ROOT / path).read_text()).body


def request_fields(args, section):
    fields = {}
    for flag, value in zip(args[:-1], args[1:], strict=True):
        if flag in {"-d", "--data", "--data-raw", "--json"}:
            fields.update(json.loads(value))
        if flag in {"-F", "--form", "--form-string"}:
            key, value = value.split("=", 1)
            fields[key] = value
    options = fields.get("model_kwargs", "{}")
    if options.startswith("<"):
        # Two trajectory examples build JSON arrays in Python before curl.
        # Read the keys in the file the example writes, without running it.
        [script] = re.findall(r"(?ms)^python3 - <<'PY'\n(.*?)^PY$", section)
        [write] = [n for n in ast.walk(ast.parse(script)) if isinstance(n, ast.With)
                   and ast.literal_eval(n.items[0].context_expr.args[0]) == options[1:]]
        [payload] = [n.args[0] for n in ast.walk(write) if isinstance(n, ast.Call)
                     and ast.unparse(n.func) == "json.dump"]
        return fields, {ast.literal_eval(key) for key in payload.keys}
    return fields, set(json.loads(options))


class ModelRecipeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
        cls.declared = set(project["optional-dependencies"])
        cls.cli = build_parser()
        client = next(n for n in nodes("mstar/client/client.py") if isinstance(n, ast.ClassDef)
                      and n.name == "MStarClient")
        cls.methods = {n.name: n.args for n in client.body if isinstance(n, ast.FunctionDef)}
        rust = (ROOT / "rust/server/src/main.rs").read_text()
        cls.rust_posts = set(re.findall(r'^\s*\.route\(\s*"([^"]+)",\s*post\(', rust, re.M))
        cls.python_posts = {}
        for file in ("entrypoint.py", "openai/router.py"):
            for fn in nodes("mstar/api_server/" + file):
                if isinstance(fn, ast.AsyncFunctionDef):
                    for dec in fn.decorator_list:
                        if isinstance(dec, ast.Call) and ast.unparse(dec.func) in {"router.post", "app.post"}:
                            cls.python_posts[ast.literal_eval(dec.args[0])] = fn
        cls.schemas = {n.name: {field.target.id for field in n.body if isinstance(field, ast.AnnAssign)}
                       for n in nodes("mstar/api_server/openai/protocol.py") if isinstance(n, ast.ClassDef)}

    def check_request(self, name, section, surfaces):
        calls = []
        for block in re.findall(r"(?ms)^```python\n(.*?)^```", section):
            calls.extend(n for n in ast.walk(ast.parse(block)) if isinstance(n, ast.Call)
                         and isinstance(n.func, ast.Attribute) and ast.unparse(n.func.value) == "client")
        self.assertEqual(len(calls), 1, f"{name}: expected an SDK request")
        [call] = calls
        method = call.func.attr
        self.assertIn(method, self.methods, f"{name}: unknown SDK method {method}")
        signature = self.methods[method]
        options = MODEL_OPTIONS.get(family(name, MODEL_OPTIONS), set())
        keywords = {kw.arg for kw in call.keywords}
        parameters = {arg.arg for arg in signature.args[1:] + signature.kwonlyargs}
        self.assertLessEqual(keywords, parameters | options, f"{name}: SDK request fields")
        self.assertLessEqual(keywords & {"voice", "language"}, options, f"{name}: SDK model options")
        positional = [arg.arg for arg in signature.args[1:]]
        self.assertLessEqual(len(call.args), len(positional))
        required = len(positional) - len(signature.defaults)
        self.assertLessEqual(set(positional[:required]), set(positional[:len(call.args)]) | keywords)

        curls = [args for args in commands(section) if args[0] == "curl"]
        self.assertEqual(len(curls), 1, f"{name}: expected a curl request")
        [args] = curls
        [route] = [urlsplit(arg).path for arg in args if arg.startswith(("http://", "https://"))]
        for flag, value in zip(args[:-1], args[1:], strict=True):
            if flag in {"-X", "--request"}:
                self.assertEqual(value, "POST", f"{name}: request method for {route}")
        self.assertIn(route, self.rust_posts, f"{name}: unregistered Rust POST route {route}")
        self.assertIn(route, self.python_posts, f"{name}: unregistered Python POST route {route}")
        fields, curl_options = request_fields(args, section)
        if route == "/generate":
            self.assertIn(method, {"generate", "tts"})
            self.assertTrue({"-F", "--form", "--form-string"} & set(args), f"{name}: /generate takes form fields")
            native = {arg.arg for arg in self.python_posts[route].args.args} - {"request"}
            self.assertLessEqual(fields.keys(), native, f"{name}: /generate fields")
            self.assertTrue({"text", "files"} & fields.keys(), f"{name}: missing native input")
            self.assertLessEqual(curl_options, options, f"{name}: model_kwargs")
            self.assertEqual(curl_options, keywords - parameters, f"{name}: SDK/curl model_kwargs")
            values = {kw.arg: kw.value for kw in call.keywords}
            modalities = ("audio",) if method == "tts" else ast.literal_eval(values["output_modalities"])
            self.assertEqual(fields["output_modalities"].split(","), list(modalities), f"{name}: output modalities")
            if "input_modalities" in values:
                inputs = ast.literal_eval(values["input_modalities"])
                self.assertEqual(fields["input_modalities"].split(","), list(inputs), f"{name}: input modalities")
            self.assertEqual("files" in fields, bool(keywords & {"images", "video", "audio", "reference_audio"}))
            streaming = "stream" in values and ast.literal_eval(values["stream"])
            self.assertEqual(fields["streaming"], str(streaming).lower(), f"{name}: streaming")
        else:
            contracts = {
                "/v1/images/generations": ("images", "generate_image", "ImageGenerationRequest", "prompt"),
                "/v1/audio/transcriptions": ("transcriptions", "transcribe", "TranscriptionRequest", "file"),
                "/v1/audio/speech": ("speech", "tts", "SpeechRequest", "input"),
            }
            self.assertIn(route, contracts, f"{name}: expected a generation route")
            surface, sdk_method, schema, required_field = contracts[route]
            self.assertIn(surface, surfaces, f"{name}: unsupported model route {route}")
            self.assertEqual(method, sdk_method, f"{name}: SDK method for {route}")
            self.assertIn(required_field, fields, f"{name}: missing {required_field}")
            self.assertLessEqual(fields.keys(), self.schemas[schema] | {required_field} | options, f"{name}: {route}")
            self.assertLessEqual(fields.keys() & {"voice", "language"}, options, f"{name}: model options")

    def check_recipe(self, name, section, row, sections):
        config, gpus, extras, surfaces, _ = row
        self.assertEqual(config, DEFAULT_CONFIGS[name], f"{name}: catalog config")
        path = ROOT / "configs" / config
        self.assertTrue(path.is_file(), f"{name}: missing config {config}")
        self.assertEqual(gpus, gpu_count(path), f"{name}: catalog GPU count")
        expected = install_extras(name, self.declared)
        self.assertLessEqual(expected, self.declared, f"{name}: undeclared family extra")
        self.assertEqual(extras, expected, f"{name}: catalog extras")
        self.assertEqual(re.findall(r"The default `([^`]+)` uses (\d+) GPUs?\b", section),
                         [(config, str(gpus))], f"{name}: recipe config or GPU count")

        args = list(commands(section))
        installs = []
        for cmd in args:
            if cmd[:2] == ["pip", "install"] or cmd[:3] == ["uv", "pip", "install"]:
                installs.extend(Requirement(arg).extras for arg in cmd if arg.startswith("mstar-ai["))
        self.assertEqual(installs, [expected], f"{name}: install extras")
        launches = [self.cli.parse_args(cmd[1:]) for cmd in args if cmd[:2] == ["mstar", "serve"]]
        self.assertEqual([launch.model for launch in launches], [name], f"{name}: launch command")
        if name == "command_a_plus":
            copies = [cmd for cmd in args if cmd[0] == "cp" and config in cmd[1]]
            self.assertEqual([cmd[-1] for cmd in copies], [launches[0].config], "launch with the copied config")
            downloads = [cmd for cmd in args if cmd[:2] == ["hf", "download"]]
            self.assertEqual(len(downloads), 1, "download the Command A+ checkpoint before launch")
            [download] = downloads
            self.assertIn("--local-dir", download)
            directory = download[download.index("--local-dir") + 1]
            self.assertEqual(re.findall(r"^ +checkpoint_dir: (\S+)$", section, re.M), [directory],
                             "workers must read the downloaded checkpoint")
        else:
            self.assertIsNone(launches[0].config, f"{name}: serve the documented default")

        targets = re.findall(r"\]\(#([\w-]+)\)", section)
        requests = [sections[target] for target in targets if target in sections and "```python\n" in sections[target]]
        self.assertEqual(len(requests), 1, f"{name}: missing request section")
        self.check_request(name, requests[0], surfaces)

    def test_published_recipes(self):
        groups = json.loads((SITE / "docs.json").read_text())["navigation"]["groups"]
        [recipes] = [group for group in groups if group["group"] == "Recipes"]
        catalog = (SITE / "models.mdx").read_text()
        rows = {}
        for line in catalog.splitlines():
            if line.startswith("| `"):
                name, config, gpus, extra, surfaces, _, _, guide = [col.strip() for col in line.strip("|").split("|")]
                name = name.strip("`")
                self.assertNotIn(name, rows)
                target = LOCAL_LINK.findall(guide)[0]
                rows[name] = (config.strip("`"), int(gpus), set(re.findall(r"`([^`]+)`", extra)),
                              surfaces.split(", "), target)
        self.assertEqual(rows.keys(), DEFAULT_CONFIGS.keys(), "catalog launcher coverage")

        documented = set()
        for page in pages(recipes["pages"]):
            source = (SITE / (page + ".mdx")).read_text()
            headings = SECTION.findall(source)
            sections = {anchor: body for _, anchor, body in headings}
            self.assertEqual(len(sections), len(headings), f"{page}: duplicate recipe or request ID")
            for title, anchor, section in headings:
                if title.startswith("`"):
                    name = title.strip("`")
                    with self.subTest(page=page, model=name):
                        self.assertIn(name, rows)
                        self.assertNotIn(name, documented)
                        documented.add(name)
                        self.assertEqual(rows[name][-1], f"{page}#{anchor}", f"{name}: catalog recipe link")
                        self.check_recipe(name, section, rows[name], sections)
            for cmd in commands(source):
                if cmd[:2] == ["mstar", "serve"]:
                    self.assertIn(self.cli.parse_args(cmd[1:]).model, DEFAULT_CONFIGS)
        self.assertEqual(documented, set(DEFAULT_CONFIGS), "recipe launcher coverage")

        for target in set(LOCAL_LINK.findall(catalog)):
            page, _, anchor = target.partition("#")
            path = SITE / (page + ".mdx")
            self.assertTrue(path.is_file(), target)
            if anchor:
                ids = re.findall(r'\{#([\w-]+)\}|\bid="([\w-]+)"', path.read_text())
                self.assertIn(anchor, {heading or html for heading, html in ids}, target)


if __name__ == "__main__":
    unittest.main()
