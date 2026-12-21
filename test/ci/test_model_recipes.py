"""Check the published Recipes against the launcher, deployment files and request APIs."""

import ast
import json
import re
import shlex
import tomllib
import unittest
from itertools import pairwise, takewhile
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from mstar.cli.main import DEFAULT_CONFIGS, build_parser
from mstar.model.command_a_plus.assets import CHECKPOINT_REVISION, MODEL_ID

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "docs/mintlify"
LOCAL_LINK = re.compile(r'(?:\]\(|href=")/([^)"\s]+)')
SECTION = re.compile(r"^### ([^\n]+) \{#([\w-]+)\}\n(.*?)(?=^#{1,3} |\Z)", re.M | re.S)
# The checkpoint picker on a recipe page. Its list is JSON, so it reads as a JSX literal too.
DEPLOY = re.compile(r'<DeployCommand extra="([\w-]+)" request="([\w-]+)" checkpoints=\{(\[.*?\])\} />', re.S)
INSTALL = re.compile(r'<InstallCommand extras="([\w,-]+)"')

# Families without a dedicated extra use one of the shared dependency sets.
SHARED_EXTRAS = {
    "asr": ("whisper_large", "qwen3_asr", "higgs_audio", "canary", "parakeet", "nemotron_asr"),
    "audio": ("omnilingual_asr",),
    "bagel": ("qwen3_5", "qwen3_8", "muse_glimmer", "ripple_65b", "deepseek_ocr"),
    "all": ("phi4mm", "nemotron_duplex", "ltx2_5", "minimax_h3"),
    "glm": ("glm52", "glm5_next"),
    "qwen3": ("inkling2",),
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
    "inkling2": {"reasoning_effort"},
    "tlp": {"x_context", "y_context", "x_query", "target", "column_descriptions"},
    "qwen3_5": {"enable_thinking", "max_output_tokens"}, "qwen3_8": {"enable_thinking", "max_output_tokens"},
    "qwen3_tts": {"language", "voice"}, "qwen3_tts_voicedesign": {"language", "instruct", "instructions"},
    "qwen3_tts_base": {"x_vector_only_mode"},
    "kokoro": {"voice"}, "orpheus": {"voice"}, "voxcpm2": {"instruct", "instructions"},
    "whisper_large": {"language"}, "qwen3_asr": {"language"}, "canary": {"language"},
    "parakeet": {"language"}, "nemotron_asr": {"language"},
}

# Native wire modalities for the deployments with /generate examples. V-JEPA
# encodes features on the video output, while Waypoint and LingBot stream frames.
NATIVE_OUTPUTS = {
    "text": ("command_a_plus", "glm52", "glm5_next", "inkling2_mini", "ripple_65b", "muse_glimmer", "qwen3_8b",
             "qwen3_5", "qwen3_8", "phi4mm", "qwen3_omni", "minicpm_o", "nemotron_duplex", "cosmos3_edge",
             "deepseek_ocr", "tlp"),
    "audio": ("qwen3_tts", "cosyvoice3", "fish_s2_pro", "qwen3_omni", "minicpm_o", "nemotron_duplex",
              "ltx2_5", "minimax_h3", "cosmos3", "cosmos3_super"),
    "video": ("wan22", "vjepa2", "ltx2_5", "minimax_h3", "cosmos3", "cosmos3_droid", "cosmos3_edge",
              "cosmos3_edge_droid", "cosmos3_super", "cosmos3_super_i2v_4step"),
    "image": ("cosmos3", "cosmos3_edge", "cosmos3_super"),
    "action": ("pi05", "cosmos3", "cosmos3_droid", "cosmos3_edge", "cosmos3_edge_droid"),
    "video_frame": ("waypoint", "lingbot_world"),
}
GPU_NUMBERS = "zero one two three four five six seven eight".split()
FORM_FLAGS = {"-F", "--form", "--form-string"}
JSON_FLAGS = {"-d", "--data", "--data-raw", "--json"}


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


def gpu_count(source):
    config = yaml.safe_load(source)
    devices = {int(rank): int(device) for rank, device in (config.get("rank_devices") or {}).items()}
    ranks = {rank for group in config["node_groups"] for rank in group["ranks"]}
    if not ranks or any(type(i) is not int or i < 0 for i in (*ranks, *devices, *devices.values())):
        raise ValueError("expected nonnegative integer ranks and devices")
    return len({devices.get(rank, rank) for rank in ranks})


def pages(entries):
    for entry in entries:
        if isinstance(entry, str):
            yield entry
        else:
            yield from pages(entry["pages"])


def main_groups():
    """main's navigation groups. Once a release is frozen, docs.json lists them under versions."""
    nav = json.loads((SITE / "docs.json").read_text())["navigation"]
    return next((v for v in nav.get("versions", []) if v["version"] == "main"), nav)["groups"]


def commands(section):
    """Tokenize just the documented shell invocations, leaving pipes and heredoc data alone."""
    for block in re.findall(r"(?ms)^```(?:bash|sh)\n(.*?)^```", section):
        for line in block.replace("\\\n", "").splitlines():
            if re.match(r"^(?:uv|pip|mstar|cp|hf)\s", line):
                yield shlex.split(line)


def curl_commands(section):
    """Keep the response decoder in the pipeline, including its multiline Python argument."""
    for block in re.findall(r"(?ms)^```(?:bash|sh)\n(.*?)^```", section):
        for curl in re.finditer(r"(?ms)^curl .*?(?=^curl |\Z)", block):
            lexer = shlex.shlex(curl[0].replace("\\\n", ""), posix=True, punctuation_chars="|>")
            lexer.whitespace_split = True
            yield list(lexer)


def nodes(path):
    return ast.parse((ROOT / path).read_text()).body


def request_fields(args, section):
    fields = {}
    for flag, value in pairwise(args):
        if flag in JSON_FLAGS:
            fields.update(json.loads(value))
        if flag in FORM_FLAGS:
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
        return fields, {ast.literal_eval(key): value.value if isinstance(value, ast.Constant) else ...
                        for key, value in zip(payload.keys, payload.values, strict=True)}
    return fields, json.loads(options)


def decoder_paths(script):
    """Follow JSON subscripts through local assignments and iteration without executing the snippet."""
    tree = ast.parse(script)
    bindings = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            bindings[node.targets[0].id] = (node.value, ())
        if isinstance(node, (ast.For, ast.comprehension)) and isinstance(node.target, ast.Name):
            bindings[node.target.id] = (node.iter, (0,))

    def path(expr):
        if isinstance(expr, ast.Call) and ast.unparse(expr.func) == "json.load":
            return ()
        if isinstance(expr, ast.Name) and expr.id in bindings:
            source, suffix = bindings[expr.id]
            base = path(source)
            if base is not None:
                return base + suffix
        if isinstance(expr, ast.Subscript):
            base = path(expr.value)
            if base is not None:
                return (*base, ast.literal_eval(expr.slice))
        return None

    return {p for node in ast.walk(tree) if isinstance(node, ast.Subscript) and (p := path(node)) is not None}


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
        generate_fn = rust[rust.index("async fn generate("):]
        generate_fn = generate_fn[:generate_fn.index("\n}\n")]
        match_block = generate_fn[generate_fn.index("match name.as_str() {"):]
        match_block = match_block[:match_block.index("_ => {}")]
        cls.generate_fields = set(re.findall(r'"(\w+)"\s*=>', match_block))
        if 'if name == "files"' in generate_fn:
            cls.generate_fields.add("files")
        cls.schemas = {n.name: {field.target.id for field in n.body if isinstance(field, ast.AnnAssign)}
                       for n in nodes("mstar/api_server/openai/protocol.py") if isinstance(n, ast.ClassDef)}
        [cls.max_images] = [
            ast.literal_eval(n.value) for n in nodes("mstar/api_server/openai/_util.py")
            if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "DEFAULT_MAX_IMAGES_PER_REQUEST"
        ]

    def check_encoding(self, route, args):
        multipart = route in {"/generate", "/v1/audio/transcriptions"}
        self.assertTrue(set(args) & (FORM_FLAGS if multipart else JSON_FLAGS), f"{route}: request body encoding")
        self.assertFalse(set(args) & (JSON_FLAGS if multipart else FORM_FLAGS), f"{route}: mixed body encodings")
        expected = "multipart/form-data" if multipart else "application/json"
        # curl -F sets its own boundary. --json also supplies a Content-Type,
        # while -d defaults to application/x-www-form-urlencoded.
        default = expected if multipart or "--json" in args else "application/x-www-form-urlencoded"
        headers = [value.partition(":")[2].split(";")[0].strip().lower() for flag, value in pairwise(args)
                   if flag in {"-H", "--header"} and value.partition(":")[0].lower() == "content-type"]
        self.assertEqual(set(headers or [default]), {expected}, f"{route}: Content-Type")

    def check_decoder(self, pipeline, payload_paths):
        self.assertIn("|", pipeline, "missing response decoder")
        tail = pipeline[pipeline.index("|") + 1:]
        self.assertIn(tail[0], {"python", "python3"})
        self.assertEqual(tail[1], "-c")
        reads = decoder_paths(tail[2])
        prefixes = {path[:i] for path in payload_paths for i in range(1, len(path) + 1)}
        self.assertLessEqual(reads, prefixes, "decoder reads an unknown response field")
        self.assertTrue(reads & payload_paths, "decoder must read a response payload")

    def check_native_values(self, name, values, options):
        for key, value in options.items():
            if isinstance(values[key], ast.Constant):
                self.assertEqual(value, values[key].value, f"{name}: SDK/curl {key}")
        for key in options.keys() & {"width", "height", "num_frames", "max_output_tokens", "rollout_horizon"}:
            self.assertIs(type(options[key]), int, f"{name}: {key}")
            self.assertGreater(options[key], 0, f"{name}: {key}")
        # Wan and the default (single-stage) LTX recipe use 32-pixel alignment,
        # as does MiniMax. Their temporal VAEs have different strides.
        if name in {"wan22", "ltx2_5", "minimax_h3"}:
            for key in options.keys() & {"width", "height"}:
                self.assertEqual(options[key] % 32, 0, f"{name}: {key} must be a multiple of 32")
        if name in {"wan22", "ltx2_5"} and "num_frames" in options:
            stride = 4 if name == "wan22" else 8
            self.assertEqual((options["num_frames"] - 1) % stride, 0, f"{name}: num_frames must be {stride}k+1")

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

        curls = list(curl_commands(section))
        self.assertEqual(len(curls), 1, f"{name}: expected a curl request")
        [pipeline] = curls
        args = list(takewhile(lambda token: token not in {"|", ">"}, pipeline))
        [route] = [urlsplit(arg).path for arg in args if arg.startswith(("http://", "https://"))]
        for flag, value in pairwise(args):
            if flag in {"-X", "--request"}:
                self.assertEqual(value, "POST", f"{name}: request method for {route}")
        self.assertIn(route, self.rust_posts, f"{name}: unregistered Rust POST route {route}")
        self.check_encoding(route, args)
        fields, curl_options = request_fields(args, section)
        values = {kw.arg: kw.value for kw in call.keywords}
        if route == "/generate":
            self.assertIn(method, {"generate", "tts"})
            self.assertLessEqual(fields.keys(), self.generate_fields, f"{name}: /generate fields")
            self.assertTrue({"text", "files"} & fields.keys(), f"{name}: missing native input")
            self.assertLessEqual(curl_options.keys(), options, f"{name}: model_kwargs")
            self.assertEqual(curl_options.keys(), keywords - parameters, f"{name}: SDK/curl model_kwargs")
            self.check_native_values(name, values, curl_options)
            modalities = ("audio",) if method == "tts" else ast.literal_eval(values["output_modalities"])
            model = family(name, {m for models in NATIVE_OUTPUTS.values() for m in models})
            supported = {output for output, models in NATIVE_OUTPUTS.items() if model in models}
            self.assertTrue(modalities)
            self.assertLessEqual(set(modalities), supported, f"{name}: unsupported output modality")
            self.assertEqual(fields["output_modalities"].split(","), list(modalities), f"{name}: output modalities")
            if "input_modalities" in values:
                inputs = ast.literal_eval(values["input_modalities"])
                self.assertEqual(fields["input_modalities"].split(","), list(inputs), f"{name}: input modalities")
            self.assertEqual("files" in fields, bool(keywords & {"images", "video", "audio", "reference_audio"}))
            streaming = "stream" in values and ast.literal_eval(values["stream"])
            self.assertEqual(fields["streaming"], str(streaming).lower(), f"{name}: streaming")
            if "video_frame" in modalities:
                self.assertTrue(streaming, "video_frame requires streaming")
            if not streaming:
                self.check_decoder(pipeline, {("outputs", modality, 0, "data") for modality in modalities})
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
            if surface == "images":
                count = fields.get("n", 1)
                self.assertIs(type(count), int, "image count must be an integer")
                self.assertIn(count, range(1, self.max_images + 1), "image count outside the default server limit")
                self.assertEqual(fields.get("response_format", "b64_json"), "b64_json")
                self.check_decoder(pipeline, {("data", i, "b64_json") for i in range(count)})
            elif surface == "transcriptions":
                self.assertTrue(any(flag in {"-F", "--form"} and value.startswith("file=@")
                                    for flag, value in pairwise(args)), "expected an uploaded audio file")
                sdk_language = ast.literal_eval(values["language"]) if "language" in values else None
                self.assertEqual(fields.get("language"), sdk_language, f"{name}: SDK/curl transcription language")
                self.assertIn(fields.get("response_format", "json"), {"json", "text", "verbose_json", "srt", "vtt"})
            else:
                self.assertIn(fields.get("response_format", "wav"), {"wav", "pcm", "mp3", "flac", "opus"})

    def check_catalog(self, name, row):
        config, gpus, extras, _, _ = row
        self.assertEqual(config, DEFAULT_CONFIGS[name], f"{name}: catalog config")
        path = ROOT / "configs" / config
        self.assertTrue(path.is_file(), f"{name}: missing config {config}")
        self.assertEqual(gpus, gpu_count(path.read_text()), f"{name}: catalog GPU count")
        expected = install_extras(name, self.declared)
        self.assertLessEqual(expected, self.declared, f"{name}: undeclared family extra")
        self.assertEqual(extras, expected, f"{name}: catalog extras")
        return expected

    def check_deploy(self, checkpoint, extra, request, row, sections):
        """The picker builds its commands from these fields, so checking them checks the commands."""
        name = checkpoint["key"]
        expected = self.check_catalog(name, row)
        self.assertEqual(set(checkpoint.get("extras", [extra])), expected, f"{name}: install extras")
        self.assertEqual(checkpoint["configs"][0]["file"], row[0], f"{name}: mstar serve loads the first config")
        for config in checkpoint["configs"]:
            path = ROOT / "configs" / config["file"]
            self.assertTrue(path.is_file(), f"{name}: missing config {config['file']}")
            self.assertEqual(config["gpus"], gpu_count(path.read_text()), f"{name}: GPU count of {config['file']}")
        self.assertIn(request, sections, f"{name}: missing request section")
        self.assertIn("```python\n", sections[request], f"{name}: missing request section")
        self.check_request(name, sections[request], row[3])

    def check_recipe(self, name, section, row, sections):
        config, gpus, _, surfaces, _ = row
        expected = self.check_catalog(name, row)
        intro = section.partition("```")[0]
        self.assertIn(config, re.findall(r"[\w.-]+\.yaml\b", intro), f"{name}: recipe config")
        counts = re.findall(r"\b(\w+)[\s-]+GPUs?\b", intro, re.I)
        self.assertIn(gpus, [int(n) if n.isdecimal() else GPU_NUMBERS.index(n.lower()) for n in counts
                             if n.isdecimal() or n.lower() in GPU_NUMBERS], f"{name}: recipe GPU count")

        args = list(commands(section))
        for cmd in args:
            if cmd[:2] == ["pip", "install"] or cmd[:3] == ["uv", "pip", "install"]:
                self.assertFalse([arg for arg in cmd if arg.startswith(("mstar-ai[", ".["))],
                                 f"{name}: install M* with <InstallCommand>, which follows the docs version")
        installs = [set(extras.split(",")) for extras in INSTALL.findall(section)]
        self.assertEqual(installs, [expected], f"{name}: install extras")
        launches = [self.cli.parse_args(cmd[1:]) for cmd in args if cmd[:2] == ["mstar", "serve"]]
        self.assertEqual([launch.model for launch in launches], [name], f"{name}: launch command")
        if name == "command_a_plus":
            copies = [cmd for cmd in args if cmd[0] == "cp" and config in cmd[1]]
            self.assertEqual([cmd[-1] for cmd in copies], [launches[0].config], "launch with the copied config")
            downloads = [cmd for cmd in args if cmd[:2] == ["hf", "download"]]
            self.assertEqual(len(downloads), 1, "download the Command A+ checkpoint before launch")
            [download] = downloads
            self.assertEqual(download[2], MODEL_ID, "download the Command A+ checkpoint")
            self.assertIn("--revision", download)
            self.assertEqual(download[download.index("--revision") + 1], CHECKPOINT_REVISION, "checkpoint revision")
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

    def test_equivalent_placements(self):
        # Ranks 0 and 1 share GPU 0. Rank 2 uses its own device index.
        for source in (
            "node_groups:\n- ranks: [0, 1]\n- ranks:\n  - 2\nrank_devices:\n  1: 0",
            "{node_groups: [{ranks: [0, 1]},\n  {ranks: [2]}], rank_devices: {1: 0}}",
        ):
            with self.subTest(source=source):
                self.assertEqual(gpu_count(source), 2)

    def test_inkling_blackwell_setup_matches_startup_hint(self):
        # The qwen3 extra cannot install tml-fa4 from PyPI. Keep the copy button and the guide
        # in sync with the dependency pins reported by the decoder, without importing CUDA here.
        hint, = (ast.literal_eval(n.value) for n in nodes("mstar/engine/resources/attn/rel_bias.py")
                 if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "FA4_INSTALL"
                                                      for t in n.targets))
        expected = shlex.split(hint)
        self.assertNotIn("--no-deps", expected)
        self.assertIn(expected, list(commands((SITE / "installation.mdx").read_text())))
        source = (SITE / "models/inkling2.mdx").read_text()
        checkpoint, = json.loads(DEPLOY.search(source)[3])
        self.assertIn(expected, [shlex.split(line) for line in checkpoint.get("setup", [])])

    def test_published_recipes(self):
        [recipes] = [group for group in main_groups() if group["group"] == "Models"]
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
            anchors = set(re.findall(r'<a id="([\w-]+)"></a>', source))
            for extra, request, listing in DEPLOY.findall(source):
                for checkpoint in json.loads(listing):
                    name = checkpoint["key"]
                    with self.subTest(page=page, model=name):
                        self.assertIn(name, rows)
                        self.assertNotIn(name, documented)
                        documented.add(name)
                        self.assertIn(checkpoint["anchor"], anchors, f"{name}: no <a id> for its anchor")
                        link = f"{page}#{checkpoint['anchor']}"
                        self.assertEqual(rows[name][-1], link, f"{name}: catalog recipe link")
                        self.check_deploy(checkpoint, extra, checkpoint.get("request", request), rows[name], sections)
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

    def test_model_cards(self):
        [recipes] = [group for group in main_groups() if group["group"] == "Models"]
        sections = {page: SECTION.findall((SITE / (page + ".mdx")).read_text()) for page in pages(recipes["pages"])}
        sources = {page: (SITE / (page + ".mdx")).read_text() for page in sections}
        with_recipes = {page for page, found in sections.items()
                        if any(title.startswith("`") for title, _, _ in found) or DEPLOY.search(sources[page])}
        cards = re.findall(r'^\s*href: "/([^"]+)",$', (SITE / "snippets/model-cards-data.jsx").read_text(), re.M)
        self.assertEqual(len(cards), len(set(cards)), "duplicate model card")
        for target in cards:
            page, _, anchor = target.partition("#")
            self.assertIn(page, with_recipes, f"{target}: card must open a recipe page")
            if anchor:
                ids = {a for _, a, _ in sections[page]} | set(re.findall(r'<a id="([\w-]+)"></a>', sources[page]))
                self.assertIn(anchor, ids, target)
        self.assertEqual({target.partition("#")[0] for target in cards}, with_recipes, "every recipe page has a card")


if __name__ == "__main__":
    unittest.main()
