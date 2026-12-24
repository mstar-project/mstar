"""Check the published launcher and HTTP tables without importing the serving stack."""
import argparse
import ast
import re
import sys
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

from mstar.api_server.auth import API_KEY_ENV
from mstar.cli import serve_args
from mstar.cli.main import DEFAULT_CONFIGS, build_parser
from scripts.ci.docs_reference import REFERENCE, ROOT, documented_routes, table_rows


def documented_flags(page, anchor):
    flags = {}
    for names, default, _ in table_rows(page, anchor):
        for name in names.split(","):
            flag = name.strip().strip("`")
            assert flag not in flags, f"duplicate {flag} in {anchor}"
            flags[flag] = default.replace("`", "")
    return flags


def default_text(action, value):
    if isinstance(action, argparse._HelpAction):
        return "exits"
    if action.required:
        return "required"
    if value is None:
        # argparse leaves these unset for the component that owns the setting.
        return {
            "api_key": f"{API_KEY_ENV}, else no check",
            "gpus": "unchanged",
            "cache_dir": "Hugging Face default",
            "log_stats_file": "none",
            "rust_frontend_bin": "lookup",
        }.get(action.dest, "none")
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value) if value != "" else "empty"


def flag_defaults(parser, values):
    return {flag: default_text(action, values.get(action.dest))
            for action in parser._actions for flag in action.option_strings or [action.dest]}


# Public methods of the submodule bases that a submodule calls rather than overrides.
HOOK_HELPERS = {"loopback_inputs"}


def class_methods(path, names):
    """``{class: {public method: is abstract}}`` for the named classes, read from source."""
    tree = ast.parse((ROOT / path).read_text())
    return {
        cls.name: {fn.name: any("abstractmethod" in ast.unparse(d) for d in fn.decorator_list)
                   for fn in cls.body if isinstance(fn, ast.FunctionDef) and not fn.name.startswith("_")}
        for cls in tree.body if isinstance(cls, ast.ClassDef) and cls.name in names
    }


def dynamo_flags():
    """``{flag: default}`` for the Dynamo worker, read from its source, since importing the worker
    loads the serving stack. A flag left unset (``None``) is resolved by the worker at launch."""
    tree = ast.parse((ROOT / "mstar/integrations/dynamo/worker.py").read_text())
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    flags = {}
    for call in ast.walk(main):
        if isinstance(call, ast.Call) and ast.unparse(call.func) == "parser.add_argument":
            options = {k.arg: ast.literal_eval(k.value) for k in call.keywords if k.arg in ("required", "default")}
            default = "required" if options.get("required") else options.get("default")
            flags.update((ast.literal_eval(name), default) for name in call.args)
    return flags


class ReferenceTests(unittest.TestCase):
    maxDiff = None

    def test_cli_flags_and_defaults(self):
        page = (REFERENCE / "cli.mdx").read_text()
        launcher = build_parser()
        serve = next(a for a in launcher._actions if isinstance(a, argparse._SubParsersAction)).choices["serve"]
        direct = serve_args.build_parser()

        # Run the wrapper up to its handoff. This exercises the fallback paths for
        # --config, --timeout, --upload-dir and transport without starting a server.
        entrypoint = Mock()
        args = launcher.parse_args(["serve", "kokoro"])
        # The launch check, its banner and the --gpus platform check import torch, which test/ci runs without.
        with patch.dict(sys.modules, {"mstar.api_server.entrypoint": entrypoint, "mstar.platforms": Mock(),
                                      "mstar.utils.serve_check": Mock()}), \
                patch("mstar.cli.main._adapter_supports_chat", return_value=False), \
                patch("getpass.getuser", return_value="docuser"), redirect_stderr(StringIO()):
            args.func(args)
            (forwarded,) = entrypoint.main.call_args.args
            effective = vars(serve_args.parse_args(direct, forwarded))
            defaults = vars(serve_args.parse_args(direct, ["--config", "example.yaml"]))
            second = serve_args.parse_args(direct, ["--config", "example.yaml", "--port", "8123"])

        engine = ast.parse((ROOT / "mstar/engine/accelerator_graph_runner.py").read_text())
        level = next(ast.literal_eval(s.value) for s in engine.body if isinstance(s, ast.Assign)
                     and ast.unparse(s.targets[0]) == "DEFAULT_COMPILE_LEVEL")
        values = {**vars(args), **effective}
        values["rust_frontend"] = args.rust_frontend  # accepted by the wrapper, never forwarded
        if args.compile_level is None:
            values["compile_level"] = f"MSTAR_COMPILE_LEVEL, else {level}"
        if args.config is None and Path(values["config"]).name == DEFAULT_CONFIGS[args.model]:
            values["config"] = "the model's default"
        values["upload_dir"] = values["upload_dir"].replace("docuser", "<user>")
        for launch in (values, defaults):
            launch["socket_path_prefix"] = (launch["socket_path_prefix"].replace("docuser", "<user>")
                                            .replace(str(launch["port"]), "<port>"))

        documented = documented_flags(page, "serve")
        self.assertEqual(documented, flag_defaults(serve, values), "mstar serve")
        overrides = documented_flags(page, "mstar-serve")
        self.assertLessEqual({k for k, v in overrides.items() if v == "—"}, documented.keys())
        documented.update(overrides)
        self.assertEqual(second.socket_path_prefix,
                         documented["--socket-path-prefix"].replace("<user>", "docuser").replace("<port>", "8123"))
        self.assertEqual({k: v for k, v in documented.items() if v != "—"}, flag_defaults(direct, defaults),
                         "mstar-serve")

    def test_model_hooks(self):
        # Both ways: every documented hook is a method of the base class, and every public method is documented.
        page = (REFERENCE / "model-hooks.mdx").read_text()
        model_part, node_part = page.split("{#node-hooks}")
        model = class_methods("mstar/model/base.py", {"Model"})["Model"]
        nodes = class_methods("mstar/model/submodule_base.py", {"NodeSubmodule", "ARNodeSubmodule"})
        node, ar = nodes["NodeSubmodule"], nodes["ARNodeSubmodule"]
        listed = re.compile(r"^- `(\w+)", re.M)
        self.assertEqual(set(listed.findall(model_part)), set(model), "Model hooks")
        self.assertEqual(set(listed.findall(node_part)), {*node, *ar} - HOOK_HELPERS, "NodeSubmodule hooks")
        # The note names the hooks each base leaves abstract.
        note = page.split("<Note>", 1)[1].split("</Note>", 1)[0]
        must = {cls: set(re.findall(r"`(\w+)`", text)) for cls, text in
                re.findall(r"\b[Aa]n? `(\w+)`(?: must implement| also) (.+?)(?:, and (?=an? )|\.)", note)}
        self.assertEqual(must["Model"], {name for name, abstract in model.items() if abstract})
        self.assertEqual(must["NodeSubmodule"], {name for name, abstract in node.items() if abstract})
        self.assertEqual(must["ARNodeSubmodule"],
                         {name for name, abstract in ar.items() if abstract} - must["NodeSubmodule"])

    def test_dynamo_flags(self):
        documented = {}
        for names, default, _ in table_rows((REFERENCE / "cli.mdx").read_text(), "dynamo"):
            if default == "—":
                continue  # an `mstar serve` option the worker doesn't take
            flags = [name.strip().strip("`") for name in names.split(",")]
            # One row can list several flags, with their defaults in the same order.
            defaults = default.replace("`", "").split(", ") if len(flags) > 1 else [default.replace("`", "")]
            documented.update(zip(flags, defaults, strict=True))
        code = dynamo_flags()
        self.assertEqual(documented.keys(), code.keys())
        for flag, default in code.items():
            if default is not None:
                with self.subTest(flag=flag):
                    self.assertEqual(documented[flag], f"{default:g}" if isinstance(default, float) else default)

    def test_http_routes(self):
        from scripts.ci.rust_source import served_routes

        self.assertEqual(documented_routes(), served_routes(ROOT / "rust/server/src/main.rs"), "Axum")
