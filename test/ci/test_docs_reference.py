"""Check the published launcher and HTTP tables without importing the serving stack."""
import argparse
import ast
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
        # The launch banner asks the OpenAI adapters whether the model chats, which imports torch.
        with patch.dict(sys.modules, {"mstar.api_server.entrypoint": entrypoint}), \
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

    def test_http_routes(self):
        from scripts.ci.rust_source import served_routes

        self.assertEqual(documented_routes(), served_routes(ROOT / "rust/server/src/main.rs"), "Axum")
