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
from mstar.cli.main import DEFAULT_CONFIGS, build_parser
from mstar.utils.socket_prefix import per_port_socket_prefix

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "docs/mintlify/reference"
ENTRYPOINT = ROOT / "mstar/api_server/entrypoint.py"


def table_rows(page, anchor):
    section = page.split("{#" + anchor + "}", 1)[1].split("\n## ", 1)[0]
    lines = iter(section.splitlines())
    next(line for line in lines if line.startswith("|"))
    next(lines)  # header separator
    for line in lines:
        if not line.startswith("|"):
            break
        yield [cell.strip() for cell in line.strip("|").split("|")]


def documented_flags(page, anchor):
    flags = {}
    for names, default, _ in table_rows(page, anchor):
        for name in names.split(","):
            flag = name.strip().strip("`")
            assert flag not in flags, f"duplicate {flag} in {anchor}"
            flags[flag] = default.replace("`", "")
    return flags


def direct_parser():
    """Rebuild the parser from main's argparse declarations. Importing main loads torch."""
    main = next(fn for fn in ast.parse(ENTRYPOINT.read_text()).body if isinstance(fn, ast.FunctionDef)
                and fn.name == "main")
    constructor = next(stmt.value for stmt in main.body if isinstance(stmt, ast.Assign)
                       and ast.unparse(stmt.targets[0]) == "parser")
    assert ast.unparse(constructor.func) == "argparse.ArgumentParser"
    parser = argparse.ArgumentParser(**{kw.arg: ast.literal_eval(kw.value) for kw in constructor.keywords})
    for stmt in main.body:
        if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
            continue
        call = stmt.value
        if ast.unparse(call.func) == "parser.add_argument":
            kwargs = {}
            for kw in call.keywords:
                if kw.arg == "type":
                    kwargs["type"] = {"int": int, "float": float, "str": str}[ast.unparse(kw.value)]
                elif kw.arg != "help":
                    kwargs[kw.arg] = ast.literal_eval(kw.value)
            parser.add_argument(*(ast.literal_eval(arg) for arg in call.args), **kwargs)
        elif ast.unparse(call.func) == "parser.set_defaults":
            parser.set_defaults(**{kw.arg: ast.literal_eval(kw.value) for kw in call.keywords})
    return parser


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
        }[action.dest]
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value) if value != "" else "empty"


def flag_defaults(parser, values):
    return {flag: default_text(action, values.get(action.dest))
            for action in parser._actions for flag in action.option_strings or [action.dest]}


def python_routes(path, receiver, routers=None):
    """Read FastAPI route registrations and the prefixes of mounted routers."""
    tree = ast.parse(path.read_text())
    prefix = ""
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and ast.unparse(stmt.targets[0]) == receiver:
            prefix = next((ast.literal_eval(kw.value) for kw in stmt.value.keywords if kw.arg == "prefix"), "")
    http_methods = {"get", "post", "put", "patch", "delete", "head", "options", "trace"}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if not isinstance(node.func.value, ast.Name) or node.func.value.id != receiver:
            continue
        method = node.func.attr
        if method == "include_router":
            mount = next((ast.literal_eval(kw.value) for kw in node.keywords if kw.arg == "prefix"), "")
            for verb, route in routers[ast.unparse(node.args[0])]:
                yield verb, prefix + mount + route
        elif method in http_methods or method in {"websocket", "add_api_websocket_route"}:
            verb = "WS" if method in {"websocket", "add_api_websocket_route"} else method.upper()
            yield verb, prefix + ast.literal_eval(node.args[0])
        elif method in {"api_route", "add_api_route"}:
            methods = next((ast.literal_eval(kw.value) for kw in node.keywords if kw.arg == "methods"), ["GET"])
            for verb in methods:
                yield verb.upper(), prefix + ast.literal_eval(node.args[0])


def rust_routes():
    source = (ROOT / "rust/server/src/main.rs").read_text().split("#[cfg(test)]")[0]
    source = re.sub(r"(?m)^\s*//[^\n]*", "", source)
    routers = {}
    for name, chain in re.findall(r"let (\w+) = Router::new\(\)(.*?);", source, re.S):
        routes = set()
        for merged in re.findall(r"\.merge\((\w+)\)", chain):
            routes.update(routers[merged])
        for call in re.split(r"\.route\s*\(", chain)[1:]:
            route = re.match(r'\s*"([^"]+)"\s*,\s*(\w+)\s*\(', call)
            assert route, f"unrecognized Axum route: {call[:100]}"
            path, method = route.groups()
            # Axum registers its WebSocket upgrade handlers with any().
            routes.add(("WS" if method == "any" else method.upper(), path))
            for method in re.findall(r"\.(get|post|put|patch|delete|head|options|trace)\s*\(", call):
                routes.add((method.upper(), path))
        routers[name] = routes
    return routers["app"]


class ReferenceTests(unittest.TestCase):
    maxDiff = None

    def test_cli_flags_and_defaults(self):
        page = (REFERENCE / "cli.mdx").read_text()
        launcher = build_parser()
        serve = next(a for a in launcher._actions if isinstance(a, argparse._SubParsersAction)).choices["serve"]
        direct = direct_parser()
        defaults = vars(direct.parse_args(["--config", "example.yaml"]))

        # Run the wrapper up to its handoff. This exercises the fallback paths for
        # --config, --timeout, --upload-dir and transport without starting a server.
        entrypoint = Mock()
        args = launcher.parse_args(["serve", "kokoro"])
        with patch.dict(sys.modules, {"mstar.api_server.entrypoint": entrypoint}), \
                patch("getpass.getuser", return_value="docuser"), redirect_stderr(StringIO()):
            args.func(args)
            (forwarded,) = entrypoint.main.call_args.args
            effective = vars(direct.parse_args(forwarded))
            if defaults["socket_path_prefix"] is None:
                defaults["socket_path_prefix"] = per_port_socket_prefix(defaults["port"])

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
        self.assertEqual({k: v for k, v in documented.items() if v != "—"}, flag_defaults(direct, defaults),
                         "mstar-serve")

    def test_http_routes(self):
        rows = table_rows((REFERENCE / "http-api.mdx").read_text(), "routes")
        documented = {(method.strip("`"), path.strip("`")) for method, path, *_ in rows}
        openai = set(python_routes(ENTRYPOINT.parent / "openai/router.py", "router"))
        self.assertEqual(documented, set(python_routes(ENTRYPOINT, "app", {"openai_router": openai})), "FastAPI")
        self.assertEqual(documented, rust_routes(), "Axum")
