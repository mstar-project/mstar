"""Compare the environment reference with runtime reads, including launcher-internal settings."""
import ast
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs/mintlify/environment_variables.mdx"
NAME = r"MSTAR_[A-Z0-9_]+"


def os_imports(tree):
    names = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "os":
            for alias in node.names:
                names[alias.asname or alias.name] = "os." + alias.name
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "os":
                    names[alias.asname or "os"] = "os"
    return names


def qualified_name(node, imports):
    if isinstance(node, ast.Name):
        return imports.get(node.id, "")
    if isinstance(node, ast.Attribute):
        return qualified_name(node.value, imports) + "." + node.attr
    return ""


def environment_keys(tree, imports):
    """Key expressions in environment reads. Assignments and deletions are not reads."""
    readers = {"os.getenv", "os.environ.get", "os.environ.setdefault", "os.environ.pop"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and qualified_name(node.func, imports) in readers:
            if node.args:
                yield node.args[0]
            else:
                yield from (kw.value for kw in node.keywords if kw.arg == "key")
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
            if qualified_name(node.value, imports) == "os.environ":
                yield node.slice
        elif isinstance(node, ast.Compare) and isinstance(node.ops[0], (ast.In, ast.NotIn)):
            if qualified_name(node.comparators[0], imports) == "os.environ":
                yield node.left


def python_reads(root):
    reads = set()
    # Numeric settings, media limits and retired capture settings pass the name
    # to a helper. Match a literal call only if the helper reads that parameter.
    readers = set()
    calls = set()
    for path in root.rglob("*.py"):
        source = path.read_text()
        if "MSTAR_" not in source and "environ" not in source and "getenv" not in source:
            continue
        tree = ast.parse(source)
        imports = os_imports(tree)
        constants = {}
        for node in tree.body:
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, ast.AnnAssign):
                targets = [node.target]
            else:
                continue
            if isinstance(node.value, ast.Constant):
                value = node.value.value
            elif isinstance(node.value, ast.Dict):
                value = {v.value for v in node.value.values if isinstance(v, ast.Constant) and isinstance(v.value, str)}
            else:
                continue
            constants.update((t.id, value) for t in targets if isinstance(t, ast.Name))

        for key in environment_keys(tree, imports):
            if isinstance(key, ast.Constant):
                reads.add(key.value)
            elif isinstance(key, ast.Name):
                value = constants.get(key.id)
                if isinstance(value, str):
                    reads.add(value)
            elif isinstance(key, ast.Subscript) and isinstance(key.value, ast.Name):
                # The config's KNOBS table maps a setting to its environment override.
                mapping = constants.get(key.value.id)
                if isinstance(mapping, set):
                    reads.update(mapping)

        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.args.args:
                param = node.args.args[0].arg
                if any(isinstance(key, ast.Name) and key.id == param for key in environment_keys(node, imports)):
                    readers.add(node.name)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.args:
                first = node.args[0]
                if isinstance(first, ast.Constant) and isinstance(first.value, str):
                    if first.value.startswith("MSTAR_"):
                        calls.add((node.func.id, first.value))
    reads.update(name for func, name in calls if func in readers)
    return {name for name in reads if isinstance(name, str) and re.fullmatch(NAME, name)}


def rust_env_imports(node, prefix=""):
    """Expand Rust use trees, including grouped and renamed imports."""
    if node.type == "scoped_use_list":
        prefix += node.child_by_field_name("path").text.decode() + "::"
        node = node.child_by_field_name("list")
    if node.type == "use_list":
        for child in node.named_children:
            yield from rust_env_imports(child, prefix)
        return
    if node.type == "use_as_clause":
        alias = node.child_by_field_name("alias").text.decode()
        node = node.child_by_field_name("path")
    else:
        alias = None
    path = (prefix + node.text.decode()).removesuffix("::self").removeprefix("::")
    if path == "std::env::*":
        yield from (("std::env::" + name, name) for name in ("var", "var_os"))
    elif path in {"std::env", "std::env::var", "std::env::var_os"}:
        yield path, alias or path.split("::")[-1]


def rust_reads(root):
    from tree_sitter import Parser

    from scripts.ci.rust_source import RUST, captures

    parser = Parser(RUST)
    names = set()
    for path in root.rglob("*.rs"):
        raw = path.read_bytes()
        if b"MSTAR_" not in raw:
            continue
        tree = parser.parse(raw)
        readers = {"std::env::var", "std::env::var_os"}
        for use in captures(tree.root_node, "(use_declaration argument: (_) @use)", "use"):
            for name, alias in rust_env_imports(use):
                if name == "std::env":
                    readers.update({alias + "::var", alias + "::var_os"})
                else:
                    readers.add(alias)
        # Keep quoted strings (including URLs) while stripping comment examples.
        source = re.sub(r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*.*?\*/',
                        lambda m: "" if m[0].startswith("/") else m[0], raw.decode(), flags=re.S)
        names.update(re.findall(rf'\b(?:env|option_env)!\(\s*"({NAME})"\s*\)', source))
        constants = dict(re.findall(rf'\bconst (\w+)\s*:\s*&str\s*=\s*"({NAME})"', source))
        functions = "|".join(re.escape(reader) for reader in readers)
        read = rf'(?<![\w:])(?:::)?(?:{functions})\s*\(\s*(?:"({NAME})"|(\w+))\s*\)'
        for literal, symbol in re.findall(read, source):
            if literal or symbol in constants:
                names.add(literal or constants[symbol])
    return names


class EnvironmentReferenceTests(unittest.TestCase):
    def test_environment_variables(self):
        page = PAGE.read_text()
        rows = set(re.findall(rf"^\|\s*`({NAME})`\s*\|", page, re.M))
        runtime = python_reads(ROOT / "mstar") | rust_reads(ROOT / "rust/server/src") | rust_reads(ROOT / "rust/src")
        self.assertEqual(runtime - rows, set(), "missing environment reference rows")

        # The reference also names ASR test inputs and a simulator switch.
        other = python_reads(ROOT / "test/asr") | python_reads(ROOT / "mstar_sim")
        mentioned = set(re.findall(rf"\b({NAME})\b(?!\*)", page))
        self.assertEqual(mentioned - runtime - other, set(), "documented variables without a reader")
