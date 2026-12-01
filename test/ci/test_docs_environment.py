"""Compare the environment reference with runtime reads, including launcher-internal settings."""
import ast
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs/mintlify/environment_variables.mdx"
NAME = r"MSTAR_[A-Z0-9_]+"


def environment_keys(tree):
    """Key expressions in environment reads. Assignments and deletions are not reads."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr not in {"get", "getenv", "setdefault", "pop"}:
                continue
            if ast.unparse(node.func) in {"os.getenv", "os.environ.get", "os.environ.setdefault", "os.environ.pop"}:
                if node.args:
                    yield node.args[0]
                else:
                    yield from (kw.value for kw in node.keywords if kw.arg == "key")
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
            if isinstance(node.value, ast.Attribute) and ast.unparse(node.value) == "os.environ":
                yield node.slice
        elif isinstance(node, ast.Compare) and isinstance(node.ops[0], (ast.In, ast.NotIn)):
            if ast.unparse(node.comparators[0]) == "os.environ":
                yield node.left


def python_reads(root):
    reads = set()
    # Numeric settings, media limits and retired capture settings pass the name
    # to a helper. Match a literal call only if the helper reads that parameter.
    readers = set()
    calls = set()
    for path in root.rglob("*.py"):
        source = path.read_text()
        if "MSTAR_" not in source and "os.environ" not in source and "os.getenv" not in source:
            continue
        tree = ast.parse(source)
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

        for key in environment_keys(tree):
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
                if any(isinstance(key, ast.Name) and key.id == param for key in environment_keys(node)):
                    readers.add(node.name)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.args:
                first = node.args[0]
                if isinstance(first, ast.Constant) and isinstance(first.value, str):
                    if first.value.startswith("MSTAR_"):
                        calls.add((node.func.id, first.value))
    reads.update(name for func, name in calls if func in readers)
    return {name for name in reads if isinstance(name, str) and re.fullmatch(NAME, name)}


def rust_reads(root):
    names = set()
    for path in root.rglob("*.rs"):
        # Keep quoted strings (including URLs) while stripping comment examples.
        source = re.sub(r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*.*?\*/',
                        lambda m: "" if m[0].startswith("/") else m[0], path.read_text(), flags=re.S)
        names.update(re.findall(rf'\b(?:env|option_env)!\(\s*"({NAME})"\s*\)', source))
        constants = dict(re.findall(rf'\bconst (\w+)\s*:\s*&str\s*=\s*"({NAME})"', source))
        for literal, symbol in re.findall(rf'\benv::var(?:_os)?\(\s*(?:"({NAME})"|(\w+))\s*\)', source):
            if literal or symbol in constants:
                names.add(literal or constants[symbol])
    return names


class EnvironmentReferenceTests(unittest.TestCase):
    def test_environment_variables(self):
        page = PAGE.read_text()
        rows = set(re.findall(rf"^\|\s*`({NAME})`\s*\|", page, re.M))
        runtime = python_reads(ROOT / "mstar") | rust_reads(ROOT / "rust/server/src")
        self.assertEqual(runtime - rows, set(), "missing environment reference rows")

        # The reference also names ASR test inputs, a simulator switch, and
        # a timing switch in the Rust graph runtime. Check their actual readers.
        other = python_reads(ROOT / "test/asr") | python_reads(ROOT / "mstar_sim") | rust_reads(ROOT / "rust/src")
        mentioned = set(re.findall(rf"\b({NAME})\b(?!\*)", page))
        self.assertEqual(mentioned - runtime - other, set(), "documented variables without a reader")
