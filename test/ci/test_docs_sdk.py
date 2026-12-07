"""Check the SDK reference against the public client package without importing it."""

import ast
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLIENT = ROOT / "mstar/client"


class SdkDocsTests(unittest.TestCase):
    def test_public_methods(self):
        page = (ROOT / "docs/mintlify/api.mdx").read_text()
        init = ast.parse((CLIENT / "__init__.py").read_text())
        exports = next(ast.literal_eval(stmt.value) for stmt in init.body
                       if isinstance(stmt, ast.Assign) and ast.unparse(stmt.targets[0]) == "__all__")
        for name in exports:
            with self.subTest(export=name):
                self.assertIn(f"`{name}`", page)

        methods = set()
        for source in CLIENT.rglob("*.py"):
            for cls in ast.parse(source.read_text()).body:
                if isinstance(cls, ast.ClassDef) and cls.name in exports:
                    methods.update((cls.name, fn.name) for fn in cls.body
                                   if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
                                   and not fn.name.startswith("_"))

        # Unqualified signatures are the calls on MStarClient. Qualifying
        # result methods distinguishes the three different to_numpy() calls.
        rows = re.findall(r"^\|\s*`(?:(\w+)\.)?(\w+)\([^`\n]*\)`\s*\|", page, re.M)
        self.assertSetEqual(methods, {(cls or "MStarClient", name) for cls, name in rows})
