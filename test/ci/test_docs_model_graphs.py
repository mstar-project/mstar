"""Check each model graph figure on the recipe pages and Worked examples against its model's code and configs.

The figures are hand-written, so a renamed node or walk, or state a node starts keeping, would otherwise leave
them wrong. These checks read the code without importing it: a figure's nodes must be graph nodes or config
node names of the model, its walks names the model's code has, and its keeps must agree with the state the
model declares wherever that can be read statically.
"""

import ast
import functools
import json
import re
import unittest
from pathlib import Path
from typing import NamedTuple

import yaml

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "docs/mintlify"
MODEL = ROOT / "mstar/model"
FIGURE = re.compile(r"<ModelGraphFigure\b(.*?)/>", re.S)
DECLARATIONS = ("Array", "Value", "Sampler")


def js_literal(text):
    """A figure's nodes or edges, a JSX array literal with bare keys, as Python data."""
    text = re.sub(r"([{,]\s*)(\w+):", r'\1"\2":', text)
    return json.loads(re.sub(r",(\s*[\]}])", r"\1", text))


def figures(text):
    """Each figure's ``(nodes, edges)``."""
    for match in FIGURE.finditer(text):
        body = match.group(1)
        nodes = re.search(r"nodes=\{(\[.*?\])\}\s*(?:edges=|$)", body, re.S)
        edges = re.search(r"edges=\{(\[.*?\])\}\s*$", body, re.S)
        yield js_literal(nodes.group(1)), js_literal(edges.group(1)) if edges else []


def registry():
    """Registry key to model package, from mstar/model/registry.py run without its imports."""
    tree = ast.parse((MODEL / "registry.py").read_text())
    tree.body = [stmt for stmt in tree.body if not isinstance(stmt, (ast.Import, ast.ImportFrom))]
    scope = {"Model": object}
    exec(compile(tree, "registry.py", "exec"), scope)
    return {key: module.split(".")[2] for key, (module, _) in scope["MODEL_REGISTRY"].items()}


@functools.cache
def media_walk_names():
    """multimodal.media_walk_names, the walks a scaffold model builds from its media encoders."""
    tree = ast.parse((MODEL / "multimodal.py").read_text())
    tree.body = [fn for fn in tree.body
                 if isinstance(fn, ast.FunctionDef) and fn.name in ("media_walk_name", "media_walk_names")]
    scope = {"Sequence": list, "MediaEncoder": object}
    exec(compile(tree, "multimodal.py", "exec"), scope)
    return scope["media_walk_names"]


def call_name(call):
    return call.func.id if isinstance(call.func, ast.Name) else getattr(call.func, "attr", None)


class FileFacts(NamedTuple):
    strings: set
    consts: dict  # NAME = "constant" assignments
    calls: list  # GraphNode and MediaEncoder calls
    declare_state: list
    imports: list  # absolute module names, relative ones resolved


@functools.cache
def file_facts(path):
    """What the checks read from one module, in one pass over it."""
    # the package a relative import starts from: the module's own, or the package an __init__ is
    package = list(path.relative_to(ROOT).with_suffix("").parts)[:-1]
    facts = FileFacts(set(), {}, [], [], [])
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            facts.strings.add(node.value)
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            facts.consts.update((t.id, node.value.value) for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.Call) and call_name(node) in ("GraphNode", "MediaEncoder"):
            facts.calls.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name == "declare_state":
            facts.declare_state.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name == "get_graph_walk_graphs":
            # walks keyed as dict(prefill=..., decode=...)
            facts.strings.update(kw.arg for call in ast.walk(node) if isinstance(call, ast.Call)
                                 and call_name(call) == "dict" for kw in call.keywords if kw.arg)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                base = ".".join([*package[: len(package) - node.level + 1], *filter(None, [base])])
            facts.imports.extend([base, *(f"{base}.{alias.name}" for alias in node.names)])
        elif isinstance(node, ast.Import):
            facts.imports.extend(alias.name for alias in node.names)
    return facts


def module_file(name):
    path = ROOT / name.replace(".", "/")
    return next((f for f in (path.with_suffix(".py"), path / "__init__.py") if f.is_file()), None)


@functools.cache
def model_files(package):
    """The package's modules and every mstar.model module they import, transitively, without tests."""
    todo = [f for f in (MODEL / package).rglob("*.py") if "tests" not in f.parts]
    seen = set()
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        for name in file_facts(path).imports:
            target = module_file(name) if name.startswith("mstar.model") else None
            if target and "tests" not in target.parts:
                todo.append(target)
    return frozenset(seen)


class ModelCode:
    """What the figures are checked against, read from a model's modules."""

    def __init__(self, files):
        facts = [file_facts(path) for path in files]
        consts = {}
        self.strings = set()
        for fact in facts:
            self.strings |= fact.strings
            consts.update(fact.consts)

        def value(expr):
            if isinstance(expr, ast.Constant):
                return expr.value
            name = expr.id if isinstance(expr, ast.Name) else expr.attr if isinstance(expr, ast.Attribute) else None
            return consts.get(name)

        self.nodes, encoders = set(), []
        # node name to the kinds of state declare_state declares on it; "helper" where it passes the name to a
        # function that may declare some. unresolved: a declaration whose nodes can't be read statically.
        self.declared, self.unresolved = {}, False
        for fact in facts:
            for call in fact.calls:
                kwargs = {kw.arg: kw.value for kw in call.keywords}
                if call_name(call) == "GraphNode":
                    self.nodes.add(value(kwargs["name"]) if "name" in kwargs else value(call.args[0]))
                else:
                    name, node = ([value(a) for a in call.args] + [None, None])[:2]
                    name = value(kwargs["name"]) if "name" in kwargs else name
                    self.nodes.add(value(kwargs["node"]) if "node" in kwargs else node)
                    walk = value(kwargs["walk"]) if "walk" in kwargs else None
                    encoders.append(type("MediaEncoder", (), {"name": name, "walk": walk}))
            for fn in fact.declare_state:
                self._declarations(fn, value)
        self.walks = self.strings | set(media_walk_names()(encoders))

    def _declarations(self, fn, value):
        for call in (n for n in ast.walk(fn) if isinstance(n, ast.Call)):
            func = getattr(call.func, "id", None)
            kwargs = {kw.arg: kw.value for kw in call.keywords}
            if func in DECLARATIONS:
                # an array of max_len=0 holds a step's tokens only
                if func == "Array" and isinstance(kwargs.get("max_len"), ast.Constant) and kwargs["max_len"].value == 0:
                    continue
                nodes = kwargs.get("nodes")
                names = [value(e) for e in nodes.elts] if isinstance(nodes, (ast.Set, ast.Tuple, ast.List)) else [None]
                if None in names:
                    self.unresolved = True
                for name in filter(None, names):
                    self.declared.setdefault(name, []).append(func)
            else:
                for arg in [*call.args, *kwargs.values()]:
                    if isinstance(value(arg), str):
                        self.declared.setdefault(value(arg), []).append("helper")


class ModelGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = registry()
        cls.configs = {}
        for path in (ROOT / "configs").glob("*.yaml"):
            config = yaml.safe_load(path.read_text())
            if isinstance(config, dict) and config.get("model") in cls.registry:
                cls.configs[path.name] = config
        cls.code = {}

    def model_code(self, packages):
        key = frozenset(packages)
        if key not in self.code:
            self.code[key] = ModelCode(set().union(*(model_files(p) for p in packages)))
        return self.code[key]

    def sections(self):
        """``(where, text, packages)`` per page, or per section of Worked examples, with its figures."""
        for page in sorted((SITE / "models").glob("*.mdx")):
            text = page.read_text()
            files = re.findall(r'"file": "([\w.-]+\.yaml)"', text) + re.findall(r"configs/([\w.-]+\.yaml)", text)
            packages = {self.registry[self.configs[f]["model"]] for f in files if f in self.configs}
            yield page.relative_to(SITE).as_posix(), text, packages
        for section in re.split(r"^(?=## )", (SITE / "contributing/worked-examples.mdx").read_text(), flags=re.M):
            heading = section.splitlines()[0]
            yield f"contributing/worked-examples: {heading}", section, set(re.findall(r"mstar/model/(\w+)/", section))

    def test_figures_match_their_models(self):
        checked = 0
        for where, text, packages in self.sections():
            page_figures = list(figures(text))
            if not page_figures:
                continue
            with self.subTest(where=where):
                self.assertTrue(packages, "no model found for these figures: name a config or link the model's code")
            if not packages:
                continue
            code = self.model_code(packages)
            config_nodes = {node for name, config in self.configs.items() if self.registry[config["model"]] in packages
                            for group in config.get("node_groups") or [] for node in group.get("node_names", [])}
            shown_keeping = {node["name"] for nodes, _ in page_figures for node in nodes if node.get("keeps")}
            for nodes, edges in page_figures:
                checked += 1
                names = {node["name"] for node in nodes}
                for edge in edges:
                    with self.subTest(where=where, edge=edge):
                        self.assertLessEqual({edge["from"], edge["to"]}, names)
                for node in nodes:
                    with self.subTest(where=where, node=node["name"]):
                        self.check_node(node, code, config_nodes, shown_keeping)
        self.assertGreaterEqual(checked, 45, "figures went unchecked")

    def check_node(self, node, code, config_nodes, shown_keeping):
        name, keeps = node["name"], node.get("keeps", [])
        self.assertTrue(name in code.nodes | config_nodes, f"{name} is not a graph node or config node name of the model")
        for walk in node.get("walks", []):
            if "name" in walk:
                self.assertTrue(walk["name"] in code.walks, f"{walk['name']} is not a walk name in the model's code")
        declared = code.declared.get(name, [])
        kinds = set(declared) - {"helper"}
        if kinds:
            self.assertIn(name, shown_keeping, f"declares {sorted(declared)} but no figure shows it keeping any")
        if keeps and not code.unresolved:
            says_sampler = any("sampler" in item for item in keeps)
            self.assertEqual(says_sampler, "Sampler" in kinds, f"keeps {keeps}; declares {sorted(declared)}")
            self.assertTrue(declared, f"keeps {keeps} but declares no state")
        if keeps:
            # one entry each for its arrays and its samplers, and one per other declared value
            least = ("Array" in kinds) + ("Sampler" in kinds) + declared.count("Value")
            self.assertGreaterEqual(len(keeps), least, f"keeps {keeps}; declares {sorted(declared)}")


if __name__ == "__main__":
    unittest.main()
