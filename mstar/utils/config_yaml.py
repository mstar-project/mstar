"""Reading a serving config's YAML. Every place a server loads its config reads it here, so a mapping that names a key
twice fails the load: YAML keeps the last of the two, so an override block appended to a config with a second
``model_kwargs:`` would otherwise drop every key of the first without a word."""

from __future__ import annotations

import os

import yaml
from yaml.constructor import ConstructorError

_MERGE = "tag:yaml.org,2002:merge"


class _UniqueKeyLoader(yaml.SafeLoader):
    """`yaml.SafeLoader`, refusing a mapping that names a key twice. It reads the composed document, before a ``<<``
    merge copies the keys it merges into the mapping that names it, so a merge may override what it merges, however
    deep the merges nest."""

    def get_single_data(self):
        node = self.get_single_node()
        if node is None:
            return None
        self._refuse_repeated_keys(node)
        return self.construct_document(node)

    def _refuse_repeated_keys(self, root) -> None:
        pending, visited = [root], set()
        while pending:
            node = pending.pop()
            if id(node) in visited:  # an alias names a node again
                continue
            visited.add(id(node))
            if isinstance(node, yaml.SequenceNode):
                pending.extend(node.value)
            if not isinstance(node, yaml.MappingNode):
                continue
            seen = {}
            for key_node, value_node in node.value:
                pending.append(value_node)
                if key_node.tag == _MERGE or not isinstance(key_node, yaml.ScalarNode):
                    continue
                key = self.construct_object(key_node)
                first = seen.setdefault(key, key_node)
                if first is not key_node:
                    raise ConstructorError(
                        "while reading a mapping", node.start_mark,
                        f"found key {key!r} a second time (first at line {first.start_mark.line + 1}); YAML would "
                        "keep only the last, dropping what the first one set. Merge the two into one",
                        key_node.start_mark,
                    )


def load_config(path: str | os.PathLike) -> dict:
    """The serving config at ``path``; an empty file reads as ``{}``."""
    with open(path) as f:
        return yaml.load(f, Loader=_UniqueKeyLoader) or {}
