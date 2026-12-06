"""Reading a serving config's YAML. Every place a server loads its config reads it here, so a mapping that names a key
twice fails the load: YAML keeps the last of the two, so an override block appended to a config with a second
``model_kwargs:`` would otherwise drop every key of the first without a word."""

from __future__ import annotations

import os

import yaml
from yaml.constructor import ConstructorError

_MERGE = "tag:yaml.org,2002:merge"


class _UniqueKeyLoader(yaml.SafeLoader):
    """`yaml.SafeLoader`, refusing a mapping that names a key twice. A ``<<`` merge may override what it merges."""

    def construct_mapping(self, node, deep=False):
        if isinstance(node, yaml.MappingNode):
            seen = {}
            for key_node, _ in node.value:
                if key_node.tag == _MERGE:
                    continue
                key = self.construct_object(key_node, deep=deep)
                try:
                    first = seen.setdefault(key, key_node)
                except TypeError:
                    continue  # unhashable: SafeLoader refuses it below
                if first is not key_node:
                    raise ConstructorError(
                        "while reading a mapping", node.start_mark,
                        f"found key {key!r} a second time (first at line {first.start_mark.line + 1}); YAML would "
                        "keep only the last, dropping what the first one set. Merge the two into one",
                        key_node.start_mark,
                    )
        return super().construct_mapping(node, deep=deep)


def load_config(path: str | os.PathLike) -> dict:
    """The serving config at ``path``; an empty file reads as ``{}``."""
    with open(path) as f:
        return yaml.load(f, Loader=_UniqueKeyLoader) or {}
