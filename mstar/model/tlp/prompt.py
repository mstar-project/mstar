"""Exact prompt rendering & discrete-ID encoding matching ``sdm.models.kumo.tlp``."""

from __future__ import annotations

import re
import string
from collections.abc import Callable, Iterator, Mapping
from typing import Any

import numpy as np
from jinja2 import Environment, StrictUndefined, Template, UndefinedError

_MISSING = "?"
_SEPARATOR = "<|tlp_content|>"

_SOFT_TOKEN_PLACEHOLDER = re.compile(r"<\$(\w+)\$>")
_SOFT_TOKEN_START, _SOFT_TOKEN_END = "\ue000", "\ue001"
_SOFT_TOKEN = re.compile(f"{_SOFT_TOKEN_START}(\\w+){_SOFT_TOKEN_END}")
_REMOVE_DELIMITERS = str.maketrans("", "", _SOFT_TOKEN_START + _SOFT_TOKEN_END)


def _literal(value: Any) -> str:
    return str(value).translate(_REMOVE_DELIMITERS)


_JINJA_ENV = Environment(
    undefined=StrictUndefined,
    keep_trailing_newline=True,
    finalize=_literal,
)


class SoftTemplate:
    """Jinja template whose ``<$name$>`` slots map to discrete virtual token IDs."""

    def __init__(self, template: str) -> None:
        self.template: Template = _JINJA_ENV.from_string(
            _SOFT_TOKEN_PLACEHOLDER.sub(
                f"{_SOFT_TOKEN_START}\\1{_SOFT_TOKEN_END}", template
            )
        )

    def encode_ids(
        self,
        tokenize_text: Callable[[str], list[int]],
        text_values: dict[str, Any],
        soft_ids: Mapping[str, tuple[int, ...] | list[int]],
    ) -> list[int]:
        try:
            text = self.template.render(text_values)
        except UndefinedError as exc:
            raise KeyError(f"Missing value in TLP prompt: {exc}") from exc
        ids: list[int] = []
        for run, name in _split_soft_tokens(text):
            if run:
                ids.extend(tokenize_text(run))
            if name is not None:
                slot = soft_ids.get(name)
                if slot is None:
                    raise KeyError(f"Missing virtual IDs for soft token {name!r}")
                ids.extend(slot)
        return ids


def _split_soft_tokens(text: str) -> Iterator[tuple[str, str | None]]:
    end = 0
    for match in _SOFT_TOKEN.finditer(text):
        yield text[end : match.start()], match.group(1)
        end = match.end()
    yield text[end:], None


PROMPT_PREFIX_TEMPLATE = SoftTemplate(
    "Table:{% if table_description and table_description.strip() %}"
    " {{ table_description.strip() }}{% endif %}<$table$>\n"
    "Columns ({{ num_rows }} context rows):"
    "{% for c in columns %} {{ c.name }} ({{ c.stype }})"
    "{% if c.description %}: {{ c.description.strip() }}{% endif %}"
    "<$col$>{% endfor %}"
)

PROMPT_SUFFIX_TEMPLATE = SoftTemplate(
    "{% if query_description and query_description.strip() %}"
    " Query description: {{ query_description.strip() }}\n{% endif %}"
    "{{ row }}\n"
    "Predict {{ target }} (options: {{ options }}):"
    " Statistical verdict:<$verdict$>"
    " The statistical verdict comes from the context rows; where the text "
    "says that outcomes changed after them, apply that change to the verdict."
    " Instructions: weigh the listed options against the row, then answer "
    "directly - after {{ target }}= write only the letter of your chosen "
    "option."
)


def split_chat_wrapper(tokenizer) -> tuple[str, str]:
    """Return ``(user_start, reply_start)`` from the tokenizer's chat template."""
    rendered = str(
        tokenizer.apply_chat_template(
            conversation=[{"role": "user", "content": _SEPARATOR}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )
    user_start, sep, reply_start = rendered.partition(_SEPARATOR)
    if not sep:
        raise ValueError("Chat template did not preserve content separator")
    return user_start, reply_start


def option_token_ids(tokenizer, max_classes: int = 8) -> list[int]:
    """Single-token IDs for ``' A'``, ``' B'``, ..., up to ``max_classes``."""
    letters = string.ascii_uppercase[:max_classes]
    encoded = tokenizer([f" {c}" for c in letters], add_special_tokens=False)["input_ids"]
    if any(len(ids) != 1 for ids in encoded):
        raise ValueError("Expected each option (' A', ' B', ...) to encode as one token")
    return [ids[0] for ids in encoded]


def format_number(value: float) -> str:
    if not np.isfinite(value):
        return _MISSING
    return np.format_float_positional(
        value,
        precision=4,
        unique=True,
        fractional=False,
        trim="-",
    )


def compute_percentiles(context: np.ndarray, query: np.ndarray) -> np.ndarray:
    """``context``: ``[D, R_context]`` sorted ascending; ``query``: ``[R_query, D]``."""
    out = np.full(query.shape, -1, dtype=np.int64)
    for i, (column, values) in enumerate(zip(context, query.T, strict=True)):
        column = column[np.isfinite(column)]
        if column.size == 0:
            continue
        finite = np.isfinite(values)
        below = np.searchsorted(column, values[finite], side="left") / column.size
        out[finite, i] = np.clip(np.round(100.0 * below), 0, 99)
    return out


def render_rows_from_sdm(x_query, context_sorted: np.ndarray, feature_columns: list[str]) -> list[str]:
    """Exact match to ``sdm.models.kumo.tlp.model._render_rows``."""
    numerical = x_query.numerical.double().cpu().numpy()
    percentiles = compute_percentiles(context=context_sorted, query=numerical)
    cells: dict[str, list[str]] = {}
    for name, values, ranks in zip(
        x_query.numerical_columns,
        numerical.T.tolist(),
        percentiles.T.tolist(),
        strict=True,
    ):
        cells[name] = [
            f" {name}={format_number(value)}" + (f" (p{rank})" if rank >= 0 else "")
            for value, rank in zip(values, ranks, strict=True)
        ]
    for name, code, categories in zip(
        x_query.categorical_columns,
        x_query.categorical.code.T.tolist(),
        x_query.categorical.categories,
        strict=True,
    ):
        values = [str(v) or _MISSING for v in categories.tolist()]
        cells[name] = [f" {name}={values[c] if c >= 0 else _MISSING}" for c in code]
    return [
        " Query row:" + "".join(cells[name][i] for name in feature_columns)
        for i in range(x_query.size(0))
    ]


def build_table_summary(
    x_context,
    y_context,
    *,
    max_classes: int = 8,
    description: str | None = None,
    column_descriptions: Mapping[str, str] | None = None,
    class_descriptions: Mapping[str, str] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Exact match to ``KumoLabsTLP._table_summary``."""
    categories, *_ = y_context.categorical.categories
    classes = [str(c) for c in categories.tolist()]
    if len(classes) > max_classes:
        raise ValueError(f"TLP supports at most {max_classes} classes (got {len(classes)})")
    target, *_ = y_context.categorical_columns
    column_descriptions = column_descriptions or {}
    class_descriptions = class_descriptions or {}
    rank = {name: i for i, name in enumerate(column_descriptions)}
    stypes = {**x_context.stypes, **y_context.stypes}
    features = sorted(x_context.stypes, key=lambda name: rank.get(name, len(rank)))

    code = y_context.categorical.code.squeeze(-1) + 1
    counts = code.bincount(minlength=len(classes) + 1)[1:]
    shares = (counts / y_context.size(0)).tolist()
    letters = string.ascii_uppercase[:max_classes]
    options = []
    for letter, value, share in zip(letters, classes, shares, strict=False):
        desc = class_descriptions.get(value)
        desc_s = f" ({desc!s})" if desc else ""
        options.append(f"{letter}={value}{desc_s} ({share:.0%})")

    summary = {
        "table_description": description,
        "num_rows": x_context.size(0),
        "target": target,
        "columns": [
            {
                "name": name,
                "stype": stypes[name],
                "description": column_descriptions.get(name),
            }
            for name in [*features, target]
        ],
        "options": " ".join(options),
    }
    return classes, summary
