"""Single ``sdm`` boundary for TLP tabular intake and tensor reconstruction.

Converts raw user-supplied table dicts into plain PyTorch tensors + JSON-safe
schema metadata once on the data worker, and reconstructs on-device
``sdm.TableTensor`` views inside ``tabular_encoder`` without pickling,
``pandas``, or host-device syncs on the GPU worker.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor

from mstar.model.tlp.prompt import build_table_summary, render_rows

_SUPPORTED_STYPES = frozenset({"numerical", "categorical"})


@dataclass
class PreparedTable:
    """Pure-tensor + pure-Python table bundle crossing the M* graph edge."""

    x_ctx_num: Tensor   # [R_ctx, D_num] float32
    x_ctx_cat: Tensor   # [R_ctx, D_cat] int64
    y_ctx_cat: Tensor   # [R_ctx, 1] int64
    x_qry_num: Tensor   # [1, D_num] float32
    x_qry_cat: Tensor   # [1, D_cat] int64
    schema: dict[str, Any]
    context_key: str
    classes: list[str]
    summary: dict[str, Any]
    row_text: str


def _serialize_categories(categories) -> list[dict[str, Any]]:
    """Serialize ``sdm.CategoricalTensor.categories`` into JSON-safe descriptors."""
    from sdm.tensor.string import StringTensor

    out: list[dict[str, Any]] = []
    for cat in categories:
        if isinstance(cat, StringTensor):
            out.append({"kind": "str", "values": [str(v) for v in cat.tolist()]})
        else:
            out.append({
                "kind": "tensor",
                "dtype": str(cat.dtype).removeprefix("torch."),
                "values": cat.cpu().tolist(),
            })
    return out


def _deserialize_categories(specs: list[dict[str, Any]], device: torch.device):
    """Rebuild ``sdm.CategoricalTensor.categories`` on ``device``."""
    import sdm

    cats = []
    for spec in specs:
        if spec["kind"] == "str":
            cats.append(sdm.StringTensor.from_list(spec["values"]).to(device))
        else:
            dtype = getattr(torch, spec["dtype"])
            cats.append(torch.tensor(spec["values"], dtype=dtype, device=device))
    return cats


def _align_query_categories(
    ctx_cat_specs: list[dict[str, Any]],
    raw_qry_codes: Tensor,
    raw_qry_specs: list[dict[str, Any]],
    *,
    col_names: list[str] | None = None,
) -> tuple[Tensor, list[dict[str, Any]] | None]:
    """Code a 1-row query's categorical columns against ``x_context``'s category vocabularies.

    When every query category value was seen in context (or is missing), returns
    ``x_qry_categories=None`` (reusing ``x_ctx_categories``) so all rows of the same
    table share one ``TLPEncoderSubmodule`` batch key. Unseen values are appended to
    that column's vocabulary and return an explicit ``x_qry_categories`` list.
    Raises ``ValueError`` (HTTP 400) if a query value's type cannot match the context
    column's category storage (e.g. a string in an int categorical column).
    """
    aligned_codes: list[int] = []
    qry_specs: list[dict[str, Any]] = []
    has_unseen = False

    for j, ctx_spec in enumerate(ctx_cat_specs):
        code = int(raw_qry_codes[0, j].item())
        if code < 0:
            aligned_codes.append(-1)
            qry_specs.append(ctx_spec)
            continue
        qry_spec = raw_qry_specs[j]
        val = qry_spec["values"][code]
        col_label = col_names[j] if col_names is not None else f"index {j}"
        if ctx_spec["kind"] != qry_spec["kind"]:
            raise ValueError(
                f"x_query categorical column {col_label!r} has value {val!r} "
                f"(kind={qry_spec['kind']}), expected {ctx_spec['kind']}"
            )
        ctx_dtype = None
        if ctx_spec["kind"] == "tensor":
            ctx_dtype = getattr(torch, ctx_spec["dtype"])
            qry_dtype = getattr(torch, qry_spec["dtype"])
            if (ctx_dtype == torch.bool) != (qry_dtype == torch.bool):
                raise ValueError(
                    f"x_query categorical column {col_label!r} has value {val!r} "
                    f"(dtype={qry_spec['dtype']}), expected {ctx_spec['dtype']}"
                )
            if not ctx_dtype.is_floating_point and qry_dtype.is_floating_point:
                raise ValueError(
                    f"x_query categorical column {col_label!r} has non-integer value {val!r} "
                    f"(dtype={qry_spec['dtype']}), expected {ctx_spec['dtype']}"
                )
        ctx_vals = ctx_spec["values"]
        try:
            pos = ctx_vals.index(val)
            aligned_codes.append(pos)
            qry_specs.append(ctx_spec)
        except ValueError:
            has_unseen = True
            new_vals = [*ctx_vals, val]
            if ctx_dtype is not None:
                try:
                    torch.tensor(new_vals, dtype=ctx_dtype)
                except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
                    raise ValueError(
                        f"x_query categorical column {col_label!r} value {val!r} is incompatible "
                        f"with context dtype {ctx_spec['dtype']}"
                    ) from exc
            aligned_codes.append(len(ctx_vals))
            qry_specs.append({**ctx_spec, "values": new_vals})

    return torch.tensor([aligned_codes], dtype=torch.int64), (qry_specs if has_unseen else None)


def prepare_table_request(
    x_context: Any,
    y_context: Any,
    x_query: Any,
    target: str,
    stypes: Mapping[str, str] | None = None,
    *,
    max_classes: int = 8,
    description: str | None = None,
    column_descriptions: Mapping[str, str] | None = None,
    class_descriptions: Mapping[str, str] | None = None,
) -> PreparedTable:
    """Convert raw table dicts into plain tensors, JSON-safe schema, and prompt strings.

    Runs once on the data worker in ``TLPModel.process_prompt``.
    """
    import pandas as pd

    ctx_df = pd.DataFrame(x_context)
    y_df = pd.DataFrame(y_context)
    qry_df = pd.DataFrame(x_query)

    if len(qry_df) != 1:
        raise ValueError(
            f"x_query must contain exactly 1 row for predict (got {len(qry_df)} rows). "
            "Send one request per query row or use the predict_encoded walk with batched verdict_embeds."
        )
    if len(ctx_df) == 0:
        raise ValueError("x_context must contain at least 1 context row")
    if len(y_df) != len(ctx_df):
        raise ValueError(f"y_context length ({len(y_df)}) must match x_context length ({len(ctx_df)})")
    if target not in y_df.columns:
        raise ValueError(f"target column {target!r} not found in y_context columns {list(y_df.columns)}")
    if set(qry_df.columns) != set(ctx_df.columns):
        missing = sorted(set(ctx_df.columns) - set(qry_df.columns))
        extra = sorted(set(qry_df.columns) - set(ctx_df.columns))
        raise ValueError(f"x_query columns do not match x_context (missing={missing}, extra={extra})")
    qry_df = qry_df[list(ctx_df.columns)]

    import sdm
    import sdm.processing as sp

    inferred = dict(stypes) if stypes is not None else sdm.infer_stypes(
        pd.concat([ctx_df, y_df], axis=1), overrides={target: "categorical"},
    )
    feat_stypes = {k: str(v) for k, v in inferred.items() if k != target}
    unsupported = sorted({v for v in feat_stypes.values()} - _SUPPORTED_STYPES)
    if unsupported:
        raise ValueError(
            f"Unsupported feature stypes for TLP predict walk: {unsupported} "
            f"(supported: {sorted(_SUPPORTED_STYPES)})"
        )

    x_ctx = sdm.TableTensor.from_pandas(ctx_df, stypes=feat_stypes, device="cpu")
    y_raw = sdm.TableTensor.from_pandas(y_df[[target]], stypes={target: "categorical"}, device="cpu")
    y_ctx = sp.AlignCategories(sort_by="value").fit(y_raw).transform(y_raw)
    missing_label_rows = (y_ctx.categorical.code.reshape(-1) < 0).nonzero(as_tuple=False).view(-1).tolist()
    if missing_label_rows:
        sample = missing_label_rows[:10]
        more = f" (and {len(missing_label_rows) - 10} more)" if len(missing_label_rows) > 10 else ""
        raise ValueError(
            f"y_context target column {target!r} contains null/NaN label(s) at row(s) {sample}{more}"
        )
    try:
        x_qry = sdm.TableTensor.from_pandas(qry_df, stypes=feat_stypes, device="cpu")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Invalid x_query values for table schema: {exc}") from exc

    classes, summary, rows_text = extract_table_summary_and_rows(
        x_ctx,
        y_ctx,
        x_qry,
        max_classes=max_classes,
        description=description,
        column_descriptions=column_descriptions,
        class_descriptions=class_descriptions,
    )

    num_cols = list(x_ctx.numerical_columns)
    cat_cols = list(x_ctx.categorical_columns)
    ctx_num = (
        x_ctx.numerical.to(torch.float32).contiguous()
        if num_cols
        else torch.empty(len(ctx_df), 0, dtype=torch.float32)
    )
    qry_num = (
        x_qry.numerical.to(torch.float32).contiguous()
        if num_cols
        else torch.empty(1, 0, dtype=torch.float32)
    )
    ctx_cat = (
        x_ctx.categorical.code.to(torch.int64).contiguous()
        if cat_cols
        else torch.empty(len(ctx_df), 0, dtype=torch.int64)
    )
    x_ctx_cat_specs = _serialize_categories(x_ctx.categorical.categories) if cat_cols else []
    if cat_cols:
        qry_cat, x_qry_cat_specs = _align_query_categories(
            x_ctx_cat_specs,
            x_qry.categorical.code.to(torch.int64),
            _serialize_categories(x_qry.categorical.categories),
            col_names=cat_cols,
        )
    else:
        qry_cat = torch.empty(1, 0, dtype=torch.int64)
        x_qry_cat_specs = None
    y_cat = y_ctx.categorical.code.to(torch.int64).contiguous()

    schema = {
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "x_ctx_categories": x_ctx_cat_specs,
        "x_qry_categories": x_qry_cat_specs,
        "y_categories": _serialize_categories(y_ctx.categorical.categories),
        "target": target,
    }
    h = hashlib.sha256()
    h.update(ctx_num.numpy().tobytes())
    h.update(ctx_cat.numpy().tobytes())
    h.update(y_cat.numpy().tobytes())
    h.update(
        json.dumps(
            {
                "num_cols": num_cols,
                "cat_cols": cat_cols,
                "x_ctx_categories": schema["x_ctx_categories"],
                "y_categories": schema["y_categories"],
                "target": target,
            },
            sort_keys=True,
        ).encode("utf-8")
    )
    return PreparedTable(
        x_ctx_num=ctx_num,
        x_ctx_cat=ctx_cat,
        y_ctx_cat=y_cat,
        x_qry_num=qry_num,
        x_qry_cat=qry_cat,
        schema=schema,
        context_key=h.hexdigest()[:16],
        classes=classes,
        summary=summary,
        row_text=rows_text[0],
    )


def extract_table_summary_and_rows(
    x_ctx,
    y_ctx,
    x_qry,
    *,
    max_classes: int = 8,
    description: str | None = None,
    column_descriptions: Mapping[str, str] | None = None,
    class_descriptions: Mapping[str, str] | None = None,
) -> tuple[list[str], dict[str, Any], list[str]]:
    """Build TLP's table summary and rendered query rows from ``sdm.TableTensor`` inputs."""
    target = str(y_ctx.categorical_columns[0])
    feat_stypes = {k: str(v) for k, v in x_ctx.stypes.items()}
    y_categories_list = [str(c) for c in y_ctx.categorical.categories[0].tolist()]
    if not y_categories_list:
        raise ValueError("y_context must contain at least 1 target class")
    y_codes_np = y_ctx.categorical.code.squeeze(-1).cpu().numpy()

    classes, summary = build_table_summary(
        feature_stypes=feat_stypes,
        target=target,
        target_categories=y_categories_list,
        target_codes=y_codes_np,
        num_rows=int(x_ctx.size(0)),
        max_classes=max_classes,
        description=description,
        column_descriptions=column_descriptions,
        class_descriptions=class_descriptions,
    )

    num_cols = list(x_ctx.numerical_columns)
    cat_cols = list(x_ctx.categorical_columns)
    n_ctx = int(x_ctx.size(0))
    n_qry = int(x_qry.size(0))
    ctx_sorted = (
        x_ctx.numerical.double().T.sort(dim=-1).values.cpu().numpy()
        if num_cols
        else np.empty((0, n_ctx), dtype=np.float64)
    )
    qry_num_np = x_qry.numerical.double().cpu().numpy() if num_cols else np.empty((n_qry, 0), dtype=np.float64)
    qry_cat_codes_np = (
        x_qry.categorical.code.to(torch.int64).cpu().numpy()
        if cat_cols
        else np.empty((n_qry, 0), dtype=np.int64)
    )
    qry_cat_categories = [[str(v) for v in c.tolist()] for c in x_qry.categorical.categories] if cat_cols else []

    rows_text = render_rows(
        numerical=qry_num_np,
        numerical_columns=num_cols,
        context_sorted=ctx_sorted,
        categorical_codes=qry_cat_codes_np,
        categorical_columns=cat_cols,
        categorical_categories=qry_cat_categories,
        feature_columns=[c["name"] for c in summary["columns"][:-1]],
    )
    return classes, summary, rows_text


def reconstruct_table_tensors(
    x_ctx_num: Tensor,
    x_ctx_cat: Tensor,
    y_ctx_cat: Tensor,
    x_qry_num: Tensor,
    x_qry_cat: Tensor,
    schema: Mapping[str, Any],
    *,
    device: torch.device,
):
    """Rebuild ``(x_context, y_context, x_query)`` ``sdm.TableTensor``s directly on ``device``."""
    import sdm

    num_cols: list[str] = list(schema["num_cols"])
    cat_cols: list[str] = list(schema["cat_cols"])
    target: str = str(schema["target"])

    def _build_features(num: Tensor, cat: Tensor, cat_specs: list[dict[str, Any]]):
        cols: dict[str, list[str]] = {}
        num_arg = None
        cat_arg = None
        if num_cols:
            cols["numerical"] = num_cols
            num_arg = num.to(device=device, non_blocking=True)
        if cat_cols:
            cols["categorical"] = cat_cols
            cat_arg = sdm.CategoricalTensor(
                cat.to(device=device, non_blocking=True),
                _deserialize_categories(cat_specs, device),
            )
        return sdm.TableTensor(
            size=(int(num.shape[0]),),
            columns=cols,
            numerical=num_arg,
            categorical=cat_arg,
            device=device,
        )

    x_ctx = _build_features(x_ctx_num, x_ctx_cat, schema["x_ctx_categories"])
    qry_cat_specs = schema.get("x_qry_categories")
    x_qry = _build_features(
        x_qry_num, x_qry_cat, schema["x_ctx_categories"] if qry_cat_specs is None else qry_cat_specs,
    )
    y_ctx = sdm.TableTensor(
        size=(int(y_ctx_cat.shape[0]),),
        columns={"categorical": [target]},
        categorical=sdm.CategoricalTensor(
            y_ctx_cat.to(device=device, non_blocking=True),
            _deserialize_categories(schema["y_categories"], device),
        ),
        device=device,
    )
    return x_ctx, y_ctx, x_qry
