"""Benchmark TLP on M* (``predict_encoded`` matrix vs ``KumoLabsTLP``, or 2-node ``predict`` concurrency sweep).

Modes:
  - Default (``predict_encoded``): sweeps wide tables (cols=8..512), context rows (k=16..8192),
    and query batch sizes (Q=1..128) against ``mstar serve`` and optionally ``sdm.models.kumo.KumoLabsTLP``.
  - ``--predict-sweep``: sweeps raw-table 2-node ``predict`` requests across concurrencies
    (default ``1,4,16,32,64,128``) reporting throughput (q/s), p50, and p99 latency.
"""

from __future__ import annotations

import argparse
import base64
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import torch

from mstar.engine.precision import NodePrecision, materialize
from mstar.model.loader import load_weights
from mstar.model.tlp.components.tabular_data import extract_table_summary_and_rows
from mstar.model.tlp.components.tabular_encoder import TLPTabularEncoder
from mstar.model.tlp.tlp_model import TLPModel


def make_synthetic_table(
    n_context: int, n_query: int, n_cols: int, *, seed: int = 0, n_classes: int = 2,
) -> tuple[pd.DataFrame, str, dict[str, str]]:
    """Deterministic realistic tabular dataset with informative column descriptions."""
    rng = np.random.default_rng(seed)
    n = n_context + n_query
    data: dict[str, Any] = {}
    col_desc: dict[str, str] = {}
    signal = np.zeros(n, dtype=np.float64)
    for c in range(n_cols):
        name = f"feature_{c:04d}"
        if c % 5 == 4:
            cats = [f"cat_{j}" for j in range(4)]
            vals = rng.choice(cats, size=n)
            data[name] = vals
            col_desc[name] = f"Categorical operational attribute {c} describing account segment or plan tier."
            if c < 10:
                signal += 0.4 * (vals == "cat_0") - 0.4 * (vals == "cat_3")
        else:
            vals = rng.normal(loc=10.0 + (c % 7), scale=2.5, size=n).round(3)
            data[name] = vals
            col_desc[name] = f"Measured continuous metric {c} aggregated over the last 30 days of activity."
            if c < 10:
                signal += (0.5 if c % 2 == 0 else -0.5) * (vals - (10.0 + (c % 7))) / 2.5
    logits = signal + rng.normal(0.0, 0.5, size=n)
    if n_classes == 2:
        y = np.where(logits > np.median(logits), "yes", "no")
    else:
        qs = np.quantile(logits, np.linspace(0, 1, n_classes + 1)[1:-1])
        y = np.asarray([f"cls_{int(b)}" for b in np.digitize(logits, qs)])
    data["outcome"] = y
    col_desc["outcome"] = "Target classification outcome for the record."
    desc = (
        f"Operational risk classification table with {n_cols} engineered telemetry features "
        "and categorical account metadata; predict the outcome class for each new record."
    )
    return pd.DataFrame(data), desc, col_desc


def run_mstar_http_batch(
    url: str,
    prefix_ids: list[int],
    row_ids_list: list[list[int]],
    verdicts_bf16_cpu: torch.Tensor,
    classes: list[str],
    *,
    concurrency: int = 32,
    warm_prefix: bool = True,
) -> tuple[np.ndarray, float]:
    """Run all Q rows against ``mstar serve`` (row 0 / prefix warm first, then concurrent fan-out)."""
    from mstar.client import MStarClient

    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=concurrency + 4, pool_maxsize=concurrency + 4)
    session.mount("http://", adapter)
    client = MStarClient(url, timeout=300.0, session=session)

    def send_one(idx: int) -> list[float]:
        v_bytes = verdicts_bf16_cpu[idx].contiguous().view(torch.uint8).numpy().tobytes()
        res = client.generate(
            text="",
            output_modalities=("text",),
            input_ids=row_ids_list[idx],
            verdict_embeds_b64=base64.b64encode(v_bytes).decode("ascii"),
            num_options=len(classes),
            classes=classes,
        )
        return json.loads(res.text)["probs"]

    t0 = time.perf_counter()
    probs: list[list[float] | None] = [None] * len(row_ids_list)
    if len(row_ids_list) == 1:
        probs[0] = send_one(0)
    else:
        if warm_prefix:
            # Explicit shared-prefix prefill (mirrors vLLM's `shared_start` warm call):
            # caches KV pages + Mamba-2 snapshot at the end of the shared table/column prefix
            # so ALL Q query rows hit immediately and run via `mamba2_scan_batched`.
            client.generate(
                text="",
                output_modalities=("text",),
                mode="prefill_prefix",
                input_ids=prefix_ids,
            )
        indices = list(range(len(row_ids_list)))
        with ThreadPoolExecutor(max_workers=min(concurrency, len(indices))) as pool:
            for idx, p in zip(indices, pool.map(send_one, indices), strict=True):
                probs[idx] = p
    elapsed = time.perf_counter() - t0
    session.close()
    return np.asarray(probs, dtype=np.float32), elapsed


def run_predict_sweep(
    url: str,
    out_dir: Path,
    *,
    k: int = 256,
    cols: int = 30,
    concurrencies: list[int],
    label: str = "mstar_predict",
) -> None:
    """Concurrency sweep over the 2-node ``predict`` walk (raw table dicts -> tabular_encoder -> LLM)."""
    from mstar.client import MStarClient

    n_qry = max(128, *concurrencies)
    df, desc, col_desc = make_synthetic_table(k, n_qry, cols, seed=11)
    feat_cols = [c for c in df.columns if c != "outcome"]
    x_ctx_dict = df.iloc[:k][feat_cols].to_dict(orient="list")
    y_ctx_dict = {"outcome": df.iloc[:k]["outcome"].tolist()}
    qry_dicts = [df.iloc[[k + i]][feat_cols].to_dict(orient="list") for i in range(n_qry)]

    pool_size = max(concurrencies) + 8
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    session.mount("http://", adapter)
    client = MStarClient(url, timeout=300.0, session=session)

    def send_one(idx: int) -> float:
        t0 = time.perf_counter()
        res = client.generate(
            text=desc,
            output_modalities=("text",),
            x_context=x_ctx_dict,
            y_context=y_ctx_dict,
            x_query=qry_dicts[idx],
            target="outcome",
            column_descriptions=col_desc,
            seed=0,
        )
        _ = json.loads(res.text)["probs"]
        return time.perf_counter() - t0

    # Warmup 2 requests so the shared prefix & compiled graphs are warm.
    send_one(0)
    send_one(1)

    results = []
    for conc in concurrencies:
        total = 32 if conc == 1 else max(128, conc * 2)
        indices = [i % n_qry for i in range(total)]
        t_start = time.perf_counter()
        if conc == 1:
            lats_s = [send_one(i) for i in indices]
        else:
            with ThreadPoolExecutor(max_workers=conc) as pool:
                lats_s = list(pool.map(send_one, indices))
        wall_s = time.perf_counter() - t_start
        arr_ms = np.asarray(lats_s, dtype=np.float64) * 1000.0
        rec = {
            "label": label,
            "k": k,
            "cols": cols,
            "concurrency": conc,
            "num_requests": total,
            "wall_s": wall_s,
            "qps": total / wall_s,
            "p50_ms": float(np.percentile(arr_ms, 50)),
            "p99_ms": float(np.percentile(arr_ms, 99)),
            "mean_ms": float(arr_ms.mean()),
            "avg_in_flight": float(sum(lats_s) / wall_s),
        }
        results.append(rec)
        print(
            f"[{label}] conc={conc:3d} (N={total:3d}): {rec['qps']:6.1f} q/s | "
            f"p50={rec['p50_ms']:7.1f} ms | p99={rec['p99_ms']:7.1f} ms | in_flight={rec['avg_in_flight']:5.1f}",
            flush=True,
        )

    session.close()
    out_file = out_dir / f"predict_sweep_{label}.json"
    out_file.write_text(json.dumps(results, indent=2))
    print(f"Saved predict sweep results to {out_file}", flush=True)


def run_whole_table_bench(
    url: str,
    out_dir: Path,
    *,
    k: int = 256,
    cols: int = 32,
    q_values: list[int],
    repeats: int = 3,
    run_sdm_ref: bool = False,
) -> None:
    """Compare 1 whole-table ``predict_table`` request vs ``Q`` concurrent single-row ``predict`` requests."""
    from mstar.client import MStarClient

    sdm_model = None
    if run_sdm_ref:
        import sdm

        sdm_model = sdm.models.kumo.KumoLabsTLP(device=torch.device("cuda"))

    pool_size = max(q_values) + 8
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    session.mount("http://", adapter)
    client = MStarClient(url, timeout=300.0, session=session)

    # Warmup both predict and predict_table paths.
    w_df, w_desc, w_cd = make_synthetic_table(16, 4, 8, seed=777)
    w_feats = [c for c in w_df.columns if c != "outcome"]
    w_xc = w_df.iloc[:16][w_feats].to_dict(orient="list")
    w_yc = {"outcome": w_df.iloc[:16]["outcome"].tolist()}
    client.generate(
        text=w_desc, output_modalities=("text",),
        x_context=w_xc, y_context=w_yc, x_query=w_df.iloc[[16]][w_feats].to_dict(orient="list"),
        target="outcome", column_descriptions=w_cd, seed=0,
    )
    client.generate(
        text=w_desc, output_modalities=("text",),
        x_context=w_xc, y_context=w_yc, x_query=w_df.iloc[16:20][w_feats].to_dict(orient="list"),
        target="outcome", column_descriptions=w_cd, seed=0,
    )

    results: list[dict[str, Any]] = []
    for idx, q in enumerate(q_values):
        df, base_desc, col_desc = make_synthetic_table(k, q, cols, seed=200 + idx)
        feat_cols = [c for c in df.columns if c != "outcome"]
        x_ctx_dict = df.iloc[:k][feat_cols].to_dict(orient="list")
        y_ctx_dict = {"outcome": df.iloc[:k]["outcome"].tolist()}
        x_qry_all = df.iloc[k : k + q][feat_cols].to_dict(orient="list")
        x_qry_rows = [df.iloc[[k + i]][feat_cols].to_dict(orient="list") for i in range(q)]

        # 1. Whole-table request (cold description nonce per repeat).
        wt_times: list[float] = []
        last_wt_probs = None
        for rep in range(repeats):
            desc = f"[wt_q={q}_rep={rep}] {base_desc}"
            t0 = time.perf_counter()
            res = client.generate(
                text=desc,
                output_modalities=("text",),
                x_context=x_ctx_dict,
                y_context=y_ctx_dict,
                x_query=x_qry_all,
                target="outcome",
                column_descriptions=col_desc,
                seed=0,
            )
            wt_times.append(time.perf_counter() - t0)
            parsed = json.loads(res.text)["probs"]
            last_wt_probs = np.asarray(parsed if q > 1 else [parsed], dtype=np.float32)

        # 2. Q concurrent single-row `predict` requests (row 0 warms prefix, then concurrent fan-out).
        sr_times: list[float] = []
        last_sr_probs = None
        for rep in range(repeats):
            desc = f"[sr_q={q}_rep={rep}] {base_desc}"

            def send_row(
                i: int,
                _desc: str = desc,
                _xc: dict[str, Any] = x_ctx_dict,
                _yc: dict[str, Any] = y_ctx_dict,
                _xq_rows: list[dict[str, Any]] = x_qry_rows,
                _cd: dict[str, str] = col_desc,
            ) -> list[float]:
                r = client.generate(
                    text=_desc,
                    output_modalities=("text",),
                    x_context=_xc,
                    y_context=_yc,
                    x_query=_xq_rows[i],
                    target="outcome",
                    column_descriptions=_cd,
                    seed=0,
                )
                return json.loads(r.text)["probs"]

            t0 = time.perf_counter()
            if q == 1:
                rows_p = [send_row(0)]
            else:
                p0 = send_row(0)
                with ThreadPoolExecutor(max_workers=min(q - 1, 64)) as pool:
                    rest = list(pool.map(send_row, range(1, q)))
                rows_p = [p0, *rest]
            sr_times.append(time.perf_counter() - t0)
            last_sr_probs = np.asarray(rows_p, dtype=np.float32)

        sdm_s = None
        sdm_diff = None
        if sdm_model is not None:
            import sdm

            device = torch.device("cuda")
            tab = sdm.TableTensor.from_pandas(
                df, stypes=sdm.infer_stypes(df, overrides={"outcome": "categorical"}), device=device,
            )
            xc, yc, xq = tab[:k].drop_columns("outcome"), tab[:k, "outcome"], tab[k:].drop_columns("outcome")
            desc = f"[wt_q={q}_rep={repeats - 1}] {base_desc}"
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                ref = sdm_model(
                    x_context=xc, y_context=yc, x_query=xq,
                    generator=torch.Generator(device=device).manual_seed(0),
                    description=desc, column_descriptions=col_desc,
                )
            torch.cuda.synchronize()
            sdm_s = time.perf_counter() - t0
            sdm_diff = float(np.abs(last_wt_probs - ref.numerical.cpu().numpy()).max())

        wt_med = float(np.median(wt_times))
        sr_med = float(np.median(sr_times))
        rec = {
            "k": k,
            "cols": cols,
            "q": q,
            "whole_table_s": wt_med,
            "whole_table_rows_per_s": q / wt_med,
            "single_row_fanout_s": sr_med,
            "single_row_rows_per_s": q / sr_med,
            "speedup_vs_single_row": sr_med / wt_med,
            "sdm_total_s": sdm_s,
            "speedup_vs_sdm": (sdm_s / wt_med) if sdm_s is not None else None,
            "max_prob_diff_vs_single_row": float(np.abs(last_wt_probs - last_sr_probs).max()),
            "max_prob_diff_vs_sdm": sdm_diff,
        }
        results.append(rec)
        sdm_msg = f" | sdm={sdm_s*1e3:7.1f}ms ({sdm_s/wt_med:4.2f}x, diff={sdm_diff:.4f})" if sdm_s else ""
        print(
            f"[whole_table] k={k} cols={cols} Q={q:3d} | "
            f"1-req={wt_med*1e3:7.1f}ms ({rec['whole_table_rows_per_s']:6.1f} r/s) | "
            f"Q-req={sr_med*1e3:7.1f}ms ({rec['single_row_rows_per_s']:6.1f} r/s) | "
            f"{rec['speedup_vs_single_row']:4.2f}x vs Q-req{sdm_msg}",
            flush=True,
        )

    session.close()
    out_file = out_dir / "whole_table_results.json"
    out_file.write_text(json.dumps(results, indent=2))
    print(f"Saved whole-table benchmark results to {out_file}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mstar-url", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--run-sdm-ref", action="store_true")
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--predict-sweep", action="store_true", help="Run 2-node `predict` concurrency sweep.")
    parser.add_argument("--whole-table", action="store_true", help="Benchmark whole-table `predict_table` vs Q-req.")
    parser.add_argument("--q-values", default="1,8,32,64,128")
    parser.add_argument("--concurrencies", default="1,4,16,32,64,128")
    parser.add_argument("--sweep-k", type=int, default=256)
    parser.add_argument("--sweep-cols", type=int, default=30)
    parser.add_argument("--label", default="mstar_predict")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.whole_table:
        q_vals = [int(x) for x in args.q_values.split(",") if x.strip()]
        run_whole_table_bench(
            args.mstar_url,
            out_dir,
            k=args.sweep_k,
            cols=args.sweep_cols,
            q_values=q_vals,
            repeats=args.repeats,
            run_sdm_ref=args.run_sdm_ref,
        )
        return
    if args.predict_sweep:
        concs = [int(x) for x in args.concurrencies.split(",") if x.strip()]
        run_predict_sweep(
            args.mstar_url,
            out_dir,
            k=args.sweep_k,
            cols=args.sweep_cols,
            concurrencies=concs,
            label=args.label,
        )
        return

    device = torch.device("cuda")

    import sdm
    import sdm.processing as sp

    tlp_meta = TLPModel("nvidia/Kumo-Labs-Tabular-Language-Predictor")
    weights_dir = Path(tlp_meta._resolve_weights())
    with torch.device("meta"):
        encoder = TLPTabularEncoder(
            out_channels=tlp_meta.config.hidden_size,
            num_views=tlp_meta.config.num_views,
            encoder_size=tlp_meta.config.encoder_size,
        )
    encoder = materialize(encoder, NodePrecision(None), device, at="encoder")
    load_weights(encoder, weights_dir / "tabular.safetensors", device=device)
    encoder.requires_grad_(False).eval()

    sdm_model = None
    if args.run_sdm_ref:
        sdm_model = sdm.models.kumo.KumoLabsTLP(device=device)

    # Benchmark matrix: (suite, k, cols, Q)
    cases = [
        # Column scaling (wide tables, k=64, Q=64)
        ("cols", 64, 8, 64),
        ("cols", 64, 32, 64),
        ("cols", 64, 128, 64),
        ("cols", 64, 256, 64),
        ("cols", 64, 512, 64),
        # Row scaling (cols=32, Q=64)
        ("rows", 16, 32, 64),
        ("rows", 128, 32, 64),
        ("rows", 1024, 32, 64),
        ("rows", 8192, 32, 64),
        # Query batch / concurrency scaling (k=64, cols=64)
        ("batch", 64, 64, 1),
        ("batch", 64, 64, 8),
        ("batch", 64, 64, 32),
        ("batch", 64, 64, 64),
        ("batch", 64, 64, 128),
    ]

    # Warmup M* server once.
    print("Warming up M* server & encoder...", flush=True)
    w_df, w_desc, w_cd = make_synthetic_table(16, 4, 8, seed=999)
    w_tab = sdm.TableTensor.from_pandas(
        w_df, stypes=sdm.infer_stypes(w_df, overrides={"outcome": "categorical"}), device=device,
    )
    w_xc, w_yc, w_xq = w_tab[:16].drop_columns("outcome"), w_tab[:16, "outcome"], w_tab[16:].drop_columns("outcome")
    w_v = encoder.encode(w_xc, w_yc, w_xq, seed=0).to(torch.bfloat16).cpu()
    w_cls, w_sum, w_rows = extract_table_summary_and_rows(
        w_xc, w_yc, w_xq, description=w_desc, column_descriptions=w_cd,
    )
    w_ids = [tlp_meta.encode_query_ids(w_sum, r) for r in w_rows]
    # Warm both B=1 and B>=2 compiled shapes before timing starts.
    run_mstar_http_batch(args.mstar_url, tlp_meta.encode_prefix_ids(w_sum), w_ids[:1], w_v[:1], w_cls, concurrency=1)
    run_mstar_http_batch(args.mstar_url, tlp_meta.encode_prefix_ids(w_sum), w_ids, w_v, w_cls, concurrency=4)

    results: list[dict[str, Any]] = []
    exported_cases: list[dict[str, Any]] = []

    for idx_case, (suite, k, cols, q) in enumerate(cases):
        # Use unique description nonce per repeat so every timed call starts from a cold prefix cache.
        df, base_desc, col_desc = make_synthetic_table(k, q, cols, seed=100 + idx_case)
        tab = sdm.TableTensor.from_pandas(
            df, stypes=sdm.infer_stypes(df, overrides={"outcome": "categorical"}), device=device,
        )
        xc = tab[:k].drop_columns("outcome")
        yc_raw = tab[:k, "outcome"]
        yc = sp.AlignCategories(sort_by="value").fit(yc_raw).transform(yc_raw)
        xq = tab[k:].drop_columns("outcome")

        torch.cuda.synchronize()
        t_enc0 = time.perf_counter()
        verdicts = encoder.encode(xc, yc, xq, seed=0)
        torch.cuda.synchronize()
        enc_s = time.perf_counter() - t_enc0
        verdicts_cpu = verdicts.to(torch.bfloat16).cpu()

        mstar_times = []
        last_probs = None
        last_summary = None
        last_ids = None
        last_prefix_ids = None
        classes = None

        for rep in range(args.repeats):
            desc = f"[run={idx_case}_rep={rep}] {base_desc}"
            classes, summary, rows_text = extract_table_summary_and_rows(
                xc, yc, xq, description=desc, column_descriptions=col_desc,
            )
            prefix_ids = tlp_meta.encode_prefix_ids(summary)
            row_ids_list = [tlp_meta.encode_query_ids(summary, r) for r in rows_text]

            probs, dt = run_mstar_http_batch(
                args.mstar_url, prefix_ids, row_ids_list, verdicts_cpu, classes, concurrency=args.concurrency,
            )
            mstar_times.append(dt)
            last_probs = probs
            last_summary = summary
            last_ids = row_ids_list
            last_prefix_ids = prefix_ids

        med_llm_s = float(np.median(mstar_times))
        prefix_len = len(last_prefix_ids)
        prompt_len = int(np.mean([len(x) for x in last_ids]))

        sdm_s = None
        sdm_max_diff = None
        if sdm_model is not None and cols <= 256 and q <= 64 and k <= 1024:
            desc = f"[run={idx_case}_rep={args.repeats - 1}] {base_desc}"
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                ref_out = sdm_model(
                    x_context=xc, y_context=yc, x_query=xq,
                    generator=torch.Generator(device=device).manual_seed(0),
                    description=desc, column_descriptions=col_desc,
                )
            torch.cuda.synchronize()
            sdm_s = time.perf_counter() - t0
            sdm_probs = ref_out.numerical.cpu().numpy()
            sdm_max_diff = float(np.abs(last_probs - sdm_probs).max())

        rec = {
            "suite": suite,
            "k": k,
            "cols": cols,
            "q": q,
            "prefix_tokens": prefix_len,
            "prompt_tokens": prompt_len,
            "encoder_s": enc_s,
            "mstar_llm_s": med_llm_s,
            "mstar_total_s": enc_s + med_llm_s,
            "mstar_llm_ms_per_q": 1000.0 * med_llm_s / q,
            "mstar_total_ms_per_q": 1000.0 * (enc_s + med_llm_s) / q,
            "sdm_total_s": sdm_s,
            "sdm_max_prob_diff": sdm_max_diff,
        }
        results.append(rec)
        print(
            f"[{suite:5s}] k={k:5d} cols={cols:3d} Q={q:3d} | tok={prompt_len:5d} (pfx={prefix_len:5d}) | "
            f"enc={enc_s*1e3:6.1f}ms | M* LLM={med_llm_s*1e3:7.1f}ms ({rec['mstar_llm_ms_per_q']:6.2f} ms/q)"
            + (f" | sdm_tot={sdm_s*1e3:7.1f}ms diff={sdm_max_diff:.4f}" if sdm_s is not None else ""),
            flush=True,
        )

        # Export exact inputs + M* probs so vLLM benchmarks the identical prompts & verdicts.
        case_file = out_dir / f"case_{idx_case:02d}.pt"
        torch.save(
            {
                "suite": suite,
                "k": k,
                "cols": cols,
                "q": q,
                "classes": classes,
                "row_ids_list": last_ids,
                "verdicts_bf16": verdicts_cpu,
                "mstar_probs": last_probs,
                "encoder_s": enc_s,
                "prefix_tokens": prefix_len,
                "prompt_tokens": prompt_len,
            },
            case_file,
        )
        exported_cases.append(str(case_file))

    (out_dir / "mstar_results.json").write_text(json.dumps(results, indent=2))
    (out_dir / "cases_manifest.json").write_text(json.dumps(exported_cases, indent=2))
    print(f"Saved M* results to {out_dir / 'mstar_results.json'}", flush=True)


if __name__ == "__main__":
    main()
