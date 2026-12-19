"""Verify Mamba-2 chunked SSD + prefix caching + TLP numerical parity against ``sdm.models.kumo.KumoLabsTLP``."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
from sklearn.datasets import load_breast_cancer, load_iris

from mstar.engine.resources.linear_attn.mamba2_kernels import (
    mamba2_scan,
    mamba2_scan_batched,
    mamba2_scan_chunked_torch,
    mamba2_scan_sequential,
)


def test_mamba2_kernels() -> None:
    print("=== 1. Testing Mamba-2 chunked SSD & batched kernels ===", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(0)

    H, P, G, N = 16, 64, 4, 32
    a = -torch.exp(torch.randn(H, device=device) * 0.5 - 1.0)
    d = torch.randn(H, device=device, dtype=dtype) * 0.1
    dt_bias = torch.randn(H, device=device) * 0.5 - 2.0

    for seq_len in (1, 17, 64, 130, 300):
        x = torch.randn(seq_len, H, P, device=device, dtype=dtype) * 0.2
        dt = torch.randn(seq_len, H, device=device, dtype=dtype) * 0.5
        b = torch.randn(seq_len, G, N, device=device, dtype=dtype) * 0.2
        c = torch.randn(seq_len, G, N, device=device, dtype=dtype) * 0.2
        h0 = torch.randn(H, P, N, device=device, dtype=torch.float32) * 0.1

        y_seq, s_seq = mamba2_scan_sequential(x, dt, a, b, c, h0, d=d, dt_bias=dt_bias)
        y_chk, s_chk = mamba2_scan_chunked_torch(x, dt, a, b, c, h0, d=d, dt_bias=dt_bias)
        y_fast, s_fast = mamba2_scan(x, dt, a, b, c, h0, d=d, dt_bias=dt_bias)

        err_chk_y = (y_seq.float() - y_chk.float()).abs().max().item()
        err_chk_s = (s_seq.float() - s_chk.float()).abs().max().item()
        err_fast_y = (y_seq.float() - y_fast.float()).abs().max().item()
        err_fast_s = (s_seq.float() - s_fast.float()).abs().max().item()
        print(
            f"  L={seq_len:3d}: chunked_torch(y={err_chk_y:.2e}, s={err_chk_s:.2e}) "
            f"mamba2_scan(y={err_fast_y:.2e}, s={err_fast_s:.2e})",
            flush=True,
        )
        assert err_chk_y < 5e-2 and err_chk_s < 5e-2, f"chunked_torch mismatch at L={seq_len}"
        assert err_fast_y < 5e-2 and err_fast_s < 5e-2, f"mamba2_scan mismatch at L={seq_len}"

    # Verify uneven-length batched scan with dt_pad=-1e4 freezes final state identically.
    if device.type == "cuda":
        spans = [73, 128, 95, 111]
        max_len = max(spans)
        xs, dts, bs, cs, h0s = [], [], [], [], []
        ref_ys, ref_ss = [], []
        for L in spans:
            xi = torch.randn(L, H, P, device=device, dtype=dtype) * 0.2
            dti = torch.randn(L, H, device=device, dtype=dtype) * 0.5
            bi = torch.randn(L, G, N, device=device, dtype=dtype) * 0.2
            ci = torch.randn(L, G, N, device=device, dtype=dtype) * 0.2
            h0i = torch.randn(H, P, N, device=device, dtype=torch.float32) * 0.1
            yi, si = mamba2_scan_sequential(xi, dti, a, bi, ci, h0i, d=d, dt_bias=dt_bias)
            ref_ys.append(yi)
            ref_ss.append(si)
            xs.append(xi)
            dts.append(dti)
            bs.append(bi)
            cs.append(ci)
            h0s.append(h0i)

        xb = torch.zeros(len(spans), max_len, H, P, device=device, dtype=dtype)
        dtb = torch.full((len(spans), max_len, H), -1e4, device=device, dtype=dtype)
        bb = torch.zeros(len(spans), max_len, G, N, device=device, dtype=dtype)
        cb = torch.zeros(len(spans), max_len, G, N, device=device, dtype=dtype)
        for i, L in enumerate(spans):
            xb[i, :L] = xs[i]
            dtb[i, :L] = dts[i]
            bb[i, :L] = bs[i]
            cb[i, :L] = cs[i]
        res = mamba2_scan_batched(xb, dtb, a, bb, cb, torch.stack(h0s), d=d, dt_bias=dt_bias)
        if res is not None:
            yb, sb = res
            max_ey = max((yb[i, :L].float() - ref_ys[i].float()).abs().max().item() for i, L in enumerate(spans))
            max_es = max((sb[i].float() - ref_ss[i].float()).abs().max().item() for i, L in enumerate(spans))
            print(f"  batched uneven spans {spans}: y={max_ey:.2e}, s={max_es:.2e}", flush=True)
            assert max_ey < 5e-2 and max_es < 5e-2, f"batched scan mismatch: y={max_ey}, s={max_es}"
        else:
            print("  batched Triton kernel not available; skipped batched GPU check", flush=True)
    print("  [PASS] Mamba-2 kernel parity verified!", flush=True)


def test_tlp_parity_with_sdm(mstar_url: str | None = None, *, check_predict: bool = True) -> None:
    """Compare ``sdm.models.kumo.KumoLabsTLP`` against M* server on Iris, Breast Cancer, and mixed categorical data."""
    import base64
    from concurrent.futures import ThreadPoolExecutor

    import requests
    import sdm
    import sdm.processing as sp

    from mstar.model.tlp.components.tabular_data import extract_table_summary_and_rows
    from mstar.model.tlp.components.tabular_encoder import _captured_inputs
    from mstar.model.tlp.tlp_model import TLPModel

    print("=== 2. Testing TLP numerical parity against sdm.models.kumo.KumoLabsTLP ===", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tlp_ref = sdm.models.kumo.KumoLabsTLP(device=device)
    model_meta = TLPModel("nvidia/Kumo-Labs-Tabular-Language-Predictor")

    def run_dataset(
        name: str,
        df: pd.DataFrame,
        desc: str,
        col_desc: dict[str, str],
        n_ctx: int,
        n_qry: int,
        *,
        use_prefill_prefix: bool,
        concurrent: bool,
        walk: str = "predict_encoded",
    ) -> None:
        table = sdm.TableTensor.from_pandas(
            df=df, stypes=sdm.infer_stypes(df, overrides={"target": "categorical"}), device=device,
        )
        x_ctx = table[:n_ctx].drop_columns("target")
        y_ctx_raw = table[:n_ctx, "target"]
        x_qry = table[n_ctx : n_ctx + n_qry].drop_columns("target")

        with torch.inference_mode():
            gen = torch.Generator(device=device).manual_seed(0)
            ref_probs = tlp_ref(
                x_context=x_ctx,
                y_context=y_ctx_raw,
                x_query=x_qry,
                generator=gen,
                description=desc,
                column_descriptions=col_desc,
            ).numerical.cpu().numpy()

        if mstar_url is None:
            print(f"  {name} [{walk}]: checked sdm reference only", flush=True)
            return

        from mstar.client import MStarClient

        session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32)
        session.mount("http://", adapter)
        client = MStarClient(mstar_url, timeout=120.0, session=session)

        if walk == "predict_table":
            feat_cols = [c for c in df.columns if c != "target"]
            res = client.generate(
                text=desc,
                output_modalities=("text",),
                x_context=df.iloc[:n_ctx][feat_cols].to_dict(orient="list"),
                y_context={"target": df.iloc[:n_ctx]["target"].tolist()},
                x_query=df.iloc[n_ctx : n_ctx + n_qry][feat_cols].to_dict(orient="list"),
                target="target",
                column_descriptions=col_desc,
                seed=0,
            )
            mstar_probs = json.loads(res.text)["probs"]
        elif walk == "predict_encoded_table":
            y_ctx = sp.AlignCategories(sort_by="value").fit(y_ctx_raw).transform(y_ctx_raw)
            with torch.inference_mode():
                gen = torch.Generator(device=device).manual_seed(0)
                with _captured_inputs(tlp_ref._table_verdict_layer) as cap:
                    tlp_ref.encoder(
                        x_ctx, y_ctx, x_qry,
                        recipe=tlp_ref._encoder_recipe(),
                        num_estimators=tlp_ref.projector.num_views,
                        estimator_batch_size=None,
                        generator=gen,
                    )
                verdicts = tlp_ref.projector(
                    torch.cat(cap).view(tlp_ref.projector.num_views, -1, tlp_ref.projector.in_channels).transpose(0, 1)
                )  # [Q, 8, 3136]
            classes, summary, rows_text = extract_table_summary_and_rows(
                x_ctx, y_ctx, x_qry, max_classes=8, description=desc, column_descriptions=col_desc,
            )
            v_bytes = verdicts.to(torch.bfloat16).cpu().contiguous().view(torch.uint8).numpy().tobytes()
            res = client.generate(
                text="",
                output_modalities=("text",),
                table_summary=summary,
                row_texts=rows_text,
                verdict_embeds_b64=base64.b64encode(v_bytes).decode("ascii"),
                num_options=len(classes),
                classes=classes,
            )
            mstar_probs = json.loads(res.text)["probs"]
        elif walk == "predict":
            feat_cols = [c for c in df.columns if c != "target"]
            x_ctx_dict = df.iloc[:n_ctx][feat_cols].to_dict(orient="list")
            y_ctx_dict = {"target": df.iloc[:n_ctx]["target"].tolist()}
            qry_df = df.iloc[n_ctx : n_ctx + n_qry][feat_cols].reset_index(drop=True)

            def send_one(i: int) -> list[float]:
                res = client.generate(
                    text=desc,
                    output_modalities=("text",),
                    x_context=x_ctx_dict,
                    y_context=y_ctx_dict,
                    x_query=qry_df.iloc[[i]].to_dict(orient="list"),
                    target="target",
                    column_descriptions=col_desc,
                    seed=0,
                )
                return json.loads(res.text)["probs"]

            if concurrent:
                with ThreadPoolExecutor(max_workers=n_qry) as pool:
                    mstar_probs = list(pool.map(send_one, range(n_qry)))
            else:
                mstar_probs = [send_one(i) for i in range(n_qry)]
        else:
            # Match KumoLabsTLP.default_recipe(): AlignCategories(sort_by="value") on target.
            y_ctx = sp.AlignCategories(sort_by="value").fit(y_ctx_raw).transform(y_ctx_raw)

            with torch.inference_mode():
                gen = torch.Generator(device=device).manual_seed(0)
                with _captured_inputs(tlp_ref._table_verdict_layer) as cap:
                    tlp_ref.encoder(
                        x_ctx, y_ctx, x_qry,
                        recipe=tlp_ref._encoder_recipe(),
                        num_estimators=tlp_ref.projector.num_views,
                        estimator_batch_size=None,
                        generator=gen,
                    )
                verdicts = tlp_ref.projector(
                    torch.cat(cap).view(tlp_ref.projector.num_views, -1, tlp_ref.projector.in_channels).transpose(0, 1)
                )  # [Q, 8, 3136]

            classes, summary, rows_text = extract_table_summary_and_rows(
                x_ctx, y_ctx, x_qry, max_classes=8, description=desc, column_descriptions=col_desc,
            )

            if use_prefill_prefix:
                client.generate(
                    text="",
                    output_modalities=("text",),
                    mode="prefill_prefix",
                    input_ids=model_meta.encode_prefix_ids(summary),
                )

            def send_one(i: int) -> list[float]:
                ids = model_meta.encode_query_ids(summary, rows_text[i])
                v_bytes = verdicts[i].to(torch.bfloat16).cpu().contiguous().view(torch.uint8).numpy().tobytes()
                res = client.generate(
                    text="",
                    output_modalities=("text",),
                    input_ids=ids,
                    verdict_embeds_b64=base64.b64encode(v_bytes).decode("ascii"),
                    num_options=len(classes),
                    classes=classes,
                )
                return json.loads(res.text)["probs"]

            if concurrent:
                with ThreadPoolExecutor(max_workers=n_qry) as pool:
                    mstar_probs = list(pool.map(send_one, range(n_qry)))
            else:
                mstar_probs = [send_one(i) for i in range(n_qry)]
        session.close()

        mstar_probs_arr = np.asarray(mstar_probs, dtype=np.float32)
        max_diff = float(np.abs(mstar_probs_arr - ref_probs).max())
        mean_diff = float(np.abs(mstar_probs_arr - ref_probs).mean())
        arg_match = float((mstar_probs_arr.argmax(-1) == ref_probs.argmax(-1)).mean())
        print(
            f"  {name} [{walk}] (Q={n_qry}, prefill={use_prefill_prefix}, batch={concurrent}): "
            f"max_prob_diff={max_diff:.5f}, mean_prob_diff={mean_diff:.5f}, argmax_match={arg_match:.1%}",
            flush=True,
        )
        print(f"    Row 0 ref={ref_probs[0].round(4)} mstar={mstar_probs_arr[0].round(4)}", flush=True)
        print(f"    Row 2 ref={ref_probs[2].round(4)} mstar={mstar_probs_arr[2].round(4)}", flush=True)
        assert max_diff < 3e-2 and mean_diff < 1e-2 and arg_match == 1.0, (
            f"{name} [{walk}]: probability parity diff too large: "
            f"max={max_diff}, mean={mean_diff}, argmax={arg_match:.1%}"
        )

    # 2a. Iris (3 classes, sequential: cold row 0 -> snapshot write row 1 -> restored rows 2..15).
    iris = load_iris(as_frame=True)
    df_iris = iris.frame.sample(frac=1, random_state=0).reset_index(drop=True)
    df_iris["target"] = iris.target_names[df_iris["target"]]
    iris_col_desc = {
        "sepal length (cm)": "Length of the sepal in centimeters",
        "sepal width (cm)": "Width of the sepal in centimeters",
        "petal length (cm)": "Length of the petal in centimeters",
        "petal width (cm)": "Width of the petal in centimeters",
        "target": "Iris species",
    }
    run_dataset(
        "Iris",
        df_iris,
        "Flower measurements of iris plants",
        iris_col_desc,
        n_ctx=15,
        n_qry=16,
        use_prefill_prefix=False,
        concurrent=False,
        walk="predict_encoded",
    )

    # 2b. Breast Cancer (2 classes, 30 cols, prefill_prefix -> concurrent batched suffix prefill).
    bc = load_breast_cancer(as_frame=True)
    df_bc = bc.frame.sample(frac=1, random_state=1).reset_index(drop=True)
    df_bc["target"] = bc.target_names[df_bc["target"]]
    run_dataset(
        "BreastCancer",
        df_bc,
        "Breast cancer diagnostic cell nuclei measurements",
        {"target": "Diagnosis (malignant or benign)"},
        n_ctx=32,
        n_qry=16,
        use_prefill_prefix=True,
        concurrent=True,
        walk="predict_encoded",
    )
    run_dataset(
        "BreastCancer",
        df_bc,
        "Breast cancer diagnostic cell nuclei measurements",
        {"target": "Diagnosis (malignant or benign)"},
        n_ctx=32,
        n_qry=16,
        use_prefill_prefix=False,
        concurrent=False,
        walk="predict_encoded_table",
    )

    # 2c. Real 2-node `predict` walk (raw table dicts -> tabular_encoder -> LLM), sequential & concurrent.
    if check_predict:
        run_dataset(
            "Iris",
            df_iris,
            "Flower measurements of iris plants",
            iris_col_desc,
            n_ctx=15,
            n_qry=8,
            use_prefill_prefix=False,
            concurrent=False,
            walk="predict",
        )
        run_dataset(
            "BreastCancer",
            df_bc,
            "Breast cancer diagnostic cell nuclei measurements",
            {"target": "Diagnosis (malignant or benign)"},
            n_ctx=32,
            n_qry=16,
            use_prefill_prefix=False,
            concurrent=True,
            walk="predict",
        )
        # Mixed numerical + categorical table on the 2-node `predict` walk.
        rng = np.random.default_rng(7)
        n_tot = 40
        plans = rng.choice(["free", "pro", "enterprise"], size=n_tot)
        regions = rng.choice(["us", "eu", "apac"], size=n_tot)
        spend = rng.uniform(0.0, 500.0, size=n_tot).round(2)
        churn = np.where((plans == "free") & (spend < 150.0), "churn", "retain")
        df_mix = pd.DataFrame({"plan": plans, "region": regions, "spend": spend, "target": churn})
        run_dataset(
            "MixedCatNum",
            df_mix,
            "Customer subscription retention table",
            {"plan": "Subscription tier", "region": "Billing region", "spend": "Monthly spend USD", "target": "Churn"},
            n_ctx=24,
            n_qry=8,
            use_prefill_prefix=False,
            concurrent=True,
            walk="predict",
        )
        # Whole-table multi-row `predict_table` walk (one request carries all Q query rows).
        run_dataset(
            "Iris",
            df_iris,
            "Flower measurements of iris plants",
            iris_col_desc,
            n_ctx=15,
            n_qry=16,
            use_prefill_prefix=False,
            concurrent=False,
            walk="predict_table",
        )
        run_dataset(
            "BreastCancer",
            df_bc,
            "Breast cancer diagnostic cell nuclei measurements",
            {"target": "Diagnosis (malignant or benign)"},
            n_ctx=32,
            n_qry=64,
            use_prefill_prefix=False,
            concurrent=False,
            walk="predict_table",
        )
        run_dataset(
            "MixedCatNum",
            df_mix,
            "Customer subscription retention table",
            {"plan": "Subscription tier", "region": "Billing region", "spend": "Monthly spend USD", "target": "Churn"},
            n_ctx=24,
            n_qry=16,
            use_prefill_prefix=False,
            concurrent=False,
            walk="predict_table",
        )

    print(
        "  [PASS] M* TLP matches sdm.models.kumo.KumoLabsTLP!",
        flush=True,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("url", nargs="?", default=None)
    parser.add_argument("--llm-only", action="store_true", help="Skip 2-node `predict` checks (for tlp_llm.yaml).")
    args = parser.parse_args()
    test_mamba2_kernels()
    if args.url:
        test_tlp_parity_with_sdm(args.url, check_predict=not args.llm_only)
