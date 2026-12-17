"""Benchmark vLLM 0.30 on the EXACT same exported prompts, verdicts, and weights as M*.

Uses TLP's own vLLM setup (`enable_prompt_embeds=True`, `enable_prefix_caching=True`,
`mamba_cache_mode="align"`, `prefix_match_unit=16`, `shared_start` prefix warming,
`logprobs_mode="processed_logprobs"`, `allowed_token_ids=option_ids`) against the
exact ``lm/`` weights + ``table_tokens``/``column_tokens`` from
``nvidia/Kumo-Labs-Tabular-Language-Predictor``.
"""

from __future__ import annotations

import argparse
import json
import os
import string
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoTokenizer


def renormalize(top_logprobs: dict[int, float], letters: list[int]) -> np.ndarray:
    vals = np.array([float(top_logprobs[t]) for t in letters], dtype=np.float64)
    probs = np.exp(vals - vals.max())
    return (probs / probs.sum()).astype(np.float32)


def build_prompt_embeds(
    embed_weight: torch.Tensor,
    verdict_pad_id: int,
    row_ids_list: list[list[int]],
    verdicts_bf16: torch.Tensor,
) -> list[dict[str, torch.Tensor]]:
    """Build vLLM ``{"prompt_embeds": (L, H)}`` tensors identical to TLP's ``VLLMEngine``."""
    prompts = []
    for i, ids_list in enumerate(row_ids_list):
        ids = torch.tensor(ids_list, dtype=torch.long)
        emb = embed_weight.index_select(0, ids).clone()
        mask = ids == verdict_pad_id
        emb[mask] = verdicts_bf16[i].to(emb.dtype)
        prompts.append({"prompt_embeds": emb})
    return prompts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    case_files = json.loads((out_dir / "cases_manifest.json").read_text())
    mstar_results = json.loads((out_dir / "mstar_results.json").read_text())

    snap_dir = Path(
        snapshot_download("nvidia/Kumo-Labs-Tabular-Language-Predictor", revision="v1")
    )
    lm_dir = snap_dir / "lm"
    tok_dir = snap_dir / "tokenizer"
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))

    # Build the unified CPU embedding table (vocab + 4 table + 4 col + 1 dummy verdict row).
    with safe_open(str(lm_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        vocab_emb = f.get_tensor("model.embeddings.weight").to(torch.bfloat16)
    with safe_open(str(snap_dir / "tabular.safetensors"), framework="pt", device="cpu") as f:
        table_tok = f.get_tensor("table_tokens").to(torch.bfloat16)
        col_tok = f.get_tensor("column_tokens").to(torch.bfloat16)
    vocab_size, hidden_size = vocab_emb.shape
    verdict_pad_id = vocab_size + 8
    embed_weight = torch.cat(
        [vocab_emb, table_tok, col_tok, torch.zeros(1, hidden_size, dtype=torch.bfloat16)],
        dim=0,
    )

    option_ids_all = [
        tokenizer(f" {c}", add_special_tokens=False)["input_ids"][0]
        for c in string.ascii_uppercase[:8]
    ]

    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from vllm import LLM, SamplingParams

    # Match TLP's exact NemotronH vLLM engine settings (tlp/nn/vllm_engine.py + tlp/nn/_llm.py).
    engine = LLM(
        model=str(lm_dir),
        tokenizer=str(tok_dir),
        dtype="bfloat16",
        gpu_memory_utilization=0.65,
        max_model_len=65536,
        max_num_batched_tokens=32768,
        max_num_seqs=256,
        enable_prompt_embeds=True,
        enable_prefix_caching=True,
        logprobs_mode="processed_logprobs",
        max_logprobs=32,
        mamba_cache_mode="align",
        prefix_match_unit=16,
        attention_config={"backend": "FLASH_ATTN", "flash_attn_version": 2},
    )

    # Warmup vLLM once.
    warm_case = torch.load(case_files[0], map_location="cpu", weights_only=False)
    warm_prompts = build_prompt_embeds(
        embed_weight, verdict_pad_id, warm_case["row_ids_list"][:2], warm_case["verdicts_bf16"][:2],
    )
    engine.generate(
        warm_prompts,
        SamplingParams(max_tokens=1, temperature=0.0, allowed_token_ids=option_ids_all[:2], logprobs=32),
        use_tqdm=False,
    )

    vllm_results = []
    for case_path, mrec in zip(case_files, mstar_results, strict=True):
        c = torch.load(case_path, map_location="cpu", weights_only=False)
        q = c["q"]
        letters = option_ids_all[: len(c["classes"])]
        params = SamplingParams(
            max_tokens=1,
            temperature=0.0,
            allowed_token_ids=letters,
            logprobs=max(32, len(letters)),
        )

        # Time BOTH: (a) prompt_embeds build + vLLM generate, and (b) vLLM generate only (pre-built embeds).
        gen_times = []
        e2e_llm_times = []
        vllm_probs = None
        for _ in range(args.repeats):
            engine.reset_prefix_cache()
            t_build0 = time.perf_counter()
            prompts = build_prompt_embeds(embed_weight, verdict_pad_id, c["row_ids_list"], c["verdicts_bf16"])
            t_gen0 = time.perf_counter()

            # Match tlp/nn/vllm_engine.py: warm shared_start when Q >= 2 (required for Mamba align prefix cache!).
            if q >= 2:
                pfx_len = c["prefix_tokens"]
                start_prompt = {"prompt_embeds": prompts[0]["prompt_embeds"][:pfx_len]}
                engine.generate([start_prompt], SamplingParams(max_tokens=1, temperature=0.0), use_tqdm=False)
            outputs = engine.generate(prompts, params, use_tqdm=False)
            t_end = time.perf_counter()

            gen_times.append(t_end - t_gen0)
            e2e_llm_times.append(t_end - t_build0)
            vllm_probs = np.stack([
                renormalize({t: p.logprob for t, p in out.outputs[0].logprobs[0].items()}, letters)
                for out in outputs
            ])

        med_gen_s = float(np.median(gen_times))
        med_e2e_llm_s = float(np.median(e2e_llm_times))
        mstar_probs = np.asarray(c["mstar_probs"], dtype=np.float32)
        max_diff = float(np.abs(vllm_probs - mstar_probs).max())
        mean_diff = float(np.abs(vllm_probs - mstar_probs).mean())
        argmax_agree = float((vllm_probs.argmax(-1) == mstar_probs.argmax(-1)).mean())

        vrec = {
            **mrec,
            "vllm_gen_s": med_gen_s,
            "vllm_llm_with_build_s": med_e2e_llm_s,
            "vllm_gen_ms_per_q": 1000.0 * med_gen_s / q,
            "vllm_llm_with_build_ms_per_q": 1000.0 * med_e2e_llm_s / q,
            "vllm_total_s": c["encoder_s"] + med_e2e_llm_s,
            "vllm_total_ms_per_q": 1000.0 * (c["encoder_s"] + med_e2e_llm_s) / q,
            "speedup_mstar_vs_vllm_llm": med_e2e_llm_s / mrec["mstar_llm_s"],
            "speedup_mstar_vs_vllm_gen": med_gen_s / mrec["mstar_llm_s"],
            "mstar_vs_vllm_max_prob_diff": max_diff,
            "mstar_vs_vllm_mean_prob_diff": mean_diff,
            "mstar_vs_vllm_argmax_agree": argmax_agree,
        }
        vllm_results.append(vrec)
        print(
            f"[{c['suite']:5s}] k={c['k']:5d} cols={c['cols']:3d} Q={q:3d} tok={c['prompt_tokens']:5d} | "
            f"M*={mrec['mstar_llm_ms_per_q']:6.2f} ms/q | "
            f"vLLM(gen)={vrec['vllm_gen_ms_per_q']:6.2f} ms/q | "
            f"vLLM(+emb)={vrec['vllm_llm_with_build_ms_per_q']:6.2f} ms/q | "
            f"ratio(vLLM/M*)={vrec['speedup_mstar_vs_vllm_llm']:.2f}x | "
            f"diff={max_diff:.4f} (agree={argmax_agree:.0%})",
            flush=True,
        )

    (out_dir / "combined_results.json").write_text(json.dumps(vllm_results, indent=2))
    print(f"Saved combined results to {out_dir / 'combined_results.json'}", flush=True)


if __name__ == "__main__":
    main()
