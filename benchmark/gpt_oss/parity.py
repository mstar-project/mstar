"""gpt-oss served by mstar against HF transformers, greedy, on real weights.

GPU only; nothing here runs in CI. Phases, each writing JSON under ``--out``:

``reference``
    transformers' ``GptOssForCausalLM`` with its MXFP4 experts dequantized to bf16 (``Mxfp4Config(dequantize=
    True)``) and eager attention (the sinks' own path), greedy with no logits processors, per prompt: the generated
    ids and, at every step, the top-k ids and log-probs of the raw logits. In a child process, so the GPUs are free
    before mstar starts.
``serve``
    mstar with the model's serving config (``--config`` to override) and ``sampler.enable_logprobs``, each prompt
    alone and then all at once, through ``/generate`` at temperature 0 with ``return_token_ids`` and
    ``return_logprobs``. Writes ``run_<tag>.json``.
``openai``
    The reference's own prompt ids against a running OpenAI-compatible engine at ``--url`` (vLLM, SGLang), through
    ``/v1/completions``: the yardstick for how far another engine lands from the reference.
``compare``
    vLLM's rule for greedy parity in bf16: equal up to the first differing token, and there the served token is in
    the reference's top-k. Logits: over the steps before the first difference, the served log-prob of each token
    against the reference's.

Every prompt is one user turn under the checkpoint's harmony template at the default reasoning effort, so each
reply opens with the analysis channel. The short ones fit the 128-token window of the sliding layers and their
replies cross it; the long ones (about 1k and 4k tokens) prefill well past it, the 4k one in chunks.

    python -m benchmark.gpt_oss.parity all --model gpt_oss_20b --out /tmp/parity
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import math
import os
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SHORT = {
    "capital": "What is the capital of France? Answer in one sentence.",
    "code": "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "math": "A train travels 120 km in 1.5 hours. What is its average speed in km/h? Show the steps.",
    "story": "Write a four-line poem about a lighthouse in winter.",
}
# long prompts: this repo's own prose, cut to about this many tokens, then a question
LONG = {"long_1k": 1000, "long_4k": 4000}
LONG_SOURCES = ("docs/architecture.rst", "docs/adding_models.rst", "AGENTS.md")


def _long_text(tokenizer, tokens: int) -> str:
    text = "\n\n".join((REPO / p).read_text() for p in LONG_SOURCES)
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) < tokens:
        raise SystemExit(f"the long sources hold {len(ids)} tokens, fewer than {tokens}")
    return tokenizer.decode(ids[:tokens]) + "\n\nIn three sentences, what is the document above about?"


def _prompts(tokenizer) -> dict[str, str]:
    return {**SHORT, **{k: _long_text(tokenizer, n) for k, n in LONG.items()}}


def _hf_repo(model: str) -> str:
    from mstar.model.registry import model_init_kwargs

    return model_init_kwargs(model)["model_path_hf"]


def _max_tokens(key: str, args) -> int:
    return args.long_tokens if key in LONG else args.max_tokens


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1))


# --- reference ---------------------------------------------------------------------------

def reference(args) -> None:
    if os.environ.get("_PARITY_CHILD") != "1":
        # the caller's directory, so a relative --out means the same place in both processes
        path = os.pathsep.join(p for p in (str(REPO), os.environ.get("PYTHONPATH")) if p)
        env = {**os.environ, "_PARITY_CHILD": "1", "PYTHONPATH": path}
        subprocess.run([sys.executable, "-m", "benchmark.gpt_oss.parity", "reference", *sys.argv[2:]],
                       env=env, check=True)
        return
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, Mxfp4Config

    from mstar.model.gpt_oss.config import GptOssConfig

    repo = _hf_repo(args.model)
    tok = AutoTokenizer.from_pretrained(repo)
    model = AutoModelForCausalLM.from_pretrained(
        repo, dtype=torch.bfloat16, quantization_config=Mxfp4Config(dequantize=True),
        attn_implementation="eager", device_map="auto" if args.ref_gpus > 1 else "cuda",
    ).eval()
    from huggingface_hub import snapshot_download

    stop = list(GptOssConfig.from_hf(snapshot_download(repo, allow_patterns=["*.json"])).stop_token_ids)
    rows = {}
    for key, text in _prompts(tok).items():
        ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True)["input_ids"].to(model.device)
        with torch.no_grad():
            gen = model.generate(
                input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=_max_tokens(key, args),
                do_sample=False, top_k=None, top_p=None, temperature=None, repetition_penalty=1.0,
                output_logits=True, return_dict_in_generate=True, eos_token_id=stop,
            )
        new = gen.sequences[0, ids.shape[1]:].tolist()
        topk_ids, topk_lp, chosen = [], [], []
        for logits, t in zip(gen.logits, new, strict=False):
            lp = torch.log_softmax(logits[0].float(), dim=-1)
            values, top = lp.topk(args.topk)
            topk_ids.append(top.tolist())
            topk_lp.append(values.tolist())
            chosen.append(float(lp[t]))
        rows[key] = {
            "prompt_tokens": int(ids.shape[1]), "prompt_ids": ids[0].tolist(), "ids": new, "topk": topk_ids,
            "topk_logprobs": topk_lp, "logprobs": chosen, "text": tok.decode(new),
        }
        print(f"reference {key}: {rows[key]['prompt_tokens']} prompt tokens, {len(new)} generated", flush=True)
    _write(args.out / "reference.json", {"repo": repo, "rows": rows})


# --- serve -------------------------------------------------------------------------------

def _serving_config(args, workdir: Path) -> Path:
    import yaml

    from mstar.cli.main import DEFAULT_CONFIGS

    path = Path(args.config) if args.config else REPO / "configs" / DEFAULT_CONFIGS[args.model]
    config = yaml.safe_load(path.read_text())
    config.setdefault("resources", {}).setdefault("sampler", {})["enable_logprobs"] = True
    out = workdir / path.name
    out.write_text(yaml.safe_dump(config, sort_keys=False))
    return out


def _generate(url: str, text: str, max_tokens: int) -> dict:
    """One greedy request through ``/generate``: its ids, log-probs and text."""
    boundary = "parity-boundary"
    fields = {
        "text": text, "streaming": "false", "output_modalities": "text", "input_modalities": "text",
        "model_kwargs": json.dumps({
            "temperature": 0, "max_output_tokens": max_tokens, "return_token_ids": True, "return_logprobs": True,
            "repetition_penalty": 1.0,
        }),
    }
    body = b"".join(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
        for k, v in fields.items()
    ) + f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        f"{url}/generate", data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            out = json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read()[:500]!r}") from e
    ids, logprobs, text_bytes = [], [], b""
    for chunk in out["outputs"]["text"]:
        meta = chunk.get("metadata") or {}
        ids += meta.get("token_ids", [])
        logprobs += meta.get("logprobs", [])
        text_bytes += base64.b64decode(chunk["data"])
    return {"ids": ids, "logprobs": logprobs, "text": text_bytes.decode(errors="replace")}


def serve(args) -> None:
    from transformers import AutoTokenizer

    from benchmark.eval.server import ManagedServer

    prompts = _prompts(AutoTokenizer.from_pretrained(_hf_repo(args.model)))
    env = {"CUDA_VISIBLE_DEVICES": args.gpus} if args.gpus else {}
    with tempfile.TemporaryDirectory(prefix="gptoss-parity-") as tmp:
        config = _serving_config(args, Path(tmp))
        server = ManagedServer(args.model, config=str(config), env=env, log_path=args.out / f"server_{args.tag}.log")
        with server:
            url = server.url
            single = {k: _generate(url, t, _max_tokens(k, args)) for k, t in prompts.items()}
            with concurrent.futures.ThreadPoolExecutor(len(prompts)) as pool:
                futures = {k: pool.submit(_generate, url, t, _max_tokens(k, args)) for k, t in prompts.items()}
                mixed = {k: f.result() for k, f in futures.items()}
    _write(args.out / f"run_{args.tag}.json", {"single": single, "mixed": mixed})


def _complete(url: str, model: str, prompt_ids: list[int], max_tokens: int) -> dict:
    """One greedy completion of the reference's own prompt ids from an OpenAI-compatible engine (vLLM, SGLang): its
    ids, log-probs and text. Token ids, not a chat: an engine's own harmony renderer needn't match the template's."""
    body = {
        "model": model, "prompt": prompt_ids, "temperature": 0, "max_tokens": max_tokens, "logprobs": 1,
        "return_token_ids": True, "repetition_penalty": 1.0, "skip_special_tokens": False,
    }
    req = urllib.request.Request(
        f"{url}/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as r:
        choice = json.loads(r.read())["choices"][0]
    logprobs = [float(x) for x in (choice.get("logprobs") or {}).get("token_logprobs") or []]
    ids = choice.get("token_ids") or []
    if choice.get("finish_reason") == "stop" and len(ids) == len(logprobs) + 1:
        logprobs.append(0.0)  # the stop token, which some engines leave out of the log-probs
    return {"ids": ids, "logprobs": logprobs, "text": choice.get("text") or ""}


def openai(args) -> None:
    ref = json.loads((args.out / "reference.json").read_text())
    repo, rows = ref["repo"], ref["rows"]
    single = {k: _complete(args.url, repo, r["prompt_ids"], _max_tokens(k, args)) for k, r in rows.items()}
    with concurrent.futures.ThreadPoolExecutor(len(rows)) as pool:
        futures = {k: pool.submit(_complete, args.url, repo, r["prompt_ids"], _max_tokens(k, args))
                   for k, r in rows.items()}
        mixed = {k: f.result() for k, f in futures.items()}
    _write(args.out / f"run_{args.tag}.json", {"single": single, "mixed": mixed})


# --- compare -----------------------------------------------------------------------------

def _agree(ids: list[int], ref: dict) -> dict:
    """vLLM's greedy rule: equal up to the first difference, and there the served token is in the reference's
    top-k. Past that the two continue from different prefixes."""
    want = ref["ids"]
    for t, (got, exp) in enumerate(zip(ids, want, strict=False)):
        if got != exp:
            return {"match": t, "diverged": True, "pass": got in ref["topk"][t]}
    return {"match": min(len(ids), len(want)), "diverged": False, "pass": len(ids) == len(want)}


def compare(args) -> int:
    ref = json.loads((args.out / "reference.json").read_text())["rows"]
    ours = json.loads((args.out / f"run_{args.tag}.json").read_text())
    failed = 0
    report = {}
    for mode in ("single", "mixed"):
        if set(ours.get(mode, {})) != set(ref):
            raise SystemExit(f"{mode}: served {sorted(ours.get(mode, {}))}, the reference has {sorted(ref)}")
        for key, row in ours[mode].items():
            if len(row["logprobs"]) != len(row["ids"]) or not all(math.isfinite(x) for x in row["logprobs"]):
                raise SystemExit(f"{mode}/{key}: {len(row['ids'])} ids but {len(row['logprobs'])} finite log-probs")
            verdict = _agree(row["ids"], ref[key])
            n = verdict["match"]
            deltas = [abs(a - b) for a, b in zip(row["logprobs"][:n], ref[key]["logprobs"][:n], strict=False)]
            verdict["logprob_max_abs_diff"] = max(deltas, default=0.0)
            verdict["logprob_mean_abs_diff"] = sum(deltas) / len(deltas) if deltas else 0.0
            verdict["tokens"] = f"{n}/{len(ref[key]['ids'])}"
            report[f"{mode}/{key}"] = verdict
            failed += not verdict["pass"]
            print(f"{mode:6s} {key:8s} match {verdict['tokens']:>7s} diverged={verdict['diverged']!s:5s} "
                  f"pass={verdict['pass']!s:5s} |dlogp| max {verdict['logprob_max_abs_diff']:.4f} "
                  f"mean {verdict['logprob_mean_abs_diff']:.4f}")
    _write(args.out / f"compare_{args.tag}.json", report)
    print(f"{len(report) - failed}/{len(report)} pass")
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("phase", choices=("reference", "serve", "openai", "compare", "all"))
    parser.add_argument("--model", default="gpt_oss_20b")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", help="serving config (default: the model's DEFAULT_CONFIGS one)")
    parser.add_argument("--tag", default="default", help="names the serve/compare outputs, per config")
    parser.add_argument("--gpus", help="CUDA_VISIBLE_DEVICES for the server")
    parser.add_argument("--url", help="openai: a running OpenAI-compatible server, e.g. http://127.0.0.1:8000")
    parser.add_argument("--ref-gpus", type=int, default=1, help="> 1 spreads the reference over the visible GPUs")
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--long-tokens", type=int, default=48)
    parser.add_argument("--topk", type=int, default=5)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase in ("reference", "all"):
        reference(args)
    if args.phase in ("serve", "all"):
        serve(args)
    if args.phase == "openai":
        openai(args)
    if args.phase in ("compare", "all", "openai"):
        return compare(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
