"""Qwen3.5 / 3.6 MoE served by mstar against HF transformers, greedy, on real weights.

GPU only; nothing here runs in CI. Three phases, each writing JSON under ``--out``:

``reference``
    HF transformers (``AutoModelForImageTextToText``, bf16), greedy with no logits
    processors, per prompt: the generated ids and, at every step, the top-k ids and
    log-probs of the raw logits. Runs in a child process, so the GPUs are free before
    mstar starts.
``serve``
    mstar with the model's serving config (``--config`` to override) and
    ``sampler.enable_logprobs``, each prompt alone and then all at once, through
    ``/generate`` at temperature 0 with ``return_token_ids`` and ``return_logprobs``.
    Writes ``run_<tag>.json``.
``openai``
    The same requests against a running OpenAI-compatible engine at ``--url`` (vLLM,
    SGLang), then ``compare``: the yardstick for how far a bf16 engine lands from the
    reference.
``compare``
    vLLM's rule for greedy parity in bf16: equal up to the first differing token, and
    there the served token is in the reference's top-k. Logits: over the steps before the
    first difference, the served log-prob of each token against the reference's.

Prompts: short text, two long ones (about 2k and 8k tokens, so the 8k one prefills in
chunks), and two images.

    python -m benchmark.qwen3_5_moe.parity all --model qwen3_5_35b_a3b --out /tmp/parity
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
IMAGES = {
    "img_umi": "hf://nvidia/Cosmos3-Edge/assets/example_action_fd_umi_first_frame.png",
    "img_av": "hf://nvidia/Cosmos3-Edge/assets/edge_action_id_av_0_output.png",
}
SHORT = {
    "capital": "What is the capital of France? Answer in one sentence.",
    "code": "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "math": "A train travels 120 km in 1.5 hours. What is its average speed in km/h? Show the steps.",
    "story": "Write a four-line poem about a lighthouse in winter.",
}
# long prompts: this repo's own prose, cut to about this many tokens, then a question
LONG = {"long_2k": 2000, "long_8k": 8000}
LONG_SOURCES = ("docs/architecture.rst", "docs/adding_models.rst", "docs/serving.rst", "AGENTS.md")
IMAGE_QUESTION = "Describe this image in two sentences."


def _image_path(ref: str) -> str:
    from huggingface_hub import hf_hub_download

    repo, _, file = ref.removeprefix("hf://").partition("/assets/")
    return hf_hub_download(repo, f"assets/{file}")


def _long_text(tokenizer, tokens: int) -> str:
    text = "\n\n".join((REPO / p).read_text() for p in LONG_SOURCES)
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) < tokens:
        raise SystemExit(f"the long sources hold {len(ids)} tokens, fewer than {tokens}")
    body = tokenizer.decode(ids[:tokens])
    return body + "\n\nIn three sentences, what is the document above about?"


def _prompts(tokenizer, no_images: bool) -> dict[str, tuple[str, str | None]]:
    prompts: dict[str, tuple[str, str | None]] = {k: (v, None) for k, v in SHORT.items()}
    prompts.update({k: (_long_text(tokenizer, n), None) for k, n in LONG.items()})
    if not no_images:
        prompts.update({k: (IMAGE_QUESTION, v) for k, v in IMAGES.items()})
    return prompts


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
        subprocess.run([sys.executable, "-m", "benchmark.qwen3_5_moe.parity", "reference", *sys.argv[2:]],
                       env=env, check=True)
        return
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    repo = _hf_repo(args.model)
    processor = AutoProcessor.from_pretrained(repo)
    tok = processor.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(
        repo, dtype=torch.bfloat16, device_map="auto" if args.ref_gpus > 1 else "cuda",
    ).eval()
    # mstar's stops (`Qwen3_5Config.stop_token_ids`): config.json's eos and the tokenizer's
    text_eos = model.config.get_text_config().eos_token_id
    stop = sorted({
        tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id,
        *([text_eos] if isinstance(text_eos, int) else text_eos or []),
    })
    rows = {}
    for key, (text, image) in _prompts(tok, args.no_images).items():
        content = [{"type": "text", "text": text}]
        if image is not None:
            content.insert(0, {"type": "image"})
        chat = processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
        if image is None:
            inputs = tok(chat, return_tensors="pt", add_special_tokens=False)
        else:
            pixels = [Image.open(_image_path(image)).convert("RGB")]
            inputs = processor(text=[chat], images=pixels, return_tensors="pt")
        inputs = inputs.to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **inputs, max_new_tokens=_max_tokens(key, args), do_sample=False, repetition_penalty=1.0,
                top_k=None, top_p=None, temperature=None,
                output_logits=True, return_dict_in_generate=True, eos_token_id=stop,
            )
        new = gen.sequences[0, inputs["input_ids"].shape[1]:].tolist()
        topk_ids, topk_lp = [], []
        for logits in gen.logits:
            lp = torch.log_softmax(logits[0].float(), dim=-1)
            values, ids = lp.topk(args.topk)
            topk_ids.append(ids.tolist())
            topk_lp.append(values.tolist())
        chosen = [
            float(torch.log_softmax(logits[0].float(), dim=-1)[t]) for logits, t in zip(gen.logits, new, strict=False)
        ]
        rows[key] = {
            "prompt_tokens": int(inputs["input_ids"].shape[1]), "ids": new, "topk": topk_ids,
            "topk_logprobs": topk_lp, "logprobs": chosen, "text": tok.decode(new, skip_special_tokens=True),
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


def _generate(url: str, text: str, image: str | None, max_tokens: int) -> dict:
    """One greedy request through ``/generate``: its ids, log-probs and text."""
    boundary = "parity-boundary"
    fields = {
        "text": text, "streaming": "false", "output_modalities": "text",
        "input_modalities": "image,text" if image else "text",
        "model_kwargs": json.dumps({
            "temperature": 0, "max_output_tokens": max_tokens, "enable_thinking": False,
            "return_token_ids": True, "return_logprobs": True, "repetition_penalty": 1.0,
        }),
    }
    parts = [
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
        for k, v in fields.items()
    ]
    if image is not None:
        data = Path(_image_path(image)).read_bytes()
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"files\"; filename=\"image.png\"\r\n"
            f"Content-Type: image/png\r\n\r\n".encode() + data + b"\r\n"
        )
    body = b"".join(parts) + f"--{boundary}--\r\n".encode()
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

    tok = AutoTokenizer.from_pretrained(_hf_repo(args.model))
    prompts = _prompts(tok, args.no_images)
    env = {"CUDA_VISIBLE_DEVICES": args.gpus} if args.gpus else {}
    with tempfile.TemporaryDirectory(prefix="moe-parity-") as tmp:
        config = _serving_config(args, Path(tmp))
        server = ManagedServer(args.model, config=str(config), env=env, log_path=args.out / f"server_{args.tag}.log")
        with server:
            url = server.url
            single = {k: _generate(url, t, i, _max_tokens(k, args)) for k, (t, i) in prompts.items()}
            with concurrent.futures.ThreadPoolExecutor(len(prompts)) as pool:
                futures = {k: pool.submit(_generate, url, t, i, _max_tokens(k, args)) for k, (t, i) in prompts.items()}
                mixed = {k: f.result() for k, f in futures.items()}
    _write(args.out / f"run_{args.tag}.json", {"single": single, "mixed": mixed})


def _chat(url: str, model: str, text: str, image: str | None, max_tokens: int) -> dict:
    """One greedy chat completion from an OpenAI-compatible engine (vLLM, SGLang): its ids,
    log-probs and text."""
    content: list[dict] = [{"type": "text", "text": text}]
    if image is not None:
        data = base64.b64encode(Path(_image_path(image)).read_bytes()).decode()
        content.insert(0, {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}})
    body = {
        "model": model, "messages": [{"role": "user", "content": content}], "temperature": 0,
        "max_tokens": max_tokens, "logprobs": True, "return_token_ids": True,
        "chat_template_kwargs": {"enable_thinking": False}, "repetition_penalty": 1.0,
    }
    req = urllib.request.Request(
        f"{url}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as r:
        choice = json.loads(r.read())["choices"][0]
    logprobs = [t["logprob"] for t in choice["logprobs"]["content"]]
    ids = choice["token_ids"]
    if choice.get("finish_reason") == "stop" and len(ids) == len(logprobs) + 1:
        logprobs.append(0.0)  # the stop token, which some engines leave out of the log-probs
    return {"ids": ids, "logprobs": logprobs, "text": choice["message"]["content"]}


def openai(args) -> None:
    """The same prompts against a running OpenAI-compatible server at ``--url``, to judge
    mstar's distance from the reference against another engine's."""
    from transformers import AutoTokenizer

    repo = _hf_repo(args.model)
    prompts = _prompts(AutoTokenizer.from_pretrained(repo), args.no_images)
    single = {k: _chat(args.url, repo, t, i, _max_tokens(k, args)) for k, (t, i) in prompts.items()}
    with concurrent.futures.ThreadPoolExecutor(len(prompts)) as pool:
        futures = {k: pool.submit(_chat, args.url, repo, t, i, _max_tokens(k, args)) for k, (t, i) in prompts.items()}
        mixed = {k: f.result() for k, f in futures.items()}
    _write(args.out / f"run_{args.tag}.json", {"single": single, "mixed": mixed})


# --- compare -----------------------------------------------------------------------------

def _agree(ids: list[int], ref: dict) -> dict:
    """vLLM's greedy rule: equal up to the first difference, and there mstar's token is
    in the reference's top-k. Past that the two continue from different prefixes."""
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
            print(f"{mode:6s} {key:9s} match {verdict['tokens']:>7s} diverged={verdict['diverged']!s:5s} "
                  f"pass={verdict['pass']!s:5s} |dlogp| max {verdict['logprob_max_abs_diff']:.4f} "
                  f"mean {verdict['logprob_mean_abs_diff']:.4f}")
    _write(args.out / f"compare_{args.tag}.json", report)
    print(f"{len(report) - failed}/{len(report)} pass")
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("phase", choices=("reference", "serve", "openai", "compare", "all"))
    parser.add_argument("--model", default="qwen3_5_35b_a3b")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", help="serving config (default: the model's DEFAULT_CONFIGS one)")
    parser.add_argument("--tag", default="default", help="names the serve/compare outputs, per config")
    parser.add_argument("--gpus", help="CUDA_VISIBLE_DEVICES for the server")
    parser.add_argument("--url", help="openai: a running OpenAI-compatible server, e.g. http://127.0.0.1:8000")
    parser.add_argument("--ref-gpus", type=int, default=1, help="> 1 spreads the reference over the visible GPUs")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--long-tokens", type=int, default=48)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--no-images", action="store_true")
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
