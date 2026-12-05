"""GLM-5.3-Flash over OpenAI chat, image prompts: one client for M* and vLLM alike.

Closed loop at a fixed concurrency: each worker sends its next request when its last one finishes. Every request is
greedy with a fixed output length (``ignore_eos``), so both engines generate the same number of tokens; a run whose
mean output falls short of it is flagged (``short_output``). Output tokens come from the engine's ``usage``
(``stream_options.include_usage``), else from the streamed chunks.

Workloads:
- ``text``: short questions (benchmark/assets/simple_text_queries.txt)
- ``image``: one Food-101 image (as stored, ~512 px, a few hundred tokens) and a question
- ``two_images``: two of them and a question comparing them

Every image is its own, from ``--offset`` on: vLLM caches processed media and prefixes across requests, and would
otherwise serve repeats from its cache. The Food-101 shard comes from the HF Hub (``ethz/food101``), or its cache.

The server takes images only in a deployment with vision on, e.g.
``mstar serve glm5_next --config configs/glm5_next_tp2_vision.yaml --port 8000``; the default TP8 config serves text.

usage: python benchmark/glm5_next/bench_vision.py --url http://127.0.0.1:8000 --engine mstar \
    --model glm5_next --workload image --concurrency 16 --requests 96 --out results.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import statistics
import time
from dataclasses import asdict, dataclass, field

import aiohttp

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@dataclass
class Result:
    ttft: float
    latency: float
    tokens: int
    itl: float | None
    ok: bool
    error: str = ""


@dataclass
class Summary:
    engine: str
    workload: str
    concurrency: int
    requests: int
    failed: int
    wall_s: float
    output_tok_s: float
    req_s: float
    ttft_ms: dict = field(default_factory=dict)
    itl_ms: dict = field(default_factory=dict)
    latency_s: dict = field(default_factory=dict)
    mean_output_tokens: float = 0.0
    # the mean output fell short of the length asked for: tok/s doesn't compare
    short_output: bool = False


def _stats(xs: list[float], scale: float = 1.0) -> dict:
    if not xs:
        return {}
    xs = sorted(x * scale for x in xs)
    pick = lambda q: xs[min(len(xs) - 1, int(q * len(xs)))]  # noqa: E731
    return {"mean": round(statistics.fmean(xs), 2), "p50": round(pick(0.5), 2), "p90": round(pick(0.9), 2),
            "p99": round(pick(0.99), 2)}


def _texts(n: int) -> list[str]:
    path = os.path.join(REPO, "benchmark/assets/simple_text_queries.txt")
    lines = [line.strip() for line in open(path) if line.strip()]
    return [lines[i % len(lines)] for i in range(n)]


def _images(n: int, offset: int) -> list[str]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    # one shard of Food-101's train split (~9.4k images, ~0.5 GB), fetched on first use
    path = hf_hub_download("ethz/food101", "data/train-00000-of-00008.parquet", repo_type="dataset")
    rows = pq.read_table(path, columns=["image"]).slice(offset, n).to_pylist()
    if len(rows) < n:
        raise ValueError(f"only {len(rows)} images from offset {offset}; every request needs its own")
    return [base64.b64encode(r["image"]["bytes"]).decode() for r in rows]


def _image_part(data: str) -> dict:
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}


def build(workload: str, n: int, offset: int) -> list[list[dict]]:
    """The chat content of each request."""
    if workload == "text":
        return [[{"type": "text", "text": t}] for t in _texts(n)]
    if workload == "image":
        return [[_image_part(i), {"type": "text", "text": "Describe this image in detail."}]
                for i in _images(n, offset)]
    images = _images(2 * n, offset)
    return [[_image_part(images[2 * i]), _image_part(images[2 * i + 1]),
             {"type": "text", "text": "How do these two dishes differ?"}] for i in range(n)]


async def one(session, url, model, content, max_tokens) -> Result:
    # every engine here reports usage when asked: a streamed chunk may carry several tokens, or none
    body = {"model": model, "messages": [{"role": "user", "content": content}], "temperature": 0.0,
            "stream": True, "max_tokens": max_tokens, "ignore_eos": True,
            "stream_options": {"include_usage": True}}
    start = time.perf_counter()
    first, reported, chunks = None, None, 0
    try:
        async with session.post(f"{url}/v1/chat/completions", json=body) as r:
            if r.status != 200:
                return Result(0, 0, 0, None, False, f"{r.status}: {(await r.text())[:200]}")
            async for raw in r.content:
                line = raw.strip()
                if not line.startswith(b"data: ") or line == b"data: [DONE]":
                    continue
                chunk = json.loads(line[6:])
                if chunk.get("usage"):
                    reported = chunk["usage"].get("completion_tokens") or reported
                for choice in chunk.get("choices", []):
                    delta = choice.get("delta", {})
                    if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                        if first is None:
                            first = time.perf_counter()
                        chunks += 1
    except Exception as e:  # noqa: BLE001
        return Result(0, 0, 0, None, False, repr(e))
    end = time.perf_counter()
    tokens = reported if reported is not None else chunks
    first = first or end
    itl = (end - first) / (tokens - 1) if tokens > 1 else None
    return Result(first - start, end - start, tokens, itl, True)


async def run(args) -> Summary:
    work = build(args.workload, args.requests + args.warmup, args.offset)
    timeout = aiohttp.ClientTimeout(total=1800)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as session:
        async def drain(items):
            queue = list(items)
            results: list[Result] = []

            async def worker():
                while queue:
                    content = queue.pop(0)
                    results.append(await one(session, args.url, args.model, content, args.output_len))
            await asyncio.gather(*(worker() for _ in range(args.concurrency)))
            return results

        await drain(work[: args.warmup])
        start = time.perf_counter()
        results = await drain(work[args.warmup:])
        wall = time.perf_counter() - start
    ok = [r for r in results if r.ok]
    errors = sorted({r.error for r in results if not r.ok})
    if errors:
        print("errors:", errors[:3])
    mean_tokens = statistics.fmean(r.tokens for r in ok) if ok else 0.0
    return Summary(
        engine=args.engine, workload=args.workload, concurrency=args.concurrency, requests=len(results),
        failed=len(results) - len(ok), wall_s=round(wall, 2),
        output_tok_s=round(sum(r.tokens for r in ok) / wall, 1), req_s=round(len(ok) / wall, 3),
        ttft_ms=_stats([r.ttft for r in ok], 1000), itl_ms=_stats([r.itl for r in ok if r.itl], 1000),
        latency_s=_stats([r.latency for r in ok]), mean_output_tokens=round(mean_tokens, 1),
        short_output=mean_tokens < args.output_len,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--engine", choices=["mstar", "vllm", "sglang"], required=True)
    p.add_argument("--model", default="glm5_next", help="the served model's name")
    p.add_argument("--workload", choices=["text", "image", "two_images"], required=True)
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--requests", type=int, default=32)
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--output-len", type=int, default=128)
    p.add_argument("--offset", type=int, default=0, help="the first image; give each run its own range")
    p.add_argument("--out")
    args = p.parse_args()
    summary = asyncio.run(run(args))
    print(json.dumps(asdict(summary)))
    if args.out:
        with open(args.out, "a") as f:
            f.write(json.dumps(asdict(summary)) + "\n")


if __name__ == "__main__":
    main()
