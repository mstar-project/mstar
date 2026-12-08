"""Qwen3-Omni text-to-text over OpenAI chat: one client for M* and vllm-omni alike.

Closed loop at a fixed concurrency: each worker sends its next request when its last
one finishes. Every request is greedy, text out only, and asks for exactly
``--output-len`` tokens with ``ignore_eos``; the count per request comes from the
engine's ``usage`` where it reports one, else from the streamed deltas (one per token
on both engines). ``off_length`` counts requests whose output was not that length,
so a run where an engine ignored ``ignore_eos`` or ``max_tokens`` is visible; its
tok/s does not compare.

usage: python benchmark/qwen3_omni/t2t_bench.py --url http://127.0.0.1:8100 --model qwen3_omni \
    --concurrency 64 --requests 512 --out results.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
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
    label: str
    concurrency: int
    requests: int
    failed: int
    off_length: int
    min_output_tokens: int
    max_output_tokens: int
    wall_s: float
    output_tok_s: float
    req_s: float
    ttft_ms: dict = field(default_factory=dict)
    itl_ms: dict = field(default_factory=dict)
    latency_s: dict = field(default_factory=dict)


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


async def one(session, url: str, model: str, text: str, max_tokens: int) -> Result:
    body = {"model": model, "messages": [{"role": "user", "content": text}], "modalities": ["text"],
            "temperature": 0.0, "max_tokens": max_tokens, "ignore_eos": True, "stream": True,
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
                    if choice.get("delta", {}).get("content"):
                        first = first or time.perf_counter()
                        chunks += 1
    except Exception as e:  # noqa: BLE001
        return Result(0, 0, 0, None, False, repr(e))
    end = time.perf_counter()
    tokens = reported if reported is not None else chunks
    first = first or end
    itl = (end - first) / (tokens - 1) if tokens > 1 else None
    return Result(first - start, end - start, tokens, itl, True)


async def run(args) -> Summary:
    texts = _texts(args.requests + args.warmup)
    timeout = aiohttp.ClientTimeout(total=3600)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as session:
        async def drain(items):
            queue = list(items)
            results: list[Result] = []

            async def worker():
                while queue:
                    results.append(await one(session, args.url, args.model, queue.pop(0), args.output_len))
            await asyncio.gather(*(worker() for _ in range(args.concurrency)))
            return results

        await drain(texts[: args.warmup])
        start = time.perf_counter()
        results = await drain(texts[args.warmup:])
        wall = time.perf_counter() - start
    ok = [r for r in results if r.ok]
    errors = sorted({r.error for r in results if not r.ok})
    if errors:
        print("errors:", errors[:3])
    tokens = [r.tokens for r in ok] or [0]
    return Summary(
        label=args.label, concurrency=args.concurrency, requests=len(results), failed=len(results) - len(ok),
        off_length=sum(1 for r in ok if r.tokens != args.output_len),
        min_output_tokens=min(tokens), max_output_tokens=max(tokens), wall_s=round(wall, 2),
        output_tok_s=round(sum(r.tokens for r in ok) / wall, 1), req_s=round(len(ok) / wall, 3),
        ttft_ms=_stats([r.ttft for r in ok], 1000), itl_ms=_stats([r.itl for r in ok if r.itl], 1000),
        latency_s=_stats([r.latency for r in ok]),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--model", required=True, help="the served model's name")
    p.add_argument("--label", default="")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--requests", type=int, default=64)
    p.add_argument("--warmup", type=int, default=16)
    p.add_argument("--output-len", type=int, default=256)
    p.add_argument("--out")
    args = p.parse_args()
    summary = asyncio.run(run(args))
    print(json.dumps(asdict(summary)))
    if args.out:
        with open(args.out, "a") as f:
            f.write(json.dumps(asdict(summary)) + "\n")


if __name__ == "__main__":
    main()
