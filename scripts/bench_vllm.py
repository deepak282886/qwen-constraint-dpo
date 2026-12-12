"""Concurrency benchmark for a vLLM OpenAI-compatible server.

Fixed prompt set, 128 output tokens, greedy, C concurrent in-flight requests, 3 repetitions.
Reports per-request p50/p99 latency and aggregate output throughput.

Usage: python scripts/bench_vllm.py --base-url http://127.0.0.1:8000 --model m --concurrency 4 --reps 3
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time

import aiohttp

PROMPTS = [
    "Explain how a refrigerator keeps food cold.",
    "Write a short paragraph about the history of the bicycle.",
    "List three benefits of regular exercise.",
    "Describe the water cycle in plain language.",
    "What makes a good job interview answer?",
    "Explain why leaves change colour in autumn.",
    "Give a brief summary of how vaccines are tested.",
    "Describe what a balanced diet looks like.",
]


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = max(0, min(len(xs) - 1, int(round((p / 100) * (len(xs) - 1)))))
    return xs[k]


async def one(session, url, model, prompt, max_tokens):
    payload = {"model": model, "prompt": prompt, "max_tokens": max_tokens,
               "temperature": 0.0, "stream": False}
    t0 = time.perf_counter()
    async with session.post(url, json=payload) as r:
        data = await r.json()
    dt = time.perf_counter() - t0
    return dt, data["usage"]["completion_tokens"]


async def run(args):
    url = args.base_url.rstrip("/") + "/v1/completions"
    results = {}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as s:
        # warmup
        for p in PROMPTS[:2]:
            await one(s, url, args.model, p, args.max_tokens)

        for c in args.concurrency:
            lat_all, toks_all = [], []
            t_start = time.perf_counter()
            for rep in range(args.reps):
                sem = asyncio.Semaphore(c)

                async def task(p):
                    async with sem:
                        return await one(s, url, args.model, p, args.max_tokens)

                jobs = [task(PROMPTS[i % len(PROMPTS)]) for i in range(c * args.reps)]
                for dt, ntok in await asyncio.gather(*jobs):
                    lat_all.append(dt)
                    toks_all.append(ntok)
            wall = time.perf_counter() - t_start
            results[c] = {
                "requests": len(lat_all),
                "p50_ms": round(pct(lat_all, 50) * 1000, 1),
                "p99_ms": round(pct(lat_all, 99) * 1000, 1),
                "mean_ms": round(statistics.mean(lat_all) * 1000, 1),
                "throughput_tok_s": round(sum(toks_all) / wall, 1),
                "output_tokens": sum(toks_all),
            }
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", nargs="+", type=int, default=[1, 4, 16])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = asyncio.run(run(args))
    print(json.dumps(res, indent=2))
    open(args.out, "w").write(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
