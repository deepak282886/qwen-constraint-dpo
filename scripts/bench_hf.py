"""Concurrency benchmark for a plain Hugging Face generate loop (no batching server).

Same prompt set and max_new_tokens as the vLLM benchmark. Concurrency is simulated with threads,
each issuing its own generate() call - there is no continuous batching here, which is the point of
the comparison. Reports per-request p50/p99 latency and aggregate output throughput.

Usage: python scripts/bench_hf.py --model models/dpo_merged --out evals/serving/hf.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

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


def pct(xs, p):
    xs = sorted(xs)
    k = max(0, min(len(xs) - 1, int(round((p / 100) * (len(xs) - 1)))))
    return xs[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", nargs="+", type=int, default=[1, 4, 16])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    dtype = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype, device_map="cuda").eval()
    lock = threading.Lock()

    def one(prompt):
        chats = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       add_generation_prompt=True, tokenize=False)
        enc = tok(chats, return_tensors="pt").to("cuda")
        t0 = time.perf_counter()
        with lock:  # a single GPU: serialise the forward pass so timings mean something
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=a.max_tokens, do_sample=False,
                                     pad_token_id=tok.pad_token_id or tok.eos_token_id)
        dt = time.perf_counter() - t0
        return dt, int(out.shape[1] - enc["input_ids"].shape[1])

    # warmup
    for p in PROMPTS[:2]:
        one(p)

    results = {}
    for c in a.concurrency:
        lat, toks = [], []
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=c) as ex:
            for rep in range(a.reps):
                for dt, n in ex.map(one, [PROMPTS[i % len(PROMPTS)] for i in range(c)]):
                    lat.append(dt)
                    toks.append(n)
        wall = time.perf_counter() - t0
        results[c] = {
            "requests": len(lat),
            "p50_ms": round(pct(lat, 50) * 1000, 1),
            "p99_ms": round(pct(lat, 99) * 1000, 1),
            "mean_ms": round(statistics.mean(lat) * 1000, 1),
            "throughput_tok_s": round(sum(toks) / wall, 1),
            "output_tokens": sum(toks),
        }
        print(c, results[c], flush=True)

    results["_peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)
    print(json.dumps(results, indent=2))
    open(a.out, "w").write(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
