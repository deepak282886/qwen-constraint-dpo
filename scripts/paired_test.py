"""Exact McNemar test between two lm-eval runs on the same prompts.

The baseline and post-training IFEval runs see the same 541 prompts, so the right comparison is
paired, not two independent proportions. This reports the discordant pairs and an exact two-sided
binomial p-value (no scipy needed).

Usage: python scripts/paired_test.py --a evals/baseline/ifeval --b evals/dpo/ifeval [--metric prompt_level_strict_acc]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path


def load(dirpath: str) -> dict[int, dict]:
    f = glob.glob(str(Path(dirpath) / "**" / "samples_ifeval_*.jsonl"), recursive=True)
    if not f:
        raise SystemExit(f"no samples_ifeval_*.jsonl under {dirpath}")
    rows = [json.loads(l) for l in open(f[0], encoding="utf-8")]
    return {int(r["doc_id"]): r for r in rows}


def mcnemar_exact(b01: int, b10: int) -> float:
    n = b01 + b10
    if n == 0:
        return 1.0
    k = min(b01, b10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--metric", default="prompt_level_strict_acc")
    a = ap.parse_args()

    A, B = load(a.a), load(a.b)
    common = sorted(set(A) & set(B))
    if not common:
        raise SystemExit("no overlapping doc_ids")

    both = only_b = only_a = neither = 0
    for d in common:
        x = bool(A[d][a.metric]); y = bool(B[d][a.metric])
        if x and y: both += 1
        elif y and not x: only_b += 1     # gained
        elif x and not y: only_a += 1     # lost
        else: neither += 1

    n = len(common)
    acc_a = (both + only_a) / n
    acc_b = (both + only_b) / n
    p = mcnemar_exact(only_b, only_a)

    out = {
        "metric": a.metric,
        "n_prompts": n,
        "a_acc": round(acc_a, 4),
        "b_acc": round(acc_b, 4),
        "delta_pp": round((acc_b - acc_a) * 100, 2),
        "discordant_gained": only_b,
        "discordant_lost": only_a,
        "both_pass": both,
        "both_fail": neither,
        "mcnemar_exact_p": round(p, 4),
    }
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
