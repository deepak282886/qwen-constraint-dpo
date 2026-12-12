from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent

import json, glob, statistics, re

def load(p):
    f = glob.glob(p)[0]
    return {int(json.loads(l)["doc_id"]): json.loads(l) for l in open(f, encoding="utf-8")}

A = load(str(ROOT / "evals/baseline/ifeval/*/samples_ifeval_*.jsonl"))
B = load(str(ROOT / "evals/dpo/ifeval/*/samples_ifeval_*.jsonl"))

common = sorted(set(A) & set(B))
print("common prompts:", len(common))

for metric in ["prompt_level_strict_acc", "prompt_level_loose_acc"]:
    gained = sum(1 for d in common if B[d][metric] and not A[d][metric])
    lost = sum(1 for d in common if A[d][metric] and not B[d][metric])
    both = sum(1 for d in common if A[d][metric] and B[d][metric])
    print(f"{metric}: gained {gained}, lost {lost}, both {both}, "
          f"acc {((both+gained)/len(common)):.4f} vs {((both+lost)/len(common)):.4f}")

def words(r):
    txt = r["resps"][0][0] if isinstance(r["resps"][0], list) else r["resps"][0]
    return len(txt.split())

wa = [words(A[d]) for d in common]
wb = [words(B[d]) for d in common]
print(f"mean answer words: baseline {statistics.mean(wa):.1f} (median {statistics.median(wa):.0f}), "
      f"dpo {statistics.mean(wb):.1f} (median {statistics.median(wb):.0f})")
print(f"max words: baseline {max(wa)}, dpo {max(wb)}")
