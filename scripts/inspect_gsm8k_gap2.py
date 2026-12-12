from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent

import json, glob, collections, random

f = glob.glob(str(ROOT / "evals/baseline/gsm8k/*/samples_gsm8k_*.jsonl"))[0]
rows = [json.loads(l) for l in open(f, encoding="utf-8")]

by_doc = collections.defaultdict(dict)
for r in rows:
    by_doc[r["doc_id"]][r["filter"]] = r

n = len(by_doc)
n_strict = sum(1 for d in by_doc.values() if d["strict-match"]["exact_match"] == 1.0)
n_flex = sum(1 for d in by_doc.values() if d["flexible-extract"]["exact_match"] == 1.0)
gap = [d for d in by_doc.values()
       if d["strict-match"]["exact_match"] == 0.0 and d["flexible-extract"]["exact_match"] == 1.0]

print(f"docs {n} | strict {n_strict} ({n_strict/n:.4f}) | flexible {n_flex} ({n_flex/n:.4f})")
print(f"strict-wrong/flexible-right: {len(gap)}")

random.seed(0)
for d in random.sample(gap, 3):
    print("---")
    print("filtered(strict):", str(d["strict-match"]["filtered_resps"])[-260:])
    print("target          :", str(d["strict-match"]["target"])[-100:])
