from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent

import json, glob, collections

f = glob.glob(str(ROOT / "evals/baseline/gsm8k/*/samples_gsm8k_*.jsonl"))[0]
rows = [json.loads(l) for l in open(f, encoding="utf-8")]
print("rows", len(rows), "keys", list(rows[0].keys()))

strict, flex = 0, 0
gap = []
for r in rows:
    sm = r.get("exact_match", {})
    # lm-eval stores per-filter results under 'exact_match' (float) plus 'filter' name
    pass

print("\nsample record (truncated):")
r = rows[0]
print({k: (str(v)[:200]) for k, v in r.items()})
