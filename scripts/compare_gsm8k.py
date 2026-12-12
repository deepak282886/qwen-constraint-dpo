from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent

import json, glob, statistics

def load(p):
    f = glob.glob(p)[0]
    rows = [json.loads(l) for l in open(f, encoding="utf-8")]
    out = {}
    for r in rows:
        out.setdefault(r["doc_id"], {})[r["filter"]] = r
    return out

A = load(str(ROOT / "evals/baseline/gsm8k/*/samples_gsm8k_*.jsonl"))
B = load(str(ROOT / "evals/dpo/gsm8k/*/samples_gsm8k_*.jsonl"))
common = sorted(set(A) & set(B))
print("docs:", len(common))

def rate(D, filt):
    return sum(1 for d in common if D[d][filt]["exact_match"] == 1.0) / len(common)

for filt in ["flexible-extract", "strict-match"]:
    ga = sum(1 for d in common if A[d][filt]["exact_match"] == 1 and B[d][filt]["exact_match"] == 0)
    gb = sum(1 for d in common if B[d][filt]["exact_match"] == 1 and A[d][filt]["exact_match"] == 0)
    print(f"{filt}: baseline {rate(A,filt):.4f} -> dpo {rate(B,filt):.4f} | gained {gb}, lost {ga}")

def invalid(D, filt="strict-match"):
    return sum(1 for d in common if "[invalid]" in str(D[d][filt]["filtered_resps"])) / len(common)

print(f"'[invalid]' (no #### answer found) under strict: baseline {invalid(A):.4f}, dpo {invalid(B):.4f}")

def words(D):
    return [len(str(D[d]['strict-match']['resps'][0][0]).split()) for d in common]
print(f"mean GSM8K answer words: baseline {statistics.mean(words(A)):.1f}, dpo {statistics.mean(words(B)):.1f}")
