"""Consolidated comparison across baseline / dpo / grpo: accuracies, paired deltas, mean completion tokens."""
import json, glob, math, statistics
from pathlib import Path
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
TAGS = ["baseline", "dpo", "grpo", "grpo2"]

def load(tag, task):
    f = glob.glob(str(ROOT / "evals" / tag / task / "*" / f"samples_{task}_*.jsonl"))
    if not f:
        return {}
    rows = [json.loads(l) for l in open(f[0], encoding="utf-8")]
    if task == "gsm8k":
        out = {}
        for r in rows:
            out.setdefault(int(r["doc_id"]), {})[r["filter"]] = r
        return out
    return {int(r["doc_id"]): r for r in rows}

def mcnemar(b01, b10):
    n = b01 + b10
    if n == 0:
        return 1.0
    k = min(b01, b10)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)

def text_of(r):
    x = r["resps"][0]
    return x[0] if isinstance(x, list) else x

print("task,metric," + ",".join(TAGS) + ",mean_tokens_" + ",mean_tokens_".join(TAGS))
for task, metrics in [("ifeval", ["prompt_level_strict_acc", "prompt_level_loose_acc"]),
                      ("gsm8k", ["flexible-extract", "strict-match"])]:
    D = {t: load(t, task) for t in TAGS}
    common = sorted(set(D["baseline"]) & set(D["dpo"]) & set(D["grpo"]))
    def get_row(t, d):
        return D[t][d]["strict-match"] if task == "gsm8k" else D[t][d]
    toks = {t: [len(tok(text_of(get_row(t, d)), add_special_tokens=False).input_ids) for d in common] for t in TAGS}
    for m in metrics:
        vals = []
        for t in TAGS:
            if task == "ifeval":
                ok = sum(1 for d in common if D[t][d][m])
            else:
                ok = sum(1 for d in common if D[t][d][m]["exact_match"] == 1.0)
            vals.append(ok / len(common))
        print(f"{task},{m}," + ",".join(f"{v:.4f}" for v in vals) +
              "," + ",".join(f"{statistics.mean(toks[t]):.1f}" for t in TAGS))
        # paired steps
        for prev, cur in [("baseline", "dpo"), ("dpo", "grpo"), ("baseline", "grpo")]:
            if task == "ifeval":
                g = sum(1 for d in common if D[cur][d][m] and not D[prev][d][m])
                l = sum(1 for d in common if D[prev][d][m] and not D[cur][d][m])
            else:
                g = sum(1 for d in common if D[cur][d][m]["exact_match"] == 1.0 and D[prev][d][m]["exact_match"] != 1.0)
                l = sum(1 for d in common if D[prev][d][m]["exact_match"] == 1.0 and D[cur][d][m]["exact_match"] != 1.0)
            print(f"   paired {prev}->{cur}: gained {g} lost {l} p={mcnemar(g, l):.4f}")
