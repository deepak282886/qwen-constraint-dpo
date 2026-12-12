"""Mean completion length in TOKENS (not words) for baseline vs dpo, on both benchmarks."""
import json, glob, statistics, os
from pathlib import Path
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")

def load(p):
    f = glob.glob(str(p))[0]
    return {int(json.loads(l)["doc_id"]): json.loads(l) for l in open(f, encoding="utf-8")}

def text_of(r):
    x = r["resps"][0]
    return x[0] if isinstance(x, list) else x

for task, key in [("ifeval", "prompt_level_strict_acc"), ("gsm8k", None)]:
    A = load(ROOT / "evals" / "baseline" / task / "*" / f"samples_{task}_*.jsonl")
    B = load(ROOT / "evals" / "dpo" / task / "*" / f"samples_{task}_*.jsonl")
    common = sorted(set(A) & set(B))
    ta = [len(tok(text_of(A[d]), add_special_tokens=False).input_ids) for d in common]
    tb = [len(tok(text_of(B[d]), add_special_tokens=False).input_ids) for d in common]
    print(f"{task}: n={len(common)} mean_tokens baseline {statistics.mean(ta):.1f} -> dpo {statistics.mean(tb):.1f} "
          f"| median {statistics.median(ta):.0f} -> {statistics.median(tb):.0f} | max {max(ta)} -> {max(tb)}")
