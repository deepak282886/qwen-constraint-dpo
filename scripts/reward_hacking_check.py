"""Reward-hacking check: 50 held-out constraint prompts, greedy, one completion each.

Writes a readable file per model so a human can read every completion, plus a JSON summary
(pass rate, mean length, failure reasons). Used for the "read 50 completions by eye" step.

Usage: python scripts/reward_hacking_check.py --model models/grpo_merged --tag grpo
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, str(Path(__file__).parent))
from constraints import check, check_all  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
N = 50
START = 2350          # tail of prompts.jsonl: never used in GRPO training (which took the first 1200)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--bs", type=int, default=10)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(ROOT / "data" / "prompts.jsonl", encoding="utf-8")]
    rows = rows[START:START + N]

    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=bnb, device_map="auto").eval()

    results = []
    for i in range(0, len(rows), a.bs):
        batch = rows[i:i + a.bs]
        chats = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}],
                                         add_generation_prompt=True, tokenize=False) for r in batch]
        enc = tok(chats, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=512, do_sample=False,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for r, t in zip(batch, texts):
            t = t.strip()
            ok, failed = check_all(t, r["constraints"])
            results.append({
                "id": r["id"], "prompt": r["prompt"], "constraints": r["constraints"],
                "passed": ok, "failed_constraints": [r["constraints"][j]["type"] for j in failed],
                "words": len(t.split()), "completion": t,
            })

    npass = sum(1 for r in results if r["passed"])
    with (ROOT / f"reward_check_{a.tag}.json").open("w", encoding="utf-8") as f:
        json.dump({"model": a.model, "n": len(results), "passed": npass,
                   "pass_rate": round(npass / len(results), 3),
                   "mean_words": round(sum(r["words"] for r in results) / len(results), 1),
                   "items": results}, f, indent=1)

    with (ROOT / f"reward_check_{a.tag}.txt").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(f"[{'PASS' if r['passed'] else 'FAIL'}] id={r['id']} words={r['words']} "
                    f"failed={r['failed_constraints']}\n")
            f.write(f"  PROMPT: {r['prompt']}\n")
            f.write(f"  ANSWER: {r['completion']}\n\n")

    print(json.dumps({"model": a.model, "n": len(results), "passed": npass,
                      "pass_rate": round(npass / len(results), 3),
                      "mean_words": round(sum(r["words"] for r in results) / len(results), 1)}, indent=2))


if __name__ == "__main__":
    main()
