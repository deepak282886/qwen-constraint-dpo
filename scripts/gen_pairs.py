"""Generate DPO preference pairs for the constraint prompts.

Per prompt:
  chosen   = greedy answer that PASSES every constraint (verified)
  rejected = a real sampled answer (T=0.9) that FAILS at least one constraint, when the model
             actually produces one; otherwise a controlled minimal violation of the chosen answer.

Rejected answers are therefore a mix of genuine model failures and scripted violations; the mix is
reported in pairs_stats.json. Nothing is hand-written and nothing is invented.

Usage: python scripts/gen_pairs.py --n 50 --pilot
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, str(Path(__file__).parent))
from constraints import check, check_all  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def violate(text: str, spec: dict, rng: random.Random) -> str:
    """Apply the smallest edit that breaks `spec`."""
    t = spec["type"]
    if t == "words":
        w = text.split()
        n = spec["n"]
        if spec["mode"] == "at_least" or (spec["mode"] == "exactly" and len(w) > 4):
            return " ".join(w[: max(1, n - 3)])
        return " ".join(w) + " This sentence adds several more words so the limit is exceeded." if spec["mode"] in ("exactly", "at_most") else " ".join(w)

    if t == "sentences":
        parts = re.split(r"(?<=[.!?])\s+", text.strip())
        return " ".join(parts[:-1]) if len(parts) > 1 else parts[0] + " And one more."

    if t == "bullets":
        lines = text.splitlines()
        out, dropped = [], False
        for l in lines:
            if not dropped and l.strip().startswith("- "):
                dropped = True
                continue
            out.append(l)
        return "\n".join(out) if dropped else text + "\n- extra item"

    if t == "numbered":
        lines = text.splitlines()
        out, dropped = [], False
        for l in lines:
            if not dropped and re.match(r"^\s*\d+[.)]\s+\S", l):
                dropped = True
                continue
            out.append(l)
        return "\n".join(out) if dropped else text + "\n9. extra item"

    if t == "keyword_min":
        return re.sub(rf"(?<![A-Za-z]){re.escape(spec['word'])}(?![A-Za-z])", "it", text, flags=re.IGNORECASE)

    if t == "keyword_forbidden":
        return text + f" Also, {spec['word']} matters here."

    if t == "starts_with":
        return re.sub(rf"^\s*{re.escape(spec['phrase'])}\s*", "", text, flags=re.IGNORECASE).strip() or text

    if t == "ends_with":
        return re.sub(rf"{re.escape(spec['phrase'])}\s*$", "", text, flags=re.IGNORECASE).strip() or text

    if t == "uppercase":
        return text[:1].lower() + text[1:] if text[:1].isupper() else "a " + text

    if t == "no_commas":
        w = text.split(" ", 1)
        return w[0] + ", " + w[1] if len(w) > 1 else text + ", ok"

    if t == "json_keys":
        try:
            obj = json.loads(text.strip().strip("`"))
        except Exception:
            return "not json"
        if len(obj) > 1:
            obj.pop(next(iter(obj)))
        return json.dumps(obj)

    if t == "quoted_phrase":
        return text.replace(f'"{spec["phrase"]}"', spec["phrase"])

    return text + " "


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2400)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)

    prompts = [json.loads(l) for l in open(ROOT / "data" / "prompts.jsonl", encoding="utf-8")][: a.n]
    print(f"prompts: {len(prompts)}")

    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map="auto")
    model.eval()
    print("model loaded, VRAM GB:", round(torch.cuda.memory_allocated() / 1024**3, 2))

    def gen(texts: list[str], sample: bool) -> list[str]:
        chats = [tok.apply_chat_template([{"role": "user", "content": t}],
                                         add_generation_prompt=True, tokenize=False) for t in texts]
        enc = tok(chats, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(model.device)
        kw = dict(max_new_tokens=a.max_new, do_sample=sample, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        if sample:
            kw.update(temperature=0.9, top_p=0.95, top_k=50)
        with torch.no_grad():
            out = model.generate(**enc, **kw)
        new = out[:, enc["input_ids"].shape[1]:]
        return tok.batch_decode(new, skip_special_tokens=True)

    pairs, stats = [], {"greedy_pass": 0, "real_rejection": 0, "scripted_rejection": 0,
                        "no_chosen": 0, "by_type": Counter(), "len_chosen": [], "len_rejected": []}
    t0 = time.time()

    for start in range(0, len(prompts), a.bs):
        batch = prompts[start:start + a.bs]
        greedy = gen([b["prompt"] for b in batch], sample=False)
        sampled = gen([b["prompt"] for b in batch], sample=True)

        for row, g, s in zip(batch, greedy, sampled):
            g, s = g.strip(), s.strip()
            ok, _ = check_all(g, row["constraints"])
            if not ok:
                stats["no_chosen"] += 1
                continue
            stats["greedy_pass"] += 1

            s_ok, _ = check_all(s, row["constraints"])
            if not s_ok and len(s) > 10:
                rejected, kind = s, "real_model_failure"
                stats["real_rejection"] += 1
            else:
                target = row["constraints"][0]
                rejected = violate(g, target, rng).strip()
                if check(rejected, target) or len(rejected) < 5:
                    # try a different constraint if the first edit somehow still passes
                    for spec in row["constraints"][1:]:
                        cand = violate(g, spec, rng).strip()
                        if not check(cand, spec):
                            rejected = cand
                            break
                if check_all(rejected, row["constraints"])[0]:
                    stats["no_chosen"] += 1
                    continue
                kind = "scripted_violation"
                stats["scripted_rejection"] += 1

            stats["by_type"][row["constraint_types"][0]] += 1
            stats["len_chosen"].append(len(g.split()))
            stats["len_rejected"].append(len(rejected.split()))
            pairs.append({**row, "chosen": g, "rejected": rejected, "rejection_kind": kind})

        done = min(start + a.bs, len(prompts))
        if done % (a.bs * 5) == 0 or done == len(prompts):
            el = time.time() - t0
            print(f"{done}/{len(prompts)} pairs={len(pairs)} elapsed={el/60:.1f}m "
                  f"rate={done/el:.2f} prompts/s", flush=True)

    out = ROOT / ("data/pairs_pilot.jsonl" if a.pilot else "data/pairs.jsonl")
    with out.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    def mean(x):
        return round(sum(x) / len(x), 1) if x else 0.0

    report = {
        "model": MODEL,
        "prompts_in": len(prompts),
        "pairs_out": len(pairs),
        "greedy_pass": stats["greedy_pass"],
        "greedy_pass_rate": round(stats["greedy_pass"] / max(1, len(prompts)), 3),
        "real_model_failures_used_as_rejected": stats["real_rejection"],
        "scripted_violations_used_as_rejected": stats["scripted_rejection"],
        "dropped_no_valid_chosen": stats["no_chosen"],
        "mean_words_chosen": mean(stats["len_chosen"]),
        "mean_words_rejected": mean(stats["len_rejected"]),
        "by_first_constraint_type": dict(stats["by_type"]),
        "wall_clock_min": round((time.time() - t0) / 60, 1),
        "seed": a.seed,
        "decoding": {"chosen": "greedy", "sampled_attempt": "T=0.9 top_p=0.95 top_k=50", "max_new_tokens": a.max_new},
    }
    (ROOT / ("data/pairs_pilot_stats.json" if a.pilot else "data/pairs_stats.json")).write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
