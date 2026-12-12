"""Build DPO training prompts with verifiable constraints, decontaminated against the test sets.

Sources
  - databricks/databricks-dolly-15k instructions (CC-BY-SA 3.0), 70% of prompts
  - synthetic task templates over a fixed topic list, 30% of prompts

Decontamination (reported in data/decontam_report.json)
  exact match on normalised text, OR character/word 5-gram Jaccard >= 0.6 against
  - all 541 IFEval prompts (the benchmark IFEval test set)
  - all 1,319 GSM8K test questions (the regression set)
  Constraint *families* overlap with IFEval by design (that is the task), specific prompts must not.

Output: data/prompts.jsonl  (generated, not committed - contains Dolly-derived text)
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from constraints import BUILDERS, TOPICS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
K = 5
NEAR_DUP = 0.6

SYNTH_TASKS = [
    "Explain {topic} to a beginner.",
    "Write a short guide on {topic}.",
    "Describe {topic} in plain language for someone new to it.",
    "Summarise what matters about {topic}.",
]

# constraint type pairs that cannot both hold in one answer
CONFLICTS = [
    {"json_keys", "no_commas"},      # a 2-key JSON object needs a comma
    {"json_keys", "bullets"},
    {"json_keys", "numbered"},
    {"json_keys", "sentences"},
    {"json_keys", "starts_with"},    # "only a JSON object" forbids a prefix
    {"json_keys", "ends_with"},
    {"bullets", "sentences"},        # 5 bullet lines cannot be exactly 3 sentences
    {"numbered", "sentences"},
]


def norm(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def ngrams(s: str, k: int = K) -> set[str]:
    w = norm(s).split()
    return {" ".join(w[i:i + k]) for i in range(max(0, len(w) - k + 1))} or ({" ".join(w)} if w else set())


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def build(n: int, seed: int, out_path: Path, report_path: Path) -> None:
    rng = random.Random(seed)

    # ---- test sets to decontaminate against
    from datasets import load_dataset
    ifeval = load_dataset("google/IFEval", split="train")
    ifeval_prompts = [r["prompt"] for r in ifeval]
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    gsm_qs = [r["question"] for r in gsm]
    if_ng = [(p, ngrams(p)) for p in ifeval_prompts]
    if_norm = {norm(p) for p in ifeval_prompts}
    gs_ng = [(q, ngrams(q)) for q in gsm_qs]

    # ---- candidate task texts
    dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
    dolly_tasks = []
    seen = set()
    for r in dolly:
        t = (r["instruction"] or "").strip()
        if not (25 <= len(t) <= 180):
            continue
        if norm(t) in seen:
            continue
        seen.add(norm(t))
        dolly_tasks.append((t, r["category"]))
    rng.shuffle(dolly_tasks)
    print(f"dolly unique usable instructions: {len(dolly_tasks)}")

    n_dolly = int(n * 0.7)
    n_synth = n - n_dolly

    items = []
    for i in range(n_dolly):
        task, cat = dolly_tasks[i % len(dolly_tasks)]
        items.append({"task": task, "source": "dolly-15k", "category": cat})
    for i in range(n_synth):
        task = rng.choice(SYNTH_TASKS).format(topic=rng.choice(TOPICS))
        items.append({"task": task, "source": "synthetic", "category": "synthetic"})

    rng.shuffle(items)

    # ---- attach constraints
    kept, removed = [], []
    max_j_if, max_j_gs = 0.0, 0.0
    for idx, it in enumerate(items):
        n_c = 1 if rng.random() < 0.7 else 2
        specs, texts, kinds = [], [], []
        for _attempt in range(6):
            specs, texts, kinds = [], [], []
            for b in rng.sample(BUILDERS, n_c):
                txt, spec = b(rng)
                specs.append(spec)
                texts.append(txt)
                kinds.append(spec["type"])
            ks = set(kinds)
            if not any(c <= ks for c in CONFLICTS):
                break
        else:
            specs, texts, kinds = [], [], []
            txt, spec = rng.choice(BUILDERS)(rng)
            specs, texts, kinds = [spec], [txt], [spec["type"]]
        prompt = it["task"].rstrip() + " " + " ".join(texts)

        # decontaminate on the final prompt
        p_ng = ngrams(prompt)
        j_if = max((jaccard(p_ng, g) for _, g in if_ng), default=0.0)
        j_gs = max((jaccard(p_ng, g) for _, g in gs_ng), default=0.0)
        max_j_if = max(max_j_if, j_if)
        max_j_gs = max(max_j_gs, j_gs)
        exact = norm(prompt) in if_norm

        if exact or j_if >= NEAR_DUP or j_gs >= NEAR_DUP:
            removed.append({"id": idx, "reason": "exact" if exact else "near_dup",
                            "jaccard_ifeval": round(j_if, 3), "jaccard_gsm8k": round(j_gs, 3)})
            continue

        kept.append({
            "id": len(kept),
            "source": it["source"],
            "category": it["category"],
            "task": it["task"],
            "prompt": prompt,
            "constraints": specs,
            "constraint_types": kinds,
        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    from collections import Counter
    report = {
        "seed": seed,
        "requested": n,
        "generated": len(items),
        "kept": len(kept),
        "removed": len(removed),
        "removed_exact": sum(1 for r in removed if r["reason"] == "exact"),
        "removed_near_dup": sum(1 for r in removed if r["reason"] == "near_dup"),
        "max_jaccard_vs_ifeval": round(max_j_if, 3),
        "max_jaccard_vs_gsm8k": round(max_j_gs, 3),
        "method": f"normalised exact match OR word {K}-gram Jaccard >= {NEAR_DUP} against IFEval (541) and GSM8K test (1319)",
        "by_source": dict(Counter(k["source"] for k in kept)),
        "constraint_type_counts": dict(Counter(t for k in kept for t in k["constraint_types"])),
        "avg_constraints_per_prompt": round(sum(len(k["constraints"]) for k in kept) / max(1, len(kept)), 2),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(ROOT / "data" / "prompts.jsonl"))
    ap.add_argument("--report", default=str(ROOT / "data" / "decontam_report.json"))
    a = ap.parse_args()
    build(a.n, a.seed, Path(a.out), Path(a.report))
