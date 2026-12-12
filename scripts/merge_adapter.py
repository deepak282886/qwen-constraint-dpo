"""Merge a LoRA adapter into the bf16 base model (CPU merge, no extra VRAM) and sanity-generate.

Usage: python scripts/merge_adapter.py --adapter models/dpo_adapter --out models/dpo_merged
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
BASE = "Qwen/Qwen2.5-1.5B-Instruct"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE, help="model the adapter was trained on")
    ap.add_argument("--adapter", default=str(ROOT / "models" / "dpo_adapter"))
    ap.add_argument("--out", default=str(ROOT / "models" / "dpo_merged"))
    a = ap.parse_args()

    print("loading base (bf16, CPU) ...")
    base = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16, device_map="cpu")
    print("applying adapter ...")
    model = PeftModel.from_pretrained(base, a.adapter)
    print("merging ...")
    merged = model.merge_and_unload()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out), safe_serialization=True)
    AutoTokenizer.from_pretrained(a.adapter).save_pretrained(str(out))
    n = sum(p.numel() for p in merged.parameters())
    print(f"saved {out} | params {n/1e9:.2f}B")

    # sanity: one constrained prompt through the merged model
    tok = AutoTokenizer.from_pretrained(str(out))
    model = merged.to("cuda").eval()
    prompt = "Explain the water cycle to a beginner. Answer in exactly 25 words."
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                 add_generation_prompt=True, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out_ids = model.generate(ids, max_new_tokens=80, do_sample=False)
    text = tok.decode(out_ids[0][ids.shape[1]:], skip_special_tokens=True)
    print("sample answer:", text.strip())
    print("words:", len(text.split()))


if __name__ == "__main__":
    main()
