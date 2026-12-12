"""AWQ W4A16 quantization of the DPO merged model with llmcompressor (pure torch, no nvcc).

AWQ groups are initialised from activation statistics collected on a small calibration set, then the
scales are applied and the weights are quantized to 4-bit with zero-points. Output is a
compressed-tensors checkpoint that vLLM can serve directly.

Usage: python scripts/quantize_awq.py --model models/dpo_merged --out models/dpo_awq
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent


def build_calibration(n=128, seq=512):
    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    rows = [r["instruction"] for r in ds][:n]
    return Dataset.from_list([{"text": t} for t in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "dpo_merged"))
    ap.add_argument("--out", default=str(ROOT / "models" / "dpo_awq"))
    a = ap.parse_args()

    # import paths differ across llmcompressor versions; try the ones that exist
    AWQModifier = None
    for modname in ("llmcompressor.modifiers.awq", "llmcompressor.modifiers.quantization"):
        try:
            mod = __import__(modname, fromlist=["AWQModifier"])
            AWQModifier = getattr(mod, "AWQModifier", None)
            if AWQModifier:
                print("using AWQModifier from", modname)
                break
        except Exception as e:  # noqa: BLE001
            print("import failed", modname, type(e).__name__, e)

    if AWQModifier is None:
        raise SystemExit("AWQModifier not available in this llmcompressor build")

    oneshot = None
    for modname in ("llmcompressor", "llmcompressor.transformers"):
        try:
            mod = __import__(modname, fromlist=["oneshot"])
            oneshot = getattr(mod, "oneshot", None)
            if oneshot:
                print("using oneshot from", modname)
                break
        except Exception as e:  # noqa: BLE001
            print("import failed", modname, type(e).__name__, e)
    if oneshot is None:
        raise SystemExit("oneshot not available")

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cuda")

    recipe = [AWQModifier(ignore=["lm_head"], scheme="W4A16_ASYM", targets=["Linear"])]
    calib = build_calibration()
    print(f"calibration samples: {len(calib)}")

    oneshot(model=model, dataset=calib, recipe=recipe, max_seq_length=512,
            num_calibration_samples=len(calib), tokenizer=tok)

    Path(a.out).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(a.out, save_compressed=True)
    tok.save_pretrained(a.out)
    size_gb = sum(f.stat().st_size for f in Path(a.out).glob("*.safetensors")) / 1024 ** 3
    print(json.dumps({"saved": a.out, "size_gb": round(size_gb, 2)}, indent=2))


if __name__ == "__main__":
    main()
