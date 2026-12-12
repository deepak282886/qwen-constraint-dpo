"""QLoRA DPO on the constraint pairs, then save the adapter.

Data: data/pairs.jsonl (prompt, chosen, rejected, constraints)
Rows are given to TRL as conversations so the tokenizer's chat template - the same one used at
eval time - is applied to prompt and completion.

Usage: python scripts/train_dpo.py [--max-steps N] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer

ROOT = Path(__file__).resolve().parent.parent
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="use only first N pairs (smoke test)")
    ap.add_argument("--max-steps", type=int, default=-1, help="stop early (smoke test)")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--out", default=str(ROOT / "models" / "dpo_adapter"))
    ap.add_argument("--tag", default="dpo")
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(ROOT / "data" / "pairs.jsonl", encoding="utf-8")]
    if a.limit:
        rows = rows[: a.limit]
    print(f"pairs: {len(rows)}")

    def to_conv(r):
        return {
            "prompt": [{"role": "user", "content": r["prompt"]}],
            "chosen": [{"role": "assistant", "content": r["chosen"]}],
            "rejected": [{"role": "assistant", "content": r["rejected"]}],
        }

    ds = Dataset.from_list([to_conv(r) for r in rows])
    print("dataset columns:", ds.column_names)

    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map="auto")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False

    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    cfg = DPOConfig(
        output_dir=str(ROOT / "models" / f"{a.tag}_checkpoints"),
        beta=a.beta,
        learning_rate=a.lr,
        num_train_epochs=a.epochs,
        max_steps=a.max_steps,
        per_device_train_batch_size=a.bs,
        gradient_accumulation_steps=a.accum,
        gradient_checkpointing=True,
        logging_steps=5,
        save_strategy="no",
        bf16=True,
        optim="paged_adamw_8bit",
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        report_to="none",
        seed=42,
        max_length=1024,
        remove_unused_columns=False,
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,            # adapter-disabled base acts as the reference
        args=cfg,
        train_dataset=ds,
        processing_class=tok,
    )

    t = trainer.train()
    print("train metrics:", t.metrics)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out))
    tok.save_pretrained(str(out))

    hist = [h for h in trainer.state.log_history if h]
    (ROOT / f"{a.tag}_train_log.json").write_text(json.dumps(hist, indent=1), encoding="utf-8")
    print(f"saved adapter -> {out}")
    print("peak VRAM GB:", round(torch.cuda.max_memory_allocated() / 1024**3, 2))


if __name__ == "__main__":
    main()
