"""GRPO on the constraint prompts, exactly per brief option (a):
reward = 1.0 if every constraint passes the verifier, else 0.0, minus 0.1 for runaway length
(completion > 448 tokens, i.e. approaching the 512 cap). 4 generations per prompt, 512-token cap,
KL tracked with beta=0.04. Starts from the merged DPO model; the reference is that model with the
adapter disabled, so KL measures drift from DPO rather than from the original base.

Usage: python scripts/train_grpo.py [--max-steps N] [--smoke]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import GRPOConfig, GRPOTrainer

sys.path.insert(0, str(Path(__file__).parent))
from constraints import check_all  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BASE = str(ROOT / "models" / "dpo_merged")
RUNNAWAY_TOKENS = 448
PENALTY = 0.1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-steps", type=int, default=120)
    ap.add_argument("--gens", type=int, default=4)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--limit", type=int, default=1200)
    ap.add_argument("--out", default=str(ROOT / "models" / "grpo_adapter"))
    ap.add_argument("--tag", default="grpo")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(ROOT / "data" / "prompts.jsonl", encoding="utf-8")][: a.limit]
    print(f"prompts: {len(rows)}")

    ds = Dataset.from_list([
        {"prompt": [{"role": "user", "content": r["prompt"]}],
         "constraints": json.dumps(r["constraints"])}
        for r in rows
    ])

    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map="auto")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    def reward_verifier(completions, constraints=None, **kwargs):
        rewards = []
        for comp, spec_json in zip(completions, constraints):
            text = comp if isinstance(comp, str) else comp[-1]["content"]
            ok, _ = check_all(text, json.loads(spec_json))
            r = 1.0 if ok else 0.0
            n = len(tok(text, add_special_tokens=False).input_ids)
            if n > RUNNAWAY_TOKENS:
                r -= PENALTY
            rewards.append(r)
        return rewards

    cfg = GRPOConfig(
        output_dir=str(ROOT / "models" / f"{a.tag}_checkpoints"),
        learning_rate=a.lr,
        max_steps=a.max_steps,
        per_device_train_batch_size=a.bs,
        gradient_accumulation_steps=a.accum,
        num_generations=a.gens,
        max_completion_length=512,
        temperature=0.9,
        beta=a.beta,
        logging_steps=1,
        save_strategy="no",
        bf16=True,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        lr_scheduler_type="constant",
        report_to="none",
        seed=42,
        remove_unused_columns=False,
        log_completions=False,
    )

    trainer = GRPOTrainer(model=model, reward_funcs=[reward_verifier], args=cfg,
                          train_dataset=ds, processing_class=tok)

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
