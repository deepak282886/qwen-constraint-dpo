#!/usr/bin/env bash
# quick sanity check: does --apply_chat_template work for both tasks on this stack?
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY="${PY:-python3}"
export HF_HOME=/root/.cache/huggingface
OUT="$ROOT/evals/_smoke"
mkdir -p "$OUT"

echo "=== ifeval limit 2, chat template ==="
"$PY" -m lm_eval --model hf \
  --model_args "pretrained=Qwen/Qwen2.5-1.5B-Instruct,dtype=bfloat16,trust_remote_code=True" \
  --tasks ifeval --apply_chat_template --batch_size 2 --seed 42 \
  --limit 2 --output_path "$OUT/ifeval" 2>&1 | tail -12

echo "=== gsm8k limit 2, chat template ==="
"$PY" -m lm_eval --model hf \
  --model_args "pretrained=Qwen/Qwen2.5-1.5B-Instruct,dtype=bfloat16,trust_remote_code=True" \
  --tasks gsm8k --apply_chat_template --batch_size 2 --seed 42 \
  --limit 2 --output_path "$OUT/gsm8k" 2>&1 | tail -12

echo SMOKE_DONE
