# Baseline eval harness for Project 1.
# Baseline and every later checkpoint (DPO, GRPO, AWQ) MUST run through this script unchanged.
# Changing any setting here invalidates comparability and must be recorded in LOG.md.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-${EVAL_PY:-python3}}
export HF_HOME=${HF_HOME:-/root/.cache/huggingface}

MODEL=${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}
TAG=${TAG:-baseline}
OUT="$ROOT/evals/$TAG"
mkdir -p "$OUT"

bash "$ROOT/scripts/env_report.sh" "$OUT/env.txt"

echo "=== IFEval ($MODEL) -> $OUT/ifeval ==="
"$PY" -m lm_eval --model hf \
  --model_args "pretrained=$MODEL,dtype=bfloat16,trust_remote_code=True" \
  --tasks ifeval \
  --apply_chat_template \
  --batch_size 4 \
  --seed 42 \
  --output_path "$OUT/ifeval" \
  --log_samples 2>&1 | tee "$OUT/ifeval.log"

echo "=== GSM8K ($MODEL) -> $OUT/gsm8k ==="
"$PY" -m lm_eval --model hf \
  --model_args "pretrained=$MODEL,dtype=bfloat16,trust_remote_code=True" \
  --tasks gsm8k \
  --apply_chat_template \
  --batch_size 8 \
  --seed 42 \
  --output_path "$OUT/gsm8k" \
  --log_samples 2>&1 | tee "$OUT/gsm8k.log"

echo "BASELINE_DONE"
