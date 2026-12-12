#!/usr/bin/env bash
# IFEval through the vLLM backend, same task/seed/template as the HF-backend runs.
# Runs FP16 then AWQ so the quantization delta is measured on one backend.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
V=/root/venvs/eval/bin/python
export HF_HOME=/root/.cache/huggingface
export HF_HUB_OFFLINE=1

run () {
  local model=$1 tag=$2
  echo "=== $tag : $model ==="
  "$V" -m lm_eval --model vllm \
    --model_args "pretrained=$model,dtype=bfloat16,max_model_len=2048,gpu_memory_utilization=0.85,trust_remote_code=True" \
    --tasks ifeval --apply_chat_template --batch_size 64 --seed 42 \
    --output_path "$ROOT/evals/${tag}_ifeval_vllm" --log_samples 2>&1 | tail -25
}

run "$ROOT/models/dpo_merged" "fp16vllm"
run "$ROOT/models/dpo_awq" "awq"
echo "VLLM_EVAL_DONE"
