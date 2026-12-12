#!/usr/bin/env bash
# Stage 4.1: check the Q4_K_M GGUF actually answers under llama.cpp
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
MODEL="$ROOT/models/dpo_q4_k_m.gguf"
OUT="$ROOT/evals/gguf_smoke.txt"

{
echo "model: $MODEL  ($(du -h "$MODEL" | cut -f1))"
echo "cmd: llama-cli -m dpo_q4_k_m.gguf -p '<prompt>' -n 96 --temp 0 -no-cnv"
echo
/root/llama.cpp/build/bin/llama-cli -m "$MODEL" \
  -p "Explain the water cycle to a beginner. Answer in exactly 25 words." \
  -n 96 --temp 0 -no-cnv -t 8 2>/dev/null
} | tee "$OUT"
echo "GGUF_SMOKE_DONE"
