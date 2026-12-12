#!/usr/bin/env bash
# GGUF conversion + Q4_K_M quantization (llama.cpp already built).
set -uo pipefail
export PATH="/root/.local/bin:${PATH}"
MIRROR=https://mirrors.aliyun.com/pypi/simple
ROOT=$(cd "$(dirname "$0")/.." && pwd)
LC=/root/llama.cpp

uv pip install --python "$ROOT/venv_q/bin/python" --index-url "$MIRROR" gguf sentencepiece protobuf 2>&1 | tail -3

echo "converting to f16 gguf"
rm -f "$ROOT/models/dpo_f16.gguf"
"$ROOT/venv_q/bin/python" "$LC/convert_hf_to_gguf.py" "$ROOT/models/dpo_merged" \
  --outtype f16 --outfile "$ROOT/models/dpo_f16.gguf" 2>&1 | tail -4
ls -lh "$ROOT/models/dpo_f16.gguf" 2>/dev/null || { echo "CONVERT_FAILED"; exit 1; }

echo "quantizing Q4_K_M"
"$LC/build/bin/llama-quantize" "$ROOT/models/dpo_f16.gguf" "$ROOT/models/dpo_q4_k_m.gguf" Q4_K_M 2>&1 | tail -5
ls -lh "$ROOT/models/"*.gguf
echo "GGUF_DONE"
