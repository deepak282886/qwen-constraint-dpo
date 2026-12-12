#!/usr/bin/env bash
# GGUF Q4_K_M conversion with llama.cpp (free, local). CPU-only build: no nvcc on this host.
set -uo pipefail
export PATH="/root/.local/bin:${PATH}"
MIRROR=https://mirrors.aliyun.com/pypi/simple
ROOT=$(cd "$(dirname "$0")/.." && pwd)
LC=/root/llama.cpp

if [ ! -d "$LC" ]; then
  echo "cloning llama.cpp"
  git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LC" || { echo "CLONE_FAILED"; exit 1; }
fi

command -v cmake >/dev/null || { apt-get install -y -qq cmake >/dev/null 2>&1; }

cd "$LC"
echo "building (cpu)"
cmake -B build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release > /tmp/cmake.log 2>&1 || { tail -20 /tmp/cmake.log; exit 1; }
cmake --build build -j 10 --target llama-quantize llama-cli >> /tmp/cmake.log 2>&1 || { tail -30 /tmp/cmake.log; exit 1; }
ls -la build/bin/ | head

echo "converting to f16 gguf"
"$ROOT/venv_q/bin/python" -m pip install -q --index-url "$MIRROR" gguf sentencepiece protobuf >/dev/null 2>&1 || true
"$ROOT/venv_q/bin/python" "$LC/convert_hf_to_gguf.py" "$ROOT/models/dpo_merged" \
  --outtype f16 --outfile "$ROOT/models/dpo_f16.gguf" 2>&1 | tail -5

echo "quantizing Q4_K_M"
"$LC/build/bin/llama-quantize" "$ROOT/models/dpo_f16.gguf" "$ROOT/models/dpo_q4_k_m.gguf" Q4_K_M 2>&1 | tail -6
ls -lh "$ROOT/models/"*.gguf
echo "GGUF_DONE"
