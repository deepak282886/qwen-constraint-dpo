#!/usr/bin/env bash
# AWQ quantization env, attempt 1: llmcompressor (pure torch, no nvcc needed)
set -uo pipefail
export PATH="/root/.local/bin:${PATH}"
MIRROR=https://mirrors.aliyun.com/pypi/simple
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY="$ROOT/venv_q/bin/python"

uv venv --python 3.11 --clear "$ROOT/venv_q"
uv pip install --python "$PY" --index-url "$MIRROR" --torch-backend=cu124 "torch==2.6.0" 2>&1 | tail -2
uv pip install --python "$PY" --index-url "$MIRROR" llmcompressor "transformers==4.57.1" "datasets==4.8.0" accelerate 2>&1 | tail -4
"$PY" -c "import llmcompressor, transformers, torch; print('llmcompressor', llmcompressor.__version__, 'transformers', transformers.__version__, 'torch', torch.__version__)"
echo "QENV_DONE"
