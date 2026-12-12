#!/usr/bin/env bash
set -uo pipefail
export PATH="/root/.local/bin:${PATH}"
export HF_HOME=/root/.cache/huggingface
ROOT=$(cd "$(dirname "$0")/.." && pwd)
uv pip install --python "$ROOT/venv_ft/bin/python" --index-url https://mirrors.aliyun.com/pypi/simple setuptools wheel 2>&1 | tail -2
cd "$ROOT"
echo "=== smoke train (64 pairs, 4 steps) ==="
./venv_ft/bin/python scripts/train_dpo.py --limit 64 --max-steps 4 --out models/dpo_smoke --tag dpo_smoke 2>&1 | tail -25
