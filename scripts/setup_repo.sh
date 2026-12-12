#!/usr/bin/env bash
set -euo pipefail
export PATH="/root/.local/bin:${PATH}"
ROOT=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$ROOT/requirements"
uv pip freeze --python ${EVAL_PY:-python3} > "$ROOT/requirements/eval_freeze.txt"
wc -l "$ROOT/requirements/eval_freeze.txt"
sed -i 's/\r$//' "$ROOT"/scripts/*.sh
cd "$ROOT"
git init -q 2>/dev/null || true
git config user.name "Deepak Yadav"
git config user.email "deepak@localhost"
git add -A
git commit -q -m "Baseline harness for Qwen2.5-1.5B-Instruct: IFEval + GSM8K, greedy, seed 42" || echo "nothing to commit"
git log --oneline | head -3
