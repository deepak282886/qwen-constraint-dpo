#!/usr/bin/env bash
# Capture everything a reader needs to reproduce a number: commit, hardware, package versions.
set -euo pipefail
OUT=${1:-env.txt}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-${EVAL_PY:-python3}}

{
  echo "date_ist: $(TZ=Asia/Kolkata date '+%Y-%m-%d %H:%M:%S')"
  echo "host: $(uname -srm)"
  echo "gpu: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)"
  echo "repo_commit: $(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo 'no-git')"
  echo "repo_dirty: $(git -C "$ROOT" status --porcelain 2>/dev/null | wc -l) files"
  echo "python: $("$PY" -c 'import sys;print(sys.version.split()[0])')"
  echo "--- packages ---"
  "$PY" - <<'EOF'
import torch, transformers, datasets, lm_eval, bitsandbytes, tokenizers
print("torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version())
print("transformers", transformers.__version__)
print("tokenizers", tokenizers.__version__)
print("datasets", datasets.__version__)
print("lm_eval", lm_eval.__version__)
print("bitsandbytes", bitsandbytes.__version__)
EOF
} | tee "$OUT"
