#!/usr/bin/env bash
# Training venv for DPO/GRPO. Deliberately separate from day0/venv_train so the
# eval environment that produced the baseline stays byte-identical.
set -uo pipefail
export PATH="/root/.local/bin:${PATH}"
MIRROR=https://mirrors.aliyun.com/pypi/simple
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY="$ROOT/venv_ft/bin/python"

uv venv --python 3.11 --clear "$ROOT/venv_ft"

echo "=== torch 2.6.0+cu124 (same as eval env) ==="
uv pip install --python "$PY" --index-url "$MIRROR" --torch-backend=cu124 "torch==2.6.0" 2>&1 | tail -3

echo "=== unsloth attempt (brief asks for Unsloth + TRL) ==="
uv pip install --python "$PY" --index-url "$MIRROR" --torch-backend=cu124 "unsloth[cu124-torch260]" 2>&1 | tail -6
echo "UNSLOTH_EXIT=$?"
"$PY" -c "import unsloth; print('unsloth', unsloth.__version__)" 2>&1 | tail -3

echo "=== trl / peft / bnb ==="
uv pip install --python "$PY" --index-url "$MIRROR" trl peft bitsandbytes accelerate "datasets==4.8.0" "transformers==4.57.1" sentencepiece protobuf 2>&1 | tail -4

"$PY" - <<'EOF'
import torch, transformers, trl, peft, bitsandbytes, datasets
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.version.cuda)
print("transformers", transformers.__version__, "| trl", trl.__version__, "| peft", peft.__version__)
print("bitsandbytes", bitsandbytes.__version__, "| datasets", datasets.__version__)
EOF
echo "FT_ENV_DONE"
