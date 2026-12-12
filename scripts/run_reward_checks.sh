#!/usr/bin/env bash
set -uo pipefail
export HF_HOME=/root/.cache/huggingface
export HF_HUB_OFFLINE=1
cd $ROOT
echo "=== before (DPO model) ==="
./venv_train 2>/dev/null || true
${EVAL_PY:-python3} scripts/reward_hacking_check.py --model models/dpo_merged --tag dpo
echo "=== after (GRPO model) ==="
${EVAL_PY:-python3} scripts/reward_hacking_check.py --model models/grpo_merged --tag grpo
