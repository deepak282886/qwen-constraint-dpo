#!/usr/bin/env bash
set -uo pipefail
cd $ROOT
git add -A
git commit -q -m "DPO measured: IFEval prompt-strict 0.3993->0.4677 (McNemar p=0.0006); GSM8K flexible 0.5754->0.6065, strict 0.3563->0.2843 (formatting regression)" || echo "nothing new"
git log --oneline | head -3
echo "--- tracked eval/data files ---"
git ls-files | grep -E "^evals/(baseline|dpo)/|^data/|^scripts/" | head -40
echo "--- sizes ---"
du -sh .git evals
echo "--- status ---"
git status --porcelain | head -5
