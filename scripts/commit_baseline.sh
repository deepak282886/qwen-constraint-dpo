#!/usr/bin/env bash
set -euo pipefail
cd $ROOT
git add -A
git commit -q -m "Baseline measured: IFEval prompt-strict 0.3993, GSM8K flexible 0.5754 (541/1319, greedy, seed 42)" || echo "nothing new"
git log --oneline | head -3
echo "--- tracked files ---"
git ls-files | head -30
echo "--- repo size ---"
du -sh .git evals
echo "--- status ---"
git status --porcelain | head -5
