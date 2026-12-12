#!/usr/bin/env bash
set -uo pipefail
cd $ROOT
git add -A
git commit -q -m "GRPO (verifier reward, option a): null result. IFEval 0.4584 vs DPO 0.4677 (17/22, p=0.52); reward flat 0.668->0.554; reward-hack check 20/50 held-out" || echo "nothing new"
git log --oneline | head -4
echo "--- new files ---"
git ls-files | grep -E "grpo|reward_check|compare_three" | head -20
echo "--- size ---"
du -sh .git evals; df -h /c | tail -1
echo "--- status ---"
git status --porcelain | head
