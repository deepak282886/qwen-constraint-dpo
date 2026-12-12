"""Rename lm-eval output dirs that embed the model's absolute path.

lm-eval turns the model path into a directory name like
`__repo____models__dpo_merged`.
Keep only the trailing model name: `dpo_merged`.
"""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
pat = re.compile(r"(?:__repo__|__mnt__.*?)__models__(.+)$")

renamed = []
for p in sorted(ROOT.glob("evals/**/__mnt__*")) + sorted(ROOT.glob("evals/**/__repo__*")):
    m = pat.search(p.name)
    if not m or not p.is_dir():
        continue
    new = p.with_name(m.group(1))
    if new.exists():
        print("skip (exists):", new)
        continue
    subprocess.run(["git", "-C", str(ROOT), "mv", str(p), str(new)], check=False)
    if p.exists():                      # untracked: plain rename
        p.rename(new)
    renamed.append(f"{p.parent.parent.parent.name}/{p.parent.name}/{m.group(1)}")

print("renamed:", len(renamed))
for r in renamed:
    print("  ", r)
