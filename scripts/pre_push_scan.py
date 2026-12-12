"""Pre-push scan: secrets, local paths, .env files, and benchmark test data inside the repo.

Run before any push. Exit code 1 means DO NOT PUSH.

    python scripts/pre_push_scan.py            # report only
    python scripts/pre_push_scan.py --fix      # rewrite local paths to placeholders, strip test items
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SECRET_PATTERNS = [
    (r"hf_[A-Za-z0-9]{20,}", "Hugging Face token"),
    (r"gh[pousr]_[A-Za-z0-9]{20,}", "GitHub token"),
    (r"sk-[A-Za-z0-9]{20,}", "OpenAI-style key"),
    (r"AKIA[0-9A-Z]{16}", "AWS access key"),
    (r"-----BEGIN [A-Z ]*PRIVATE KEY-----", "private key"),
    (r"(?i)(api[_-]?key|secret|password|passwd|token)\s*[:=]\s*['\"][^'\"]{8,}['\"]", "hardcoded credential"),
]

PATH_PATTERNS = [
    (re.compile(r"<repo>"), "<repo>"),
    (re.compile(r"<home>/projects/portfolio/day0"), "<day0>"),
    (re.compile(r"<home>/projects/portfolio"), "<portfolio>"),
    (re.compile(r"[A-Za-z]:\\\\?Users\\\\?[A-Za-z0-9._-]+"), "<home>"),
    (re.compile(r"/c/Users/[A-Za-z0-9._-]+"), "<home>"),
    (re.compile(r"/home/[A-Za-z0-9._-]+"), "<home>"),
]

# these scripts contain the patterns by definition (they are the sanitiser/scan tooling)
SKIP = {"pre_push_scan.py", "sanitize.py", "portabilize.py"}

TEXT_EXT = {".md", ".py", ".txt", ".json", ".jsonl", ".sh", ".yaml", ".yml", ".example", ".lock",
            ".toml", ".cfg", ".ini", ".gitignore", ""}

FORBIDDEN_NAMES = {".env", "secrets.json", "id_rsa", "id_ed25519"}


def tracked_files() -> list[Path]:
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files"], capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit("not a git repo")
    files = [ROOT / line for line in out.stdout.splitlines() if line.strip()]
    untracked = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--others", "--exclude-standard"],
                              capture_output=True, text=True).stdout.splitlines()
    return files + [ROOT / u for u in untracked if u.strip()]


def scan(fix: bool) -> int:
    problems = []
    files = tracked_files()
    for p in files:
        if not p.is_file() or p.suffix.lower() not in TEXT_EXT:
            continue
        if p.name in SKIP:
            continue
        if p.name in FORBIDDEN_NAMES:
            problems.append(f"SECRET FILE: {p.relative_to(ROOT)}")
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue

        for pat, label in SECRET_PATTERNS:
            for m in re.finditer(pat, text):
                problems.append(f"{label}: {p.relative_to(ROOT)} :: {m.group(0)[:40]}")

        changed = text
        for rx, repl in PATH_PATTERNS:
            if rx.search(changed):
                n = len(rx.findall(changed))
                problems.append(f"LOCAL PATH ({n}x): {p.relative_to(ROOT)} :: {rx.pattern[:40]}")
                changed = rx.sub(repl, changed)

        if fix and changed != text:
            p.write_text(changed, encoding="utf-8")

    # benchmark test items must not live in the repo (per-sample files keep outputs + ids only)
    stripped = 0
    for p in files:
        if p.suffix == ".jsonl" and "samples_" in p.name:
            rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            if any("doc" in r or "target" in r for r in rows):
                problems.append(f"TEST DATA: {p.relative_to(ROOT)} still contains doc/target fields")
                if fix:
                    for r in rows:
                        r.pop("doc", None)
                        r.pop("target", None)
                    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
                    stripped += 1

    print(f"scanned {len(files)} files")
    if problems:
        print(f"{len(problems)} issue(s):")
        for x in problems[:60]:
            print("  -", x)
    else:
        print("clean: no secrets, no local paths, no test items, no .env files")
    if fix:
        print(f"rewrote local paths; stripped test items from {stripped} sample file(s)")
    return 1 if problems and not fix else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fix", action="store_true")
    raise SystemExit(scan(ap.parse_args().fix))
