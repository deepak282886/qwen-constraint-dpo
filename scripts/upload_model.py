"""Upload the model to the Hugging Face Hub. DOES NOT RUN BY DEFAULT.

Requires HF_TOKEN in the environment and an explicit --yes. Review the card and the
repo before publishing; this script exists so the upload is one command, not a manual procedure.

    export HF_TOKEN=...                  # never commit this
    python scripts/upload_model.py --repo your-name/qwen2.5-1.5b-dpo-constraints --dry-run
    python scripts/upload_model.py --repo your-name/qwen2.5-1.5b-dpo-constraints --yes
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="org/name on the HF Hub")
    ap.add_argument("--model-dir", default=str(ROOT / "models" / "dpo_merged"))
    ap.add_argument("--awq-dir", default=str(ROOT / "models" / "dpo_awq"))
    ap.add_argument("--gguf", default=str(ROOT / "models" / "dpo_q4_k_m.gguf"))
    ap.add_argument("--card", default=str(ROOT / "MODEL_CARD.md"))
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--dry-run", action="store_true", default=True)
    ap.add_argument("--yes", action="store_true", help="actually upload")
    a = ap.parse_args()

    plan = [
        (a.card, "README.md"),
        (f"{a.model_dir}/config.json", "dpo_merged/config.json"),
        (f"{a.model_dir}/model.safetensors", "dpo_merged/model.safetensors"),
        (f"{a.model_dir}/tokenizer.json", "dpo_merged/tokenizer.json"),
        (f"{a.model_dir}/tokenizer_config.json", "dpo_merged/tokenizer_config.json"),
        (f"{a.model_dir}/chat_template.jinja", "dpo_merged/chat_template.jinja"),
        (f"{a.gguf}", "dpo_q4_k_m.gguf"),
        (f"{a.awq_dir}/config.json", "dpo_awq/config.json"),
        (f"{a.awq_dir}/model.safetensors", "dpo_awq/model.safetensors"),
        (f"{a.awq_dir}/recipe.yaml", "dpo_awq/recipe.yaml"),
    ]
    print(f"repo: {a.repo}  private={a.private}  upload={'YES' if a.yes else 'no (dry run)'}")
    for src, dst in plan:
        p = Path(src)
        print(f"  {'OK ' if p.exists() else 'MISSING'} {dst:45s} {p.stat().st_size/1e6:10.1f} MB" if p.exists()
              else f"  MISSING {dst:45s} {p}")

    if not a.yes:
        print("\ndry run: nothing uploaded. Re-run with --yes after reviewing MODEL_CARD.md.")
        return

    token = os.environ.get("HF_TOKEN")
    if not token:
        # fall back to a token saved by `hf auth login` / `huggingface-cli login`
        try:
            from huggingface_hub import get_token
            token = get_token()
        except Exception:
            token = None
    if not token:
        sys.exit("no HF token: set HF_TOKEN or run `hf auth login` first")

    from huggingface_hub import HfApi, create_repo  # imported lazily

    api = HfApi(token=token)
    create_repo(a.repo, private=a.private, exist_ok=True, token=token)
    for src, dst in plan:
        if Path(src).exists():
            api.upload_file(path_or_fileobj=src, path_in_repo=dst, repo_id=a.repo, token=token)
            print("uploaded", dst)
    print("done:", f"https://huggingface.co/{a.repo}")


if __name__ == "__main__":
    main()
