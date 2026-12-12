#!/usr/bin/env bash
# Eval env for the vLLM backend: hardlinked copy of venv_serve so the serving env cannot be broken.
set -uo pipefail
export PATH="/root/.local/bin:${PATH}"
MIRROR=https://mirrors.aliyun.com/pypi/simple
D0="$(cd "$ROOT/../day0" && pwd)"
P1=$ROOT

if [ ! -x "$P1/venv_eval/bin/python" ]; then
  # hardlinks fail on the lib64 symlink; a plain copy is safe and keeps venv_serve untouched
  cp -a "$D0/venv_serve" "$P1/venv_eval"
  echo "copy done"
fi

uv pip install --python "$P1/venv_eval/bin/python" --index-url "$MIRROR" \
  lm-eval "datasets==4.8.0" langdetect immutabledict 2>&1 | tail -6

"$P1/venv_eval/bin/python" -c "import vllm, transformers, lm_eval, datasets; print('vllm', vllm.__version__, '| transformers', transformers.__version__, '| lm_eval', lm_eval.__version__, '| datasets', datasets.__version__)"
echo "EVALENV_DONE"
