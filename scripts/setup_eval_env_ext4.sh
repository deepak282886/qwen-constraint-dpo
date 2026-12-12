#!/usr/bin/env bash
# Eval venv for the vLLM backend, on WSL ext4 (drvfs chokes on multi-GB venv trees).
# Keeps day0/venv_serve untouched.
set -uo pipefail
export PATH="/root/.local/bin:${PATH}"
MIRROR=https://mirrors.aliyun.com/pypi/simple
V=/root/venvs/eval

mkdir -p /root/venvs
uv venv --python 3.11 --clear "$V"
uv pip install --python "$V/bin/python" --index-url "$MIRROR" --torch-backend=cu124 "vllm==0.8.5.post1" 2>&1 | tail -4
uv pip install --python "$V/bin/python" --index-url "$MIRROR" lm-eval "datasets==4.8.0" langdetect immutabledict "transformers==4.51.3" setuptools wheel 2>&1 | tail -4
"$V/bin/python" -c "import vllm, transformers, lm_eval, datasets; print('vllm', vllm.__version__, '| transformers', transformers.__version__, '| lm_eval', lm_eval.__version__, '| datasets', datasets.__version__)"
echo "EVALENV_DONE"
