#!/usr/bin/env bash
# Small app venv on ext4: gradio + llama-cpp-python (CPU). Mirrors the Docker image path,
# keeps the eval venv untouched, and uses no GPU while training runs.
set -uo pipefail
export PATH="/root/.local/bin:${PATH}"
MIRROR=https://mirrors.aliyun.com/pypi/simple
V=/root/venvs/app

mkdir -p /root/venvs
uv venv --python 3.11 --clear "$V"
uv pip install --python "$V/bin/python" --index-url "$MIRROR" gradio 2>&1 | tail -3
echo "--- building llama-cpp-python (compiles, ~5-10 min) ---"
CMAKE_ARGS="-DGGML_NATIVE=ON" uv pip install --python "$V/bin/python" --index-url "$MIRROR" llama-cpp-python 2>&1 | tail -5
"$V/bin/python" -c "import gradio, llama_cpp; print('gradio', gradio.__version__, '| llama_cpp', llama_cpp.__version__)"
echo "APPENV_DONE"
