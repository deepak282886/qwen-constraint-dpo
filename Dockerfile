# CPU image: ships the Q4_K_M GGUF and serves it with llama.cpp, no CUDA base needed.
# Build (not built in this repo's run):  docker build -t dpo-constraint-demo .
# Run:  docker run --rm -p 7860:7860 -v "$PWD/models:/models:ro" dpo-constraint-demo
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GGUF_PATH=/models/dpo_q4_k_m.gguf \
    N_THREADS=8 \
    PORT=7860 \
    GRADIO_ANALYTICS_ENABLED=False

WORKDIR /app

# llama-cpp-python builds from source; keep the toolchain so the wheel can compile.
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

COPY app.py .

EXPOSE 7860
CMD ["python", "app.py"]
