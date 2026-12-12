#!/usr/bin/env bash
# Serve a model with vLLM, wait for health, benchmark at C=1/4/16, record peak VRAM, shut down.
# usage: bench_serving.sh <model_path_or_name> <served_name> <tag>
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY="${PY:-python3}"   # point at any venv with the pinned deps
MODEL=$1
NAME=$2
TAG=$3
OUT="$ROOT/evals/serving"
mkdir -p "$OUT"
LOG="$OUT/${TAG}_server.log"

for p in $(pgrep -f "vllm.entrypoints.openai.api_server"); do kill "$p" 2>/dev/null; done
sleep 3

export HF_HOME=/root/.cache/huggingface
export HF_HUB_OFFLINE=1

"$PY" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" --served-model-name "$NAME" \
  --max-model-len 2048 --gpu-memory-utilization 0.85 --port 8000 > "$LOG" 2>&1 &
SPID=$!
echo "server pid $SPID"

for i in $(seq 1 240); do
  curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1 && { echo "healthy after $((i*2))s"; break; }
  kill -0 $SPID 2>/dev/null || { echo "SERVER DIED"; tail -25 "$LOG"; exit 1; }
  sleep 2
done
curl -sf http://127.0.0.1:8000/health >/dev/null || { echo "NOT HEALTHY"; tail -20 "$LOG"; kill $SPID; exit 1; }

# sample VRAM while benchmarking
( peak=0; while kill -0 $SPID 2>/dev/null; do
    v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$v" -gt "$peak" ] && peak=$v && echo "$peak" > "$OUT/${TAG}_vram_peak.txt"
    sleep 0.5
  done ) &
SAMPLER=$!

"$PY" "$ROOT/scripts/bench_vllm.py" --model "$NAME" --out "$OUT/${TAG}_vllm.json"
echo "peak VRAM MiB: $(cat "$OUT/${TAG}_vram_peak.txt" 2>/dev/null)"

kill $SAMPLER 2>/dev/null
kill $SPID 2>/dev/null
sleep 3
echo "SERVING_DONE_${TAG}"
