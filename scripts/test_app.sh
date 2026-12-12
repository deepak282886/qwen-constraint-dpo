#!/usr/bin/env bash
# Stage 4.2: start the Gradio app on the GGUF backend, hit it from a client, record the test log.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
V=/root/venvs/app/bin/python
OUT=$ROOT/evals/app_test.txt

for p in $(pgrep -f "python app.py"); do kill "$p" 2>/dev/null; done
sleep 2

cd "$ROOT"
GGUF_PATH=/root/dpo_q4.gguf PORT=7860 N_THREADS=8 "$V" app.py > /root/app.log 2>&1 &
APID=$!
echo "app pid $APID"

for i in $(seq 1 60); do
  code=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:7860/ 2>/dev/null)
  [ "$code" = "200" ] && { echo "HTTP 200 after $((i*2))s"; break; }
  sleep 2
done

{
  echo "Gradio app test (Stage 4.2)"
  echo "backend : llama.cpp CPU via llama-cpp-python, GGUF Q4_K_M (941 MB)"
  echo "cmd     : GGUF_PATH=/root/dpo_q4.gguf PORT=7860 python app.py"
  echo "http    : $(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:7860/)"
  echo "title   : $(curl -s http://127.0.0.1:7860/ | grep -o '<title>[^<]*</title>' | head -1)"
  echo
} | tee "$OUT"

"$V" - "$OUT" <<'EOF' 2>&1 | tee -a "$OUT"
import sys
from gradio_client import Client
c = Client("http://127.0.0.1:7860", verbose=False)
res = c.predict("Explain the water cycle to a beginner. Answer in exactly 30 words.", 192, 0.0, api_name="/run")
print("prompt  : Explain the water cycle to a beginner. Answer in exactly 30 words.")
print("answer  :", res[0].strip())
print("stats   :", res[1].strip())
EOF

kill $APID 2>/dev/null
echo "APP_TEST_DONE"
