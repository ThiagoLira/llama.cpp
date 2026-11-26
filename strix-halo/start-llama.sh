#!/bin/bash
# Qwen3.8-Flash-Next production server on Strix Halo (gfx1151, 128 GB), Vulkan/RADV.
# Build this branch first:
#   cmake -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF
#   cmake --build build -j16 --target llama-server
# Weights (Hugging Face, unsloth):
#   target: unsloth/Qwen3.8-Flash-Next-GGUF  UD-Q4_K_XL (4 shards, ~104 GB, revision 084c631ac2)
#   draft:  the same repo's MTP/ folder, self-contained Q4_K_M head (NOT the "shared-" one)
# Measured 2026-11-26 @70W (rewrite / novel t/s): short 64.0/46.2, 60k ctx 57.3/38.4, prefill 1032 @3.4k / 1078 @60k.

REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}
BIN=${BIN:-$REPO/build/bin/llama-server}
MODEL=${MODEL:-$HOME/models/qwen-q4kxl/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf}
DRAFT=${DRAFT:-$HOME/models/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf}
PORT=${PORT:-8080}
LOG=${LOG:-/tmp/llama-server-$PORT.log}

pkill -x llama-server 2>/dev/null && sleep 3

# LLAMA_ATTN_ROT_DISABLE=1: required by the model card for correct output on this arch.
LLAMA_ATTN_ROT_DISABLE=1 nohup "$BIN" \
  -m "$MODEL" \
  -md "$DRAFT" -ngld 999 \
  --spec-type draft-mtp --spec-draft-n-max 7 --spec-draft-p-min 0.7 \
  --host 127.0.0.1 --port "$PORT" -np 1 \
  -c 65536 -ngl 99 -fa on \
  --lazy-mode on \
  -ub 2048 -b 2048 \
  --reasoning-effort medium \
  --reasoning-budget 1536 \
  --reasoning-budget-message "Alright, I have thought about this long enough. Let me stop deliberating and write the final answer now." \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  > "$LOG" 2>&1 &

PID=$!
echo "llama-server starting (pid $PID), log: $LOG"
for i in $(seq 1 60); do
  kill -0 "$PID" 2>/dev/null || { echo "FAILED — server died during load:"; tail -5 "$LOG"; exit 1; }
  curl -s -m 2 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"ok"' && { echo "READY on http://127.0.0.1:$PORT (~$((i*5))s)"; exit 0; }
  sleep 5
done
echo "still loading after 5 min — check $LOG"; exit 1
