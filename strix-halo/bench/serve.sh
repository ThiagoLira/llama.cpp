#!/bin/bash
# usage: serve.sh <llama-server binary> [extra flags...]
# Starts llama-server on :8080 with the production base flags, waits for /health, verifies the listener PID.
# Env: MODEL, DRAFT, LAZY (default on). Extra flags override the defaults (last flag wins).
HERE=$(cd "$(dirname "$0")" && pwd)
BIN=$1; shift
MODEL=${MODEL:-$HOME/models/qwen-q4kxl/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf}
DRAFT=${DRAFT:-$HOME/models/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf}
LOG=$HERE/serve.log
# pkill -x with a regex: renamed binaries (llama-server-A) are NOT matched by `pkill -x llama-server`.
pkill -x 'llama-server.*' 2>/dev/null
for i in $(seq 1 60); do pgrep -x 'llama-server.*' >/dev/null || break; sleep 1; done
for i in $(seq 1 30); do ss -ltn | grep -q ':8080 ' || break; sleep 1; done
sleep 2
export LLAMA_ATTN_ROT_DISABLE=1
export LD_LIBRARY_PATH="$(dirname "$BIN")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
nohup "$BIN" -m "$MODEL" -md "$DRAFT" -ngld 999 --spec-type draft-mtp --spec-draft-n-max 7 --spec-draft-p-min 0.7 \
  -c 65536 -ngl 99 -fa on --lazy-mode ${LAZY:-on} -ub 2048 -b 2048 -np 1 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --port 8080 --host 127.0.0.1 "$@" > "$LOG" 2>&1 &
PID=$!
for i in $(seq 1 400); do
  kill -0 $PID 2>/dev/null || { echo "SERVER DIED"; tail -5 "$LOG"; exit 1; }
  curl -sf http://127.0.0.1:8080/health >/dev/null 2>&1 && break
  sleep 1
done
LPID=$(ss -ltnp 2>/dev/null | grep ':8080 ' | grep -oE 'pid=[0-9]+' | head -1 | cut -d= -f2)
[ "$LPID" = "$PID" ] || { echo "LISTENER PID MISMATCH $LPID vs $PID (another server is answering)"; exit 1; }
echo "READY pid=$PID after ${i}s bin=$BIN extra=[$*]"
