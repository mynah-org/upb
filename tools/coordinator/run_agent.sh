#!/usr/bin/env bash
# One agent turn from the command line, whichever provider is available. Small on purpose: it does not schedule,
# train or decide. Deterministic work (training, evaluation, budget, recovery) stays in the queue tools; this only
# starts an LLM agent with a task file and records what it was asked and what it answered.
#
# usage: run_agent.sh [--mode read-only|write] [--providers "codex agy"] [--effort LEVEL] TASK.md OUT_DIR
#   TASK.md   the task, self-contained; the agent is told to read AGENTS.md and STATE.md first
#   OUT_DIR   must not exist; receives task.md, answer.md, log.txt, run.json
# One agent with write access per checkout: a lock in the repository's .git directory refuses a second one.
# Providers are tried in order; the first that exits 0 with a non-empty answer wins (quota or auth failure = next).
# Environment: UPB_CODEX_MODEL (no default: the provider's own), UPB_AGENT_TIMEOUT seconds (default 3600).
set -euo pipefail
MODE=read-only; PROVIDERS="codex agy"; EFFORT=high
while [[ $# -gt 2 ]]; do
  case "$1" in
    --mode) MODE=$2; shift 2 ;;
    --providers) PROVIDERS=$2; shift 2 ;;
    --effort) EFFORT=$2; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
TASK=${1:?task file}; OUT=${2:?output directory}
abs() { case "$1" in /*) echo "$1" ;; *) echo "$PWD/$1" ;; esac; }
TASK=$(abs "$TASK"); OUT=$(abs "$OUT")                       # the providers run from the repository root
[[ "$MODE" == read-only || "$MODE" == write ]] || { echo "--mode is read-only or write" >&2; exit 2; }
ROOT=$(git rev-parse --show-toplevel)
test -s "$TASK"; test ! -e "$OUT"
TIMEOUT=${UPB_AGENT_TIMEOUT:-3600}
PREFIX="You are working in the UPB repository at the current directory. Read AGENTS.md and STATE.md first and follow them. Mode: $MODE. Then carry out the task in the file $OUT/task.md. End your answer with a section 'NOT VERIFIED' listing what you could not check."
LOCK="$ROOT/.git/upb-agent.lock"
if [[ "$MODE" == write ]]; then
  if [[ -e "$LOCK" ]] && ! kill -0 "$(cut -d' ' -f1 "$LOCK")" 2>/dev/null; then
    echo "taking over a lock whose process is gone: $(cat "$LOCK")" >&2; rm -f "$LOCK"
  fi
  if ! ( set -o noclobber; echo "$$ $(date -u +%FT%TZ) $OUT" > "$LOCK" ) 2>/dev/null; then
    echo "another agent holds the write lock: $(cat "$LOCK")" >&2; exit 6          # nothing was created
  fi
  trap 'rm -f "$LOCK"' EXIT
fi
mkdir -p "$OUT"; cp "$TASK" "$OUT/task.md"
used=""; rc=1
for p in $PROVIDERS; do
  command -v "$p" > /dev/null || { echo "$p: not installed" >> "$OUT/log.txt"; continue; }
  echo "== $p $(date -u +%FT%TZ)" >> "$OUT/log.txt"
  rc=0
  case "$p" in
    codex)
      sb=read-only; [[ "$MODE" == write ]] && sb=workspace-write
      ( cd "$ROOT" && timeout "$TIMEOUT" codex exec ${UPB_CODEX_MODEL:+-m "$UPB_CODEX_MODEL"} -c model_reasoning_effort="$EFFORT" -s "$sb" \
          -o "$OUT/answer.md" "$PREFIX" < /dev/null >> "$OUT/log.txt" 2>&1 ) || rc=$? ;;
    agy)   # headless: no tool use, so it only sees what the task file itself contains (inline the material; < 150 KB)
      [[ "$MODE" == read-only ]] || { echo "agy: headless mode cannot write; skipped" >> "$OUT/log.txt"; rc=1; continue; }
      [[ $(wc -c < "$TASK") -lt 150000 ]] || { echo "agy: task over 150 KB would be truncated; skipped" >> "$OUT/log.txt"; rc=1; continue; }
      ( cd "$ROOT" && timeout "$TIMEOUT" agy -p "$(cat "$TASK")" --effort "$EFFORT" > "$OUT/answer.md" 2>> "$OUT/log.txt" < /dev/null ) || rc=$? ;;
    *) echo "$p: no adapter" >> "$OUT/log.txt"; rc=1 ;;
  esac
  if [[ $rc == 0 && -s "$OUT/answer.md" ]]; then used=$p; break; fi
  echo "$p: rc=$rc, answer $(wc -c < "$OUT/answer.md" 2>/dev/null || echo 0) bytes" >> "$OUT/log.txt"; rc=1
done
python3 - "$OUT" "$used" "$MODE" "$(git -C "$ROOT" rev-parse HEAD)" <<'PY'
import json, sys, time
out, used, mode, head = sys.argv[1:5]
json.dump({"schema": "upb-agent-run/1", "status": "COMPLETE" if used else "FAILED", "provider": used or None, "mode": mode,
           "repository_commit": head, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, open(f"{out}/run.json", "w"), indent=1)
PY
[[ -n "$used" ]] || { echo "no provider produced an answer (see $OUT/log.txt)" >&2; exit 4; }
echo "$used -> $OUT/answer.md"
