#!/usr/bin/env bash
# One agent turn from the command line, whichever provider is available. Small on purpose: it does not schedule,
# train or decide. Deterministic work (training, evaluation, budget, recovery) stays in the queue tools; this only
# starts an LLM agent with a task file and records what it was asked and what it answered.
#
# usage: run_agent.sh [--mode read-only|write] [--providers "codex agy"] [--effort LEVEL] TASK.md OUT_DIR
#   TASK.md   the task, self-contained; the agent is told to read AGENTS.md and STATE.md first
#   OUT_DIR   must not exist; receives task.md, answer.md, log.txt, run.json. In write mode it must be OUTSIDE the
#             repository (run records are not something the agent should commit) and the tree must be clean.
# Write mode: one agent per checkout (flock where available, otherwise a lock file that is never taken over: remove
# a stale one by hand). No second provider is tried once the first has touched the tree.
# Limits (docs/coordinator.md): `agy` headless has no tools and never writes; a sandboxed writer cannot reach the
# queue tools. Verified so far: read-only, one provider, development machine.
# Environment: UPB_CODEX_MODEL (optional), UPB_AGENT_TIMEOUT seconds (default 3600).
# exit: 0 answer written · 2 usage · 4 no provider answered · 5 authentication failure · 6 lock held · 7 dirty tree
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
[[ "$MODE" == read-only || "$MODE" == write ]] || { echo "--mode is read-only or write" >&2; exit 2; }
command -v timeout > /dev/null || { echo "timeout(1) is required" >&2; exit 2; }
abs() { case "$1" in /*) echo "$1" ;; *) echo "$PWD/$1" ;; esac; }
TASK=$(abs "$TASK"); OUT=$(abs "$OUT")                       # the providers run from the repository root
ROOT=$(git rev-parse --show-toplevel)
test -s "$TASK"; test ! -e "$OUT"
dirty() { [[ -n "$(git -C "$ROOT" status --porcelain)" ]]; }
if [[ "$MODE" == write ]]; then
  case "$OUT/" in "$ROOT"/*) echo "write mode: OUT_DIR must be outside the repository" >&2; exit 2 ;; esac
  dirty && { echo "write mode refused: the working tree is not clean" >&2; exit 7; }
  LOCK="$(cd "$ROOT" && cd "$(git rev-parse --git-common-dir)" && pwd)/upb-agent.lock"
  if command -v flock > /dev/null; then                      # released by the kernel however the process ends
    exec 9>> "$LOCK"; flock -n 9 || { echo "another agent holds the write lock ($LOCK)" >&2; exit 6; }
  else
    ( set -o noclobber; echo "$$ $(date -u +%FT%TZ) $OUT" > "$LOCK" ) 2>/dev/null || { echo "write lock present: $(cat "$LOCK") (remove it by hand if that process is gone)" >&2; exit 6; }
    trap 'rm -f "$LOCK"' EXIT
  fi
fi
mkdir -p "$OUT"; cp "$TASK" "$OUT/task.md"
TIMEOUT=${UPB_AGENT_TIMEOUT:-3600}
TAIL="End your answer with a section 'NOT VERIFIED' listing what you could not check."
PREFIX="You are working in the UPB repository at the current directory. Read AGENTS.md and STATE.md first and follow them. Mode: $MODE. Then carry out the task in the file $OUT/task.md. $TAIL"
read -r -a PROV <<< "$PROVIDERS"
used=""; class=FAILED
for p in "${PROV[@]}"; do
  command -v "$p" > /dev/null || { echo "$p: not installed" >> "$OUT/log.txt"; continue; }
  echo "== $p $(date -u +%FT%TZ)" >> "$OUT/log.txt"
  rm -f "$OUT/answer.md"; rc=0
  case "$p" in
    codex)
      cmd=(codex exec); [[ -n "${UPB_CODEX_MODEL:-}" ]] && cmd+=(-m "$UPB_CODEX_MODEL")
      sb=read-only; [[ "$MODE" == write ]] && sb=workspace-write
      cmd+=(-c "model_reasoning_effort=\"$EFFORT\"" -s "$sb" -o "$OUT/answer.md" "$PREFIX")
      ( cd "$ROOT" && timeout -k 30 "$TIMEOUT" "${cmd[@]}" < /dev/null >> "$OUT/log.txt" 2>&1 ) || rc=$? ;;
    agy)   # headless: no tool use, it only sees the task text; one command-line argument must stay under 128 KiB
      [[ "$MODE" == read-only ]] || { echo "agy: headless mode cannot write; skipped" >> "$OUT/log.txt"; continue; }
      [[ $(wc -c < "$OUT/task.md") -lt 120000 ]] || { echo "agy: task over 120 KB; skipped" >> "$OUT/log.txt"; continue; }
      ( cd "$ROOT" && timeout -k 30 "$TIMEOUT" agy -p "Mode: read-only. $TAIL"$'\n\n'"$(cat "$OUT/task.md")" --effort "$EFFORT" > "$OUT/answer.md" 2>> "$OUT/log.txt" < /dev/null ) || rc=$? ;;
    *) echo "$p: no adapter" >> "$OUT/log.txt"; continue ;;
  esac
  if [[ $rc == 0 && -s "$OUT/answer.md" ]]; then used=$p; class=OK; break; fi
  echo "$p: rc=$rc, answer $(wc -c < "$OUT/answer.md" 2>/dev/null || echo 0) bytes" >> "$OUT/log.txt"
  [[ $rc == 124 || $rc == 137 ]] && class=TIMEOUT
  grep -qiE "401|unauthori[sz]ed|not logged in|login required|token.*expired" "$OUT/log.txt" && class=AUTH_EXPIRED
  if [[ "$MODE" == write ]] && dirty; then class=DIRTY_TREE; echo "$p failed after changing the tree: no other provider is tried" >> "$OUT/log.txt"; break; fi
done
if [[ "$MODE" == write ]] && dirty; then git -C "$ROOT" diff > "$OUT/uncommitted.patch" || true; fi
python3 - "$OUT" "$used" "$MODE" "$(git -C "$ROOT" rev-parse HEAD)" "$class" <<'PY'
import json, sys, time
out, used, mode, head, cls = sys.argv[1:6]
json.dump({"schema": "upb-agent-run/2", "status": "COMPLETE" if used else "FAILED", "failure_class": cls, "provider": used or None, "mode": mode,
           "repository_commit_after": head, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, open(f"{out}/run.json", "w"), indent=1)
PY
[[ -n "$used" ]] || { echo "no provider produced an answer ($class; see $OUT/log.txt)" >&2; [[ $class == AUTH_EXPIRED ]] && exit 5; exit 4; }
echo "$used -> $OUT/answer.md"
