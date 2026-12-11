#!/usr/bin/env bash
# One tick of the persistent coordination loop: decide whether an agent turn is worth running, run it through
# run_agent.sh, and stop the loop when it is not safe to go on. Deterministic; the agent is only called at the end.
#   skip    nothing changed since the END of the last turn (queues, STATE.md, HEAD) — no tokens spent
#   refuse  pause file present, dirty tree, free disk under the reserve, daily cap of turns reached, state unreadable
#   pause   after 2 consecutive failed turns, or an authentication failure: the pause file is written and every later
#           tick refuses until a person removes it
# usage: tick.sh TASK.md        (anywhere inside the repository; run by cron or a tmux loop, e.g. every 20 minutes)
# State directory: UPB_TICK_STATE (default ~/upb-broker/tick): last_digest, turns_YYYYMMDD, failures, log.jsonl
# Environment: UPB_TICK_MAX_TURNS (per UTC day, default 24), UPB_TICK_RESERVE_GIB (default 150), UPB_TICK_QUEUES
# (colon-separated queue files to watch), UPB_TICK_MODE (read-only | write, default read-only), UPB_TICK_AGENT (the
# command run for a turn, default tools/coordinator/run_agent.sh), UPB_TICK_PAUSE (the pause file, default
# STATE/PAUSE: give the broker's `pause_file` the same path so that one file stops both).
# exit: 0 turn ran · 3 skipped (unchanged) · 4 refused · 5 paused now · 2 usage
set -uo pipefail
TASK_ARG=${1:?task file}
HOME_DIR=${HOME:-$(getent passwd "$(id -u)" | cut -d: -f6)}
S=${UPB_TICK_STATE:-$HOME_DIR/upb-broker/tick}; mkdir -p "$S/turns" || exit 2
PAUSE=${UPB_TICK_PAUSE:-$S/PAUSE}
MAX=${UPB_TICK_MAX_TURNS:-24}; RESERVE=${UPB_TICK_RESERVE_GIB:-150}; MODE=${UPB_TICK_MODE:-read-only}
DAY=$(date -u +%Y%m%d); NOW=$(date -u +%Y-%m-%dT%H:%M:%SZ)
say() { python3 -c 'import json,sys; print(json.dumps({"at": sys.argv[1], "outcome": sys.argv[2], "detail": sys.argv[3][:400]}))' "$NOW" "$1" "$2" >> "$S/log.jsonl"; echo "$1: $2"; }
put() { printf '%s\n' "$2" > "$1.tmp" && mv "$1.tmp" "$1"; }                      # a state file is never left half written
count() { local v; v=$(cat "$1" 2>/dev/null); [[ "$v" =~ ^[0-9]+$ ]] && echo "$v" || { [[ -e "$1" ]] && echo "$2" || echo 0; }; }   # unreadable = the fail-closed value
TASK=$(cd "$(dirname "$TASK_ARG")" 2>/dev/null && pwd)/$(basename "$TASK_ARG"); test -s "$TASK" || { echo "no task file" >&2; exit 2; }
TOP=$(git rev-parse --show-toplevel 2>/dev/null) || { echo "not in a repository" >&2; exit 2; }
cd "$TOP" || exit 2
AGENT=${UPB_TICK_AGENT:-$TOP/tools/coordinator/run_agent.sh}
exec 9> "$S/tick.lock"; flock -n 9 || { say refused "another tick is running"; exit 4; }
[[ -e "$PAUSE" ]] && { say refused "pause file $PAUSE"; exit 4; }
dirty=$(git status --porcelain) || { say refused "git status failed"; exit 4; }
[[ -z "$dirty" ]] || { say refused "dirty tree"; exit 4; }
free=$(df --output=avail -BG "$HOME_DIR" 2>/dev/null | tail -1 | tr -dc 0-9)
[[ "$free" =~ ^[0-9]+$ ]] && (( free >= RESERVE )) || { say refused "free disk '${free}' GiB under the reserve ${RESERVE} (or unreadable)"; exit 4; }
turns=$(count "$S/turns_$DAY" "$MAX")
(( turns < MAX )) || { say refused "daily cap of $MAX turns reached"; exit 4; }
IFS=: read -ra QUEUES <<< "${UPB_TICK_QUEUES:-}"
digest() {   # what the agent would see: queue states (id and status only), STATE.md, HEAD, the task
  { git rev-parse HEAD || echo NOHEAD; sha256sum STATE.md 2>/dev/null || echo NOSTATE
    for q in "${QUEUES[@]}"; do [[ -n "$q" ]] && { python3 -c "import json,sys; print(sorted((e['id'], e['status']) for e in json.load(open(sys.argv[1]))))" "$q" 2>/dev/null || echo "UNREADABLE $q"; }; done
    sha256sum "$TASK"; } | sha256sum | cut -d' ' -f1
}
before=$(digest)
[[ "$before" =~ ^[0-9a-f]{64}$ ]] || { say refused "the state digest could not be computed"; exit 4; }
if [[ "$before" == "$(cat "$S/last_digest" 2>/dev/null)" ]]; then say skipped "nothing changed"; exit 3; fi
OUT="$S/turns/$DAY-$(date -u +%H%M%S)"
put "$S/turns_$DAY" $((turns + 1))
rc=0; bash "$AGENT" --mode "$MODE" "$TASK" "$OUT" > "$S/last_turn.out" 2>&1 9>&- || rc=$?       # the agent and its children do not inherit the lock
if (( rc == 0 )); then
  after=$(digest); [[ "$after" =~ ^[0-9a-f]{64}$ ]] || after=$before
  put "$S/last_digest" "$after"; put "$S/failures" 0; say ran "$OUT"; exit 0      # the digest AFTER the turn: its own commits do not trigger the next one
fi
fails=$(( $(count "$S/failures" 1) + 1 )); put "$S/failures" "$fails"
if (( rc == 5 )); then put "$PAUSE" "$NOW authentication failure of every provider (run_agent.sh exit 5): log in again, then remove this file"; say paused "authentication"; exit 5; fi
if (( fails >= 2 )); then put "$PAUSE" "$NOW two consecutive failed turns (last exit $rc, $OUT): read $S/last_turn.out, then remove this file"; say paused "two failed turns"; exit 5; fi
say refused "turn failed (exit $rc), failure $fails of 2"; exit 4
