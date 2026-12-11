#!/usr/bin/env bash
# One tick of the persistent coordination loop: decide whether an agent turn is worth running, run it through
# run_agent.sh, and stop the loop when it is not safe to go on. Deterministic; the agent is only called at the end.
#   skip    nothing changed since the last turn (queues, STATE.md, HEAD) — no tokens spent
#   refuse  pause file present, dirty tree, free disk under the reserve, daily cap of turns reached
#   pause   after 2 consecutive failed turns, or an authentication failure: the pause file is written and every later
#           tick refuses until a person removes it
# usage: tick.sh TASK.md        (from the repository root; run by cron or a tmux loop, e.g. every 20 minutes)
# State directory: UPB_TICK_STATE (default ~/upb-broker/tick): last_digest, turns_YYYYMMDD, failures, PAUSE, log.jsonl
# Environment: UPB_TICK_MAX_TURNS (per UTC day, default 24), UPB_TICK_RESERVE_GIB (default 150), UPB_TICK_QUEUES
# (space-separated queue files to watch), UPB_TICK_MODE (read-only | write, default read-only), UPB_TICK_AGENT
# (the command run for a turn, default tools/coordinator/run_agent.sh; a test gives a stub).
# exit: 0 turn ran · 3 skipped (unchanged) · 4 refused · 5 paused now · 2 usage
set -uo pipefail
TASK=${1:?task file}
S=${UPB_TICK_STATE:-$HOME/upb-broker/tick}; mkdir -p "$S"
MAX=${UPB_TICK_MAX_TURNS:-24}; RESERVE=${UPB_TICK_RESERVE_GIB:-150}; MODE=${UPB_TICK_MODE:-read-only}
AGENT=${UPB_TICK_AGENT:-tools/coordinator/run_agent.sh}
DAY=$(date -u +%Y%m%d); NOW=$(date -u +%Y-%m-%dT%H:%M:%SZ)
say() { printf '{"at": "%s", "outcome": "%s", "detail": "%s"}\n' "$NOW" "$1" "$2" >> "$S/log.jsonl"; echo "$1: $2"; }
test -s "$TASK" || { echo "no task file" >&2; exit 2; }
git rev-parse --show-toplevel > /dev/null 2>&1 || { echo "not in a repository" >&2; exit 2; }
exec 9> "$S/tick.lock"; flock -n 9 || { say refused "another tick is running"; exit 4; }
[[ -e "$S/PAUSE" ]] && { say refused "pause file $S/PAUSE: $(head -c 200 "$S/PAUSE")"; exit 4; }
[[ -z "$(git status --porcelain)" ]] || { say refused "dirty tree"; exit 4; }
free=$(df --output=avail -BG "$HOME" 2>/dev/null | tail -1 | tr -dc 0-9); free=${free:-0}
(( free >= RESERVE )) || { say refused "free disk ${free} GiB under the reserve ${RESERVE}"; exit 4; }
turns=$(cat "$S/turns_$DAY" 2>/dev/null || echo 0)
(( turns < MAX )) || { say refused "daily cap of $MAX turns reached"; exit 4; }
# what the agent would see: queue states (id and status only: a heartbeat or a timestamp is not a change), STATE.md, HEAD
digest=$( { git rev-parse HEAD; sha256sum STATE.md 2>/dev/null; for q in ${UPB_TICK_QUEUES:-}; do
    python3 -c "import json,sys; print(sorted((e['id'], e['status']) for e in json.load(open(sys.argv[1]))))" "$q" 2>/dev/null || echo "UNREADABLE $q"; done; sha256sum "$TASK"; } | sha256sum | cut -d' ' -f1)
if [[ "$digest" == "$(cat "$S/last_digest" 2>/dev/null)" ]]; then say skipped "nothing changed"; exit 3; fi
OUT="$S/turns/$DAY-$(date -u +%H%M%S)"; mkdir -p "$S/turns"
echo $((turns + 1)) > "$S/turns_$DAY"
rc=0; bash "$AGENT" --mode "$MODE" "$TASK" "$OUT" > "$S/last_turn.out" 2>&1 || rc=$?
if (( rc == 0 )); then
  echo "$digest" > "$S/last_digest"; echo 0 > "$S/failures"; say ran "$OUT"; exit 0
fi
fails=$(( $(cat "$S/failures" 2>/dev/null || echo 0) + 1 )); echo "$fails" > "$S/failures"
if (( rc == 5 )); then echo "$NOW authentication failure of every provider (run_agent.sh exit 5): log in again, then remove this file" > "$S/PAUSE"; say paused "authentication"; exit 5; fi
if (( fails >= 2 )); then echo "$NOW two consecutive failed turns (last exit $rc, $OUT): read $S/last_turn.out, then remove this file" > "$S/PAUSE"; say paused "two failed turns"; exit 5; fi
say refused "turn failed (exit $rc), failure $fails of 2"; exit 4
