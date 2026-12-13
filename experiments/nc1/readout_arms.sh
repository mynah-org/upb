#!/usr/bin/env bash
# Worker 1, CPU, inside tmux: generic readout of a block. Waits (bounded) until every entry of the block's two
# specifications is final on its worker (experiments/nc1/queue_final.py: an empty, unreadable or foreign listing is
# NOT "finished"), then fetches and scores the Kabyle panels of the named arms and writes the joint tables
# (collect.sh), and the recognition of the parent-language panels of those arms that have one (preserve_score.sh).
# Then it checks, generation by generation as the two specifications list them, that the file the tables are made
# from EXISTS (the token file of each Kabyle panel, the recognition of each parent-language panel): collect.sh and
# preserve_score.sh return 0 also when an arm was skipped. Ends with <TAG>.DONE only if every step returned 0,
# every entry passed and every expected file exists; otherwise <TAG>.FAILED with the reasons (tables that exist
# are kept). Paired tables and verdicts are made from these files afterwards
# (paired_weights.py, paired_recognition.py, verdicts.py): this chain decides and queues nothing.
# usage: readout_arms.sh TAG SPEC_THIS_WORKER.json SPEC_PEER.json LIMIT_S ARM [ARM...]
set -uo pipefail
TAG=${1:?}; SPEC_A=${2:?}; SPEC_B=${3:?}; LIMIT=${4:?}; shift 4; (( $# )) || { echo "no arm" >&2; exit 2; }
[[ "$TAG" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || { echo "TAG must be a plain name" >&2; exit 2; }
[[ "$LIMIT" =~ ^[0-9]+$ ]] || { echo "LIMIT_S must be a number of seconds" >&2; exit 2; }
for a in "$@"; do [[ "$a" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo "arm '$a' is not a plain name" >&2; exit 2; }; done
HERE=$(cd "$(dirname "$0")" && pwd); S=$(cd "$HERE/../../standalone" && pwd); . "$S/env.sh" || exit 2
X=$UPB_RUNTIME/exp/nc1; R=$HOME/fable-upb-staging/regression/upb_native_r9/runs; L=$X/logs; T=$(date -u +%Y%m%dT%H%M%SZ); NOTES=$L/${TAG}_notes_$T.txt
mkdir -p "$L"; for m in "$TAG.DONE" "$TAG.FAILED"; do [[ -e "$L/$m" ]] && mv "$L/$m" "$L/$m.before_$T"; done
: > "$NOTES"
Q() { python3 "$UPB_REPO/experiments/r9/qstat.py" "$UPB_RUNTIME/queues/standalone.json"; }
P() { timeout 90 ssh -n -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 "$UPB_PEER_SSH" "python3 ~/upb/experiments/r9/qstat.py ~/upb-runtime/queues/standalone.json" 2>/dev/null; }
note() { echo "$(date -u +%FT%TZ) $*" >> "$NOTES"; }
fail() { { echo "$(date -u +%FT%TZ) $*"; cat "$NOTES"; } >> "$L/$TAG.FAILED"; exit 1; }
final() { local out; out=$("$1") || return 2; printf '%s\n' "$out" | python3 "$HERE/queue_final.py" "$2"; }
t0=$SECONDS
while :; do
  final Q "$SPEC_A"; a=$?; final P "$SPEC_B"; b=$?
  (( a == 0 && b == 0 )) && break
  (( SECONDS - t0 > LIMIT )) && fail "gave up after $LIMIT s: entries not final (this worker: $a, peer: $b; 1 = open, 2 = listing empty, unreadable or without the entries)"
  sleep 300
done
{ Q | python3 "$HERE/queue_final.py" "$SPEC_A" --print-not-passed; P | python3 "$HERE/queue_final.py" "$SPEC_B" --print-not-passed; } > "$L/${TAG}_not_passed_$T.txt" 2>&1
[[ -s "$L/${TAG}_not_passed_$T.txt" ]] && note "entries that did not pass (${TAG}_not_passed_$T.txt): $(tr '\n' ';' < "$L/${TAG}_not_passed_$T.txt")"
bash "$HERE/collect.sh" "$TAG" "$@" > "$L/collect_${TAG}_$T.log" 2>&1 || note "collect.sh returned $? (collect_${TAG}_$T.log)"
PV=()
for a in "$@"; do
  if [[ -s "$X/$a/gen_pv/results.json" ]]; then PV+=("$a")
  elif timeout 60 ssh -n -o BatchMode=yes -o ConnectTimeout=15 "$UPB_PEER_SSH" "test -s ~/upb-runtime/exp/nc1/$a/gen_pv/results.json" 2>/dev/null; then PV+=("$a"); fi
done
if (( ${#PV[@]} )); then bash "$HERE/preserve_score.sh" "parent=$R/R10-W2T-PE/eval/preserve" "${PV[@]}" > "$L/preserve_${TAG}_$T.log" 2>&1 || note "preserve_score.sh returned $? (preserve_${TAG}_$T.log)"; fi
# every generation of the two specifications must have produced the file its table is made from
while read -r arm pn; do
  [[ -n "$arm" ]] || continue
  case "$pn" in
    zx|sx|hx|qx) [[ -s "$X/$arm/id_$pn.jsonl" ]] || note "no token file for $arm $pn (generation missing, not fetched, or scoring failed)" ;;
    pv) [[ -s "$X/$arm/preserve/recognition.json" ]] || note "no parent-language recognition for $arm" ;;
    *) note "panel $pn of $arm is not read by this chain" ;;
  esac
done < <(python3 "$HERE/queue_final.py" "$SPEC_A" --expected; python3 "$HERE/queue_final.py" "$SPEC_B" --expected)
if [[ -s "$NOTES" ]]; then fail "incomplete or with errors (tables that exist: $X/tables/${TAG}_*); reasons:"
else echo "$(date -u +%FT%TZ) complete: every entry passed, every step returned 0; tables $X/tables/${TAG}_*; parent languages: ${PV[*]:-none}" > "$L/$TAG.DONE"; fi
