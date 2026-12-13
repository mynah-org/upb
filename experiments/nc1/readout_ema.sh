#!/usr/bin/env bash
# Worker 1, CPU, inside tmux: the readout of the raw-against-EMA diagnostic (docs/SUPERVISED_TRACK.md section 14.1).
# Waits (bounded) until every SA-ema-* entry is final on both workers, then: collection and tables of the Kabyle
# panels, recognition of the parent-language and French panels, and the paired tables (paired_weights.py,
# paired_recognition.py). Every step is logged with a date; any failed step writes ema.FAILED and never ema.DONE.
# It decides nothing and queues nothing. usage: readout_ema.sh [LIMIT_S=36000]
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); S=$(cd "$HERE/../../standalone" && pwd); . "$S/env.sh" || exit 2
X=$UPB_RUNTIME/exp/nc1; R=$HOME/fable-upb-staging/regression/upb_native_r9/runs; L=$X/logs; O=$X/tables; T=$(date -u +%Y%m%dT%H%M%SZ); LIMIT=${1:-36000}
mkdir -p "$L" "$O"; export PYTHONPATH="$UPB_RUNTIME/stit/current/src${PYTHONPATH:+:$PYTHONPATH}"
FINAL='^(PASS|FAIL|FAILED|INCONCLUSIVE|SKIPPED|BLOCKED) '
Q() { python3 "$UPB_REPO/experiments/r9/qstat.py" "$UPB_RUNTIME/queues/standalone.json"; }
P() { ssh -n -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 "$UPB_PEER_SSH" "python3 ~/upb/experiments/r9/qstat.py ~/upb-runtime/queues/standalone.json" 2>/dev/null; }
fail() { echo "$(date -u +%FT%TZ) $*" | tee -a "$L/ema.FAILED"; exit 1; }
note() { echo "$(date -u +%FT%TZ) $*" >> "$L/ema.notes"; }
open_here() { Q | grep -E ' SA-ema-' | grep -cvE "$FINAL"; }
open_peer() { local s; s=$(P) || return 1; [[ -n "$s" ]] || return 1; echo "$s" | grep -E ' SA-ema-' | grep -cvE "$FINAL"; }
t0=$SECONDS
until [[ "$(open_here)" == 0 && "$(open_peer)" == 0 ]]; do (( SECONDS - t0 > LIMIT )) && fail "gave up after $LIMIT s: SA-ema entries still open (here $(open_here), peer $(open_peer))"; sleep 300; done
{ Q | grep -E ' SA-ema-'; P | grep -E ' SA-ema-'; } > "$L/ema_queue_status_$T.txt"
grep -vqE '^PASS ' "$L/ema_queue_status_$T.txt" && note "not every entry passed (ema_queue_status_$T.txt): the tables are made from what exists, the missing ones are reported as missing"
RC=0
ARMS=(G1 K0Lb K0 K0L K0b AB6n K0s B6d)          # raw partner = the arm itself (G1: G1-RAW), EMA = ARM-EMA
raw_of() { [[ "$1" == G1 ]] && echo G1-RAW || echo "$1"; }
ALL=(); for a in "${ARMS[@]}"; do ALL+=("$(raw_of "$a")" "$a-EMA"); done
bash "$HERE/collect.sh" ema "${ALL[@]}" > "$L/collect_ema_$T.log" 2>&1 || { RC=1; note "collect.sh returned an error (collect_ema_$T.log)"; }
pairs() { local pn=$1 out=() a r; for a in "${ARMS[@]}"; do r=$(raw_of "$a"); [[ -s "$X/$r/id_$pn.jsonl" && -s "$X/$a-EMA/id_$pn.jsonl" ]] && out+=("$a=$X/$r/id_$pn.jsonl:$X/$a-EMA/id_$pn.jsonl"); done; echo "${out[@]}"; }
for spec in 'zx:zˤ|z' 'sx:sˤ|s' 'hx:ħ|h|ħ,q|k|q' 'qx:q|k|q'; do
  pn=${spec%%:*}; c=${spec#*:}; p=$(pairs "$pn")
  if [[ -z "$p" ]]; then note "no pair for panel $pn"; RC=1; continue; fi
  # shellcheck disable=SC2086
  python3 "$HERE/paired_weights.py" "$O/ema_paired_${pn}_$T.json" "$c" $p > "$O/ema_paired_${pn}_$T.txt" 2>&1 || { RC=1; note "paired_weights failed on $pn"; }
done
# parent-language panels: recognition of both sides (the raw ones exist for most arms; G1-RAW is new), then paired
PV=(G1-RAW G1-EMA K0Lb-EMA K0-EMA K0L-EMA K0b-EMA AB6n-EMA K0s-EMA FR3-EMA K0Lb K0 K0L K0b AB6n K0s FR3)
bash "$HERE/preserve_score.sh" "parent=$R/R10-W2T-PE/eval/preserve" "${PV[@]}" > "$L/preserve_ema_$T.log" 2>&1 || { RC=1; note "preserve_score.sh returned an error (preserve_ema_$T.log)"; }
pv=(); for a in G1 K0Lb K0 K0L K0b AB6n K0s FR3; do r=$(raw_of "$a"); [[ -s "$X/$a-EMA/preserve/recognition.json" && -s "$X/$r/preserve/recognition.json" ]] && pv+=("$a:EMA-raw=$X/$a-EMA/preserve/recognition.json:$X/$r/preserve/recognition.json") || note "no parent-language pair for $a"; done
[[ -s "$X/G1-RAW/preserve/recognition.json" ]] && for a in K0Lb K0 K0L K0b AB6n K0s FR3; do [[ -s "$X/$a/preserve/recognition.json" ]] && pv+=("$a:raw-anchor_raw=$X/$a/preserve/recognition.json:$X/G1-RAW/preserve/recognition.json"); done
(( ${#pv[@]} )) && { python3 "$HERE/paired_recognition.py" "$O/ema_paired_pv_$T.json" "${pv[@]}" > "$O/ema_paired_pv_$T.txt" 2>&1 || { RC=1; note "paired_recognition failed on the parent-language panels"; }; }
# French
F() { echo "${1}_fr${2}@$X/$1/gen_fr$2"; }
bash "$HERE/preserve_score.sh" "$(F FR3-EMA 1000)" "$(F FR3-EMA 0500)" "$(F FS0-EMA 1000)" > "$L/fr_ema_$T.log" 2>&1 || { RC=1; note "preserve_score.sh returned an error on the French panels (fr_ema_$T.log)"; }
G() { echo "$X/$1/${1}_fr${2}_preserve/recognition.json"; }
fr=(); for a in "FR3 1000" "FR3 0500" "FS0 1000"; do set -- $a; [[ -s "$(G "$1-EMA" "$2")" && -s "$(G "$1" "$2")" ]] && fr+=("$1@$2:EMA-raw=$(G "$1-EMA" "$2"):$(G "$1" "$2")") || note "no French pair for $1 at $2"; done
[[ -s "$(G FR3-EMA 1000)" && -s "$(G FR3-EMA 0500)" ]] && fr+=("FR3-EMA:1000-500=$(G FR3-EMA 1000):$(G FR3-EMA 0500)")
[[ -s "$(G FR3-EMA 1000)" && -s "$(G FS0-EMA 1000)" ]] && fr+=("EMA@1000:FR3-FS0=$(G FR3-EMA 1000):$(G FS0-EMA 1000)")
(( ${#fr[@]} )) && { python3 "$HERE/paired_recognition.py" "$O/ema_paired_fr_$T.json" "${fr[@]}" > "$O/ema_paired_fr_$T.txt" 2>&1 || { RC=1; note "paired_recognition failed on the French panels"; }; }
if (( RC == 0 )) && ! grep -qiE "fetch error|failed|WARNING|no preservation generation" "$L/collect_ema_$T.log" "$L/preserve_ema_$T.log" "$L/fr_ema_$T.log" && [[ ! -s "$L/ema.notes" ]]; then echo "$(date -u +%FT%TZ) complete, tables $O/ema_*_$T.*" > "$L/ema.DONE"
else fail "a step failed or reported an error or a missing pair (ema.notes, collect_ema_$T.log, preserve_ema_$T.log, fr_ema_$T.log); the tables that exist are under $O/ema_*_$T.*"; fi
