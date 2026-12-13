#!/usr/bin/env bash
# Worker 1, CPU, inside tmux: the readout of the raw-against-EMA diagnostic (docs/SUPERVISED_TRACK.md section 14.1).
# Waits (bounded) until every entry of the two specifications is final on its worker — an empty or unreadable
# listing, or one without the entries, is NOT "finished" (experiments/nc1/queue_final.py) — then: collection and
# tables of the Kabyle panels, recognition of the parent-language and French panels, the paired tables
# (paired_weights.py, paired_recognition.py). It writes ema.DONE only if every expected pair exists and every step
# returned 0; otherwise ema.FAILED with the reasons (the tables that exist are kept). A previous marker of either
# kind is moved aside at the start. It decides nothing and queues nothing.
# usage: readout_ema.sh [LIMIT_S=36000]
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); S=$(cd "$HERE/../../standalone" && pwd); . "$S/env.sh" || exit 2
X=$UPB_RUNTIME/exp/nc1; R=$HOME/fable-upb-staging/regression/upb_native_r9/runs; L=$X/logs; O=$X/tables; T=$(date -u +%Y%m%dT%H%M%SZ); LIMIT=${1:-36000}
[[ "$LIMIT" =~ ^[0-9]+$ ]] || { echo "LIMIT_S must be a number of seconds" >&2; exit 2; }
SPEC=$UPB_REPO/reviews/20261213_ema/specs; NOTES=$L/ema_notes_$T.txt
mkdir -p "$L" "$O"; export PYTHONPATH="$UPB_RUNTIME/stit/current/src${PYTHONPATH:+:$PYTHONPATH}"
for m in ema.DONE ema.FAILED; do [[ -e "$L/$m" ]] && mv "$L/$m" "$L/$m.before_$T"; done
: > "$NOTES"
Q() { python3 "$UPB_REPO/experiments/r9/qstat.py" "$UPB_RUNTIME/queues/standalone.json"; }
P() { timeout 90 ssh -n -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 "$UPB_PEER_SSH" "python3 ~/upb/experiments/r9/qstat.py ~/upb-runtime/queues/standalone.json" 2>/dev/null; }
note() { echo "$(date -u +%FT%TZ) $*" >> "$NOTES"; }
fail() { { echo "$(date -u +%FT%TZ) $*"; cat "$NOTES"; } >> "$L/ema.FAILED"; exit 1; }
final() { local out; out=$("$1") || return 2; printf '%s\n' "$out" | python3 "$HERE/queue_final.py" "$2"; }      # 0 final, 1 open, 2 not trustworthy
t0=$SECONDS
while :; do
  final Q "$SPEC/spec_w1_ema.json"; a=$?; final P "$SPEC/spec_w2_ema.json"; b=$?
  (( a == 0 && b == 0 )) && break
  (( SECONDS - t0 > LIMIT )) && fail "gave up after $LIMIT s: the diagnostic's entries are not final (this worker: $a, peer: $b; 1 = open, 2 = listing empty, unreadable or without the entries)"
  sleep 300
done
{ Q | python3 "$HERE/queue_final.py" "$SPEC/spec_w1_ema.json" --print-not-passed; P | python3 "$HERE/queue_final.py" "$SPEC/spec_w2_ema.json" --print-not-passed; } > "$L/ema_not_passed_$T.txt" 2>&1
[[ -s "$L/ema_not_passed_$T.txt" ]] && note "entries that did not pass (ema_not_passed_$T.txt): $(tr '\n' ';' < "$L/ema_not_passed_$T.txt")"

raw_of() { if [[ "$1" == G1 ]]; then echo G1-RAW; else echo "$1"; fi; }
ARMS=(G1 K0Lb K0 K0L K0b AB6n K0s B6d)
declare -A EXPECT=([zx]="G1 K0Lb K0 K0L K0b AB6n K0s B6d" [sx]="G1 K0Lb K0 K0L K0b AB6n K0s" [hx]="G1 K0Lb K0 K0L K0b AB6n K0s B6d" [qx]="G1 K0Lb K0 K0L K0b AB6n B6d")
declare -A CONTRAST=([zx]='zˤ|z' [sx]='sˤ|s' [hx]='ħ|h|ħ,q|k|q' [qx]='q|k|q')
ALL=(); for a in "${ARMS[@]}"; do ALL+=("$(raw_of "$a")" "$a-EMA"); done
bash "$HERE/collect.sh" ema "${ALL[@]}" > "$L/collect_ema_$T.log" 2>&1 || note "collect.sh returned $? (collect_ema_$T.log)"
for pn in zx sx hx qx; do
  args=()
  for a in ${EXPECT[$pn]}; do r=$(raw_of "$a")
    if [[ -s "$X/$r/id_$pn.jsonl" && -s "$X/$a-EMA/id_$pn.jsonl" ]]; then args+=("$a=$X/$r/id_$pn.jsonl:$X/$a-EMA/id_$pn.jsonl"); else note "panel $pn: no pair for $a (raw or EMA token file missing)"; fi
  done
  if (( ${#args[@]} )); then python3 "$HERE/paired_weights.py" "$O/ema_paired_${pn}_$T.json" "${CONTRAST[$pn]}" "${args[@]}" > "$O/ema_paired_${pn}_$T.txt" 2>&1 || note "paired_weights on $pn returned $? (4 = a pair without paired tokens; see ema_paired_${pn}_$T.txt)"; fi
done

# parent-language panels: recognition of both sides (G1-RAW is new; most raw arms exist), then paired
PVA=(G1 K0Lb K0 K0L K0b AB6n K0s FR3); PV=()
for a in "${PVA[@]}"; do PV+=("$(raw_of "$a")" "$a-EMA"); done
bash "$HERE/preserve_score.sh" "parent=$R/R10-W2T-PE/eval/preserve" "${PV[@]}" > "$L/preserve_ema_$T.log" 2>&1 || note "preserve_score.sh returned $? (preserve_ema_$T.log)"
pv=()
for a in "${PVA[@]}"; do r=$(raw_of "$a"); e="$X/$a-EMA/preserve/recognition.json"; w="$X/$r/preserve/recognition.json"
  if [[ -s "$e" && -s "$w" ]]; then pv+=("$a:EMA-raw=$e:$w"); else note "parent languages: no pair for $a"; fi
  [[ "$a" != G1 && -s "$w" && -s "$X/G1-RAW/preserve/recognition.json" ]] && pv+=("$a:raw-anchor_raw=$w:$X/G1-RAW/preserve/recognition.json")
  [[ "$a" != G1 && -s "$e" && -s "$X/G1-EMA/preserve/recognition.json" ]] && pv+=("$a:EMA-anchor_EMA=$e:$X/G1-EMA/preserve/recognition.json")
done
if (( ${#pv[@]} )); then python3 "$HERE/paired_recognition.py" "$O/ema_paired_pv_$T.json" "${pv[@]}" > "$O/ema_paired_pv_$T.txt" 2>&1 || note "paired_recognition on the parent-language panels returned $?"; fi

# French
F() { echo "${1}_fr${2}@$X/$1/gen_fr$2"; }
G() { echo "$X/$1/${1}_fr${2}_preserve/recognition.json"; }
bash "$HERE/preserve_score.sh" "$(F FR3-EMA 1000)" "$(F FR3-EMA 0500)" "$(F FS0-EMA 1000)" > "$L/fr_ema_$T.log" 2>&1 || note "preserve_score.sh on the French panels returned $? (fr_ema_$T.log)"
fr=()
for as in FR3:1000 FR3:0500 FS0:1000; do a=${as%%:*}; st=${as#*:}
  if [[ -s "$(G "$a-EMA" "$st")" && -s "$(G "$a" "$st")" ]]; then fr+=("$a@$st:EMA-raw=$(G "$a-EMA" "$st"):$(G "$a" "$st")"); else note "French: no pair for $a at $st"; fi
done
if [[ -s "$(G FR3-EMA 1000)" && -s "$(G FR3-EMA 0500)" ]]; then fr+=("FR3-EMA:1000-500=$(G FR3-EMA 1000):$(G FR3-EMA 0500)"); else note "French: FR3-EMA 1,000 against 500 not possible"; fi
if [[ -s "$(G FR3-EMA 1000)" && -s "$(G FS0-EMA 1000)" ]]; then fr+=("EMA@1000:FR3-FS0=$(G FR3-EMA 1000):$(G FS0-EMA 1000)"); else note "French: FR3-EMA against FS0-EMA not possible"; fi
if (( ${#fr[@]} )); then python3 "$HERE/paired_recognition.py" "$O/ema_paired_fr_$T.json" "${fr[@]}" > "$O/ema_paired_fr_$T.txt" 2>&1 || note "paired_recognition on the French panels returned $?"; fi

if [[ -s "$NOTES" ]]; then fail "incomplete or with errors; the tables that exist are $O/ema_*_$T.*; reasons:"
else echo "$(date -u +%FT%TZ) complete: every expected pair read, every step returned 0; tables $O/ema_*_$T.*" > "$L/ema.DONE"; fi
