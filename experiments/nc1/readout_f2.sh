#!/usr/bin/env bash
# Worker 1, CPU, inside tmux: readout of block F2 (the French curve; docs/SUPERVISED_TRACK.md section 17). The generic
# chain (readout_arms.sh) does not read French panels; this one follows the French part of readout_ema.sh.
# It waits (bounded) until the block's entries are final on both workers (FX3 here as SA-f2r1-*, FX3b on the peer as
# SA-f2w2-*), fetches the peer's French generations (verified copy: fetch.sh), runs the campaign's recognition on
# every French and parent-language panel (preserve_score.sh, unchanged), then the paired tables the block's rules
# read (paired_recognition.py: sentences are the units). It decides nothing: the five-row table of section 17 is
# applied by a person from these files, after the execution audit says the entries are VERIFIED.
# Ends with f2.DONE only if every expected recognition exists and every step returned 0, else f2.FAILED with reasons.
# usage: readout_f2.sh LIMIT_S        (run from an export of the committed tree with the worker's config/local.env)
set -uo pipefail
LIMIT=${1:?limit in seconds}; [[ "$LIMIT" =~ ^[0-9]+$ ]] || { echo "LIMIT_S must be a number" >&2; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd); S=$(cd "$HERE/../../standalone" && pwd); . "$S/env.sh" || exit 2
X=$UPB_RUNTIME/exp/nc1; L=$X/logs; O=$X/tables; T=$(date -u +%Y%m%dT%H%M%SZ); NOTES=$L/f2_notes_$T.txt
mkdir -p "$L" "$O"; for m in f2.DONE f2.FAILED; do [[ -e "$L/$m" ]] && mv "$L/$m" "$L/$m.before_$T"; done
: > "$NOTES"; . "$HERE/fetch.sh"
note() { echo "$(date -u +%FT%TZ) $*" >> "$NOTES"; }
fail() { { echo "$(date -u +%FT%TZ) $*"; cat "$NOTES"; } >> "$L/f2.FAILED"; exit 1; }
Q() { python3 "$UPB_REPO/experiments/r9/qstat.py" "$UPB_RUNTIME/queues/standalone.json"; }
P() { timeout 90 ssh -n -o BatchMode=yes -o ConnectTimeout=15 "$UPB_PEER_SSH" "python3 ~/upb/experiments/r9/qstat.py ~/upb-runtime/queues/standalone.json" 2>/dev/null; }
# final PREFIX N: 0 = exactly N entries with that id prefix and all final; 1 = some open; 2 = listing empty or the count is not N
final() { python3 -c '
import sys
pre, n = sys.argv[1], int(sys.argv[2]); st = [l.split()[0] for l in sys.stdin if len(l.split()) >= 2 and l.split()[1].startswith(pre)]
done = {"PASS", "FAIL", "FAILED", "SKIPPED", "INCONCLUSIVE"}
sys.exit(2 if len(st) != n else 0 if all(s in done for s in st) else 1)' "$1" "$2"; }
t0=$SECONDS
while :; do
  Q | final SA-f2r1-FX3 20; a2=$?; P | final SA-f2w2-FX3b 10; b=$?; a=$a2
  (( a2 == 0 && b == 0 )) && break
  (( SECONDS - t0 > LIMIT )) && fail "gave up after $LIMIT s: entries not final (this worker: $a2, peer: $b; 1 = open, 2 = listing empty or not the expected number of entries)"
  sleep 300
done
# not passed = anything but PASS, except the second seed's entries on this worker, which were moved to the peer (SKIPPED)
QL=$(Q) || note "the local queue listing failed"; PL=$(P) || note "the peer's queue listing failed"
{ printf '%s\n' "$QL" | awk '$2 ~ /^SA-f2r1-FX3/ && $1 != "PASS" && !($1 == "SKIPPED" && $2 ~ /^SA-f2r1-FX3b/)'; printf '%s\n' "$PL" | awk '$2 ~ /^SA-f2w2-FX3b/ && $1 != "PASS"'; } > "$L/f2_not_passed_$T.txt" 2>&1
[[ -s "$L/f2_not_passed_$T.txt" ]] && note "entries that did not pass: $(cut -c1-60 "$L/f2_not_passed_$T.txt" | tr '\n' ';')"
# the second seed's generations are on the peer
for st in 0500 1000 2000 4000; do upb_fetch FX3b "gen_fr$st" || note "fetch of FX3b gen_fr$st returned $?"; done
for st in 2000 4000; do upb_fetch FX3b-EMA "gen_fr$st" || note "fetch of FX3b-EMA gen_fr$st returned $?"; done
F() { echo "${1}_fr${2}@$X/$1/gen_fr$2"; }                      # preserve_score.sh's NAME@GEN_DIR form
G() { echo "$X/$1/${1}_fr${2}_preserve/recognition.json"; }
FRA=(); for a in FX3 FX3b; do for st in 0500 1000 2000 4000; do FRA+=("$(F "$a" "$st")"); done; for st in 2000 4000; do FRA+=("$(F "$a-EMA" "$st")"); done; done
bash "$HERE/preserve_score.sh" "${FRA[@]}" > "$L/f2_fr_$T.log" 2>&1 || note "preserve_score.sh on the French panels returned $? (f2_fr_$T.log)"
bash "$HERE/preserve_score.sh" "parent=$HOME/fable-upb-staging/regression/upb_native_r9/runs/R10-W2T-PE/eval/preserve" FX32k FX34k FX34k-EMA FX3b2k FX3b4k FX3b4k-EMA > "$L/f2_pv_$T.log" 2>&1 || note "preserve_score.sh on the parent-language panels returned $? (f2_pv_$T.log)"
PR() { PYTHONPATH="$UPB_RUNTIME/stit/current/src" "$UPB_PY" "$HERE/paired_recognition.py" "$@"; }
fr=()
for a in FX3 FX3b; do
  for pair in 4000:2000 4000:1000 4000:0500 2000:1000 2000:0500 1000:0500; do c=${pair%%:*}; b=${pair#*:}
    if [[ -s "$(G "$a" "$c")" && -s "$(G "$a" "$b")" ]]; then fr+=("$a:$c-$b=$(G "$a" "$c"):$(G "$a" "$b")"); else note "French: no pair $a $c against $b"; fi
  done
  for st in 2000 4000; do if [[ -s "$(G "$a-EMA" "$st")" && -s "$(G "$a" "$st")" ]]; then fr+=("$a@$st:EMA-raw=$(G "$a-EMA" "$st"):$(G "$a" "$st")"); else note "French: no EMA / raw pair for $a at $st"; fi; done
done
for st in 0500 1000; do      # rule 1 (descriptive): the same seed and recipe as the earlier 3-hour arm, inside a longer run
  if [[ -s "$(G FX3 "$st")" && -s "$(G FR3 "$st")" ]]; then fr+=("FX3-FR3@$st=$(G FX3 "$st"):$(G FR3 "$st")"); else note "French: FX3 against FR3 at $st not possible"; fi
done
if (( ${#fr[@]} )); then PR "$O/f2_paired_fr_$T.json" "${fr[@]}" > "$O/f2_paired_fr_$T.txt" 2>&1 || note "paired_recognition on the French panels returned $?"; fi
pv=()
for a in FX32k FX34k FX34k-EMA FX3b2k FX3b4k FX3b4k-EMA; do r="$X/$a/preserve/recognition.json"
  if [[ -s "$r" && -s "$X/G1-EMA/preserve/recognition.json" ]]; then pv+=("$a-anchor_EMA=$r:$X/G1-EMA/preserve/recognition.json"); else note "parent languages: no recognition for $a (or for the anchor's EMA panel)"; fi
done
if (( ${#pv[@]} )); then PR "$O/f2_paired_pv_$T.json" "${pv[@]}" > "$O/f2_paired_pv_$T.txt" 2>&1 || note "paired_recognition on the parent-language panels returned $?"; fi
if [[ -s "$NOTES" ]]; then fail "incomplete or with errors; the tables that exist are $O/f2_*_$T.*; reasons:"
else echo "$(date -u +%FT%TZ) complete: every expected recognition and pair read; tables $O/f2_*_$T.*; French levels and caps: $L/f2_fr_$T.log; parents: $L/f2_pv_$T.log" > "$L/f2.DONE"; fi
