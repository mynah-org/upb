#!/usr/bin/env bash
# CPU analysis of cycle NC1 arms on machine 1 (scoring exists already for arms read there; arms generated on machine 2
# are scored here first). For each ARM and panel: probe scoring if missing, recogniser decode at the probed tokens,
# then the joint tables (greedy decode and calibrated rules) against the existing references.
# usage: analyze.sh OUT_TAG ARM [ARM...]        (run inside tmux; CPU only)
set -uo pipefail
TAG=${1:?}; shift
S=$(cd "$(dirname "$0")/../../standalone" && pwd); . "$S/env.sh" || exit 2
X="$UPB_RUNTIME/exp/nc1"; N="$UPB_REPO/experiments/r9/next"; I="$HOME/fable-upb-staging/gap_cycle_20261211/runs/IDENTITY"; O="$X/tables"; mkdir -p "$O"
# scoring and decoding of one generation; up to UPB_ANALYZE_JOBS (default 3) run side by side (each uses 6 threads:
# one at a time left most of the machine idle and made a 12-generation analysis take over an hour)
FAILS=$(mktemp)      # one line per failed step: the analysis is COMPLETE only when it stays empty
one() { local ARM=$1 PN=$2 G="$X/$1/gen_$2" first W
  [[ -s "$G/results.json" ]] || return 0
  [[ -s "${G}_tokens.jsonl" ]] || bash "$S/run_score.sh" "$G" "$ARM" 2 || { echo "scoring failed: $ARM $PN" | tee -a "$FAILS"; return 0; }
  first=$(find "$G" \( -name '*.wav' -o -name '*.flac' \) -print -quit)
  [[ -n "$first" ]] || { echo "no audio under $G: $ARM $PN not decoded" | tee -a "$FAILS"; return 0; }
  W=$(dirname "$first")
  [[ -s "$X/$ARM/id_$PN.jsonl" ]] || "$HOME/fable-upb-staging/cpu.sh" "$N/identity_extract.py" "${G}_tokens.jsonl" "$W" "$X/$ARM/id_$PN.jsonl" --condition generated --model "$ARM" > "$X/$ARM/id_$PN.log" 2>&1 || echo "decode failed: $ARM $PN" | tee -a "$FAILS"
}
table() { "$@" || echo "table failed: ${*:1:3}" | tee -a "$FAILS"; }
for ARM in "$@"; do for PN in zx sx hx qx; do
  while (( $(jobs -rp | wc -l) >= ${UPB_ANALYZE_JOBS:-3} )); do wait -n; done
  one "$ARM" "$PN" &
done; done
wait
T=$(date -u +%Y%m%dT%H%M%SZ)
sys() { local pn=$1 out=""; shift; for ARM in "$@"; do [[ -s "$X/$ARM/id_$pn.jsonl" ]] && out="$out $ARM=$X/$ARM/id_$pn.jsonl"; done; echo "$out"; }
echo "== zˤ panel: greedy joint"; table python3 "$N/joint_table.py" "$O/${TAG}_zx_$T.json" 'zˤ|z,ħ|h|ħ,ðˤ|ð,tˤ|t' real=$I/real.jsonl parent=$I/gen_HYBRID-PE.jsonl seen-s1=$I/gen_HYBRID-A4K.jsonl $(sys zx "$@")
echo "== zˤ panel: calibrated z, one against the rest"; table python3 "$N/identity_calib.py" apply "$O/${TAG}_zx_cal_$T.json" "$X/calib2/z_rest.json" zˤ,z real=$I/real.jsonl parent=$I/gen_HYBRID-PE.jsonl seen-s1=$I/gen_HYBRID-A4K.jsonl $(sys zx "$@") --one-vs-rest
echo "== sˤ panel: greedy joint"; table python3 "$N/joint_table.py" "$O/${TAG}_sx_$T.json" 'sˤ|s,ħ|h|ħ' real=$I/sx_real.jsonl parent=$I/sx_HYBRID-PE.jsonl seen-s1=$I/sx_HYBRID-A4K.jsonl $(sys sx "$@")
if [[ ! -s "$X/panels/hx_files.txt" ]]; then      # written to a temporary file first: a failed run must not leave an empty list behind
  python3 -c "
import json,sys
for x in open(sys.argv[1], encoding='utf-8'):
    if x.strip(): print(json.loads(x)['filename'])" "$X/panels/kab_hx.jsonl" > "$X/panels/.hx_files.$$" && [[ -s "$X/panels/.hx_files.$$" ]] && mv "$X/panels/.hx_files.$$" "$X/panels/hx_files.txt" \
    || echo "the ħ sub-panel's file list could not be made" | tee -a "$FAILS"
fi
echo "== ħ sub-panel: greedy joint (references restricted to the sub-panel's files)"; table python3 "$N/joint_table.py" "$O/${TAG}_hx_$T.json" 'ħ|h|ħ,q|k|q,zˤ|z,ðˤ|ð' real=$I/qx_real.jsonl parent=$I/qx_HYBRID-PE.jsonl seen-s1=$I/qx_HYBRID-A4K.jsonl $(sys hx "$@") --only-files "$X/panels/hx_files.txt"
echo "== ħ sub-panel: calibrated q, one against the rest"; table python3 "$N/identity_calib.py" apply "$O/${TAG}_hx_qk_$T.json" "$X/calib2/q_rest.json" q,k real=$I/qx_real.jsonl parent=$I/qx_HYBRID-PE.jsonl seen-s1=$I/qx_HYBRID-A4K.jsonl $(sys hx "$@") --one-vs-rest --only-files "$X/panels/hx_files.txt"
if [[ -n "$(sys qx "$@")" ]]; then      # the FULL q panel, for the arms that have it (plain k: 73 tokens; plain h: 31)
  echo "== q panel (full): greedy joint"; table python3 "$N/joint_table.py" "$O/${TAG}_qx_$T.json" 'q|k|q,ħ|h|ħ' real=$I/qx_real.jsonl parent=$I/qx_HYBRID-PE.jsonl seen-s1=$I/qx_HYBRID-A4K.jsonl $(sys qx "$@")
  echo "== q panel (full): calibrated q, one against the rest"; table python3 "$N/identity_calib.py" apply "$O/${TAG}_qx_qk_$T.json" "$X/calib2/q_rest.json" q,k real=$I/qx_real.jsonl parent=$I/qx_HYBRID-PE.jsonl seen-s1=$I/qx_HYBRID-A4K.jsonl $(sys qx "$@") --one-vs-rest
fi
echo "== frames at the cap / items, per generation"
for ARM in "$@"; do for PN in zx sx hx qx; do R="$X/$ARM/gen_$PN/results.json"; [[ -s "$R" ]] && python3 - "$R" "$ARM" "$PN" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); rec = d.get("records") or []
mf = (d.get("effective_config") or {}).get("max_frames", d.get("max_frames", 240))
cap = [r for r in rec if (r["hit_max_frames"] if r.get("hit_max_frames") is not None else (r.get("capped") or r.get("frames") == mf))]
print(f"{sys.argv[2]:16} {sys.argv[3]}: items {len(rec)} at the cap {len(cap)}  keys {sorted(rec[0].keys())[:14] if rec else None}")
PY
done; done
if [[ -s "$FAILS" ]]; then cp "$FAILS" "$O/${TAG}_INCOMPLETE_$T"; echo "ANALYSIS INCOMPLETE:"; cat "$FAILS"; rm -f "$FAILS"; exit 4; fi
rm -f "$FAILS"; date -u > "$O/${TAG}_DONE_$T"
