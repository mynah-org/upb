#!/usr/bin/env bash
# CPU analysis of cycle NC1 arms on machine 1 (scoring exists already for arms read there; arms generated on machine 2
# are scored here first). For each ARM and panel: probe scoring if missing, recogniser decode at the probed tokens,
# then the joint tables (greedy decode and calibrated rules) against the existing references.
# usage: analyze.sh OUT_TAG ARM [ARM...]        (run inside tmux; CPU only)
set -uo pipefail
TAG=${1:?}; shift
S=$(cd "$(dirname "$0")/../../standalone" && pwd); . "$S/env.sh" || exit 2
X="$UPB_RUNTIME/exp/nc1"; N="$UPB_REPO/experiments/r9/next"; I="$HOME/fable-upb-staging/gap_cycle_20261211/runs/IDENTITY"; O="$X/tables"; mkdir -p "$O"
for ARM in "$@"; do for PN in zx sx hx; do
  G="$X/$ARM/gen_$PN"; [[ -s "$G/results.json" ]] || continue
  [[ -s "${G}_tokens.jsonl" ]] || bash "$S/run_score.sh" "$G" "$ARM" 2 || { echo "scoring failed: $ARM $PN"; continue; }
  W=$(dirname "$(find "$G" -name '*.wav' -o -name '*.flac' | head -1)")
  [[ -s "$X/$ARM/id_$PN.jsonl" ]] || "$HOME/fable-upb-staging/cpu.sh" "$N/identity_extract.py" "${G}_tokens.jsonl" "$W" "$X/$ARM/id_$PN.jsonl" --condition generated --model "$ARM" > "$X/$ARM/id_$PN.log" 2>&1 || echo "decode failed: $ARM $PN"
done; done
T=$(date -u +%Y%m%dT%H%M%SZ)
sys() { local pn=$1 out=""; shift; for ARM in "$@"; do [[ -s "$X/$ARM/id_$pn.jsonl" ]] && out="$out $ARM=$X/$ARM/id_$pn.jsonl"; done; echo "$out"; }
echo "== zˤ panel: greedy joint"; python3 "$N/joint_table.py" "$O/${TAG}_zx_$T.json" 'zˤ|z,ħ|h|ħ,ðˤ|ð,tˤ|t' real=$I/real.jsonl parent=$I/gen_HYBRID-PE.jsonl seen-s1=$I/gen_HYBRID-A4K.jsonl $(sys zx "$@")
echo "== zˤ panel: calibrated z, one against the rest"; python3 "$N/identity_calib.py" apply "$O/${TAG}_zx_cal_$T.json" "$X/calib2/z_rest.json" zˤ,z real=$I/real.jsonl parent=$I/gen_HYBRID-PE.jsonl seen-s1=$I/gen_HYBRID-A4K.jsonl $(sys zx "$@") --one-vs-rest
echo "== sˤ panel: greedy joint"; python3 "$N/joint_table.py" "$O/${TAG}_sx_$T.json" 'sˤ|s,ħ|h|ħ' real=$I/sx_real.jsonl parent=$I/sx_HYBRID-PE.jsonl seen-s1=$I/sx_HYBRID-A4K.jsonl $(sys sx "$@")
ls "$X/panels/hx_files.txt" > /dev/null 2>&1 || python3 -c "
import json,sys
for x in open(sys.argv[1], encoding='utf-8'):
    if x.strip(): print(json.loads(x)['filename'])" "$X/panels/kab_hx.jsonl" > "$X/panels/hx_files.txt"
echo "== ħ sub-panel: greedy joint (references restricted to the sub-panel's files)"; python3 "$N/joint_table.py" "$O/${TAG}_hx_$T.json" 'ħ|h|ħ,q|k|q,zˤ|z,ðˤ|ð' real=$I/qx_real.jsonl parent=$I/qx_HYBRID-PE.jsonl seen-s1=$I/qx_HYBRID-A4K.jsonl $(sys hx "$@") --only-files "$X/panels/hx_files.txt"
echo "== ħ sub-panel: calibrated q, one against the rest"; python3 "$N/identity_calib.py" apply "$O/${TAG}_hx_qk_$T.json" "$X/calib2/q_rest.json" q,k real=$I/qx_real.jsonl parent=$I/qx_HYBRID-PE.jsonl seen-s1=$I/qx_HYBRID-A4K.jsonl $(sys hx "$@") --one-vs-rest --only-files "$X/panels/hx_files.txt"
echo "== frames at the cap / items, per generation"
for ARM in "$@"; do for PN in zx sx hx; do R="$X/$ARM/gen_$PN/results.json"; [[ -s "$R" ]] && python3 - "$R" "$ARM" "$PN" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); rec = d.get("records") or []
cap = [r for r in rec if r.get("hit_max_frames") or r.get("capped") or r.get("frames") == d.get("max_frames", 240)]
print(f"{sys.argv[2]:16} {sys.argv[3]}: items {len(rec)} at the cap {len(cap)}  keys {sorted(rec[0].keys())[:14] if rec else None}")
PY
done; done
date -u > "$O/${TAG}_DONE_$T"
