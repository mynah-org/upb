#!/usr/bin/env bash
# CPU, machine-local, needs no session from outside: after the last held-out-panel readouts, (1) the direct matched
# contrasts of every encoder (acq/xz/xz2_contrasts.py), (2) the listening laboratory's focus pack rebuilt with the
# atomic and shuffled columns and packed for copying, (3) the report's HTML rebuilt from the final contrasts.
# Refuses to overwrite its result. usage: run_xz2_final.sh
set -euo pipefail
R9=/home/gabriele/fable-upb-staging/regression/upb_native_r9
S=$R9/summaries/morning_20261211; X=$R9/runs/XZ2; OUT=$S/xz2_final.json
test ! -e "$OUT"
sys() { echo "$1=$X/$2,$X/$3,$X/$4"; }
ARGS=("$(sys HYBRID HYBRID-PE HYBRID-A4K HYBRID-XZ)" "$(sys FLAT FLAT-PE FLAT-A4K FLAT-XZ)" "$(sys SHUF SHUF-PE SHUF-A4K SHUF-XZ)")
[[ -s $X/ATOM-A4K/results.json && -s $X/ATOM-XZ/results.json ]] && ARGS+=("$(sys ATOM ATOM-PE ATOM-A4K ATOM-XZ)")
nice -n 10 python3 "$R9/acq/xz/xz2_contrasts.py" "$R9/panels/acq_xz/kab_zx2.jsonl" "$R9/runs/R10-FLAT-A4K/eval/kab/results.json" "$S/xz2_contrasts_final.json" 'zˤ|z' "${ARGS[@]}" > "$S/xz2_contrasts_final.txt" 2> "$S/xz2_contrasts_final.err"
# the third flat seed is a second flat pair on the same panel (same parent): its own file
nice -n 10 python3 "$R9/acq/xz/xz2_contrasts.py" "$R9/panels/acq_xz/kab_zx2.jsonl" "$R9/runs/R10-FLAT-A4K/eval/kab/results.json" "$S/xz2_contrasts_flat_seed3.json" 'zˤ|z' \
  "$(sys HYBRID HYBRID-PE HYBRID-A4K HYBRID-XZ)" "$(sys FLAT FLAT-PE FLAT-A4K-S3 FLAT-XZ-S3)" > "$S/xz2_contrasts_flat_seed3.txt" 2>&1 || true
L=$R9/listening_lab_packs/focus_20261211
lab=0
( nice -n 10 python3 "$R9/tools/listening_lab/packs/focus_20261211.py" "$L/def" && nice -n 10 python3 "$R9/tools/listening_lab/lab.py" build "$L/def/spec_focus_20261211.json" "$L/pack" \
  && tar -C "$L" --exclude=pack/store -czf "$L/upb_listening_lab_focus_20261211.tgz.tmp" pack && mv "$L/upb_listening_lab_focus_20261211.tgz.tmp" "$L/upb_listening_lab_focus_20261211.tgz" ) > "$S/lab_rebuild.log" 2>&1 || lab=$?
rep=0
( cd "$R9/report_20261211" && python3 build_report.py "$S/xz2_contrasts_final.json" ) > "$S/report_rebuild.log" 2>&1 || rep=$?
python3 - "$OUT" "$lab" "$rep" "${#ARGS[@]}" <<'PY'
import json, os, sys
out, lab, rep, n = sys.argv[1:5]
body = {"status": "COMPLETE", "encoders": int(n), "listening_lab_rc": int(lab), "report_rc": int(rep)}
with open(out + ".tmp", "w") as f:
    json.dump(body, f, indent=1); f.flush(); os.fsync(f.fileno())
os.replace(out + ".tmp", out); print(json.dumps(body))
PY
