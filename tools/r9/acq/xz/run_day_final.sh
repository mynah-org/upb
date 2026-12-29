#!/usr/bin/env bash
# CPU, machine-local (worker 1), needs no session from outside: readout of the day of 2026-12-11. For every encoder and
# seed whose three panel readouts exist (parent, seen arm, held-out arm): direct matched contrasts on the zˤ panel and
# on the sˤ panel; the stop-threshold checks of the hybrid held-out arm; the listening pack and the report's HTML
# rebuilt. Each part is independent: a failure is recorded and the others still run. usage: run_day_final.sh
set -uo pipefail
R9=/home/gabriele/fable-upb-staging/regression/upb_native_r9
S=$R9/summaries/day_20261211; mkdir -p "$S"; OUT=$S/day_final.json
test ! -e "$OUT" || exit 6
declare -A RC
trio() { # KIND NAME PARENT SEEN HELDOUT -> "NAME=dir,dir,dir" when the three readouts are complete
  local k=$1 n=$2 d; shift 2
  for d in "$@"; do grep -q '"status": "COMPLETE"' "$R9/runs/$k/$d/results.json" 2>/dev/null || return 1; done
  echo "$n=$R9/runs/$k/$1,$R9/runs/$k/$2,$R9/runs/$k/$3"
}
Z=(); for t in "HYBRID HYBRID-PE HYBRID-A4K HYBRID-XZ" "HYBRIDs2 HYBRID-PE HYBRID-A4K-S2 HYBRID-XZ-S2" "HYBRIDs3 HYBRID-PE HYBRID-A4K-S3 HYBRID-XZ-S3" \
  "FLAT FLAT-PE FLAT-A4K FLAT-XZ" "FLATs2 FLAT-PE FLAT-A4K-S2 FLAT-XZ-S2" "FLATs3 FLAT-PE FLAT-A4K-S3 FLAT-XZ-S3" \
  "SHUF SHUF-PE SHUF-A4K SHUF-XZ" "SHUFs2 SHUF-PE SHUF-A4K-S2 SHUF-XZ-S2" "SHUFs3 SHUF-PE SHUF-A4K-S3 SHUF-XZ-S3" \
  "ATOM ATOM-PE ATOM-A4K ATOM-XZ" "ATOMana ATOM-PE ATOM-A4K ATOM-XZ-ANALOGY"; do
  a=$(trio XZ2 $t) && Z+=("$a"); done
X=(); for t in "HYBRID HYBRID-PE HYBRID-A4K HYBRID-XS" "FLAT FLAT-PE FLAT-A4K FLAT-XS" "SHUF SHUF-PE SHUF-A4K SHUF-XS"; do a=$(trio SX2 $t) && X+=("$a"); done
STD=$R9/runs/R10-FLAT-A4K/eval/kab/results.json
RC[zx]=0; (( ${#Z[@]} )) && { nice -n 10 python3 "$R9/acq/xz/xz2_contrasts.py" "$R9/panels/acq_xz/kab_zx2.jsonl" "$STD" "$S/zx2_contrasts_all.json" 'zˤ|z' "${Z[@]}" > "$S/zx2_contrasts_all.txt" 2> "$S/zx2_contrasts_all.err" || RC[zx]=$?; }
RC[sx]=0; (( ${#X[@]} )) && { nice -n 10 python3 "$R9/acq/xz/xz2_contrasts.py" "$R9/panels/acq_xz/kab_sx2.jsonl" "$STD" "$S/sx2_contrasts_all.json" 'sˤ|s' "${X[@]}" > "$S/sx2_contrasts_all.txt" 2> "$S/sx2_contrasts_all.err" || RC[sx]=$?; }
RC[eos]=0; E=$R9/runs/R10-HYBRID-XZ
if [[ -s $E/eval_eosthr_m3/results.json ]]; then
  { nice -n 10 python3 "$R9/eos_truncation_check.py" paired "$E/eval" "$E/eval_eosthr_m3" "$S/eos_hybrid_xz_thr_m3_paired.json" > "$S/eos_hybrid_xz_thr_m3_paired.txt" 2>&1 \
    && nice -n 10 python3 "$R9/acq/xz/xz_table.py" --pairs 'q|k,zˤ|z,sˤ|s,ħ|h' --against SERVED --json "$S/eos_hybrid_xz_thr_m3_kab.json" "SERVED=$E/eval" "THR_M3=$E/eval_eosthr_m3" > "$S/eos_hybrid_xz_thr_m3_kab.txt" 2>&1 \
    && nice -n 10 python3 "$R9/eos_cap_anatomy.py" "$S/eos_hybrid_xz_thr_m3_anatomy.json" "SERVED=$E/eval" "THR_M3=$E/eval_eosthr_m3" > "$S/eos_hybrid_xz_thr_m3_anatomy.txt" 2>&1; } || RC[eos]=$?
fi
L=$R9/listening_lab_packs/focus_20261211
RC[lab]=0; ( nice -n 10 python3 "$R9/tools/listening_lab/packs/focus_20261211.py" "$L/def" && nice -n 10 python3 "$R9/tools/listening_lab/lab.py" build "$L/def/spec_focus_20261211.json" "$L/pack" \
  && tar -C "$L" --exclude=pack/store -czf "$L/upb_listening_lab_focus_20261211.tgz.tmp" pack && mv "$L/upb_listening_lab_focus_20261211.tgz.tmp" "$L/upb_listening_lab_focus_20261211.tgz" ) > "$S/lab_rebuild.log" 2>&1 || RC[lab]=$?
RC[report]=0; ( cd "$R9/report_20261211" && [[ -s $S/zx2_contrasts_all.json ]] && python3 build_report.py "$S/zx2_contrasts_all.json" ) > "$S/report_rebuild.log" 2>&1 || RC[report]=$?
python3 - "$OUT" "${#Z[@]}" "${#X[@]}" "${RC[zx]}" "${RC[sx]}" "${RC[eos]}" "${RC[lab]}" "${RC[report]}" "${Z[*]:-}" "${X[*]:-}" <<'PY'
import json, os, sys
out, nz, nx, zx, sx, eos, lab, rep, zs, xs = sys.argv[1:11]
body = {"status": "COMPLETE" if int(nz) and zx == "0" else "FAILED", "generated_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime()),
        "zx_panel_systems": [a.split("=")[0] for a in zs.split()], "sx_panel_systems": [a.split("=")[0] for a in xs.split()],
        "rc": {"zx_contrasts": int(zx), "sx_contrasts": int(sx), "eos_checks": int(eos), "listening_lab": int(lab), "report": int(rep)}}
with open(out + ".tmp", "w") as f:
    json.dump(body, f, indent=1); f.flush(); os.fsync(f.fileno())
os.replace(out + ".tmp", out); print(json.dumps(body))
sys.exit(0 if body["status"] == "COMPLETE" else 4)
PY
