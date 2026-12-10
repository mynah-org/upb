#!/usr/bin/env bash
# Content check of the reuse-decomposition cells of one model with the independent recogniser (ZIPA, CPU only).
# Builds the input the standard scorer expects from each generated cell and runs v2/independent_per.py unchanged.
# Cells already scored are skipped. No ZIPA calibration cell exists for Kabyle: K cells are relative only.
# usage: run_reuse_content.sh MODEL_DIR   (run through cpu.sh / nice; never on the GPU)
set -euo pipefail
M=${1:?}
R9=/home/gabriele/fable-upb-staging/regression/upb_native_r9
export STIT_SRC=${STIT_SRC:-/home/gabriele/stit-backends/stit_src_8a8dc12}
for cell in K_KV K_HV K_KV_Lhost K_HV_Lhost H_HV H_KV H_HV_Lkab H_KV_Lkab; do
  [[ -s "$M/$cell/results.json" ]] || continue
  [[ -s "$M/content/$cell/results.json" ]] && continue
  mkdir -p "$M/content/$cell/input"
  python3 - "$M/$cell" "$M/content/$cell/input/recognition_input.json" "$R9/panels/acq_reuse/design.json" <<'PY'
import json, sys
cell, out, design = sys.argv[1:4]
true = json.load(open(design))["true_language"]
true = {**true["K"], **true["H"]}
recs = json.load(open(cell + "/results.json"))["records"]
for r in recs:
    r["file"] = f"{cell}/{r['wav_file']}"
    r["language"] = true.get(r["filename"], r["language"])
json.dump({"records": recs}, open(out, "w"), ensure_ascii=False)
PY
  nice -n 10 python3 "$R9/v2/independent_per.py" "$M/content/$cell/input" "$M/content/$cell" > "$M/content/$cell.log" 2>&1
done
echo done
