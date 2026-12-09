#!/usr/bin/env bash
# Listening pack of the recovered historical checkpoints of one arm on this worker: real reference, prompt, the
# unmodified English parent on orthographic text (English rows), the released Mixed23 backbone on the same IPA,
# prompts and seed, and every recovered checkpoint at cfg 2 (plus 2K at cfg 1 and with the null language).
# usage: run_recovery_pack.sh OUT_DIR LANE ARM(B|C)
set -euo pipefail
OUT=${1:?}; LANE=${2:?}; ARM=${3:?}
STAGE=/home/gabriele/fable-upb-staging; R9=$STAGE/regression/upb_native_r9
RUNS=/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/$LANE/runs
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
export HF_HOME=/home/gabriele/mynah-s2s/hf-v3
g() { ls -d "$RUNS"/R9-RECOVER-"$ARM"-"$1"-2* 2>/dev/null | tail -1; }
REF=$(g ORIG-2K); test -s "$REF/gen/results.json"
mkdir -p "$OUT"
"$PY" "$R9/listening/gen_baseline.py" /home/gabriele/upb-remote-evacuation-20261129/upb-remote/hf_v3 "$REF/gen" "$R9/panels/listen14.json" "$OUT/mixed23" 11 2.0
SYS=("parent_en_text=$REF/gen:parent_text_cfg2" "Mixed23=$OUT/mixed23:mixed23_cfg2")
for k in ORIG-1K ORIG-2K ORIG-4K ORIG-6K ORIG-8K LRFORK-CUM4K LRFORK-CUM6K; do
  d=$(g "$k"); [[ -n "$d" && -s "$d/gen/results.json" ]] && SYS+=("$ARM-$k=$d/gen:upb_true_cfg2")
done
SYS+=("$ARM-ORIG-2K-cfg1=$REF/gen:upb_true_cfg1" "$ARM-ORIG-2K-nulllang=$REF/gen:upb_null_cfg2")
python3 "$R9/listening/build_pack.py" "$R9/panels/listen14.json" "$OUT/pack" "UPB-native recovery, arm $ARM (valid full-checkpoint inference, 2026-12-09)" "${SYS[@]}" | tee "$OUT/pack_build.json"
printf '{"status":"COMPLETE","pack":"%s/pack"}\n' "$OUT" > "$OUT/results.json"
