#!/usr/bin/env bash
# Readout of one checkpoint for donor admission: in-donor Kabyle probes, host-language reuse under host and Kabyle
# voices, preservation of the parent languages. usage: run_acq_eval.sh OUT CHECKPOINT LABEL [PER_LANG_KAB] [extra evaluator options]
set -euo pipefail
OUT=${1:?}; CKPT=${2:?}; LABEL=${3:?}; NKAB=${4:-200}; shift $(( $# < 4 ? $# : 4 ))
STAGE=/home/gabriele/fable-upb-staging
R9=$STAGE/regression/upb_native_r9; V2=$R9/v2; ACQ=$R9/acq; PAN=$R9/panels/acq
REMOTE=/home/gabriele/upb-remote-evacuation-20261129
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
export HF_HOME=/home/gabriele/mynah-s2s/hf-v3
CFG=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('cfg', 2.0))" "$R9/runs/W1_SELECTION.json" 2>/dev/null || echo 2.0)
COND="upb_true_cfg$(python3 -c "print(f'{float($CFG):g}')")"
test -s "$CKPT"; test -s "$PAN/kab_eval.jsonl"; mkdir -p "$OUT"
gen() { # NAME MANIFEST options...
  local name=$1 man=$2; shift 2
  "$PY" "$V2/eval_upb_native.py" --checkpoint "$CKPT" --model-dir "$STAGE/regression/upb_native/english24l" \
    --pocket-root "$REMOTE/upb-pocket-tts" --phoneme-root "$REMOTE/upb-remote" --manifest "$man" --out "$OUT/$name" \
    --seed 11 --cfg "$CFG" --lang-mode true --unknown-language null --min-seconds 0 --max-seconds 30 "$@"
}
# Stage timing (profile 2026-12-09: on the smoke the wall time was generation at the frame cap under a shared
# GPU, not scoring). The CPU scorers are unchanged programs with unchanged inputs; each starts as soon as its
# generation exists and runs beside the next GPU stage instead of after all of them.
T0=$(date +%s); stamp() { echo "$1 $(( $(date +%s) - T0 ))" >> "$OUT/stage_seconds.txt"; }
gen kab "$PAN/kab_eval.jsonl" --languages kab --per-language "$NKAB" "$@"; stamp gen_kab
python3 "$ACQ/acq_convert.py" kab "$OUT/kab/results.json" "$OUT/kab/probe_input.json" "$LABEL" "$COND"
( timeout 5400 "$STAGE/cpu.sh" "$STAGE/regression/kab_acq/kab_probe_score.py" "$OUT/kab/probe_input.json" "$OUT/kab_probe.json" \
  --manifest "$STAGE/run/kab1b/kab_train.jsonl" --manifest "$STAGE/run/kab1b/kab_eval.jsonl" --tokens-out "$OUT/kab_tokens.jsonl" > "$OUT/kab_probe.log" 2>&1; echo $? > "$OUT/rc1" ) &
gen host "$PAN/host_hostvoice.jsonl" "$@"; stamp gen_host
python3 "$ACQ/acq_convert.py" h1 "$OUT/host/results.json" "$OUT/host/h1_input.json" "$LABEL" "$COND" host
( timeout 5400 "$STAGE/cpu.sh" "$STAGE/regression/reuse_h1/h1_score.py" "$STAGE/regression/reuse_h1kv/items_x.json" "$OUT/host/h1_input.json" "$OUT/h1_host_scores.json" > "$OUT/h1_host.log" 2>&1; echo $? > "$OUT/rc2" ) &
gen kabvoice "$PAN/host_kabvoice.jsonl" "$@"; stamp gen_kabvoice
python3 "$ACQ/acq_convert.py" h1 "$OUT/kabvoice/results.json" "$OUT/kabvoice/h1_input.json" "$LABEL" "$COND" hosttag_kabvoice
( timeout 5400 "$STAGE/cpu.sh" "$STAGE/regression/reuse_h1/h1_score.py" "$STAGE/regression/reuse_h1kv/items_x.json" "$OUT/kabvoice/h1_input.json" "$OUT/h1_kabvoice_scores.json" > "$OUT/h1_kabvoice.log" 2>&1; echo $? > "$OUT/rc3" ) &
# preservation of the parent languages (recognition, calibrated languages only), beside the CPU scorers
bash "$V2/run_eval.sh" "$OUT/preserve" "$CKPT" "$R9/panels/panel_test8.jsonl" --per-language 12 --seed 11 --seed 29 \
  --cfg "$CFG" --unknown-language null "$@"; stamp preserve
wait; stamp scorers_done
rc1=$(cat "$OUT/rc1"); rc2=$(cat "$OUT/rc2"); rc3=$(cat "$OUT/rc3")
if [[ $rc2 -eq 0 && $rc3 -eq 0 ]]; then
  python3 "$ACQ/acq_readout.py" "$PAN/pairs.json" "$STAGE/regression/reuse_h1/realcal.json" "$OUT/host_readout.json" "$LABEL" \
    host="$OUT/h1_host_scores.json" hosttag_kabvoice="$OUT/h1_kabvoice_scores.json" > "$OUT/host_readout.txt"
fi
python3 - "$OUT" "$LABEL" "$rc1" "$rc2" "$rc3" <<'PY'
import json, os, sys
out, label, rc1, rc2, rc3 = sys.argv[1:6]
ok = rc1 == rc2 == rc3 == "0" and os.path.exists(f"{out}/host_readout.json") and os.path.exists(f"{out}/preserve/recognition.json")
json.dump({"status": "COMPLETE" if ok else "SCORING_FAILED", "label": label, "scorer_rc": {"kab_probe": rc1, "h1_host": rc2, "h1_kabvoice": rc3},
           "kab_probe": f"{out}/kab_probe.json", "host_readout": f"{out}/host_readout.json",
           "preserve": f"{out}/preserve/recognition.json"}, open(f"{out}/results.json", "w"), indent=1)
print(open(f"{out}/results.json").read())
sys.exit(0 if ok else 4)
PY
