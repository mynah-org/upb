#!/bin/bash
# CUM3: cumulative acquisition Tamil -> Kabyle, unlocked ONLY by the extended-set selectors (PX-sel-ta AND PX-sel-kab = PASS).
# COPY of regression/cumulative2/cum2_jobs.sh (untouched); differences:
#   - prep reads regression/power_x/selection_{ta,kab}.json (written by PX-sel-*), requires status PASS in both and that
#     they point at the current PX gate / evaluation runs; Tamil backbone = B11 lora4000 merged into run/cum_tk3/models/
#     (a refitted EOS head is NEVER a training parent);
#   - plans run/cum_tk3 (mk_cum3.py: training roles identical to CUM2, evaluation = pre-declared subset of the extended sets);
#   - Kabyle recipe = the selected one, same data (run/kab1c): K2 -> train_r1.py; KC -> regression/kab_contrast/train_r1_twin.py
#     --twin-pair h:ħ --twin-languages kab --w-twin 5e-4 --twin-margin 6.0 (the KC recipe exactly);
#   - if the selected Tamil checkpoint carries a refitted EOS head (lora4000eh), every arm gets the SAME refit procedure on its
#     own trajectories before its evaluation: stage eosdump (GPU; copy eos_dump_cum3.py, model dir = the arm's base) ->
#     eosfit (CPU; eos_fit_copy.py unchanged + make_delta_cum3.py: arm delta + head delta). Otherwise both stages are no-ops;
#   - readout: combine3 (base / ta_orig / kab_orig from PX-ta-eval / PX-kab-eval) -> preservation -> STIT -> probes -> FULL
#     GATE (frozen rule) with --prior ta:ta_orig --prior kab:kab_orig -> costs3 + summary; status = gate verdict.
#   cum3_jobs.sh prep RUN_DIR | train RUN_DIR ARM | eosdump RUN_DIR ARM TRAINID | eosfit RUN_DIR ARM TRAINID DUMPID
#   cum3_jobs.sh eval RUN_DIR ARM TRAINID FITID | readout RUN_DIR ARM EVALID | costs RUN_DIR
# Every stage: preflight failure -> results.json {"status": "PREFLIGHT_FAILED"} and exit 0.
source /home/gabriele/fable-upb-staging/jobs/common.sh
RUNS=/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx2/runs   # pinned: worker B lane only
S=/home/gabriele/fable-upb-staging; C=$S/run/cum_tk3; W=$S/regression/cumulative3; PXD=$S/regression/power_x; STAGE=$1; RD=$2
pf() { python3 -c "import json,sys;json.dump({'status':'PREFLIGHT_FAILED','stage':sys.argv[1],'limitations':['leakage_evaluator_uncalibrated','contrast_original_languages_not_measured']},open(sys.argv[2],'w'))" "$1" "$RD/results.json"; echo "PREFLIGHT_FAILED: $1"; exit 0; }
sel() { python3 -c "import json,sys;print(json.load(open('$C/selection.json'))[sys.argv[1]])" $1; }
export UPB_TRIM_SILENCE=0.10,0.15
(cd $S && sha256sum -c --quiet $W/CUM3_FROZEN_sha256.txt) > $RD/sha_check.log 2>&1 || pf "run/cum_tk3 plans or CUM3 scripts changed since the CPU dry runs"

if [ "$STAGE" = prep ]; then
  [ -e $C/selection.json ] && pf "run/cum_tk3/selection.json already exists (prep runs once)"
  python3 - "$PXD" "$RUNS" "$RD" <<'PY' || pf "selections not PASS / stale"
import json, glob, sys
pxd, runs, rd = sys.argv[1:]
latest = lambda i: (sorted(glob.glob(f"{runs}/{i}-2*")) or [None])[-1]
t, k = json.load(open(f"{pxd}/selection_ta.json")), json.load(open(f"{pxd}/selection_kab.json"))
assert t["status"] == "PASS" and k["status"] == "PASS", (t["status"], k["status"])
assert t["gate_run"] == latest("PX-ta-fullgate") and k["gate_run"] == latest("PX-kab-fullgate"), "selection not from the current gates"
for i in ("PX-sel-ta", "PX-sel-kab"):
    assert json.load(open(latest(i) + "/results.json"))["status"] == "PASS", i
assert t["selected"] in ("lora4000", "lora4000eh") and k["selected"] in ("t4000", "k2c4000")
PY
  D=$(latest B11-ta3-lora4000)/train/delta_004000.safetensors; OUT=$C/models/ta_lora4000_B11
  [ -f "$D" ] || pf "B11 delta missing"
  if [ ! -d "$OUT" ]; then timeout 1800 $S/cpu.sh $S/regression/cumulative/merge_delta.py $M $D $OUT "Mixed23 + B11 lora4000 ($D)" > $RD/merge.log 2>&1 || pf merge; fi
  python3 -c "import json,sys;m=json.load(open('$OUT/MERGED_FROM.json'));sys.exit(0 if m['delta']=='$D' else 1)" || pf "merged dir $OUT was built from another delta"
  for a in seqR seqN joint; do $S/cpu.sh $S/regression/cumulative/check_rows.py $C/$a > $RD/rows_$a.json 2>&1 || pf "row check $a"; done
  python3 - "$C/selection.json" "$PXD" "$D" "$OUT" <<'PY'
import json, sys
o, pxd, d, out = sys.argv[1:]
t, k = json.load(open(f"{pxd}/selection_ta.json")), json.load(open(f"{pxd}/selection_kab.json"))
flags = sorted(set((t.get("flags") or []) + (k.get("flags") or [])))
json.dump({"selected": t["selected"], "ta_model": t["selected"], "eos_head_refit": t["selected"] == "lora4000eh", "ta_delta": d, "ta_steps": 4000,
           "ta_model_dir": out, "kab_model": k["selected"], "kab_recipe": k["recipe"], "kab_train_job": k["train_job"], "twin_args": k["twin_args"],
           "kab_steps": 4000, "joint_steps": 8000, "px_ta_eval": t["evaluation_run"], "px_kab_eval": k["evaluation_run"],
           "gate_ta": t["gate_run"], "gate_kab": k["gate_run"], "kab_plan": "run/kab1c (same data for K2 and KC)", "unlocked_with_flags": flags,
           "limitations": ["leakage_evaluator_uncalibrated", "contrast_original_languages_not_measured",
                           "probes validated on Kabyle / Tamil speech only", "no listening",
                           "unlocked by the EXTENDED-set full gates (regression/power_x/PREREG_20261204.md)"]}, open(o, "w"), indent=1)
PY
  cp $C/selection.json $RD/selection.json
  python3 -c "import json;s=json.load(open('$C/selection.json'));json.dump({'status':'COMPLETE',**s},open('$RD/results.json','w'),indent=1)"
  cat $RD/results.json; exit 0
fi

if [ "$STAGE" = costs ]; then
  $S/cpu.sh $W/costs3.py $S/regression/night/acquisition_costs3 > $RD/costs.log 2>&1 || pf costs
  $S/cpu.sh $W/cum3_summary.py > $RD/summary.log 2>&1 || pf summary
  python3 -c "import json;c=json.load(open('$S/regression/night/acquisition_costs3.json'));json.dump({'status':'COMPLETE','cum3_gpu_wall_s':c.get('cum3_gpu_wall_s'),'cum3_per_arm':c.get('cum3_per_arm')},open('$RD/results.json','w'),indent=1)"
  cat $RD/results.json; exit 0
fi

ARM=$3; [ -f "$C/selection.json" ] || pf "no selection.json"; [ -f "$C/$ARM/plan.json" ] || pf "no plan for $ARM"
if [ "$ARM" = joint ]; then MD=$M; STEPS=$(sel joint_steps); else MD=$(sel ta_model_dir); STEPS=$(sel kab_steps); fi
STEP6=$(printf %06d $STEPS); REFIT=$(sel eos_head_refit)
[ -f "$MD/model.safetensors" ] || pf "model dir $MD"

if [ "$STAGE" = train ]; then
  if [ "$(sel kab_recipe)" = kc_twin ]; then TRAINER=$S/regression/kab_contrast/train_r1_twin.py; TW=(--twin-pair "h:ħ" --twin-languages kab --w-twin 5e-4 --twin-margin 6.0)
  else TRAINER=$X/r1_acquisition/train_r1.py; TW=(); fi
  timeout 1800 $PY $TRAINER --model-dir $MD --pocket-root $P --plan $C/$ARM/plan.json --train-manifest $C/$ARM/train.jsonl \
    --arm lora --dry-run --device cuda "${TW[@]}" --out $RD/preflight > $RD/preflight.log 2>&1 || pf dry_run
  echo PREFLIGHT_OK $ARM $MD $STEPS $TRAINER
  T0=$(date +%s)
  $PY $TRAINER --model-dir $MD --pocket-root $P --plan $C/$ARM/plan.json --train-manifest $C/$ARM/train.jsonl \
    --arm lora --steps $STEPS --ckpt-every 1000 --log-every 50 --device cuda "${TW[@]}" --out $RD/train | tail -30
  python3 - "$RD" "$ARM" "$STEPS" "$MD" "$T0" "$TRAINER" <<'PY'
import json, sys, time
rd, arm, steps, md, t0, trainer = sys.argv[1:]
rows = [json.loads(l) for l in open(rd + "/train/progress.jsonl")]; tr = [r for r in rows if r.get("kind") == "train"]
st = next(r for r in rows if r.get("kind") == "start")
json.dump({"status": "COMPLETE" if tr and tr[-1]["step"] == int(steps) else "INCOMPLETE", "arm": arm, "model_dir": md, "steps": tr[-1]["step"] if tr else 0,
           "trainer": trainer, "train_loop_elapsed_s": tr[-1]["elapsed_s"] if tr else None, "job_wall_s_after_preflight": time.time() - float(t0),
           "rows": st.get("rows"), "counters": st.get("counters"), "first": tr[0] if tr else None, "last": tr[-1] if tr else None},
          open(rd + "/results.json", "w"), indent=1)
PY
  cat $RD/results.json | head -12; exit 0
fi

if [ "$STAGE" = eosdump ]; then
  [ "$REFIT" = True ] || { python3 -c "import json;json.dump({'status':'COMPLETE','skipped':'selected Tamil checkpoint has no refitted head'},open('$RD/results.json','w'))"; exit 0; }
  TR=$(latest $4); D=$TR/train/delta_$STEP6.safetensors; [ -f "$D" ] || pf "arm delta $D missing"
  export OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false CUM3_MODEL_DIR=$MD
  cd $S/regression/short_utterance_20261202
  TA_FIRST=1 timeout 900 $PY $W/eos_dump_cum3.py $RD/preflight cuda 0 60 2 $D > $RD/preflight.log 2>&1 || pf generate
  grep -q '"ok"' $RD/preflight/index_0.jsonl || pf no_rows
  echo PREFLIGHT_OK
  $PY $W/eos_dump_cum3.py $RD/eos cuda 0 1 100000 $D 2>&1 | tail -3
  python3 -c "import json;R=[json.loads(l) for l in open('$RD/eos/index_0.jsonl')];json.dump({'status':'COMPLETE' if R else 'INCOMPLETE','rows':len(R),'labelled':sum(r['ok'] for r in R),'model_dir':'$MD','arm_delta':'$D'},open('$RD/results.json','w'),indent=1)"
  cat $RD/results.json; exit 0
fi

if [ "$STAGE" = eosfit ]; then
  [ "$REFIT" = True ] || { python3 -c "import json;json.dump({'status':'COMPLETE','skipped':'selected Tamil checkpoint has no refitted head'},open('$RD/results.json','w'))"; exit 0; }
  TR=$(latest $4); D=$TR/train/delta_$STEP6.safetensors; DUMP=$(latest $5)/eos
  [ -f $DUMP/index_0.jsonl ] && [ -f "$D" ] || pf "no dump or arm delta"
  $S/cpu.sh $S/regression/ta_eos/refit/eos_fit_copy.py $DUMP $RD/fit 1e-3 > $RD/fit.log 2>&1
  [ -f $RD/fit/head_refit.pt ] || { python3 -c "import json;json.dump({'status':'FAILED','stage':'fit'},open('$RD/results.json','w'))"; exit 0; }
  $S/cpu.sh $W/make_delta_cum3.py $RD/fit $RD $D $STEP6 > $RD/make_delta.log 2>&1 || { python3 -c "import json;json.dump({'status':'FAILED','stage':'delta'},open('$RD/results.json','w'))"; exit 0; }
  python3 -c "import json;json.dump({'status':'COMPLETE','fit':'$RD/fit','delta':'$RD/train/delta_$STEP6.safetensors','arm_delta':'$D'},open('$RD/results.json','w'),indent=1)"
  cat $RD/results.json; exit 0
fi

if [ "$STAGE" = eval ]; then
  if [ "$REFIT" = True ]; then D=$(latest $5)/train/delta_$STEP6.safetensors; else D=$(latest $4)/train/delta_$STEP6.safetensors; fi
  [ -f "$D" ] || pf "delta $D missing"
  timeout 900 $PY $X/p4_acquisition/generate_acquisition.py --model-dir $MD --pocket-root $P --phoneme-root $R --plan $C/$ARM/plan.json \
    --eval-manifest $C/$ARM/eval.jsonl --n-bins 4006 --max-items 1 --seed 11 --max-frames 60 --delta $ARM=$D --device cuda --out $RD/preflight > $RD/preflight.log 2>&1 || pf generate
  echo PREFLIGHT_OK
  $PY $X/p4_acquisition/generate_acquisition.py --model-dir $MD --pocket-root $P --phoneme-root $R --plan $C/$ARM/plan.json \
    --eval-manifest $C/$ARM/eval.jsonl --n-bins 4006 --max-items 2000 --seed 11 --seed 12 --delta $ARM=$D --device cuda --out $RD/gen | tail -5
  score $RD/gen base
  python3 -c "import json;r=json.load(open('$RD/gen/recognition.json'));json.dump({'status':'COMPLETE','arm':'$ARM','delta':'$D','eos_head_refit':'$REFIT','model_dir':'$MD','recognition_status':r.get('status')},open('$RD/results.json','w'),indent=1)"
  cat $RD/results.json; exit 0
fi

if [ "$STAGE" = readout ]; then
  EV=$(latest $4); [ -f "$EV/gen/per.json" ] || pf "no evaluation outputs for $4"
  O=$W/combined_$ARM; [ -e $O ] && O=${O}_$(date +%Y%m%dT%H%M%S); N=$S/regression/night
  CUM3_SELECTION=$C/selection.json $S/cpu.sh $W/combine3.py $ARM $EV $O > $RD/combine.log 2>&1 || pf combine
  $S/cpu.sh $X/r1_acquisition/preservation.py --results $O/gen/results.json --reference-model base --out $O/gen/preservation.json > $O/preservation.log 2>&1 || echo "preservation failed"
  bash $S/regression/adapt_gate_work/stit_prep.sh $O $C/$ARM/eval.jsonl $O/stit > $O/stit_prep.log 2>&1 || echo "stit failed"
  $S/cpu.sh $S/regression/ssl_probe_score.py $O/gen/results.json $S/regression/ta_acq/ssl_probe_v2 $S/run/ta2/ta_train_used.jsonl $O/probes_ta.json > $O/probes_ta.log 2>&1 || echo "ta probes failed"
  $S/cpu.sh $S/regression/kab_acq/kab_probe_score.py $O/gen/results.json $O/probes_kab.json --manifest $S/run/kab1/kab_train.jsonl \
    --manifest $S/run/kab1c_x/kab_eval.jsonl > $O/probes_kab.log 2>&1 || echo "kab probes failed"
  $S/cpu.sh $S/regression/adapt_gate.py --gen $O/gen --manifest $C/$ARM/eval.jsonl --adapted ta,kab --probes-ta $O/probes_ta.json \
    --probes-kab $O/probes_kab.json --stit $O/stit --prior ta:ta_orig --prior kab:kab_orig --out-json $N/adapt_gate_cum3_$ARM.json \
    --out-txt $N/adapt_gate_cum3_$ARM.txt $ARM ta_orig kab_orig > $O/gate.log 2>&1 || echo "gate failed"
  $S/cpu.sh $W/costs3.py $N/acquisition_costs3 > $RD/costs.log 2>&1 || echo "costs failed"
  $S/cpu.sh $W/cum3_summary.py > $RD/summary.log 2>&1 || echo "summary failed"
  python3 - "$N/adapt_gate_cum3_$ARM.json" "$RD/results.json" "$O" "$ARM" <<'PY'
import json, os, sys
g, out, o, arm = sys.argv[1:]
lim = ["leakage_evaluator_uncalibrated", "contrast_original_languages_not_measured", "probes validated on Kabyle / Tamil speech only", "no listening"]
if not os.path.exists(g):
    json.dump({"status": "READOUT_INCOMPLETE", "arm": arm, "combined": o, "limitations": lim}, open(out, "w"), indent=1); sys.exit(0)
r = json.load(open(g))
json.dump({"status": r["status"], "arm": arm, "flags": r.get("flags"), "gate_json": g, "combined": o,
           "limitations": sorted(set(lim + [str(x) for x in r.get("limitations", [])]))}, open(out, "w"), indent=1, ensure_ascii=False)
PY
  cat $RD/results.json; exit 0
fi
pf "unknown stage $STAGE"
