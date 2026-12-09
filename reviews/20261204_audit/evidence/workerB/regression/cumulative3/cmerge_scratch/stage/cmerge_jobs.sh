#!/bin/bash
# C-MERGE (research lineage RESEARCH_ONLY_EOS_LIMITED; PREREG_CMERGE.md). NEVER a CUM3 / production input: own queue ids
# CMERGE-*, own outputs under regression/cumulative3/out_cmerge/, CUM3 files untouched.
#   cmerge_jobs.sh gen RUN_DIR            GPU: audit + additive merge (cmerge_delta.py) -> generation parity of base and of
#                                         each single delta vs the PX wavs -> merged-model generation on the PX items
#                                         (u7_gen.py, seeds 11 12) -> recognition (score_recognition.py)
#   cmerge_jobs.sh readout RUN_DIR GENID  CPU: combine with PX base / single-donor outputs -> preservation + frozen preserve
#                                         gate -> STIT -> Tamil + Kabyle probes (per-token export) -> adapt_gate (information
#                                         only) -> cmerge_readout.py decision -> out_cmerge/CMERGE.{txt,json}
# smoke hooks (unset in queued jobs): CM_DEVICE=cpu CM_ITEMS=file CM_PARITY_N=N MAX_FRAMES=N CM_OUT=dir CM_NOSHA=1 CM_RUNS=dir
#   CM_H1_MAXI=N (host-panel items)
set +e
S=/home/gabriele/fable-upb-staging; W=$S/regression/cumulative3; X=$S/fable-experiments
E=/home/gabriele/upb-remote-evacuation-20261129; RUNS=${CM_RUNS:-$E/worker-runtime/dgx2/runs}; PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
CTC=$(ls -d $E/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/* | head -1)
STAGE=$1; RD=$2; mkdir -p $RD
export OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
latest() { { ls -d $RUNS/$1-2* 2>/dev/null || true; } | sort | tail -1; }
res() { python3 -c "import json,sys;json.dump({'status':sys.argv[1],'note':sys.argv[2],'label':'RESEARCH_ONLY_EOS_LIMITED'},open(sys.argv[3],'w'),indent=1)" "$1" "$2" "$RD/results.json"; echo "$1: $2"; exit 0; }
# frozen parents (PREREG_CMERGE.md)
TA=$E/worker-runtime/dgx2/runs/PX-rebind-ta-20261204T105602Z/train/delta_b11_004000.safetensors
KAB=$E/worker-runtime/dgx2/runs/PX-rebind-kab-20261204T084204Z/train/delta_kc_004000.safetensors
PXTA=$E/worker-runtime/dgx2/runs/PX-ta-eval-20261204T105611Z; PXKAB=$E/worker-runtime/dgx2/runs/PX-kab-eval-20261204T084213Z
ITEMS=${CM_ITEMS:-$W/cmerge_items.json}; NO=${CM_OUT:-$W/out_cmerge}; OUTP=$NO/CMERGE; DEV=${CM_DEVICE:-cuda}
if [ -z "${CM_NOSHA:-}" ]; then (cd $S && sha256sum -c --quiet $W/CMERGE_FROZEN_sha256.txt) > $RD/sha_check.log 2>&1 || res PREFLIGHT_FAILED "frozen C-MERGE files changed (sha_check.log)"; fi
for o in $OUTP.json $OUTP.txt; do [ -e $o ] && res PREFLIGHT_FAILED "output exists $o"; done

if [ "$STAGE" = gen ]; then
  T0=$(date +%s); export JOB_T0=$T0
  timeout 1800 $S/cpu.sh $W/cmerge_delta.py $RD/merge $TA $KAB > $RD/merge.log 2>&1 || res PREFLIGHT_FAILED "merge audit failed (merge.log / merge/cmerge_audit.json)"
  MD=$RD/merge/delta_cmerge.safetensors; [ -s $MD ] || res PREFLIGHT_FAILED "no merged delta"
  timeout 600 $S/cpu.sh $W/cmerge_items.py parity $RD/parity_ta.json $RD/parity_kab.json ${CM_PARITY_N:-3} > $RD/items.log 2>&1 || res PREFLIGHT_FAILED "parity items"
  MAX_FRAMES=${MAX_FRAMES:-60} timeout 900 $PY $S/regression/u7_redundancy/u7_gen.py $RD/parity_kab.json $RD/preflight $DEV --system cmerge=$MD --cond host --seed 11 --max-items 1 > $RD/preflight.log 2>&1 || res PREFLIGHT_FAILED "generation preflight (preflight.log)"
  grep -q '^DONE' $RD/preflight.log || res PREFLIGHT_FAILED "generation preflight incomplete"
  echo PREFLIGHT_OK
  $PY $S/regression/u7_redundancy/u7_gen.py $RD/parity_ta.json $RD/par_ta $DEV --system base=base --system lora4000=$TA --cond host --seed 11 > $RD/par_ta.log 2>&1
  $PY $S/regression/u7_redundancy/u7_gen.py $RD/parity_kab.json $RD/par_kab $DEV --system base=base --system t4000=$KAB --cond host --seed 11 > $RD/par_kab.log 2>&1
  timeout 600 $S/cpu.sh $W/cmerge_parity.py $RD/parity.json $RD/par_ta:$PXTA/gen $RD/par_kab:$PXKAB/gen > $RD/parity.log 2>&1
  PST=$(python3 -c "import json;print(json.load(open('$RD/parity.json'))['status'])" 2>/dev/null || echo MISSING)
  echo "PARITY $PST"
  # parity is recorded, never weakened: a FAIL makes the readout INCONCLUSIVE; generation still runs (the merged outputs
  # stay usable for a re-paired comparison) - see PREREG_CMERGE.md
  GEN_BUDGET_S=${GEN_BUDGET_S:-9000} $PY $S/regression/u7_redundancy/u7_gen.py $ITEMS $RD/gen $DEV --system cmerge=$MD --cond host --seed 11 --seed 12 > $RD/gen.log 2>&1
  grep -q '^DONE' $RD/gen.log || res INCONCLUSIVE "generation crashed (gen.log)"
  GST=$(python3 -c "import json;print(json.load(open('$RD/gen/results.json'))['status'])")
  # cross-voice access (owner follow-up): U7 host-voice held-out q|k panel (208 texts, unseen host voices), seed 11,
  # base / kab_orig (KC t4000) / cmerge; scored in the readout with h1_score.py (reported, not deciding)
  GEN_BUDGET_S=$(( ${GEN_BUDGET_S:-9000} + 1800 )) $PY $S/regression/u7_redundancy/u7_gen.py ${CM_H1_ITEMS:-$S/regression/u7_redundancy/eval_items.json} $RD/h1 $DEV \
    ${CM_H1_MAXI:+--max-items $CM_H1_MAXI} --system base=base --system kab_orig=$KAB --system cmerge=$MD --cond host --seed 11 --only-roles h1_qk_held > $RD/h1_gen.log 2>&1
  $PY $X/bin/score_recognition.py --results $RD/gen/results.json --ctc-model-dir $CTC --device $DEV --out $RD/gen/per.json > $RD/recog.log 2>&1
  [ -s $RD/gen/per.json ] || res INCONCLUSIVE "recognition failed (recog.log)"
  python3 - $RD $PST $GST $(( $(date +%s) - T0 )) <<'PY'
import json, sys
rd, pst, gst, s = sys.argv[1:]
a = json.load(open(f"{rd}/merge/cmerge_audit.json"))
json.dump({"status": "COMPLETE" if gst == "COMPLETE" else "INCONCLUSIVE", "label": "RESEARCH_ONLY_EOS_LIMITED", "parity": pst, "generation_status": gst,
           "merged": a.get("merged"), "merged_sha256": a.get("merged_sha256"), "order_parity_bitwise": a.get("order_parity_bitwise"),
           "table_rows": {k: v for k, v in a.get("table_rows", {}).items() if k in ("touched_ta", "touched_kab", "overlap", "overlap_cos_mean")},
           "job_s": int(s)}, open(f"{rd}/results.json", "w"), indent=1)
PY
  cat $RD/results.json; echo JOB_DONE; exit 0
fi

if [ "$STAGE" = readout ]; then
  G=$(latest $3); [ -n "$G" ] && [ -s $G/gen/per.json ] && [ -s $G/parity.json ] || res PREFLIGHT_FAILED "no CMERGE-gen outputs ($3)"
  O=$NO/combined; [ -e $O ] && res PREFLIGHT_FAILED "output exists $O"
  mkdir -p $NO
  timeout 1800 $S/cpu.sh $W/cmerge_combine.py $ITEMS $G/gen $PXTA $PXKAB $O > $RD/combine.log 2>&1 || res INCONCLUSIVE "combine failed (combine.log)"
  python3 - $S $O/eval_combined.jsonl <<'PY'
import json, sys
s, out = sys.argv[1:]; seen = set()
with open(out, "w", encoding="utf-8") as f:
    for m in (f"{s}/run/kab1c_x/eval.jsonl", f"{s}/run/ta3_x/eval.jsonl"):
        for l in open(m, encoding="utf-8"):
            r = json.loads(l)
            if r["filename"] not in seen:
                seen.add(r["filename"]); f.write(l if l.endswith("\n") else l + "\n")
PY
  timeout 3600 $S/cpu.sh $X/r1_acquisition/preservation.py --results $O/gen/results.json --reference-model base --out $O/gen/preservation.json > $O/preservation.log 2>&1
  timeout 600 python3 $S/regression/preserve_gate.py $O/gen $NO/preserve_gate.json cmerge kab_orig > $O/preserve_gate.log 2>&1
  timeout 3600 bash $S/regression/adapt_gate_work/stit_prep.sh $O $O/eval_combined.jsonl $O/stit > $O/stit_prep.log 2>&1
  (PROBE_TOKENS_OUT=$O/probes_ta_tokens.jsonl timeout 14000 $S/cpu.sh $S/regression/ssl_probe_score.py $O/gen/results.json $S/regression/ta_acq/ssl_probe_v2 \
     $S/run/ta2/ta_train_used.jsonl $O/probes_ta.json > $O/probes_ta.log 2>&1) &
  timeout 14000 $S/cpu.sh $S/regression/kab_acq/kab_probe_score.py $O/gen/results.json $O/probes_kab.json --manifest $S/run/kab1/kab_train.jsonl \
    --manifest $S/run/kab1c_x/kab_eval.jsonl --threads 6 --tokens-out $O/probes_kab_tokens.jsonl > $O/probes_kab.log 2>&1
  if [ -s $G/h1/results.json ]; then
    timeout 7200 $S/cpu.sh $S/regression/reuse_h1/h1_score.py $S/regression/u7_redundancy/items_u7.json $G/h1/results.json $O/h1_scores.json > $O/h1_score.log 2>&1
  fi
  wait
  grep -q '^DONE' $O/probes_ta.log && grep -q KAB_PROBE_SCORE_DONE $O/probes_kab.log || res INCONCLUSIVE "probe scoring incomplete"
  timeout 3600 $S/cpu.sh $S/regression/adapt_gate.py --gen $O/gen --manifest $O/eval_combined.jsonl --adapted ta,kab --probes-ta $O/probes_ta.json \
    --probes-kab $O/probes_kab.json --stit $O/stit --prior ta:ta_orig --prior kab:kab_orig --out-json $NO/adapt_gate_info.json \
    --out-txt $NO/adapt_gate_info.txt cmerge ta_orig kab_orig > $O/adapt_gate.log 2>&1
  timeout 3600 $S/cpu.sh $W/cmerge_readout.py $ITEMS $O/probes_ta_tokens.jsonl $O/probes_kab_tokens.jsonl $O/probes_ta.json $G/parity.json $OUTP \
    --preserve $NO/preserve_gate.json --adapt $NO/adapt_gate_info.json --audit $G/merge/cmerge_audit.json \
    --gen $O/gen --h1 $O/h1_scores.json > $RD/readout.log 2>&1
  grep -q CMERGE_READOUT_DONE $RD/readout.log || res INCONCLUSIVE "readout failed (readout.log)"
  python3 -c "
import json
o = json.load(open('$OUTP.json'))
json.dump({'status': o['status'], 'reason': o['reason'], 'label': 'RESEARCH_ONLY_EOS_LIMITED', 'parity': o['parity'],
           'cells': {k: v['verdict'] for k, v in o['cells'].items()}, 'preserve_gate': o.get('preserve_gate', {}).get('status'),
           'adapt_gate_information_only': o.get('adapt_gate_information_only', {}).get('status'),
           'outcome': o.get('outcome'), 'outputs': ['$OUTP.txt', '$OUTP.json', '$NO/adapt_gate_info.txt'], 'note': 'research lineage; never a CUM3 / production selector input'},
          open('$RD/results.json', 'w'), indent=1, ensure_ascii=False)"
  cat $RD/results.json; echo JOB_DONE; exit 0
fi
res PREFLIGHT_FAILED "unknown stage $STAGE"
