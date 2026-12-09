#!/bin/bash
# C-MERGE-R: matched-generation comparators for C-MERGE (research lineage RESEARCH_ONLY_EOS_LIMITED; PREREG_CMERGE.md +
# PREREG_CMERGE_REGEN.md). NEVER a CUM3 / production input. The C-MERGE readout (out_cmerge/CMERGE.*, INCONCLUSIVE: PX
# comparators not reproduced) is kept untouched; this lineage writes only out_cmerge_regen/ and its own run dirs.
#   cmerge_regen.sh gen RUN_DIR             GPU: determinism re-run of the merged arm on the parity subset vs CMERGE-gen ->
#                                           base + B11 lora4000 on the Tamil items and base + KC t4000 on the Kabyle + replay
#                                           items with u7_gen.py, the SAME generator / settings / seeds (11 12) / items /
#                                           prompts as the merged arm -> recognition -> starts the CPU readout detached
#                                           (RUN_DIR/readout; the GPU lane is released)
#   cmerge_regen.sh readout RUN_DIR GENDIR  CPU: the frozen C-MERGE readout chain (cmerge_combine.py, preservation,
#                                           preserve_gate, STIT, both probes with token export, adapt_gate information only,
#                                           cmerge_readout.py) with the regenerated comparators -> out_cmerge_regen/CMERGE_REGEN.*
# Frozen tools only (CMERGE_FROZEN_sha256.txt is checked); this wrapper and cmerge_regen_parity.py are the only new code.
# smoke hooks (unset in queued jobs): CM_DEVICE=cpu CM_SPLIT_MAX=N CM_PARITY_N=N MAX_FRAMES=N CM_OUT=dir CM_NOSHA=1 CM_NO_DETACH=1
set +e
S=/home/gabriele/fable-upb-staging; W=$S/regression/cumulative3; X=$S/fable-experiments
E=/home/gabriele/upb-remote-evacuation-20261129; PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
CTC=$(ls -d $E/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/* | head -1)
STAGE=$1; RD=$2; mkdir -p $RD
export OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
res() { python3 -c "import json,sys;json.dump({'status':sys.argv[1],'note':sys.argv[2],'label':'RESEARCH_ONLY_EOS_LIMITED'},open(sys.argv[3],'w'),indent=1)" "$1" "$2" "$RD/results.json"; echo "$1: $2"; exit 0; }
# frozen parents and the merged arm (pinned: the CMERGE-gen run that produced out_cmerge/CMERGE.*)
TA=$E/worker-runtime/dgx2/runs/PX-rebind-ta-20261204T105602Z/train/delta_b11_004000.safetensors
KAB=$E/worker-runtime/dgx2/runs/PX-rebind-kab-20261204T084204Z/train/delta_kc_004000.safetensors
G=${CM_GEN_RUN:-$E/worker-runtime/dgx2/runs/CMERGE-gen-20261204T164756Z}; MD=$G/merge/delta_cmerge.safetensors
ITEMS=$W/cmerge_items.json; NO=${CM_OUT:-$W/out_cmerge_regen}; OUTP=$NO/CMERGE_REGEN; DEV=${CM_DEVICE:-cuda}
U7=$S/regression/u7_redundancy/u7_gen.py
if [ -z "${CM_NOSHA:-}" ]; then
  (cd $S && sha256sum -c --quiet $W/CMERGE_FROZEN_sha256.txt) > $RD/sha_check.log 2>&1 || res PREFLIGHT_FAILED "frozen C-MERGE files changed (sha_check.log)"
  sha256sum $W/PREREG_CMERGE_REGEN.md $W/cmerge_regen.sh $W/cmerge_regen_parity.py >> $RD/sha_check.log
fi
for o in $OUTP.json $OUTP.txt $NO/combined; do [ -e $o ] && res PREFLIGHT_FAILED "output exists $o"; done

if [ "$STAGE" = gen ]; then
  T0=$(date +%s); export JOB_T0=$T0
  [ -s $MD ] && [ -s $G/gen/results.json ] && [ -s $G/gen/per.json ] || res PREFLIGHT_FAILED "merged arm missing in $G"
  WANT=$(python3 -c "import json;print(json.load(open('$G/results.json'))['merged_sha256'])")
  [ "$(sha256sum $MD | cut -d' ' -f1)" = "$WANT" ] || res PREFLIGHT_FAILED "merged delta sha differs from CMERGE-gen results.json"
  for f in $RD/regen_ta $RD/regen_kab $RD/det_ta $RD/det_kab; do [ -e $f ] && res PREFLIGHT_FAILED "output exists $f"; done
  python3 - $ITEMS $RD ${CM_SPLIT_MAX:-0} <<'PY' || res PREFLIGHT_FAILED "item split"
import json, sys
src, rd, mx = sys.argv[1], sys.argv[2], int(sys.argv[3])
items = json.load(open(src, encoding="utf-8"))["items"]
for tag in ("ta", "kab"):
    sel = [i for i in items if i["id"].startswith(tag + "__")]
    if mx:
        by = {}
        sel = [i for i in sel if by.setdefault(i["role"], []).append(i) or len(by[i["role"]]) <= mx]
    json.dump({"schema": "cmerge-items/1", "source": src, "items": sel}, open(f"{rd}/items_{tag}.json", "w"), ensure_ascii=False, indent=1)
    print(tag, len(sel))
PY
  timeout 600 $S/cpu.sh $W/cmerge_items.py parity $RD/parity_ta.json $RD/parity_kab.json ${CM_PARITY_N:-3} > $RD/items.log 2>&1 || res PREFLIGHT_FAILED "parity items"
  MAX_FRAMES=${MAX_FRAMES:-60} timeout 900 $PY $U7 $RD/parity_kab.json $RD/preflight $DEV --system t4000=$KAB --cond host --seed 11 --max-items 1 > $RD/preflight.log 2>&1 || res PREFLIGHT_FAILED "generation preflight (preflight.log)"
  grep -q '^DONE' $RD/preflight.log || res PREFLIGHT_FAILED "generation preflight incomplete"
  echo PREFLIGHT_OK
  # determinism: the merged arm regenerated on the parity subset must match CMERGE-gen (rule: PREREG_CMERGE_REGEN.md)
  $PY $U7 $RD/parity_ta.json $RD/det_ta $DEV --system cmerge=$MD --cond host --seed 11 > $RD/det_ta.log 2>&1
  $PY $U7 $RD/parity_kab.json $RD/det_kab $DEV --system cmerge=$MD --cond host --seed 11 > $RD/det_kab.log 2>&1
  timeout 600 $S/cpu.sh $W/cmerge_regen_parity.py $RD/parity.json $RD/det_ta:$G/gen $RD/det_kab:$G/gen > $RD/parity.log 2>&1
  PST=$(python3 -c "import json;print(json.load(open('$RD/parity.json'))['status'])" 2>/dev/null || echo MISSING)
  echo "DETERMINISM $PST"
  # comparators: same generator, settings, seeds and items as the merged arm (GEN_BUDGET_S from job start)
  GEN_BUDGET_S=${GEN_BUDGET_S:-12600} $PY $U7 $RD/items_ta.json $RD/regen_ta/gen $DEV --system base=base --system lora4000=$TA --cond host --seed 11 --seed 12 > $RD/regen_ta.log 2>&1
  GEN_BUDGET_S=${GEN_BUDGET_S:-12600} $PY $U7 $RD/items_kab.json $RD/regen_kab/gen $DEV --system base=base --system t4000=$KAB --cond host --seed 11 --seed 12 > $RD/regen_kab.log 2>&1
  for g in ta kab; do
    grep -q '^DONE' $RD/regen_$g.log || res INCONCLUSIVE "comparator generation crashed ($g, regen_$g.log)"
    $PY $X/bin/score_recognition.py --results $RD/regen_$g/gen/results.json --ctc-model-dir $CTC --device $DEV --out $RD/regen_$g/gen/per.json > $RD/recog_$g.log 2>&1
    [ -s $RD/regen_$g/gen/per.json ] || res INCONCLUSIVE "recognition failed ($g)"
  done
  GST=$(python3 -c "import json;print('COMPLETE' if all(json.load(open(f'$RD/regen_{g}/gen/results.json'))['status']=='COMPLETE' for g in ('ta','kab')) else 'INCOMPLETE')")
  T1=$(date +%s)
  python3 - $RD $PST $GST $(( T1 - T0 )) $G <<'PY'
import json, sys
rd, pst, gst, s, g = sys.argv[1:]
cfg = {k: json.load(open(f"{rd}/regen_{k}/gen/results.json")).get("effective_config") for k in ("ta", "kab")}
cfg["cmerge"] = json.load(open(f"{g}/gen/results.json")).get("effective_config")
same = cfg["ta"] == cfg["kab"] == cfg["cmerge"]
json.dump({"status": "COMPLETE" if gst == "COMPLETE" and same else "INCONCLUSIVE", "label": "RESEARCH_ONLY_EOS_LIMITED", "determinism": pst,
           "generation_status": gst, "effective_config_identical_to_merged_arm": same, "effective_config": cfg, "merged_arm_run": g,
           "readout": f"{rd}/readout (detached CPU chain)", "gpu_job_s": int(s)}, open(f"{rd}/results.json", "w"), indent=1)
PY
  cat $RD/results.json
  if [ -z "${CM_NO_DETACH:-}" ] && grep -q '"COMPLETE"' $RD/results.json; then
    setsid nohup bash $W/cmerge_regen.sh readout $RD/readout $RD > $RD/readout_chain.log 2>&1 < /dev/null &
    echo "readout started detached (pid $!) -> $RD/readout"
  fi
  echo JOB_DONE; exit 0
fi

if [ "$STAGE" = readout ]; then
  RG=$3
  for f in $RG/regen_ta/gen/per.json $RG/regen_kab/gen/per.json $RG/parity.json $G/gen/per.json; do [ -s $f ] || res PREFLIGHT_FAILED "missing $f"; done
  O=$NO/combined; mkdir -p $NO
  timeout 1800 $S/cpu.sh $W/cmerge_combine.py $ITEMS $G/gen $RG/regen_ta $RG/regen_kab $O > $RD/combine.log 2>&1 || res INCONCLUSIVE "combine failed (combine.log)"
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
  # cross-voice host panel: base / kab_orig / cmerge were generated together in CMERGE-gen (already matched); scored here
  if [ -s $G/h1/results.json ]; then
    timeout 7200 $S/cpu.sh $S/regression/reuse_h1/h1_score.py $S/regression/u7_redundancy/items_u7.json $G/h1/results.json $O/h1_scores.json > $O/h1_score.log 2>&1
  fi
  wait
  grep -q '^DONE' $O/probes_ta.log && grep -q KAB_PROBE_SCORE_DONE $O/probes_kab.log || res INCONCLUSIVE "probe scoring incomplete"
  timeout 3600 $S/cpu.sh $S/regression/adapt_gate.py --gen $O/gen --manifest $O/eval_combined.jsonl --adapted ta,kab --probes-ta $O/probes_ta.json \
    --probes-kab $O/probes_kab.json --stit $O/stit --prior ta:ta_orig --prior kab:kab_orig --out-json $NO/adapt_gate_info.json \
    --out-txt $NO/adapt_gate_info.txt cmerge ta_orig kab_orig > $O/adapt_gate.log 2>&1
  timeout 3600 $S/cpu.sh $W/cmerge_readout.py $ITEMS $O/probes_ta_tokens.jsonl $O/probes_kab_tokens.jsonl $O/probes_ta.json $RG/parity.json $OUTP \
    --preserve $NO/preserve_gate.json --adapt $NO/adapt_gate_info.json --audit $G/merge/cmerge_audit.json \
    --gen $O/gen --h1 $O/h1_scores.json > $RD/readout.log 2>&1
  grep -q CMERGE_READOUT_DONE $RD/readout.log || res INCONCLUSIVE "readout failed (readout.log)"
  python3 -c "
import json
o = json.load(open('$OUTP.json'))
json.dump({'status': o['status'], 'reason': o['reason'], 'label': 'RESEARCH_ONLY_EOS_LIMITED', 'parity_kind': 'determinism of the merged arm + same-job comparators (PREREG_CMERGE_REGEN.md)',
           'parity': o['parity'], 'cells': {k: v['verdict'] for k, v in o['cells'].items()}, 'preserve_gate': o.get('preserve_gate', {}).get('status'),
           'adapt_gate_information_only': o.get('adapt_gate_information_only', {}).get('status'), 'outcome': o.get('outcome'),
           'outputs': ['$OUTP.txt', '$OUTP.json', '$NO/adapt_gate_info.txt'], 'kept': 'out_cmerge/CMERGE.* (INCONCLUSIVE) unchanged',
           'note': 'research lineage; never a CUM3 / production selector input'},
          open('$RD/results.json', 'w'), indent=1, ensure_ascii=False)"
  cat $RD/results.json; echo JOB_DONE; exit 0
fi
res PREFLIGHT_FAILED "unknown stage $STAGE"
