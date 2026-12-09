#!/bin/bash
# EOS repair arms (regression/eos_repair/PREREG_20261204.md). Lane-2 queue jobs on worker B; outputs only in the run
# dir and regression/eos_repair/. Frozen rule files (regression/adapt_gate.py sha dd3d752c, preserve_gate.py) unchanged.
#   er_jobs.sh eval RUN_DIR NL ITEMS REF_EVAL_RUN "name=delta.safetensors ..."   (env ER_FLOOR / ER_HEAD, see er_gen.py)
#   er_jobs.sh probes RUN_DIR EVAL_QUEUE_ID ta|kab MODEL...    preserve_gate.py + detached probe scoring
#   er_jobs.sh fullgate RUN_DIR EVAL_QUEUE_ID ta|kab MODEL...  adapt_gate.py (env WAIT_S)
#   er_jobs.sh dump RUN_DIR   /   er_jobs.sh fit RUN_DIR        arm R (regime-matched refit)
# Preflight failure -> results.json {"status": "PREFLIGHT_FAILED"}, exit 0.
source /home/gabriele/fable-upb-staging/jobs/common.sh
set +e
RUNS=${ER_RUNS:-/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx2b/runs}   # pinned: lane 2 (ER_RUNS only for CPU smokes)
DEV=${ER_DEVICE:-cuda}
S=/home/gabriele/fable-upb-staging; W=$S/regression/eos_repair; STAGE=$1; RD=$2; C=$S/cpu.sh
pf() { python3 -c "import json,sys;json.dump({'status':'PREFLIGHT_FAILED','stage':sys.argv[1]},open(sys.argv[2],'w'))" "$1" "$RD/results.json"; echo "PREFLIGHT_FAILED: $1"; exit 0; }
(cd $S && sha256sum -c --quiet $W/ER_FROZEN_sha256.txt) > $RD/sha_check.log 2>&1 || pf "pre-registered files changed"
case $STAGE in
eval)
  NL=$3; ITEMS=$4; REF=$5; DA=(); for spec in $6; do n=${spec%%=*}; f=${spec#*=}; [ -f "$f" ] || pf "missing delta $f"; DA+=(--delta "$n=$f"); done
  [ -f $REF/gen/results.json ] || pf "missing reference eval $REF"
  O=$RD/gen; [ -e $O ] && pf "output exists"
  ER_LOG=$RD/preflight_eos.jsonl timeout 900 $PY $W/er_gen.py --model-dir $M --pocket-root $P --phoneme-root $R --plan $NL/plan.json \
    --eval-manifest $NL/eval.jsonl --n-bins 4006 --max-items 1 --seed 11 --max-frames 60 "${DA[@]}" --device $DEV --out $RD/preflight > $RD/preflight.log 2>&1 || pf generate
  echo PREFLIGHT_OK
  ER_LOG=$RD/eos_logits.jsonl $PY $W/er_gen.py --model-dir $M --pocket-root $P --phoneme-root $R --plan $NL/plan.json \
    --eval-manifest $NL/eval.jsonl --n-bins 4006 --max-items $ITEMS --seed 11 --seed ${ER_SEED2:-12} "${DA[@]}" --device $DEV --out $O | tail -5
  [ -f $O/results.json ] || pf "generation produced no results.json"
  python3 $W/er_harness.py $O/results.json $REF/gen/results.json "$7" > $RD/harness.json; cat $RD/harness.json
  [ -n "${ER_SKIP_SCORE:-}" ] && { echo '{"status": "SMOKE_NO_SCORE"}' > $RD/results.json; exit 0; }
  score $O base
  cp $O/recognition.json $RD/results.json; exit 0;;
probes)
  EV=$(latest $3); KIND=$4; E=$EV/gen; shift 4; G=$W/gates/$(basename $EV); mkdir -p $G
  [ -f "$E/per.json" ] || pf "no per.json in $E"
  python3 $S/regression/preserve_gate.py $E $RD/results.json "$@" | tee $RD/gate.txt; cp $RD/results.json $G/preserve_gate.json
  if [ "$KIND" = ta ]; then setsid nohup $C $S/regression/ssl_probe_score.py $E/results.json $S/regression/ta_acq/ssl_probe_v2 $S/run/ta2/ta_train_used.jsonl $G/probes.json > $G/probes.log 2>&1 < /dev/null &
  elif [ "$KIND" = kab ]; then setsid nohup $C $S/regression/kab_acq/kab_probe_score.py $E/results.json $G/probes.json > $G/probes.log 2>&1 < /dev/null & fi
  exit 0;;
fullgate)
  EV=$(latest $3); KIND=$4; shift 4; G=$W/gates/$(basename $EV); ST=$G/stit
  { [ -f "$EV/gen/per.json" ] && [ -f "$EV/gen/preservation.json" ]; } || pf "no evaluation outputs in $EV"
  NL=$(python3 -c "import json,re,sys;c=json.load(open(sys.argv[1]))['command'];m=re.search(r'er_jobs\.sh eval (\S+) (\S+)',c) or re.search(r'NL=(\S+)',c);print(m.group(m.lastindex))" $EV/provenance.json)
  [ -f "$NL/eval.jsonl" ] || pf "no manifest $NL"
  case $KIND in ta) PR=(--probes-ta $G/probes.json);; kab) PR=(--probes-kab $G/probes.json);; *) pf "kind $KIND";; esac
  timeout 1800 bash $S/regression/adapt_gate_work/stit_prep.sh $EV $NL/eval.jsonl $ST > $RD/stit_prep.log 2>&1 || pf stit_prep
  timeout $(( ${WAIT_S:-9000} + 1800 )) $C $S/regression/adapt_gate.py --gen $EV/gen --manifest $NL/eval.jsonl --adapted $KIND "${PR[@]}" \
    --stit $ST --wait-s ${WAIT_S:-9000} --out-json $G/adapt_gate.json --out-txt $G/adapt_gate.txt "$@" > $RD/gate.txt 2>&1 \
    || { python3 -c "import json;json.dump({'status':'INCONCLUSIVE','reason':'adapt_gate.py failed; see gate.txt'},open('$RD/results.json','w'))"; tail -20 $RD/gate.txt; exit 0; }
  python3 -c "import json;r=json.load(open('$G/adapt_gate.json'));r['evaluation_run']='$EV';json.dump(r,open('$RD/results.json','w'),indent=1,ensure_ascii=False)"
  grep -E "^== |^GATE" $RD/gate.txt | head; exit 0;;
dump)
  B11=/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx2/runs/B11-ta3-lora4000-20261204T031320Z/train/delta_004000.safetensors
  [ -f $B11 ] || pf delta; [ -e $RD/eos ] && pf "output exists"
  export OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
  cd $S/regression/short_utterance_20261202
  TA_FIRST=1 timeout 900 $PY $W/er_dump.py $RD/preflight cuda 0 60 2 $B11 > $RD/preflight.log 2>&1 || pf generate
  grep -q '"ok"' $RD/preflight/index_0.jsonl || pf no_rows
  echo PREFLIGHT_OK
  $PY $W/er_dump.py $RD/eos cuda 0 1 100000 $B11 2>&1 | tail -3
  python3 - $RD <<'PY'
import json, collections, sys
rd = sys.argv[1]; R = [json.loads(l) for l in open(f"{rd}/eos/index_0.jsonl")]; w = collections.Counter(); k = collections.Counter()
for r in R: w[r.get("why", "ok")] += 1; k[(r["kind"], r["split"], r["ok"])] += 1
json.dump({"status": "COMPLETE" if R else "INCOMPLETE", "rows": len(R), "labelled": sum(r["ok"] for r in R), "why": dict(w),
           "cells": {"|".join(map(str, x)): v for x, v in sorted(k.items())}}, open(f"{rd}/results.json", "w"), indent=1)
PY
  cat $RD/results.json; exit 0;;
fit)
  DUMP=$(latest ER-R-dump)/eos; [ -f $DUMP/index_0.jsonl ] || pf "no dump"
  $C $S/regression/ta_eos/refit/eos_fit_copy.py $DUMP $RD/fit 1e-3 > $RD/fit.log 2>&1
  [ -f $RD/fit/head_refit.pt ] || pf "fit produced no head"
  TAE2=/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx2/runs/TAE2-fit-20261204T084153Z/fit/head_refit.pt
  $C $W/er_offline.py $DUMP $RD/fit/head_orig.pt $TAE2 $RD/fit/head_refit.pt $RD/offline.json > $RD/offline.txt 2>&1 || pf "offline replay failed"
  cat $RD/offline.txt; python3 -c "import json;o=json.load(open('$RD/offline.json'));json.dump({'status':o['screen'],'head':'$RD/fit/head_refit.pt','mechanism':o['mechanism']},open('$RD/results.json','w'),indent=1)"
  exit 0;;
esac
pf "unknown stage $STAGE"
