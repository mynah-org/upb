#!/bin/bash
# B25 supplementary: dev seed 12 for the same seven arms (one decoder, stock settings), so dev pairs are complete across
# seeds 11/12. Reported, never deciding (PREREG_B25 decides on seed 11). Fills the GPU gap while the B25 readout runs.
set +e
RD=$1; SLOT=B25; JOB=B25-gen-s12; NEED=25
source /home/gabriele/fable-upb-staging/regression/weekend_dgx2/wk_head.sh
mkdir -p $RD; G=$WK/wk_gen.py; DD=$SH/b25_deltas
TA=$E/worker-runtime/dgx2/runs/PX-rebind-ta-20261204T105602Z/train/delta_b11_004000.safetensors
KAB=$E/worker-runtime/dgx2/runs/PX-rebind-kab-20261204T084204Z/train/delta_kc_004000.safetensors
(cd $SH && sha256sum -c --quiet SPLITS_SHA256SUMS) || res PREFLIGHT_FAILED "frozen splits changed"
(cd $DD && sha256sum -c --quiet SHA256SUMS) || res PREFLIGHT_FAILED "merge variants changed"
GEN_BUDGET_S=1500 $PY $G $SH/dev.json $RD/dev cuda --system base=base --system ta_orig=$TA --system kab_orig=$KAB --system sum11=$DD/delta_sum11.safetensors \
  --system c75_75=$DD/delta_c75_75.safetensors --system c1_75=$DD/delta_c1_75.safetensors --system conflict=$DD/delta_conflict.safetensors --cond host --seed 12 > $RD/dev.log 2>&1
grep -q '^DONE' $RD/dev.log || res INCONCLUSIVE "generation crashed"
$PY $X/bin/score_recognition.py --results $RD/dev/results.json --ctc-model-dir $CTC --device cuda --out $RD/dev/per.json > $RD/recog.log 2>&1
python3 -c "import json;s=json.load(open('$RD/dev/results.json'))['status'];json.dump({'status':'COMPLETE' if s=='COMPLETE' else 'INCONCLUSIVE','slot':'B25','supplementary':'dev seed 12','generation':s},open('$RD/results.json','w'),indent=1)"
echo JOB_DONE
