#!/bin/bash
# DEVX generation (EXPLORATORY; PREREG_DEVX.md): fixed arm set on the Kabyle DEVX panel, seed 11, one decoder; recognition.
set +e
RD=$1; SLOT=DEVX; JOB=DEVX-gen; NEED=90
source /home/gabriele/fable-upb-staging/regression/weekend_dgx2/wk_head.sh
mkdir -p $RD; G=$WK/wk_gen.py; P=$SH/preserved_b25_merges
TA=$E/worker-runtime/dgx2/runs/PX-rebind-ta-20261204T105602Z/train/delta_b11_004000.safetensors
KAB=$E/worker-runtime/dgx2/runs/PX-rebind-kab-20261204T084204Z/train/delta_kc_004000.safetensors
B3M=$(ls -d $E/worker-runtime/dgx2/runs/WKD2-B30M-train-2* | sort | tail -1)/export/b30m600/delta_b30m600.safetensors
B3U=$(ls -d $E/worker-runtime/dgx2/runs/WKD2-B30U-train-2* | sort | tail -1)/export/b30u600/delta_b30u600.safetensors
B3U2=$(ls -d $E/worker-runtime/dgx2/runs/WKD2-B30U-s2-2* | sort | tail -1)/export/b30u2600/delta_b30u2600.safetensors
for f in $TA $KAB $P/delta_c1_75.safetensors $P/delta_sum11.safetensors $B3M $B3U $B3U2; do [ -s $f ] || res PREFLIGHT_FAILED "missing delta $f"; done
sha256sum $SH/devx/devx.json $G $WK/PREREG_DEVX.md $0 $TA $KAB $P/delta_c1_75.safetensors $P/delta_sum11.safetensors $B3M $B3U $B3U2 > $RD/inputs_sha256.txt
[ -e $RD/devx ] && res PREFLIGHT_FAILED "output exists"
GEN_BUDGET_S=4800 $PY $G $SH/devx/devx.json $RD/devx cuda --system base=base --system ta_orig=$TA --system kab_orig=$KAB --system c1_75=$P/delta_c1_75.safetensors \
  --system sum11=$P/delta_sum11.safetensors --system b30m=$B3M --system b30u=$B3U --system b30u2=$B3U2 --cond host --seed 11 > $RD/devx.log 2>&1
grep -q '^DONE' $RD/devx.log || res INCONCLUSIVE "generation crashed"
$PY $X/bin/score_recognition.py --results $RD/devx/results.json --ctc-model-dir $CTC --device cuda --out $RD/devx/per.json > $RD/recog.log 2>&1
python3 -c "import json;s=json.load(open('$RD/devx/results.json'))['status'];json.dump({'status':'COMPLETE' if s=='COMPLETE' else 'INCONCLUSIVE','slot':'DEVX','label':'EXPLORATORY','generation':s},open('$RD/results.json','w'),indent=1)"
cat $RD/results.json; echo JOB_DONE
