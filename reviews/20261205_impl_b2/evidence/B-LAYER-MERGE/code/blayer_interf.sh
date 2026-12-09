#!/bin/bash
# B-LAYER-MERGE step 1 (GPU, PREREG_BLAYER.md + Amendment A1): training-only interference measurement on the GPU
# (authoritative run), frozen selection rule, then (CPU, same job) the LS / NMS deltas when SELECTED.
# usage: blayer_interf.sh RUN_DIR
set +e
RD=$1; ITEM=BLAYER; JOB=W2-BLAYER-INTERF; NEED=12; mkdir -p $RD
W=/home/gabriele/fable-upb-staging/regression/weekend2_dgx2; B=$W/blayer; PC=$W/preserved_candidates
res() { python3 -c "import json,sys;json.dump({'status':sys.argv[1],'taxonomy':sys.argv[2],'note':sys.argv[3],'selection':sys.argv[4]},open(sys.argv[5],'w'),indent=1)" "$1" "$2" "$3" "$4" "$RD/results.json"; echo "$1 $2: $3"; exit 0; }
OUT=$B/interference_gpu; MG=$B/merges
[ -e $OUT ] && res PREFLIGHT_FAILED BLOCKED "output exists $OUT" NONE
[ -e $MG ] && res PREFLIGHT_FAILED BLOCKED "output exists $MG" NONE
source $W/w2_head.sh
J=$SH/joint_b30u; M=$E/upb-remote/hf_v3; POCKET=$E/upb-pocket-tts
sha256sum $B/code/wk2_interference.py $B/code/wk2_build_ls.py $W/PREREG_BLAYER.md $W/PREREG_BLAYER_A1.md $0 > $RD/code_sha256.txt
export UPB_TRIM_SILENCE=0.10,0.15
timeout $((NEED * 60 - 120)) $PY $B/code/wk2_interference.py --model-dir $M --pocket-root $POCKET --plan $J/plan.json --train-manifest $J/train.jsonl \
  --ta-delta $PC/delta_B11_ta3_lora4000.safetensors --kab-delta $PC/delta_KC_kab1c_twin_lora4000.safetensors --out $OUT --device cuda > $RD/interference.log 2>&1
rc=$?; tail -5 $RD/interference.log
[ $rc = 0 ] && [ -s $OUT/SELECTION.json ] || res FAIL TECHNICAL_FAILURE "interference rc $rc (interference.log)" NONE
SEL=$(python3 -c "import json;print(json.load(open('$OUT/SELECTION.json'))['status'])")
if [ "$SEL" = SELECTED ]; then
  timeout 900 $S/cpu.sh $B/code/wk2_build_ls.py $OUT/SELECTION.json $PC/delta_B11_ta3_lora4000.safetensors $PC/delta_KC_kab1c_twin_lora4000.safetensors \
    $PC/delta_sum11.safetensors $MG > $RD/build.log 2>&1 || res FAIL TECHNICAL_FAILURE "LS / NMS build refused (build.log)" SELECTED
  cat $RD/build.log
fi
cp $OUT/SELECTION.json $RD/SELECTION.json
python3 -c "import json,sys;json.dump({'status':'COMPLETE','taxonomy':'PASS','selection':sys.argv[1],'note':'NO_SELECTION -> B-LAYER-MERGE panel evaluation BLOCKED by its own training-only rule' if sys.argv[1]!='SELECTED' else 'LS / NMS built in blayer/merges'},open(sys.argv[2],'w'),indent=1)" "$SEL" "$RD/results.json"
echo JOB_DONE
