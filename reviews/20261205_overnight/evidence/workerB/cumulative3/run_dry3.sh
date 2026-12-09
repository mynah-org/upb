#!/bin/bash
# CUM3 CPU checks (sequential, one process at a time). Writes only under run/cum_tk3/dry, run/cum_tk3/models (the merged
# B11 research copy that CUM3-prep would otherwise create; prep re-checks its MERGED_FROM) and regression/cumulative3/smoke.
cd ~/fable-upb-staging
E=/home/gabriele/upb-remote-evacuation-20261129; M=$E/upb-remote/hf_v3; P=$E/upb-pocket-tts; R=$E/upb-remote
RUNS=$E/worker-runtime/dgx2/runs; B11=$(ls -d $RUNS/B11-ta3-lora4000-2* | tail -1)/train/delta_004000.safetensors
MD=run/cum_tk3/models/ta_lora4000_B11; DR=run/cum_tk3/dry; SM=regression/cumulative3/smoke; mkdir -p $DR $SM
export UPB_TRIM_SILENCE=0.10,0.15
[ -d $MD ] || { timeout 1800 ./cpu.sh regression/cumulative/merge_delta.py $M $B11 $MD "Mixed23 + B11 lora4000 ($B11)" > $DR/merge.log 2>&1; echo merge rc=$?; }
for a in seqR seqN joint; do ./cpu.sh regression/cumulative/check_rows.py run/cum_tk3/$a > $DR/rows_$a.json 2>&1; echo rows $a rc=$?; done
for a in seqR seqN joint; do STIT_WORKERS=4 timeout 1800 bash jobs/stit_preflight.sh run/cum_tk3/$a $DR/stit_$a > $DR/stit_$a.log 2>&1; echo stit $a rc=$?; done
TW=(--twin-pair "h:ħ" --twin-languages kab --w-twin 5e-4 --twin-margin 6.0)
dry() { # name trainer model arm extra...
  local n=$1 tr=$2 md=$3 a=$4; shift 4
  timeout 3600 ./cpu.sh $tr --model-dir $md --pocket-root $P --plan run/cum_tk3/$a/plan.json --train-manifest run/cum_tk3/$a/train.jsonl \
    --arm lora --dry-run --device cpu --max-target-rows 24 --max-replay-rows 24 --batch-size 8 "$@" --out $DR/$n > $DR/$n.log 2>&1; echo dry $n rc=$?; }
dry seqR_kc regression/kab_contrast/train_r1_twin.py $MD seqR "${TW[@]}"
dry joint_kc regression/kab_contrast/train_r1_twin.py $M joint "${TW[@]}"
dry seqN_k2 fable-experiments/r1_acquisition/train_r1.py $MD seqN
dry joint_k2 fable-experiments/r1_acquisition/train_r1.py $M joint
timeout 3600 ./cpu.sh fable-experiments/p4_acquisition/generate_acquisition.py --model-dir $MD --pocket-root $P --phoneme-root $R --plan run/cum_tk3/seqR/plan.json \
  --eval-manifest run/cum_tk3/seqR/eval.jsonl --n-bins 4006 --max-items 1 --seed 11 --max-frames 60 --delta seqR=$DR/seqR_kc/delta_000002.safetensors --device cpu --out $DR/gen_cpu_seqR > $DR/gen_cpu_seqR.log 2>&1; echo gen seqR rc=$?
# EOS-refit path (only used if the Tamil selection is lora4000eh): dump 2 items on the merged model + dry delta, fit, delta, 1-item generation
( cd regression/short_utterance_20261202 && TA_FIRST=1 CUM3_MODEL_DIR=~/fable-upb-staging/$MD OMP_NUM_THREADS=6 timeout 2400 ~/fable-upb-staging/cpu.sh \
  ~/fable-upb-staging/regression/cumulative3/eos_dump_cum3.py ~/fable-upb-staging/$SM/eos cpu 0 1 2 ~/fable-upb-staging/$DR/seqR_kc/delta_000002.safetensors > ~/fable-upb-staging/$SM/eos_dump.log 2>&1 ); echo eosdump rc=$?
timeout 1800 ./cpu.sh regression/ta_eos/refit/eos_fit_copy.py $SM/eos $SM/fit 1e-3 > $SM/fit.log 2>&1; echo eosfit rc=$?
timeout 600 ./cpu.sh regression/cumulative3/make_delta_cum3.py $SM/fit $SM $DR/seqR_kc/delta_000002.safetensors 000002 > $SM/make_delta.log 2>&1; echo make_delta rc=$?
timeout 3600 ./cpu.sh fable-experiments/p4_acquisition/generate_acquisition.py --model-dir $MD --pocket-root $P --phoneme-root $R --plan run/cum_tk3/seqR/plan.json \
  --eval-manifest run/cum_tk3/seqR/eval.jsonl --n-bins 4006 --max-items 1 --seed 11 --max-frames 60 --delta seqReh=$SM/train/delta_000002.safetensors --device cpu --out $SM/gen_eh > $SM/gen_eh.log 2>&1; echo gen_eh rc=$?
echo ALL_DRY3_DONE
