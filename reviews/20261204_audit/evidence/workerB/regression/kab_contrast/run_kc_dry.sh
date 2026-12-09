#!/bin/bash
# KC CPU dry runs (sequential): reference train_r1.py, twin copy with w=0 (must match the reference at step 1),
# twin copy with the run arguments (w 5e-4, margin 6). 24 + 24 rows, as the earlier dry runs.
cd ~/fable-upb-staging; K=regression/kab_contrast
E=/home/gabriele/upb-remote-evacuation-20261129; M=$E/upb-remote/hf_v3; P=$E/upb-pocket-tts
A=(--model-dir $M --pocket-root $P --plan run/kab1c/plan.json --train-manifest run/kab1c/train.jsonl --arm lora --dry-run --device cpu --max-target-rows 24 --max-replay-rows 24 --batch-size 8)
export UPB_TRIM_SILENCE=0.10,0.15
timeout 3600 ./cpu.sh fable-experiments/r1_acquisition/train_r1.py "${A[@]}" --out $K/dry_ref > $K/dry_ref.log 2>&1; echo ref rc=$?
timeout 3600 ./cpu.sh $K/train_r1_twin.py "${A[@]}" --w-twin 0 --out $K/dry_w0 > $K/dry_w0.log 2>&1; echo w0 rc=$?
timeout 3600 ./cpu.sh $K/train_r1_twin.py "${A[@]}" --twin-pair "h:ħ" --twin-languages kab --w-twin 5e-4 --twin-margin 6.0 --out $K/dry_tw > $K/dry_tw.log 2>&1; echo tw rc=$?
echo ALL_KC_DRY_DONE
