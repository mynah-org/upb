#!/bin/bash
# CPU replica of the ta2_eval.sh path on kab1b: generation (base only, 1 item per role, 60 frames) + the three
# scoring scripts of common.sh score() with --device cpu. Writes only under regression/kab_acq/gen_cpu_test.
E=/home/gabriele/upb-remote-evacuation-20261129; R=$E/upb-remote; M=$R/hf_v3; P=$E/upb-pocket-tts
X=/home/gabriele/fable-upb-staging/fable-experiments; C=/home/gabriele/fable-upb-staging/cpu.sh
CTC=$(ls -d $R/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/* | head -1)
B=/home/gabriele/fable-upb-staging/run/kab1b; O=/home/gabriele/fable-upb-staging/regression/kab_acq/gen_cpu_test
mkdir -p $O; echo "CTC=$CTC"
$C $X/p4_acquisition/generate_acquisition.py --model-dir $M --pocket-root $P --phoneme-root $R --plan $B/plan.json \
  --eval-manifest $B/eval.jsonl --n-bins 4006 --max-items 1 --seed 11 --max-frames 60 --device cpu --out $O/gen; echo "GEN rc=$?"
$C $X/bin/score_recognition.py --results $O/gen/results.json --ctc-model-dir $CTC --reference-model base --device cpu --out $O/gen/per.json; echo "SCORE rc=$?"
$C $X/bin/reaggregate_recognition.py --per $O/gen/per.json --reference-model base --out $O/gen/recognition.json; echo "REAGG rc=$?"
$C $X/r1_acquisition/preservation.py --results $O/gen/results.json --reference-model base --out $O/gen/preservation.json; echo "PRES rc=$?"
