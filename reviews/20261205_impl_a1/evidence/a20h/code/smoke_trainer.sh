#!/bin/bash
# A20H CPU trainer smoke: 2 steps on the HO preflight rows, held teacher, KR2/U3 recipe flags (as a20_realign.sh).
# (a) original train_cpe_distill.py vs the A20H copy, arm contextual_factorized: checkpoints must be bitwise equal (code-path identity);
# (b) hybrid_pharyngeal and hybrid_pharyngeal_perm 2 steps each (gradient contract, export, hybrid_config.json).
set +e
S=/home/gabriele/fable-upb-staging; W=$S/regression/weekend2_dgx1/a20h; O=$W/smoke; P=/home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts
N=$S/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder
T=$S/checkpoints/weekend_a20/hf_v3_a20_held1500; PF=$S/regression/holdout_u3/data_preflight/ho; INIT=$S/checkpoints/20261201/bundles/UPB-23-seed1
export UPB_TRIM_SILENCE=0.10,0.15
COMMON=(--model-dir $T --pocket-root $P --holdout-segments "ðˤ,ðˤː" --stress-mode attach --d-enc 256 --lang-dropout 0.4 --distill-layers 4,12 --w-z 1.0 --w-layers 0.5
  --w-flow 0.25 --w-eos 0.1 --batch-size 8 --lr-cpe 3e-4 --warmup 100 --max-seconds 20.0 --prompt-seconds 5.0 --seed 20261201 --eval-seed 424242
  --feature-version 1 --init-from $INIT --device cpu --train-manifest $PF/train.jsonl --dev-manifest $PF/dev.jsonl --steps 2 --eval-every 1000)
$S/cpu.sh $N/bin/train_cpe_distill.py --arm contextual_factorized "${COMMON[@]}" --out $O/orig_fac > $O/orig_fac.log 2>&1; echo "orig rc $?"
$S/cpu.sh $W/train_cpe_hybrid.py --arm contextual_factorized "${COMMON[@]}" --out $O/copy_fac > $O/copy_fac.log 2>&1; echo "copy rc $?"
cmp $O/orig_fac/cpe_checkpoint.safetensors $O/copy_fac/cpe_checkpoint.safetensors && echo "FACTORISED_CODEPATH_BITWISE_IDENTICAL" || echo "FACTORISED_CODEPATH_DIFFERS"
for a in hybrid_pharyngeal hybrid_pharyngeal_perm; do
  $S/cpu.sh $W/train_cpe_hybrid.py --arm $a "${COMMON[@]}" --out $O/$a > $O/$a.log 2>&1; echo "$a rc $?"
  python3 -c "import json;r=json.load(open(\"$O/$a/results.json\"));print(\"$a\", r[\"status\"], r[\"cpe_parameters\"], r[\"total_trainable_parameters\"], r[\"hybrid\"])"
done
echo SMOKE_DONE
