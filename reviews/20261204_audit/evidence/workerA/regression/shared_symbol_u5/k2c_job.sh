#!/bin/bash
# K2-clean (roadmap U5, clean-prompt re-run of the K2 controllability benchmark). The same evaluator and scorer as
# jobs/cpe_eval2.sh (eval_cpe_heldout.py --probe --allow-shared-readers, seeds 11 + 12; score_recognition +
# reaggregate_recognition with reference model teacher), on data/ctrl/<sub> rows re-prompted with an INDEPENDENT recording
# of the same speaker (k2c_build.py), then k2c_compare.py against the original K2 run (same languages, same per-language
# item cap). $1 run dir, $2 sub (s_to_ʃ | l_to_r | ...), $3 want, $4 avoid, $5 ITEMS (gives the original per-language cap),
# $6 original K2 run dir. Outputs regression/night/K2C_<sub>.{txt,json}; refuses to overwrite.
# SMOKE=1: DEVICE=cpu, 2 items per role, 40 frames, outputs under the run dir.
source /home/gabriele/fable-upb-staging/jobs/common.sh; set +e
S=/home/gabriele/fable-upb-staging; U5=$S/regression/shared_symbol_u5; N=$S/regression/night
RUN=$1; SUB=$2; WANT=$3; AVOID=$4; ITEMS=$5; ORIG=$6; DEV=${DEVICE:-cuda}; O=$RUN/cpe; mkdir -p $RUN; T0=$(date +%s)
XF=""; [ -n "${SMOKE:-}" ] && { N=$RUN/night; ITEMS=2; XF="--max-frames 40"; }
mkdir -p $N
res() { python3 -c "import json,sys;json.dump({'status':sys.argv[1],'note':sys.argv[2]},open('$RUN/results.json','w'),indent=1)" "$1" "$2"; exit 0; }
DATA=$U5/k2clean/$SUB; UPB=$S/checkpoints/20261201/bundles/UPB-23-seed1
for f in $DATA/test.jsonl $DATA/train.jsonl $UPB/cpe_checkpoint.safetensors $ORIG/cpe/recognition.json $U5/k2c_compare.py $U5/PREREG_K2C_20261204.md; do [ -s $f ] || res PREFLIGHT_FAILED "missing $f"; done
for f in $N/K2C_$SUB.txt $N/K2C_$SUB.json; do [ -e $f ] && res PREFLIGHT_FAILED "output_exists $f"; done
$PY $X/p5_composition/eval_cpe_heldout.py --model-dir $M --pocket-root $P --phoneme-root $R \
  --cpe-package $S/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder \
  --arm upb23_s1=$UPB --holdout "$WANT" --neighbour "$AVOID" --train-manifest $DATA/train.jsonl --eval-manifest $DATA/test.jsonl \
  --max-items $ITEMS --allow-shared-readers --probe --seed 11 --seed 12 --n-bins 4006 --device $DEV $XF --out $O > $RUN/gen.log 2>&1 || res INCONCLUSIVE "generation rc $?"
T1=$(date +%s)
$PY $X/bin/score_recognition.py --results $O/results.json --ctc-model-dir $CTC --reference-model teacher --device $DEV --out $O/per.json > $RUN/score.log 2>&1
$PY $X/bin/reaggregate_recognition.py --per $O/per.json --reference-model teacher --out $O/recognition.json >> $RUN/score.log 2>&1
[ -s $O/recognition.json ] || res INCONCLUSIVE "scoring failed"
python3 $U5/k2c_compare.py $ORIG/cpe/recognition.json $O/recognition.json $DATA/../audit.json $SUB $N/K2C_$SUB > $RUN/compare.log 2>&1
grep -q K2C_DONE $RUN/compare.log || res INCONCLUSIVE "compare failed"
T2=$(date +%s)
python3 -c "
import json
o = json.load(open('$N/K2C_$SUB.json'))
json.dump({'status': 'COMPLETE', 'readings': o['readings'], 'gen_wall_s': $T1 - $T0, 'job_wall_s': $T2 - $T0, 'outputs': ['$N/K2C_$SUB.txt', '$N/K2C_$SUB.json', '$O/recognition.json']},
          open('$RUN/results.json', 'w'), indent=1, ensure_ascii=False)"
echo JOB_DONE
