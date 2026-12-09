#!/bin/bash
# Neon exp3a: guidance placement (hidden state vs velocity) x EOS conditioning x flow steps, on the Mixed23 backbone; $1 run dir; env CASES (4), CONTRASTS, DEV, PYRUN
source "$(dirname "$0")/common.sh"
N=/home/gabriele/fable-upb-staging/cross-audit/audit/neon/neon-experiments-fixed/exp3a_velocity_cfg
V=$R/voices/alba-mackenna
${PYRUN:-$PY} $N/bin/run_velocity_cfg_factorial.py --model-dir $M --pocket-root $P --phoneme-root $R --voice alba_casual $V/casual.wav --voice alba_announcer $V/announcer.wav \
  --contrasts ${CONTRASTS:-es_rhotic,cs_r_caron,it_gemination,stop_voicing} --max-cases ${CASES:-4} --seed 11 --seed 29 --contrastive-steps 2 --out $1 --device ${DEV:-cuda} 2>&1 | grep -v Warn | tail -15
ls $1 | head -20
