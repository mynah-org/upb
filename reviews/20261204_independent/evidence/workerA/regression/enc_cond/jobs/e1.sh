#!/bin/bash
# E1 (lane 2): forward-only overlap-dependence diagnostic of the released UPB-23 encoders. $1 run dir.
# Pre-registered rule: docstring of regression/enc_cond/e1_overlap_diag.py. Reads only; writes into the run dir.
source /home/gabriele/fable-upb-staging/jobs/common.sh
RUN=$1; EC=/home/gabriele/fable-upb-staging/regression/enc_cond
cp $EC/e1_overlap_diag.py $RUN/
timeout 2700 $PY $EC/e1_overlap_diag.py --out $RUN --device cuda --per-lang ${PER_LANG:-10} --draws 2 2>&1 | tail -40
