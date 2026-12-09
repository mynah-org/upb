#!/bin/bash
# STIT generation manifest + audio observations for an evaluation run (CPU). usage: stit_prep.sh RUN_DIR EVAL_MANIFEST OUT_DIR
set -e
S=~/fable-upb-staging; RUN=$1; MAN=$2; O=$3; mkdir -p $O
[ -s $O/gen.jsonl ] || $S/cpu.sh $S/regression/contract_audit/b3_to_stit.py $RUN $MAN $O
[ -s $O/obs_audio.jsonl ] || $S/cpu.sh ~/stit-integration/stit_cli.py observe-audio $O/gen.jsonl --obs-out $O/obs_audio.jsonl --out $O/obs_audio_report.json --quiet || true
echo STIT_PREP_DONE $O
