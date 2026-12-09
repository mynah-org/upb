#!/bin/bash
# controlled voice-prompt intervention on CPU (no GPU): Mixed23, UPB-23, UPB-7 on prompts A/B/C/D
source "$(dirname "$0")/common.sh"; set +e
N=/home/gabriele/fable-upb-staging/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder
T=/home/gabriele/fable-upb-staging/run/prompt_test; C="/home/gabriele/fable-upb-staging/cpu.sh"
$C $X/upb_prototype/upb_tts.py --model-dir $M --pocket-root $P --phoneme-root $R --cpe-package $N --cpe $(ls -d $RUNS/C3-cpe23-full-factorized-2* | tail -1)/enc \
  --sentences $T/sentences.jsonl --out $T/gen23 > $T/gen23.log 2>&1
$C $X/bin/audio_audit.py --samples $T/gen23 --sentences $T/sentences.jsonl --out $T/audit23 >> $T/gen23.log 2>&1
echo STAGE1_DONE
$C $X/upb_prototype/upb_tts.py --model-dir $M --pocket-root $P --phoneme-root $R --cpe-package $N --cpe $(ls -d $RUNS/C2-cpe7-full-factorized-2* | tail -1) \
  --variants upb --sentences $T/sentences.jsonl --out $T/gen7 > $T/gen7.log 2>&1
$C $X/bin/audio_audit.py --samples $T/gen7 --sentences $T/sentences.jsonl --out $T/audit7 >> $T/gen7.log 2>&1
echo ALL_DONE
