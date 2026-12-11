#!/usr/bin/env bash
set -euo pipefail

# Prepared retry only. Do not run this file until the queue owner authorizes the
# DGX1 retry. The output is a new sibling, so C01 partial WAV/PT files remain
# preserved and are not treated as a complete scientific artifact.
: "${UPB_RESEARCH_ROOT:?set UPB_RESEARCH_ROOT}"
: "${UPB_RUNTIME_ROOT:?set UPB_RUNTIME_ROOT}"
: "${UPB_DGX1_RUNTIME:?set UPB_DGX1_RUNTIME}"

RETRY_ROOT="$UPB_DGX1_RUNTIME/runs/C01-neon-exp1-contrastive-oracle-serialization-retry-v2"

exec env CUDA_VISIBLE_DEVICES=0 python3 \
  "$UPB_RUNTIME_ROOT/shared/agentA_neon_fable/neon-experiments/exp1_contrastive_cfg_and_onpolicy/bin/run_contrastive_cfg_oracle.py" \
  --model-dir "$UPB_RESEARCH_ROOT/hf_v3" \
  --pocket-root /home/gabriele/mynah-s2s/third_party/xproj/pocket-tts \
  --phoneme-root "$UPB_RESEARCH_ROOT" \
  --voice alba_casual "$UPB_RESEARCH_ROOT/voices/alba-mackenna/casual.wav" \
  --voice alba_announcer "$UPB_RESEARCH_ROOT/voices/alba-mackenna/announcer.wav" \
  --contrasts es_rhotic,cs_r_caron,it_gemination,stop_voicing \
  --splits train,heldout \
  --gammas -0.75,0.0,0.5,1.0,1.5 \
  --random-dir-gamma 1.0 \
  --eos-source pos_cfg \
  --seed 11 --seed 29 --seed 47 --seed 73 \
  --out "$RETRY_ROOT/exp1a_oracle"
