#!/usr/bin/env bash
set -euo pipefail

# Prepared only. Do not run while B43 is active. This file is the command to
# report to the queue owner after the dependency gate is COMPLETE/PASS.
: "${UPB_RESEARCH_ROOT:?set UPB_RESEARCH_ROOT}"
: "${UPB_RUNTIME_ROOT:?set UPB_RUNTIME_ROOT}"
: "${UPB_POCKET_ROOT:?set UPB_POCKET_ROOT}"

test -f "$UPB_RUNTIME_ROOT/shared/agentA_neon_fable/preflight.json"
python3 - "$UPB_RUNTIME_ROOT/shared/agentA_neon_fable/preflight.json" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
d = json.loads(p.read_text())
if d.get("status") != "PASS":
    raise SystemExit(f"preflight is not PASS: {d.get('status')}")
PY

exec env CUDA_VISIBLE_DEVICES=0 python3 \
  "$UPB_RUNTIME_ROOT/shared/agentA_neon_fable/neon_exp1/bin/run_contrastive_cfg_oracle.py" \
  --model-dir "$UPB_RESEARCH_ROOT/hf_v3" \
  --pocket-root "$UPB_POCKET_ROOT" \
  --phoneme-root "$UPB_RESEARCH_ROOT" \
  --voice es_spk1 "$UPB_RESEARCH_ROOT/voices/alba-mackenna/casual.wav" \
  --voice it_spk1 "$UPB_RESEARCH_ROOT/voices/alba-mackenna/announcer.wav" \
  --contrasts es_rhotic \
  --splits train,heldout \
  --gammas -0.75,0.0,0.5,1.0 \
  --random-dir-gamma 1.0 \
  --eos-source pos_cfg \
  --seed 11 --seed 29 \
  --out "$UPB_RUNTIME_ROOT/shared/agentA_neon_fable/exp1a_oracle"
