#!/usr/bin/env bash
set -euo pipefail

# Corrected matched free-running readout for a full UPB-native checkpoint.
# Unlike the historical CPE-only runner, this overlays both flow_lm/model
# tensors and the UPB encoder before generating.  The parent checkpoint is
# never modified.  The input manifest is a small explicit intervention panel.

OUT=$1
LANE=$2
TRAIN_ID=$3
STEP=$4
MANIFEST=$5
REMOTE=/home/gabriele/upb-remote-evacuation-20261129
STAGE=/home/gabriele/fable-upb-staging
TRAIN="$REMOTE/worker-runtime/$LANE/runs/$TRAIN_ID/train"
MODEL="$STAGE/regression/upb_native/english24l"
PYTHON=/home/gabriele/mynah-s2s/.venv-v2/bin/python
EVAL="$STAGE/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder/bin/eval_cpe_free_running.py"
CPE_ROOT="$STAGE/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder"
FULL="$TRAIN/checkpoint_$(printf '%06d' "$STEP").pt"
CPE="$TRAIN/cpe_checkpoint_$(printf '%06d' "$STEP").safetensors"
CPE_CFG="$TRAIN/cpe_config_$(printf '%06d' "$STEP").json"

mkdir -p "$OUT"
test -s "$FULL"; test -s "$CPE"; test -s "$CPE_CFG"; test -s "$MANIFEST"
cp "$MANIFEST" "$OUT/eval_manifest.jsonl"
sha256sum "$FULL" "$CPE" "$CPE_CFG" "$MANIFEST" > "$OUT/input_sha256sums.txt"
# The existing evaluator reads run_meta before it emits its own results.  Keep
# this placeholder deliberately small; the final evaluator result replaces it.
printf '{"status":"RUNNING","parent_train":"%s","checkpoint_step":%s}\n' "$TRAIN_ID" "$STEP" > "$OUT/results.json"

PATCHED="$OUT/eval_cpe_free_running_full_checkpoint.py"
python3 - "$EVAL" "$PATCHED" <<'PY'
import sys
from pathlib import Path

src, dst = map(Path, sys.argv[1:])
text = src.read_text(encoding="utf-8")
text = text.replace(
    '    ap.add_argument("--device", default="cuda")',
    '    ap.add_argument("--device", default="cuda")\n'
    '    ap.add_argument("--full-checkpoint", type=Path, required=True)',
)
text = text.replace(
    '    state = safetensors.torch.load_file(str(args.run_dir / "cpe_checkpoint.safetensors"))\n'
    '    cpe = ContextualPhoneticEncoder.from_export(cpe_cfg, state).to(args.device).eval()',
    '    state = safetensors.torch.load_file(str(args.run_dir / "cpe_checkpoint.safetensors"))\n'
    '    full = torch.load(args.full_checkpoint, map_location="cpu", weights_only=False)\n'
    '    model_state = {k.removeprefix("flow_lm."): v for k, v in full["model"].items() if k.startswith("flow_lm.")}\n'
    '    if len(model_state) == 0:\n'
    '        raise RuntimeError("full checkpoint has no flow_lm/model tensors")\n'
    '    cpe = ContextualPhoneticEncoder.from_export(cpe_cfg, state).to(args.device).eval()',
)
text = text.replace(
    '        if install_layers:\n'
    '            own = tts.flow.transformer.state_dict()',
    '        if install_layers:\n'
    '            tts.flow.load_state_dict(model_state, strict=True)\n'
    '            own = tts.flow.transformer.state_dict()',
)
text = text.replace(
    '        "run_dir": str(args.run_dir.resolve()),',
    '        "run_dir": str(args.run_dir.resolve()),\n'
    '        "full_checkpoint": str(args.full_checkpoint.resolve()),\n'
    '        "full_checkpoint_sha256": sha256(args.full_checkpoint),',
)
dst.write_text(text, encoding="utf-8")
PY
sha256sum "$PATCHED" > "$OUT/evaluator_source.sha256"

$PYTHON - "$CPE" "$OUT/cpe_checkpoint.safetensors" <<'PY'
import sys
import safetensors.torch

src, dst = sys.argv[1:]
state = safetensors.torch.load_file(src)
out = state if any(k.startswith("cpe.") for k in state) else {f"cpe.{k}": v for k, v in state.items()}
safetensors.torch.save_file(out, dst)
PY
cp "$CPE_CFG" "$OUT/cpe_config.json"

export HF_HOME=/home/gabriele/mynah-s2s/hf-v3
export PYTHONPATH="$CPE_ROOT:${PYTHONPATH:-}"
$PYTHON "$PATCHED" \
  --model-dir "$MODEL" \
  --pocket-root "$REMOTE/upb-pocket-tts" \
  --phoneme-root "$REMOTE/upb-remote" \
  --run-dir "$OUT" \
  --manifest "$OUT/eval_manifest.jsonl" \
  --out "$OUT" \
  --full-checkpoint "$FULL" \
  --n-bins 4000 \
  --limit 0 \
  --seed 11 --seed 29 \
  --max-frames 240 \
  --device cuda
