#!/usr/bin/env bash
set -euo pipefail

# Bounded free-running readout for the UPB-native run. It reuses the existing
# CPE evaluator; the derived manifest uses explicit self prompts where available
# and independent same-speaker mates otherwise.
OUT=$1
LANE=$2
TRAIN_ID=$3
STEP=$4
REMOTE=/home/gabriele/upb-remote-evacuation-20261129
STAGE=/home/gabriele/fable-upb-staging
TRAIN="$REMOTE/worker-runtime/$LANE/runs/$TRAIN_ID/train"
MODEL="$STAGE/regression/upb_native/english24l"
PYTHON=/home/gabriele/mynah-s2s/.venv-v2/bin/python
EVAL=/home/gabriele/fable-upb-staging/cross-audit/neon-orig/exp2_contextual_factorized_encoder/bin/eval_cpe_free_running.py
CPE_ROOT=/home/gabriele/fable-upb-staging/cross-audit/neon-orig/exp2_contextual_factorized_encoder

mkdir -p "$OUT"
test -s "$TRAIN/checkpoint_$(printf '%06d' "$STEP").pt"
test -s "$TRAIN/cpe_checkpoint_$(printf '%06d' "$STEP").safetensors"
test -s "$TRAIN/cpe_config_$(printf '%06d' "$STEP").json"

MANIFEST="$OUT/eval_manifest.jsonl"
PATCHED_EVAL="$OUT/eval_cpe_free_running_selfprompt.py"
python3 - "$STAGE/data/mls23clean/test.jsonl" "$MANIFEST" <<'PY'
import json, sys
from collections import defaultdict
from pathlib import Path

src, dst = map(Path, sys.argv[1:])
rows = [json.loads(x) for x in src.read_text().splitlines() if x.strip()]
panel = {"en", "it", "hi", "xh", "yo", "sw", "cs", "rw"}
groups = defaultdict(list)
for row in rows:
    if row.get("language") in panel:
        groups[(row["language"], str(row["speaker"]))].append(row)
selected = []
for lang in sorted(panel):
    explicit = sorted((r for r in rows if r.get("language") == lang
                       and r.get("self_prompt") and r.get("prompt_audio")),
                      key=lambda r: r["filename"])
    if explicit:
        selected.extend(explicit[:2])
        continue
    candidates = sorted((g for (lg, _), g in groups.items() if lg == lang and len(g) >= 2),
                        key=lambda g: g[0]["filename"])
    if candidates:
        selected.append(candidates[0][0])
if len(selected) < 3:
    raise SystemExit(f"insufficient explicit/independent prompts: {len(selected)}")
dst.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected))
print(f"selected={len(selected)}")
PY

python3 - "$EVAL" "$PATCHED_EVAL" <<'PY'
import sys
from pathlib import Path

src, dst = map(Path, sys.argv[1:])
text = src.read_text()
needle = '''    for r in raw:\n        mates = sorted((m for m in by_spk[(str(r["language"]), str(r["speaker"]))] if m["filename"] != r["filename"]),\n                       key=lambda m: m["filename"])\n'''
replacement = '''    for r in raw:\n        if r.get("self_prompt") and r.get("prompt_audio"):\n            rows.append({**r, "prompt_filename": r["filename"]})\n            continue\n        mates = sorted((m for m in by_spk[(str(r["language"]), str(r["speaker"]))] if m["filename"] != r["filename"]),\n                       key=lambda m: m["filename"])\n'''
if needle not in text:
    raise SystemExit("evaluator patch anchor not found")
dst.write_text(text.replace(needle, replacement, 1))
PY
sha256sum "$PATCHED_EVAL" > "$OUT/evaluator_source.sha256"

printf '{"status":"RUNNING","parent_train":"%s","checkpoint_step":%s}\n' "$TRAIN_ID" "$STEP" > "$OUT/results.json"
$PYTHON - "$TRAIN/cpe_checkpoint_$(printf '%06d' "$STEP").safetensors" "$OUT/cpe_checkpoint.safetensors" <<'PY'
import sys
import safetensors.torch

src, dst = sys.argv[1:]
state = safetensors.torch.load_file(src)
if any(k.startswith("cpe.") for k in state):
    out = state
else:
    out = {f"cpe.{k}": v for k, v in state.items()}
safetensors.torch.save_file(out, dst)
PY
ln -sfn "$TRAIN/cpe_config_$(printf '%06d' "$STEP").json" "$OUT/cpe_config.json"

export HF_HOME=/home/gabriele/mynah-s2s/hf-v3
export PYTHONPATH="$CPE_ROOT:${PYTHONPATH:-}"
$PYTHON "$PATCHED_EVAL" \
  --model-dir "$MODEL" \
  --pocket-root "$REMOTE/upb-pocket-tts" \
  --phoneme-root "$REMOTE/upb-remote" \
  --run-dir "$OUT" \
  --manifest "$MANIFEST" \
  --out "$OUT" \
  --n-bins 4000 \
  --limit 0 \
  --seed 11 --seed 29 \
  --max-frames 240 \
  --device cuda
