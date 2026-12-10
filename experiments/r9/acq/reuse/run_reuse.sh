#!/usr/bin/env bash
# Reuse decomposition of ONE checkpoint (inference only): 8 generations = 12 cells of text x voice x language id,
# seed 11, cfg 2, pinned evaluator and the standard scorers (Kabyle probes for Kabyle text, the host-pair scorer
# for host text). Generation is resumable per cell: a cell whose results.json exists is not generated again.
# usage: run_reuse.sh OUT CHECKPOINT LABEL raw|ema
set -euo pipefail
OUT=${1:?}; CKPT=${2:?}; LABEL=${3:?}; W=${4:?}
STAGE=/home/gabriele/fable-upb-staging
R9=$STAGE/regression/upb_native_r9; V2=$R9/v2; ACQ=$R9/acq; PAN=$R9/panels/acq_reuse
REMOTE=/home/gabriele/upb-remote-evacuation-20261129
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
export HF_HOME=/home/gabriele/mynah-s2s/hf-v3
test -s "$CKPT"; test -s "$PAN/design.json"; mkdir -p "$OUT"
sha256sum "$PAN"/*.jsonl "$PAN/design.json" "$V2/eval_upb_native.py" "$ACQ/reuse/run_reuse.sh" "$CKPT" > "$OUT/source_hashes.sha256"
gen() { # CELL modes...
  local cell=$1; shift
  [[ -s "$OUT/$cell/results.json" ]] && return 0
  rm -rf "$OUT/$cell.partial"; mkdir -p "$OUT/$cell.partial"
  "$PY" "$V2/eval_upb_native.py" --checkpoint "$CKPT" --model-dir "$STAGE/regression/upb_native/english24l" \
    --pocket-root "$REMOTE/upb-pocket-tts" --phoneme-root "$REMOTE/upb-remote" --manifest "$PAN/$cell.jsonl" --out "$OUT/$cell.partial" \
    --seed 11 --cfg 2.0 --unknown-language null --min-seconds 0 --max-seconds 30 --weights "$W" "$@"
  mv "$OUT/$cell.partial" "$OUT/$cell"
}
fixlang() { # FILE K|H : scorers see the true language of the text, whatever language id was requested
  python3 - "$1" "$2" "$PAN/design.json" <<'PY'
import json, sys
p, kind, design = sys.argv[1:4]
true = json.load(open(design))["true_language"][kind]
d = json.load(open(p))
for key in ("records", "references"):
    for r in d.get(key, []):
        r["language"] = true.get(r.get("filename") or r.get("text_id"), r["language"])
json.dump(d, open(p, "w"), ensure_ascii=False)
PY
}
kscore() { # CELL MODE
  local cell=$1 mode=$2 tag="$1.$2"
  python3 "$ACQ/acq_convert.py" kab "$OUT/$cell/results.json" "$OUT/$cell/probe_input_$mode.json" "$LABEL" "upb_${mode}_cfg2" > /dev/null
  fixlang "$OUT/$cell/probe_input_$mode.json" K
  ( timeout 7200 "$STAGE/cpu.sh" "$STAGE/regression/kab_acq/kab_probe_score.py" "$OUT/$cell/probe_input_$mode.json" "$OUT/probe_$tag.json" \
      --manifest "$STAGE/run/kab1b/kab_train.jsonl" --manifest "$STAGE/run/kab1b/kab_eval.jsonl" --tokens-out "$OUT/tokens_$tag.jsonl" \
      > "$OUT/probe_$tag.log" 2>&1; echo $? > "$OUT/rc_$tag" ) &
}
hscore() { # CELL MODE
  local cell=$1 mode=$2 tag="$1.$2"
  python3 "$ACQ/acq_convert.py" h1 "$OUT/$cell/results.json" "$OUT/$cell/h1_input_$mode.json" "$LABEL" "upb_${mode}_cfg2" "$tag" > /dev/null
  fixlang "$OUT/$cell/h1_input_$mode.json" H
  ( timeout 7200 "$STAGE/cpu.sh" "$STAGE/regression/reuse_h1/h1_score.py" "$STAGE/regression/reuse_h1kv/items_x.json" \
      "$OUT/$cell/h1_input_$mode.json" "$OUT/h1_$tag.json" > "$OUT/h1_$tag.log" 2>&1; echo $? > "$OUT/rc_$tag" ) &
}
T0=$(date +%s); stamp() { echo "$1 $(( $(date +%s) - T0 ))" >> "$OUT/stage_seconds.txt"; }
for cell in K_KV K_HV; do gen $cell --lang-mode true --lang-mode null; kscore $cell true; kscore $cell null; stamp $cell; done
for cell in K_KV_Lhost K_HV_Lhost; do gen $cell --lang-mode true; kscore $cell true; stamp $cell; done
for cell in H_HV H_KV; do gen $cell --lang-mode true --lang-mode null; hscore $cell true; hscore $cell null; stamp $cell; done
for cell in H_HV_Lkab H_KV_Lkab; do gen $cell --lang-mode true; hscore $cell true; stamp $cell; done
wait; stamp scorers_done
python3 - "$OUT" "$LABEL" "$CKPT" "$W" <<'PY'
import glob, json, os, sys
out, label, ckpt, w = sys.argv[1:5]
rcs = {os.path.basename(f)[3:]: open(f).read().strip() for f in sorted(glob.glob(f"{out}/rc_*"))}
ok = len(rcs) == 12 and all(v == "0" for v in rcs.values())
json.dump({"status": "COMPLETE" if ok else "SCORING_FAILED", "label": label, "checkpoint": ckpt, "weights": w, "scorer_rc": rcs},
          open(f"{out}/results.json", "w"), indent=1)
print(open(f"{out}/results.json").read())
sys.exit(0 if ok else 4)
PY
