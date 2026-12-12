#!/usr/bin/env bash
# Machine 1, CPU: parent-language preservation of cycle arms. For each ARM: fetch ARM/gen_pv from the peer if it was
# generated there, then the campaign's recognition stage unchanged (prepare_recognition_input.py + score_recognition.py,
# read from the campaign tree, hashes recorded; device cpu), then one table: phone error rate per language beside the
# real-speech floor and the generations at the frame cap. References: any "NAME=DIR" argument (a directory holding
# recognition.json and recognition_input.json, e.g. the parent's campaign readout).
# usage: preserve_score.sh ARM|NAME=DIR|NAME@GEN_DIR ...        (run inside tmux)
set -uo pipefail
S=$(cd "$(dirname "$0")/../../standalone" && pwd); . "$S/env.sh" || exit 2
X="$UPB_RUNTIME/exp/nc1"; PREP="$UPB_STAGE/regression/upb_native/prepare_recognition_input.py"; SCORE="$UPB_STAGE/fable-experiments/bin/score_recognition.py"
CTC=$(ls -d "$HOME"/upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/* | head -1); test -d "$CTC" || exit 2
DIRS=()
for ARG in "$@"; do
  if [[ "$ARG" == *=* ]]; then DIRS+=("$ARG"); continue; fi
  if [[ "$ARG" == *@* ]]; then ARM=${ARG%%@*}; G=${ARG#*@}; O="$(dirname "$G")/${ARM}_preserve"      # NAME@GEN_DIR: any generation in the evaluator's layout
  else ARM=$ARG; G="$X/$ARM/gen_pv"; O="$X/$ARM/preserve"; fi
  if [[ "$ARG" != *@* && ! -s "$G/results.json" ]] && ssh -o BatchMode=yes "$UPB_PEER_SSH" "test -s ~/upb-runtime/exp/nc1/$ARM/gen_pv/results.json" 2>/dev/null; then
    mkdir -p "$X/$ARM"; ssh -o BatchMode=yes "$UPB_PEER_SSH" "cd ~/upb-runtime/exp/nc1/$ARM && tar cf - gen_pv" | tar xf - -C "$X/$ARM" && echo "fetched $ARM gen_pv"
  fi
  [[ -s "$G/results.json" ]] || { echo "no preservation generation for $ARM"; continue; }
  if [[ ! -s "$O/recognition.json" ]]; then
    mkdir -p "$O"; sha256sum "$PREP" "$SCORE" "$G/results.json" > "$O/source_hashes.sha256"
    "$HOME/fable-upb-staging/cpu.sh" "$PREP" "$G/results.json" "$O/recognition_input.json" > "$O/prepare.log" 2>&1
    "$HOME/fable-upb-staging/cpu.sh" "$SCORE" --results "$O/recognition_input.json" --ctc-model-dir "$CTC" --out "$O/recognition.json" --device cpu --max-real-per 0.40 --reference-condition upb_true_cfg2 > "$O/recognition.log" 2>&1 || echo "recognition failed: $ARM"
  fi
  [[ -s "$O/recognition.json" ]] && DIRS+=("$ARM=$O")
done
python3 - "${DIRS[@]}" <<'PY'
import json, sys
rows = {}
for a in sys.argv[1:]:
    name, d = a.split("=", 1)
    r = json.load(open(f"{d}/recognition.json")); inp = json.load(open(f"{d}/recognition_input.json"))["records"]
    cap = {}
    for x in inp:
        c = cap.setdefault(x["language"], [0, 0]); c[1] += 1; c[0] += bool(x.get("hit_max_frames"))
    per = {}
    for key, v in r["by_condition_language"].items():
        per[key.split("|")[-1]] = v.get("per")
    rows[name] = (per, cap, {k: v.get("per") for k, v in r["real_speech_floor"].items()})
langs = sorted({l for per, _, _ in rows.values() for l in per})
print(f"{'':18}" + "".join(f"{l:>16}" for l in langs) + "   (phone error rate, generations at the cap / items)")
floor = next(iter(rows.values()))[2]
print(f"{'real floor':18}" + "".join(f"{floor.get(l, float('nan')):>16.3f}" for l in langs))
for name, (per, cap, _) in rows.items():
    print(f"{name:18}" + "".join(f"{(per.get(l) if per.get(l) is not None else float('nan')):>9.3f} {cap.get(l, [0, 0])[0]:>2}/{cap.get(l, [0, 0])[1]:<3}" for l in langs)
          + f"   cap total {sum(c[0] for c in cap.values())}/{sum(c[1] for c in cap.values())}")
PY
