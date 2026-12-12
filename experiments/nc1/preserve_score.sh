#!/usr/bin/env bash
# Machine 1, CPU: parent-language preservation of cycle arms. For each ARM: fetch ARM/gen_pv from the peer if it was
# generated there, then the campaign's recognition stage unchanged (prepare_recognition_input.py + score_recognition.py,
# read from the campaign tree, hashes recorded; device cpu), then one table: phone error rate per language beside the
# real-speech floor and the generations at the frame cap. References: any "NAME=DIR" argument (a directory holding
# recognition.json and recognition_input.json, e.g. the parent's campaign readout).
# usage: preserve_score.sh ARM|NAME=DIR|NAME@GEN_DIR ...        (run inside tmux)
set -uo pipefail
S=$(cd "$(dirname "$0")/../../standalone" && pwd); . "$S/env.sh" || exit 2
X="$UPB_RUNTIME/exp/nc1"; . "$(dirname "$0")/fetch.sh"; COND=${UPB_PRESERVE_CONDITION:-upb_true_cfg2}; PREP="$UPB_STAGE/regression/upb_native/prepare_recognition_input.py"; SCORE="$UPB_STAGE/fable-experiments/bin/score_recognition.py"
CTC=$(ls -d "$HOME"/upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/* | head -1); test -d "$CTC" || exit 2
DIRS=()
for ARG in "$@"; do
  if [[ "$ARG" == *=* ]]; then DIRS+=("$ARG"); continue; fi
  if [[ "$ARG" == *@* ]]; then ARM=${ARG%%@*}; G=${ARG#*@}; O="$(dirname "$G")/${ARM}_preserve"      # NAME@GEN_DIR: any generation in the evaluator's layout
  else ARM=$ARG; G="$X/$ARM/gen_pv"; O="$X/$ARM/preserve"; fi
  if [[ "$ARG" != *@* && ! -s "$G/results.json" ]]; then upb_fetch "$ARM" gen_pv; fi
  [[ -s "$G/results.json" ]] || { echo "no preservation generation for $ARM"; continue; }
  if [[ ! -s "$O/recognition.json" ]]; then
    mkdir -p "$O"; sha256sum "$PREP" "$SCORE" "$G/results.json" > "$O/source_hashes.sha256"
    "$HOME/fable-upb-staging/cpu.sh" "$PREP" "$G/results.json" "$O/recognition_input.json" > "$O/prepare.log" 2>&1 || { echo "preparation failed: $ARM (see $O/prepare.log)"; continue; }
    "$HOME/fable-upb-staging/cpu.sh" "$SCORE" --results "$O/recognition_input.json" --ctc-model-dir "$CTC" --out "$O/recognition.json" --device cpu --max-real-per 0.40 --reference-condition upb_true_cfg2 > "$O/recognition.log" 2>&1 || echo "recognition failed: $ARM"
  fi
  [[ -s "$O/recognition.json" ]] && DIRS+=("$ARM=$O")
done
if (( ${#DIRS[@]} == 0 )); then echo "nothing to report: no scored generation"; exit 4; fi
python3 - "$COND" "${DIRS[@]}" <<'PY'
import json, sys
cond = sys.argv.pop(1)      # ONE condition is tabled: a readout with several (guidance values, text baselines) would otherwise mix them
rows = {}
for a in sys.argv[1:]:
    name, d = a.split("=", 1)
    r = json.load(open(f"{d}/recognition.json")); inp = json.load(open(f"{d}/recognition_input.json"))["records"]
    cap = {}
    for x in inp:
        if x.get("condition", cond) != cond:
            continue
        c = cap.setdefault(x["language"], [0, 0]); c[1] += 1; c[0] += bool(x.get("hit_max_frames"))
    per = {}
    for key, v in r["by_condition_language"].items():
        if "|" in key and key.rsplit("|", 1)[0] != cond:
            continue
        per[key.split("|")[-1]] = v.get("per")
    if not per:
        print(f"{name}: no row of condition {cond} (conditions present: {sorted({k.rsplit('|', 1)[0] for k in r['by_condition_language']})})"); continue
    rows[name] = (per, cap, {k: v.get("per") for k, v in r["real_speech_floor"].items()})
langs = sorted({l for per, _, _ in rows.values() for l in per})
print(f"{'':18}" + "".join(f"{l:>16}" for l in langs) + "   (phone error rate, generations at the cap / items)")
if not rows:
    raise SystemExit("nothing to report")
num = lambda v: float("nan") if v is None else v  # noqa: E731
floor = {}
for name, (_, _, fl) in rows.items():      # the floor is each readout's own; one line is printed, differences are named
    for l, v in fl.items():
        if v is None:
            continue
        if l in floor and abs(floor[l] - v) > 0.01:
            print(f"NOTE: real-speech floor of {l} differs between readouts ({floor[l]:.3f} / {v:.3f} in {name}): rows are not on one panel")
        floor.setdefault(l, v)
print(f"{'real floor':18}" + "".join(f"{num(floor.get(l)):>16.3f}" for l in langs))
for name, (per, cap, _) in rows.items():
    print(f"{name:18}" + "".join(f"{(per.get(l) if per.get(l) is not None else float('nan')):>9.3f} {cap.get(l, [0, 0])[0]:>2}/{cap.get(l, [0, 0])[1]:<3}" for l in langs)
          + f"   cap total {sum(c[0] for c in cap.values())}/{sum(c[1] for c in cap.values())}")
PY
