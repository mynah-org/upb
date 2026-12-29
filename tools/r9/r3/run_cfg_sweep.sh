#!/usr/bin/env bash
# Bounded guidance sweep on recovered historical checkpoints of one arm (cfg 1.25, 1.5, 1.75; cfg 1 and 2 come
# from the recovery readouts: same panel, prompts and seeds). Selection is made on the worker, by a rule fixed
# before any sweep number exists:
#   (a) the checkpoint with the lowest mean PER (valid languages, true language) at its better of cfg 1 / cfg 2;
#   (b) the latest ORIG checkpoint with a complete readout, if different from (a).
# (a) is the candidate for listening and reuse; (b) shows whether the guidance optimum moved with training.
# Two milestones do not make a trend: the per-checkpoint cfg 1 / cfg 2 table of ALL recovered checkpoints is
# written next to the sweep so the sweep is read against the whole series.
# usage: run_cfg_sweep.sh RUN_DIR ARM(B|C) LANE
set -euo pipefail
RUN=${1:?}; ARM=${2:?}; LANE=${3:?}
STAGE=/home/gabriele/fable-upb-staging; R9=$STAGE/regression/upb_native_r9
RUNS=/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/$LANE/runs
OUT=$R9/runs/CFGSWEEP/$ARM
mkdir -p "$RUN" "$OUT"
SPECS=()
for k in ORIG-1K ORIG-2K ORIG-4K ORIG-6K ORIG-8K LRFORK-CUM4K LRFORK-CUM6K; do
  d=""
  for c in $(ls -d "$RUNS"/R9-RECOVER-"$ARM"-"$k"-2* 2>/dev/null); do
    [[ -s "$c/recognition.json" && -s "$c/results.json" ]] && d=$c
  done
  [[ -n "$d" ]] && SPECS+=("$k=$d")
done
[[ ${#SPECS[@]} -ge 1 ]] || { printf '{"status":"NO_READOUT"}\n' > "$RUN/results.json"; exit 0; }
python3 "$R9/v2/summarize_evals.py" "$OUT/series" --flags "$STAGE/data/r9pool7s/heldout_sentence_flags.json" "${SPECS[@]}" > /dev/null
python3 - "$OUT" "${SPECS[@]}" > "$OUT/selection.json" <<'PY'
import json, sys
out, specs = sys.argv[1], dict(s.split("=", 1) for s in sys.argv[2:])
rows = [r for r in json.load(open(out + "/series.json")) if not r.get("missing")]
per = {}
for r in rows:
    if r["condition"] in ("upb_true_cfg1", "upb_true_cfg2") and r.get("mean_valid_per") is not None:
        per.setdefault(r["label"], {})[r["condition"][-4:]] = r["mean_valid_per"]
full = {k: v for k, v in per.items() if len(v) == 2}
best = min(full, key=lambda k: min(full[k].values())) if full else None
orig = sorted((k for k in full if k.startswith("ORIG-")), key=lambda k: int(k[5:-1]))
chosen = [k for k in dict.fromkeys([best] + orig[-1:]) if k]
sel = []
for k in chosen:
    res = json.load(open(specs[k] + "/results.json"))
    sel.append({"label": k, "checkpoint": res["checkpoint"], "step": json.load(open(specs[k] + "/gen/results.json"))["checkpoint_step"],
                "cfg1": full[k]["cfg1"], "cfg2": full[k]["cfg2"]})
print(json.dumps({"series": per, "selected": sel, "rule": "best at its better cfg; latest ORIG if different"}, indent=1))
PY
n=0
while read -r label ckpt step; do
  STABLE_OUT="$OUT/$label" REFERENCE_CONDITION=upb_true_cfg1.5 bash "$R9/r3/run_eval.sh" "$RUN/$label" "$ckpt" \
    "$R9/panels/panel_test8.jsonl" --seed 11 --seed 29 --cfg 1.25 --cfg 1.5 --cfg 1.75 --lang-mode true \
    --unknown-language null --expect-step "$step" < /dev/null
  n=$((n + 1))
done < <(python3 -c "import json,sys; [print(s['label'], s['checkpoint'], s['step']) for s in json.load(open(sys.argv[1]))['selected']]" "$OUT/selection.json")
printf '{"status":"COMPLETE","sweeps":%s,"selection":"%s/selection.json"}\n' "$n" "$OUT" > "$RUN/results.json"
