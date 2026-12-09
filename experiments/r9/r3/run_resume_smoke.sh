#!/usr/bin/env bash
# Equivalence smoke of the resumable evaluator (pre-registered criteria, written before the first run):
#   1. OLD vs NEW: the new evaluator, run straight, reproduces the generations of the deployed recovery
#      evaluator on the 16-row smoke panel (reference = the existing R9-SMOKE-*-2K-EVAL run of this worker).
#   2. RESUME: a run killed after at least 10 journalled generations and continued with --resume reuses > 0 and
#      generates > 0 records and equals the straight run.
#   3. A second --resume over a complete journal regenerates nothing (checked through a fresh directory copy).
# Equal = same record set, identical frame counts, waveform max abs difference <= 1e-4 (full scale 1.0).
# First run on worker A (R9-R3-RESUME-SMOKE-C, kept as SMOKE_FAILED): everything bit-identical, but the reference
# run was made by an earlier evaluator build (589019a6, before the prompt-mate pool fix) and lacks the 2 Italian
# rows, so criterion 1 could not hold by construction. REFERENCE = make builds the reference with the evaluator
# the recovery readouts actually used (3dde28ad); the criteria are unchanged.
# usage: run_resume_smoke.sh OUT CHECKPOINT REFERENCE_GEN_DIR|make
set -euo pipefail
OUT=${1:?}; CKPT=${2:?}; REF=${3:?}
STAGE=/home/gabriele/fable-upb-staging; R9=$STAGE/regression/upb_native_r9
REMOTE=/home/gabriele/upb-remote-evacuation-20261129
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
export HF_HOME=/home/gabriele/mynah-s2s/hf-v3
mkdir -p "$OUT"
# GB10 unified memory: a model load needs free (not merely reclaimable) memory; drop the clean page cache first
# when little is free (2026-12-09: CUDA out of memory at load with 25 GB free and 73 GB cached).
read -r free cached < <(awk '/^MemFree:/{f=$2} /^Cached:/{c=$2} END{print int(f/1048576), int(c/1048576)}' /proc/meminfo)
if (( free < 40 && cached > 20 )); then sync; sudo -n sh -c 'echo 1 > /proc/sys/vm/drop_caches' || true; fi
ev() { local out=$1; shift
  "$PY" "$R9/r3/eval_upb_native.py" --checkpoint "$CKPT" --model-dir "$STAGE/regression/upb_native/english24l" \
    --pocket-root "$REMOTE/upb-pocket-tts" --phoneme-root "$REMOTE/upb-remote" \
    --manifest "$R9/panels/panel_test8.jsonl" --out "$out" --per-language 2 --seed 11 --cfg 1.0 --cfg 2.0 \
    --lang-mode true --unknown-language null --base-text-control --expect-step 2000 "$@"; }
if [[ "$REF" == make ]]; then   # reference made now by the deployed recovery evaluator, same options
  REF="$OUT/old"
  "$PY" "$R9/eval_upb_native.py" --checkpoint "$CKPT" --model-dir "$STAGE/regression/upb_native/english24l" \
    --pocket-root "$REMOTE/upb-pocket-tts" --phoneme-root "$REMOTE/upb-remote" \
    --manifest "$R9/panels/panel_test8.jsonl" --out "$REF" --per-language 2 --seed 11 --cfg 1.0 --cfg 2.0 \
    --lang-mode true --unknown-language null --base-text-control --expect-step 2000 > "$OUT/old.log" 2>&1
fi
ev "$OUT/straight" > "$OUT/straight.log" 2>&1
ev "$OUT/resumed" > "$OUT/resumed_1.log" 2>&1 &
pid=$!
for _ in $(seq 1 600); do
  n=$(grep -c '"record"' "$OUT/resumed/records.partial.jsonl" 2>/dev/null || true)
  [[ ${n:-0} -ge 10 ]] && break
  kill -0 $pid 2>/dev/null || break
  sleep 1
done
kill $pid 2>/dev/null || true; wait $pid 2>/dev/null || true
killed_at=$(grep -c '"record"' "$OUT/resumed/records.partial.jsonl")
test ! -e "$OUT/resumed/results.json"
ev "$OUT/resumed" --resume > "$OUT/resumed_2.log" 2>&1
cp -r "$OUT/resumed" "$OUT/again"; rm "$OUT/again/results.json"
ev "$OUT/again" --resume > "$OUT/again.log" 2>&1
"$PY" - "$OUT" "$REF" "$killed_at" "$R9" <<'PY'
import json, subprocess, sys
out, ref, killed_at, r9 = sys.argv[1:5]
cmp = lambda a, b: json.loads(subprocess.check_output([sys.executable, f"{r9}/r3/compare_gen.py", a, b]))
res = lambda d: json.load(open(f"{out}/{d}/results.json"))["resume"]
r = {"old_vs_new": cmp(ref, f"{out}/straight"), "straight_vs_resumed": cmp(f"{out}/straight", f"{out}/resumed"),
     "resumed": res("resumed"), "again": res("again"), "journalled_when_killed": int(killed_at)}
eq = lambda c: c["common"] > 0 and c["only_a"] == c["only_b"] == c["frames_differ"] == 0 and c["max_abs_diff"] <= 1e-4
ok = (eq(r["old_vs_new"]) and eq(r["straight_vs_resumed"]) and r["resumed"]["reused"] > 0
      and r["resumed"]["generated"] > 0 and r["again"]["generated"] == 0)
r["status"] = "SMOKE_OK" if ok else "SMOKE_FAILED"
json.dump(r, open(f"{out}/results.json", "w"), indent=1); print(json.dumps(r, indent=1))
PY
