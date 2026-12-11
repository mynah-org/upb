#!/usr/bin/env bash
# GPU validation smokes of the gap-cycle launchers (2026-12-11), each ONE queue entry of a few minutes on 8 rows of
# the held-out panel with the hybrid held-out checkpoint, seed 11, the selected guidance. The pinned evaluator file is
# executed unchanged; outputs go under $G/runs only. Every step writes OUT/results.json (COMPLETE / FAILED).
# Rows: 4 rows of the held-out panel (they hold zˤ) + 4 rows of the sˤ panel that do NOT hold zˤ, each with its
# explicit prompt, so that "untouched recordings stay bit-identical" is tested on real untouched recordings.
#   base      the pinned evaluator alone (reference of the other steps)
#   parity    through the launcher, three specifications that must each reproduce `base` bit for bit (audio, traces,
#             frames): the NULL one (the launcher adds nothing), the front recomputed with factors 1 and the
#             output site with dose 0 (the intervention arithmetic itself, executed, changes nothing)
#   causal    five real interventions (feature removed, one modifier's lane contribution removed, output vector of
#             the token replaced, of its neighbours replaced, a norm-matched random direction): touched recordings
#             change, untouched recordings are bit-identical, and there are untouched recordings
#   eosdump   the head-silenced dump must contain the served traces as prefixes and replay to the served stops
# usage: run_validation_gpu.sh STEP OUT [BASE_OUT]
set -euo pipefail
STEP=${1:?}; OUT=${2:?}; BASE=${3:-}
STAGE=/home/gabriele/fable-upb-staging
G=$STAGE/gap_cycle_20261211; R9=$STAGE/regression/upb_native_r9; N=$G/experiments/r9/next; V=$N/validation
REMOTE=/home/gabriele/upb-remote-evacuation-20261129
PY=/home/gabriele/mynah-s2s/.venv-v2/bin/python
export HF_HOME=/home/gabriele/mynah-s2s/hf-v3
EVAL=$R9/v2/eval_upb_native.py
CPE=/home/gabriele/fable-upb-staging/cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder   # the evaluator's default, given explicitly
CK=$R9/runs/R10-HYBRID-XZ/train/checkpoint_001000.pt
PANEL=$R9/panels/acq_xz/kab_zx2.jsonl
SX=$R9/panels/acq_xz/kab_sx2.jsonl
CFG=$(python3 -c "import json,sys; print(float(json.load(open(sys.argv[1]))['cfg']))" "$R9/runs/W1_SELECTION.json")     # no silent default: the selection file must give the guidance
test -s "$CK"; test -s "$PANEL"; test -s "$SX"; test ! -e "$OUT"; mkdir -p "$OUT"
MIX=$OUT/rows_mixed.jsonl
python3 - "$PANEL" "$SX" "$MIX" <<'PY'
import json, sys
zx = [json.loads(x) for x in open(sys.argv[1], encoding="utf-8") if x.strip()]
sx = [r for r in (json.loads(x) for x in open(sys.argv[2], encoding="utf-8") if x.strip()) if "zˤ" not in r["ipa"] and "zˤ" not in (r.get("prompt_ipa") or "")]
rows = zx[:4] + [r for r in sx if r["filename"] not in {x["filename"] for x in zx[:4]}][:4]
assert len(rows) == 8 and sum("zˤ" in r["ipa"] for r in rows) == 4, "the mixed validation manifest needs 4 rows with and 4 without the segment"
open(sys.argv[3], "w", encoding="utf-8").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
PY
sha256sum "$EVAL" "$CK" "$PANEL" "$SX" "$MIX" "$N"/*.py "$V"/*.py "$V"/*.sh "$V"/specs/*.json > "$OUT/source_hashes.sha256"
BEFORE=$(sha256sum "$CK" | cut -d' ' -f1)
args() { echo --checkpoint "$CK" --model-dir "$STAGE/regression/upb_native/english24l" --cpe-root "$CPE" --pocket-root "$REMOTE/upb-pocket-tts" \
  --phoneme-root "$REMOTE/upb-remote" --manifest "$MIX" --seed 11 --cfg "$CFG" --lang-mode true --unknown-language null \
  --min-seconds 0 --max-seconds 30 --languages kab --per-language 8; }
verdict() { python3 - "$OUT" "$BEFORE" "$(sha256sum "$CK" | cut -d' ' -f1)" "$@" <<'PY'
import json, os, sys
out, before, after, parts = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
st = {p: (json.load(open(p)).get("status") if os.path.exists(p) else "MISSING") for p in parts}
ok = bool(parts) and all(v == "COMPLETE" for v in st.values()) and before == after        # the checkpoint was only read: checked BEFORE the verdict is written
json.dump({"schema": "upb-gap-validation-gpu/1", "status": "COMPLETE" if ok else "FAILED", "parts": st, "checkpoint_unchanged": before == after}, open(f"{out}/results.json", "w"), indent=1)
print(json.dumps(st)); sys.exit(0 if ok else 4)
PY
}
rc=0
case "$STEP" in
  base)
    "$PY" "$EVAL" $(args) --out "$OUT/kab" > "$OUT/eval.log" 2>&1 || rc=$?
    python3 -c "import json,sys; r=json.load(open(sys.argv[1])); json.dump({'status': r['status'] if r['contract']['checks'] and all(v=='PASS' for v in r['contract']['checks'].values()) else 'FAILED', 'records': len(r['records'])}, open(sys.argv[2],'w'))" "$OUT/kab/results.json" "$OUT/base.json" || true
    verdict "$OUT/base.json" ;;
  parity)
    test -s "$BASE/kab/results.json"
    cmp "$BASE/rows_mixed.jsonl" "$MIX"; parts=()
    for s in null active_identity_front active_identity_out; do
      "$PY" "$N/intervene.py" "$V/specs/$s.json" "$EVAL" $(args) --out "$OUT/$s" > "$OUT/$s.log" 2>&1 || rc=$?
      python3 "$V/iv_compare.py" parity "$BASE/kab" "$OUT/$s" "$OUT/parity_$s.json" || true
      parts+=("$OUT/parity_$s.json")
    done
    verdict "${parts[@]}" ;;
  causal)
    test -s "$BASE/kab/results.json"; cmp "$BASE/rows_mixed.jsonl" "$MIX"; parts=()
    for s in zx_remove_feature zx_modifier_lane_zero zx_interaction_zero zx_out_target zx_out_half zx_out_neighbours zx_random_on_marked; do
      "$PY" "$N/intervene.py" "$V/specs/$s.json" "$EVAL" $(args) --out "$OUT/$s" > "$OUT/$s.log" 2>&1 || rc=$?
      python3 "$V/iv_compare.py" effect "$BASE/kab" "$OUT/$s" "$OUT/effect_$s.json" --all-touched-change || true
      parts+=("$OUT/effect_$s.json")
    done
    verdict "${parts[@]}" ;;
  eosdump)
    test -s "$BASE/kab/results.json"; cmp "$BASE/rows_mixed.jsonl" "$MIX"
    "$PY" "$N/eos_dump.py" "$EVAL" $(args) --out "$OUT/dump" --eos-threshold 1000000000 > "$OUT/eval.log" 2>&1 || rc=$?
    python3 "$V/eos_dump_check.py" "$BASE/kab" "$OUT/dump" "$OUT/dump_parity.json" || true
    verdict "$OUT/dump/eos_dump.json" "$OUT/dump_parity.json" ;;
  *) echo "unknown step $STEP"; exit 2 ;;
esac
