#!/usr/bin/env bash
# Machine 1, CPU: parent-language preservation of cycle arms. For each ARM: fetch ARM/gen_pv from the peer if it was
# generated there, then the campaign's recognition stage unchanged (prepare_recognition_input.py + score_recognition.py,
# read from the campaign tree, hashes recorded; device cpu), then one table: phone error rate per language beside the
# real-speech floor and the generations at the frame cap. References: any "NAME=DIR" argument (a directory holding
# recognition.json and recognition_input.json, e.g. the parent's campaign readout).
# usage: preserve_score.sh ARM|NAME=DIR|NAME@GEN_DIR ...        (run inside tmux)
set -euo pipefail
S=$(cd "$(dirname "$0")/../../standalone" && pwd); . "$S/env.sh" || exit 2
X="$UPB_RUNTIME/exp/nc1"; . "$(dirname "$0")/fetch.sh"; COND=${UPB_PRESERVE_CONDITION:-upb_true_cfg2}; MAX_REAL_PER=0.40; PREP="$UPB_STAGE/regression/upb_native/prepare_recognition_input.py"; SCORE="$UPB_STAGE/fable-experiments/bin/score_recognition.py"
CTC_ROOT="$HOME/upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots"
CTC_CANDIDATES=()
for d in "$CTC_ROOT"/*; do
  if [[ -d "$d" && -s "$d/preprocessor_config.json" && -s "$d/config.json" && -s "$d/vocab.json" ]]; then CTC_CANDIDATES+=("$d"); fi
done
[[ ${#CTC_CANDIDATES[@]} -eq 1 ]] || { echo "expected exactly one complete CTC snapshot, found ${#CTC_CANDIDATES[@]}" >&2; exit 2; }
CTC=${CTC_CANDIDATES[0]}
[[ -s "$PREP" && -s "$SCORE" && -x "$UPB_STAGE/cpu.sh" ]] || { echo "scoring tools or cpu wrapper missing" >&2; exit 2; }
DIRS=(); FAILED=0; pyrc=0; declare -A SEEN_NAMES=(); TMP_FILES=()
cleanup_tmp() { local f; for f in ${TMP_FILES[@]+"${TMP_FILES[@]}"}; do if [[ -d "$f" ]]; then rm -rf -- "$f" || true; elif [[ -e "$f" || -L "$f" ]]; then rm -f -- "$f" || true; fi; done; }
trap cleanup_tmp EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
fail() { FAILED=1; echo "$*" >&2; }
valid_score_json() {
  "$UPB_PY" - "$1" "$COND" "$2" <<'PY'
import json, math, sys
p, cond, input_path = sys.argv[1:]
try:
    d = json.load(open(p, encoding="utf-8"))
except Exception as exc:
    raise SystemExit(f"invalid scorer JSON: {p}: {exc}")
try:
    inp = json.load(open(input_path, encoding="utf-8"))
except Exception as exc:
    raise SystemExit(f"invalid recognition input: {input_path}: {exc}")
if not isinstance(d, dict) or not isinstance(d.get("by_condition_language"), dict) or not isinstance(d.get("real_speech_floor"), dict):
    raise SystemExit(f"scorer JSON missing required tables: {p}")
expected = {r.get("language") for r in inp.get("records", []) if r.get("condition", cond) == cond and r.get("language")}
selected = {}
for key, value in d["by_condition_language"].items():
    key = str(key)
    if "|" in key:
        prefix, language = key.rsplit("|", 1)
        if prefix != cond:
            continue
    else:
        language = key
    if not language or not isinstance(value, dict):
        continue
    per = value.get("per")
    if isinstance(per, (int, float)) and not isinstance(per, bool) and math.isfinite(per):
        selected[language] = per
if not selected:
    raise SystemExit(f"scorer JSON has no valid row for requested condition {cond}: {p}")
if not expected:
    raise SystemExit(f"recognition input has no records for requested condition {cond}: {input_path}")
missing = sorted(expected - set(selected))
if missing:
    raise SystemExit(f"scorer JSON is missing languages for {cond}: {missing}")
PY
}
valid_input_json() {
  "$UPB_PY" - "$1" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
if not isinstance(d, dict) or not isinstance(d.get("records"), list) or not d["records"]:
    raise SystemExit(f"recognition input has no records: {sys.argv[1]}")
PY
}
for ARG in "$@"; do
  if [[ "$ARG" == *=* ]]; then
    NAME=${ARG%%=*}; D=${ARG#*=}
    [[ "$NAME" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ && -n "$D" ]] || { fail "invalid reference argument: $ARG"; continue; }
    [[ -z "${SEEN_NAMES[$NAME]+x}" ]] || { fail "duplicate result name: $NAME"; continue; }
    SEEN_NAMES[$NAME]=1
    [[ -s "$D/recognition.json" && -s "$D/recognition_input.json" ]] || { fail "reference missing scorer artifacts: $NAME=$D"; continue; }
    if ! valid_input_json "$D/recognition_input.json" || ! valid_score_json "$D/recognition.json" "$D/recognition_input.json"; then fail "invalid reference scorer artifacts: $NAME=$D"; continue; fi
    DIRS+=("$NAME=$D")
    continue
  fi
  if [[ "$ARG" == *@* ]]; then ARM=${ARG%%@*}; G=${ARG#*@}; else ARM=$ARG; G="$X/$ARM/gen_pv"; fi
  [[ "$ARM" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { fail "invalid arm name: $ARM"; continue; }
  [[ -n "$G" ]] || { fail "empty generation path for $ARM"; continue; }
  [[ -z "${SEEN_NAMES[$ARM]+x}" ]] || { fail "duplicate result name: $ARM"; continue; }
  SEEN_NAMES[$ARM]=1
  if [[ "$ARG" == *@* ]]; then O="$(dirname -- "$G")/${ARM}_preserve"; else O="$X/$ARM/preserve"; fi
  if [[ "$ARG" == *@* && ! -s "$G/results.json" ]]; then fail "no preservation generation for $ARM: $G"; continue; fi
  mkdir -p "$O"
  exec 9>"$O/.score.lock"
  if ! flock -n 9; then fail "scoring directory is locked: $O"; exec 9>&-; continue; fi
  if [[ "$ARG" != *@* && ! -s "$G/results.json" ]]; then
    if ! upb_fetch "$ARM" gen_pv 9>&-; then fail "fetch failed: $ARM"; flock -u 9; exec 9>&-; continue; fi
  fi
  if [[ ! -s "$G/results.json" ]]; then fail "no preservation generation for $ARM: $G"; flock -u 9; exec 9>&-; continue; fi
  if [[ -s "$O/recognition.json" && -s "$O/recognition_input.json" && -s "$O/recognition.complete" && -s "$O/source_hashes.sha256" ]] \
      && cmp -s <(sha256sum "$PREP" "$SCORE" "$G/results.json") "$O/source_hashes.sha256" \
      && grep -Fqx "condition=$COND" "$O/recognition.complete" \
      && grep -Fqx "ctc_snapshot=$CTC" "$O/recognition.complete" \
      && grep -Fqx "max_real_per=$MAX_REAL_PER" "$O/recognition.complete" \
      && grep -Fqx "input_sha256=$(sha256sum "$O/recognition_input.json" | awk '{print $1}')" "$O/recognition.complete" \
      && grep -Fqx "results_sha256=$(sha256sum "$O/recognition.json" | awk '{print $1}')" "$O/recognition.complete" \
      && valid_input_json "$O/recognition_input.json" \
      && valid_score_json "$O/recognition.json" "$O/recognition_input.json"; then
    DIRS+=("$ARM=$O"); flock -u 9; exec 9>&-; continue
  fi
  if [[ -e "$O/recognition.json" ]]; then
    stamp=$(date -u +%Y%m%dT%H%M%SZ).$$
    if ! mv "$O/recognition.json" "$O/recognition.partial.$stamp"; then fail "could not preserve partial recognition output: $ARM"; flock -u 9; exec 9>&-; continue; fi
  fi
  rm -f "$O/recognition.complete"
  HASH_TMP=$(mktemp "$O/.source_hashes.XXXXXX"); TMP_FILES+=("$HASH_TMP")
  if ! sha256sum "$PREP" "$SCORE" "$G/results.json" > "$HASH_TMP" || ! mv -f "$HASH_TMP" "$O/source_hashes.sha256"; then fail "could not write source hashes: $ARM"; flock -u 9; exec 9>&-; continue; fi
  STAGE_DIR=$(mktemp -d "$O/.score-stage.XXXXXX"); TMP_FILES+=("$STAGE_DIR")
  PREP_OUT="$STAGE_DIR/recognition_input.json"; SCORE_OUT="$STAGE_DIR/recognition.json"
  if ! "$UPB_STAGE/cpu.sh" "$PREP" "$G/results.json" "$PREP_OUT" 9>&- > "$O/prepare.log" 2>&1 || ! valid_input_json "$PREP_OUT"; then
    fail "preparation failed: $ARM (see $O/prepare.log)"; flock -u 9; exec 9>&-; continue
  fi
  if ! mv -f "$PREP_OUT" "$O/recognition_input.json"; then fail "could not commit recognition input: $ARM"; flock -u 9; exec 9>&-; continue; fi
  if ! "$UPB_STAGE/cpu.sh" "$SCORE" --results "$O/recognition_input.json" --ctc-model-dir "$CTC" --out "$SCORE_OUT" --device cpu --max-real-per "$MAX_REAL_PER" --reference-condition "$COND" 9>&- > "$O/recognition.log" 2>&1 || ! valid_score_json "$SCORE_OUT" "$O/recognition_input.json"; then
    fail "recognition failed: $ARM (see $O/recognition.log)"; flock -u 9; exec 9>&-; continue
  fi
  if ! mv -f "$SCORE_OUT" "$O/recognition.json"; then fail "could not commit recognition output: $ARM"; flock -u 9; exec 9>&-; continue; fi
  COMPLETE_TMP=$(mktemp "$O/.recognition_complete.XXXXXX"); TMP_FILES+=("$COMPLETE_TMP")
  INP_SHA=$(sha256sum "$O/recognition_input.json" | awk '{print $1}')
  RES_SHA=$(sha256sum "$O/recognition.json" | awk '{print $1}')
  printf 'condition=%s\nctc_snapshot=%s\nmax_real_per=%s\ninput_sha256=%s\nresults_sha256=%s\n' "$COND" "$CTC" "$MAX_REAL_PER" "$INP_SHA" "$RES_SHA" > "$COMPLETE_TMP"
  if ! mv -f "$COMPLETE_TMP" "$O/recognition.complete"; then fail "could not commit completion marker: $ARM"; flock -u 9; exec 9>&-; continue; fi
  DIRS+=("$ARM=$O")
  flock -u 9; exec 9>&-
done
if (( ${#DIRS[@]} == 0 )); then echo "nothing to report: no scored generation" >&2; exit 4; fi
"$UPB_PY" - "$COND" "${DIRS[@]}" <<'PY' || pyrc=$?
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
        print(f"{name}: no row of condition {cond}", file=sys.stderr); raise SystemExit(5)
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
pyrc=${pyrc:-0}
(( FAILED == 0 && pyrc == 0 ))
