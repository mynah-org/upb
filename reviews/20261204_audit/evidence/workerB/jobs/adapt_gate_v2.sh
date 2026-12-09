#!/bin/bash
# Adaptation gate v2 (regression/adapt_gate_v2.py; rule regression/adapt_gate_v2_RULE.md) on an EXISTING evaluation run.
# $1 run dir, $2 evaluation queue id OR an absolute evaluation run dir, $3 adapted language (ta | kab), rest = models
# (the first decides; each model's own block is its v2 verdict). env: WAIT_S (default 9000) for the probe file,
# V2_RUNS (runs dir used to resolve a queue id; default = the dir common.sh picks), PROBES (probe file; default
# regression/night/probes_<eval run>.json, the file preserve_gate.sh writes), SELECT_FALLBACK as in adapt_gate.sh.
# Outputs only in regression/gate_v2/<eval run>/: bounds.jsonl (computed once), adapt_gate_v2_<first model>.{json,txt}.
# v1 outputs are never written or overwritten. Results.json = deciding v2 verdict (schema upb-adapt-gate/2).
source "$(dirname "$0")/common.sh"
set +e
S=/home/gabriele/fable-upb-staging; RD=$1; EID=$2; KIND=$3; shift 3; RUNS=${V2_RUNS:-$RUNS}; V=$S/regression/gate_v2
fail() { python3 -c "import json,sys;json.dump({'status':'PREFLIGHT_FAILED','stage':sys.argv[1]},open(sys.argv[2],'w'))" "$1" "$RD/results.json"; echo "PREFLIGHT_FAILED: $1"; exit 0; }
(cd $S && sha256sum -c --quiet $V/V2_FROZEN_sha256.txt) > $RD/sha_check.log 2>&1 || fail "v2 frozen files changed"
case $EID in /*) EV=$EID;; *) EV=$(latest $EID);; esac
{ [ -n "$EV" ] && [ -f "$EV/gen/per.json" ] && [ -f "$EV/gen/results.json" ] && [ -f "$EV/gen/preservation.json" ]; } || fail "no evaluation outputs for $EID"
NL=$(python3 -c "import json,re,sys;c=json.load(open(sys.argv[1]))['command'];m=re.search(r'er_jobs\.sh eval (\S+) (\S+)',c) or re.search(r'NL=(\S+)',c);print(m.group(m.lastindex) if m else '')" $EV/provenance.json)
[ -n "$NL" ] && [ -f "$NL/eval.jsonl" ] || fail "no eval manifest for $EV"
B=$(basename $EV); O=$V/$B; mkdir -p $O; ST=$S/regression/adapt_gate_work/stit/$B; DV=$V/detector_validation/validation.json
[ -f $DV ] || fail "no detector validation"
[ -s $ST/obs_audio.jsonl ] || { timeout 1800 bash $S/regression/adapt_gate_work/stit_prep.sh $EV $NL/eval.jsonl $O/stit > $RD/stit_prep.log 2>&1 || fail stit_prep; ST=$O/stit; }
[ -s $O/bounds.jsonl ] || $S/cpu.sh $V/bounds.py $EV $O/bounds.jsonl > $RD/bounds.log 2>&1 || fail bounds
PR=${PROBES:-$S/regression/night/probes_$B.json}
case $KIND in ta) PA=(--probes-ta $PR);; kab) PA=(--probes-kab $PR);; *) fail "kind $KIND";; esac
gate() { local out=$1; shift
  timeout $(( ${WAIT_S:-9000} + 1800 )) $S/cpu.sh $S/regression/adapt_gate_v2.py --gen $EV/gen --manifest $NL/eval.jsonl --adapted $KIND "${PA[@]}" \
    --stit $ST --bounds $O/bounds.jsonl --detector-validation $DV --wait-s ${WAIT_S:-9000} --out-json $out.json --out-txt $out.txt "$@"; }
OUT=$O/adapt_gate_v2_$1; [ -e $OUT.json ] && fail "v2 output exists: $OUT.json"
gate $OUT "$@" > $RD/gate.txt 2>&1 || { python3 -c "import json;json.dump({'status':'INCONCLUSIVE','reason':'adapt_gate_v2.py failed; see gate.txt'},open('$RD/results.json','w'))"; tail -20 $RD/gate.txt; exit 0; }
FINAL=$OUT.json; SEL=$1
if [ -n "${SELECT_FALLBACK:-}" ] && [ "$(python3 -c "import json;print(json.load(open('$OUT.json'))['status'])")" != PASS ]; then
  rest=(); for m in "$@"; do [ "$m" != "$SELECT_FALLBACK" ] && rest+=("$m"); done
  gate $O/adapt_gate_v2_$SELECT_FALLBACK $SELECT_FALLBACK "${rest[@]}" > $RD/gate_fallback.txt 2>&1 || true
  [ -f $O/adapt_gate_v2_$SELECT_FALLBACK.json ] && { FINAL=$O/adapt_gate_v2_$SELECT_FALLBACK.json; SEL=$SELECT_FALLBACK; }
fi
python3 - "$FINAL" "$OUT.json" "$SEL" "$RD/results.json" "$EV" <<'PY'
import json, sys
final, first, sel, out, ev = sys.argv[1:]
r = json.load(open(final)); p = json.load(open(first))
r.update(gate_version="v2", selected=sel, first_choice=p["decides"], first_choice_status=p["status"], evaluation_run=ev)
json.dump(r, open(out, "w"), indent=1, ensure_ascii=False)
print("GATE_V2", r["status"], "selected", sel, "flags", r.get("flags"))
PY
grep -E "^== |^GATE" $RD/gate.txt | head -20
exit 0
