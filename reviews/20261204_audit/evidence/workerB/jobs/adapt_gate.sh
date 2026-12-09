#!/bin/bash
# Full adaptation gate (regression/adapt_gate.py, rule in its docstring) on an EXISTING evaluation run: no generation.
# $1 run dir, $2 evaluation queue id, $3 adapted language (ta | kab), rest = models (the first decides).
# env WAIT_S (default 9000): how long to wait for the detached probe file of that evaluation (written by preserve_gate.sh);
#     absent at the deadline -> contrast dimension INCONCLUSIVE (never FAIL / PASS).
# env SELECT_FALLBACK=MODEL: if the first model is not PASS, the gate is run again with MODEL deciding (order fixed in
#     advance); results.json then carries "selected" (the model whose own full-gate verdict is the job status).
# Outputs: regression/night/adapt_gate_<evalrun>[_sel_MODEL].{json,txt}; results.json = deciding verdict.
source "$(dirname "$0")/common.sh"
S=/home/gabriele/fable-upb-staging; RD=$1; EID=$2; KIND=$3; shift 3
fail() { python3 -c "import json,sys;json.dump({'status':'PREFLIGHT_FAILED','stage':sys.argv[1]},open(sys.argv[2],'w'))" "$1" "$RD/results.json"; echo "PREFLIGHT_FAILED: $1"; exit 0; }
EV=$(latest $EID)
{ [ -n "$EV" ] && [ -f "$EV/gen/per.json" ] && [ -f "$EV/gen/results.json" ] && [ -f "$EV/gen/preservation.json" ]; } || fail "no evaluation outputs for $EID"
NL=$(python3 -c "import json,re,sys;c=json.load(open(sys.argv[1]))['command'];m=re.search(r'NL=(\S+)',c);print(m.group(1) if m else '')" $EV/provenance.json)
[ -n "$NL" ] && [ -f "$NL/eval.jsonl" ] || fail "no eval manifest (NL) in $EV/provenance.json"
B=$(basename $EV); W=$S/regression/adapt_gate_work; ST=$W/stit/$B; OUT=$S/regression/night/adapt_gate_$B
timeout 120 $S/cpu.sh -c "import ast,sys;ast.parse(open(sys.argv[1]).read())" $S/regression/adapt_gate.py || fail compile
timeout 1800 bash $W/stit_prep.sh $EV $NL/eval.jsonl $ST > $RD/stit_prep.log 2>&1 || fail stit_prep
case $KIND in ta) PR=(--probes-ta $S/regression/night/probes_$B.json);; kab) PR=(--probes-kab $S/regression/night/probes_$B.json);; *) fail "kind $KIND";; esac
echo "PREFLIGHT_OK eval=$EV manifest=$NL/eval.jsonl probes=${PR[1]}"
gate() { local out=$1; shift
  timeout $(( ${WAIT_S:-9000} + 1800 )) $S/cpu.sh $S/regression/adapt_gate.py --gen $EV/gen --manifest $NL/eval.jsonl --adapted $KIND "${PR[@]}" \
    --stit $ST --wait-s ${WAIT_S:-9000} --out-json $out.json --out-txt $out.txt "$@"; }
gate $OUT "$@" > $RD/gate.txt 2>&1 || { python3 -c "import json;json.dump({'status':'INCONCLUSIVE','reason':'adapt_gate.py failed; see gate.txt'},open('$RD/results.json','w'))"; tail -20 $RD/gate.txt; exit 0; }
FINAL=$OUT.json; SEL=$1
if [ -n "${SELECT_FALLBACK:-}" ] && [ "$(python3 -c "import json;print(json.load(open('$OUT.json'))['status'])")" != PASS ]; then
  rest=(); for m in "$@"; do [ "$m" != "$SELECT_FALLBACK" ] && rest+=("$m"); done
  gate ${OUT}_sel_$SELECT_FALLBACK $SELECT_FALLBACK "${rest[@]}" > $RD/gate_fallback.txt 2>&1 || true
  [ -f ${OUT}_sel_$SELECT_FALLBACK.json ] && { FINAL=${OUT}_sel_$SELECT_FALLBACK.json; SEL=$SELECT_FALLBACK; }
fi
python3 - "$FINAL" "$OUT.json" "$SEL" "$RD/results.json" "$EV" <<'PY'
import json, sys
final, first, sel, out, ev = sys.argv[1:]
r = json.load(open(final)); p = json.load(open(first))
r.update(selected=sel, first_choice=p["decides"], first_choice_status=p["status"], evaluation_run=ev)
json.dump(r, open(out, "w"), indent=1, ensure_ascii=False)
print("GATE", r["status"], "selected", sel, "flags", r.get("flags"))
PY
grep -E "^== |^GATE" $RD/gate.txt | head -20
exit 0
