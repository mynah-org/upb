# Sourced by every standalone GPU launcher AFTER env.sh. A launcher cannot run without them:
#   upb_guard_budget RECORD_DIR   needs UPB_STAGE_ESTIMATE_H (GPU-hours of the stage about to start); runs
#                                 standalone/budget.py; a refusal stops the launcher (exit 4)
#   upb_guard_gate RECORD_DIR STEPS   a training of more than UPB_SMOKE_MAX_STEPS (10) steps needs UPB_GATE_RESULT:
#                                 the output of `audit_ledger.py gate` for its stage — status COMPLETE, made from the
#                                 ledger file configured as UPB_LEDGER (same sha256), with evidence checked, at most
#                                 24 hours old. A bounded smoke needs no gate and is recorded as such.
upb_guard_budget() {
  local d="$1"; mkdir -p "$d"
  if [[ -z "${UPB_STAGE_ESTIMATE_H:-}" ]]; then echo "refused: UPB_STAGE_ESTIMATE_H is not set (GPU-hours of this stage, for the budget guard)" >&2; return 4; fi
  "$UPB_PY" "$UPB_REPO/standalone/budget.py" "$UPB_STAGE_ESTIMATE_H" "$d/budget_guard.$(date -u +%Y%m%dT%H%M%SZ).json" > "$d/budget_guard.last.log" 2>&1 \
    || { echo "refused by the budget guard (see $d/budget_guard.last.log)" >&2; tail -5 "$d/budget_guard.last.log" >&2; return 4; }
}
upb_guard_gate() {
  local d="$1" steps="$2"; mkdir -p "$d"
  if (( steps <= ${UPB_SMOKE_MAX_STEPS:-10} )); then echo "bounded smoke of $steps steps: no ledger gate required" > "$d/gate.txt"; return 0; fi
  "$UPB_PY" - "${UPB_GATE_RESULT:-}" "${UPB_LEDGER:-}" "$d/gate.txt" <<'PY' || { echo "refused: a training of more than ${UPB_SMOKE_MAX_STEPS:-10} steps needs a passing ledger gate (UPB_GATE_RESULT, UPB_LEDGER)" >&2; return 4; }
import calendar, hashlib, json, sys, time
res, ledger, out = sys.argv[1:4]
try:
    r = json.load(open(res)); sha = hashlib.sha256(open(ledger, "rb").read()).hexdigest()
    age = time.time() - calendar.timegm(time.strptime(r["generated_at"], "%Y-%m-%dT%H:%M:%SZ"))
    ok = r.get("status") == "COMPLETE" and r.get("evidence_checked") is True and r.get("ledger_sha256") == sha and 0 <= age <= 86400
except Exception as exc:
    print(f"gate result not usable: {type(exc).__name__}: {exc}", file=sys.stderr); sys.exit(4)
if not ok:
    print(f"gate result refused: status {r.get('status')}, evidence_checked {r.get('evidence_checked')}, ledger match {r.get('ledger_sha256') == sha}, age {age:.0f} s", file=sys.stderr); sys.exit(4)
open(out, "w").write(f"ledger gate {res}: stage {r.get('stage')}, ledger {sha}, generated {r['generated_at']}\n")
PY
}
