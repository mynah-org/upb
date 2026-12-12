# Sourced by every standalone GPU launcher AFTER env.sh. A launcher cannot run without them:
#   upb_guard_budget RECORD_DIR   needs UPB_STAGE_ESTIMATE_H (GPU-hours of the stage about to start); runs
#                                 standalone/budget.py; a refusal stops the launcher (exit 4)
#   upb_guard_gate RECORD_DIR STEPS   a training of more than UPB_SMOKE_MAX_STEPS (10) steps needs UPB_GATE_RESULT:
#                                 the output of `audit_ledger.py gate` for its stage — status COMPLETE, made from the
#                                 ledger file configured as UPB_LEDGER (same sha256), with evidence checked, at most
#                                 24 hours old, and for a stage whose trainer revision (pinned source list) equals
#                                 this checkout's upbn files. A bounded smoke needs no gate and is recorded as such.
upb_guard_budget() {
  local d="$1"; mkdir -p "$d"
  if [[ -z "${UPB_STAGE_ESTIMATE_H:-}" ]]; then echo "refused: UPB_STAGE_ESTIMATE_H is not set (GPU-hours of this stage, for the budget guard)" >&2; return 4; fi
  "$UPB_PY" "$UPB_REPO/standalone/budget.py" "$UPB_STAGE_ESTIMATE_H" "$d/budget_guard.$(date -u +%Y%m%dT%H%M%SZ).json" > "$d/budget_guard.last.log" 2>&1 \
    || { echo "refused by the budget guard (see $d/budget_guard.last.log)" >&2; tail -5 "$d/budget_guard.last.log" >&2; return 4; }
}
upb_guard_gate() {
  local d="$1" steps="$2"; mkdir -p "$d"
  if (( steps <= ${UPB_SMOKE_MAX_STEPS:-10} )); then echo "bounded smoke of $steps steps: no ledger gate required" > "$d/gate.txt"; return 0; fi
  "$UPB_PY" - "${UPB_GATE_RESULT:-}" "${UPB_LEDGER:-}" "$d/gate.txt" "$UPB_REPO" <<'PY' || { echo "refused: a training of more than ${UPB_SMOKE_MAX_STEPS:-10} steps needs a passing ledger gate (UPB_GATE_RESULT, UPB_LEDGER)" >&2; return 4; }
import calendar, hashlib, json, os, sys, time
res, ledger, out, repo = sys.argv[1:5]
try:
    r = json.load(open(res)); sha = hashlib.sha256(open(ledger, "rb").read()).hexdigest()
    age = time.time() - calendar.timegm(time.strptime(r["generated_at"], "%Y-%m-%dT%H:%M:%SZ"))
    ok = r.get("status") == "COMPLETE" and r.get("evidence_checked") is True and r.get("ledger_sha256") == sha and 0 <= age <= 86400
except Exception as exc:
    print(f"gate result not usable: {type(exc).__name__}: {exc}", file=sys.stderr); sys.exit(4)
if not ok:
    print(f"gate result refused: status {r.get('status')}, evidence_checked {r.get('evidence_checked')}, ledger match {r.get('ledger_sha256') == sha}, age {age:.0f} s", file=sys.stderr); sys.exit(4)
# the gate speaks for ONE trainer revision (the stage's, else the ledger's final one): the trainer about to run must be it
try:
    L = json.load(open(ledger)); stage = r.get("stage")
    if stage not in (L.get("stages") or []):
        raise ValueError(f"stage {stage} is not in the ledger")
    rev = (L.get("stage_revision") or {}).get(stage)
    listed = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(ledger))), (L["revisions"][rev] if rev else L["final_revision"])["sources_file"])
    names, bad = 0, []
    for line in open(listed):
        h, name = line.split(None, 1); name = name.strip().lstrip("*")
        if name.startswith("upbn/"):
            names += 1; f = os.path.join(repo, name)
            if not os.path.exists(f) or hashlib.sha256(open(f, "rb").read()).hexdigest() != h:
                bad.append(name)
    if not names or bad:
        raise ValueError(f"the checkout's trainer is not revision {rev or 'final'} of stage {stage}: {bad or 'no trainer file listed'}")
except Exception as exc:
    print(f"gate result refused: {type(exc).__name__}: {exc}", file=sys.stderr); sys.exit(4)
open(out, "w").write(f"ledger gate {res}: stage {stage}, trainer revision {rev or 'final'} ({names} files equal to {listed}), ledger {sha}, generated {r['generated_at']}\n")
PY
}

# A donor set other than the default one needs its RECEIPT: a JSON file that names the manifest by sha256 and states
# its source and licence (supervised track: no speech enters a shared checkpoint without a licence record).
# usage: upb_guard_donor MANIFEST RECEIPT.json OUT_DIR
upb_guard_donor() {
  local man="$1" rec="$2" d="$3"; mkdir -p "$d"
  "${UPB_PY:-python3}" - "$man" "$rec" "$d/donor_receipt.txt" <<'PY' || { echo "refused: the donor manifest has no valid receipt (UPB_DONOR_RECEIPT: manifest_sha256, source, licence)" >&2; return 4; }
import hashlib, json, sys
man, rec, out = sys.argv[1:4]
try:
    r = json.load(open(rec, encoding="utf-8")); sha = hashlib.sha256(open(man, "rb").read()).hexdigest()
except Exception as exc:
    print(f"donor receipt not usable: {type(exc).__name__}: {exc}", file=sys.stderr); sys.exit(4)
bad = [k for k in ("source", "licence") if not str(r.get(k) or "").strip()]
if r.get("manifest_sha256") != sha:
    bad.append("manifest_sha256 (the receipt is for another file)")
if str(r.get("licence_status", "")).upper() not in ("VERIFIED", "RECORDED"):
    bad.append("licence_status (VERIFIED or RECORDED)")
if bad:
    print(f"donor receipt refused: {bad}", file=sys.stderr); sys.exit(4)
open(out, "w").write(f"donor manifest {man} sha256 {sha}: {r['source']} | {r['licence']} | {r['licence_status']}\n")
PY
}
