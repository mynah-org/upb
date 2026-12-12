# Sourced by every standalone GPU launcher AFTER env.sh. A launcher cannot run without them:
#   upb_guard_budget RECORD_DIR   needs UPB_STAGE_ESTIMATE_H (GPU-hours of the stage about to start); runs
#                                 standalone/budget.py; a refusal stops the launcher (exit 4)
#   upb_guard_gate RECORD_DIR STEPS   a training of more than 10 steps (UPB_SMOKE_CAP, fixed below) needs UPB_GATE_RESULT:
#                                 the output of `audit_ledger.py gate` for its stage — status COMPLETE, made from the
#                                 ledger file configured as UPB_LEDGER (same sha256), with evidence checked, at most
#                                 24 hours old, and for a stage whose trainer revision (pinned source list) equals
#                                 this checkout's upbn files. A bounded smoke needs no gate and is recorded as such.
upb_guard_budget() {
  local d="$1"; mkdir -p "$d"
  if [[ -z "${UPB_STAGE_ESTIMATE_H:-}" ]]; then echo "refused: UPB_STAGE_ESTIMATE_H is not set (GPU-hours of this stage, for the budget guard)" >&2; return 4; fi
  "$UPB_PY" "$UPB_REPO/standalone/budget.py" "$UPB_STAGE_ESTIMATE_H" "$d/budget_guard.$(date -u +%Y%m%dT%H%M%SZ).$$.json" > "$d/budget_guard.last.log" 2>&1 \
    || { echo "refused by the budget guard (see $d/budget_guard.last.log)" >&2; tail -5 "$d/budget_guard.last.log" >&2; return 4; }
}
# The step count of a bounded smoke is FIXED here (10): it is not read from the environment, so a caller cannot
# raise it to skip the gate (independent review, 2026-12-13).
UPB_SMOKE_CAP=10
upb_guard_gate() {
  local d="$1" steps="$2" want="${3:-${UPB_GATE_STAGE:-}}"; mkdir -p "$d"
  # at most nine digits: a longer number overflows the shell's 64-bit arithmetic and would compare as negative
  # (9223372036854775808 passed as "a smoke" while the trainer read it in full: follow-up review, 2026-12-13)
  if ! [[ "$steps" =~ ^[1-9][0-9]{0,8}$ ]]; then echo "refused: the step count '$steps' is not a plain positive integer of at most nine digits" >&2; return 4; fi
  local rec="$d/gate.$(date -u +%Y%m%dT%H%M%SZ).$$.txt"      # one record per call: a later call never rewrites an earlier one
  if (( 10#$steps <= UPB_SMOKE_CAP )); then echo "bounded smoke of $steps steps: no ledger gate required" > "$rec"; cp "$rec" "$d/gate.txt"; return 0; fi
  if [[ -z "$want" ]]; then echo "refused: a gated training must name its stage (UPB_GATE_STAGE): a gate of another stage is not accepted" >&2; return 4; fi
  "$UPB_PY" - "${UPB_GATE_RESULT:-}" "${UPB_LEDGER:-}" "$rec" "$UPB_REPO" "$want" <<'PY' || { echo "refused: a training of more than $UPB_SMOKE_CAP steps needs a passing ledger gate of its stage (UPB_GATE_RESULT, UPB_LEDGER, UPB_GATE_STAGE)" >&2; return 4; }
import calendar, glob, hashlib, json, os, sys, time
res, ledger, out, repo, want = sys.argv[1:6]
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
    if stage != want:
        raise ValueError(f"the gate result is for stage {stage}, this training asks for stage {want}")
    rev = (L.get("stage_revision") or {}).get(stage)
    listed = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(ledger))), (L["revisions"][rev] if rev else L["final_revision"])["sources_file"])
    names, bad = 0, []
    for line in open(listed):
        h, name = line.split(None, 1); name = name.strip().lstrip("*")
        if name.startswith("upbn/"):
            names += 1; f = os.path.join(repo, name)
            if not os.path.exists(f) or hashlib.sha256(open(f, "rb").read()).hexdigest() != h:
                bad.append(name)
    listed_names = {line.split(None, 1)[1].strip().lstrip("*") for line in open(listed) if line.split(None, 1)[1].strip().lstrip("*").startswith("upbn/")}
    on_disk = set()                                # every module under upbn/, sub-packages and compiled ones included
    for d, dirs, files in os.walk(os.path.join(repo, "upbn")):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        on_disk |= {os.path.relpath(os.path.join(d, f), repo).replace(os.sep, "/") for f in files if f.endswith((".py", ".so", ".pyd"))}
    extra = sorted(on_disk - listed_names)
    if not names or bad or extra:      # a trainer file that the pinned list does not know is not that revision either
        raise ValueError(f"the checkout's trainer is not revision {rev or 'final'} of stage {stage}: {bad or extra or 'no trainer file listed'}")
except Exception as exc:
    print(f"gate result refused: {type(exc).__name__}: {exc}", file=sys.stderr); sys.exit(4)
open(out, "w").write(f"ledger gate {res}: stage {stage}, trainer revision {rev or 'final'} ({names} files equal to {listed}), ledger {sha}, generated {r['generated_at']}\n")
PY
  cp "$rec" "$d/gate.txt"      # gate.txt = the last accepted gate; the dated files are the history
}

# A donor set other than the default one needs its RECEIPT: a JSON file that names the manifest by sha256 and states
# its source and licence (supervised track: no speech enters a shared checkpoint without a licence record).
# usage: upb_guard_donor MANIFEST RECEIPT.json OUT_DIR
upb_guard_donor() {      # MANIFEST RECEIPT OUT_DIR [DEV_MANIFEST LANGUAGE]
  local man="$1" rec="$2" d="$3"; mkdir -p "$d"
  UPB_GUARD_DONOR_DEV="${4:-}" UPB_GUARD_DONOR_LANG="${5:-}" "${UPB_PY:-python3}" - "$man" "$rec" "$d/donor_receipt.$(date -u +%Y%m%dT%H%M%SZ).$$.txt" <<'PY' || { echo "refused: the donor manifest has no valid receipt (UPB_DONOR_RECEIPT: manifest_sha256, source, licence)" >&2; return 4; }
import hashlib, json, os, sys
man, rec, out = sys.argv[1:4]
try:
    r = json.load(open(rec, encoding="utf-8")); sha = hashlib.sha256(open(man, "rb").read()).hexdigest()
except Exception as exc:
    print(f"donor receipt not usable: {type(exc).__name__}: {exc}", file=sys.stderr); sys.exit(4)
bad = [k for k in ("source", "licence") if not str(r.get(k) or "").strip()]
if r.get("manifest_sha256") != sha:
    bad.append("manifest_sha256 (the receipt is for another file)")
dev, lang = os.environ.get("UPB_GUARD_DONOR_DEV", ""), os.environ.get("UPB_GUARD_DONOR_LANG", "")
dev_sha = None
if dev:                                            # the development manifest belongs to the receipt too
    try:
        dev_sha = hashlib.sha256(open(dev, "rb").read()).hexdigest()
    except OSError as exc:
        bad.append(f"dev manifest not readable ({type(exc).__name__})")
    if dev_sha is not None and r.get("dev_manifest_sha256") != dev_sha:
        bad.append("dev_manifest_sha256 (the receipt does not cover this development manifest)")
if lang and r.get("language") != lang:             # checked on its own: a call without a development manifest still names a language
    bad.append(f"language (the receipt is for {r.get('language')!r}, the run asks for {lang!r})")
if str(r.get("licence_status", "")).upper() not in ("VERIFIED", "RECORDED"):
    bad.append("licence_status (VERIFIED or RECORDED)")
if bad:
    print(f"donor receipt refused: {bad}", file=sys.stderr); sys.exit(4)
open(out, "w").write(f"donor manifest {man} sha256 {sha}: {r['source']} | {r['licence']} | {r['licence_status']} | dev manifest sha256 {dev_sha} | language {lang or None}\n")
PY
}

# Options the launcher sets itself must not come again from the caller: the trainer takes the LAST occurrence (and
# accepts unambiguous abbreviations), so a trailing --donor-manifest, --out or --step 1000 would pass every guard and
# then train something else (independent review, 2026-12-13). usage: upb_guard_args "$@"   (the trainer options)
upb_guard_args() {
  local a name f full; local forbidden=(--parent --model-dir --pocket-root --donor-manifest --donor-dev-manifest --donor-language --replay-manifest --replay-dev-manifest --out)
  for a in "$@"; do
    [[ "$a" == --* ]] || continue
    name=${a%%=*}
    for f in "${forbidden[@]}"; do
      if [[ "$f" == "$name"* ]]; then echo "refused: the option $name is set by the launcher (or abbreviates $f)" >&2; return 4; fi
    done
    for full in --steps --save-every --resume; do      # options the LAUNCHER reads: an abbreviation the trainer accepts would be invisible to it
      if [[ "$full" == "$name"* && "$name" != "$full" ]]; then echo "refused: $name abbreviates $full (write it in full: the launcher reads it)" >&2; return 4; fi
    done
  done
}

# WHAT THESE GUARDS ARE NOT (stated limit, follow-up review 2026-12-13): they are checks on an honest caller's
# mistakes, not an access control. A caller who chooses the environment chooses UPB_GATE_STAGE, the stage estimate
# and the configured paths; a shell can call the trainer directly. The queue entry, written from a reviewed
# specification, is where the stage and the estimate are fixed.
