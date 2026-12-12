You are an independent reviewer (role: Neon, high effort). This is the THIRD and focused look at two rounds of corrections. Round 1: you reviewed new tooling. Round 2: you reviewed the fixes and found one critical bypass left open (a step count beyond 64 bits wrapped negative in shell arithmetic and skipped the gate), defects introduced by the fixes, and tests that let named mutations live. Below is the code AFTER the second corrections. Decide, per item, whether it can be called VERIFIED by reading, or is still open.

Scope (do not re-review anything else):
A. Launcher: standalone/guards.sh and standalone/run_train.sh (full text), their tests, experiments/nc1/fetch.sh, experiments/nc1/verdicts.py.
B. Toolkit: the second-round diff of stit.select (version 4) and stit.identity (version 3) with their tests, then the full text of both modules.

Stated limits you must NOT report again as findings (they are documented as limits, not as closed): the launchers check an honest caller's mistakes and are not an access control; the gate stage, the stage estimate and the UPB_* paths come from the caller's environment; a caller who controls BASH_ENV or PATH is out of scope. Report a limit only if the documentation in the code claims more than the code does.

Questions:
1. For each second-round fix (step count limited to nine digits; recursive comparison of trainer files with the pinned list; finished-run check before any record is written; dated gate and receipt records; licence receipt covering the development manifest and the language; fetch names, byte comparison, timeouts, mktemp; verdict tool non-finite / negative values and boundaries; selector exact ties by rounding, progress guard, retention profile copy; identity deleted()/account agreement, finite threshold, mode check, truth values): is it closed completely? If not, give the concrete failing input.
2. Did the second corrections introduce a new defect? Give location, input, effect, minimal fix.
3. Shell-specific numeric handling: name every place where a number coming from the caller or from a file is still compared or computed in shell arithmetic, and say for each whether a malformed, huge, negative, octal-looking, empty or non-numeric value can change a decision. (The owner is considering moving critical numeric validation into a small tested Python component; say which sites would benefit most.)
4. Tests: name any mutation of the guarded behaviour that the tests shown would still let pass.
5. For the selector's gain rounding to 9 decimals: can rounding change a selection in a way that violates the documented objective for realistic weights, and is the progress guard able to refuse a valid selection or accept a non-terminating one?

Answer with a table: item | CLOSED / OPEN / NEW DEFECT | severity | evidence (line, input). End with: (a) items you consider verified by reading, (b) items still open, (c) the single most important remaining risk, (d) an overall verdict: GO, GO WITH CHANGES, or NO-GO for calling the launcher guards closed.


=== FILE (repository UPB): standalone/guards.sh ===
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
  UPB_GUARD_DONOR_DEV="${4:-}" UPB_GUARD_DONOR_LANG="${5:-}" "${UPB_PY:-python3}" - "$man" "$rec" "$d/donor_receipt.$(date -u +%Y%m%dT%H%M%SZ).txt" <<'PY' || { echo "refused: the donor manifest has no valid receipt (UPB_DONOR_RECEIPT: manifest_sha256, source, licence)" >&2; return 4; }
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
if dev:                                            # the development manifest and the language belong to the receipt too
    if r.get("dev_manifest_sha256") != hashlib.sha256(open(dev, "rb").read()).hexdigest():
        bad.append("dev_manifest_sha256 (the receipt does not cover this development manifest)")
    if r.get("language") != lang:
        bad.append(f"language (the receipt is for {r.get('language')!r}, the run asks for {lang!r})")
if str(r.get("licence_status", "")).upper() not in ("VERIFIED", "RECORDED"):
    bad.append("licence_status (VERIFIED or RECORDED)")
if bad:
    print(f"donor receipt refused: {bad}", file=sys.stderr); sys.exit(4)
open(out, "w").write(f"donor manifest {man} sha256 {sha}: {r['source']} | {r['licence']} | {r['licence_status']}\n")
PY
}

# Options the launcher sets itself must not come again from the caller: the trainer takes the LAST occurrence (and
# accepts unambiguous abbreviations), so a trailing --donor-manifest, --out or --step 1000 would pass every guard and
# then train something else (independent review, 2026-12-13). usage: upb_guard_args "$@"   (the trainer options)
upb_guard_args() {
  local a name f; local forbidden=(--parent --model-dir --pocket-root --donor-manifest --donor-dev-manifest --donor-language --replay-manifest --replay-dev-manifest --out)
  for a in "$@"; do
    [[ "$a" == --* ]] || continue
    name=${a%%=*}
    for f in "${forbidden[@]}"; do
      if [[ "$f" == "$name"* ]]; then echo "refused: the option $name is set by the launcher (or abbreviates $f)" >&2; return 4; fi
    done
    if [[ "--steps" == "$name"* && "$name" != --steps ]]; then echo "refused: $name abbreviates --steps (write it in full: the gate reads it)" >&2; return 4; fi
  done
}

# WHAT THESE GUARDS ARE NOT (stated limit, follow-up review 2026-12-13): they are checks on an honest caller's
# mistakes, not an access control. A caller who chooses the environment chooses UPB_GATE_STAGE, the stage estimate
# and the configured paths; a shell can call the trainer directly. The queue entry, written from a reviewed
# specification, is where the stage and the estimate are fixed.

=== FILE (repository UPB): standalone/run_train.sh ===
#!/usr/bin/env bash
# Acquisition training (acquisition trainer upbn/acquire3.py as it is in THIS checkout: revision 6 since 2026-12-12,
# which reproduces revision 5 bit for bit when its added options are off) with the configured paths.
# The same data, receipt and options contract as the campaign's run_acq3_train.sh; code and commit are recorded.
# usage: run_train.sh RUN_DIR PARENT_CHECKPOINT [acquire3 options...]     (RUN_DIR must not hold a finished run)
set -euo pipefail
. "$(dirname "$0")/env.sh"
RUN=${1:?}; PARENT=${2:?}; shift 2
. "$UPB_REPO/standalone/guards.sh"
# ORDER: every check that needs no machine state comes first (arguments, step count, donor settings, finished run,
# gate), then free space and the budget guard. A refusal therefore never depends on the disk or the peer.
upb_guard_args "$@" || exit 4                             # nothing the launcher sets may be overridden by the caller
if [[ -n "${UPB_DONOR_MANIFEST:-}${UPB_DONOR_DEV_MANIFEST:-}${UPB_DONOR_LANGUAGE:-}${UPB_DONOR_RECEIPT:-}" ]]; then      # all of them or none
  [[ -n "${UPB_DONOR_MANIFEST:-}" && -n "${UPB_DONOR_DEV_MANIFEST:-}" && -n "${UPB_DONOR_LANGUAGE:-}" ]] || { echo "refused: UPB_DONOR_MANIFEST, UPB_DONOR_DEV_MANIFEST and UPB_DONOR_LANGUAGE go together (with UPB_DONOR_RECEIPT)" >&2; exit 4; }
fi
# number of steps and checkpoint schedule of this call (the trainer's defaults: 1,000 steps, saves at 250, 500, 1000)
STEPS=1000; HAS_SAVE=0; args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  case "${args[i]}" in --steps) STEPS=${args[i+1]:-} ;; --steps=*) STEPS=${args[i]#--steps=} ;; --save-every|--save-every=*) HAS_SAVE=1 ;; esac
done
RESUME=0; for x in "$@"; do [[ "$x" == --resume || "$x" == --resume=* ]] && RESUME=1; done
# without --resume a directory that already holds a result is never written again (a stopped run also writes one):
# checked BEFORE the guards, which write their records into the run directory
if (( ! RESUME )) && [[ -e "$RUN/train/results.json" ]]; then echo "$RUN/train holds a finished or stopped run (use --resume to continue it)" >&2; exit 6; fi
upb_guard_gate "$RUN/guards" "$STEPS" || exit 4          # more than a bounded smoke needs a passing ledger gate
test -s "$PARENT"; upb_need_free 25
upb_guard_budget "$RUN/guards" || exit 4                 # every GPU stage goes through the budget guard
# bounded retention by default: ONE full checkpoint, the final one, and none at step 0, unless the caller asks for
# a schedule (a long run that needs recovery points); after its evaluations the arm is reduced to a snapshot with
# standalone/retain.py
(( HAS_SAVE )) || set -- "$@" --save-every "$STEPS" --no-initial-save
REPLAY=$UPB_STAGE/data/r9pool7s/train.jsonl
# donor data: the Kabyle set of the campaign by default; another donor set (supervised track) through
# UPB_DONOR_MANIFEST / UPB_DONOR_DEV_MANIFEST / UPB_DONOR_LANGUAGE, and then ONLY with its receipt (UPB_DONOR_RECEIPT)
DONOR=${UPB_DONOR_MANIFEST:-$UPB_STAGE/run/kab1b/kab_train.jsonl}; DONOR_DEV=${UPB_DONOR_DEV_MANIFEST:-$UPB_STAGE/run/kab1b/kab_eval.jsonl}; DONOR_LANG=${UPB_DONOR_LANGUAGE:-kab}
if [[ -n "${UPB_DONOR_MANIFEST:-}" ]]; then
  upb_guard_donor "$DONOR" "${UPB_DONOR_RECEIPT:-}" "$RUN/guards" "$DONOR_DEV" "$DONOR_LANG" || exit 4
fi
test -s "$DONOR"; test -s "$DONOR_DEV"
"$UPB_PY" -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['status']=='ADMITTED' else 1)" "$UPB_STAGE/data/r9pool7s/POOL_ADMISSION.json"
mkdir -p "$RUN"
H="$RUN/source_hashes.sha256"; [[ -e "$H" ]] && H="$RUN/source_hashes.resume_$(date -u +%Y%m%dT%H%M%SZ).sha256"
sha256sum "$UPB_REPO"/upbn/*.py "$UPB_CPE_ROOT"/neon_cpe/*.py "$UPB_CPE_ROOT"/bin/train_cpe_distill.py "$PARENT" "$DONOR" \
  "$DONOR_DEV" "$REPLAY" "$UPB_STAGE/data/mls23clean/dev.jsonl" "$UPB_FOUNDATION/model.safetensors" > "$H"
PV="$RUN/standalone_provenance.txt"; [[ -e "$PV" ]] && PV="$RUN/standalone_provenance.resume_$(date -u +%Y%m%dT%H%M%SZ).txt"      # a resume never rewrites the first record
{ echo "commit $(upb_commit)"; echo "clean $(upb_clean && echo yes || echo NO)"; echo "python $UPB_PY"; } > "$PV"
[[ -e "$RUN/DONOR_RECEIPT.json" ]] || cp "${UPB_DONOR_RECEIPT:-$UPB_REPO/experiments/r9/v3/DONOR_RECEIPT.json}" "$RUN/DONOR_RECEIPT.json"
exec "$UPB_PY" "$UPB_REPO/upbn/acquire3.py" --parent "$PARENT" --model-dir "$UPB_FOUNDATION" --pocket-root "$UPB_POCKET_ROOT" \
  --donor-manifest "$DONOR" --donor-dev-manifest "$DONOR_DEV" --donor-language "$DONOR_LANG" \
  --replay-manifest "$REPLAY" --replay-dev-manifest "$UPB_STAGE/data/mls23clean/dev.jsonl" --out "$RUN/train" "$@"

=== FILE (repository UPB): experiments/nc1/fetch.sh ===
# Sourced by collect.sh and preserve_score.sh (needs X = the cycle's runtime directory and UPB_PEER_SSH).
# upb_fetch ARM NAME   bring $X/ARM/NAME (a finished generation directory: it holds results.json) from the peer.
#   returns 0 = present here (already, or fetched now), 1 = the peer does not have it (yet), 2 = error
# The transfer goes into a temporary directory and is moved into place only when the pipe succeeded AND the number of
# files equals the peer's: an interrupted transfer used to leave results.json and part of the audio, and every later
# run took the directory as complete (independent review, 2026-12-13). A peer that cannot be reached is an error, not
# "not ready".
upb_fetch() {
  local arm=$1 name=$2 dst tmp rc n_remote n_local
  # names start with a letter or a digit: "..", "." and a leading "-" (an option for tar) are not names
  if ! [[ "$arm" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ && "$name" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then echo "refused: '$arm' / '$name' is not a plain name" >&2; return 2; fi
  dst="$X/$arm/$name"
  [[ -s "$dst/results.json" ]] && return 0
  rc=0; ssh -o BatchMode=yes -o ConnectTimeout=15 "$UPB_PEER_SSH" "test -s ~/upb-runtime/exp/nc1/$arm/$name/results.json" || rc=$?      # (safe under set -e)
  if (( rc == 1 )); then return 1; fi
  if (( rc != 0 )); then echo "fetch error: the peer could not be asked about $arm/$name (ssh exit $rc)" >&2; return 2; fi
  mkdir -p "$X/$arm"; tmp=$(mktemp -d "$X/$arm/.fetch_$name.XXXXXX")
  local ok=0
  ssh -o BatchMode=yes -o ConnectTimeout=15 "$UPB_PEER_SSH" "cd ~/upb-runtime/exp/nc1/$arm && tar cf - -- $name" | tar xf - -C "$tmp"
  if [[ "${PIPESTATUS[0]}" == 0 && "${PIPESTATUS[1]}" == 0 && -s "$tmp/$name/results.json" ]]; then ok=1; fi
  if (( ok )); then
    # files AND bytes must equal the peer's (a truncated file keeps the count); the marker keeps a login banner out
    n_remote=$(ssh -o BatchMode=yes -o ConnectTimeout=15 "$UPB_PEER_SSH" "cd ~/upb-runtime/exp/nc1/$arm/$name && echo UPBSUM \$(find . -type f | wc -l) \$(find . -type f -printf '%s\n' | awk '{s+=\$1} END {print s+0}')" | awk '$1 == "UPBSUM" {print $2 "/" $3}')
    n_local="$(find "$tmp/$name" -type f | wc -l | tr -dc 0-9)/$(find "$tmp/$name" -type f -printf '%s\n' | awk '{s+=$1} END {print s+0}')"
    if [[ -n "$n_remote" && "$n_remote" == "$n_local" ]]; then
      [[ -e "$dst" ]] && mv "$dst" "$dst.partial_$(date -u +%Y%m%dT%H%M%SZ).$$"
      if [[ ! -e "$dst" ]] && mv "$tmp/$name" "$dst"; then rmdir "$tmp"; echo "fetched $arm $name (files/bytes $n_local)"; return 0; fi
    fi
    echo "fetch error: $arm/$name is $n_local (files/bytes) here, $n_remote on the peer" >&2
  else
    echo "fetch error: the transfer of $arm/$name did not complete" >&2
  fi
  mv "$tmp" "$X/$arm/.fetch_failed_$name.$(date -u +%Y%m%dT%H%M%SZ)"; return 2
}

=== FILE (repository UPB): experiments/nc1/verdicts.py ===
#!/usr/bin/env python3
"""Verdicts of an acquisition / retention cycle from its joint tables, by rules given as data (pure Python).

Why a tool: the verdicts of cycle NC1 were first worked out by hand from the tables. The rules below are the ones
written before the readouts (docs/NEXT_CYCLE.md); encoding them makes three mistakes impossible:
- a capability whose evaluator FAILED ITS OWN CONTROL (the arm that never saw it is not "absent") gets no verdict:
  every statement about it is UNSUPPORTED (fail-closed), whatever its numbers look like;
- a retention or acquisition verdict needs the JOINT count (marked AND identity); a table that holds only the
  marking is INCONCLUSIVE, never a success;
- a deleted or unread token is never counted as marked or identified: the counts are taken from the table's own
  fields and must not exceed the tokens read.

Tables are the JSON files written by experiments/r9/next/joint_table.py (systems -> contrast -> counts).
Plan (JSON):
  {"capabilities": {
     "A": {"table": "zx", "contrast": "zˤ|z", "kind": "joint", "acquired_min": 100, "spread": 18,
           "absent_arm": "B", "parent": "parent"},
     "B": {"table": "hx", "contrast": "ħ|h|ħ", "kind": "margin", "acquired_min": 0.60, "absent_max": 0.40,
           "control_arm": "A"}},
   "arms": {"A": {"has": ["A"]}, "B": {"has": ["B"]}, "AB": {"has": ["A", "B"], "retains": "A"}, ...}}
usage: verdicts.py PLAN.json OUT.json NAME=TABLE.json [NAME=TABLE.json ...]"""
import json
import math
import sys

COUNT_KEYS = ("target_read", "target_scored", "marked", "decoded_identity", "marked_and_identity", "twin_read", "twin_scored", "twin_marked", "twin_decoded_twin")

UNSUPPORTED, INCONCLUSIVE = "UNSUPPORTED", "INCONCLUSIVE"


def counts(table: dict, arm: str, contrast: str):
    """The contrast's counts for one arm, or None. Refuses counts that cannot be right (pure)."""
    row = ((table.get("systems") or {}).get(arm) or {}).get(contrast)
    if row is None:
        return None
    def above(a, b, what):
        if row.get(a) is not None and row.get(b) is not None and row[a] > row[b]:
            raise ValueError(f"{arm} {contrast}: {a} = {row[a]} exceeds {b} = {row[b]} ({what})")

    for k in COUNT_KEYS:                           # the COUNTS only: other fields of a row may be any number
        v = row.get(k)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
            raise ValueError(f"{arm} {contrast}: {k} = {v!r} is not a count")
    above("target_scored", "target_read", "the probe cannot score more tokens than were read")
    above("marked", "target_scored", "marked tokens are scored tokens")
    above("marked_and_identity", "target_scored", "joint tokens are scored tokens")
    above("marked_and_identity", "marked", "joint tokens are marked tokens")
    above("marked_and_identity", "decoded_identity", "joint tokens are identified tokens")
    above("decoded_identity", "target_read", "identified tokens are read tokens")
    above("twin_scored", "twin_read", "the probe cannot score more twin tokens than were read")
    above("twin_marked", "twin_scored", "marked twin tokens are scored twin tokens")
    return row


def margin(row: dict):
    """Marked recall minus the twin's false-alarm rate, or None when either denominator is empty (pure)."""
    if not row or not row.get("target_scored") or not row.get("twin_scored") or row.get("marked") is None or row.get("twin_marked") is None:
        return None
    return row["marked"] / row["target_scored"] - row["twin_marked"] / row["twin_scored"]


def evaluator_status(cap: dict, tables: dict) -> dict:
    """Is the capability's measure usable? A 'margin' capability must show its control arm (never trained on it)
    BELOW the absence ceiling; a 'joint' capability must have joint counts in the table for its absent arm."""
    if cap.get("kind") not in ("joint", "margin"):
        raise ValueError(f"unknown capability kind {cap.get('kind')!r} (joint, margin)")
    if cap["kind"] == "joint" and not (cap.get("spread", -1) >= 0 and cap.get("acquired_min", 0) > 0):
        raise ValueError("a joint capability needs spread >= 0 and acquired_min > 0")
    if cap["kind"] == "margin" and not cap.get("absent_max", 1) < cap.get("acquired_min", 0):
        raise ValueError("a margin capability needs absent_max < acquired_min")
    t = tables.get(cap["table"])
    if t is None:
        return {"status": UNSUPPORTED, "reason": f"table {cap['table']} not given"}
    if cap["kind"] == "margin":
        ctrl = cap.get("control_arm")
        m = margin(counts(t, ctrl, cap["contrast"])) if ctrl else None
        if m is None:
            return {"status": UNSUPPORTED, "reason": "no control arm measured: the measure was never shown to read 'absent'"}
        if m > cap["absent_max"]:
            return {"status": UNSUPPORTED, "control_arm": ctrl, "control_margin": round(m, 4),
                    "reason": f"the control arm, which never trained the capability, reads {m:.2f} (ceiling for 'absent': {cap['absent_max']})"}
        return {"status": "SUPPORTED", "control_arm": ctrl, "control_margin": round(m, 4)}
    row = counts(t, cap.get("absent_arm"), cap["contrast"]) if cap.get("absent_arm") else None
    v = value(cap, row)
    if v is None:
        return {"status": UNSUPPORTED, "reason": "no joint count (or no scored token) for the arm that never trained the capability"}
    if v + cap["spread"] >= cap["acquired_min"]:      # the control must read ABSENT, as for a margin capability
        return {"status": UNSUPPORTED, "absent_arm": cap["absent_arm"], "absent_level": v,
                "reason": f"the arm that never trained the capability reads {v}, within {cap['spread']} of the acquisition threshold {cap['acquired_min']}"}
    return {"status": "SUPPORTED", "absent_arm": cap["absent_arm"], "absent_level": v}


def value(cap: dict, row: dict):
    if row is None:
        return None
    if cap["kind"] == "margin":
        return margin(row)
    if not row.get("target_read") or not row.get("target_scored"):
        return None                                # nothing read or scored: no measurement, never a zero
    return row.get("marked_and_identity")          # joint only: marking alone is not a value of this capability


def judge(plan: dict, tables: dict) -> dict:
    out = {"schema": "upb-cycle-verdicts/1", "evaluators": {}, "arms": {}}
    for name, cap in plan["capabilities"].items():
        out["evaluators"][name] = evaluator_status(cap, tables)
    for arm, spec in plan["arms"].items():
        res = {}
        for name, cap in plan["capabilities"].items():
            ev = out["evaluators"][name]
            t = tables.get(cap["table"])
            row = counts(t, arm, cap["contrast"]) if t else None
            v = value(cap, row)
            entry = {"value": None if v is None else round(v, 4)}
            if row is not None and cap["kind"] == "joint":
                entry["marked"] = row.get("marked")
            if ev["status"] != "SUPPORTED":
                entry["verdict"] = UNSUPPORTED
            elif v is None:
                entry["verdict"] = INCONCLUSIVE
                entry["reason"] = "arm not in the table" if row is None else \
                    ("no token scored on one side of the pair" if cap["kind"] == "margin" else "no joint count or no scored token (marking alone is not a verdict)")
            elif cap["kind"] == "joint":
                absent = ev["absent_level"]
                if spec.get("retains") == name:
                    entry["verdict"] = "RETAINED" if v >= cap["acquired_min"] else "FORGOTTEN" if v <= absent + cap["spread"] else "PARTIAL"
                elif name in spec.get("has", ()):
                    entry["verdict"] = "ACQUIRED" if v >= cap["acquired_min"] else "NOT_ACQUIRED" if v <= absent + cap["spread"] else "PARTIAL"
                else:
                    entry["verdict"] = "ABSENT" if v <= absent + cap["spread"] else "PRESENT_WITHOUT_ITS_ROWS"
            else:
                if name in spec.get("has", ()) or spec.get("retains") == name:
                    entry["verdict"] = ("RETAINED" if spec.get("retains") == name else "ACQUIRED") if v >= cap["acquired_min"] else \
                        ("FORGOTTEN" if spec.get("retains") == name else "NOT_ACQUIRED") if v <= cap["absent_max"] else "PARTIAL"
                else:
                    entry["verdict"] = "ABSENT" if v <= cap["absent_max"] else "PRESENT_WITHOUT_ITS_ROWS"
            res[name] = entry
        out["arms"][arm] = res
    return out


def main(argv):
    if len(argv) < 3:
        print(__doc__, file=sys.stderr); return 2
    plan = json.load(open(argv[0], encoding="utf-8"))
    tables = {x.split("=", 1)[0]: json.load(open(x.split("=", 1)[1], encoding="utf-8")) for x in argv[2:]}
    out = judge(plan, tables)
    json.dump(out, open(argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for name, ev in out["evaluators"].items():
        print(f"evaluator of {name}: {ev['status']}" + (f" — {ev['reason']}" if ev.get("reason") else ""))
    for arm, res in out["arms"].items():
        print(f"{arm:10} " + "   ".join(f"{k}: {v['verdict']} ({v['value']})" for k, v in res.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

=== FILE (repository UPB): tests/test_standalone_guards.py ===
"""Fail-closed guards of the standalone launchers (standalone/guards.sh, standalone/budget.py): pure checks, no GPU.
Each case is a way a training could have started without what the rules require (ledger D12-07, D12-11, D12-12)."""
import calendar
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")


def load_budget():
    spec = importlib.util.spec_from_file_location("sa_budget", os.path.join(ROOT, "standalone", "budget.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def test_case_a_standalone_entry_the_budget_guard_would_not_count_is_refused():
    b = load_budget()
    b.uncounted([{"id": "SA-nc1-A-TRAIN"}, {"id": "SA-x"}], "queue")                 # counted ids: accepted
    for bad in ([{"id": "R10-arm"}], [{"id": "nc1-A-TRAIN"}], [{"name": "no id"}], ["not an entry"], [{"id": "SA-ok"}, {"id": "mytest"}]):
        with pytest.raises(SystemExit, match="would not be counted"):
            b.uncounted(bad, "queue")


def world(tmp_path, trainer=b"print('trainer r6')\n", listed=None, stage="R6P", stage_rev="r6", age_s=60, status="COMPLETE", checked=True, tamper_ledger=False):
    """A checkout with one trainer file, a campaign root with the pinned source list, a ledger and a gate result."""
    repo, r9 = tmp_path / "repo", tmp_path / "r9"
    (repo / "upbn").mkdir(parents=True); (r9 / "audit").mkdir(parents=True); (r9 / "v6").mkdir(); (r9 / "v5").mkdir()
    (repo / "upbn" / "acquire3.py").write_bytes(trainer)
    h = hashlib.sha256(listed if listed is not None else trainer).hexdigest()
    (r9 / "v6" / "SOURCES.sha256").write_text(f"{h}  upbn/acquire3.py\n{'0' * 64}  run_acq3_train.sh\n")
    (r9 / "v5" / "SOURCES.sha256").write_text(f"{hashlib.sha256(b'revision 5').hexdigest()}  upbn/acquire3.py\n")
    ledger = r9 / "audit" / "AUDIT_LEDGER.json"
    ledger.write_text(json.dumps({"stages": ["NC1", "R6P"], "stage_revision": {"NC1": "r5", "R6P": "r6"},
                                  "revisions": {"r5": {"sources_file": "v5/SOURCES.sha256"}, "r6": {"sources_file": "v6/SOURCES.sha256"}},
                                  "final_revision": {"sources_file": "v5/SOURCES.sha256"}}))
    sha = hashlib.sha256(ledger.read_bytes()).hexdigest()
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps({"status": status, "evidence_checked": checked, "ledger_sha256": sha, "stage": stage,
                                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - age_s))}))
    if tamper_ledger:
        ledger.write_text(ledger.read_text() + " ")
    return repo, ledger, gate


def run_gate(tmp_path, steps, repo=None, ledger=None, gate=None, want="R6P", extra_env=None):
    env = {**os.environ, "UPB_PY": sys.executable, "UPB_REPO": str(repo or tmp_path), "UPB_GATE_RESULT": str(gate or ""), "UPB_LEDGER": str(ledger or ""),
           "UPB_GATE_STAGE": want, **(extra_env or {})}
    d = tmp_path / f"guards_{time.time_ns()}"
    r = subprocess.run(["bash", "-c", f'. "{ROOT}/standalone/guards.sh"; upb_guard_gate "{d}" "{steps}"'], env=env, capture_output=True, text=True)
    return r.returncode, r.stderr, (d / "gate.txt").read_text() if (d / "gate.txt").exists() else ""


def test_a_bounded_smoke_needs_no_gate_and_a_training_without_one_is_refused(tmp_path):
    rc, _, txt = run_gate(tmp_path, 6)
    assert rc == 0 and "bounded smoke" in txt
    rc, err, txt = run_gate(tmp_path, 1000)
    assert rc != 0 and "needs a passing ledger gate" in err and not txt


def test_a_valid_gate_of_the_checkouts_revision_is_accepted(tmp_path):
    repo, ledger, gate = world(tmp_path)
    rc, err, txt = run_gate(tmp_path, 1000, repo, ledger, gate)
    assert rc == 0, err
    assert "stage R6P, trainer revision r6" in txt


@pytest.mark.parametrize("kw,why", [
    ({"stage": "NC1"}, "asks for stage R6P"),                       # a gate of ANOTHER stage, whatever its revision
    ({"listed": b"other bytes"}, "is not revision r6"),             # the checkout's trainer differs from the pinned list
    ({"age_s": 90000}, "gate result refused"),                      # older than 24 hours
    ({"age_s": -3600}, "gate result refused"),                      # dated in the future
    ({"status": "BLOCKED"}, "gate result refused"),
    ({"checked": False}, "gate result refused"),                    # a gate computed without reading its evidence
    ({"tamper_ledger": True}, "gate result refused"),               # the installed ledger is not the one the gate was made from
    ({"stage": "UNKNOWN"}, "not in the ledger")])
def test_case_gate_bypasses_are_refused(tmp_path, kw, why):
    repo, ledger, gate = world(tmp_path, **kw)
    rc, err, txt = run_gate(tmp_path, 1000, repo, ledger, gate)
    assert rc != 0 and why in err and not txt


def test_a_gate_file_that_is_not_json_or_is_missing_is_refused(tmp_path):
    repo, ledger, gate = world(tmp_path)
    gate.write_text("{not json")
    assert run_gate(tmp_path, 1000, repo, ledger, gate)[0] != 0
    assert run_gate(tmp_path, 1000, repo, ledger, tmp_path / "absent.json")[0] != 0
    assert calendar.timegm(time.gmtime()) > 0


def run_donor(tmp_path, manifest, receipt, dev="", lang=""):
    env = {**os.environ, "UPB_PY": sys.executable}
    d = tmp_path / f"g_{time.time_ns()}"
    r = subprocess.run(["bash", "-c", f'. "{ROOT}/standalone/guards.sh"; upb_guard_donor "{manifest}" "{receipt}" "{d}" "{dev}" "{lang}"'], env=env, capture_output=True, text=True)
    return r.returncode, r.stderr


def test_case_new_speech_without_a_licence_receipt_is_refused(tmp_path):
    """Supervised track: no donor set other than the default enters a training without a record that names the
    manifest by hash and states its source and licence."""
    man = tmp_path / "R1.jsonl"; man.write_text('{"filename": "fr__x"}\n')
    sha = hashlib.sha256(man.read_bytes()).hexdigest()
    good = {"manifest_sha256": sha, "source": "Multilingual LibriSpeech, French", "licence": "CC BY 4.0", "licence_status": "RECORDED"}
    rec = tmp_path / "receipt.json"; rec.write_text(json.dumps(good))
    assert run_donor(tmp_path, man, rec)[0] == 0
    for change, why in (({"manifest_sha256": "0" * 64}, "another file"), ({"licence": ""}, "licence"), ({"source": None}, "source"),
                        ({"licence_status": "TO CONFIRM"}, "licence_status")):
        rec.write_text(json.dumps({**good, **change}))
        rc, err = run_donor(tmp_path, man, rec)
        assert rc != 0 and why in err
    assert run_donor(tmp_path, man, tmp_path / "absent.json")[0] != 0 and run_donor(tmp_path, man, "")[0] != 0
    man.write_text('{"filename": "fr__y"}\n')                                 # the manifest changed after the receipt was written
    rec.write_text(json.dumps(good))
    assert run_donor(tmp_path, man, rec)[0] != 0


# --- regression cases from the independent code review of 2026-12-13 ------------------------------------------------
def test_case_a_gate_of_another_stage_is_refused_even_with_the_same_trainer(tmp_path):
    repo, ledger, gate = world(tmp_path)                       # a valid R6P gate
    rc, err, _ = run_gate(tmp_path, 1000, repo, ledger, gate, want="NC1")
    assert rc != 0 and "asks for stage NC1" in err
    rc, err, _ = run_gate(tmp_path, 1000, repo, ledger, gate, want="")
    assert rc != 0 and "must name its stage" in err


def test_case_step_counts_that_bash_and_the_trainer_read_differently_are_refused(tmp_path):
    """012 is ten in shell arithmetic and twelve for the trainer; an empty or non-numeric value was zero."""
    for bad in ("012", "008", "", "foo", "1e3", "-5", "0", "9223372036854775808", "18446744073709551616", "1000000000"):
        rc, err, txt = run_gate(tmp_path, bad)                 # the two huge ones overflow shell arithmetic to a negative number
        assert rc != 0 and "not a plain positive integer" in err and not txt, bad
    rc, _, txt = run_gate(tmp_path, 1000, extra_env={"UPB_SMOKE_MAX_STEPS": "100000"})      # the cap is not the caller's to raise
    assert rc != 0 and not txt
    assert run_gate(tmp_path, 10)[0] == 0 and run_gate(tmp_path, 11)[0] != 0


def test_case_a_trainer_file_unknown_to_the_pinned_list_is_refused(tmp_path):
    repo, ledger, gate = world(tmp_path)
    (repo / "upbn" / "extra_objective.py").write_text("x = 1\n")
    rc, err, _ = run_gate(tmp_path, 1000, repo, ledger, gate)
    assert rc != 0 and "extra_objective.py" in err
    (repo / "upbn" / "extra_objective.py").unlink()
    (repo / "upbn" / "sub").mkdir(); (repo / "upbn" / "sub" / "loss.py").write_text("x = 1\n")      # a sub-package counts too
    rc, err, _ = run_gate(tmp_path, 1000, repo, ledger, gate)
    assert rc != 0 and "upbn/sub/loss.py" in err


def run_args(*args):
    r = subprocess.run(["bash", "-c", f'. "{ROOT}/standalone/guards.sh"; upb_guard_args "$@"', "x", *args], capture_output=True, text=True)
    return r.returncode, r.stderr


def test_case_options_the_launcher_sets_cannot_be_overridden_or_abbreviated():
    assert run_args("--scope", "joint", "--steps", "1000", "--parent-weights", "ema", "--stop-at", "3", "--seed", "1")[0] == 0
    for bad in (["--donor-manifest", "/x.jsonl"], ["--donor-manifest=/x.jsonl"], ["--out", "/elsewhere"], ["--o=/elsewhere"], ["--replay-manifest", "/r"],
                ["--parent", "/p.pt"], ["--paren", "/p.pt"], ["--donor-lang", "de"], ["--step", "1000"], ["--ste=1000"], ["--model-dir", "/m"]):
        rc, err = run_args("--scope", "joint", *bad)
        assert rc != 0 and "refused" in err, bad


# --- follow-up review of 2026-12-13 ---------------------------------------------------------------------------------
def test_case_the_receipt_covers_the_development_manifest_and_the_language(tmp_path):
    man = tmp_path / "R1.jsonl"; man.write_text('{"filename": "fr__x"}\n')
    dev = tmp_path / "dev.jsonl"; dev.write_text('{"filename": "fr__d"}\n')
    other = tmp_path / "other_dev.jsonl"; other.write_text('{"filename": "unlicensed"}\n')
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    rec = tmp_path / "receipt.json"
    rec.write_text(json.dumps({"manifest_sha256": sha(man), "dev_manifest_sha256": sha(dev), "language": "fr", "source": "S", "licence": "CC BY 4.0", "licence_status": "RECORDED"}))
    assert run_donor(tmp_path, man, rec, dev, "fr")[0] == 0
    rc, err = run_donor(tmp_path, man, rec, other, "fr")
    assert rc != 0 and "dev_manifest_sha256" in err
    rc, err = run_donor(tmp_path, man, rec, dev, "xx")
    assert rc != 0 and "language" in err


def launcher(tmp_path, *args, env=None):
    """run_train.sh itself, with a configuration that points nowhere real: every case here must be refused BEFORE the
    trainer could start, so nothing heavy is ever executed."""
    cfg_root = tmp_path / "checkout"
    if not cfg_root.exists():
        (cfg_root / "standalone").mkdir(parents=True); (cfg_root / "config").mkdir()
        for f in ("run_train.sh", "guards.sh", "env.sh"):
            (cfg_root / "standalone" / f).write_text(open(os.path.join(ROOT, "standalone", f)).read())
        rt = tmp_path / "rt"; rt.mkdir()
        (cfg_root / "config" / "local.env").write_text("\n".join(f"{k}={v}" for k, v in {
            "UPB_PY": sys.executable, "UPB_RUNTIME": rt, "UPB_FOUNDATION": rt, "UPB_HF_HOME": rt, "UPB_POCKET_ROOT": rt, "UPB_PHONEME_ROOT": rt,
            "UPB_STAGE": rt, "UPB_STIT_HISTORICAL": rt, "UPB_MIN_FREE_GB": 0}.items()) + "\n")
    parent = tmp_path / "parent.pt"; parent.write_bytes(b"x")
    e = {k: v for k, v in os.environ.items() if not k.startswith("UPB_")}
    r = subprocess.run(["bash", str(cfg_root / "standalone" / "run_train.sh"), str(tmp_path / "run"), str(parent), *args], env={**e, **(env or {})}, capture_output=True, text=True)
    return r.returncode, r.stderr


def test_case_the_launcher_itself_refuses_overrides_overflow_and_partial_donor_settings(tmp_path):
    """The guard functions are tested above; this runs run_train.sh, so removing a guard CALL from the launcher fails here."""
    rc, err = launcher(tmp_path, "--scope", "joint", "--donor-manifest", "/unlicensed.jsonl")
    assert rc == 4 and "set by the launcher" in err
    rc, err = launcher(tmp_path, "--steps", "9223372036854775808", "--stop-at", "1000")
    assert rc == 4 and "not a plain positive integer" in err
    rc, err = launcher(tmp_path, "--step", "1000")
    assert rc == 4 and "abbreviates --steps" in err
    rc, err = launcher(tmp_path, "--steps", "1000")                                         # a real training without any gate
    assert rc == 4 and ("must name its stage" in err or "needs a passing ledger gate" in err)
    rc, err = launcher(tmp_path, "--steps", "6", env={"UPB_STAGE_ESTIMATE_H": "0.05", "UPB_DONOR_LANGUAGE": "de"})    # a language alone
    assert rc == 4 and "go together" in err
    done = tmp_path / "run" / "train"; done.mkdir(parents=True); (done / "results.json").write_text("{}")
    before = sorted(os.listdir(tmp_path / "run"))
    rc, err = launcher(tmp_path, "--steps", "6")
    assert rc == 6 and "finished or stopped run" in err and sorted(os.listdir(tmp_path / "run")) == before      # nothing written into a finished run

=== DIFF (toolkit STIT, second-round corrections with tests) ===
diff --git a/src/stit/identity.py b/src/stit/identity.py
index d66e0b1..f0f0948 100644
--- a/src/stit/identity.py
+++ b/src/stit/identity.py
@@ -31,7 +31,7 @@ from __future__ import annotations
 import hashlib
 import math
 
-NAME, VERSION, SCHEMA = "identity", "2", "stit.identity/0"  # version 2: independent review of 2026-12-13
+NAME, VERSION, SCHEMA = "identity", "3", "stit.identity/0"  # 3: follow-up review of 2026-12-13
 MIN_PER_HALF, AUC_GATE, BACC_GATE, MAX_CONTROL_FA = 20, 0.90, 0.85, 0.05
 VALIDATED, REJECTED, NOT_TESTED, INCONCLUSIVE = "validated", "rejected", "not_tested", "INCONCLUSIVE"
 ONE_VS_REST, PAIR = "one_vs_rest", "pair"
@@ -44,7 +44,7 @@ def account(tokens: list) -> dict:
     for t in tokens:
         c = out.setdefault(str(t["target"]), {"n": 0, "correct": 0, "substituted": 0, "deleted": 0, "decoded": {}})
         c["n"] += 1
-        if t.get("op") == "del" or t.get("decoded") is None:  # the same tokens have no evidence (`deleted`)
+        if deleted(t):  # the same tokens have no evidence (`deleted`)
             c["deleted"] += 1
             continue
         d = str(t["decoded"])
@@ -61,8 +61,9 @@ def _symbols(x, what: str) -> set:
 
 
 def deleted(token: dict) -> bool:
-    """The expected segment has no realisation: an alignment deletion, or a row that says nothing was decoded."""
-    return token.get("op") == "del" or ("decoded" in token and token["decoded"] is None)
+    """The expected segment has no realisation: an alignment deletion, or nothing decoded (a missing `decoded`
+    field counts as nothing decoded). `account`, `evidence` and through it every judgment use this one test."""
+    return token.get("op") == "del" or token.get("decoded") is None
 
 
 def evidence(token: dict, positive, mode: str = ONE_VS_REST, negative=()):
@@ -78,10 +79,13 @@ def evidence(token: dict, positive, mode: str = ONE_VS_REST, negative=()):
         return None
     floor = token.get("floor")
     floor = 0.001 if floor is None else float(floor)
-    if not floor > 0:
-        raise ValueError(f"the extraction floor must be positive, got {floor!r}")
-    vals = {k: float(v) for k, v in post.items()}
-    if any(not math.isfinite(v) for v in vals.values()):
+    if not (math.isfinite(floor) and floor > 0):
+        raise ValueError(f"the extraction floor must be a positive finite number, got {floor!r}")
+    try:
+        vals = {k: float(v) for k, v in post.items()}
+    except (TypeError, ValueError):
+        return None
+    if any(not math.isfinite(v) or v < 0 for v in vals.values()):  # one bad posterior makes the whole window unreadable
         return None
     p = max([vals.get(s, 0.0) for s in pos] + [0.0])
     if p < floor:
@@ -124,11 +128,11 @@ def _threshold(pos: list, neg: list):
     if not any(v is not None for v in pos):
         return None
     best = (-1.0, math.inf)
-    for t in finite + [math.inf]:  # +inf = "nothing is positive": allowed to win
+    for t in finite:
         s = sum(_is_pos(v, t) for v in pos) / len(pos) + sum(not _is_pos(v, t) for v in neg) / len(neg)
         if s > best[0]:
             best = (s, t)
-    return best[1]
+    return best[1] if math.isfinite(best[1]) else None  # always a finite number (a cell is stored as JSON) or nothing
 
 
 def calibrate(
@@ -264,7 +268,9 @@ def calibrate(
 
 def judge(token: dict, cell: dict):
     """True / False for a VALIDATED cell (False without evidence); None when the cell may not be used (pure)."""
-    if cell.get("status") != VALIDATED:
+    if (
+        cell.get("status") != VALIDATED or cell.get("mode") != ONE_VS_REST
+    ):  # a pair-mode cell of an older version is not identity
         return None
     return _is_pos(
         evidence(token, cell["positive_symbols"], cell["mode"], cell.get("negative_symbols") or ()), cell["threshold"]
@@ -283,6 +289,11 @@ def joint(tokens: list, target: str, twin: str, cell: dict) -> dict:
         raise ValueError("target and twin are the same segment")
     tg = [t for t in tokens if str(t["target"]) == target]
     tw = [t for t in tokens if str(t["target"]) == twin]
+    for t in (
+        tg + tw
+    ):  # the probe's judgment is a truth value or absent: 1 / 0 from a table are accepted, anything else refused
+        if t.get("marked") is not None and t["marked"] not in (True, False, 0, 1):
+            raise ValueError(f"marked must be true, false or absent, got {t['marked']!r}")
     probed = [t for t in tg if t.get("marked") is not None]
     out = {
         "schema": SCHEMA,
@@ -300,8 +311,8 @@ def joint(tokens: list, target: str, twin: str, cell: dict) -> dict:
     def inconclusive(reason):
         return {**out, "status": INCONCLUSIVE, "reason": reason, "claim": claim({**out, "status": INCONCLUSIVE})}
 
-    if cell.get("status") != VALIDATED:
-        return inconclusive(f"identity cell {cell.get('name')!r} is {cell.get('status')}")
+    if cell.get("status") != VALIDATED or cell.get("mode") != ONE_VS_REST:
+        return inconclusive(f"identity cell {cell.get('name')!r} is {cell.get('status')} in mode {cell.get('mode')}")
     if target not in cell.get("positive_targets", ()):
         raise ValueError(
             f"the cell {cell.get('name')!r} was calibrated for {cell.get('positive_targets')}, not for {target!r}"
@@ -317,7 +328,9 @@ def joint(tokens: list, target: str, twin: str, cell: dict) -> dict:
             "identity": sum(ident),
             "without_evidence": sum(v is None for v in ev),
             "identity_on_probed": sum(i for i, t in zip(ident, tg) if t.get("marked") is not None),
-            "marked_and_identity": sum(i and t.get("marked") is True for i, t in zip(ident, tg)),
+            "marked_and_identity": sum(
+                i and bool(t.get("marked")) for i, t in zip(ident, tg)
+            ),  # the same truth test as `marked`
             "twin_judged_positive": sum(_is_pos(v, cell["threshold"]) for v in tw_ev),
             "twin_without_evidence": sum(v is None for v in tw_ev),
         }
diff --git a/src/stit/select.py b/src/stit/select.py
index 2269f72..ab5991a 100644
--- a/src/stit/select.py
+++ b/src/stit/select.py
@@ -49,7 +49,7 @@ from collections import Counter
 
 from . import phonetics
 
-NAME, VERSION, SCHEMA = "select", "3", "stit.selection/0"  # 3: tie requeue that could not terminate (2026-12-13)
+NAME, VERSION, SCHEMA = "select", "4", "stit.selection/0"  # 4: exact ties, progress guard (2026-12-13)
 
 
 PROFILE_KEYS = {
@@ -83,6 +83,7 @@ PROFILES = {
         "weights": "uniform",
         "speaker_bonus": 1.0,
         "speaker_target": 5,
+        "other_weight": 0.05,
     },
 }
 
@@ -106,6 +107,8 @@ def admissible(rows: list, exclude: dict | None = None, min_s: float = 0.0, max_
     bad = set(ex) - {"ids", "speakers", "texts"}
     if bad:  # a misspelled key would silently exclude nothing
         raise ValueError(f"unknown exclude keys {sorted(bad)} (ids, speakers, texts)")
+    if any(isinstance(v, str) or v is None for v in ex.values()):  # a bare string would be split into characters
+        raise TypeError("exclude values must be collections (lists) of ids, speakers or texts")
     ids, spk = set(map(str, ex.get("ids", ()))), set(map(str, ex.get("speakers", ())))
     txt = {" ".join(str(t).lower().split()) for t in ex.get("texts", ())}  # the same normalisation as the rows'
     keep, why = [], Counter()
@@ -162,6 +165,8 @@ def greedy(
     pool, removed = admissible(rows, exclude, min_s, max_s)
     us = [units_of(r["ipa"], context) for r in pool]
     w = _weights(us, weights)
+    if isinstance(prof.get("protect"), str):
+        raise TypeError("protect must be a collection of units, not a string")
     protect = set(prof.get("protect") or ())
     if profile == "retention" and not protect:
         raise ValueError("the retention profile needs protect: pass {**PROFILES['retention'], 'protect': [...]}")
@@ -176,10 +181,18 @@ def greedy(
     if utility not in ("log", "target"):
         raise ValueError(f"unknown utility {utility!r} (log, target)")
     targets = [x for t in (t_phone, t_ctx) for x in (t.values() if isinstance(t, dict) else [t])]
-    if any(not x >= 1 for x in targets) or residual < 0 or bonus < 0 or spk_target < 0:
-        raise ValueError("targets must be >= 1; residual, speaker_bonus and speaker_target must be >= 0")
+    ow = float(prof.get("other_weight", 0.05))
+    if (
+        any(not x >= 1 for x in targets)
+        or spk_target < 0
+        or any(not (math.isfinite(x) and x >= 0) for x in (residual, bonus, cw, ow))
+    ):
+        raise ValueError("targets must be >= 1; residual, speaker_bonus, context_weight, other_weight finite and >= 0")
     if "other_weight" in prof and not protect:
         raise ValueError("other_weight without protect: a retention profile needs the units to protect")
+    quality = [1.0 if r.get("quality") is None else float(r["quality"]) for r in pool]
+    if any(not (math.isfinite(q) and q >= 0) for q in quality):
+        raise ValueError("a row's quality must be a finite number >= 0 (or absent)")
     us_counts = [sorted(Counter(u).items()) for u in us]  # (unit, occurrences in the row): repeats count as repeats
     cnt: Counter = Counter()
     per_spk: Counter = Counter()
@@ -202,32 +215,36 @@ def greedy(
             g += w[u] * sum(step(u, cnt[u] + k) for k in range(n))
             if bonus and len(unit_spk.get(u, ())) < spk_target and sp not in unit_spk.get(u, ()):
                 g += w[u] * bonus
-        q = pool[i].get("quality")
-        return g * (1.0 if q is None else float(q)) / float(pool[i]["duration"])
+        return g * quality[i] / float(pool[i]["duration"])
 
-    heap = [(-gain(i), str(pool[i].get("id")), i) for i in range(len(pool))]
+    def bound(i: int) -> float:
+        """The row's (negated) gain, rounded to nine decimals: gains equal up to rounding noise become EQUAL, so the
+        heap's own order (gain, then id) decides ties exactly, for any number of tied rows."""
+        return round(-gain(i), 9)
+
+    heap = [(bound(i), str(pool[i].get("id")), i) for i in range(len(pool))]
     heapq.heapify(heap)
     chosen, total = [], 0.0
-    pops, limit = 0, 50 * len(pool) + 1000  # a lazy greedy pops each row a few times; far beyond that is a defect
+    stale = (
+        0  # consecutive requeues without a row chosen or dropped: a correct lazy greedy cannot exceed the heap's size
+    )
     while heap:
-        pops += 1
-        if pops > limit:
-            raise RuntimeError("selection does not terminate (internal error): refusing to loop")
         g, key, i = heapq.heappop(heap)
         d, sp = float(pool[i]["duration"]), str(pool[i].get("speaker"))
         if total + d > budget_s or (speaker_cap_s is not None and per_spk[sp] + d > speaker_cap_s):
+            stale = 0
             continue  # does not fit: dropped for good (totals only grow)
-        fresh = -gain(i)
-        # its gain went down since it was queued, or it now ties with a smaller id: requeue. A tie is requeued AT
-        # the other row's stored gain, so that the id decides the order: requeued at its own value, a gain smaller
-        # by rounding noise put the row back on top and the loop never ended (found by the consumer-side
-        # integration test, 2026-12-13).
-        if heap and fresh > heap[0][0] + 1e-12:
+        fresh = bound(i)
+        if heap and (fresh, key) > (
+            heap[0][0],
+            heap[0][1],
+        ):  # another row is now ahead (lower gain, or equal gain and larger id)
             heapq.heappush(heap, (fresh, key, i))
+            stale += 1
+            if stale > 2 * len(heap) + 10:
+                raise RuntimeError("selection does not make progress (internal error): refusing to loop")
             continue
-        if heap and fresh >= heap[0][0] - 1e-12 and key > heap[0][1]:
-            heapq.heappush(heap, (max(fresh, heap[0][0]), key, i))
-            continue
+        stale = 0
         chosen.append(i)
         total += d
         per_spk[sp] += d
diff --git a/tests/test_identity.py b/tests/test_identity.py
index a0555ec..91910aa 100644
--- a/tests/test_identity.py
+++ b/tests/test_identity.py
@@ -214,3 +214,74 @@ def test_tokens_without_speaker_are_not_used():
         and c["sensitivity"] == base["sensitivity"]
         and c["threshold"] == base["threshold"]
     )
+
+
+# --- follow-up review of 2026-12-13: defects of the fixes themselves and mutations that survived ----------------------
+def test_case_marked_as_a_number_counts_like_marked_as_a_truth_value():
+    """`marked` counted with bool() while the joint count required `is True`: tables that store 1 / 0 gave ten marked
+    tokens and a joint count of zero."""
+    c = cell()
+    toks = (
+        [tok("q", {"q": 0.8, "k": 0.05}, marked=1) for _ in range(4)]
+        + [tok("q", {"p": 0.7}, marked=1) for _ in range(3)]
+        + [tok("q", {"q": 0.8}, marked=0)]
+    )
+    j = I.joint(toks + [tok("k", {"k": 0.8}, marked=0)], "q", "k", c)
+    assert (j["marked"], j["identity"], j["marked_and_identity"]) == (7, 5, 4)
+    with pytest.raises(ValueError):
+        I.joint([tok("q", {"q": 0.8}, marked="yes")], "q", "k", c)
+
+
+def test_case_account_and_evidence_agree_on_what_is_deleted():
+    no_field = {"target": "q", "op": "sub", "posterior": {"q": 0.9}, "floor": 0.001}  # no `decoded` at all
+    assert I.account([no_field])["q"]["deleted"] == 1 and I.evidence(no_field, ["q"]) is None and I.deleted(no_field)
+
+
+def test_case_cells_are_json_and_old_pair_cells_are_not_identity():
+    import json
+
+    spk = [f"spk{i}" for i in range(80)]
+    toks = []
+    for s_ in spk:  # in the fit half almost every positive is deleted
+        fit = I.half(s_) == 0
+        toks += [
+            tok("q", {"q": 0.6}, s_) if not fit else tok("q", {}, s_, op="del"),
+            tok("k", {"k": 0.8, "q": 0.7}, s_),
+            tok("p", {"p": 0.9}, s_),
+        ]
+    c = I.calibrate(toks, "q", ["q"], ["q"], ["k"], control_targets=["p"])
+    json.dumps(c, allow_nan=False)  # no Infinity in a stored cell
+    assert c["status"] == I.REJECTED
+    legacy = {**cell(), "mode": I.PAIR, "negative_symbols": ["k"]}
+    t = tok("q", {"q": 0.8, "k": 0.05}, marked=True)
+    assert I.judge(t, legacy) is None and I.joint([t], "q", "k", legacy)["status"] == I.INCONCLUSIVE
+
+
+def test_case_controls_without_tokens_do_not_validate_and_misses_move_the_threshold():
+    """Two mutations that survived: 'no control class given' in place of 'no control class TESTED', and dropping the
+    positives without evidence from the threshold fit."""
+    only_q_k = [t for t in real_speech() if t["target"] in ("q", "k")]
+    c = I.calibrate(only_q_k, "q", ["q"], ["q"], ["k"], control_targets=["p"])  # p is named but has no token
+    assert c["status"] == I.NOT_TESTED and c["negative_controls"]["p"] == {"status": I.NOT_TESTED, "n": 0}
+    # fit half: positives 15 % missing, 5 % at -1.0, 80 % at +2.0; negatives 94.5 % missing, 5.5 % at -0.5.
+    # Counting the misses, the threshold +2.0 is best (0.80 + 1.00); dropping them makes -1.0 look best.
+    pos = [None] * 15 + [-1.0] * 5 + [2.0] * 80
+    neg = [None] * 189 + [-0.5] * 11
+    assert I._threshold(pos, neg) == 2.0
+    assert I._threshold([v for v in pos if v is not None], neg) == -1.0  # what the defective fit computed
+
+
+def test_more_malformed_evidence_inputs():
+    good = tok("q", {"q": 0.8, "k": 0.1})
+    for floor in (-0.1, float("nan"), float("inf")):
+        with pytest.raises(ValueError):
+            I.evidence({**good, "floor": floor}, ["q"])
+    for post in (
+        {"q": 0.8, "k": float("nan")},
+        {"q": 0.8, "k": float("inf")},
+        {"q": 0.8, "k": -0.5},
+        {"q": 0.8, "k": None},
+    ):
+        assert I.evidence({**good, "posterior": post}, ["q"]) is None
+    with pytest.raises(TypeError):
+        I.evidence(good, ["q"], I.PAIR, "k")  # a bare string for the negative symbols
diff --git a/tests/test_select.py b/tests/test_select.py
index 834b862..214d7f7 100644
--- a/tests/test_select.py
+++ b/tests/test_select.py
@@ -341,3 +341,83 @@ def test_case_ties_within_rounding_noise_terminate():
         out = S.greedy(rows, 1800.0, speaker_cap_s=150.0, weights=weights)
         assert 0 < out["coverage"]["seconds"] <= 1800.0
     assert S.greedy(rows, 900.0, profile="depth")["coverage"]["rows"] > 0
+
+
+# --- follow-up review of 2026-12-13: defects of the fixes themselves and mutations that survived ----------------------
+def test_case_a_dense_pool_does_not_trip_the_progress_guard():
+    """The first termination guard counted every pop: a valid selection on rows that share their phones needs many
+    more pops than rows and was refused."""
+    rows = [{"id": f"r{i:04d}", "ipa": "a", "duration": 1.0, "speaker": "s0"} for i in range(200)]
+    out = S.greedy(rows, 150.0, weights="uniform")
+    assert out["coverage"]["rows"] == 150
+
+
+def test_case_ties_among_three_rows_go_to_the_smallest_id():
+    rows = [
+        {"id": k, "ipa": "p t", "duration": 1.0 + e, "speaker": "s"}
+        for k, e in (("c", 0.0), ("b", 1e-15), ("a", 2e-15))
+    ]
+    assert [r["id"] for r in S.greedy(rows, 1.0 + 1e-9, context=False, weights="uniform")["rows"]] == ["a"]
+    rows = [{"id": k, "ipa": "p t", "duration": 1.0, "speaker": "s"} for k in ("c", "b", "a")] + [
+        {"id": "0", "ipa": "p k", "duration": 1.0, "speaker": "s"}
+    ]
+    prof = {"utility": "target", "target": 1, "residual": 0.0, "weights": "uniform"}
+    assert [r["id"] for r in S.greedy(rows, 2.0, context=False, profile=prof)["rows"]] == ["0", "a"]
+
+
+def test_case_the_retention_profile_fails_closed_also_as_a_copy_and_bad_values_are_refused():
+    rows = corpus()
+    for bad in (
+        {**S.PROFILES["retention"]},
+        {**S.PROFILES["retention"], "protect": "zˤ"},
+        {"residual": float("nan")},
+        {"context_weight": -1.0},
+        {**S.PROFILES["retention"], "protect": ["θ"], "other_weight": -0.1},
+    ):
+        try:
+            S.greedy(rows, 60.0, profile=bad)
+            raise AssertionError(f"accepted {bad}")
+        except (ValueError, TypeError):
+            pass
+    for bad_rows in ([{**rows[0], "quality": -1.0}], [{**rows[0], "quality": float("nan")}]):
+        try:
+            S.greedy(bad_rows + rows[1:], 60.0)
+            raise AssertionError("accepted a bad quality")
+        except ValueError:
+            pass
+    for bad_ex in ({"speakers": "s1"}, {"ids": None}):
+        try:
+            S.admissible(rows, bad_ex)
+            raise AssertionError("accepted a bare value in exclude")
+        except TypeError:
+            pass
+
+
+def test_case_the_step_after_the_target_never_pays_more_than_the_step_before_it():
+    """Invariant: an example beyond the target is taken after every example up to a target. (The cap that keeps the
+    post-target step from exceeding the pre-target step — 0.02 · log 2 = 0.0139 against 0.01 here — protects the
+    lazy evaluation's assumption that gains only shrink; removing it does not change this order, because a gain
+    that RISES is never recomputed by a lazy greedy. Stated so that nobody reads this test as proof of the cap.)"""
+    seen_p = [
+        {"id": f"p{i:03d}", "ipa": "p", "duration": 1.0, "speaker": "s"} for i in range(100)
+    ]  # p reaches its target of 100
+    seen_t = [{"id": f"t{i:03d}", "ipa": "t", "duration": 1.0, "speaker": "s"} for i in range(100)]
+    extra = [{"id": "zz_more_p", "ipa": "p", "duration": 1.0, "speaker": "s"}]
+    prof = {"utility": "target", "target": 100, "residual": 0.02, "weights": "uniform"}
+    order = [r["id"] for r in S.greedy(seen_p + seen_t + extra, 201.0, context=False, profile=prof)["rows"]]
+    assert (
+        len(order) == 201 and order[-1] == "zz_more_p"
+    )  # the example beyond the target comes after every example up to a target
+
+
+def test_case_repeats_are_counted_not_merely_deduplicated():
+    """ "pa pa" holds two examples of p and of a: with a target of two it must beat "pa" per second — a selector that
+    only deduplicated units inside a row would see them as equal and take the smaller id."""
+    rows = [
+        {"id": "a_single", "ipa": "pa", "duration": 1.0, "speaker": "s"},
+        {"id": "b_double", "ipa": "pa pa", "duration": 1.0, "speaker": "s"},
+    ]
+    prof = {"utility": "target", "target": 2, "residual": 0.0, "weights": "uniform"}
+    assert [r["id"] for r in S.greedy(rows, 1.0, context=False, profile=prof)["rows"]] == ["b_double"]
+    d = S.describe([{"id": "z", "ipa": "p", "duration": 0.0, "speaker": "s"}], [])
+    assert d["largest_speaker_share"] is None  # no division by a zero total

=== FILE (toolkit STIT): src/stit/select.py ===
"""Objective-driven selection of speech rows under an audio-hour budget (stdlib only; EXPERIMENTAL).

One source corpus, different subsets for different objectives: an acquisition set that covers a language's phones
and contexts in few hours, a compact replay set, a matched random baseline to compare them with. This module only
SELECTS from labels and metadata (it reads no audio); whether a selected subset trains a better model is an
experiment, and "coverage selection helps" may be claimed only against the matched random baseline of
``random_matched`` (same budget, same speaker cap, same duration limits, same exclusions).

Rows: ``{"id", "ipa", "duration" (seconds), "speaker", ...}``; optional per-row ``"quality"`` in [0, 1] (alignment
confidence, recording quality: any calibrated score) multiplies the row's gain.

Objective (monotone submodular, so greedy selection is within 1 - 1/e of the best subset for the cardinality case;
with durations the greedy rule is gain per second):
    F(S) = sum over units u of  w(u) * log(1 + count_S(u))
units = phones (``stit.phonetics.segment``) and, with ``context=True``, ordered phone pairs inside the utterance.
``weights``: "uniform" (every unit 1), "rare" (inverse square root of the unit's corpus frequency: rare phones and
contexts first) or a dict unit -> weight (model weaknesses, regression risks, contrasts to protect: any unit named
there gets that weight, the others 1). The concave count means the tenth example of a phone is worth less than the
first: coverage first, then balance, never one speaker's favourite sentence repeated.

Profiles (``PROFILES``; a profile is a small dict of the settings below, not a quality score): the SAME corpus
gives different subsets for different objectives.
    breadth    log utility, rarity weights: as many phone and context types as possible (the first selector)
    depth      a target number of examples per context (5), then almost nothing: exposure, not variety
    balanced   targets for phones (20) and contexts (3), with distinct speakers counted inside each target
    rare_floor every phone gets a minimum exposure (20) before anything else counts; contexts weigh little
    retention  protect a given set of units (``protect``, REQUIRED with this profile: a model's validated contrasts,
               plain twins, past regressions): each gets ``target`` examples from distinct speakers; everything else
               weighs ``other_weight`` (0.05 by default)
Utility of a unit seen c times: "log" = log(1 + c); "target" = min(c, T) / T plus a small residual beyond T
(``residual``), so the T-th example is worth as much as the first and the next ones almost nothing. ``speaker_bonus``
adds, per unit, a gain for each NEW speaker up to ``speaker_target`` (diversity inside a target, not only over the
whole subset). Both stay monotone submodular, so the lazy greedy rule is unchanged.
None of this says a subset trains a model better: ``curves`` gives the CPU comparison (coverage at several
exposure thresholds and budgets, against the matched random baseline over seeds); the training comparison is the
consumer's experiment.

Constraints: total seconds <= budget; seconds per speaker <= ``speaker_cap_s``; duration limits; ``exclude``
(ids, speakers or normalised texts that belong to calibration or evaluation: they are removed BEFORE selection, and
the report counts them).
"""

from __future__ import annotations

import heapq
import math
import random
from collections import Counter

from . import phonetics

NAME, VERSION, SCHEMA = "select", "4", "stit.selection/0"  # 4: exact ties, progress guard (2026-12-13)


PROFILE_KEYS = {
    "utility",
    "target",
    "context_target",
    "residual",
    "weights",
    "context_weight",
    "speaker_bonus",
    "speaker_target",
    "protect",
    "other_weight",
}
PROFILES = {
    "breadth": {"utility": "log", "weights": "rare"},
    "depth": {"utility": "target", "target": 20, "context_target": 5, "weights": "uniform"},
    "balanced": {
        "utility": "target",
        "target": 20,
        "context_target": 3,
        "weights": "uniform",
        "speaker_bonus": 0.5,
        "speaker_target": 3,
    },
    "rare_floor": {"utility": "target", "target": 20, "context_target": 2, "weights": "uniform", "context_weight": 0.2},
    "retention": {
        "utility": "target",
        "target": 10,
        "context_target": 10,
        "weights": "uniform",
        "speaker_bonus": 1.0,
        "speaker_target": 5,
        "other_weight": 0.05,
    },
}


def units_of(ipa: str, context: bool = True) -> list:
    """Coverage units of one utterance: its phones and, with ``context``, its ordered phone pairs (pure)."""
    ph = phonetics.segment(ipa)
    return ph + ([f"{a}+{b}" for a, b in zip(ph, ph[1:])] if context else [])


def _norm_text(row: dict) -> str:
    return " ".join(str(row.get("text") or row.get("ipa") or "").lower().split())


def admissible(rows: list, exclude: dict | None = None, min_s: float = 0.0, max_s: float = 1e9) -> tuple:
    """Rows that may be selected, and why the others were removed (pure).

    ``exclude`` = {"ids": [...], "speakers": [...], "texts": [...]}: held-out material never enters a training
    selection. A row without a positive duration or without labels is removed and counted."""
    ex = exclude or {}
    bad = set(ex) - {"ids", "speakers", "texts"}
    if bad:  # a misspelled key would silently exclude nothing
        raise ValueError(f"unknown exclude keys {sorted(bad)} (ids, speakers, texts)")
    if any(isinstance(v, str) or v is None for v in ex.values()):  # a bare string would be split into characters
        raise TypeError("exclude values must be collections (lists) of ids, speakers or texts")
    ids, spk = set(map(str, ex.get("ids", ()))), set(map(str, ex.get("speakers", ())))
    txt = {" ".join(str(t).lower().split()) for t in ex.get("texts", ())}  # the same normalisation as the rows'
    keep, why = [], Counter()
    for r in rows:
        d = float(r.get("duration") or 0.0)
        if d <= 0 or not str(r.get("ipa") or "").strip():
            why["no_duration_or_labels"] += 1
        elif not min_s <= d <= max_s:
            why["duration_limits"] += 1
        elif str(r.get("id")) in ids:
            why["excluded_id"] += 1
        elif str(r.get("speaker")) in spk:
            why["excluded_speaker"] += 1
        elif _norm_text(r) in txt:
            why["excluded_text"] += 1
        else:
            keep.append(r)
    return keep, dict(why)


def _weights(rows_units: list, weights) -> dict:
    freq = Counter(u for us in rows_units for u in set(us))
    if weights == "uniform":
        return {u: 1.0 for u in freq}
    if weights == "rare":
        return {u: 1.0 / math.sqrt(c) for u, c in freq.items()}
    if isinstance(weights, dict):
        return {u: float(weights.get(u, 1.0)) for u in freq}
    raise ValueError(f"unknown weights {weights!r}")


def greedy(
    rows: list,
    budget_s: float,
    speaker_cap_s: float | None = None,
    context: bool = True,
    weights="rare",
    exclude: dict | None = None,
    min_s: float = 0.0,
    max_s: float = 1e9,
    profile: str | dict | None = None,
) -> dict:
    """Coverage selection: repeatedly take the row with the largest marginal gain per second that still fits (pure,
    deterministic: ties go to the smaller id). Lazy evaluation keeps it fast (gains only shrink).

    ``profile``: a name of ``PROFILES`` or a dict with any of utility, target, context_target, residual, weights,
    context_weight, speaker_bonus, speaker_target, protect, other_weight (see the module text). Without a profile
    the selector is the first one (log utility with ``weights``)."""
    prof = dict(PROFILES[profile]) if isinstance(profile, str) else dict(profile or {})
    unknown = set(prof) - PROFILE_KEYS
    if unknown:
        raise ValueError(f"unknown profile settings {sorted(unknown)}")
    weights = prof.get("weights", weights)
    pool, removed = admissible(rows, exclude, min_s, max_s)
    us = [units_of(r["ipa"], context) for r in pool]
    w = _weights(us, weights)
    if isinstance(prof.get("protect"), str):
        raise TypeError("protect must be a collection of units, not a string")
    protect = set(prof.get("protect") or ())
    if profile == "retention" and not protect:
        raise ValueError("the retention profile needs protect: pass {**PROFILES['retention'], 'protect': [...]}")
    if protect:  # a retention objective: the protected units carry the weight, the rest a little
        w = {u: (1.0 if u in protect else float(prof.get("other_weight", 0.05))) for u in w}
    cw = float(prof.get("context_weight", 1.0))
    if cw != 1.0:
        w = {u: (v * cw if "+" in u else v) for u, v in w.items()}
    utility, residual = prof.get("utility", "log"), float(prof.get("residual", 0.02))
    t_phone, t_ctx = prof.get("target", 5), prof.get("context_target", prof.get("target", 5))
    bonus, spk_target = float(prof.get("speaker_bonus", 0.0)), int(prof.get("speaker_target", 0))
    if utility not in ("log", "target"):
        raise ValueError(f"unknown utility {utility!r} (log, target)")
    targets = [x for t in (t_phone, t_ctx) for x in (t.values() if isinstance(t, dict) else [t])]
    ow = float(prof.get("other_weight", 0.05))
    if (
        any(not x >= 1 for x in targets)
        or spk_target < 0
        or any(not (math.isfinite(x) and x >= 0) for x in (residual, bonus, cw, ow))
    ):
        raise ValueError("targets must be >= 1; residual, speaker_bonus, context_weight, other_weight finite and >= 0")
    if "other_weight" in prof and not protect:
        raise ValueError("other_weight without protect: a retention profile needs the units to protect")
    quality = [1.0 if r.get("quality") is None else float(r["quality"]) for r in pool]
    if any(not (math.isfinite(q) and q >= 0) for q in quality):
        raise ValueError("a row's quality must be a finite number >= 0 (or absent)")
    us_counts = [sorted(Counter(u).items()) for u in us]  # (unit, occurrences in the row): repeats count as repeats
    cnt: Counter = Counter()
    per_spk: Counter = Counter()
    unit_spk: dict = {}

    def step(u: str, c: int) -> float:
        """Marginal utility of one more example of unit u seen c times."""
        if utility == "log":
            return math.log(2 + c) - math.log(1 + c)
        t = t_ctx if "+" in u else t_phone
        t = t.get(u, 1) if isinstance(t, dict) else t
        if c < t:
            return 1.0 / t
        return min(1.0 / t, residual * (math.log(2 + c - t) - math.log(1 + c - t)))  # never above the pre-target step

    def gain(i: int) -> float:
        sp = str(pool[i].get("speaker"))
        g = 0.0
        for u, n in us_counts[i]:  # the k-th repeat of a unit inside the row is worth the k-th step, not the first
            g += w[u] * sum(step(u, cnt[u] + k) for k in range(n))
            if bonus and len(unit_spk.get(u, ())) < spk_target and sp not in unit_spk.get(u, ()):
                g += w[u] * bonus
        return g * quality[i] / float(pool[i]["duration"])

    def bound(i: int) -> float:
        """The row's (negated) gain, rounded to nine decimals: gains equal up to rounding noise become EQUAL, so the
        heap's own order (gain, then id) decides ties exactly, for any number of tied rows."""
        return round(-gain(i), 9)

    heap = [(bound(i), str(pool[i].get("id")), i) for i in range(len(pool))]
    heapq.heapify(heap)
    chosen, total = [], 0.0
    stale = (
        0  # consecutive requeues without a row chosen or dropped: a correct lazy greedy cannot exceed the heap's size
    )
    while heap:
        g, key, i = heapq.heappop(heap)
        d, sp = float(pool[i]["duration"]), str(pool[i].get("speaker"))
        if total + d > budget_s or (speaker_cap_s is not None and per_spk[sp] + d > speaker_cap_s):
            stale = 0
            continue  # does not fit: dropped for good (totals only grow)
        fresh = bound(i)
        if heap and (fresh, key) > (
            heap[0][0],
            heap[0][1],
        ):  # another row is now ahead (lower gain, or equal gain and larger id)
            heapq.heappush(heap, (fresh, key, i))
            stale += 1
            if stale > 2 * len(heap) + 10:
                raise RuntimeError("selection does not make progress (internal error): refusing to loop")
            continue
        stale = 0
        chosen.append(i)
        total += d
        per_spk[sp] += d
        cnt.update(us[i])
        if bonus:
            for u in set(us[i]):
                unit_spk.setdefault(u, set()).add(sp)
    sel = [pool[i] for i in chosen]
    return {
        "schema": SCHEMA,
        "method": "greedy_coverage",
        "selector": {"name": NAME, "version": VERSION},
        "settings": {
            "budget_s": budget_s,
            "speaker_cap_s": speaker_cap_s,
            "context": context,
            "weights": weights if isinstance(weights, str) else "custom",
            "min_s": min_s,
            "max_s": max_s,
            "profile": profile
            if isinstance(profile, str)
            else ({**prof, "protect": sorted(protect)} if prof else None),
        },
        "removed_before_selection": removed,
        "pool_rows": len(pool),
        "rows": sel,
        "coverage": describe(sel, pool, context),
    }


def random_matched(
    rows: list,
    budget_s: float,
    seed: int,
    speaker_cap_s: float | None = None,
    context: bool = True,
    exclude: dict | None = None,
    min_s: float = 0.0,
    max_s: float = 1e9,
) -> dict:
    """The baseline of every selection claim: a random order of the same admissible pool, filled under the same
    budget, speaker cap and duration limits (pure given the seed)."""
    pool, removed = admissible(rows, exclude, min_s, max_s)
    order = sorted(range(len(pool)), key=lambda i: str(pool[i].get("id")))
    random.Random(seed).shuffle(order)
    per_spk: Counter = Counter()
    sel, total = [], 0.0
    for i in order:
        d, sp = float(pool[i]["duration"]), str(pool[i].get("speaker"))
        if total + d > budget_s or (speaker_cap_s is not None and per_spk[sp] + d > speaker_cap_s):
            continue
        sel.append(pool[i])
        total += d
        per_spk[sp] += d
    return {
        "schema": SCHEMA,
        "method": "random_matched",
        "selector": {"name": NAME, "version": VERSION},
        "settings": {
            "budget_s": budget_s,
            "speaker_cap_s": speaker_cap_s,
            "context": context,
            "seed": seed,
            "min_s": min_s,
            "max_s": max_s,
        },
        "removed_before_selection": removed,
        "pool_rows": len(pool),
        "rows": sel,
        "coverage": describe(sel, pool, context),
    }


def _at_least(counts, ks) -> dict:
    return {str(k): sum(1 for c in counts.values() if c >= k) for k in ks}


def _token_share(sel_counts, pool_counts):
    """Share of the pool's context TOKENS whose context type is present in the subset: frequent contexts weigh by
    their frequency (a subset can cover many rare types and still miss little of what is actually spoken)."""
    total = sum(pool_counts.values())
    return round(sum(c for u, c in pool_counts.items() if u in sel_counts) / total, 4) if total else None


def describe(sel: list, pool: list, context: bool = True) -> dict:
    """What a subset covers of its pool: phones and contexts present, how thinly, speakers, durations, repeats
    (pure)."""

    def split(rows):
        ph, cx = Counter(), Counter()
        for r in rows:
            for u in units_of(r["ipa"], context):
                (cx if "+" in u else ph)[u] += 1
        return ph, cx

    ph_s, cx_s = split(sel)
    ph_p, cx_p = split(pool)
    dur = sorted(float(r["duration"]) for r in sel)
    spk = Counter(str(r.get("speaker")) for r in sel)
    spk_s = Counter()
    for r in sel:
        spk_s[str(r.get("speaker"))] += float(r["duration"])
    texts = Counter(_norm_text(r) for r in sel)
    q = (lambda p: dur[int(p * (len(dur) - 1))]) if dur else (lambda p: None)
    return {
        "rows": len(sel),
        "seconds": round(sum(dur), 3),
        "speakers": len(spk),
        "largest_speaker_share": round(max(spk_s.values()) / sum(dur), 4) if dur and sum(dur) > 0 else None,
        "phones": {
            "in_pool": len(ph_p),
            "covered": len(ph_s),
            "missing": sorted(set(ph_p) - set(ph_s)),
            "with_fewer_than_5": sorted(u for u in ph_s if ph_s[u] < 5),
            "min_count": min(ph_s.values()) if ph_s else 0,
            "with_at_least": _at_least(ph_s, (5, 20, 50)),
            "tokens": sum(ph_s.values()),
        },
        # how many contexts are seen ONCE is not how many are learnable: the count of contexts with at least k
        # examples says how much of the coverage carries enough exposure
        "contexts": {
            "in_pool": len(cx_p),
            "covered": len(cx_s),
            "with_at_least": _at_least(cx_s, (2, 3, 5, 10)),
            "share_of_pool_tokens_covered": _token_share(cx_s, cx_p),
        }
        if context
        else None,
        "duration_s": {"q05": q(0.05), "q50": q(0.5), "q95": q(0.95)},
        "repeated_texts": sum(c - 1 for c in texts.values() if c > 1),
    }


def curves(
    rows: list,
    budgets_s: list,
    profiles=("breadth", "depth", "balanced", "rare_floor"),
    seeds=(1, 2, 3, 4, 5),
    speaker_cap_s: float | None = None,
    exclude: dict | None = None,
    min_s: float = 0.0,
    max_s: float = 1e9,
) -> dict:
    """CPU comparison of selection profiles with the matched random baseline at several audio budgets (pure).

    Per budget and method: phones and contexts present, contexts and phones by number of examples, the share of the
    pool's context tokens whose type is held, speakers and the median row. The random baseline is the mean over
    ``seeds`` with its minimum and maximum for the two headline counts. These are corpus statistics: whether a
    profile trains a model better is not answered here."""
    pool, _ = admissible(rows, exclude, min_s, max_s)
    out = {"schema": SCHEMA, "pool_rows": len(pool), "budgets_s": list(budgets_s), "methods": {}}
    kw = dict(speaker_cap_s=speaker_cap_s, exclude=exclude, min_s=min_s, max_s=max_s)

    def brief(d):
        return {
            "rows": d["rows"],
            "seconds": d["seconds"],
            "speakers": d["speakers"],
            "phones": d["phones"]["covered"],
            "phones_at_least": d["phones"]["with_at_least"],
            "contexts": d["contexts"]["covered"],
            "contexts_at_least": d["contexts"]["with_at_least"],
            "token_share": d["contexts"]["share_of_pool_tokens_covered"],
            "median_row_s": d["duration_s"]["q50"],
        }

    for b in budgets_s:
        rnd = [brief(random_matched(rows, b, s, **kw)["coverage"]) for s in seeds]
        mean = {}
        for k in ("rows", "seconds", "speakers", "phones", "contexts", "token_share", "median_row_s"):
            vals = [r[k] for r in rnd if r[k] is not None]  # an empty selection has no median
            mean[k] = round(sum(vals) / len(vals), 3) if vals else None
        for k in ("phones_at_least", "contexts_at_least"):
            mean[k] = {t: round(sum(r[k][t] for r in rnd) / len(rnd), 1) for t in rnd[0][k]}
        mean["contexts_min_max"] = [min(r["contexts"] for r in rnd), max(r["contexts"] for r in rnd)]
        mean["contexts_at_least_5_min_max"] = [
            min(r["contexts_at_least"]["5"] for r in rnd),
            max(r["contexts_at_least"]["5"] for r in rnd),
        ]
        out["methods"].setdefault("random", {})[str(b)] = mean
        for name in profiles:
            prof = name if isinstance(name, str) else name[1]
            label = name if isinstance(name, str) else name[0]
            out["methods"].setdefault(label, {})[str(b)] = brief(greedy(rows, b, profile=prof, **kw)["coverage"])
    return out

=== FILE (toolkit STIT): src/stit/identity.py ===
"""Absolute phonetic identity of expected segments, with explicit accounting (stdlib only; EXPERIMENTAL).

A pair probe ("is this token more like A than like B?") measures SEPARATION of two classes. It does not say what
was produced: a deleted segment, a third sound, or a damaged twin can all separate. This module answers the other
question — is the expected segment THERE, as itself — and keeps the two apart.

Token rows (one per expected segment, written by an external recogniser runner):
    {"target": "q",                 the expected segment (reference label)
     "speaker": "...",              real speech only: needed for the speaker-disjoint calibration
     "op": "hit" | "sub" | "del",   what the recogniser's alignment did with the expected segment
     "decoded": "k" | None,         the symbol aligned to it (None for a deletion)
     "posterior": {"q": .41, "k": .30, ...},   maximum posterior per symbol in the token's window
     "floor": 0.001,                the extraction floor: symbols below it are absent from `posterior`
     "marked": true | false | None} optional: the judgment of a pair probe / modifier probe for this token

Rules of the module (each has a regression test; they are the defects found in practice):
- a token with NO EVIDENCE for the positive symbol (deleted, or the symbol below the floor) is never positive,
  whatever the threshold (`evidence` returns None, `judge` returns False and counts it);
- the evidence is ONE AGAINST THE REST: log posterior of the positive symbol minus the log of the best of EVERY
  other symbol in the window. A two-class ratio (positive against its twin only) cannot see a third sound and is
  kept only as a named, weaker mode;
- a rule is used only after `calibrate` VALIDATED it on real speech with speaker-disjoint halves (threshold fitted
  on one half, rates read on the other) and with NEGATIVE CONTROLS from other consonant classes; otherwise every
  reading that needs it is INCONCLUSIVE;
- `joint` requires base identity AND the modifier / contrast judgment on the same token; marking alone is reported
  beside it and `claim` never calls it an acquired segment.
"""

from __future__ import annotations

import hashlib
import math

NAME, VERSION, SCHEMA = "identity", "3", "stit.identity/0"  # 3: follow-up review of 2026-12-13
MIN_PER_HALF, AUC_GATE, BACC_GATE, MAX_CONTROL_FA = 20, 0.90, 0.85, 0.05
VALIDATED, REJECTED, NOT_TESTED, INCONCLUSIVE = "validated", "rejected", "not_tested", "INCONCLUSIVE"
ONE_VS_REST, PAIR = "one_vs_rest", "pair"


def account(tokens: list) -> dict:
    """Per expected segment: correct, substituted (with the confusion counts) and deleted; they sum to n (pure).
    Insertions have no expected segment: they belong to the utterance-level alignment (`stit.phonetics.error_rates`)."""
    out: dict = {}
    for t in tokens:
        c = out.setdefault(str(t["target"]), {"n": 0, "correct": 0, "substituted": 0, "deleted": 0, "decoded": {}})
        c["n"] += 1
        if deleted(t):  # the same tokens have no evidence (`deleted`)
            c["deleted"] += 1
            continue
        d = str(t["decoded"])
        c["decoded"][d] = c["decoded"].get(d, 0) + 1
        c["correct" if d == str(t["target"]) else "substituted"] += 1
    return out


def _symbols(x, what: str) -> set:
    """A collection of symbols; a bare string is refused (it would be split into its characters)."""
    if isinstance(x, str):
        raise TypeError(f"{what} must be a collection of symbols, not the string {x!r}")
    return set(x)


def deleted(token: dict) -> bool:
    """The expected segment has no realisation: an alignment deletion, or nothing decoded (a missing `decoded`
    field counts as nothing decoded). `account`, `evidence` and through it every judgment use this one test."""
    return token.get("op") == "del" or token.get("decoded") is None


def evidence(token: dict, positive, mode: str = ONE_VS_REST, negative=()):
    """Log-odds that the token's window holds one of the `positive` symbols; None = no evidence (pure).

    None when the segment was deleted (by the alignment, or with nothing decoded: the same tokens `account` counts
    as deleted), when the row has no posteriors, when a posterior is not a finite number, or when every positive
    symbol is below the extraction floor: such a token must never be judged positive (it used to tie with the floor
    and pass any threshold below zero)."""
    pos = _symbols(positive, "positive")
    post = token.get("posterior")
    if deleted(token) or not isinstance(post, dict):
        return None
    floor = token.get("floor")
    floor = 0.001 if floor is None else float(floor)
    if not (math.isfinite(floor) and floor > 0):
        raise ValueError(f"the extraction floor must be a positive finite number, got {floor!r}")
    try:
        vals = {k: float(v) for k, v in post.items()}
    except (TypeError, ValueError):
        return None
    if any(not math.isfinite(v) or v < 0 for v in vals.values()):  # one bad posterior makes the whole window unreadable
        return None
    p = max([vals.get(s, 0.0) for s in pos] + [0.0])
    if p < floor:
        return None
    if mode == ONE_VS_REST:
        rest = max([v for k, v in vals.items() if k not in pos] + [floor])
    elif mode == PAIR:
        neg = _symbols(negative, "negative")
        if not neg:
            raise ValueError("the pair mode needs the negative symbols")
        rest = max([vals.get(s, 0.0) for s in neg] + [floor])
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return math.log(p) - math.log(rest)


def half(speaker: str) -> int:
    """Stable speaker half (0 = fit, 1 = report)."""
    return int(hashlib.sha256(("identity-calib:" + str(speaker)).encode()).hexdigest(), 16) % 2


def _is_pos(v, thr: float) -> bool:
    """THE decision, used by the calibration, its rates, the controls and `judge`: no evidence is never positive."""
    return v is not None and v >= thr


def auc(pos: list, neg: list):
    """P(positive > negative) with ties at one half; a value of None (no evidence) ranks below every number."""
    if not pos or not neg:
        return None
    key = lambda v: -math.inf if v is None else v  # noqa: E731
    wins = sum((key(p) > key(n)) + 0.5 * (key(p) == key(n)) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def _threshold(pos: list, neg: list):
    """The threshold with the largest sensitivity + specificity on the fit half, misses included in the denominator
    (a positive without evidence is a miss at every threshold). None when no positive has evidence."""
    finite = sorted({v for v in pos + neg if v is not None})
    if not any(v is not None for v in pos):
        return None
    best = (-1.0, math.inf)
    for t in finite:
        s = sum(_is_pos(v, t) for v in pos) / len(pos) + sum(not _is_pos(v, t) for v in neg) / len(neg)
        if s > best[0]:
            best = (s, t)
    return best[1] if math.isfinite(best[1]) else None  # always a finite number (a cell is stored as JSON) or nothing


def calibrate(
    tokens: list,
    name: str,
    positive_symbols,
    positive_targets,
    negative_targets,
    control_targets=(),
    mode: str = ONE_VS_REST,
    negative_symbols=(),
    min_per_half: int = MIN_PER_HALF,
    auc_gate: float = AUC_GATE,
    bacc_gate: float = BACC_GATE,
    max_control_fa: float = MAX_CONTROL_FA,
) -> dict:
    """A calibration cell for "the window holds `positive_symbols`" from REAL speech tokens (pure).

    positive_targets  expected segments whose tokens are the positive class (q; or z and zˤ for base identity z)
    negative_targets  the confusable class (k; s and sˤ)
    control_targets   other consonant classes (negative controls), REQUIRED for a validated cell: the rule must
                      judge at most `max_control_fa` of each class's report-half tokens positive; a class with fewer
                      than `min_per_half` tokens is listed as not tested, and without any tested class the cell is
                      `not_tested` (a rule never shown to reject other sounds is not validated).
    The pair mode (positive against its twin only) cannot be validated as an identity rule: it is blind to a third
    sound; its cell is `rejected` with that reason and its rates are reported for comparison only.
    Speakers are split by a stable hash: the threshold is fitted on one half, every rate is read on the other. A
    token without a speaker is not used. A positive token WITHOUT evidence is a miss (in the denominator), a
    negative one a correct rejection — in the fit, in the rates and in `judge` alike."""
    psy, nsy = _symbols(positive_symbols, "positive_symbols"), _symbols(negative_symbols, "negative_symbols")
    ptg, ntg, ctg = (
        _symbols(x, w)
        for x, w in (
            (positive_targets, "positive_targets"),
            (negative_targets, "negative_targets"),
            (control_targets, "control_targets"),
        )
    )
    if (ptg & ntg) or (ptg & ctg) or (ntg & ctg):
        raise ValueError("positive, negative and control targets must be disjoint")
    data = {0: {"pos": [], "neg": []}, 1: {"pos": [], "neg": []}}
    ctrl: dict = {tg: {0: [], 1: []} for tg in ctg}
    no_speaker = no_evidence_pos = 0
    for t in tokens:
        tg = str(t["target"])
        if tg not in ptg and tg not in ntg and tg not in ctg:
            continue
        sp = t.get("speaker")
        if sp is None or str(sp) in ("", "None"):
            no_speaker += 1
            continue
        v = evidence(t, psy, mode, nsy)
        h = half(sp)
        if tg in ptg:
            no_evidence_pos += v is None
            data[h]["pos"].append(v)
        elif tg in ntg:
            data[h]["neg"].append(v)
        else:
            ctrl[tg][h].append(v)
    fit, rep = data[0], data[1]
    cell = {
        "schema": SCHEMA,
        "evaluator": {"name": NAME, "version": VERSION},
        "name": name,
        "mode": mode,
        "positive_symbols": sorted(psy),
        "negative_symbols": sorted(nsy),
        "positive_targets": sorted(ptg),
        "negative_targets": sorted(ntg),
        "control_targets": sorted(ctg),
        "tokens": {"fit": {k: len(v) for k, v in fit.items()}, "report": {k: len(v) for k, v in rep.items()}},
        "tokens_without_speaker": no_speaker,
        "positive_tokens_without_evidence": no_evidence_pos,
        "split": "speaker-disjoint halves (stable hash); threshold from the fit half, rates from the report half",
        "limits": "real recordings only; one recogniser's window posteriors; generated speech is outside the "
        "calibrated domain",
    }
    if min(len(fit["pos"]), len(fit["neg"]), len(rep["pos"]), len(rep["neg"])) < min_per_half:
        return {
            **cell,
            "status": NOT_TESTED,
            "reasons": [f"fewer than {min_per_half} tokens of a class in a speaker half"],
        }
    thr = _threshold(fit["pos"], fit["neg"])
    if thr is None:
        return {
            **cell,
            "status": REJECTED,
            "sensitivity": 0.0,
            "specificity": 1.0,
            "reasons": ["no positive token of the fit half has evidence for the positive symbols"],
        }
    sens = sum(_is_pos(v, thr) for v in rep["pos"]) / len(rep["pos"])
    spec = sum(not _is_pos(v, thr) for v in rep["neg"]) / len(rep["neg"])
    a = auc(rep["pos"], rep["neg"])
    reasons = []
    if a < auc_gate or (sens + spec) / 2 < bacc_gate:
        reasons.append(f"AUC {a:.3f}, balanced accuracy {(sens + spec) / 2:.3f}")
    controls = {}
    for tg in sorted(ctg):
        vals = ctrl[tg][1]
        if len(vals) < min_per_half:
            controls[tg] = {"status": NOT_TESTED, "n": len(vals)}
            continue
        fa = sum(_is_pos(v, thr) for v in vals) / len(vals)
        controls[tg] = {"n": len(vals), "judged_positive": round(fa, 4)}
        if fa > max_control_fa:
            reasons.append(f"negative control {tg}: {fa:.3f} judged positive")
    out = {
        **cell,
        "threshold": thr,
        "auc": round(a, 4),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "balanced_accuracy": round((sens + spec) / 2, 4),
        "negative_controls": controls,
    }
    if mode == PAIR:
        reasons.append("pair mode: a two-class rule cannot see a third sound and is never validated as identity")
    if reasons:
        return {**out, "status": REJECTED, "reasons": reasons}
    if not any("judged_positive" in c for c in controls.values()):
        return {
            **out,
            "status": NOT_TESTED,
            "reasons": [
                "no negative control class with enough tokens: the rule was never shown to reject other sounds"
            ],
        }
    return {**out, "status": VALIDATED, "reasons": []}


def judge(token: dict, cell: dict):
    """True / False for a VALIDATED cell (False without evidence); None when the cell may not be used (pure)."""
    if (
        cell.get("status") != VALIDATED or cell.get("mode") != ONE_VS_REST
    ):  # a pair-mode cell of an older version is not identity
        return None
    return _is_pos(
        evidence(token, cell["positive_symbols"], cell["mode"], cell.get("negative_symbols") or ()), cell["threshold"]
    )


def joint(tokens: list, target: str, twin: str, cell: dict) -> dict:
    """Base identity AND modifier / contrast marking on the same token, with the twin's side (pure).

    `cell` judges the identity the TARGET should have (for a modified segment: its base consonant; for a segment
    with its own symbol: that symbol): the target must be one of the cell's positive targets. `marked` on a token is
    the pair / modifier probe's judgment. Counts over all target tokens (`identity`) and over the tokens the probe
    judged (`identity_on_probed`, the denominator of `marked` and of the joint count) are both given. Without a
    validated cell, or without any target token, the reading is INCONCLUSIVE."""
    if target == twin:
        raise ValueError("target and twin are the same segment")
    tg = [t for t in tokens if str(t["target"]) == target]
    tw = [t for t in tokens if str(t["target"]) == twin]
    for t in (
        tg + tw
    ):  # the probe's judgment is a truth value or absent: 1 / 0 from a table are accepted, anything else refused
        if t.get("marked") is not None and t["marked"] not in (True, False, 0, 1):
            raise ValueError(f"marked must be true, false or absent, got {t['marked']!r}")
    probed = [t for t in tg if t.get("marked") is not None]
    out = {
        "schema": SCHEMA,
        "target": target,
        "twin": twin,
        "n": len(tg),
        "accounting": account(tg + tw),
        "probed": len(probed),
        "marked": sum(bool(t["marked"]) for t in probed),
        "twin_n": len(tw),
        "twin_probed": sum(t.get("marked") is not None for t in tw),
        "twin_false_alarm": sum(bool(t.get("marked")) for t in tw if t.get("marked") is not None),
    }

    def inconclusive(reason):
        return {**out, "status": INCONCLUSIVE, "reason": reason, "claim": claim({**out, "status": INCONCLUSIVE})}

    if cell.get("status") != VALIDATED or cell.get("mode") != ONE_VS_REST:
        return inconclusive(f"identity cell {cell.get('name')!r} is {cell.get('status')} in mode {cell.get('mode')}")
    if target not in cell.get("positive_targets", ()):
        raise ValueError(
            f"the cell {cell.get('name')!r} was calibrated for {cell.get('positive_targets')}, not for {target!r}"
        )
    if not tg:
        return inconclusive(f"no token of {target!r}")
    ev = [evidence(t, cell["positive_symbols"], cell["mode"], cell.get("negative_symbols") or ()) for t in tg]
    ident = [_is_pos(v, cell["threshold"]) for v in ev]
    tw_ev = [evidence(t, cell["positive_symbols"], cell["mode"], cell.get("negative_symbols") or ()) for t in tw]
    out.update(
        {
            "status": "COMPLETE",
            "identity": sum(ident),
            "without_evidence": sum(v is None for v in ev),
            "identity_on_probed": sum(i for i, t in zip(ident, tg) if t.get("marked") is not None),
            "marked_and_identity": sum(
                i and bool(t.get("marked")) for i, t in zip(ident, tg)
            ),  # the same truth test as `marked`
            "twin_judged_positive": sum(_is_pos(v, cell["threshold"]) for v in tw_ev),
            "twin_without_evidence": sum(v is None for v in tw_ev),
        }
    )
    return {**out, "claim": claim(out)}


def claim(j: dict) -> str:
    """What a joint reading supports, in words that cannot be mistaken for more (pure)."""
    if j.get("status") != "COMPLETE":
        return "marking only: pairwise discrimination by a probe, identity NOT evaluated (no validated identity rule)"
    return (
        "joint count: tokens judged as the expected base AND marked; compare with the same count on real speech — "
        "marking without identity is not an acquired segment"
    )
