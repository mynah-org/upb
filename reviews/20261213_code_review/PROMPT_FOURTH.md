You are an independent reviewer (role: Neon, high effort). FOURTH, focused look: the corrections made after your third review of the launcher guards and of the transfer helper. You wrote the third review; its items 1b-1i are what these changes answer. Assume the corrections are wrong until the code shows otherwise.

A. experiments/nc1/fetch.sh was REWRITTEN (full text below) with tests (tests/test_nc1_fetch.py, full text). Owner's requirements: exact integer accounting or better, per-file SHA-256 manifests, temporary staging, verified atomic publication, explicit failure and quarantine handling; tested for truncated transfers, failed SSH, failed extraction, callers with and without errexit.
B. standalone/guards.sh and standalone/run_train.sh: the diff since your third review, then both files in full, and the tests.

Executed evidence: the 17 transfer tests pass on a BSD userland and on the Linux machines; run against the previous helper 8 fail, of which only the equal-size alteration is a platform-independent demonstration (the others depend on GNU find being absent). A retrospective comparison on the machines found all 56 directories fetched so far identical file by file (SHA-256) to the peer's.

Questions:
1. fetch.sh, line by line: can any path publish a directory ($dst) whose content differs from the peer's, or leave a partial directory that a later call takes as complete (the early `return 0` on results.json)? Consider: the peer's directory changing between the tar and the checksum pass; file names with newlines, leading dashes, spaces, non-UTF-8 bytes; empty directories and symlinks (not covered by `find -type f`); `mv` across file systems; a pre-existing "$dst" that is a symlink; concurrent upb_fetch calls for the same directory; the `if a | b; then ps=("${PIPESTATUS[@]}")` idiom in bash 4 and 5 (is PIPESTATUS of the CONDITION pipeline really what the branch sees?); `grep` filtering of the remote list; locale; sha256sum's escaped output for names with backslashes or newlines.
2. errexit and pipefail: name every command in upb_fetch that can still end a caller running `set -euo pipefail` when it is called as a plain statement, and when called inside `if`, `||` or a command substitution. Is `local` followed by assignment from a failing command substitution a hazard here?
3. Is the manifest a real provenance record (what does it prove, what not)? Should the comparison be done on the manifest written by the PEER at generation time instead?
4. guards / run_train: for each third-review item (1b, 1d, 1e and the mutation list) CLOSED / PARTLY / OPEN, and any new defect of the diff (e.g. the donor guard now runs before `mkdir -p "$RUN"` exists? it writes its record under "$RUN/guards" — before the finished-run check? order of exits; UPB_DONOR_RECEIPT unset under `set -u`).
5. Tests: mutations of fetch.sh and of the diff that the tests let live; tests that cannot fail.
6. Verdict per file: GO / GO WITH CHANGES / NO-GO for deploying to the machines at the next idle moment, with the minimal changes.

Give a table (item, status, severity, evidence with a concrete input, minimal fix) and the verdicts.

===== FILE experiments/nc1/fetch.sh =====
# Sourced by collect.sh and preserve_score.sh (needs X = the cycle's runtime directory and UPB_PEER_SSH).
# upb_fetch ARM NAME   bring $X/ARM/NAME (a finished generation directory: it holds results.json) from the peer.
#   returns 0 = present here (already, or fetched now), 1 = the peer does not have it (yet), 2 = error
# The transfer goes into a temporary directory beside the destination and is moved into place only when (a) both
# ends of the pipe succeeded and (b) the list of files with the SHA-256 of each one equals the list computed on the
# peer. The verified list is kept beside the directory (NAME.fetch_manifest.sha256). Anything else is an error: the
# partial directory is set aside as .fetch_failed_NAME.<time>.<pid> and nothing is published. A peer that cannot be
# reached is an error, not "not ready". Third independent review (2026-12-13): the earlier byte total went through
# awk's default number format (six significant digits on some awks), and under `set -e` a failed pipe ended the
# caller before the partial directory was set aside. No step below can end a caller that runs with errexit or
# pipefail: every command that may fail is the condition of an `if` or the left side of `||`.
upb_fetch_sums() {            # DIR -> sorted "sha256  ./path" lines of every file under DIR, then a marker line
  ( cd "$1" && bash -o pipefail -c 'find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum' && echo UPBSUM-END )
}
upb_fetch() {
  local arm=$1 name=$2 dst tmp rc ps sums_r sums_l why so
  so=(-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=4)
  # names start with a letter or a digit: "..", "." and a leading "-" (an option for tar) are not names
  if ! [[ "$arm" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ && "$name" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then echo "refused: '$arm' / '$name' is not a plain name" >&2; return 2; fi
  dst="$X/$arm/$name"
  if [[ -s "$dst/results.json" ]]; then return 0; fi
  rc=0; ssh "${so[@]}" "$UPB_PEER_SSH" "test -s ~/upb-runtime/exp/nc1/$arm/$name/results.json" || rc=$?
  if [[ "$rc" == 1 ]]; then return 1; fi
  if [[ "$rc" != 0 ]]; then echo "fetch error: the peer could not be asked about $arm/$name (ssh exit $rc)" >&2; return 2; fi
  if ! mkdir -p "$X/$arm" || ! tmp=$(mktemp -d "$X/$arm/.fetch_$name.XXXXXX"); then echo "fetch error: no temporary directory under $X/$arm" >&2; return 2; fi
  why=""
  if ssh "${so[@]}" "$UPB_PEER_SSH" "cd ~/upb-runtime/exp/nc1/$arm && tar cf - -- $name" | tar xf - -C "$tmp"; then ps=("${PIPESTATUS[@]}"); else ps=("${PIPESTATUS[@]}"); fi
  if [[ "${ps[0]}" != 0 || "${ps[1]}" != 0 ]]; then why="the transfer did not complete (ssh exit ${ps[0]}, tar exit ${ps[1]})"
  elif [[ ! -s "$tmp/$name/results.json" ]]; then why="the transferred directory has no results.json"
  else
    sums_r=$(ssh "${so[@]}" "$UPB_PEER_SSH" "cd ~/upb-runtime/exp/nc1/$arm/$name && bash -o pipefail -c 'find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum' && echo UPBSUM-END") || sums_r=""
    sums_l=$(upb_fetch_sums "$tmp/$name") || sums_l=""
    # only checksum lines and the marker count (a login banner is not part of the list); the marker proves the list is whole
    sums_r=$(printf '%s\n' "$sums_r" | grep -E '^([0-9a-f]{64}  \./.+|UPBSUM-END)$') || sums_r=""
    if [[ "$sums_r" != *$'\n'UPBSUM-END || "$sums_l" != *$'\n'UPBSUM-END ]]; then why="the list of checksums could not be computed on one side"
    elif [[ "$sums_r" != "$sums_l" ]]; then why="files or checksums differ from the peer's ($(printf '%s\n' "$sums_l" | grep -c '^[0-9a-f]') files here, $(printf '%s\n' "$sums_r" | grep -c '^[0-9a-f]') on the peer)"
    fi
  fi
  if [[ -z "$why" ]]; then
    if [[ -e "$dst" ]] && ! mv "$dst" "$dst.partial_$(date -u +%Y%m%dT%H%M%SZ).$$"; then why="an unfinished $dst could not be set aside"
    elif ! printf '%s\n' "$sums_l" | grep -v '^UPBSUM-END$' > "$tmp/manifest.sha256"; then why="the manifest could not be written"
    elif ! mv "$tmp/$name" "$dst"; then why="the verified directory could not be moved into place"
    else
      mv "$tmp/manifest.sha256" "$X/$arm/$name.fetch_manifest.sha256" || true
      rmdir "$tmp" || true
      echo "fetched $arm $name ($(grep -c . "$X/$arm/$name.fetch_manifest.sha256" || true) files, checksums equal to the peer's)"; return 0
    fi
  fi
  echo "fetch error: $arm/$name: $why" >&2
  mv "$tmp" "$X/$arm/.fetch_failed_$name.$(date -u +%Y%m%dT%H%M%SZ).$$" || true
  return 2
}

===== FILE tests/test_nc1_fetch.py =====
"""experiments/nc1/fetch.sh: a generation directory is published only when every file's SHA-256 equals the peer's.
The peer is a directory; `ssh` is a script on PATH that runs the remote command there and can be told to fail in
the ways a real transfer fails. Each case runs the same scenario from a plain caller and from one with
`set -euo pipefail` (third independent review: a failed pipe used to end such a caller before the quarantine)."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

FETCH = Path(__file__).resolve().parents[1] / "experiments" / "nc1" / "fetch.sh"
pytestmark = pytest.mark.skipif(not all(shutil.which(t) for t in ("bash", "tar", "sha256sum", "xargs")), reason="needs bash, tar, sha256sum")

SSH = r'''#!/bin/bash
# fake ssh: drops options and the host, runs the command with HOME = the peer's home; FAKE_MODE breaks it on purpose
while [[ "$1" == -o ]]; do shift 2; done
shift
cmd="$*"; export HOME="$FAKE_PEER_HOME"
case "${FAKE_MODE:-ok}:$cmd" in
  unreachable:*) exit 255 ;;
  drop:*"tar cf"*) bash -c "$cmd" | head -c 700; exit 255 ;;                 # the connection dies mid-stream
  garbage:*"tar cf"*) head -c 4096 /dev/urandom; exit 0 ;;                   # not an archive
  truncate:*"tar cf"*) d=$(mktemp -d); cp -R "$HOME/upb-runtime/exp/nc1/A" "$d/A"   # same files, one of them shorter
       f=$(find "$d/A" -name 'a.wav'); head -c 100 "$f" > "$f.t" && mv "$f.t" "$f"; (cd "$d/A" && tar cf - -- g); rc=$?; rm -rf "$d"; exit $rc ;;
  flip:*"tar cf"*) d=$(mktemp -d); cp -R "$HOME/upb-runtime/exp/nc1/A" "$d/A"       # same files and sizes, one byte differs
       f=$(find "$d/A" -name 'a.wav'); printf 'X' | dd of="$f" bs=1 seek=10 conv=notrunc 2>/dev/null; (cd "$d/A" && tar cf - -- g); rc=$?; rm -rf "$d"; exit $rc ;;
  nosums:*sha256sum*) exit 1 ;;                                               # the peer cannot compute the list
  banner:*sha256sum*) echo "Welcome to the peer"; bash -c "$cmd" ;;
  *) bash -c "$cmd" ;;
esac
'''


def world(tmp):
    peer = tmp / "peer"; g = peer / "upb-runtime/exp/nc1/A/g"; (g / "sub").mkdir(parents=True)
    (g / "results.json").write_text('{"status": "COMPLETE"}')
    (g / "a.wav").write_bytes(bytes(range(256)) * 8); (g / "sub" / "b c.wav").write_bytes(b"\x01" * 3000)
    fake = tmp / "bin"; fake.mkdir(); (fake / "ssh").write_text(SSH); (fake / "ssh").chmod(0o755)
    x = tmp / "here"; x.mkdir()
    return peer, x, fake


def fetch(tmp, mode="ok", strict=False, arm="A", name="g"):
    peer, x, fake = world(tmp) if not (tmp / "peer").exists() else (tmp / "peer", tmp / "here", tmp / "bin")
    script = ("set -euo pipefail\n" if strict else "") + f'X="{x}"; UPB_PEER_SSH=peer; . "{FETCH}"\nrc=0; upb_fetch "{arm}" "{name}" || rc=$?\necho "RC=$rc"\n'
    env = {**os.environ, "PATH": f"{fake}{os.pathsep}{os.environ['PATH']}", "FAKE_PEER_HOME": str(peer), "FAKE_MODE": mode}
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env, timeout=120)
    return r, x


STRICT = pytest.mark.parametrize("strict", [False, True], ids=["plain", "errexit"])


@STRICT
def test_a_complete_transfer_is_published_with_its_manifest(tmp_path, strict):
    r, x = fetch(tmp_path, strict=strict)
    assert "RC=0" in r.stdout, r.stdout + r.stderr
    assert (x / "A/g/a.wav").read_bytes() == bytes(range(256)) * 8 and (x / "A/g/sub/b c.wav").stat().st_size == 3000
    lines = (x / "A/g.fetch_manifest.sha256").read_text().splitlines()
    assert len(lines) == 3 and all(len(l.split("  ", 1)[0]) == 64 for l in lines)
    assert not [p for p in (x / "A").iterdir() if p.name.startswith(".fetch_")]
    r, _ = fetch(tmp_path, mode="unreachable", strict=strict)                # present here: the peer is not asked again
    assert "RC=0" in r.stdout


@STRICT
@pytest.mark.parametrize("mode", ["truncate", "flip", "drop", "garbage", "nosums"])
def test_a_bad_transfer_publishes_nothing_and_is_set_aside(tmp_path, mode, strict):
    r, x = fetch(tmp_path, mode=mode, strict=strict)
    assert "RC=2" in r.stdout, r.stdout + r.stderr                           # the caller is still alive and sees the error
    assert "fetch error" in r.stderr
    assert not (x / "A/g").exists() and not (x / "A/g.fetch_manifest.sha256").exists()
    names = [p.name for p in (x / "A").iterdir()]
    assert len(names) == 1 and names[0].startswith(".fetch_failed_g."), names


@STRICT
def test_an_unreachable_peer_is_an_error_and_a_missing_directory_is_not_ready(tmp_path, strict):
    r, x = fetch(tmp_path, mode="unreachable", strict=strict)
    assert "RC=2" in r.stdout and not (x / "A").exists()
    r, x = fetch(tmp_path, strict=strict, name="g_absent")
    assert "RC=1" in r.stdout and not (x / "A").exists()


def test_a_login_banner_is_not_part_of_the_checksum_list(tmp_path):
    r, x = fetch(tmp_path, mode="banner")
    assert "RC=0" in r.stdout, r.stdout + r.stderr


def test_names_that_are_not_plain_are_refused_before_any_command(tmp_path):
    for arm, name in (("..", "g"), ("A", "-g"), ("A", "g;id"), ("A/..", "g"), ("A", "")):
        r, x = fetch(tmp_path, arm=arm, name=name)
        assert "RC=2" in r.stdout and not list(x.iterdir()), (arm, name)


def test_an_unfinished_directory_already_here_is_kept_aside_not_overwritten(tmp_path):
    peer, x, _ = world(tmp_path)
    (x / "A/g").mkdir(parents=True); (x / "A/g/old.wav").write_bytes(b"old")   # no results.json: unfinished
    r, x = fetch(tmp_path)
    assert "RC=0" in r.stdout, r.stdout + r.stderr
    aside = [p for p in (x / "A").iterdir() if p.name.startswith("g.partial_")]
    assert len(aside) == 1 and (aside[0] / "old.wav").read_bytes() == b"old" and (x / "A/g/results.json").exists()

===== DIFF standalone/guards.sh standalone/run_train.sh since the third review =====
diff --git a/standalone/guards.sh b/standalone/guards.sh
index eaf6498..6051b83 100644
--- a/standalone/guards.sh
+++ b/standalone/guards.sh
@@ -1,7 +1,7 @@
 # Sourced by every standalone GPU launcher AFTER env.sh. A launcher cannot run without them:
 #   upb_guard_budget RECORD_DIR   needs UPB_STAGE_ESTIMATE_H (GPU-hours of the stage about to start); runs
 #                                 standalone/budget.py; a refusal stops the launcher (exit 4)
-#   upb_guard_gate RECORD_DIR STEPS   a training of more than UPB_SMOKE_MAX_STEPS (10) steps needs UPB_GATE_RESULT:
+#   upb_guard_gate RECORD_DIR STEPS   a training of more than 10 steps (UPB_SMOKE_CAP, fixed below) needs UPB_GATE_RESULT:
 #                                 the output of `audit_ledger.py gate` for its stage — status COMPLETE, made from the
 #                                 ledger file configured as UPB_LEDGER (same sha256), with evidence checked, at most
 #                                 24 hours old, and for a stage whose trainer revision (pinned source list) equals
@@ -9,7 +9,7 @@
 upb_guard_budget() {
   local d="$1"; mkdir -p "$d"
   if [[ -z "${UPB_STAGE_ESTIMATE_H:-}" ]]; then echo "refused: UPB_STAGE_ESTIMATE_H is not set (GPU-hours of this stage, for the budget guard)" >&2; return 4; fi
-  "$UPB_PY" "$UPB_REPO/standalone/budget.py" "$UPB_STAGE_ESTIMATE_H" "$d/budget_guard.$(date -u +%Y%m%dT%H%M%SZ).json" > "$d/budget_guard.last.log" 2>&1 \
+  "$UPB_PY" "$UPB_REPO/standalone/budget.py" "$UPB_STAGE_ESTIMATE_H" "$d/budget_guard.$(date -u +%Y%m%dT%H%M%SZ).$$.json" > "$d/budget_guard.last.log" 2>&1 \
     || { echo "refused by the budget guard (see $d/budget_guard.last.log)" >&2; tail -5 "$d/budget_guard.last.log" >&2; return 4; }
 }
 # The step count of a bounded smoke is FIXED here (10): it is not read from the environment, so a caller cannot
@@ -70,7 +70,7 @@ PY
 # usage: upb_guard_donor MANIFEST RECEIPT.json OUT_DIR
 upb_guard_donor() {      # MANIFEST RECEIPT OUT_DIR [DEV_MANIFEST LANGUAGE]
   local man="$1" rec="$2" d="$3"; mkdir -p "$d"
-  UPB_GUARD_DONOR_DEV="${4:-}" UPB_GUARD_DONOR_LANG="${5:-}" "${UPB_PY:-python3}" - "$man" "$rec" "$d/donor_receipt.$(date -u +%Y%m%dT%H%M%SZ).txt" <<'PY' || { echo "refused: the donor manifest has no valid receipt (UPB_DONOR_RECEIPT: manifest_sha256, source, licence)" >&2; return 4; }
+  UPB_GUARD_DONOR_DEV="${4:-}" UPB_GUARD_DONOR_LANG="${5:-}" "${UPB_PY:-python3}" - "$man" "$rec" "$d/donor_receipt.$(date -u +%Y%m%dT%H%M%SZ).$$.txt" <<'PY' || { echo "refused: the donor manifest has no valid receipt (UPB_DONOR_RECEIPT: manifest_sha256, source, licence)" >&2; return 4; }
 import hashlib, json, os, sys
 man, rec, out = sys.argv[1:4]
 try:
@@ -81,16 +81,21 @@ bad = [k for k in ("source", "licence") if not str(r.get(k) or "").strip()]
 if r.get("manifest_sha256") != sha:
     bad.append("manifest_sha256 (the receipt is for another file)")
 dev, lang = os.environ.get("UPB_GUARD_DONOR_DEV", ""), os.environ.get("UPB_GUARD_DONOR_LANG", "")
-if dev:                                            # the development manifest and the language belong to the receipt too
-    if r.get("dev_manifest_sha256") != hashlib.sha256(open(dev, "rb").read()).hexdigest():
+dev_sha = None
+if dev:                                            # the development manifest belongs to the receipt too
+    try:
+        dev_sha = hashlib.sha256(open(dev, "rb").read()).hexdigest()
+    except OSError as exc:
+        bad.append(f"dev manifest not readable ({type(exc).__name__})")
+    if dev_sha is not None and r.get("dev_manifest_sha256") != dev_sha:
         bad.append("dev_manifest_sha256 (the receipt does not cover this development manifest)")
-    if r.get("language") != lang:
-        bad.append(f"language (the receipt is for {r.get('language')!r}, the run asks for {lang!r})")
+if lang and r.get("language") != lang:             # checked on its own: a call without a development manifest still names a language
+    bad.append(f"language (the receipt is for {r.get('language')!r}, the run asks for {lang!r})")
 if str(r.get("licence_status", "")).upper() not in ("VERIFIED", "RECORDED"):
     bad.append("licence_status (VERIFIED or RECORDED)")
 if bad:
     print(f"donor receipt refused: {bad}", file=sys.stderr); sys.exit(4)
-open(out, "w").write(f"donor manifest {man} sha256 {sha}: {r['source']} | {r['licence']} | {r['licence_status']}\n")
+open(out, "w").write(f"donor manifest {man} sha256 {sha}: {r['source']} | {r['licence']} | {r['licence_status']} | dev manifest sha256 {dev_sha} | language {lang or None}\n")
 PY
 }
 
diff --git a/standalone/run_train.sh b/standalone/run_train.sh
index 237e7e9..9d51b7b 100755
--- a/standalone/run_train.sh
+++ b/standalone/run_train.sh
@@ -11,7 +11,7 @@ RUN=${1:?}; PARENT=${2:?}; shift 2
 # gate), then free space and the budget guard. A refusal therefore never depends on the disk or the peer.
 upb_guard_args "$@" || exit 4                             # nothing the launcher sets may be overridden by the caller
 if [[ -n "${UPB_DONOR_MANIFEST:-}${UPB_DONOR_DEV_MANIFEST:-}${UPB_DONOR_LANGUAGE:-}${UPB_DONOR_RECEIPT:-}" ]]; then      # all of them or none
-  [[ -n "${UPB_DONOR_MANIFEST:-}" && -n "${UPB_DONOR_DEV_MANIFEST:-}" && -n "${UPB_DONOR_LANGUAGE:-}" ]] || { echo "refused: UPB_DONOR_MANIFEST, UPB_DONOR_DEV_MANIFEST and UPB_DONOR_LANGUAGE go together (with UPB_DONOR_RECEIPT)" >&2; exit 4; }
+  [[ -n "${UPB_DONOR_MANIFEST:-}" && -n "${UPB_DONOR_DEV_MANIFEST:-}" && -n "${UPB_DONOR_LANGUAGE:-}" && -n "${UPB_DONOR_RECEIPT:-}" ]] || { echo "refused: UPB_DONOR_MANIFEST, UPB_DONOR_DEV_MANIFEST, UPB_DONOR_LANGUAGE and UPB_DONOR_RECEIPT go together" >&2; exit 4; }
 fi
 # number of steps and checkpoint schedule of this call (the trainer's defaults: 1,000 steps, saves at 250, 500, 1000)
 STEPS=1000; HAS_SAVE=0; args=("$@")
@@ -22,6 +22,11 @@ RESUME=0; for x in "$@"; do [[ "$x" == --resume || "$x" == --resume=* ]] && RESU
 # without --resume a directory that already holds a result is never written again (a stopped run also writes one):
 # checked BEFORE the guards, which write their records into the run directory
 if (( ! RESUME )) && [[ -e "$RUN/train/results.json" ]]; then echo "$RUN/train holds a finished or stopped run (use --resume to continue it)" >&2; exit 6; fi
+# the licence receipt of a donor set other than the default one: before the gate, the disk and the budget (third
+# independent review: a missing or wrong receipt must not depend on machine state, nor leave gate and budget records)
+if [[ -n "${UPB_DONOR_MANIFEST:-}" ]]; then
+  upb_guard_donor "$UPB_DONOR_MANIFEST" "$UPB_DONOR_RECEIPT" "$RUN/guards" "$UPB_DONOR_DEV_MANIFEST" "$UPB_DONOR_LANGUAGE" || exit 4
+fi
 upb_guard_gate "$RUN/guards" "$STEPS" || exit 4          # more than a bounded smoke needs a passing ledger gate
 test -s "$PARENT"; upb_need_free 25
 upb_guard_budget "$RUN/guards" || exit 4                 # every GPU stage goes through the budget guard
@@ -33,9 +38,6 @@ REPLAY=$UPB_STAGE/data/r9pool7s/train.jsonl
 # donor data: the Kabyle set of the campaign by default; another donor set (supervised track) through
 # UPB_DONOR_MANIFEST / UPB_DONOR_DEV_MANIFEST / UPB_DONOR_LANGUAGE, and then ONLY with its receipt (UPB_DONOR_RECEIPT)
 DONOR=${UPB_DONOR_MANIFEST:-$UPB_STAGE/run/kab1b/kab_train.jsonl}; DONOR_DEV=${UPB_DONOR_DEV_MANIFEST:-$UPB_STAGE/run/kab1b/kab_eval.jsonl}; DONOR_LANG=${UPB_DONOR_LANGUAGE:-kab}
-if [[ -n "${UPB_DONOR_MANIFEST:-}" ]]; then
-  upb_guard_donor "$DONOR" "${UPB_DONOR_RECEIPT:-}" "$RUN/guards" "$DONOR_DEV" "$DONOR_LANG" || exit 4
-fi
 test -s "$DONOR"; test -s "$DONOR_DEV"
 "$UPB_PY" -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['status']=='ADMITTED' else 1)" "$UPB_STAGE/data/r9pool7s/POOL_ADMISSION.json"
 mkdir -p "$RUN"

===== FILE standalone/guards.sh =====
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

===== FILE standalone/run_train.sh =====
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
  [[ -n "${UPB_DONOR_MANIFEST:-}" && -n "${UPB_DONOR_DEV_MANIFEST:-}" && -n "${UPB_DONOR_LANGUAGE:-}" && -n "${UPB_DONOR_RECEIPT:-}" ]] || { echo "refused: UPB_DONOR_MANIFEST, UPB_DONOR_DEV_MANIFEST, UPB_DONOR_LANGUAGE and UPB_DONOR_RECEIPT go together" >&2; exit 4; }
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
# the licence receipt of a donor set other than the default one: before the gate, the disk and the budget (third
# independent review: a missing or wrong receipt must not depend on machine state, nor leave gate and budget records)
if [[ -n "${UPB_DONOR_MANIFEST:-}" ]]; then
  upb_guard_donor "$UPB_DONOR_MANIFEST" "$UPB_DONOR_RECEIPT" "$RUN/guards" "$UPB_DONOR_DEV_MANIFEST" "$UPB_DONOR_LANGUAGE" || exit 4
fi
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

===== FILE tests/test_standalone_guards.py =====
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


# --- third independent review of 2026-12-13 -------------------------------------------------------------------------
def test_case_the_language_of_the_receipt_is_checked_without_a_development_manifest(tmp_path):
    """The language check was nested under the development-manifest check: a call without one skipped it."""
    man = tmp_path / "R1.jsonl"; man.write_text('{"filename": "fr__x"}\n')
    rec = tmp_path / "receipt.json"
    rec.write_text(json.dumps({"manifest_sha256": hashlib.sha256(man.read_bytes()).hexdigest(), "language": "fr", "source": "S", "licence": "CC BY 4.0", "licence_status": "VERIFIED"}))
    assert run_donor(tmp_path, man, rec, "", "fr")[0] == 0                                    # VERIFIED is an accepted status too
    rc, err = run_donor(tmp_path, man, rec, "", "xx")
    assert rc != 0 and "language" in err
    rc, err = run_donor(tmp_path, man, rec, tmp_path / "absent_dev.jsonl", "fr")              # a development manifest that is not there
    assert rc != 0 and "dev manifest not readable" in err and "Traceback" not in err


def test_case_the_donor_record_names_what_was_checked(tmp_path):
    man = tmp_path / "R1.jsonl"; man.write_text('{"filename": "fr__x"}\n')
    dev = tmp_path / "dev.jsonl"; dev.write_text('{"filename": "fr__d"}\n')
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    rec = tmp_path / "receipt.json"
    rec.write_text(json.dumps({"manifest_sha256": sha(man), "dev_manifest_sha256": sha(dev), "language": "fr", "source": "S", "licence": "CC BY 4.0", "licence_status": "RECORDED"}))
    d = tmp_path / "records"
    r = subprocess.run(["bash", "-c", f'. "{ROOT}/standalone/guards.sh"; upb_guard_donor "{man}" "{rec}" "{d}" "{dev}" fr'], env={**os.environ, "UPB_PY": sys.executable}, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    (out,) = list(d.iterdir())
    text = out.read_text()
    assert sha(man) in text and sha(dev) in text and "language fr" in text and "CC BY 4.0" in text


def test_case_the_launcher_calls_the_donor_guard_before_gate_and_budget_and_reads_steps_with_an_equals_sign(tmp_path):
    """Mutations the earlier tests let live: removing the donor guard call, the budget guard call, or the
    `--steps=N` form from run_train.sh."""
    man = tmp_path / "R1.jsonl"; man.write_text('{"filename": "fr__x"}\n')
    dev = tmp_path / "dev.jsonl"; dev.write_text('{"filename": "fr__d"}\n')
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    rec = tmp_path / "receipt.json"
    donor = {"UPB_DONOR_MANIFEST": str(man), "UPB_DONOR_DEV_MANIFEST": str(dev), "UPB_DONOR_LANGUAGE": "fr"}
    rc, err = launcher(tmp_path, "--steps", "6", env={**donor, "UPB_STAGE_ESTIMATE_H": "0.05"})                   # no receipt variable at all
    assert rc == 4 and "go together" in err
    rec.write_text(json.dumps({"manifest_sha256": sha(man), "dev_manifest_sha256": sha(dev), "language": "de", "source": "S", "licence": "CC BY 4.0", "licence_status": "RECORDED"}))
    rc, err = launcher(tmp_path, "--steps", "6", env={**donor, "UPB_DONOR_RECEIPT": str(rec), "UPB_STAGE_ESTIMATE_H": "0.05"})
    assert rc == 4 and "no valid receipt" in err and "language" in err                                          # a smoke: only the donor guard can refuse it
    guards = tmp_path / "run" / "guards"
    assert not guards.exists() or not [f for f in os.listdir(guards) if f.startswith(("gate", "budget"))]       # refused before gate and budget wrote anything
    rc, err = launcher(tmp_path, "--steps=1000")                                                                 # the equals form is a real training too
    assert rc == 4 and ("must name its stage" in err or "needs a passing ledger gate" in err)
    if subprocess.run(["df", "--output=avail", "-BG", "/"], capture_output=True).returncode == 0:               # the free-space check before it needs GNU df (the workers have it)
        rc, err = launcher(tmp_path, "--steps", "6")                                                             # a smoke with no stage estimate: the budget guard refuses
        assert rc == 4 and "UPB_STAGE_ESTIMATE_H is not set" in err


def test_case_every_option_the_launcher_sets_is_forbidden_to_the_caller(tmp_path):
    for opt in ("--pocket-root", "--donor-dev-manifest", "--replay-dev-manifest"):
        rc, err = launcher(tmp_path, "--steps", "6", opt, "/elsewhere")
        assert rc == 4 and "set by the launcher" in err, opt

===== FILE experiments/nc1/collect.sh =====
#!/usr/bin/env bash
# Machine 1: fetch the finished generations of the arms made on machine 2 (ARM/gen_* with results.json), then run the
# CPU analysis of every listed arm. usage: collect.sh OUT_TAG ARM [ARM...]   (run inside tmux)
set -uo pipefail
TAG=${1:?}; shift
S=$(cd "$(dirname "$0")/../../standalone" && pwd); . "$S/env.sh" || exit 2
X="$UPB_RUNTIME/exp/nc1"; . "$(dirname "$0")/fetch.sh"
ERR=0
for ARM in "$@"; do
  for PN in zx sx hx qx; do
    upb_fetch "$ARM" "gen_$PN"; (( $? == 2 )) && ERR=1
  done
done
(( ERR )) && echo "WARNING: at least one transfer failed: the tables below are made without it (see the messages above)"
bash "$(dirname "$0")/analyze.sh" "$TAG" "$@"; RC=$?
(( ERR )) && exit 3
exit $RC


END-OF-BUNDLE-MARKER-7Q4: confirm in your first line that you can see this marker (otherwise the input was truncated and you must say so).