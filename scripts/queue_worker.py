#!/usr/bin/env python3
"""Persistent dependency-aware UPB experiment worker.

This worker is intentionally self-contained so it can survive the coordinator
session. Each DGX owns one queue and runtime registry; all commands are trusted
research commands from the canonical branch. It never mutates model parents or
release branches.

Safeguards v1 (2026-12-05, overnight FAILURE_AUDIT F01 F02 F03 F09 F12 F18):
- every queue read-modify-write holds an exclusive flock on <queue>.lock (the queue editors take the same lock);
- singleton: one worker per runtime dir and per queue file (non-blocking flock on <runtime>/worker.lock and
  <queue>.worker.lock); a second worker exits with rc 3 before touching the queue;
- the heartbeat file is refreshed while a job runs (every 30 s);
- optional entry fields (all backward compatible; legacy entries run as before):
    "source_identity": manifest path checked by check_source_identity.py before any other preflight;
                 a non-zero result blocks the main command (the manifest checks actual imports and hashes);
    "preflight": command run before the main command; rc != 0 or timeout -> status BLOCKED, taxonomy BLOCKED,
                 main command never started (preflight_timeout_s, default 1800);
    "expect":    EXPECT spec (path, interpolated like other fields, or an inline object) checked by
                 verify_artifacts.py on the run dir after the command; only a verified run can map to PASS; a
                 mismatch -> status INCONCLUSIVE, taxonomy TECHNICAL_FAILURE, artifact_state INCOMPLETE;
    "requires":  [{"id": X, "artifact_state": "READY" | [..], "queue": other_queue.json?, "run_id"?, "result_sha256"?}]
                 admission on the producer's RECORDED artifact_state; a missing producer, or a terminal producer whose
                 state is not allowed, makes the consumer BLOCKED (never runnable). A non-READY state (legacy UNKNOWN,
                 UNVERIFIED) is accepted only when the requirement pins the producer's run_id.
- every run record and queue entry carries raw_status (the child's own status), taxonomy (TECHNICAL_FAILURE /
  BLOCKED / INCONCLUSIVE / FAIL / PASS) and artifact_state (READY / INCOMPLETE / UNVERIFIED / NONE). Non-zero rc,
  timeout or a resource-limit kill is TECHNICAL_FAILURE and never PASS, even if the child exits 0 after TERM.
  The legacy status strings (PASS / FAIL / INCONCLUSIVE / FAILED) and allow-lists are unchanged; BLOCKED is new.
- a dependency (depends or requires) on an ID absent from the queue makes the entry BLOCKED instead of a silent hang.
- entries dispatched without "expect" get dispatch_warning (their artifact_state stays UNVERIFIED).

Safeguards v2 (2026-12-10, R3 implementation audit D-05 and second review): dependency outcomes are propagated.
Before v2 an entry whose `depends` item ended in a status outside its allow-list stayed PENDING for ever (invisible
dead entry; it stalled a serial gate). `reconcile_dependencies` runs under the queue lock before every admission:
- a PENDING entry with a dependency in a FINAL status it does not accept becomes BLOCKED, with `blocked_origin:
  "dependency"`, `blocked_by` (the dependency ids and the run each one ended with) and `blocked_kind`:
    DEPENDENCY_RETRYABLE   every blocking dependency failed technically (taxonomy TECHNICAL_FAILURE: crash, timeout,
                           kill, missing result): a bounded retry of the dependency may clear it;
    DEPENDENCY_DEFINITIVE  at least one blocking dependency ended with a verdict (FAIL, INCONCLUSIVE, a failed
                           preflight or gate, a block that is not itself a dependency block, or a non-zero exit
                           whose own result file reports one of the entry's fail_statuses: a check that judged
                           and said no is a verdict, not a crash);
    DEPENDENCY_TRANSITIVE  blocked only through entries that are themselves dependency-blocked;
  the block is propagated to the entries that depend on it in the same pass (fixed point).
- re-evaluation: an entry blocked by this mechanism (and only by it) returns to PENDING as soon as none of its
  dependencies is in a final non-accepted status any more, i.e. after an authorised retry or correction of the
  dependency (qretry); the previous block is appended to `block_history`. Nothing else un-blocks an entry.
- HELD is a decision and is never changed here, whatever its dependencies did; RUNNING and final entries are
  never changed; a dependency that is PENDING, RUNNING or HELD makes the dependent wait, not block.
- the pass is a pure function of the queue: repeating it, or running it after a reboot, changes nothing more.

Safeguards v3 (2026-12-10, operations review LO-01 / 02 / 04 / 07 / 17; not deployed until reviewed):
- machine-level GPU mutual exclusion (`--gpu-lock FILE`, one file per machine shared by every lane): an entry is a
  GPU job unless it says `"gpu": false`. Before an entry is marked RUNNING the worker takes a non-blocking flock on
  the file; if another lane's job holds it the entry stays PENDING and the worker waits. The lock's file descriptor
  is inherited by the job's processes: it stays held while ANY process of the job is alive, also after the worker
  itself died, and is released by the kernel when the last one exits (no stale lock file to clean).
- per-lane job lock (`<runtime>/job.lock`, same inheritance): a worker never starts an entry while a process of a
  previous job of its lane is still alive (a child that outlived its worker); qrecover.py refuses on the same lock.
- a dependency must be FINAL and accepted: a waiting status (PENDING / RUNNING / HELD) listed in
  `allow_dependency_status` no longer admits the dependent (it waits).
- an entry re-opened by the reconciliation that had been released by a serial gate goes back to HELD behind that
  gate (as qretry.py does), never to PENDING with a stale gate marker.
- a malformed entry (not an object, no id, no status, duplicate id) is never run and never crashes the worker: it is
  reported (`malformed` in the heartbeat and the registry) and, when it is an object, marked BLOCKED / MALFORMED_ENTRY.
- per-job supervision by control group (`--job-scope systemd`, second infrastructure review finding 3): every command
  of an entry runs in its own transient systemd user scope (`upbgpu-<lane>-...` for GPU entries, `upbjob-<lane>-...`
  otherwise). The kernel keeps EVERY descendant in that group, whatever it does to its session, process group or file
  descriptors. Consequences: a timeout or resource-limit kill ends the whole group; processes a command leaves behind
  when it exits are killed and reported (`left_processes`); no GPU entry starts while any `upbgpu-*` scope of the
  machine is active; the recovery tools read the lane's scopes as a sign of life. The locks stay (they order the
  workers); the scopes are the authority on what is still running. The worker refuses to start if the option is
  given and scopes cannot be created (no user manager: `loginctl enable-linger` is a deployment precondition).
"""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path


SAFEGUARDS = "upb-queue-safeguards/3 (2026-12-10)"
TERMINAL = {"PASS", "FAIL", "INCONCLUSIVE", "FAILED", "SKIPPED", "COMPLETE_HISTORY", "BLOCKED"}
TAXONOMY = ("TECHNICAL_FAILURE", "BLOCKED", "INCONCLUSIVE", "FAIL", "PASS")
WAITING = {"PENDING", "RUNNING", "HELD"}
DEFAULT_ALLOW = ["PASS", "FAIL", "INCONCLUSIVE", "COMPLETE", "COMPLETE_EXPLORATORY", "COMPLETE_EXPLORATORY_NEGATIVE", "COMPLETE_NEGATIVE", "COMPLETE_HISTORY"]
VERIFY = os.environ.get("UPB_VERIFY_ARTIFACTS", str(Path.home() / "fable-upb-staging/jobs/verify_artifacts.py"))
HEARTBEAT_S = float(os.environ.get("UPB_HEARTBEAT_S", "30"))     # heartbeat refresh while a job runs
TERM_GRACE_S = float(os.environ.get("UPB_TERM_GRACE_S", "15"))   # TERM -> KILL grace on timeout / resource limit


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        f.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def entries_of(container):
    """A queue file is a list of entries or a dict with "entries"."""
    return container["entries"] if isinstance(container, dict) else container


def load_queue(path):
    with open(path) as f:
        return json.load(f)


def save_queue(path, queue):
    atomic_write(path, queue)


class QueueLock:
    """Exclusive flock on <queue>.lock around a queue read-modify-write (shared convention with the queue editors)."""
    def __init__(self, queue_path):
        self.path = str(Path(queue_path).resolve()) + ".lock"

    def __enter__(self):
        self.f = open(self.path, "a+")
        fcntl.flock(self.f.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        fcntl.flock(self.f.fileno(), fcntl.LOCK_UN)
        self.f.close()


def acquire_singleton(paths):
    """Non-blocking flock on each path; refuse (rc 3) if another worker holds one. The handles must stay open."""
    held = []
    for p in paths:
        f = open(p, "a+")
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            try:
                holder = Path(p).read_text().strip()
            except Exception:
                holder = "?"
            print(f"{now()} REFUSED: another queue worker holds {p} ({holder}); this worker exits without touching the queue", file=sys.stderr, flush=True)
            sys.exit(3)
        f.seek(0); f.truncate(); f.write(f"pid {os.getpid()} host {socket.gethostname()} since {now()}\n"); f.flush()
        held.append(f)
    return held


def append_jsonl(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        f.write(json.dumps(value, ensure_ascii=False) + "\n")
        f.flush(); os.fsync(f.fileno())
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def interpolate(value, ctx):
    if isinstance(value, str):
        return value.format(**ctx)
    if isinstance(value, dict):
        return {k: interpolate(v, ctx) for k, v in value.items()}
    if isinstance(value, list):
        return [interpolate(v, ctx) for v in value]
    return value


def result_status(entry, result, returncode):
    """Legacy status mapping (unchanged)."""
    if returncode != 0:
        return "FAILED"
    if not isinstance(result, dict):
        return "INCONCLUSIVE"
    raw = str(result.get("promotion_status", result.get("status", ""))).upper()
    if raw in {str(x).upper() for x in entry.get("pass_statuses", [])}:
        return "PASS"
    if raw in {str(x).upper() for x in entry.get("fail_statuses", [])}:
        return "FAIL"
    return "INCONCLUSIVE"


def raw_status_of(result):
    if result is None:
        return "NO_RESULT"
    if not isinstance(result, dict):
        return "INVALID_RESULT"
    return str(result.get("promotion_status", result.get("status", "")) or "NO_STATUS").upper()


def classify(entry, result, returncode, killed, stale, verified):
    """-> (status, taxonomy). killed: None / TIMEOUT / RESOURCE_LIMIT; verified: None (no expect) / True / False."""
    raw = raw_status_of(result)
    child_tax = result.get("taxonomy") if isinstance(result, dict) and result.get("taxonomy") in TAXONOMY else None
    if killed:
        return "FAILED", "TECHNICAL_FAILURE"
    if returncode != 0:
        return "FAILED", "TECHNICAL_FAILURE"
    if stale:
        return "INCONCLUSIVE", "TECHNICAL_FAILURE"
    if verified is False:
        return "INCONCLUSIVE", "TECHNICAL_FAILURE"
    status = result_status(entry, result, returncode)
    if status == "PASS":
        if child_tax in ("TECHNICAL_FAILURE", "BLOCKED"):
            return "INCONCLUSIVE", child_tax
        return "PASS", child_tax if child_tax in ("FAIL", "INCONCLUSIVE") else "PASS"
    if status == "FAIL":
        return "FAIL", child_tax if child_tax in ("TECHNICAL_FAILURE", "BLOCKED", "INCONCLUSIVE") else "FAIL"
    if raw in ("NO_RESULT", "INVALID_RESULT", "NO_STATUS"):
        return "INCONCLUSIVE", "TECHNICAL_FAILURE"
    if child_tax and child_tax != "PASS":
        return "INCONCLUSIVE", child_tax
    if raw in ("PREFLIGHT_FAILED", "SKIPPED", "BLOCKED"):
        return "INCONCLUSIVE", "BLOCKED"
    if raw in ("FAILED", "ERROR", "TECHNICAL_FAILURE", "TIMEOUT", "INCOMPLETE"):
        return "INCONCLUSIVE", "TECHNICAL_FAILURE"
    return "INCONCLUSIVE", "INCONCLUSIVE"


def read_result(path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception as exc:
        return {"status": "INVALID_RESULT", "error": f"{type(exc).__name__}: {exc}"}


def gpu_snapshot():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"], text=True, stderr=subprocess.STDOUT, timeout=5)
        return out.strip().splitlines()
    except Exception as exc:
        return [f"unavailable:{type(exc).__name__}:{exc}"]


def terminate_group(proc, grace=TERM_GRACE_S):
    """TERM the process group, wait up to grace s for the leader, then KILL whatever is left of the group."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def try_flock(path, note=""):
    """Non-blocking exclusive flock on `path`. -> the open file (lock held until every copy of its descriptor is
    closed, including the copies inherited by job processes), or None when someone else holds it. The holder's
    description is written to `path`.holder (the lock file itself is never rewritten by a non-holder)."""
    f = open(path, "a+")
    try:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    try:
        Path(str(path) + ".holder").write_text(f"{note} pid {os.getpid()} host {socket.gethostname()} since {now()}\n")
    except Exception:
        pass
    return f


def holder_of(path):
    try:
        return Path(str(path) + ".holder").read_text().strip()
    except Exception:
        return "?"


def _systemctl(*args, timeout=15):
    env = dict(os.environ)
    env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    return subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True, timeout=timeout, env=env)


def active_scopes(pattern):
    """Names of the user scopes matching `pattern` that still hold a process (active / activating / deactivating)."""
    r = _systemctl("list-units", "--type=scope", "--all", "--no-legend", "--plain", pattern)
    if r.returncode != 0:
        raise RuntimeError(f"systemctl list-units failed: {r.stderr.strip()[:200]}")
    out = []
    for line in r.stdout.splitlines():
        f = line.split()
        if len(f) >= 3 and f[2] in ("active", "activating", "deactivating"):
            out.append(f[0])
    return out


def kill_scope(unit, wait_s=20):
    """KILL every process of the scope and wait until it is gone. -> True if it is gone."""
    _systemctl("kill", "--signal=SIGKILL", unit)
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if unit not in active_scopes(unit):
            return True
        time.sleep(0.3)
    return False


def lane_token(lane):
    """Collision-free token of a lane name for unit names (second review round 2: `foo-bar` and `foo_bar` must differ)."""
    return hashlib.sha256(lane.encode()).hexdigest()[:12]


def scope_name(kind, lane, run_id, phase):
    """upb<kind>-<lane token>-<attempt token>-<phase>.scope: tokens are digests, so two lanes or two attempts never share a unit."""
    return f"upb{kind}-{lane_token(lane)}-{hashlib.sha256(f'{lane}|{run_id}'.encode()).hexdigest()[:20]}-{phase}.scope"


def probe_scopes():
    """Can this process create a user scope? (the worker refuses to start with --job-scope systemd otherwise)"""
    env = dict(os.environ); env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    try:
        r = subprocess.run(["systemd-run", "--user", "--scope", "--quiet", "--collect", f"--unit=upbprobe-{os.getpid()}-{int(time.time())}", "true"], capture_output=True, text=True, timeout=30, env=env)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return r.returncode == 0, r.stderr.strip()[:300]


def run_command(command, cwd, env, output, timeout_s, beat, limit_mb=None, pass_fds=(), scope=None):
    if scope is None:
        return _run_command(command, cwd, env, output, timeout_s, beat, limit_mb, pass_fds, ["bash", "-lc", command])[:2]
    env = dict(env); env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    try:
        exists = scope in active_scopes(scope)
    except Exception as exc:                                   # the manager cannot be asked BEFORE the command either: not started, a technical failure
        output.write(f"\nSCOPE {scope}: state unknown before the command ({type(exc).__name__}: {exc}); command not started\n"); output.flush()
        run_command.left.append({"scope": scope, "killed": False, "note": "manager silent before the command"})
        return 125, "SCOPE_UNKNOWN"
    if exists:                                                 # never start into (and later kill) a unit this attempt does not own
        output.write(f"\nSCOPE {scope} already exists: command not started\n"); output.flush()
        run_command.left.append({"scope": scope, "killed": False, "note": "unit existed before the command"})
        return 125, "SCOPE_CONFLICT"
    argv = ["systemd-run", "--user", "--scope", "--quiet", "--collect", f"--unit={scope}", "--", "bash", "-lc", command]
    rc, killed, _ = _run_command(command, cwd, env, output, timeout_s, beat, limit_mb, pass_fds, argv)
    try:
        left = scope in active_scopes(scope)                   # the command is over: anything still in its group was left behind (or survived the kill)
        gone = kill_scope(scope) if left else True
    except Exception as exc:                                   # the manager cannot be asked: the group's state is unknown, which is never a clean end
        left, gone = True, False
        output.write(f"\nSCOPE {scope}: state unknown ({type(exc).__name__}: {exc})\n"); output.flush()
    if left:
        output.write(f"\nSCOPE {scope}: processes outlived the command; the whole control group was killed ({'gone' if gone else 'STILL ALIVE OR UNKNOWN'})\n"); output.flush()
        run_command.left.append({"scope": scope, "killed": gone})
        if not gone:
            killed = killed or "SCOPE_NOT_EMPTY"               # never a PASS while processes of the job may still run
    return rc, killed


run_command.left = []


def _run_command(command, cwd, env, output, timeout_s, beat, limit_mb, pass_fds, argv):
    """Run one shell command in its own session. -> (returncode, killed) with killed None / TIMEOUT / RESOURCE_LIMIT.
    `pass_fds`: lock descriptors the job's processes inherit (see safeguards v3)."""
    proc = subprocess.Popen(argv, cwd=cwd, env=env, stdout=output, stderr=subprocess.STDOUT, start_new_session=True, pass_fds=tuple(pass_fds))
    deadline = time.monotonic() + float(timeout_s)
    killed, last_beat = None, 0.0
    while proc.poll() is None:
        if time.monotonic() >= deadline:
            killed = "TIMEOUT"
            break
        if limit_mb:
            nums = []
            for line in gpu_snapshot():
                try: nums.append(int(line.split(",")[1].strip().split()[0]))
                except Exception: pass
            if nums and max(nums) > int(limit_mb):
                output.write(f"\nRESOURCE_LIMIT gpu_memory_mb={max(nums)} limit={limit_mb}\n"); output.flush()
                killed = "RESOURCE_LIMIT"
                break
        if time.monotonic() - last_beat >= HEARTBEAT_S:
            beat("RUNNING", proc.pid); last_beat = time.monotonic()
        time.sleep(2)
    if killed:
        terminate_group(proc)
        output.write(f"\n{killed}: process group terminated (TERM, {TERM_GRACE_S} s grace, KILL); rc={proc.returncode}\n"); output.flush()
    return proc.returncode, killed, proc.pid


def _ctx(args):
    return {"root": str(args.root), "evac": str(args.root.parent), "coord": str(args.coord), "runtime": str(args.runtime), "python": args.python, "pocket": str(args.root.parent / "upb-pocket-tts"), "training": str(args.root.parent / "runtime" / "training"), "metadata": str(args.root / "datasets/doreco_beja_quantity/metadata_fullphones.jsonl"), "host": socket.gethostname()}


def run_entry(entry, args, beat, pass_fds=()):
    run_command.left = []
    kind = "gpu" if entry.get("gpu", True) is not False else "job"
    sc = (lambda phase: scope_name(kind, args.worker, entry.get("run_id") or entry["id"], phase)) if getattr(args, "job_scope", None) == "systemd" else (lambda phase: None)
    run_id = entry.get("run_id") or f"{entry['id']}-{dt.datetime.now().strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = args.runtime / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)                # an attempt never reuses a directory
    ctx = {**_ctx(args), "run_dir": str(run_dir)}
    command = interpolate(entry["command"], ctx)
    env = os.environ.copy()
    env.update({k: interpolate(v, ctx) for k, v in entry.get("env", {}).items()})
    env.update({"UPB_QUEUE_EXPERIMENT": entry["id"], "UPB_RUN_DIR": str(run_dir), "UPB_CANONICAL_COMMIT": args.commit})
    log = run_dir / "process.log"
    provenance = {"id": entry["id"], "worker": args.worker, "run_id": run_id, "started_at": now(), "host": socket.gethostname(), "canonical_commit": args.commit, "command": command, "env_keys": sorted(entry.get("env", {})), "timeout_s": entry.get("timeout_s", 1800), "gpu_before": gpu_snapshot(), "safeguards": SAFEGUARDS, "worker_pid": os.getpid()}
    atomic_write(run_dir / "provenance.json", provenance)
    t_start = time.time()
    returncode, killed, source_identity_rc, preflight_rc, verified, verify_report = None, None, None, None, None, None
    with open(log, "w") as output:
        output.write(json.dumps(provenance, indent=2) + "\n\n")
        output.flush()
        if entry.get("source_identity"):
            manifest = interpolate(entry["source_identity"], ctx)
            helper = args.coord / "scripts" / "check_source_identity.py"
            source_identity_cmd = (
                f"{shlex.quote(args.python)} {shlex.quote(str(helper))} "
                f"--manifest {shlex.quote(str(manifest))} --json"
            )
            provenance.update({"source_identity_manifest": str(manifest), "source_identity_command": source_identity_cmd})
            with open(run_dir / "preflight.log", "w") as plog:
                plog.write(f"$ {source_identity_cmd}\n\n"); plog.flush()
                source_identity_rc, skilled = run_command(source_identity_cmd, str(args.coord), env, plog, entry.get("source_identity_timeout_s", 120), beat, pass_fds=pass_fds, scope=sc("identity"))
            output.write(f"SOURCE_IDENTITY rc={source_identity_rc} killed={skilled} (preflight.log)\n"); output.flush()
            if source_identity_rc != 0 or skilled:
                provenance.update({"finished_at": now(), "returncode": None, "timed_out": False, "killed": None,
                                   "source_identity_rc": source_identity_rc, "preflight_rc": None, "status": "BLOCKED",
                                   "taxonomy": "BLOCKED", "raw_status": "SOURCE_IDENTITY_FAILED", "artifact_state": "NONE",
                                   "result_file": None, "result_sha256": None, "gpu_after": gpu_snapshot(),
                                   "note": "source identity failed: main command never started"})
                atomic_write(run_dir / "provenance.json", provenance)
                output.write("SOURCE_IDENTITY_FAILED: main command not started\n"); output.flush()
                return "BLOCKED", run_id, None, provenance
        if entry.get("preflight"):
            pre = interpolate(entry["preflight"], ctx)
            provenance["preflight"] = pre
            with open(run_dir / "preflight.log", "a" if source_identity_rc is not None else "w") as plog:
                if source_identity_rc is not None:
                    plog.write("\n")
                plog.write(f"$ {pre}\n\n"); plog.flush()
                preflight_rc, pkilled = run_command(pre, str(args.coord), env, plog, entry.get("preflight_timeout_s", 1800), beat, pass_fds=pass_fds, scope=sc("preflight"))
            output.write(f"PREFLIGHT rc={preflight_rc} killed={pkilled} (preflight.log)\n"); output.flush()
            if preflight_rc != 0 or pkilled:
                provenance.update({"finished_at": now(), "returncode": None, "timed_out": False, "killed": None, "preflight_rc": preflight_rc, "status": "BLOCKED", "taxonomy": "BLOCKED", "raw_status": "PREFLIGHT_FAILED", "artifact_state": "NONE", "result_file": None, "result_sha256": None, "gpu_after": gpu_snapshot(), "note": "preflight failed: main command not started"})
                atomic_write(run_dir / "provenance.json", provenance)
                return "BLOCKED", run_id, None, provenance
        output.write("$ " + command + "\n\n"); output.flush()
        returncode, killed = run_command(command, str(args.coord), env, output, entry.get("timeout_s", 1800), beat, entry.get("max_gpu_memory_mb"), pass_fds=pass_fds, scope=sc("main"))
    result_path = Path(interpolate(entry.get("result_file", "{run_dir}/results.json"), ctx))
    result = read_result(result_path)
    stale = result_path.exists() and result_path.stat().st_mtime < t_start - 1
    if entry.get("expect"):
        spec = entry["expect"]
        if isinstance(spec, dict):
            spec_path = run_dir / "expect.json"; atomic_write(spec_path, interpolate(spec, ctx))
        else:
            spec_path = Path(interpolate(spec, ctx))
        verify_report = run_dir / "verify_artifacts.json"
        with open(run_dir / "verify.log", "w") as vlog:
            vcmd = " ".join(shlex.quote(str(x)) for x in (sys.executable, VERIFY, run_dir, spec_path, "--out", verify_report))
            vlog.write(f"$ {vcmd}\n\n"); vlog.flush()
            vrc, vkilled = run_command(vcmd, str(args.coord), env, vlog, entry.get("expect_timeout_s", 1800), beat, pass_fds=pass_fds, scope=sc("verify"))
        verified = (vrc == 0 and not vkilled)
    status, taxonomy = classify(entry, result, returncode, killed, stale, verified)
    if verified is None:
        artifact_state = "UNVERIFIED"
    elif not verified:
        artifact_state = "INCOMPLETE"
    else:
        artifact_state = "READY" if (returncode == 0 and not killed and not stale) else "UNVERIFIED"
    verdict = result.get("verdict", result.get("decision")) if isinstance(result, dict) else None
    provenance.update({"finished_at": now(), "returncode": returncode, "timed_out": killed == "TIMEOUT", "killed": killed,
                       "source_identity_rc": source_identity_rc, "preflight_rc": preflight_rc,
                       "status": status, "taxonomy": taxonomy, "raw_status": "STALE_RESULT" if stale else raw_status_of(result), "artifact_state": artifact_state,
                       "verified": verified, "verify_report": str(verify_report) if verify_report else None, "verdict": verdict if isinstance(verdict, (str, int, float, type(None))) else str(verdict)[:200],
                       "result_file": str(result_path), "result_sha256": sha256(result_path) if result_path.exists() else None, "gpu_after": gpu_snapshot(),
                       "left_processes": list(run_command.left) or None})
    atomic_write(run_dir / "provenance.json", provenance)
    return status, run_id, result, provenance


def _index(entries):
    return {x.get("id"): x for x in entries if isinstance(x, dict) and isinstance(x.get("id"), str)}


def malformed_entries(queue):
    """[(position, entry, reason)] of entries that must never run: not an object, no string id, no status, or an id
    already used by an earlier entry (the later one is the malformed one)."""
    out, seen = [], set()
    for pos, x in enumerate(queue):
        if not isinstance(x, dict):
            out.append((pos, x, "not an object")); continue
        if not isinstance(x.get("id"), str) or not x["id"]:
            out.append((pos, x, "no id")); continue
        if x["id"] in seen:
            out.append((pos, x, f"duplicate id {x['id']}")); continue
        seen.add(x["id"])
        if not isinstance(x.get("status"), str) or not x["status"]:
            out.append((pos, x, "no status"))
    return out


def quarantine_malformed(queue):
    """Mark malformed objects BLOCKED / MALFORMED_ENTRY in place (once). -> [(position, id or None, reason)] newly marked
    or unmarkable. A marked entry is not PENDING for anything; an entry that is not an object is only reported."""
    out = []
    for pos, x, reason in malformed_entries(queue):
        if isinstance(x, dict):
            x.update({"status": "BLOCKED", "taxonomy": "BLOCKED", "raw_status": "MALFORMED_ENTRY", "artifact_state": "NONE", "blocked_origin": "malformed",
                      "blocked_reason": f"malformed entry: {reason}", "blocked_at": now()})
        out.append((pos, x.get("id") if isinstance(x, dict) else None, reason))
    return out


def requirement_check(req, local, other_cache):
    """-> ("OK" | "WAIT" | "BLOCKED", reason) for one requires item."""
    if isinstance(req, str):
        req = {"id": req}
    pid = req.get("id")
    idx = local
    if req.get("queue"):
        qp = str(req["queue"])
        if qp not in other_cache:
            try:
                other_cache[qp] = _index(entries_of(load_queue(qp)))
            except Exception as exc:
                other_cache[qp] = exc
        idx = other_cache[qp]
        if isinstance(idx, Exception):
            return "WAIT", f"producer queue {qp} unreadable: {type(idx).__name__}"
    p = idx.get(pid)
    if p is None:
        return "BLOCKED", f"required producer {pid} does not exist" + (f" in {req.get('queue')}" if req.get("queue") else "")
    st = p.get("status", "PENDING")
    if st in WAITING:
        return "WAIT", f"producer {pid} {st}"
    allow = req.get("artifact_state", "READY")
    allow = [allow] if isinstance(allow, str) else list(allow)
    state = p.get("artifact_state") or "UNKNOWN"
    if req.get("run_id") and p.get("run_id") != req["run_id"]:
        return "BLOCKED", f"producer {pid} run_id {p.get('run_id')} != required {req['run_id']}"
    if req.get("result_sha256") and p.get("result_sha256") != req["result_sha256"]:
        return "BLOCKED", f"producer {pid} result_sha256 differs from the required digest"
    if state not in allow:
        return "BLOCKED", f"producer {pid} status {st} artifact_state {state} not in {allow}"
    if state != "READY" and not req.get("run_id"):
        return "BLOCKED", f"producer {pid} artifact_state {state} is accepted only with a run_id pin"
    return "OK", f"producer {pid} {st} {state}"


def _accepted(entry):
    return set(entry.get("allow_dependency_status", DEFAULT_ALLOW))


def dependency_blockers(entry, by_id, status, origin):
    """Dependencies of `entry` that are in a final status the entry does not accept: [(id, kind)], kind in
    RETRYABLE / DEFINITIVE / TRANSITIVE. `status` / `origin` give each entry's status and blocked_origin (possibly
    as they will be after the pass being computed). A missing dependency is not handled here (admission blocks it)."""
    out, allow = [], _accepted(entry)
    for d in entry.get("depends", []):
        if d not in by_id or status[d] in WAITING or status[d] in allow:
            continue
        if status[d] == "BLOCKED" and origin[d] == "dependency":
            kind = "TRANSITIVE"
        elif (by_id[d].get("taxonomy") == "TECHNICAL_FAILURE"
              and str(by_id[d].get("raw_status", "")).upper() not in {str(x).upper() for x in by_id[d].get("fail_statuses", [])}):
            kind = "RETRYABLE"                                  # crash, timeout, kill, no result: no verdict was reached
        else:
            kind = "DEFINITIVE"
        out.append((d, kind))
    return out


def reconcile_dependencies(queue):
    """Pure: -> (to_block: [(entry, fields)], to_unblock: [entry]) so that, once applied, no PENDING entry sits behind
    a dependency that can no longer satisfy it and no dependency-blocked entry stays blocked after its dependencies
    recovered. Computed to a fixed point on private copies of the statuses; the queue is not modified."""
    bad = {id(x) for _, x, _ in malformed_entries(queue)}
    by_id = _index([x for x in queue if id(x) not in bad])
    status = {i: e["status"] for i, e in by_id.items()}
    origin = {i: e.get("blocked_origin") for i, e in by_id.items()}
    block, unblock = {}, {}
    for _ in range(2 * len(by_id) + 2):                         # each entry can change at most twice (see tests)
        changed = False
        for i, entry in by_id.items():
            blockers = dependency_blockers(entry, by_id, status, origin)
            if status[i] == "PENDING" and blockers:
                kinds = {k for _, k in blockers}
                kind = "DEPENDENCY_DEFINITIVE" if "DEFINITIVE" in kinds else "DEPENDENCY_RETRYABLE" if "RETRYABLE" in kinds else "DEPENDENCY_TRANSITIVE"
                block[i] = {"blocked_kind": kind,
                            "blocked_by": [{"id": d, "status": status[d], "run_id": by_id[d].get("run_id"), "kind": k} for d, k in blockers],
                            "blocked_reason": "dependency in a final status that is not accepted: " + ", ".join(f"{d}={status[d]} ({k.lower()})" for d, k in blockers)}
                was_blocked_before = unblock.pop(i, None) is not None
                if was_blocked_before and by_id[i].get("blocked_by") == block[i]["blocked_by"] and by_id[i].get("blocked_kind") == kind:
                    del block[i]                                # back to exactly the block it already carries: no change
                status[i], origin[i], changed = "BLOCKED", "dependency", True
            elif status[i] == "BLOCKED" and origin[i] == "dependency" and not blockers:
                if block.pop(i, None) is None:                  # not blocked in this same pass: a real un-block
                    unblock[i] = entry
                status[i], origin[i], changed = "PENDING", None, True
        if not changed:
            return [(by_id[i], f) for i, f in block.items()], list(unblock.values())
    raise RuntimeError("dependency reconciliation did not reach a fixed point")


BLOCK_FIELDS = ("blocked_origin", "blocked_kind", "blocked_by", "blocked_reason", "blocked_at", "taxonomy", "raw_status", "artifact_state")


def apply_reconciliation(queue, host=None):
    """Apply reconcile_dependencies to the queue in place. -> (blocked entries, unblocked entries)."""
    to_block, to_unblock = reconcile_dependencies(queue)
    for entry, fields in to_block:
        entry.update({"status": "BLOCKED", "taxonomy": "BLOCKED", "raw_status": "DEPENDENCY_NOT_SATISFIED", "artifact_state": "NONE",
                      "blocked_origin": "dependency", "blocked_at": now(), **fields})
        if host:
            entry["worker_host"] = host
    for entry in to_unblock:
        entry.setdefault("block_history", []).append({**{k: entry.get(k) for k in BLOCK_FIELDS}, "unblocked_at": now()})
        for k in BLOCK_FIELDS:
            entry.pop(k, None)
        gate = entry.pop("gate", None)
        if isinstance(gate, str) and gate.startswith("released_by_gate:"):
            # released by a serial gate before it was blocked: back behind that gate, which releases it again when the
            # machine is free (PENDING with a stale marker could start next to another lane's job)
            entry["status"], entry["held_reason"] = "HELD", gate.split(":", 1)[1]
        else:
            entry["status"] = "PENDING"
    return [e for e, _ in to_block], to_unblock


def admission(queue):
    """-> (first admissible PENDING entry or None, [(entry, reason)] entries that can never run -> BLOCKED)."""
    bad = {id(x) for _, x, _ in malformed_entries(queue)}
    local = _index([x for x in queue if id(x) not in bad])
    statuses = {i: x["status"] for i, x in local.items()}
    other_cache, blocked = {}, []
    for entry in queue:
        if id(entry) in bad or entry.get("status") != "PENDING":
            continue
        deps = entry.get("depends", [])
        missing = [d for d in deps if d not in statuses]
        if missing:
            blocked.append((entry, f"dependency {missing} does not exist in this queue")); continue
        # a dependency must be FINAL and accepted: a waiting status in the allow-list does not admit (safeguards v3)
        if not all(statuses[d] not in WAITING and statuses[d] in _accepted(entry) for d in deps):
            continue
        verdicts = [requirement_check(r, local, other_cache) for r in entry.get("requires", [])]
        bad = [r for v, r in verdicts if v == "BLOCKED"]
        if bad:
            blocked.append((entry, "; ".join(bad))); continue
        if any(v == "WAIT" for v, _ in verdicts):
            continue
        return entry, blocked
    return None, blocked


def choose(queue):
    """Legacy interface (pure): the first admissible PENDING entry, or None."""
    return admission(queue)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", type=Path, required=True)
    ap.add_argument("--runtime", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--coord", type=Path, required=True)
    ap.add_argument("--worker", required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--poll-s", type=float, default=10)
    ap.add_argument("--max-runtime-s", type=float, default=43200)
    ap.add_argument("--gpu-lock", type=Path, default=None, help="machine-wide lock file shared by every lane; an entry is a GPU job unless it says \"gpu\": false")
    ap.add_argument("--job-scope", choices=["systemd"], default=None, help="run every command of an entry in its own systemd user scope (control group): see safeguards v3")
    ap.add_argument("--no-gpu-lock", action="store_true", help="explicitly run without the machine-wide GPU lock (isolated tests, a machine with one lane and no other GPU user)")
    args = ap.parse_args()
    if args.gpu_lock is None and not args.no_gpu_lock:       # second infrastructure review: a launcher that forgets the option must not start
        ap.error("--gpu-lock FILE is required (or --no-gpu-lock, stated explicitly)")
    if args.gpu_lock is not None:
        args.gpu_lock = args.gpu_lock.resolve()
    if args.job_scope == "systemd":
        ok, why = probe_scopes()
        if not ok:
            print(f"{now()} REFUSED: --job-scope systemd but a user scope cannot be created ({why}); enable lingering for this user", file=sys.stderr, flush=True)
            sys.exit(4)
    args.queue = args.queue.resolve()                         # reads, writes and locks all use the resolved path (a final symlink too)
    args.runtime.mkdir(parents=True, exist_ok=True)
    singleton = acquire_singleton([args.runtime / "worker.lock", str(args.queue.resolve()) + ".worker.lock"])  # noqa: F841 (held for the process lifetime)
    ledger = args.runtime / "runtime_registry.jsonl"
    started = time.monotonic()

    def beat(state="IDLE", pid=None, entry_id=None):
        try:
            (args.runtime / "heartbeat").write_text(now() + "\n")
            if pid:                                             # kept apart from the heartbeat: a restarted worker must not erase the last job's identity
                atomic_write(args.runtime / "last_job.json", {"lane": args.worker, "lane_token": lane_token(args.worker), "job_scope": args.job_scope, "entry": entry_id or beat.entry, "child_pid": pid, "worker_pid": os.getpid(), "at": now(), "safeguards": SAFEGUARDS})
            atomic_write(args.runtime / "heartbeat.json", {"at": now(), "state": state, "entry": entry_id or beat.entry, "child_pid": pid, "worker_pid": os.getpid(), "safeguards": SAFEGUARDS,
                                                           "waiting": beat.waiting, "gpu_lock": str(args.gpu_lock) if args.gpu_lock else None, "malformed": beat.malformed, "job_scope": args.job_scope, "lane": args.worker})
        except Exception:
            pass
    beat.entry, beat.waiting, beat.malformed = None, None, 0
    beat()
    print(f"{now()} queue worker {args.worker} pid {os.getpid()} {SAFEGUARDS} queue {args.queue}", flush=True)
    reported_malformed = set()
    while time.monotonic() - started < args.max_runtime_s:
        locks, waiting = [], None
        with QueueLock(args.queue):
            container = load_queue(args.queue)
            queue = entries_of(container)
            malformed = quarantine_malformed(queue)
            beat.malformed = len(malformed_entries(queue))
            dep_blocked, dep_unblocked = apply_reconciliation(queue, socket.gethostname())
            entry, blocked = admission(queue)
            # an entry RUNNING in this worker's own queue is a lease nobody holds (this worker is the only one on the
            # queue and is not running anything): a worker died between marking it and finishing it. Nothing is admitted
            # until qrecover.py / qstale.py resolved it (start_worker.sh runs the recovery before every worker start).
            leases = [e["id"] for e in queue if isinstance(e, dict) and e.get("status") == "RUNNING"]
            if leases and entry is not None:
                waiting, entry = f"unrecovered RUNNING entries {leases}: run qrecover.py (or qstale.py) on this queue", None
            for b, reason in blocked:
                b.update({"status": "BLOCKED", "taxonomy": "BLOCKED", "raw_status": "NOT_ADMITTED", "artifact_state": "NONE", "blocked_reason": reason, "blocked_at": now(), "worker_host": socket.gethostname()})
            if entry is not None:
                # locks first, RUNNING after: an entry is never marked RUNNING while a process of a previous job of this
                # lane is alive, or (GPU jobs) while another lane's job holds the machine's GPU
                busy_scopes = []
                if args.job_scope == "systemd":                 # the control groups are the authority on what still runs
                    try:
                        busy_scopes = active_scopes(f"upb*-{lane_token(args.worker)}-*.scope")
                        if not busy_scopes and entry.get("gpu", True) is not False:
                            busy_scopes = active_scopes("upbgpu-*.scope")
                    except Exception as exc:                    # no answer from the manager = unknown = busy; nothing starts, the worker stays up
                        busy_scopes = [f"UNKNOWN ({type(exc).__name__}: {str(exc)[:120]})"]
                job = try_flock(args.runtime / "job.lock", f"lane {args.worker} entry {entry['id']}") if not busy_scopes else None
                if busy_scopes:
                    waiting, entry = f"control groups still hold processes: {busy_scopes[:4]}", None
                elif job is None:
                    waiting, entry = f"a process of a previous job of this lane is still alive ({holder_of(args.runtime / 'job.lock')})", None
                else:
                    locks.append(job)
                    if args.gpu_lock is not None and entry.get("gpu", True) is not False:
                        gpu = try_flock(args.gpu_lock, f"lane {args.worker} entry {entry['id']}")
                        if gpu is None:
                            waiting, entry = f"GPU held by {holder_of(args.gpu_lock)}", None
                            locks.pop().close()
                        else:
                            locks.append(gpu)
            if entry is not None:
                entry["status"] = "RUNNING"; entry["started_at"] = now(); entry["worker_host"] = socket.gethostname()
                # the attempt is named BEFORE the process exists, so that a recovery can find its directory and result
                entry["run_id"] = f"{entry['id']}-{dt.datetime.now().strftime('%Y%m%dT%H%M%S')}-{os.getpid()}-{int(time.time() * 1e6) % 1000000:06d}"
                entry["result_file_resolved"] = interpolate(entry.get("result_file", "{run_dir}/results.json"), {**_ctx(args), "run_dir": str(args.runtime / "runs" / entry["run_id"])})
                if not entry.get("expect"):
                    entry["dispatch_warning"] = "no expect spec: artifact completeness not verified (artifact_state UNVERIFIED; cannot satisfy requires READY)"
            new_malformed = [m for m in malformed if (m[0], m[2]) not in reported_malformed]
            if entry is not None or blocked or dep_blocked or dep_unblocked or new_malformed:
                save_queue(args.queue, container)
        atomic_write(args.runtime / "queue.json", container)
        for pos, mid, reason in new_malformed:
            reported_malformed.add((pos, reason))
            append_jsonl(ledger, {"experiment": mid, "position": pos, "status": "BLOCKED", "taxonomy": "BLOCKED", "raw_status": "MALFORMED_ENTRY", "artifact_state": "NONE", "reason": reason, "at": now(), "safeguards": SAFEGUARDS})
        beat.waiting = waiting
        for b in dep_blocked:
            append_jsonl(ledger, {"experiment": b["id"], "status": "BLOCKED", "taxonomy": "BLOCKED", "raw_status": "DEPENDENCY_NOT_SATISFIED", "artifact_state": "NONE",
                                  "blocked_kind": b.get("blocked_kind"), "blocked_by": b.get("blocked_by"), "reason": b.get("blocked_reason"), "at": now(), "safeguards": SAFEGUARDS})
        for b in dep_unblocked:
            append_jsonl(ledger, {"experiment": b["id"], "status": "PENDING", "event": "UNBLOCKED_DEPENDENCIES_RECOVERED", "at": now(), "safeguards": SAFEGUARDS})
        for b, reason in blocked:
            append_jsonl(ledger, {"experiment": b["id"], "status": "BLOCKED", "taxonomy": "BLOCKED", "raw_status": "NOT_ADMITTED", "artifact_state": "NONE", "reason": reason, "at": now(), "safeguards": SAFEGUARDS})
        beat()
        if entry is None:
            time.sleep(args.poll_s)
            continue
        beat.entry = entry["id"]
        try:
            status, run_id, result, provenance = run_entry(entry, args, beat, pass_fds=[f.fileno() for f in locks])
        except Exception as exc:
            status, run_id, result = "FAILED", None, None
            provenance = {"finished_at": now(), "result_sha256": None, "returncode": None, "taxonomy": "TECHNICAL_FAILURE", "raw_status": "WORKER_EXCEPTION", "artifact_state": "NONE", "error": f"{type(exc).__name__}: {exc}"}
        finally:
            for f in locks:                                 # the worker's copies; a surviving job process keeps its own
                f.close()
        beat.entry = None
        update = {"status": status, "run_id": run_id, "finished_at": provenance["finished_at"], "result_sha256": provenance.get("result_sha256"), "returncode": provenance.get("returncode"),
                  "raw_status": provenance.get("raw_status"), "taxonomy": provenance.get("taxonomy"), "artifact_state": provenance.get("artifact_state")}
        for k in ("killed", "verified", "verify_report", "source_identity_rc", "preflight_rc", "error", "note", "left_processes"):
            if provenance.get(k) is not None:
                update[k] = provenance[k]
        with QueueLock(args.queue):
            container = load_queue(args.queue)
            queue = entries_of(container)
            current = next((x for x in queue if x.get("id") == entry["id"]), None)
            if current is not None:
                current.update(update)
                save_queue(args.queue, container)
        atomic_write(args.runtime / "queue.json", container)
        append_jsonl(ledger, {"experiment": entry["id"], "status": status, "run_id": run_id, "raw_status": update["raw_status"], "taxonomy": update["taxonomy"], "artifact_state": update["artifact_state"], "entry_missing_at_finish": current is None, "result": result, "provenance": provenance})
        beat()
        time.sleep(1)


if __name__ == "__main__":
    main()
