#!/usr/bin/env python3
"""Put entries a dead worker left RUNNING (power cut, reboot) back to PENDING, under the worker's lock convention.
Refuses to touch a queue whose worker is alive (the worker's singleton flock is held). Nothing is deleted.

Per interrupted entry (the interruption is recorded in the entry's `interruptions`, apart from the bounded
`history` of qretry.py: a power cut is not a failed attempt):
  result file present            left RUNNING, reported: a human decides (the job may have finished)
  journalled evaluator (r3)      PENDING; unparseable trailing journal lines are cut (original kept beside it)
  plain trainer (upbn/train.py)  PENDING with `--resume` on the newest checkpoint whose file matches the sha256
                                 of its index; config and telemetry of the interrupted part are copied beside them
  revision-3 acquisition trainer PENDING, output left in place: its launcher (v3/run_acq3_train.sh) continues from
  (v3/run_acq3_train.sh)         the lexically last checkpoint by itself (bit-exact on the CPU, ledger NA-D07). That
                                 checkpoint is verified here against the sha256 of its index first; if it does not
                                 match (or has no index), the whole partial output is moved aside and the entry
                                 starts again. No checkpoint yet: left in place, the launcher moves it aside.
  anything else under runs/X/Y   the partial output directory is MOVED aside (`_interrupted_<stamp>`), PENDING
  anything else                  PENDING, output untouched

Refused (exit 4, queue untouched) while a job of the lane is alive although its worker is not (qlive.py: the lane's
job lock, or the process group of the last child in the heartbeat): the entry would be started a second time.
Exit 3: a worker holds the queue (nothing to recover). The queue path is resolved first (one lock file per queue).

usage: qrecover.py QUEUE.json REASON [--dry-run] [--runtime DIR] [--runs DIR]"""
import fcntl
import hashlib
import json
import os
import re
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qlive  # noqa: E402

path, reason, dry = os.path.realpath(sys.argv[1]), sys.argv[2], "--dry-run" in sys.argv[3:]
opt = lambda name, default: sys.argv[sys.argv.index(name) + 1] if name in sys.argv[3:] else default  # noqa: E731
stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
RUNS = os.path.join(opt("--runs", "/home/gabriele/fable-upb-staging/regression/upb_native_r9/runs"), "")
RUNTIME = opt("--runtime", qlive.runtime_of(path))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def trim_journal(p):
    """Drop trailing lines that are not JSON (a cut write); the original stays as P.interrupted_<stamp>."""
    lines = open(p, "rb").read().split(b"\n")
    keep = list(lines)
    while keep:
        try:
            if keep[-1].strip():
                json.loads(keep[-1].decode("utf-8"))
                break
        except Exception:
            pass
        keep.pop()
    good = b"\n".join(keep) + (b"\n" if keep else b"")
    if good != open(p, "rb").read():
        shutil.copy2(p, f"{p}.interrupted_{stamp}")
        with open(p + ".tmp", "wb") as f:
            f.write(good)
        os.replace(p + ".tmp", p)
        return len(lines) - len(keep)
    return 0


def newest_checkpoint(train_dir):
    best, best_step = None, -1
    for name in sorted(os.listdir(train_dir)):
        if not re.fullmatch(r"(checkpoint_\d+|rolling_checkpoint)\.json", name):
            continue
        try:
            idx = json.load(open(f"{train_dir}/{name}"))
        except Exception:
            continue                            # an index cut by the power loss describes nothing
        full, step = idx.get("full"), int(idx.get("step", -1))
        if step > best_step and full and os.path.exists(full) and sha256(full) == idx.get("full_sha256"):
            best, best_step = full, step
    return best


with open(path + ".worker.lock", "a+") as wl:
    try:
        fcntl.flock(wl.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print(f"a worker holds {path}.worker.lock: queue not touched", file=sys.stderr)
        sys.exit(3)
    alive = qlive.alive_reasons(RUNTIME)
    if alive:
        print(f"a job of this lane is alive without its worker ({'; '.join(alive)}): queue not touched", file=sys.stderr)
        sys.exit(4)
    with open(path + ".lock", "a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        q = json.load(open(path))
        report, refused = [], False
        assume = opt("--assume-dead", None)                     # a human's statement, recorded, when no evidence can exist (old worker, no heartbeat)
        for e in q:
            if not isinstance(e, dict) or e.get("status") != "RUNNING":
                continue                                        # malformed items are the worker's to quarantine; they are never recovered
            why_dead = qlive.death_evidence(RUNTIME, e) or (f"stated by the operator: {assume}" if assume else None)
            if why_dead is None and not (e.get("run_id") and not os.path.isdir(os.path.join(RUNTIME, "runs", e["run_id"]))):
                report.append((e.get("id"), "no evidence that its job is dead (no reboot since it started, no heartbeat of it): left RUNNING; "
                                            "check the process list, then --assume-dead REASON or qstale.py")); refused = True; continue
            why_dead = why_dead or "its attempt directory was never created: the worker died before starting the process"
            rf, cmd = e.get("result_file_resolved") or e.get("result_file") or "", e["command"]
            out = os.path.dirname(rf) if rf and "{run_dir}" not in rf else ""
            action = "pending"
            if rf and "{run_dir}" not in rf and os.path.exists(rf):
                report.append((e["id"], "result file present: left RUNNING for review")); continue
            if "/r3/run_eval.sh" in cmd:
                cut = 0
                if out and os.path.isdir(out) and not dry:
                    for root, _, files in os.walk(out):
                        cut += sum(trim_journal(os.path.join(root, f)) for f in files if f.endswith(".partial.jsonl"))
                action = f"journalled evaluator resumes (journal lines cut: {cut})"
            # Only the plain trainer is resumed: its exact resume is smoke-tested. The acquisition and alignment
            # trainers have a --resume option that no smoke has compared with an uninterrupted run, so their
            # partial output is moved aside below and the entry starts again (slower, never silently different).
            elif re.search(r"v2/run_(wave2_)?train\.sh", cmd) and out and os.path.isdir(out):
                ck = newest_checkpoint(out)
                if ck is None:
                    report.append((e["id"], "no verified checkpoint: left RUNNING for review")); continue
                if not dry:
                    for name in ("config.json", "train_telemetry.jsonl", "progress.jsonl"):
                        if os.path.exists(f"{out}/{name}"):
                            shutil.copy2(f"{out}/{name}", f"{out}/{name}.interrupted_{stamp}")
                e.setdefault("command_before_resume", cmd)
                e["command"] = re.sub(r" --resume \S+", "", cmd) + f" --resume {ck}"
                action = f"trainer resumes from {os.path.basename(ck)}"
            elif "/v3/run_acq3_train.sh" in cmd and out and os.path.isdir(out):
                cks = sorted(n for n in os.listdir(out) if re.fullmatch(r"checkpoint_\d+\.pt", n))
                if not cks:
                    action = "revision-3 trainer: no checkpoint yet, output left in place (the launcher moves it aside and starts again)"
                else:
                    last = f"{out}/{cks[-1]}"
                    try:
                        good = json.load(open(last[:-3] + ".json")).get("full_sha256") == sha256(last)
                    except Exception:
                        good = False
                    if good:
                        action = f"revision-3 trainer: the launcher continues from {cks[-1]} (digest verified against its index)"
                    else:
                        if not dry:
                            os.rename(out, f"{out}_interrupted_{stamp}")
                        action = f"revision-3 trainer: {cks[-1]} does not match its index: partial output moved aside ({out}_interrupted_{stamp}), starts again"
            elif out.startswith(RUNS) and out[len(RUNS):].strip("/").count("/") >= 1 and os.path.isdir(out):
                if not dry:
                    os.rename(out, f"{out}_interrupted_{stamp}")
                action = f"partial output moved aside: {out}_interrupted_{stamp}"
            keep = ("run_id", "started_at", "worker_host")
            e.setdefault("interruptions", []).append({**{k: e.get(k) for k in keep}, "reason": reason, "at": stamp, "action": action, "dead_because": why_dead})
            for k in keep + ("result_file_resolved",):
                e.pop(k, None)
            e["status"] = "PENDING"
            report.append((e["id"], action))
        if not dry and report:
            tmp = path + ".qrecover.tmp"
            with open(tmp, "w") as f:
                f.write(json.dumps(q, ensure_ascii=False, indent=2) + "\n")
                f.flush(); os.fsync(f.fileno())
            os.replace(tmp, path)
            dfd = os.open(os.path.dirname(path) or ".", os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        for r in report:
            print("DRY" if dry else "RECOVER", *r)
        if refused:
            sys.exit(4)
        if not dry and any(isinstance(e, dict) and e.get("status") == "RUNNING" for e in q):
            # e.g. a result file is present: a human decides (qstale.py, or the entry's real outcome). A worker started now
            # would wait for ever on that lease: say so with an exit code start_worker.sh does not accept.
            print("unresolved RUNNING entries remain (see above): resolve them before a worker is started", file=sys.stderr)
            sys.exit(5)
