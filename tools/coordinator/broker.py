#!/usr/bin/env python3
"""Deterministic broker between a research agent and the lab queues. Not an agent: it decides nothing scientific.
It is the ONLY path by which an unattended agent may change a queue, and it changes it in three ways only:

  status  OUT.json                    both queues (the peer's from a FRESH snapshot), budget, free disk, heartbeat
  release PLAN.json ID [ID...]        add entries of an APPROVED plan to this machine's queue (qadd), after the budget
                                      and disk guards pass for the sum of their estimates; entries keep the status
                                      the plan gives them (a ledger-held entry stays HELD: its gate releases it)
  hold    REASON ID [ID...]           put PENDING entries back on HELD (qhold): always allowed

Refusals (exit 4, nothing changed): a plan whose sha256 is not in the approvals file; an id that is not in the plan
or already in a queue; a peer snapshot older than the limit or unreadable; a budget or disk guard that does not
pass; a pause file. Every call appends one line to the broker log, refused or not.

Configuration: a JSON file given by UPB_BROKER_CONFIG (default ~/upb-broker/config.json):
  {"queue", "peer_snapshot", "peer_snapshot_time", "peer_refresh": [command...], "budget_guard", "qadd", "qhold",
   "approvals", "log", "pause_file", "heartbeat", "ceiling_h", "prefix", "disk_path", "disk_reserve_gib",
   "max_snapshot_age_s"}
A plan: {"schema": "upb-broker-plan/1", "title", "entries": [queue entries, each with "id", "status",
"estimate_h" (GPU-hours, 0 for CPU and for ledger-held arms whose gate entry carries the stage's hours),
"expected_gib"]}. A GPU entry's command must begin its work with the budget guard chained by `&&`. The approvals file
holds one line per approved plan, exactly "<sha256>  approved by <who> on <YYYY-MM-DD>"; it is written by the owner,
never by the broker. One call at a time (a lock); what was checked is what is released.

Limit, stated plainly: the broker and the agent run as the same user, so nothing but the agent's own sandbox stops
it from editing a queue file directly. The broker makes the allowed path explicit, checked and logged; it is not an
access control. Do not call the result unattended autonomy until a run of several days has shown it."""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time

FINAL = ("PASS", "FAIL", "FAILED", "INCONCLUSIVE", "BLOCKED", "SKIPPED")


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(p: str) -> str:
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


APPROVAL = re.compile(r"^([0-9a-f]{64})  approved by (\S.*\S) on (\d{4}-\d{2}-\d{2})\s*$")
ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
GUARDED = re.compile(r"(?:^|&&\s*|;\s*)python3 \S*budget_guard\.py [^;&|\n]+ &&")


def approved(plan_sha: str, approvals_text: str) -> str | None:
    """Who approved this plan, or None. Only a line of exactly this form approves:
    '<sha256>  approved by <who> on <YYYY-MM-DD>' (anything else — a comment, 'revoked', free text — does not)."""
    for line in approvals_text.splitlines():
        m = APPROVAL.match(line)
        if m and m.group(1) == plan_sha:
            return f"{m.group(2)} on {m.group(3)}"
    return None


def number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0


def load_plan(raw: bytes) -> dict:
    """The plan from the SAME bytes that were hashed; NaN / Infinity are not numbers of a plan."""
    def refuse(c):
        raise ValueError(f"{c} in a plan")
    return json.loads(raw.decode("utf-8"), parse_constant=refuse)


def select(plan: dict, ids: list[str], mine: set[str], peer: set[str] = frozenset()) -> tuple[list[dict], list[str]]:
    """Entries of the plan to add, in the plan's order, and the reasons to refuse the whole call. An id may be in
    neither queue; a dependency must be in THIS machine's queue or released with it (the peer's entries do not run here)."""
    problems = []
    if not isinstance(plan, dict) or plan.get("schema") != "upb-broker-plan/1" or not isinstance(plan.get("entries"), list):
        return [], ["not a upb-broker-plan/1"]
    by = {e.get("id"): e for e in plan["entries"] if isinstance(e, dict)}
    if len(by) != len(plan["entries"]) or None in by:
        problems.append("the plan has entries without an id or with a repeated id")
    for i in ids:
        if not isinstance(i, str) or not ID.match(i):
            problems.append(f"{i!r} is not an entry id")
        elif i not in by:
            problems.append(f"{i} is not in the plan")
        elif i in mine or i in peer:
            problems.append(f"{i} is already in a queue")
    chosen = [e for e in plan["entries"] if isinstance(e, dict) and e.get("id") in ids]
    known = set(mine) | set(ids)
    for e in chosen:
        if e.get("status") not in ("PENDING", "HELD"):
            problems.append(f"{e['id']}: status {e.get('status')} (a plan entry is PENDING or HELD)")
        if not number(e.get("estimate_h")) or not number(e.get("expected_gib")):
            problems.append(f"{e['id']}: estimate_h / expected_gib missing or not a finite number")
            continue
        if not isinstance(e.get("command"), str) or not e.get("result_file"):
            problems.append(f"{e['id']}: no command or result file")
        elif e["estimate_h"] > 0 and not GUARDED.search(e["command"]):
            problems.append(f"{e['id']}: a GPU entry whose command does not start its work with 'python3 …budget_guard.py … &&'")
        for d in e.get("depends") or []:
            if d not in known:
                problems.append(f"{e['id']}: dependency {d} is not in this machine's queue nor released with it")
    return chosen, problems


def decide(chosen: list[dict], budget: dict, free_gib: float, reserve_gib: float, snapshot_age_s: float | None, max_age_s: float, paused: bool) -> list[str]:
    """Reasons to refuse a release (empty = go). `budget` is the budget guard's own output for the sum of estimates."""
    r = []
    if paused:
        r.append("pause file present")
    if snapshot_age_s is None or snapshot_age_s > max_age_s:
        r.append(f"peer snapshot age {snapshot_age_s} s (limit {max_age_s})")
    if budget.get("status") != "COMPLETE":
        r.append(f"budget guard {budget.get('status')}: used {budget.get('used_h')} + {budget.get('stage_estimate_h')} of {budget.get('ceiling_h')}")
    need = sum(e["expected_gib"] for e in chosen)
    if free_gib - need < reserve_gib:
        r.append(f"disk: {free_gib:.0f} GiB free, {need:.0f} needed, reserve {reserve_gib:.0f}")
    return r


def log(cfg: dict, record: dict) -> None:
    os.makedirs(os.path.dirname(cfg["log"]), exist_ok=True)
    with open(cfg["log"], "a", encoding="utf-8") as f:
        f.write(json.dumps({"at": now(), **record}, ensure_ascii=False) + "\n")
        f.flush(); os.fsync(f.fileno())


def run(cmd: list[str], stdin: str | None = None, timeout: int = 300) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr)[-2000:]
    except (OSError, subprocess.TimeoutExpired) as e:
        return 99, repr(e)


def snapshot_age(cfg: dict) -> float | None:
    try:
        return max(0.0, time.time() - float(open(cfg["peer_snapshot_time"]).read().split()[0]))
    except (OSError, ValueError, IndexError):
        return None


def queue_ids(path: str) -> list[dict]:
    q = json.load(open(path, encoding="utf-8"))
    if not isinstance(q, list):
        raise ValueError(f"{path} is not a queue")
    return q


def budget(cfg: dict, estimate: float, out: str) -> dict:
    rc, txt = run(["python3", cfg["budget_guard"], out, str(cfg["ceiling_h"]), str(estimate), cfg["prefix"], cfg["queue"], cfg["peer_snapshot"]])
    try:
        return json.load(open(out))
    except (OSError, ValueError):
        return {"status": "UNREADABLE", "detail": txt[-300:], "rc": rc}


def free_gib(path: str) -> float:
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize / 2 ** 30


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in ("status", "release", "hold") or len(argv) < (2 if argv[0] == "status" else 3):
        print(__doc__); return 2
    cfg = json.load(open(os.environ.get("UPB_BROKER_CONFIG", os.path.expanduser("~/upb-broker/config.json"))))
    cmd = argv[0]
    os.makedirs(os.path.dirname(cfg["log"]), exist_ok=True)
    with open(cfg["log"] + ".lock", "a+") as lock:                # one broker call at a time: what is checked is what is released
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        return locked(cfg, cmd, argv)


def refuse(cfg: dict, record: dict, reasons: list[str]) -> int:
    log(cfg, {**record, "refused": reasons})
    print("REFUSED: " + "; ".join(reasons), file=sys.stderr)
    return 4


def locked(cfg: dict, cmd: str, argv: list[str]) -> int:
    if cmd == "hold":
        reason, ids = argv[1], argv[2:]
        if not all(ID.match(i) for i in ids):
            return refuse(cfg, {"command": "hold", "ids": ids}, ["an argument is not an entry id"])
        rc, txt = run(["python3", cfg["qhold"], cfg["queue"], f"BROKER: {reason}", *ids])
        log(cfg, {"command": "hold", "ids": ids, "reason": reason, "rc": rc, "output": txt[-300:]})
        print(txt); return 0 if rc == 0 else 4
    plan_sha = chosen = who = None
    if cmd == "release":                                          # everything that needs no network and changes nothing comes first
        plan_p, ids = argv[1], argv[2:]
        record = {"command": "release", "ids": ids}
        try:
            raw = open(plan_p, "rb").read()
            plan_sha, plan = hashlib.sha256(raw).hexdigest(), load_plan(raw)
            mine = queue_ids(cfg["queue"])
        except (OSError, ValueError) as e:
            return refuse(cfg, record, [f"plan or queue unreadable: {e!r}"])
        record["plan_sha256"] = plan_sha
        if os.path.exists(cfg["pause_file"]):
            return refuse(cfg, record, ["pause file present"])
        try:
            who = approved(plan_sha, open(cfg["approvals"], encoding="utf-8").read())
        except OSError:
            who = None
        if not who:
            return refuse(cfg, record, [f"plan {plan_sha[:12]} is not approved"])
    if cfg.get("peer_refresh"):
        run(list(cfg["peer_refresh"]), timeout=180)                # a failed refresh shows as an old snapshot below
    age = snapshot_age(cfg)
    try:
        mine, peer = queue_ids(cfg["queue"]), queue_ids(cfg["peer_snapshot"])
    except (OSError, ValueError) as e:
        return refuse(cfg, {"command": cmd}, [f"queue unreadable: {e!r}"])
    tmp = os.path.join(os.path.dirname(cfg["log"]), f"budget_{os.getpid()}.json")
    try:
        if cmd == "status":
            counts = lambda q: {s: sum(e.get("status") == s for e in q) for s in sorted({str(e.get("status")) for e in q})}      # noqa: E731
            open_ = lambda q: [{"id": e["id"], "status": e["status"]} for e in q if e.get("status") not in FINAL][:60]         # noqa: E731
            body = {"schema": "upb-broker-status/1", "at": now(), "paused": os.path.exists(cfg["pause_file"]), "peer_snapshot_age_s": age, "budget": budget(cfg, 0.0, tmp),
                    "free_gib": round(free_gib(cfg["disk_path"]), 1), "this_queue": {"counts": counts(mine), "not_final": open_(mine)},
                    "peer_queue": {"counts": counts(peer), "not_final": open_(peer)}}
            try:
                body["heartbeat"] = json.load(open(cfg["heartbeat"]))
            except (OSError, ValueError):
                body["heartbeat"] = None
            with open(argv[1] + ".tmp", "w", encoding="utf-8") as f:
                json.dump(body, f, ensure_ascii=False, indent=1)
            os.replace(argv[1] + ".tmp", argv[1])
            log(cfg, {"command": "status", "out": argv[1]})
            print(json.dumps({k: body[k] for k in ("paused", "peer_snapshot_age_s", "free_gib")} | {"used_h": body["budget"].get("used_h"), "ceiling_h": body["budget"].get("ceiling_h")}))
            return 0
        chosen, problems = select(plan, ids, {e["id"] for e in mine}, {e["id"] for e in peer})
        if problems or not chosen:
            return refuse(cfg, record, problems or ["nothing to release"])
        b = budget(cfg, sum(e["estimate_h"] for e in chosen), tmp)
        reasons = decide(chosen, b, free_gib(cfg["disk_path"]), float(cfg["disk_reserve_gib"]), age, float(cfg["max_snapshot_age_s"]), os.path.exists(cfg["pause_file"]))
        if reasons:
            return refuse(cfg, record, reasons)
        entries = [{k: v for k, v in e.items() if k not in ("estimate_h", "expected_gib")} | {"released": {"by": f"broker, plan {plan_sha[:12]} approved by {who}", "at": now()}} for e in chosen]
        if os.path.exists(cfg["pause_file"]):                      # the guards took time: a pause written meanwhile still stops the release
            return refuse(cfg, record, ["pause file present"])
        rc, txt = run(["python3", cfg["qadd"], cfg["queue"]], stdin=json.dumps(entries, ensure_ascii=False))
        log(cfg, {**record, "approved_by": who, "released": [e["id"] for e in entries], "rc": rc, "output": txt[-300:]})
        print(txt); return 0 if rc == 0 else 4
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
