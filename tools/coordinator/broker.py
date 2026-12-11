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
"estimate_h" (GPU-hours, 0 for CPU), "expected_gib"]}. The approvals file holds one line per approved plan:
"<sha256>  <who, when>"; it is written by the owner, never by the broker.

Limit, stated plainly: the broker and the agent run as the same user, so nothing but the agent's own sandbox stops
it from editing a queue file directly. The broker makes the allowed path explicit, checked and logged; it is not an
access control. Do not call the result unattended autonomy until a run of several days has shown it."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time

FINAL = ("PASS", "FAIL", "FAILED", "INCONCLUSIVE", "BLOCKED", "SKIPPED")


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(p: str) -> str:
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def approved(plan_sha: str, approvals_text: str) -> str | None:
    """The approval line's author for this plan, or None. A line is '<sha256>  <who, when>'; '#' starts a comment."""
    for line in approvals_text.splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2 and not line.lstrip().startswith("#") and parts[0] == plan_sha and parts[1].strip():
            return parts[1].strip()
    return None


def select(plan: dict, ids: list[str], queued: set[str]) -> tuple[list[dict], list[str]]:
    """Entries of the plan to add, in the plan's order, and the reasons to refuse the whole call."""
    problems = []
    if plan.get("schema") != "upb-broker-plan/1" or not isinstance(plan.get("entries"), list):
        return [], ["not a upb-broker-plan/1"]
    by = {e.get("id"): e for e in plan["entries"]}
    if len(by) != len(plan["entries"]) or None in by:
        problems.append("the plan has entries without an id or with a repeated id")
    for i in ids:
        if i not in by:
            problems.append(f"{i} is not in the plan")
        elif i in queued:
            problems.append(f"{i} is already in a queue")
    chosen = [e for e in plan["entries"] if e.get("id") in ids]
    known = queued | set(ids)
    for e in chosen:
        if e.get("status") not in ("PENDING", "HELD"):
            problems.append(f"{e['id']}: status {e.get('status')} (a plan entry is PENDING or HELD)")
        if not isinstance(e.get("estimate_h"), (int, float)) or e["estimate_h"] < 0 or not isinstance(e.get("expected_gib"), (int, float)) or e["expected_gib"] < 0:
            problems.append(f"{e['id']}: no estimate_h / expected_gib")
            continue
        if not isinstance(e.get("command"), str) or not e.get("result_file"):
            problems.append(f"{e['id']}: no command or result file")
        elif e["estimate_h"] > 0 and "budget_guard.py" not in e["command"] and "budget_guard.py" not in str(e.get("preflight", "")) and not e["id"].endswith("-GATE"):
            problems.append(f"{e['id']}: a GPU entry whose own command does not run the budget guard")
        for d in e.get("depends") or []:
            if d not in known:
                problems.append(f"{e['id']}: unknown dependency {d}")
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
    if not argv or argv[0] not in ("status", "release", "hold"):
        print(__doc__); return 2
    cfg = json.load(open(os.environ.get("UPB_BROKER_CONFIG", os.path.expanduser("~/upb-broker/config.json"))))
    cmd = argv[0]
    os.makedirs(os.path.dirname(cfg["log"]), exist_ok=True)
    if cmd == "hold":
        reason, ids = argv[1], argv[2:]
        rc, txt = run(["python3", cfg["qhold"], cfg["queue"], f"BROKER: {reason}", *ids])
        log(cfg, {"command": "hold", "ids": ids, "reason": reason, "rc": rc, "output": txt[-300:]})
        print(txt); return 0 if rc == 0 else 4
    if cfg.get("peer_refresh"):
        run(list(cfg["peer_refresh"]), timeout=180)                # a failed refresh shows as an old snapshot below
    age = snapshot_age(cfg)
    try:
        mine, peer = queue_ids(cfg["queue"]), queue_ids(cfg["peer_snapshot"])
    except (OSError, ValueError) as e:
        log(cfg, {"command": cmd, "refused": [f"queue unreadable: {e!r}"]})
        print(f"REFUSED: queue unreadable: {e!r}", file=sys.stderr); return 4
    paused = os.path.exists(cfg["pause_file"])
    tmp = os.path.join(os.path.dirname(cfg["log"]), f"budget_{os.getpid()}.json")
    if cmd == "status":
        counts = lambda q: {s: sum(e.get("status") == s for e in q) for s in sorted({e.get("status") for e in q})}      # noqa: E731
        open_ = lambda q: [{"id": e["id"], "status": e["status"]} for e in q if e.get("status") not in FINAL][:60]         # noqa: E731
        body = {"schema": "upb-broker-status/1", "at": now(), "paused": paused, "peer_snapshot_age_s": age, "budget": budget(cfg, 0.0, tmp),
                "free_gib": round(free_gib(cfg["disk_path"]), 1), "this_queue": {"counts": counts(mine), "not_final": open_(mine)},
                "peer_queue": {"counts": counts(peer), "not_final": open_(peer)}}
        try:
            body["heartbeat"] = json.load(open(cfg["heartbeat"]))
        except (OSError, ValueError):
            body["heartbeat"] = None
        if os.path.exists(tmp):
            os.unlink(tmp)
        with open(argv[1] + ".tmp", "w", encoding="utf-8") as f:
            json.dump(body, f, ensure_ascii=False, indent=1)
        os.replace(argv[1] + ".tmp", argv[1])
        print(json.dumps({k: body[k] for k in ("paused", "peer_snapshot_age_s", "free_gib")} | {"used_h": body["budget"].get("used_h"), "ceiling_h": body["budget"].get("ceiling_h")}))
        return 0
    plan_p, ids = argv[1], argv[2:]
    plan_sha = sha256_file(plan_p)
    try:
        who = approved(plan_sha, open(cfg["approvals"], encoding="utf-8").read())
    except OSError:
        who = None
    refusals = [] if who else [f"plan {plan_sha[:12]} is not in the approvals file"]
    chosen, problems = select(json.load(open(plan_p, encoding="utf-8")), ids, {e["id"] for e in mine} | {e["id"] for e in peer})
    refusals += problems
    if not refusals:
        b = budget(cfg, sum(e["estimate_h"] for e in chosen), tmp)
        refusals += decide(chosen, b, free_gib(cfg["disk_path"]), float(cfg["disk_reserve_gib"]), age, float(cfg["max_snapshot_age_s"]), paused)
    if os.path.exists(tmp):
        os.unlink(tmp)
    if refusals or not chosen:
        refusals = refusals or ["nothing to release"]
        log(cfg, {"command": "release", "plan_sha256": plan_sha, "ids": ids, "refused": refusals})
        print("REFUSED: " + "; ".join(refusals), file=sys.stderr); return 4
    entries = [{k: v for k, v in e.items() if k not in ("estimate_h", "expected_gib")} | {"released": {"by": f"broker, plan {plan_sha[:12]} approved by {who}", "at": now()}} for e in chosen]
    rc, txt = run(["python3", cfg["qadd"], cfg["queue"]], stdin=json.dumps(entries, ensure_ascii=False))
    log(cfg, {"command": "release", "plan_sha256": plan_sha, "approved_by": who, "ids": [e["id"] for e in entries], "rc": rc, "output": txt[-300:]})
    print(txt); return 0 if rc == 0 else 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
