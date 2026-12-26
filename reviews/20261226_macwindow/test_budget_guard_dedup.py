"""Pure tests for the budget-guard dedup proposal (Mac-only, stdlib).

Run: python3 test_budget_guard_dedup.py
Demonstrates: (a) live guard double-counts an attempt present in two
queue files; (b) proposal counts it once; (c) proposal still fails
closed on unreadable queue; (d) retries/history still counted.
"""
import importlib.util
import json
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


live = load("live_guard", os.path.join(ROOT, "experiments/r9/v3/budget_guard.py"))
prop = load("prop_guard", os.path.join(HERE, "budget_guard_dedup_proposal.py"))

E1 = {"id": "SA-TEST-1", "status": "PASS",
      "started_at": "2026-12-26T00:00:00Z", "finished_at": "2026-12-26T02:00:00Z"}  # 2h
E2 = {"id": "SA-TEST-2", "status": "PASS",
      "started_at": "2026-12-26T00:00:00Z", "finished_at": "2026-12-26T01:00:00Z",
      "history": [{"started_at": "2026-12-25T20:00:00Z",
                   "finished_at": "2026-12-25T20:30:00Z"}]}  # 1h + 0.5h history


def run_guard(mod, files, tmp):
    out = os.path.join(tmp, "out.json")
    # ceiling via command (no authorisation file beside module -> margin 0 in live;
    # proposal resolves ceiling_file relative to ITS location: pass explicitly)
    rc = mod.main([out, "380", "0.0", "SA"] + files,
                  ceiling_file=os.path.join(tmp, "nonexistent_ceiling.json"))
    return rc, json.load(open(out))


def main():
    tmp = tempfile.mkdtemp(prefix="budget-dedup-test-")
    q1 = os.path.join(tmp, "q1.json")
    q2 = os.path.join(tmp, "q2.json")  # peer: overlaps E1 (merged-ledger overlap)
    json.dump([E1, E2], open(q1, "w"))
    json.dump([E1], open(q2, "w"))
    # peer snapshot fresh (no stale charge)
    open(os.path.join(tmp, "snapshot_at.txt"), "w").write(str(time.time()))

    rc_l, res_l = run_guard(live, [q1, q2], tmp)
    rc_p, res_p = run_guard(prop, [q1, q2], tmp)
    print("live  used_h =", res_l["used_h"], "rc", rc_l)       # expect 2+1.5 +2 (dup) = 5.5
    print("prop  used_h =", res_p["used_h"], "rc", rc_p)       # expect 3.5
    assert res_l["used_h"] == 5.5, res_l["used_h"]
    assert res_p["used_h"] == 3.5, res_p["used_h"]
    assert res_p["queues"][q2]["deduped_attempts"] == 1

    # fail-closed: unreadable peer (no snapshot time beside it) must refuse too
    sub = os.path.join(tmp, "peerbad")
    os.makedirs(sub)
    q3 = os.path.join(sub, "q3.json")
    json.dump([E1], open(q3, "w"))
    rc_bad, res_bad = run_guard(prop, [q1, q3], tmp)
    assert rc_bad == 4 and res_bad["status"] == "FAILED", (rc_bad, res_bad)
    print("fail-closed OK")

    # RUNNING partial in peer snapshot, finished in local: max wins, counted once
    import datetime as dt
    t0 = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=3)
    t1 = t0 + dt.timedelta(hours=3)
    e_run = {"id": "SA-TEST-9", "status": "RUNNING",
             "started_at": t0.strftime("%Y-%m-%dT%H:%M:%SZ")}
    e_fin = {"id": "SA-TEST-9", "status": "PASS",
             "started_at": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
             "finished_at": t1.strftime("%Y-%m-%dT%H:%M:%SZ")}
    q4 = os.path.join(tmp, "q4.json")
    q5 = os.path.join(tmp, "q5.json")
    json.dump([e_fin], open(q4, "w"))
    json.dump([e_run], open(q5, "w"))
    # snapshot taken 10 min ago is "now" for the partial: 2.83h < 3h finished
    open(os.path.join(tmp, "snapshot_at.txt"), "w").write(str(time.time() - 600))
    rc_m, res_m = run_guard(prop, [q4, q5], tmp)
    assert res_m["used_h"] == 3.0, res_m["used_h"]
    print("partial-vs-finished max-wins OK")
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
