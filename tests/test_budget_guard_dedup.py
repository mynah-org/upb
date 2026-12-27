"""Cross-file dedup, confirmed/reserved/stale split and corrections receipts for the budget guard.

Pure-python, Mac-runnable:  python3 -m pytest -q tests/test_budget_guard_dedup.py

Implements the semantics of the independent review of 2026-12-27
(reviews/20261227_macwindow/BUDGET_REVIEW.md sections 5 and 7, changes C1-C5)
plus the specifiable Neon Q4 additions (finite bounds, sidecar identity by
(st_dev, st_ino), FAILED verdict on bad argv). Two task-checklist phrases are
reconciled with that reviewed design as DESIGN-DECISIONS, asserted here:
- a conflicting duplicate across files is NOT refused: C1 max-wins per attempt
  (never undercounts any copy; refusal is reserved for C5 negative/future
  durations and malformed corrections). Within one file duplicates SUM (C1),
  so a duplicated row in a merged ledger stays visible instead of being
  silently absorbed.
- a torn corrections line is refused, not ignored (review section 5.4: every
  line must parse, else the gate fails).
"""
import copy
import datetime as dt
import hashlib
import importlib.util
import json
import random
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("budget_guard_dedup", ROOT / "experiments" / "r9" / "v3" / "budget_guard.py")
g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)

NOW = dt.datetime.now(dt.timezone.utc)


def iso_at(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def ago(h):
    return NOW - dt.timedelta(hours=h)


def iso(h_ago):
    return iso_at(ago(h_ago))


def write_queue(path, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries))
    return str(path)


def set_snapshot(queue_path, when):
    sidecar = Path(queue_path).parent / "snapshot_at.txt"
    sidecar.write_text(f"{when.timestamp():.0f}\n")
    return sidecar


def call(tmp_path, queue_paths, ceiling="380", estimate="0", prefixes="SA", out_name="out.json"):
    ceil = tmp_path / "ceiling.json"          # absent unless the test writes it: command ceiling, margin 0
    out = tmp_path / out_name
    rc = g.main([str(out), ceiling, estimate, prefixes] + [str(q) for q in queue_paths], ceiling_file=str(ceil))
    return rc, json.loads(out.read_text())


def fin(eid, start_h_ago, dur_h, **kw):
    e = {"id": eid, "status": "PASS", "started_at": iso(start_h_ago), "finished_at": iso(start_h_ago - dur_h)}
    e.update(kw)
    return e


def identity(res):
    return res["used_confirmed_h"] + res["used_reserved_h"] + res["stale_charge_h"] + res["margin_h"]


def test_cross_file_duplicate_attempt_counted_once_three_way(tmp_path):
    # P1: the same finished 2 h attempt verbatim in three files charges 2 h, not 6 h.
    e1 = fin("SA-1", 5, 2)
    e2 = fin("SA-2", 4, 1.5)
    q1 = write_queue(tmp_path / "q1.json", [e1, e2])
    q2 = write_queue(tmp_path / "peer1" / "q2.json", [e1]); set_snapshot(q2, NOW)
    q3 = write_queue(tmp_path / "peer2" / "q3.json", [e1]); set_snapshot(q3, NOW)
    rc, res = call(tmp_path, [q1, q2, q3])
    assert rc == 0 and res["status"] == "COMPLETE"
    assert res["used_h"] == pytest.approx(3.5, abs=0.01)
    assert res["used_confirmed_h"] == pytest.approx(3.5, abs=0.01)
    assert res["used_reserved_h"] == pytest.approx(0.0, abs=0.01)
    assert res["deduped_h"] == pytest.approx(4.0, abs=0.01)          # pre-dedup 7.5 - gate 3.5
    assert res["queues"][q2]["deduped_attempts"] == 1
    assert res["queues"][q1]["hours"] == pytest.approx(3.5, abs=0.01)  # per-file figure stays pre-dedup
    assert res["corrections"] is None                                # absent corrections file: valid, echoed null
    assert identity(res) == pytest.approx(res["used_h"], abs=0.01)


def test_retry_with_new_attempt_counted_separately(tmp_path):
    # A retry is a NEW attempt (new started_at): history 0.5 h + new main 1 h both count.
    e = fin("SA-R", 2, 1, history=[{"started_at": iso(6), "finished_at": iso(5.5)}])
    q = write_queue(tmp_path / "q.json", [e])
    rc, res = call(tmp_path, [q])
    assert rc == 0 and res["used_confirmed_h"] == pytest.approx(1.5, abs=0.01)


def test_retry_migration_main_to_history_dedups_cross_file(tmp_path):
    # P3 (review F1): file A has the attempt as main; after qretry file B holds the same
    # (started_at, finished_at) pair in history plus a new 1 h main attempt. True work 4 h.
    old = {"started_at": iso(9), "finished_at": iso(6)}              # 3 h attempt
    qa = write_queue(tmp_path / "a.json", [dict({"id": "SA-M", "status": "PASS"}, **old)])
    qb_entry = {"id": "SA-M", "status": "PASS", "started_at": iso(2), "finished_at": iso(1), "history": [old]}
    qb = write_queue(tmp_path / "peer" / "b.json", [qb_entry]); set_snapshot(qb, NOW)
    rc, res = call(tmp_path, [qa, qb])
    assert rc == 0 and res["used_h"] == pytest.approx(4.0, abs=0.01) and res["used_confirmed_h"] == pytest.approx(4.0, abs=0.01)


def test_resume_cut_plus_new_running_no_double_count(tmp_path):
    # qrecover resume: the interrupted attempt becomes a cut (started ago(3) .. at ago(1) = 2 h confirmed),
    # the resumed run writes a fresh started_at (RUNNING ago(0.5) = reserved). A stale local RUNNING copy of
    # the old attempt (3 h to now) must not double-charge the cut: gate = max(3, 2), confirmed = 2.
    cut = {"started_at": iso(3), "at": ago(1).strftime("%Y%m%dT%H%M%SZ")}
    resumed = {"id": "SA-C", "status": "RUNNING", "started_at": iso(0.5), "interruptions": [cut]}
    qp = write_queue(tmp_path / "peer" / "p.json", [resumed]); set_snapshot(qp, NOW)
    ql = write_queue(tmp_path / "l.json", [{"id": "SA-C", "status": "RUNNING", "started_at": iso(3)}])
    rc, res = call(tmp_path, [ql, qp])
    assert rc == 0
    assert res["used_confirmed_h"] == pytest.approx(2.0, abs=0.01)
    assert res["used_reserved_h"] == pytest.approx(1.5, abs=0.01)    # 1 h excess of the RUNNING copy + 0.5 h resumed run
    assert res["used_h"] == pytest.approx(3.5, abs=0.01)
    assert res["queues"][qp]["entries"] == 1                         # F7: no pseudo-ids from history/cut spellings


def test_history_reorder_cross_file_dedups(tmp_path):
    # P2 (review F2): history [h1, h2] in file A, [h2, h1] in file B — index-free keys dedup both.
    h1 = {"started_at": iso(10), "finished_at": iso(9)}              # 1 h
    h2 = {"started_at": iso(8), "finished_at": iso(6.5)}             # 1.5 h
    main = {"started_at": iso(2), "finished_at": iso(1.5)}           # 0.5 h
    qa = write_queue(tmp_path / "a.json", [dict({"id": "SA-H", "status": "PASS"}, **main, history=[h1, h2])])
    qb = write_queue(tmp_path / "peer" / "b.json", [dict({"id": "SA-H", "status": "PASS"}, **main, history=[h2, h1])])
    set_snapshot(qb, NOW)
    rc, res = call(tmp_path, [qa, qb])
    assert rc == 0 and res["used_confirmed_h"] == pytest.approx(3.0, abs=0.01)


def test_offset_and_naive_spellings_of_same_attempt_dedup(tmp_path):
    # P14/P15 (review F8): epoch keys make Z, +02:00 and naive spellings of one instant identical.
    za = {"id": "SA-Z", "status": "PASS", "started_at": "2026-12-20T00:00:00Z", "finished_at": "2026-12-20T02:00:00Z"}
    zb = {"id": "SA-Z", "status": "PASS", "started_at": "2026-12-20T02:00:00+02:00", "finished_at": "2026-12-20T04:00:00+02:00"}
    na = {"id": "SA-N", "status": "PASS", "started_at": "2026-12-20T00:00:00", "finished_at": "2026-12-20T02:00:00"}
    nb = {"id": "SA-N", "status": "PASS", "started_at": "2026-12-20T00:00:00Z", "finished_at": "2026-12-20T02:00:00Z"}
    qa = write_queue(tmp_path / "a.json", [za, na])
    qb = write_queue(tmp_path / "peer" / "b.json", [zb, nb]); set_snapshot(qb, NOW)
    rc, res = call(tmp_path, [qa, qb])
    assert rc == 0 and res["used_confirmed_h"] == pytest.approx(4.0, abs=0.01)   # 2 h + 2 h, each counted once


def test_within_file_duplicate_rows_sum_visibly(tmp_path):
    # DESIGN-DECISION (C1, review F3/P9): dedup is CROSS-file only. The same row twice in ONE file sums
    # (live behaviour), so a corrupt merged ledger inflates used_h visibly instead of being absorbed.
    e = fin("SA-D", 4, 2)
    q = write_queue(tmp_path / "q.json", [e, dict(e)])
    rc, res = call(tmp_path, [q])
    assert rc == 0 and res["used_confirmed_h"] == pytest.approx(4.0, abs=0.01)
    assert res["queues"][q]["entries"] == 1                          # one entry id, charged twice, seen as such


def test_same_second_distinct_attempts_within_file_sum(tmp_path):
    # P13: main T..T+1h plus history T..T+2h in one file are two distinct same-second attempts: 3 h.
    main = {"started_at": "2026-12-20T00:00:00Z", "finished_at": "2026-12-20T01:00:00Z"}
    hist = {"started_at": "2026-12-20T00:00:00Z", "finished_at": "2026-12-20T02:00:00Z"}
    q = write_queue(tmp_path / "q.json", [dict({"id": "SA-S", "status": "PASS"}, **main, history=[hist])])
    rc, res = call(tmp_path, [q])
    assert rc == 0 and res["used_confirmed_h"] == pytest.approx(3.0, abs=0.01)


def test_conflicting_finished_durations_cross_file_max_wins(tmp_path):
    # DESIGN-DECISION (C1 max-wins, review section 2): the same attempt finished at 2 h in one copy and
    # 3 h in another is charged 3 h — never less than any single copy records. Refusing here would break
    # the reviewed RUNNING-vs-finished max-wins contract (P10); refusal paths are C5 and corrections below.
    qa = write_queue(tmp_path / "a.json", [fin("SA-X", 6, 2)]); set_snapshot(qa, NOW)
    qb = write_queue(tmp_path / "peer" / "b.json", [fin("SA-X", 6, 3)]); set_snapshot(qb, NOW)
    for queues in ([qa, qb], [qb, qa]):
        rc, res = call(tmp_path, queues)
        assert rc == 0 and res["used_confirmed_h"] == pytest.approx(3.0, abs=0.01) and res["used_h"] == pytest.approx(3.0, abs=0.01)


@pytest.mark.parametrize("entry,why", [
    ({"id": "SA-NEG", "status": "PASS", "started_at": iso(2), "finished_at": iso(3)}, "finished 1 h before it started"),
    ({"id": "SA-FUT", "status": "RUNNING", "started_at": iso_at(NOW + dt.timedelta(hours=1))}, "RUNNING started 1 h in the future"),
    ({"id": "SA-FF", "status": "PASS", "started_at": iso(2), "finished_at": iso_at(NOW + dt.timedelta(hours=1))}, "finished_at 1 h in the future"),
])
def test_negative_or_future_durations_refuse(tmp_path, entry, why):
    # C5 (+ Neon future-finished): beyond the 60 s tolerance these fail closed via started_without_finish.
    q = write_queue(tmp_path / "q.json", [entry])
    rc, res = call(tmp_path, [q])
    assert rc == 4 and res["status"] == "FAILED" and res["started_without_finish"], why


def test_negative_duration_within_tolerance_clamps(tmp_path):
    e = {"id": "SA-TOL", "status": "PASS", "started_at": iso(2), "finished_at": iso_at(ago(2) - dt.timedelta(seconds=30))}
    q = write_queue(tmp_path / "q.json", [e])
    rc, res = call(tmp_path, [q])
    assert rc == 0 and res["used_confirmed_h"] == pytest.approx(0.0, abs=0.01)


@pytest.mark.parametrize("snap", ["future+1h", "year2100"])
def test_future_snapshot_refuses(tmp_path, snap):
    # C3/P5b: taken > now + 300 s is unreadable — no masking of staleness, no silent COMPLETE.
    ql = write_queue(tmp_path / "l.json", [])
    qp = write_queue(tmp_path / "peer" / "p.json", [{"id": "SA-P", "status": "RUNNING", "started_at": iso(1)}])
    epoch = (NOW + dt.timedelta(hours=1)).timestamp() if snap == "future+1h" else 4102444800
    (tmp_path / "peer" / "snapshot_at.txt").write_text(f"{epoch:.0f}\n")
    rc, res = call(tmp_path, [ql, qp])
    assert rc == 4 and res["status"] == "FAILED" and qp in res["unreadable"]


def test_snapshot_within_future_tolerance_admitted(tmp_path):
    ql = write_queue(tmp_path / "l.json", [])
    qp = write_queue(tmp_path / "peer" / "p.json", [{"id": "SA-P", "status": "RUNNING", "started_at": iso(1)}])
    set_snapshot(qp, NOW + dt.timedelta(seconds=120))
    rc, res = call(tmp_path, [ql, qp])
    assert rc == 0 and res["used_reserved_h"] == pytest.approx(1.0, abs=0.05) and res["stale_charge_h"] == 0.0


def test_stale_charge_once_per_sidecar_and_expires_on_refresh(tmp_path):
    # C4/F5: two peer files citing ONE sidecar charge its age once; distinct sidecars charge separately;
    # refreshing the snapshot expires the charge (confirmed/reserved untouched — the legitimate decrease).
    ql = write_queue(tmp_path / "l.json", [fin("SA-L", 3, 1)])
    p1 = write_queue(tmp_path / "peer" / "p1.json", [])
    p2 = write_queue(tmp_path / "peer" / "p2.json", [])
    p3 = write_queue(tmp_path / "peer3" / "p3.json", [])
    set_snapshot(p1, ago(2)); set_snapshot(p3, ago(2))
    rc, res = call(tmp_path, [ql, p1, p2])
    assert rc == 0 and res["stale_charge_h"] == pytest.approx(2.0, abs=0.05) and res["used_h"] == pytest.approx(3.0, abs=0.05)
    rc, res = call(tmp_path, [ql, p1, p2, p3])
    assert rc == 0 and res["stale_charge_h"] == pytest.approx(4.0, abs=0.05)
    set_snapshot(p1, NOW)                                            # keeper re-sync: charge expires
    rc, res = call(tmp_path, [ql, p1, p2])
    assert rc == 0 and res["stale_charge_h"] == 0.0 and res["used_confirmed_h"] == pytest.approx(1.0, abs=0.01)


def test_open_end_partition_identity_p10(tmp_path):
    # P10: finished 3 h locally, RUNNING-to-snapshot 5 h on the peer, snapshot 1 h stale.
    started = iso(6)
    ql = write_queue(tmp_path / "l.json", [{"id": "SA-10", "status": "PASS", "started_at": started, "finished_at": iso(3)}])
    qp = write_queue(tmp_path / "peer" / "p.json", [{"id": "SA-10", "status": "RUNNING", "started_at": started}])
    set_snapshot(qp, ago(1))
    rc, res = call(tmp_path, [ql, qp])
    assert rc == 0
    assert res["used_confirmed_h"] == pytest.approx(3.0, abs=0.01)
    assert res["used_reserved_h"] == pytest.approx(2.0, abs=0.01)    # 5 - 3: no overlap with stale, no gap
    assert res["stale_charge_h"] == pytest.approx(1.0, abs=0.05)
    assert res["margin_h"] == res["peer_margin_h"] == 0.0
    assert res["used_h"] == pytest.approx(6.0, abs=0.05)
    assert identity(res) == pytest.approx(res["used_h"], abs=0.01)
    assert res["deduped_h"] == pytest.approx(3.0, abs=0.05)          # pre-dedup gate 3+5=8 minus deduped gate 5


def _receipt(**kw):
    r = {"receipt": "budget-correction/1", "at": iso(1), "authorised": "owner, 2026-12-27", "reason": "finished_at typo",
         "entry_id": "SA-1", "attempt_started_at": iso(5), "field": "finished_at",
         "old_value": iso(3), "new_value": iso(4)}
    r.update(kw)
    return r


def test_valid_correction_echoed_but_never_applied(tmp_path):
    # Section 5.4: the guard validates and echoes receipts; it never overlays ledgers, so used_h is unchanged.
    q = write_queue(tmp_path / "q.json", [fin("SA-1", 5, 2)])
    corr = tmp_path / "budget_corrections.jsonl"
    raw = (json.dumps(_receipt()) + "\n").encode()
    corr.write_bytes(raw)
    rc, res = call(tmp_path, [q])
    assert rc == 0 and res["used_confirmed_h"] == pytest.approx(2.0, abs=0.01)
    assert res["corrections"]["count"] == 1 and res["corrections"]["last_at"] == iso(1)
    assert res["corrections"]["sha256"] == hashlib.sha256(raw).hexdigest()
    assert not res.get("bad_corrections")


@pytest.mark.parametrize("bad_line", [
    lambda: json.dumps({k: v for k, v in _receipt().items() if k != "reason"}),
    lambda: json.dumps(_receipt(receipt="budget-correction/9")),
    lambda: json.dumps(_receipt(authorised=" ")),
    lambda: json.dumps(_receipt(old_value=True)),
    lambda: '{"receipt":"budget-correction/1","at":"%s","authorised":"x","reason":"y","entry_id":"SA-1","attempt_started_at":"%s","field":"finished_at","old_value":1e999,"new_value":2}' % (iso(1), iso(5)),
    lambda: json.dumps(_receipt(at="not-a-time")),
])
def test_malformed_correction_refuses(tmp_path, bad_line):
    q = write_queue(tmp_path / "q.json", [fin("SA-1", 5, 2)])
    (tmp_path / "budget_corrections.jsonl").write_text(bad_line() + "\n")
    rc, res = call(tmp_path, [q])
    assert rc == 4 and res["status"] == "FAILED" and res.get("bad_corrections") is True


def test_torn_last_corrections_line_refuses(tmp_path):
    # Crash mid-append: a partial final line is malformed and refuses — never silently dropped (section 5.4).
    q = write_queue(tmp_path / "q.json", [fin("SA-1", 5, 2)])
    good = json.dumps(_receipt())
    (tmp_path / "budget_corrections.jsonl").write_text(good + "\n" + good[:40])   # truncated, no newline
    rc, res = call(tmp_path, [q])
    assert rc == 4 and res["status"] == "FAILED" and res.get("bad_corrections") is True


def test_torn_queue_json_refuses(tmp_path):
    # P12: a truncated peer queue file is unreadable and fails closed, never zero hours.
    ql = write_queue(tmp_path / "l.json", [])
    pp = tmp_path / "peer" / "p.json"; pp.parent.mkdir(parents=True)
    pp.write_text('[{"id": "SA-T", "started_at": "2026-12-26T00:00:00Z", "finis')
    set_snapshot(str(pp), NOW)
    rc, res = call(tmp_path, [ql, str(pp)])
    assert rc == 4 and res["status"] == "FAILED" and str(pp) in res["unreadable"]


def test_bad_argv_emits_failed_verdict_over_stale_pass(tmp_path):
    # C8/F11 (Neon: required): non-numeric ceiling/estimate overwrite any stale verdict with FAILED.
    q = write_queue(tmp_path / "q.json", [fin("SA-1", 3, 1)])
    out = tmp_path / "out.json"; out.write_text('{"status": "COMPLETE"}')
    ceil = tmp_path / "ceiling.json"
    assert g.main([str(out), "abc", "0", "SA", q], ceiling_file=str(ceil)) == 4
    res = json.loads(out.read_text())
    assert res["status"] == "FAILED" and res["reason"] == "invalid_command_arguments"
    assert g.main([str(out), "380", "xyz", "SA", q], ceiling_file=str(ceil)) == 4
    assert json.loads(out.read_text())["status"] == "FAILED"


def test_legacy_output_fields_and_pending_entry(tmp_path):
    # Backward compatibility: every pre-dedup field keeps its meaning; a never-started PENDING entry is 0 h.
    q = write_queue(tmp_path / "q.json", [fin("SA-L", 3, 1), {"id": "SA-PENDING"}])
    rc, res = call(tmp_path, [q])
    assert rc == 0
    for f in ("schema", "status", "generated_at", "ceiling_h", "ceiling_h_on_command", "authorisation",
              "peer_margin_h", "used_h", "stage_estimate_h", "remaining_after_stage_h", "queues",
              "unreadable", "stale_peer_snapshots_charged_h", "started_without_finish", "prefixes"):
        assert f in res, f
    assert res["queues"][q]["entries"] == 2 and res["used_h"] == pytest.approx(1.0, abs=0.01)


def test_confirmed_monotonic_under_random_ledger_operations_seeded(tmp_path):
    # Property test (review section 5.4 claim): under writer-shaped operations — add finished, start,
    # finish, cut+resume, retry migration main->history, verbatim replication to the peer file, history
    # reorder, snapshot refresh — used_confirmed_h equals the test's own model (sum of distinct finished
    # attempts) after EVERY step and never decreases, while reserved/stale may move freely.
    rng = random.Random(20261227)
    cursor = NOW.replace(microsecond=0) - dt.timedelta(hours=36)

    def alloc(dur_h):
        nonlocal cursor
        start = cursor
        end = start + dt.timedelta(hours=dur_h)
        cursor = end + dt.timedelta(minutes=5)
        return start, end

    def dur():
        return rng.choice([0.25, 0.5, 0.75])

    def key(eid, start):
        return (eid, int(round(start.timestamp() * 1_000_000)))

    local, peer, model, running = [], [], {}, []
    counter = [0]

    def new_id():
        counter[0] += 1
        return f"SA-PROP-{counter[0]}"

    lp = tmp_path / "local.json"
    pp = tmp_path / "peer" / "peer.json"; pp.parent.mkdir(parents=True, exist_ok=True)
    prev_confirmed = 0.0
    for step in range(48):
        finished_mains = [e for e in local if e.get("started_at") and e.get("finished_at")]
        hist_entries = [e for e in local + peer if e.get("history")]
        ops = ["add_finished", "replicate", "refresh_snapshot"]
        if len(running) < 2:
            ops.append("start_running")
        if running:
            ops += ["finish_running", "cut_running"]
        if finished_mains:
            ops.append("retry_migrate")
        if hist_entries:
            ops.append("reorder_history")
        if not local:
            ops = ["add_finished", "start_running"]
        op = rng.choice(ops)
        if op == "add_finished":
            eid = new_id() if (not local or rng.random() < 0.7) else rng.choice(local)["id"]
            s, e_ = alloc(dur())
            local.append({"id": eid, "status": "PASS", "started_at": iso_at(s), "finished_at": iso_at(e_)})
            model[key(eid, s)] = (e_ - s).total_seconds() / 3600
        elif op == "start_running":
            eid = new_id(); s, _ = alloc(0.25)
            e = {"id": eid, "status": "RUNNING", "started_at": iso_at(s)}
            local.append(e); running.append((e, s))
        elif op == "finish_running":
            e, s = running.pop(rng.randrange(len(running)))
            _, end = alloc(dur())
            e["finished_at"] = iso_at(end); e["status"] = "PASS"
            model[key(e["id"], s)] = (end - s).total_seconds() / 3600
        elif op == "cut_running":
            e, s = running.pop(rng.randrange(len(running)))
            _, end = alloc(dur())
            e.pop("started_at", None); e.pop("finished_at", None); e["status"] = "PENDING"
            e.setdefault("interruptions", []).append({"started_at": iso_at(s), "at": end.strftime("%Y%m%dT%H%M%SZ")})
            model[key(e["id"], s)] = (end - s).total_seconds() / 3600
            if rng.random() < 0.5:                                   # resume: fresh started_at on the same row
                s2, _ = alloc(0.25)
                e["started_at"] = iso_at(s2); e["status"] = "RUNNING"; running.append((e, s2))
        elif op == "retry_migrate":
            e = rng.choice(finished_mains)
            old = {"started_at": e.pop("started_at"), "finished_at": e.pop("finished_at")}
            e.setdefault("history", []).append(old); e["status"] = "PENDING"
        elif op == "replicate":
            if local:
                # Snapshot semantics: the peer row for this entry is refreshed, never duplicated —
                # a duplicated row inside one file sums by design (see the P9 test) and is not writer-shaped.
                e = rng.choice(local)
                peer[:] = [x for x in peer if x["id"] != e["id"]]
                peer.append(copy.deepcopy(e))
        elif op == "reorder_history":
            rng.shuffle(rng.choice(hist_entries)["history"])
        # refresh_snapshot: no ledger change; the snapshot rewrite below is the refresh
        lp.write_text(json.dumps(local)); pp.write_text(json.dumps(peer))
        set_snapshot(str(pp), cursor)                                # peer snapshot as of the latest allocation
        rc, res = call(tmp_path, [str(lp), str(pp)])
        assert rc == 0 and res["status"] == "COMPLETE", (step, op, res)
        assert res["used_confirmed_h"] == pytest.approx(sum(model.values()), abs=0.002), (step, op)
        assert res["used_confirmed_h"] >= prev_confirmed - 1e-9, (step, op, res["used_confirmed_h"], prev_confirmed)
        assert identity(res) == pytest.approx(res["used_h"], abs=0.01), (step, op)
        prev_confirmed = res["used_confirmed_h"]
    assert len(model) >= 10                                          # the sequence really exercised finished attempts
