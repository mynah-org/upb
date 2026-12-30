"""qwatch lifecycle regressions (pure; synthetic queue files, no worker, no waiting).

Pins the permanent contract: bounded watches exit when every watched ID is
terminal, --follow never exits on terminal states, missing IDs and unreadable
queues fail loudly after bounded retries instead of hanging a monitor forever,
HELD is not terminal, and prefix watches pick up newly queued matches.
"""
import importlib.util
import json
import pathlib

spec = importlib.util.spec_from_file_location(
    "qwatch", pathlib.Path(__file__).resolve().parents[1] / "tools" / "r9" / "qwatch.py")
qw = importlib.util.module_from_spec(spec); spec.loader.exec_module(qw)


class Harness:
    def __init__(self, tmp_path, entries, attention=None):
        self.q = tmp_path / "q.json"
        self.att = tmp_path / "KEEPER_ATTENTION"
        if attention is not None:
            self.att.write_text(attention)
        self.write(entries)
        self.lines = []
        self.sleeps = 0
        self.on_sleep = None  # callable(harness, n) run at each fake sleep

    def write(self, entries):
        self.q.write_text(json.dumps(entries))

    def emit(self, line, flush=False):
        self.lines.append(line)

    def sleep(self, _seconds):
        self.sleeps += 1
        if self.on_sleep:
            self.on_sleep(self, self.sleeps)

    def run_qwatch(self, **kw):
        kw.setdefault("poll_interval", 0)
        return qw.run(queue_path=str(self.q), attention_path=str(self.att),
                      emit=self.emit, sleep=self.sleep, **kw)


def test_snapshot_filters(tmp_path):
    h = Harness(tmp_path, [{"id": "A", "status": "RUNNING"}, {"id": "B", "status": "PASS"},
                           {"id": "SA-N30-X", "status": "PENDING"}])
    snap, err = qw.snapshot(str(h.q), ("A", "C"))
    assert err is None and snap == {"A": "RUNNING"}
    snap, _ = qw.snapshot(str(h.q), (), prefix="SA-")
    assert snap == {"SA-N30-X": "PENDING"}
    snap, _ = qw.snapshot(str(h.q))  # watch-everything: non-terminal only
    assert snap == {"A": "RUNNING", "SA-N30-X": "PENDING"}


def test_snapshot_unreadable_is_distinct(tmp_path):
    q = tmp_path / "q.json"; q.write_text("{broken")
    snap, err = qw.snapshot(str(q), ("A",))
    assert snap is None and err


def test_bounded_watch_exits_zero_when_all_terminal(tmp_path):
    h = Harness(tmp_path, [{"id": "A", "status": "RUNNING"}, {"id": "B", "status": "RUNNING"}])

    def flip(hh, n):
        if n == 1:
            hh.write([{"id": "A", "status": "PASS"}, {"id": "B", "status": "FAILED"}])
    h.on_sleep = flip
    code = h.run_qwatch(ids=("A", "B"))
    assert code == 0
    assert "A PASS" in h.lines and "B FAILED" in h.lines
    assert any(l.startswith("ALL_TERMINAL") for l in h.lines)
    assert h.lines[-1].startswith("WATCH_EXIT reason=all_terminal")


def test_bounded_watch_already_terminal_exits_without_sleeping(tmp_path):
    h = Harness(tmp_path, [{"id": "A", "status": "PASS"}])
    assert h.run_qwatch(ids=("A",)) == 0
    assert h.sleeps == 0


def test_missing_id_beyond_grace_exits_3_not_hang(tmp_path):
    h = Harness(tmp_path, [{"id": "B", "status": "PASS"}])
    code = h.run_qwatch(ids=("A",), missing_grace=2)
    assert code == 3
    assert "MISSING A" in h.lines
    assert "watched_id_missing_beyond_grace:A" in h.lines[-1]


def test_unreadable_queue_retries_bounded_then_exits_4(tmp_path):
    h = Harness(tmp_path, [])
    h.q.write_text("{broken")
    code = h.run_qwatch(ids=("A",), max_unreadable=3, missing_grace=99)
    assert code == 4
    assert [l for l in h.lines if l.startswith("QUEUE_UNREADABLE")] == ["QUEUE_UNREADABLE JSONDecodeError"]
    assert "queue_unreadable_bounded_retries_exhausted" in h.lines[-1]


def test_follow_mode_never_exits_on_terminal(tmp_path):
    h = Harness(tmp_path, [{"id": "A", "status": "PASS"}])
    code = h.run_qwatch(ids=("A",), follow=True, max_polls=3)
    assert code == 5  # stopped only by the explicit hard poll bound
    assert not any(l.startswith("ALL_TERMINAL") for l in h.lines)


def test_held_is_not_terminal(tmp_path):
    h = Harness(tmp_path, [{"id": "A", "status": "HELD"}])
    code = h.run_qwatch(ids=("A",), max_polls=2)
    assert code == 5


def test_prefix_watch_joins_new_matches_and_exits(tmp_path):
    h = Harness(tmp_path, [{"id": "SA-1", "status": "RUNNING"}, {"id": "ZZ", "status": "RUNNING"}])

    def grow(hh, n):
        if n == 1:
            hh.write([{"id": "SA-1", "status": "PASS"}, {"id": "SA-2", "status": "RUNNING"},
                      {"id": "ZZ", "status": "RUNNING"}])
        elif n == 2:
            hh.write([{"id": "SA-1", "status": "PASS"}, {"id": "SA-2", "status": "PASS"},
                      {"id": "ZZ", "status": "RUNNING"}])
    h.on_sleep = grow
    code = h.run_qwatch(prefix="SA-")
    assert code == 0
    assert "SA-2 RUNNING" in h.lines and "SA-2 PASS" in h.lines
    assert not any(l.startswith("ZZ") for l in h.lines)


def test_prefix_matching_nothing_beyond_grace_exits_3(tmp_path):
    h = Harness(tmp_path, [{"id": "ZZ", "status": "RUNNING"}])
    code = h.run_qwatch(prefix="SA-", missing_grace=2)
    assert code == 3
    assert "prefix_matched_nothing_beyond_grace:SA-" in h.lines[-1]


def test_watch_everything_exits_when_queue_has_no_nonterminal(tmp_path):
    h = Harness(tmp_path, [{"id": "A", "status": "PASS"}, {"id": "B", "status": "FAILED"}])
    assert h.run_qwatch() == 0
    assert any(l.startswith("ALL_TERMINAL ids=(queue)") for l in h.lines)


def test_keeper_attention_announced_and_cleared(tmp_path):
    h = Harness(tmp_path, [{"id": "A", "status": "RUNNING"}], attention="queue unreadable under lock")

    def clear(hh, n):
        if n == 1:
            hh.att.unlink()
    h.on_sleep = clear
    code = h.run_qwatch(ids=("A",), follow=True, max_polls=3)
    assert code == 5
    assert any(l.startswith("KEEPER_ATTENTION queue unreadable") for l in h.lines)
    assert "KEEPER_ATTENTION_CLEARED" in h.lines
