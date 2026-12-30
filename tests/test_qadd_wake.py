"""qadd keeper-wake regression tests (2026-12-30 expiry-stall fix).

The wake must spawn the lane keeper exactly when the standalone layout
matches, never raise (the append is already committed), and stay silent
for foreign layouts / when disabled. Popen is monkeypatched: no real
keeper is ever started by these tests.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "qadd", ROOT / "tools" / "r9" / "qadd.py", submodule_search_locations=[])
qadd = importlib.util.module_from_spec(spec)
sys.modules["qadd"] = qadd
spec.loader.exec_module(qadd)


class _FakeProc:
    pid = 424242


def _layout(tmp_path, with_runtime=True, with_cron=True):
    q = tmp_path / "queues" / "standalone.json"
    q.parent.mkdir(parents=True, exist_ok=True)
    q.write_text("[]\n")
    if with_runtime:
        (tmp_path / "worker" / "standalone").mkdir(parents=True, exist_ok=True)
    return q


def test_wake_spawns_keeper_for_standalone_layout(tmp_path, monkeypatch):
    q = _layout(tmp_path)
    calls = []

    def fake_popen(argv, **kw):
        calls.append((argv, kw))
        return _FakeProc()

    monkeypatch.setattr(qadd.subprocess, "Popen", fake_popen)
    status = qadd.wake_keeper(str(q), env={})
    assert status.startswith("keeper wake spawned pid=424242")
    assert len(calls) == 1
    argv, kw = calls[0]
    assert argv[0] == "/bin/bash" and argv[1].endswith("standalone/keeper_cron.sh")
    assert argv[2] == "standalone"
    assert kw["start_new_session"] is True


def test_wake_skips_foreign_layout_and_disabled(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("Popen must not be called")

    monkeypatch.setattr(qadd.subprocess, "Popen", boom)
    q = _layout(tmp_path, with_runtime=False)
    assert qadd.wake_keeper(str(q), env={}).startswith("skipped")
    q2 = _layout(tmp_path)
    assert qadd.wake_keeper(str(q2), env={"UPB_QADD_NO_WAKE": "1"}).startswith("skipped")
    assert qadd.wake_keeper(str(tmp_path / "elsewhere.json"), env={}).startswith("skipped")


def test_wake_failure_never_raises(tmp_path, monkeypatch):
    q = _layout(tmp_path)

    def boom(*a, **k):
        raise OSError("no such file")

    monkeypatch.setattr(qadd.subprocess, "Popen", boom)
    status = qadd.wake_keeper(str(q), env={})
    assert status.startswith("FAILED to spawn keeper")
