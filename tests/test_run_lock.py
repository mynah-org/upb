"""Pure tests for the trainer's run-directory lock."""
import json
import os

import pytest

from upbn.run_lock import RunDirectoryLock


def test_lock_records_owner_and_releases_for_the_next_run(tmp_path):
    lock = RunDirectoryLock.acquire(tmp_path)
    try:
        record = json.loads((tmp_path / ".acquire3.lock").read_text())
        assert record["pid"] == os.getpid()
        assert isinstance(record["start_time"], float)
        with pytest.raises(RuntimeError, match=r"live; pid=.*start_time="):
            RunDirectoryLock.acquire(tmp_path)
    finally:
        lock.release()
    next_lock = RunDirectoryLock.acquire(tmp_path)
    next_lock.release()


def test_dead_process_metadata_is_reclaimed_without_manual_deletion(tmp_path):
    path = tmp_path / ".acquire3.lock"
    path.write_text(json.dumps({"pid": 999999999, "start_time": 1.0}))
    lock = RunDirectoryLock.acquire(tmp_path)
    try:
        record = json.loads(path.read_text())
        assert record["pid"] == os.getpid()
        assert record["start_time"] != 1.0
    finally:
        lock.release()


def test_lock_path_symlink_is_refused_without_touching_target(tmp_path):
    target = tmp_path / "not-the-lock"
    target.write_text("keep me")
    (tmp_path / ".acquire3.lock").symlink_to(target)
    with pytest.raises(RuntimeError, match="lock path is a symlink"):
        RunDirectoryLock.acquire(tmp_path)
    assert target.read_text() == "keep me"
