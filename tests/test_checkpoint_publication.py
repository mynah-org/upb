"""Section 9 atomicity matrix against the torch-free checkpoint publisher."""
import errno
import json
import multiprocessing
import os
import signal
from pathlib import Path

import pytest

from upbn.checkpoint_publication import publish_checkpoint
from upbn import resume_checks as rc


PAYLOAD = b"checkpoint payload with enough bytes for partial writes"
PREVIOUS = b"previous valid checkpoint"


def _record(step):
    return {"schema": "test-index/1", "step": step, "full": f"checkpoint_{step:06d}.pt"}


def _publish(run, step, payload, **kwargs):
    run = Path(run)
    return publish_checkpoint(run / f"checkpoint_{step:06d}.pt", payload, _record(step), **kwargs)


def _valid_previous(run):
    _publish(run, 10, PREVIOUS, checkpoint_chunk_size=7)
    return run / "checkpoint_000010.pt"


def _assert_p1_p2(run, previous, *, later_is_valid=False):
    assert previous.read_bytes() == PREVIOUS
    previous_problems = rc.checkpoint_index_problems(run, previous, 10)
    if later_is_valid:
        assert any("beyond resume step 10" in problem for problem in previous_problems)
    else:
        assert previous_problems == []
    # An interrupted publication may leave only an exact .pt without its
    # index.  The resume source check refuses it; the directory check above
    # proves it does not block the earlier valid source.
    for path in run.glob("checkpoint_000020.pt"):
        problems = rc.checkpoint_index_problems(run, path, 20)
        if path.with_suffix(".json").exists():
            assert problems == []
        else:
            assert problems
    leftovers = rc.checkpoint_leftovers(run)
    assert all(path != previous for values in leftovers.values() for path in values)


def _assert_p3(run):
    result = _publish(run, 20, PAYLOAD, checkpoint_chunk_size=5, index_chunk_size=5)
    target = run / "checkpoint_000020.pt"
    assert result.sha256 == rc.sha256_file(target)
    assert rc.checkpoint_index_problems(run, target, 20) == []


def _raise_at(event):
    def hook(observed, **context):
        if observed == event:
            raise RuntimeError(f"injected {event}")
    return hook


def _child_publish(run_name, event):
    run = os.fspath(run_name)

    def hook(observed, **context):
        if observed == event:
            os.kill(os.getpid(), signal.SIGKILL)

    _publish(run, 20, PAYLOAD, hooks=hook, checkpoint_chunk_size=5, index_chunk_size=5)


def _run_parent_fault(tmp_path, event, *, checkpoint_chunk_size=5, index_chunk_size=5):
    run = tmp_path / "run"
    run.mkdir(parents=True)
    previous = _valid_previous(run)
    with pytest.raises((RuntimeError, OSError)):
        _publish(run, 20, PAYLOAD, hooks=_raise_at(event),
                 checkpoint_chunk_size=checkpoint_chunk_size, index_chunk_size=index_chunk_size)
    _assert_p1_p2(run, previous, later_is_valid=event in {
        "after_index_publish_before_directory_fsync", "after_directory_fsync_before_telemetry"})
    _assert_p3(run)


def _run_kill_fault(tmp_path, event):
    run = tmp_path / "run"
    run.mkdir(parents=True)
    previous = _valid_previous(run)
    ctx = multiprocessing.get_context("fork")
    child = ctx.Process(target=_child_publish, args=(str(run), event))
    child.start()
    child.join(10)
    assert child.exitcode == -signal.SIGKILL
    _assert_p1_p2(run, previous, later_is_valid=event == "after_index_publish_before_directory_fsync")
    _assert_p3(run)


def test_F1_before_anything_is_written(tmp_path):
    _run_parent_fault(tmp_path, "before_checkpoint_write")


def test_successful_publication_exposes_the_section_9_boundary_order(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    events = []

    def observe(event, **context):
        events.append(event)

    _publish(run, 10, PAYLOAD, hooks=observe, checkpoint_chunk_size=5, index_chunk_size=5)
    wanted = [
        "before_checkpoint_write", "during_checkpoint_write", "after_checkpoint_write_before_fsync",
        "after_checkpoint_fsync_before_hash", "during_checkpoint_hash", "after_checkpoint_hash_before_index_write",
        "before_index_write", "during_index_write", "after_index_write_before_fsync",
        "after_index_fsync_before_checkpoint_publish", "after_checkpoint_publish_before_index_publish",
        "after_index_publish_before_directory_fsync", "after_directory_fsync_before_telemetry",
    ]
    positions = [events.index(event) for event in wanted]
    assert positions == sorted(positions)


def test_F2_during_checkpoint_write_and_killed_child(tmp_path):
    _run_parent_fault(tmp_path, "during_checkpoint_write")
    _run_kill_fault(tmp_path / "killed", "during_checkpoint_write")


def test_F3_after_checkpoint_write_before_fsync_and_killed_child(tmp_path):
    _run_parent_fault(tmp_path, "after_checkpoint_write_before_fsync")
    _run_kill_fault(tmp_path / "killed", "after_checkpoint_write_before_fsync")


def test_F4_after_checkpoint_fsync_before_hash(tmp_path):
    _run_parent_fault(tmp_path, "after_checkpoint_fsync_before_hash")


def test_F5_during_hash_and_killed_child(tmp_path):
    _run_parent_fault(tmp_path, "during_checkpoint_hash")
    _run_kill_fault(tmp_path / "killed", "during_checkpoint_hash")


def test_F6_after_hash_before_index_write(tmp_path):
    _run_parent_fault(tmp_path, "after_checkpoint_hash_before_index_write")


def test_F7_during_and_after_index_write_before_fsync_and_killed_child(tmp_path):
    for i, event in enumerate(("during_index_write", "after_index_write_before_fsync")):
        _run_parent_fault(tmp_path / f"parent_{i}", event)
        _run_kill_fault(tmp_path / f"killed_{i}", event)


def test_F8_after_both_temporaries_are_durable_before_checkpoint_publish_and_killed_child(tmp_path):
    _run_parent_fault(tmp_path, "after_index_fsync_before_checkpoint_publish")
    _run_kill_fault(tmp_path / "killed", "after_index_fsync_before_checkpoint_publish")


def test_F9_between_checkpoint_and_index_publications_and_killed_child(tmp_path):
    _run_parent_fault(tmp_path, "after_checkpoint_publish_before_index_publish")
    _run_kill_fault(tmp_path / "killed", "after_checkpoint_publish_before_index_publish")


def test_F10_after_both_publications_before_directory_fsync_and_killed_child(tmp_path):
    _run_parent_fault(tmp_path, "after_index_publish_before_directory_fsync")
    _run_kill_fault(tmp_path / "killed", "after_index_publish_before_directory_fsync")


def test_F11_after_publication_before_save_telemetry(tmp_path):
    _run_parent_fault(tmp_path, "after_directory_fsync_before_telemetry")


def test_F12_recovery_cleanup_is_skipped_until_a_recovery_writer_exists():
    pytest.skip("F12 is pending the recovery writer; scientific publication has no recovery retention to test")


def test_F13_disk_full_at_each_checkpoint_write(tmp_path):
    for i, event in enumerate(("before_checkpoint_write_chunk", "before_index_write_chunk")):
        run = tmp_path / f"run_{i}"
        run.mkdir()
        previous = _valid_previous(run)
        def hook(observed, **context):
            if observed == event:
                raise OSError(errno.ENOSPC, "injected disk full")
        with pytest.raises(OSError) as exc:
            _publish(run, 20, PAYLOAD, hooks=hook, checkpoint_chunk_size=5, index_chunk_size=5)
        assert exc.value.errno == errno.ENOSPC
        _assert_p1_p2(run, previous)
        _assert_p3(run)


def test_index_without_checkpoint_is_recognised_and_does_not_block_previous_resume(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    previous = _valid_previous(run)
    orphan = run / "checkpoint_000020.json"
    orphan.write_text(json.dumps({"step": 20, "full_sha256": "0" * 64}), encoding="utf-8")
    _assert_p1_p2(run, previous)
    assert orphan in rc.checkpoint_leftovers(run)["index_without_checkpoint"]
