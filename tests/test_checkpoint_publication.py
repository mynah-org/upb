"""Section 9 atomicity matrix through the trainer's torch-free save seam."""
import errno
import json
import multiprocessing
import os
import signal
from array import array
from pathlib import Path

import pytest

from upbn import resume_checks as rc
from upbn import checkpoint_publication as publication_module
from upbn.checkpoint_save import save_checkpoint, truncate_log


PAYLOAD = b"checkpoint payload with enough bytes for partial writes"
PREVIOUS = b"previous valid checkpoint"
HASH_PAYLOAD = b"hash payload" * ((1 << 20) // len(b"hash payload") + 1)


def _record(step):
    return {"schema": "test-index/1", "step": step, "full": f"checkpoint_{step:06d}.pt"}


def _serialize(payload, stream):
    payload = bytes(payload)
    for start in range(0, len(payload), 5):
        stream.write(payload[start:start + 5])


def _publish(run, step, payload, **kwargs):
    run = Path(run)
    result, _ = save_checkpoint(
        run / f"checkpoint_{step:06d}.pt",
        step,
        payload,
        _record(step),
        serializer=_serialize,
        **kwargs,
    )
    return result


def _valid_previous(run):
    _publish(run, 10, PREVIOUS, checkpoint_chunk_size=7)
    return run / "checkpoint_000010.pt"


def _assert_resume_refused(run, path):
    step, handle, digest, problems = rc.open_verified_checkpoint(run, path)
    assert problems, f"leftover was accepted as a resume source: {path}"
    assert handle is None and step is None and digest is None


def _assert_p1_p2(run, previous, *, later_is_valid=False, expected_leftovers=()):
    assert previous.read_bytes() == PREVIOUS
    previous_problems = rc.checkpoint_index_problems(run, previous, 10)
    if later_is_valid:
        assert any("beyond resume step 10" in problem and "checkpoint_000020.pt" in problem
                   for problem in previous_problems)
        step, handle, digest, problems = rc.open_verified_checkpoint(run, run / "checkpoint_000020.pt")
        try:
            assert step == 20 and digest == rc.sha256_file(run / "checkpoint_000020.pt") and problems == []
            assert handle.read() == PAYLOAD
        finally:
            handle.close()
    else:
        assert previous_problems == []
        step, handle, digest, problems = rc.open_verified_checkpoint(run, previous)
        try:
            assert step == 10 and digest == rc.sha256_file(previous) and problems == []
            assert handle.read() == PREVIOUS
        finally:
            handle.close()

    leftovers = rc.checkpoint_leftovers(run)
    categories = {name for name, paths in leftovers.items() if paths}
    assert categories == set(expected_leftovers)
    if "temporary" in categories:
        assert any(path.stat().st_size > 0 for path in leftovers["temporary"])
    for paths in leftovers.values():
        for path in paths:
            assert path != previous
            _assert_resume_refused(run, path)


def _assert_p3(run):
    result = _publish(run, 20, PAYLOAD, checkpoint_chunk_size=5, index_chunk_size=5)
    target = run / "checkpoint_000020.pt"
    assert result.sha256 == rc.sha256_file(target)
    step, handle, digest, problems = rc.open_verified_checkpoint(run, target)
    try:
        assert step == 20 and digest == result.sha256 and problems == []
        assert handle.read() == PAYLOAD
    finally:
        handle.close()


def _raise_at(event):
    def hook(observed, **context):
        if observed == event:
            raise RuntimeError(f"injected {event}")
    return hook


def _child_publish(run_name, event, payload=PAYLOAD):
    _publish(
        os.fspath(run_name),
        20,
        payload,
        hooks=lambda observed, **context: os.kill(os.getpid(), signal.SIGKILL) if observed == event else None,
        checkpoint_chunk_size=5,
        index_chunk_size=5,
    )


def _expected_for(event):
    if event in {"during_checkpoint_write", "after_checkpoint_write_before_fsync", "after_checkpoint_fsync_before_hash",
                 "during_checkpoint_hash", "after_checkpoint_hash_before_index_write"}:
        return {"temporary"}
    if event in {"during_index_write", "after_index_write_before_fsync", "after_index_fsync_before_checkpoint_publish"}:
        return {"temporary"}
    if event == "after_checkpoint_publish_before_index_publish":
        return {"temporary", "checkpoint_without_index"}
    return set()


def _run_parent_fault(tmp_path, event, *, payload=PAYLOAD, checkpoint_chunk_size=5, index_chunk_size=5):
    run = tmp_path / "run"
    run.mkdir(parents=True)
    previous = _valid_previous(run)
    with pytest.raises(RuntimeError, match=f"injected {event}"):
        _publish(run, 20, payload, hooks=_raise_at(event),
                 checkpoint_chunk_size=checkpoint_chunk_size, index_chunk_size=index_chunk_size)
    complete = event in {"after_index_publish_before_directory_fsync", "after_directory_fsync_before_telemetry"}
    _assert_p1_p2(run, previous, later_is_valid=complete, expected_leftovers=_expected_for(event))
    if complete:
        with pytest.raises(RuntimeError, match="refusing to reuse existing checkpoint"):
            _publish(run, 20, PAYLOAD, checkpoint_chunk_size=5, index_chunk_size=5)
    else:
        _assert_p3(run)


def _run_kill_fault(tmp_path, event, *, payload=PAYLOAD):
    run = tmp_path / "run"
    run.mkdir(parents=True)
    previous = _valid_previous(run)
    ctx = multiprocessing.get_context("fork")
    child = ctx.Process(target=_child_publish, args=(str(run), event, payload))
    child.start()
    child.join(10)
    assert child.exitcode == -signal.SIGKILL
    complete = event == "after_index_publish_before_directory_fsync"
    _assert_p1_p2(run, previous, later_is_valid=complete, expected_leftovers=_expected_for(event))
    if complete:
        with pytest.raises(RuntimeError, match="refusing to reuse existing checkpoint"):
            _publish(run, 20, PAYLOAD, checkpoint_chunk_size=5, index_chunk_size=5)
    else:
        _assert_p3(run)


def test_F1_before_anything_is_written(tmp_path):
    _run_parent_fault(tmp_path, "before_checkpoint_write")


def test_successful_publication_exposes_the_section_9_boundary_order(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    events = []
    _publish(run, 10, PAYLOAD, hooks=lambda event, **context: events.append(event),
             checkpoint_chunk_size=5, index_chunk_size=5)
    wanted = [
        "before_checkpoint_write", "during_checkpoint_write", "after_checkpoint_write_before_fsync",
        "after_checkpoint_fsync_before_hash", "during_checkpoint_hash", "after_checkpoint_hash_before_index_write",
        "before_index_write", "during_index_write", "after_index_write_before_fsync",
        "after_index_fsync_before_checkpoint_publish", "after_checkpoint_publish_before_index_publish",
        "after_index_publish_before_directory_fsync", "after_directory_fsync_before_telemetry",
    ]
    positions = [events.index(event) for event in wanted]
    assert positions == sorted(positions)


def test_each_save_attempt_has_a_distinct_temporary_pair(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    first = {}

    def capture_first(event, **context):
        if event == "before_checkpoint_write":
            first.update(context)
        if event == "after_checkpoint_write_before_fsync":
            raise RuntimeError("injected first attempt")

    with pytest.raises(RuntimeError, match="injected first attempt"):
        _publish(run, 20, PAYLOAD, hooks=capture_first, checkpoint_chunk_size=5)
    second = {}
    _publish(run, 20, PAYLOAD,
             hooks=lambda event, **context: second.update(context) if event == "before_checkpoint_write" else None,
             checkpoint_chunk_size=5)
    assert first["checkpoint_tmp"] != second["checkpoint_tmp"]
    assert first["index_tmp"] != second["index_tmp"]
    assert any(path.name == first["checkpoint_tmp"].name + ".interrupted" for path in run.iterdir())


def test_retry_fsyncs_quarantine_before_publishing_replacement_bytes(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    orphan = run / "checkpoint_000020.pt"
    orphan.write_bytes(b"first attempt")
    events = []
    real_fsync = rc.os.fsync

    def observe_fsync(fd):
        events.append("quarantine_fsync")
        real_fsync(fd)

    monkeypatch.setattr(rc.os, "fsync", observe_fsync)

    def observe_publish(event, **context):
        if event == "before_checkpoint_write":
            events.append("publish_started")
            assert (run / "checkpoint_000020.pt.interrupted").read_bytes() == b"first attempt"

    _publish(run, 20, b"second attempt", hooks=observe_publish, checkpoint_chunk_size=5)
    assert events.index("quarantine_fsync") < events.index("publish_started")
    assert (run / "checkpoint_000020.pt").read_bytes() == b"second attempt"


def test_short_checkpoint_and_index_writes_are_completed_before_publication(tmp_path, monkeypatch):
    original_open = publication_module.Path.open

    class ShortWriter:
        def __init__(self, raw):
            self.raw = raw
            self.short = True

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            self.raw.close()

        def write(self, data):
            if self.short and len(data) > 1:
                self.short = False
                return self.raw.write(data[:len(data) // 2])
            return self.raw.write(data)

        def __getattr__(self, name):
            return getattr(self.raw, name)

    def short_open(path, mode="r", *args, **kwargs):
        raw = original_open(path, mode, *args, **kwargs)
        if "wb" in mode:
            return ShortWriter(raw)
        return raw

    monkeypatch.setattr(publication_module.Path, "open", short_open)
    run = tmp_path / "run"
    run.mkdir()
    _publish(run, 20, PAYLOAD, checkpoint_chunk_size=5, index_chunk_size=5)
    target = run / "checkpoint_000020.pt"
    assert target.read_bytes() == PAYLOAD
    step, handle, digest, problems = rc.open_verified_checkpoint(run, target)
    try:
        assert step == 20 and digest == rc.sha256_file(target) and problems == []
        assert handle.read() == PAYLOAD
    finally:
        handle.close()
    typed = array("I", [1, 2, 3, 4])
    result, _ = save_checkpoint(
        run / "checkpoint_000021.pt", 21, typed,
        _record(21), serializer=lambda payload, stream: stream.write(memoryview(payload))
    )
    assert result.sha256 == rc.sha256_file(run / "checkpoint_000021.pt")
    assert (run / "checkpoint_000021.pt").read_bytes() == typed.tobytes()


def test_F2_during_checkpoint_write_and_killed_child(tmp_path):
    _run_parent_fault(tmp_path, "during_checkpoint_write")
    _run_kill_fault(tmp_path / "killed", "during_checkpoint_write")


def test_F3_after_checkpoint_write_before_fsync_and_killed_child(tmp_path):
    _run_parent_fault(tmp_path, "after_checkpoint_write_before_fsync")
    _run_kill_fault(tmp_path / "killed", "after_checkpoint_write_before_fsync")


def test_F4_after_checkpoint_fsync_before_hash(tmp_path):
    _run_parent_fault(tmp_path, "after_checkpoint_fsync_before_hash")


def test_F5_during_hash_and_killed_child(tmp_path):
    _run_parent_fault(tmp_path, "during_checkpoint_hash", payload=HASH_PAYLOAD)
    _run_kill_fault(tmp_path / "killed", "during_checkpoint_hash", payload=HASH_PAYLOAD)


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


def test_F10_power_loss_directory_states_are_not_treated_as_a_valid_retry(tmp_path):
    for state in ("neither", "checkpoint_only", "index_only", "both"):
        run = tmp_path / state
        run.mkdir()
        previous = _valid_previous(run)
        target = run / "checkpoint_000020.pt"
        index = run / "checkpoint_000020.json"
        if state == "checkpoint_only":
            target.write_bytes(PAYLOAD)
        elif state == "index_only":
            index.write_text(json.dumps({**_record(20), "full_sha256": rc.sha256_file(run / "checkpoint_000010.pt")}))
        elif state == "both":
            _publish(run, 20, PAYLOAD)
        if state == "both":
            _assert_p1_p2(run, previous, later_is_valid=True)
            with pytest.raises(RuntimeError, match="refusing to reuse existing checkpoint"):
                _publish(run, 20, PAYLOAD)
        else:
            expected = {"checkpoint_without_index"} if state == "checkpoint_only" else {"index_without_checkpoint"} if state == "index_only" else set()
            _assert_p1_p2(run, previous, expected_leftovers=expected)
            _assert_p3(run)


def test_F11_after_publication_before_save_telemetry(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    previous = _valid_previous(run)
    telemetry = run / "checkpoint_save_telemetry.jsonl"
    telemetry.write_text('{"step": 10}\n{"step": 20}\n{"step": 21,\n')
    with pytest.raises(RuntimeError, match="injected after_directory_fsync_before_telemetry"):
        _publish(run, 20, PAYLOAD, hooks=_raise_at("after_directory_fsync_before_telemetry"),
                 checkpoint_chunk_size=5, index_chunk_size=5)
    _assert_p1_p2(run, previous, later_is_valid=True)
    assert truncate_log(telemetry, 20) == 1
    assert telemetry.read_text() == '{"step": 10}\n{"step": 20}\n'
    assert (run / "checkpoint_save_telemetry.jsonl.after_step_000020").read_text() == '{"step": 21,\n'
    previous_only = tmp_path / "previous_only"
    previous_only.mkdir()
    step, handle, digest, problems = rc.open_verified_checkpoint(previous_only, previous)
    try:
        assert step == 10 and handle.read() == PREVIOUS and problems == []
    finally:
        handle.close()
    _publish(run, 21, b"next checkpoint")
    step, handle, digest, problems = rc.open_verified_checkpoint(run, run / "checkpoint_000021.pt")
    try:
        assert step == 21 and handle.read() == b"next checkpoint" and problems == []
    finally:
        handle.close()


def test_F12_recovery_cleanup_is_skipped_until_a_recovery_writer_exists():
    pytest.skip("F12 is pending the recovery writer; scientific publication has no recovery retention to test")


def test_F13_disk_full_after_partial_bytes_at_each_checkpoint_write(tmp_path):
    for i, event in enumerate(("before_checkpoint_write_chunk", "before_index_write_chunk")):
        run = tmp_path / f"run_{i}"
        run.mkdir()
        previous = _valid_previous(run)

        def hook(observed, **context):
            if observed == event and context["bytes_before"] > 0:
                raise OSError(errno.ENOSPC, "injected disk full")

        with pytest.raises(OSError, match="injected disk full") as exc:
            _publish(run, 20, PAYLOAD, hooks=hook, checkpoint_chunk_size=5, index_chunk_size=5)
        assert exc.value.errno == errno.ENOSPC
        _assert_p1_p2(run, previous, expected_leftovers={"temporary"})
        _assert_p3(run)


def test_orphan_index_is_quarantined_and_repeated_trainer_save_succeeds(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    previous = _valid_previous(run)
    orphan = run / "checkpoint_000020.json"
    orphan.write_text(json.dumps({"step": 20, "full_sha256": "0" * 64}), encoding="utf-8")
    _assert_p1_p2(run, previous, expected_leftovers={"index_without_checkpoint"})
    _assert_p3(run)
    assert any(path.name.startswith("checkpoint_000020.json.interrupted") for path in run.iterdir())
