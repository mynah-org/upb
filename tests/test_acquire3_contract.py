"""Pure source-contract tests for acquire3's crash and checkpoint ordering."""
from pathlib import Path


SOURCE = (Path(__file__).resolve().parents[1] / "upbn" / "acquire3.py").read_text(encoding="utf-8")
PUBLICATION_SOURCE = (Path(__file__).resolve().parents[1] / "upbn" / "checkpoint_publication.py").read_text(encoding="utf-8")
SAVE_SOURCE = (Path(__file__).resolve().parents[1] / "upbn" / "checkpoint_save.py").read_text(encoding="utf-8")


def test_resume_index_and_state_checks_are_ordered_around_model_load():
    index_step = SOURCE.index("RC.open_verified_checkpoint(a.out, src)")
    torch_load = SOURCE.index("torch.load(resume_file if a.resume else src")
    make_model = SOURCE.index("model, mimi = T.make_model")
    state_check = SOURCE.index("RC.checkpoint_state_problems")
    assert index_step < torch_load
    assert make_model < state_check
    assert "if a.resume and (type(ck.get(\"step\")) is not int or ck[\"step\"] != resume_step)" in SOURCE
    assert "resume_file.close()" in SOURCE


def test_save_hashes_the_temporary_checkpoint_before_publishing_it():
    assert PUBLICATION_SOURCE.index("digest = _hash_file(checkpoint_tmp") < PUBLICATION_SOURCE.index("os.replace(checkpoint_tmp, final)")
    assert PUBLICATION_SOURCE.index("os.replace(checkpoint_tmp, final)") < PUBLICATION_SOURCE.index("os.replace(index_tmp, index)")
    assert PUBLICATION_SOURCE.index("os.replace(index_tmp, index)") < PUBLICATION_SOURCE.index("_fsync_directory(final.parent)")


def test_resume_truncates_checkpoint_save_telemetry_and_logs_training_before_save():
    assert '"train_telemetry.jsonl", "progress.jsonl",\n                                                                      "checkpoint_save_telemetry.jsonl"' in SOURCE
    train_log = SOURCE.index('(a.out / "train_telemetry.jsonl").open("a")')
    save_step = SOURCE.index("if step in save_steps:", train_log)
    assert train_log < save_step
    assert SOURCE.index('f.flush(); os.fsync(f.fileno())', train_log) < save_step
    truncate = SAVE_SOURCE.index("def truncate_log")
    assert "os.fsync(fd)" in SAVE_SOURCE[truncate:]


def test_results_keep_the_actual_last_checkpoint_path():
    assert "last_checkpoint_path = resumed_from[\"path\"]" in SOURCE
    assert "nonlocal last_checkpoint_sha256, last_checkpoint_path" in SOURCE
    assert '"last_checkpoint": last_checkpoint_path' in SOURCE
    assert "def save(step_now: int) -> dict" in SOURCE


def test_checkpoint_serialization_uses_one_host_snapshot_and_records_nonbinary_identity():
    assert "def host_snapshot" in SOURCE
    assert "serialized_payload = host_snapshot(payload)" in SOURCE
    assert ".cpu().clone()" not in SOURCE
    assert '"binary_identity_required": False' in SOURCE
    assert '"numerical_identity_required": True' in SOURCE


def test_fresh_runs_refuse_nonempty_output_before_configuration_write():
    guard = SOURCE.index("if not a.resume and output_directory_has_artifacts(a.out)")
    assert SOURCE.index("RunDirectoryLock.acquire(a.out)") < guard
    config_write = SOURCE.index('write_json(a.out / "config.json", config)')
    assert guard < config_write
    assert "resume_directory_problem(a.out, a.resume)" in SOURCE


def test_recovery_helpers_are_included_in_checkpoint_provenance():
    assert '"checkpoint_save.py", "run_lock.py"' in SOURCE
