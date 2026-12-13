"""Pure source-contract tests for acquire3's crash and checkpoint ordering."""
from pathlib import Path


SOURCE = (Path(__file__).resolve().parents[1] / "upbn" / "acquire3.py").read_text(encoding="utf-8")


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
    assert SOURCE.index("checkpoint_sha256 = T.sha256(tmp)") < SOURCE.rindex("os.replace(tmp, path)")
    assert "checkpoint_sha256 = T.sha256(path)" not in SOURCE


def test_resume_truncates_checkpoint_save_telemetry_and_logs_training_before_save():
    assert '"train_telemetry.jsonl", "progress.jsonl",\n                                                                      "checkpoint_save_telemetry.jsonl"' in SOURCE
    train_log = SOURCE.index('(a.out / "train_telemetry.jsonl").open("a")')
    save_step = SOURCE.index("if step in save_steps:", train_log)
    assert train_log < save_step
    assert SOURCE.index('f.flush(); os.fsync(f.fileno())', train_log) < save_step
    truncate = SOURCE.index("def truncate_log")
    save_def = SOURCE.index("def save(step_now")
    assert "sync_dir(path.parent)" in SOURCE[truncate:save_def]


def test_results_keep_the_actual_last_checkpoint_path():
    assert "last_checkpoint_path = resumed_from[\"path\"]" in SOURCE
    assert "nonlocal last_checkpoint_sha256, last_checkpoint_path" in SOURCE
    assert '"last_checkpoint": last_checkpoint_path' in SOURCE
    assert "def save(step_now: int) -> dict" in SOURCE


def test_checkpoint_serialization_does_not_change_main_tensor_devices_or_mapping_types():
    assert "def host_copy" not in SOURCE
    assert "payload = host_copy(payload)" not in SOURCE


def test_fresh_runs_refuse_nonempty_output_before_configuration_write():
    guard = SOURCE.index("if not a.resume and a.out.exists() and any(a.out.iterdir())")
    config_write = SOURCE.index('write_json(a.out / "config.json", config)')
    assert guard < config_write
    assert "a.resume and a.out.exists() and any(a.out.iterdir()) and a.out.resolve() != a.resume.resolve().parent.resolve()" in SOURCE
