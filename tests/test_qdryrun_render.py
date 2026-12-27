"""Pipeline-hardening regressions (2026-12-26 night defects, PLAN 13.36):

- qdryrun.py crashed on the worker with AttributeError (module_from_spec on
  spec=None for an extensionless worker source) -- dry-run validation of a
  synthetic queue must work, with or without a .py suffix;
- Tamil SCORE brace escaping: a stored single-brace json.dump({...})
  literal must be flagged (worker KeyError/WORKER_EXCEPTION), the doubled
  form must render to a valid shell `python3 -c` results writer;
- panel self-prompt contract: a panel whose prompt is the target recording
  (prompt==target -> 0 admissible rows) must fail closed; the fixed panel
  with an independent prompt donor passes.
Pure stdlib; runnable on the development machine.
"""
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


cmdrender = load(ROOT / "standalone" / "cmdrender.py", "cmdrender")
panel_validate = load(ROOT / "experiments" / "r9" / "next" / "panel_validate.py",
                      "panel_validate")
qdryrun = load(ROOT / "experiments" / "r9" / "qdryrun.py", "qdryrun_under_test")

QDRYRUN = str(ROOT / "experiments" / "r9" / "qdryrun.py")
WORKER = str(ROOT / "standalone" / "queue_worker.py")


def synthetic_queue(tmp_path):
    queue = [
        {"id": "A", "status": "PENDING", "command": "true > {run_dir}/a.log 2>&1"},
        {"id": "B", "status": "PENDING", "depends": ["A"],
         "allow_dependency_status": ["PASS"], "command": "true"},
    ]
    path = tmp_path / "queue.json"
    path.write_text(json.dumps(queue), encoding="utf-8")
    return path


# --- qdryrun -----------------------------------------------------------------

def test_qdryrun_validates_synthetic_queue(tmp_path):
    queue = synthetic_queue(tmp_path)
    before = queue.read_bytes()
    proc = subprocess.run([sys.executable, QDRYRUN, WORKER, str(queue)],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    assert "A" in res["may_start"] and "B" in res["may_start"], res
    assert res["would_start"], res
    assert queue.read_bytes() == before  # read-only on the queue file


def test_qdryrun_extensionless_worker_source(tmp_path):
    # Regression: spec_from_file_location returns None for a suffixless path
    # and module_from_spec(None) raised AttributeError on the worker.
    src = tmp_path / "queue_worker"  # no .py suffix, as deployed copies can be
    shutil.copy(WORKER, src)
    queue = synthetic_queue(tmp_path)
    proc = subprocess.run([sys.executable, QDRYRUN, str(src), str(queue)],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert "AttributeError" not in proc.stderr
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    assert "A" in res["may_start"], res


def test_qdryrun_usage_errors_are_clean(capsys):
    assert qdryrun.main([]) == 2
    assert "usage" in capsys.readouterr().err
    assert qdryrun.main(["/nonexistent/worker.py", "queue.json"]) == 2
    assert "not found" in capsys.readouterr().err


# --- cmdrender: the exact Tamil SCORE failure case ---------------------------

LITERAL = '{"status":"COMPLETE" if r==0 else "FAILED","rc":r}'
SINGLE = ("python3 -c 'import json,sys; r=int(sys.argv[2]); "
          f"json.dump({LITERAL},open(sys.argv[3],\"w\"),indent=1)' "
          "{run_dir}/score.log $rc {run_dir}/results.json")
DOUBLED = ("python3 -c 'import json,sys; r=int(sys.argv[2]); "
           f"json.dump({cmdrender.escape_literal(LITERAL)},"
           "open(sys.argv[3],\"w\"),indent=1)' "
           "{run_dir}/score.log $rc {run_dir}/results.json")


def test_single_brace_literal_is_flagged():
    problems = cmdrender.validate_command(SINGLE)
    assert problems, "single-brace json.dump literal must be flagged"
    assert any("status" in p for p in problems), problems
    with pytest.raises(ValueError):
        cmdrender.render_command(SINGLE, "/tmp/run")


def test_doubled_form_renders_to_valid_shell_python(tmp_path):
    assert cmdrender.validate_command(DOUBLED) == []
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    rendered = cmdrender.render_command(DOUBLED, str(run_dir))
    assert LITERAL in rendered
    assert "{run_dir}" not in rendered
    proc = subprocess.run(["bash", "-c", f"rc=0; {rendered}"],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    result = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    assert result == {"status": "COMPLETE", "rc": 0}, result


def test_escape_literal_round_trip():
    literal = '{"a": "{run_dir}"}'
    stored = cmdrender.escape_literal(literal)
    assert cmdrender.render_command(stored, "/tmp/r") == literal


def test_validate_command_field_classes():
    assert cmdrender.validate_command("{run_dir}/results.json") == []
    assert cmdrender.validate_command("{bogus}/x"), "unknown field must be flagged"
    assert cmdrender.validate_command("{}/x"), "positional field must be flagged"
    assert cmdrender.validate_command("{run_dir/x"), "unbalanced braces must be flagged"


def test_render_command_extra_ctx_and_no_keyerror_leak():
    rendered = cmdrender.render_command("{python} -c pass {run_dir}", "/r",
                                        {"python": "python3"})
    assert rendered == "python3 -c pass /r"
    with pytest.raises(ValueError):  # never a bare KeyError from the worker pass
        cmdrender.render_command("{python} -c pass", "/r")


# --- panel_validate ------------------------------------------------------------

def make_row(tmp_path, filename="f0.wav", audio="a0.wav", prompt="p0.wav", **kw):
    (tmp_path / audio).touch()
    if prompt:
        (tmp_path / prompt).touch()
    row = {"filename": filename, "audio": str(tmp_path / audio),
           "ipa": "ta na", "language": "ta",
           "prompt_audio": str(tmp_path / prompt) if prompt else None}
    row.update(kw)
    return row


def write_panel(tmp_path, rows, name="panel.jsonl"):
    path = tmp_path / name
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def test_self_prompt_panel_fails_closed(tmp_path):
    row = make_row(tmp_path, prompt="a0.wav")  # prompt == target recording
    panel = write_panel(tmp_path, [row])
    violations, _warnings, _n = panel_validate.validate_panel(panel)
    assert any("prompt_is_target_recording" in v for v in violations), violations
    assert panel_validate.main([panel]) == 2


def test_fixed_panel_with_independent_prompt_passes(tmp_path):
    panel = write_panel(tmp_path, [make_row(tmp_path)])
    violations, warnings, n = panel_validate.validate_panel(panel)
    assert violations == [] and warnings == [] and n == 1
    assert panel_validate.main([panel]) == 0


def test_panel_duplicate_filename_and_missing_audio_fail(tmp_path):
    rows = [make_row(tmp_path, filename="dup.wav"),
            make_row(tmp_path, filename="dup.wav", audio="a1.wav", prompt="p1.wav")]
    rows[1]["audio"] = str(tmp_path / "missing.wav")
    violations, _w, _n = panel_validate.validate_panel(write_panel(tmp_path, rows))
    assert any("duplicate filename" in v for v in violations), violations
    assert any("audio not found" in v for v in violations), violations


def test_panel_prompt_sharing_and_source_filename_fail(tmp_path):
    row = make_row(tmp_path, prompt_ipa="ta na", prompt_source_filename="f0.wav")
    violations, _w, _n = panel_validate.validate_panel(write_panel(tmp_path, [row]))
    assert any("prompt_shares_target_text" in v for v in violations), violations
    assert any("prompt_source_filename" in v for v in violations), violations


def test_panel_missing_fields_and_prompt_fail(tmp_path):
    row = make_row(tmp_path)
    del row["language"]
    row["prompt_audio"] = None
    violations, _w, _n = panel_validate.validate_panel(write_panel(tmp_path, [row]))
    assert any("missing required field 'language'" in v for v in violations), violations
    assert any("no_prompt_audio" in v for v in violations), violations


def test_panel_self_prompt_overlap_fails_valid_split_passes(tmp_path):
    bad = make_row(tmp_path, self_prompt=True,
                   split={"prompt_s": 2.0, "target_start_s": 1.0})
    violations, _w, _n = panel_validate.validate_panel(write_panel(tmp_path, [bad]))
    assert any("self_prompt_overlaps_target" in v for v in violations), violations
    good = make_row(tmp_path, audio="a2.wav", prompt="p2.wav", self_prompt=True,
                    split={"prompt_s": 1.0, "target_start_s": 2.0})
    violations2, _w2, _n2 = panel_validate.validate_panel(
        write_panel(tmp_path, [good], name="panel2.jsonl"))
    assert violations2 == [], violations2


def test_gen_dir_stale_results_strict_fails_warn_only_passes(tmp_path):
    panel = write_panel(tmp_path, [make_row(tmp_path)])
    gen_dir = tmp_path / "gen_ta500"
    gen_dir.mkdir()
    (gen_dir / "results.json").write_text('{"status": "FAILED"}\n', encoding="utf-8")
    violations, warnings, _n = panel_validate.validate_panel(panel, gen_dir=str(gen_dir))
    assert any("stale results.json" in v for v in violations), violations
    assert panel_validate.main([panel, "--gen-dir", str(gen_dir)]) == 2
    violations2, warnings2, _n2 = panel_validate.validate_panel(
        panel, gen_dir=str(gen_dir), gen_dir_strict=False)
    assert violations2 == [] and any("stale results.json" in w for w in warnings2)
    assert panel_validate.main(
        [panel, "--gen-dir", str(gen_dir), "--gen-dir-warn-only"]) == 0
