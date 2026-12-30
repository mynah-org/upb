"""qadd must refuse entries whose stored command would die in the worker's
single .format pass (single-brace literal snippet -> KeyError WORKER_EXCEPTION),
and accept the correctly doubled form. Anchored to the 2026-12-30 SA-N29
readout dispatch failures (reviews/20261230_morning/DISPATCH_ROOTCAUSE.md)."""
import json
import pathlib
import subprocess
import sys

QADD = pathlib.Path(__file__).resolve().parents[1] / "tools" / "r9" / "qadd.py"

FAIL_CMD = ("x.sh script.py {run_dir}/out.json > {run_dir}/log 2>&1; rc=$?; "
            "python3 -c 'import json,sys; r=int(sys.argv[1]); "
            "json.dump({\"status\":\"COMPLETE\" if r==0 else \"FAILED\",\"rc\":r},open(sys.argv[2],\"w\"),indent=1)' "
            "$rc {run_dir}/results.json; exit $rc")
OK_CMD = FAIL_CMD.replace('json.dump({"status"', 'json.dump({{"status"').replace('"rc":r}', '"rc":r}}')


def run_qadd(tmp_path, entries):
    q = tmp_path / "q.json"
    q.write_text("[]\n")
    p = subprocess.run([sys.executable, str(QADD), str(q)], input=json.dumps(entries),
                       capture_output=True, text=True)
    return p, json.loads(q.read_text())


def entry(cmd, eid="T1"):
    return {"id": eid, "command": cmd, "status": "PENDING",
            "result_file": "{run_dir}/results.json", "pass_statuses": ["COMPLETE"]}


def test_single_brace_literal_is_refused(tmp_path):
    p, q = run_qadd(tmp_path, [entry(FAIL_CMD)])
    assert p.returncode != 0
    assert '"status"' in (p.stderr + p.stdout)
    assert q == []


def test_doubled_brace_literal_is_accepted(tmp_path):
    p, q = run_qadd(tmp_path, [entry(OK_CMD)])
    assert p.returncode == 0, p.stderr + p.stdout
    assert [e["id"] for e in q] == ["T1"]


def test_batch_refusal_is_atomic(tmp_path):
    p, q = run_qadd(tmp_path, [entry(OK_CMD, "GOOD"), entry(FAIL_CMD, "BAD")])
    assert p.returncode != 0
    assert q == []


def test_env_and_expect_fields_are_validated_recursively(tmp_path):
    e = entry(OK_CMD, "E1")
    e["env"] = {"X": "{bogus}"}
    p, q = run_qadd(tmp_path, [e])
    assert p.returncode != 0 and q == []
    e2 = entry(OK_CMD, "E2")
    e2["expect"] = {"stages": [{"glob": "{run_dir}/wav/*.wav", "count": 2}, {"name": "{unknown}"}]}
    p, q = run_qadd(tmp_path, [e2])
    assert p.returncode != 0 and q == []


def test_bad_format_spec_is_refused(tmp_path):
    p, q = run_qadd(tmp_path, [entry("python3 x.py {run_dir:d}", "S1")])
    assert p.returncode != 0 and q == []


def test_non_string_env_is_refused(tmp_path):
    e = entry(OK_CMD, "E3")
    e["env"] = {"X": 3}
    p, q = run_qadd(tmp_path, [e])
    assert p.returncode != 0 and q == []
