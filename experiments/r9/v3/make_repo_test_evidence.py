#!/usr/bin/env python3
"""Test evidence of the repository-side tools for the audit ledger (pure-Python tests: queue worker, serial gate,
qretry, wait_files, split / reuse tables, the ledger gate itself). Runs on the development machine, where no model
code is executed. Refuses to run on a dirty tree for the tested paths: the evidence names one commit.
usage: make_repo_test_evidence.py OUT.json"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TESTS = ["tests/test_queue_worker_dependencies.py", "tests/test_serial_gate.py", "tests/test_ops_tools.py", "tests/test_reuse_table.py", "tests/test_audit_ledger.py", "tests/test_xz_table.py", "tests/test_queue_safeguards_v3.py"]
TESTED = ["scripts/queue_worker.py", "experiments/r9", "tests"]


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def main() -> int:
    dirty = git("status", "--porcelain", "--", *TESTED)
    if dirty:
        print("uncommitted changes in the tested paths:\n" + dirty, file=sys.stderr)
        return 3
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rA", "-p", "no:cacheprovider", *TESTS], cwd=ROOT, capture_output=True, text=True)
    passed = sorted(set(re.findall(r"^PASSED (\S+)", r.stdout, re.M)))
    failed = sorted(set(re.findall(r"^(?:FAILED|ERROR) (\S+)", r.stdout, re.M)))
    ok = r.returncode == 0 and passed and not failed
    import importlib.util
    spec = importlib.util.spec_from_file_location("audit_ledger", Path(__file__).resolve().parent / "audit_ledger.py")
    al = importlib.util.module_from_spec(spec); spec.loader.exec_module(al)
    res = {"schema": "upb-audit-test-evidence/2", "status": "COMPLETE" if ok else "FAILED", "where": "repo", "git_commit": git("rev-parse", "--short", "HEAD"),
           "tree_digest": al.tree_digest(str(ROOT), TESTED), "tested_paths": TESTED,
           "passed": passed, "failed": failed, "pytest_rc": r.returncode}
    Path(sys.argv[1]).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "passed"} | {"passed": len(passed)}))
    return 0 if ok else 4


if __name__ == "__main__":
    raise SystemExit(main())
