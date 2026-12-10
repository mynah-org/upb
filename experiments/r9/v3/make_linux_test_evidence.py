#!/usr/bin/env python3
"""Test evidence of the repository-side tools on a LINUX worker, for the tests that cannot run on the development
machine (they need /proc, the flock command, a systemd user manager: recovery with stubbed tools, control-group
supervision with real escaping processes). Two modes:

  manifest OUT.json            (development machine, clean tree) the git-tracked files of the tested paths with their
                               sha256, the commit and the tree digest the ledger is built from (audit_ledger.tree_digest)
  run MANIFEST.json TREE OUT   (worker, CPU) TREE is a copy of those files. Every file of the manifest must be present
                               with its digest (nothing else decides the tree digest that is written into the evidence);
                               then the pure-Python suites run there. Evidence: same schema as the repository evidence,
                               `where: linux`, COMPLETE only if pytest returned 0 with no failure AND no test of
                               tests/test_queue_safeguards_v3.py was skipped.
"""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

TESTED = ["scripts/queue_worker.py", "experiments/r9", "tests"]
TESTS = ["tests/test_queue_worker_dependencies.py", "tests/test_serial_gate.py", "tests/test_ops_tools.py", "tests/test_xz_table.py", "tests/test_queue_safeguards_v3.py"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def digest_of(files: dict) -> str:
    h = hashlib.sha256()
    for n in sorted(files):
        h.update(n.encode() + b"\0" + files[n].encode() + b"\n")
    return h.hexdigest()


def manifest(out: str) -> int:
    root = Path(__file__).resolve().parents[3]
    git = lambda *a: subprocess.run(["git", *a], cwd=root, capture_output=True, text=True, check=True).stdout.strip()  # noqa: E731
    if git("status", "--porcelain", "--", *TESTED):
        print("uncommitted changes in the tested paths", file=sys.stderr)
        return 3
    names = sorted(set(git("ls-files", "--", *TESTED).split("\n")) - {""})
    files = {n: sha(root / n) for n in names}
    Path(out).write_text(json.dumps({"git_commit": git("rev-parse", "--short", "HEAD"), "tree_digest": digest_of(files), "tested_paths": TESTED, "files": files}, indent=1) + "\n")
    print(json.dumps({"files": len(files), "tree_digest": digest_of(files)}))
    return 0


def run(manifest_path: str, tree: str, out: str) -> int:
    m = json.load(open(manifest_path))
    tree_p = Path(tree)
    wrong = sorted(n for n, d in m["files"].items() if not (tree_p / n).is_file() or sha(tree_p / n) != d)
    r = None
    if not wrong and digest_of(m["files"]) == m["tree_digest"]:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rA", "-p", "no:cacheprovider", *TESTS], cwd=tree, capture_output=True, text=True)
    txt = r.stdout if r else ""
    passed = sorted(set(re.findall(r"^PASSED (\S+)", txt, re.M)))
    failed = sorted(set(re.findall(r"^(?:FAILED|ERROR) (\S+)", txt, re.M)))
    skipped = sorted(set(re.findall(r"^SKIPPED \[\d+\] (\S+?):\d+", txt, re.M)))
    ok = r is not None and r.returncode == 0 and passed and not failed and not any("test_queue_safeguards_v3" in s for s in skipped)
    res = {"schema": "upb-audit-test-evidence/2", "status": "COMPLETE" if ok else "FAILED", "where": "linux", "git_commit": m["git_commit"], "tree_digest": m["tree_digest"],
           "tested_paths": m["tested_paths"], "files_not_matching_the_manifest": wrong, "passed": passed, "failed": failed, "skipped_files": skipped, "pytest_rc": r.returncode if r else None}
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "passed"} | {"passed": len(passed)}))
    return 0 if ok else 4


if __name__ == "__main__":
    raise SystemExit(manifest(sys.argv[2]) if sys.argv[1] == "manifest" else run(*sys.argv[2:5]))
