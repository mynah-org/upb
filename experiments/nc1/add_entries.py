#!/usr/bin/env python3
"""Append queue entries (JSON list file) to a standalone queue file, atomically.

Usage: add_entries.py ENTRIES.json QUEUE.json [--skip-preflight]

Repo version of the worker audit-dir helper, consolidated with the entry
preflight gate (entry_preflight.py): entries are validated against the live
queue and resolvable worker manifests before anything is appended; any
preflight error refuses the enqueue (queue untouched). Falls back to the
plain append only with --skip-preflight (recorded in the output). Backs up
the queue file next to it as QUEUE.json.bak-<UTC timestamp> before replacing
it atomically. Fails closed if any entry id already exists.
"""
import datetime
import json
import os
import shutil
import sys
import tempfile


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    skip = "--skip-preflight" in argv
    argv = [a for a in argv if a != "--skip-preflight"]
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    entries_path, queue_path = argv
    entries = json.load(open(entries_path, encoding="utf-8"))
    queue = json.load(open(queue_path, encoding="utf-8"))
    assert isinstance(entries, list) and isinstance(queue, list), "both files must hold JSON lists"
    have = {e.get("id") for e in queue}
    dup = [e["id"] for e in entries if e.get("id") in have]
    if dup:
        raise SystemExit(f"ids already present, refusing: {dup}")
    if skip:
        print("warning: --skip-preflight given; enqueueing without entry preflight", file=sys.stderr)
    else:
        import importlib.util
        here = os.path.dirname(os.path.abspath(__file__))
        cand = os.path.join(here, "entry_preflight.py")
        if not os.path.exists(cand):  # audit-dir copy: fall back to the deployed tree
            cand = os.path.expanduser("~/upb/experiments/nc1/entry_preflight.py")
        spec = importlib.util.spec_from_file_location("entry_preflight", cand)
        pf = importlib.util.module_from_spec(spec); spec.loader.exec_module(pf)
        report = pf.preflight(entries, queue, home=os.path.expanduser("~"))
        for w in report["warnings"]:
            print(f"preflight warning: {w['id']} [{w['check']}] {w['detail']}", file=sys.stderr)
        if report["errors"]:
            for e in report["errors"]:
                print(f"preflight ERROR: {e['id']} [{e['check']}] {e['detail']}", file=sys.stderr)
            raise SystemExit("entry_preflight: refusing to enqueue entries with errors")
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = f"{queue_path}.bak-{stamp}"
    shutil.copy2(queue_path, backup)
    queue.extend(entries)
    d = os.path.dirname(os.path.abspath(queue_path))
    fd, tmp = tempfile.mkstemp(prefix=".queue-", dir=d)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(queue, f, ensure_ascii=False, indent=2)
            f.write("\n")
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp, queue_path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    print(f"backup: {backup}")
    print(f"added: {[e['id'] for e in entries]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
