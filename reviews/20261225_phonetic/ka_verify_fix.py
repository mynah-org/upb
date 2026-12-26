"""Fix VERIFY-only entry commands: worker applies str.format to the
command (run_dir substitution), so literal braces in the embedded
python snippet must be doubled, as in every KAEG entry command. The
first VERIFY attempt used single braces -> WORKER_EXCEPTION with an
empty run dir (2026-12-26T00:52Z). Rewrites command in both VERIFY
entries under the queue flock, appends command_history.

usage: ka_verify_fix.py QUEUE_JSON
"""
import fcntl
import json
import os
import sys
import time

PATH = os.path.realpath(sys.argv[1])
CMD = ("/bin/true > {run_dir}/gen.log 2>&1; rc=$?; "
       "python3 -c 'import json,sys; r=int(sys.argv[2]); "
       "json.dump({{\"status\":\"COMPLETE\" if r==0 else \"FAILED\","
       "\"rc\":r,\"log\":sys.argv[1],\"kind\":\"verify-only-recovery\"}},"
       "open(sys.argv[3],\"w\"),indent=1)' "
       "{run_dir}/gen.log $rc {run_dir}/results.json; exit $rc")
IDS = ("SA-E1-DGX-KAEJ1-VERIFY1", "SA-E1-DGX-KAEJ1FS0-VERIFY1")
stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())

with open(PATH + ".lock", "a+") as lock:
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
    q = json.load(open(PATH))
    done = []
    for e in q:
        if isinstance(e, dict) and e.get("id") in IDS:
            e.setdefault("command_history", []).append({
                "at": stamp,
                "change": "python snippet braces doubled for worker str.format",
                "reason": "WORKER_EXCEPTION empty run dir on first attempt (single braces)"})
            e["command"] = CMD
            done.append(e["id"])
    tmp = PATH + ".vfix.tmp"
    with open(tmp, "w") as f:
        json.dump(q, f, ensure_ascii=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, PATH)
print("fixed", done)
