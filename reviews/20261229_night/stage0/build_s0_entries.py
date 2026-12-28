#!/usr/bin/env python3
"""Build S0 parity entries from the proven FREECAP-PT template entry.

Reads the standalone queue on dgx1, clones SA-E1-DGX-FREECAP-PT twice with
only out/tf-out paths changed (E1 additionally gains --attn --attn-out attn),
prints the exact command diffs, writes entries_s0.json. No queue mutation.
usage (on worker): build_s0_entries.py QUEUE.json OUT.json
"""
import copy
import json
import sys

QUEUE, OUT = sys.argv[1], sys.argv[2]
q = json.load(open(QUEUE))
tpl = next(e for e in q if e["id"] == "SA-E1-DGX-FREECAP-PT")
DROP = ("status", "started_at", "finished_at", "run_id", "result_sha256", "returncode",
        "raw_status", "taxonomy", "artifact_state", "verified", "verify_report",
        "worker_host", "blocked_origin", "blocked_at", "blocked_kind", "blocked_by",
        "blocked_reason", "block_history", "depends", "expect", "gpu_h")
BASE = "/home/gabriele/upb-runtime/exp/nc1/N28S0"
out_entries = []
for tag, armed in (("E0NONE", False), ("E1ARMED", True)):
    e = copy.deepcopy(tpl)
    for k in DROP:
        e.pop(k, None)
    e["id"] = f"SA-N28-S0PAR-{tag}"
    e["status"] = "PENDING"
    e["timeout_s"] = 1800
    e["hypothesis"] = ("S0 parity gate (PLAN 13.42/13.43): free-run capture "
                       "identity armed vs not, D3A3000, pt manifest seed11 cfg2")
    cmd = e["command"]
    cmd = cmd.replace("/home/gabriele/upb-runtime/exp/nc1/TFPROBE-M1/FREECAP/pt/ev",
                      f"{BASE}/{tag.lower()}/ev")
    cmd = cmd.replace("/home/gabriele/upb-runtime/exp/nc1/TFPROBE-M1/FREECAP/pt/tf",
                      f"{BASE}/{tag.lower()}/tf")
    if armed:
        assert " --attn" not in cmd
        cmd = cmd.replace(" > {run_dir}/gen.log", " --attn --attn-out attn > {run_dir}/gen.log")
    e["command"] = cmd
    out_entries.append(e)
    print(f"=== {e['id']} ===")
    print(cmd[:1200])
    print()
json.dump(out_entries, open(OUT, "w"), indent=1, ensure_ascii=False)
print("wrote", OUT, [e["id"] for e in out_entries])
