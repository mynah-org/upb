"""Build KA retention-leg generation entries by cloning proven templates.

Templates: SA-E1-DGX-FREECAP-PT (pt panel, seed 11, parent D3a) and
SA-E1-DGX-ARORACLE-NAT (ar panel, seed 11, parent D3a). Parent-control
generations already exist (FREECAP/pt, ARORACLE/ar_nat). New entries
generate the same panels/seeds from KAEJ1 ckpt1000 (donor-trained) and
KAEJ1FS0 ckpt1000 (continuation control) for the H2/EOS/replay legs
(prereg v2; DE/ES/PV panels remain outstanding — partial leg).

usage: ka_retention_entries.py QUEUE_JSON OUT_ENTRIES.json
"""
import json
import os
import sys

QPATH, OUT = sys.argv[1], sys.argv[2]
q = json.load(open(os.path.realpath(QPATH)))
by_id = {e["id"]: e for e in q if isinstance(e, dict) and e.get("id")}

CK_D1000 = "/home/gabriele/upb-runtime/exp/nc1/KAEJ1-S23/train/checkpoint_001000.pt"
CK_FS0 = "/home/gabriele/upb-runtime/exp/nc1/KAEJ1FS0-S23/train/checkpoint_001000.pt"
CK_PARENT = "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP5D3AAR-S23/train/checkpoint_003000.pt"

specs = [
    ("SA-E1-DGX-KARET-PT-D1000", "SA-E1-DGX-FREECAP-PT", CK_D1000,
     "/home/gabriele/upb-runtime/exp/nc1/KAEG/ret_pt_d1000"),
    ("SA-E1-DGX-KARET-PT-FS0", "SA-E1-DGX-FREECAP-PT", CK_FS0,
     "/home/gabriele/upb-runtime/exp/nc1/KAEG/ret_pt_fs0"),
    ("SA-E1-DGX-KARET-AR-D1000", "SA-E1-DGX-ARORACLE-NAT", CK_D1000,
     "/home/gabriele/upb-runtime/exp/nc1/KAEG/ret_ar_d1000"),
    ("SA-E1-DGX-KARET-AR-FS0", "SA-E1-DGX-ARORACLE-NAT", CK_FS0,
     "/home/gabriele/upb-runtime/exp/nc1/KAEG/ret_ar_fs0"),
]

entries = []
for new_id, tmpl_id, ckpt, outdir in specs:
    t = by_id[tmpl_id]
    cmd = t["command"].replace(CK_PARENT, ckpt)
    # replace the template --out value (first --out <path>)
    import re
    cmd2, n = re.subn(r"--out \S+", "--out " + outdir, cmd, count=1)
    assert n == 1 and ckpt in cmd2, new_id
    ne = {
        "id": new_id,
        "status": "PENDING",
        "command": cmd2,
        "expect": {"version": 1, "stages": [
            {"name": "ev", "nonempty": [outdir + "/results.json"]}]},
        "depends": [],
        "pass_statuses": ["COMPLETE"],
        "result_file": "{run_dir}/results.json",
        "timeout_s": t.get("timeout_s", 3600),
        "note": "ka retention leg (prereg v2 H2/EOS/replay): template "
                + tmpl_id + ", checkpoint swapped; parent control "
                "generations pre-exist (FREECAP/pt, ARORACLE/ar_nat)",
    }
    entries.append(ne)

with open(OUT, "w") as fh:
    json.dump(entries, fh, ensure_ascii=False, indent=1)
print("built", [e["id"] for e in entries])
