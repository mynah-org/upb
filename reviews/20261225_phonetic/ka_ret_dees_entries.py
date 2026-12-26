"""DE/ES retention diagnostic entries (100-item dose panels).

Plain-eval clones of the KAEG-PARENT command with manifest/out/
languages swapped to exp/s1/{de,es}_dose/eval_manifest.jsonl (100
rows, prompt != target verified for pt; de/es checked at build time
by the runner script caller). Arms: parent D3a-3000 (control),
KAEJ1 ckpt1000, KAEJ1FS0 ckpt1000; seed 11 via template. These are
100-item diagnostic legs, NOT the prereg §62 DE500/ES500 dual-bulk
form (recorded as outstanding in KA_DOSE_READOUT_V1.md addendum).

usage: ka_ret_dees_entries.py QUEUE_JSON OUT_ENTRIES.json
"""
import json
import os
import sys

QPATH, OUT = sys.argv[1], sys.argv[2]
q = json.load(open(os.path.realpath(QPATH)))
by_id = {e["id"]: e for e in q if isinstance(e, dict) and e.get("id")}
tmpl = by_id["SA-E1-DGX-KAEG-PARENT"]["command"]

CK_D1000 = "/home/gabriele/upb-runtime/exp/nc1/KAEJ1-S23/train/checkpoint_001000.pt"
CK_FS0 = "/home/gabriele/upb-runtime/exp/nc1/KAEJ1FS0-S23/train/checkpoint_001000.pt"
CK_PARENT = "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP5D3AAR-S23/train/checkpoint_003000.pt"
MAN_KA = "/home/gabriele/upb-runtime/staging-ka1/ka_panel.jsonl"
OUT_KA = "/home/gabriele/upb-runtime/exp/nc1/KAEG/parent"

specs = []
for lang in ("de", "es"):
    man = f"/home/gabriele/upb-runtime/exp/s1/{lang}_dose/eval_manifest.jsonl"
    specs += [
        (f"SA-E1-DGX-KARET-{lang.upper()}-PARENT", CK_PARENT,
         f"/home/gabriele/upb-runtime/exp/nc1/KAEG/ret_{lang}_parent", man, lang),
        (f"SA-E1-DGX-KARET-{lang.upper()}-D1000", CK_D1000,
         f"/home/gabriele/upb-runtime/exp/nc1/KAEG/ret_{lang}_d1000", man, lang),
        (f"SA-E1-DGX-KARET-{lang.upper()}-FS0", CK_FS0,
         f"/home/gabriele/upb-runtime/exp/nc1/KAEG/ret_{lang}_fs0", man, lang),
    ]

entries = []
for new_id, ckpt, outdir, man, lang in specs:
    cmd = tmpl.replace(MAN_KA, man).replace(OUT_KA, outdir)
    cmd = cmd.replace("--languages ka", f"--languages {lang}")
    if ckpt != CK_PARENT:
        cmd = cmd.replace(CK_PARENT, ckpt)
    assert ckpt in cmd and man in cmd and outdir in cmd, new_id
    entries.append({
        "id": new_id, "status": "PENDING", "command": cmd,
        "expect": {"version": 1, "stages": [
            {"name": "ev", "nonempty": [outdir + "/results.json"]}]},
        "depends": [], "pass_statuses": ["COMPLETE"],
        "result_file": "{run_dir}/results.json", "timeout_s": 3600,
        "note": "ka retention diagnostic leg (100-item dose panel); "
                "not the prereg section-62 500-item dual-bulk form",
    })
with open(OUT, "w") as fh:
    json.dump(entries, fh, ensure_ascii=False, indent=1)
print("built", [e["id"] for e in entries])
