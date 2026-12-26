"""PT retention entries v2: plain eval template (KAEG-PARENT shape).

The FREECAP-PT template wraps the evaluator in tf_freecap.py capture
mode and refuses to reuse its tf dir; retention generations need plain
eval. Clones the current KAEG-PARENT command (panel already fixed to
ka_panel) swapping checkpoint/manifest/out/languages for the PT panel
(exp/s1/pt_dose/eval_manifest.jsonl, seed 11, --languages pt
--per-language 100). Parent control = FREECAP/pt generations (same
manifest/seed; capture wrapper does not alter natural-arm audio).

usage: ka_ret_pt2_entries.py QUEUE_JSON OUT_ENTRIES.json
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
MAN_PT = "/home/gabriele/upb-runtime/exp/s1/pt_dose/eval_manifest.jsonl"
MAN_KA = "/home/gabriele/upb-runtime/staging-ka1/ka_panel.jsonl"

specs = [
    ("SA-E1-DGX-KARET2-PT-D1000", CK_D1000,
     "/home/gabriele/upb-runtime/exp/nc1/KAEG/ret2_pt_d1000"),
    ("SA-E1-DGX-KARET2-PT-FS0", CK_FS0,
     "/home/gabriele/upb-runtime/exp/nc1/KAEG/ret2_pt_fs0"),
]
entries = []
for new_id, ckpt, outdir in specs:
    cmd = tmpl.replace(CK_PARENT, ckpt).replace(MAN_KA, MAN_PT)
    cmd = cmd.replace("/home/gabriele/upb-runtime/exp/nc1/KAEG/parent", outdir)
    cmd = cmd.replace("--languages ka", "--languages pt")
    assert ckpt in cmd and MAN_PT in cmd and outdir in cmd and "--languages pt" in cmd, new_id
    entries.append({
        "id": new_id, "status": "PENDING", "command": cmd,
        "expect": {"version": 1, "stages": [
            {"name": "ev", "nonempty": [outdir + "/results.json"]}]},
        "depends": [], "pass_statuses": ["COMPLETE"],
        "result_file": "{run_dir}/results.json", "timeout_s": 3600,
        "note": "ka retention leg PT v2: plain-eval clone of KAEG-PARENT "
                "command; v1 KARET-PT failed rc6 (FREECAP tf dir exists)",
    })
with open(OUT, "w") as fh:
    json.dump(entries, fh, ensure_ascii=False, indent=1)
print("built", [e["id"] for e in entries])
