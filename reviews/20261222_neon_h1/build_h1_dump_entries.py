"""Generate EOS-dump entries for H1T01@1000 (sec.67 readout dumps) by
cloning the EOSDUMP-S61 D3A-C1000 pt entry. Usage:
  build_h1_dump_entries.py <eosdump_pt_entry.json>
Prints JSON list (pv11, pt11) with depends on the H1 train entry.
"""
import json
import sys

CKPT = "/home/gabriele/upb-runtime/exp/nc1/H1T01-S23/train/checkpoint_001000.pt"
MANIFEST = {
    "pv11": "/home/gabriele/fable-upb-staging/regression/upb_native_r9/panels/panel_test8.jsonl",
    "pt11": "/home/gabriele/upb-runtime/exp/s1/pt_dose/eval_manifest.jsonl",
}


def make(template_cmd, panel):
    outdir = f"/home/gabriele/upb-runtime/exp/nc1/EOSDUMP-H1T01-C1000/{panel}"
    cmd = template_cmd
    cmd = cmd.replace(
        "--checkpoint /home/gabriele/upb-runtime/exp/nc1/SEQSTEP5D3AAR-S23/train/checkpoint_001000.pt",
        f"--checkpoint {CKPT}")
    cmd = cmd.replace(
        "--manifest /home/gabriele/upb-runtime/exp/s1/pt_dose/eval_manifest.jsonl",
        f"--manifest {MANIFEST[panel]}")
    cmd = cmd.replace(
        "--out /home/gabriele/upb-runtime/exp/nc1/EOSDUMP-S61-D3A-C1000/pt11",
        f"--out {outdir}")
    cmd = cmd.replace(
        "mkdir -p /home/gabriele/upb-runtime/exp/nc1/EOSDUMP-S61-D3A-C1000/pt11",
        f"mkdir -p {outdir}")
    assert "EOSDUMP-S61" not in cmd and "SEQSTEP5D3AAR" not in cmd, cmd
    return {
        "id": f"SA-E1-DGX-EOSDUMP-H1T01-C1000-{panel}",
        "status": "PENDING",
        "command": cmd,
        "depends": ["SA-E1-DGX-H1T01-23-TRAIN", "SA-E1-DGX-A2-C9-1"],
        "pass_statuses": ["COMPLETE"],
        "expect": {"version": 1, "stages": [
            {"name": "dump", "nonempty": [f"{outdir}/eos_dump.json"]}]},
    }


def main():
    e = json.load(open(sys.argv[1]))
    json.dump([make(e["command"], p) for p in ("pv11", "pt11")], sys.stdout, indent=1)


if __name__ == "__main__":
    main()
