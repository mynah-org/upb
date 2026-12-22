"""Generate sec.66 TF queue entries (standalone format) from the v3 pt
template entry. Usage: build_s66_entries.py <template.json> <cell,...>
Cells: pvbase pvfreeze pvsilence pvftrunc pvdelete ptbase ptfreeze
       ptsilence ptftrunc ptdelete
Prints a JSON list of entries to stdout (pipe to qadd.py on the worker).
"""
import json
import sys

CKPT = "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP5D3AAR-S23/train/checkpoint_003000.pt"
MANIFEST = {
    "pv": "/home/gabriele/fable-upb-staging/regression/upb_native_r9/panels/panel_test8.jsonl",
    "pt": "/home/gabriele/upb-runtime/exp/s1/pt_dose/eval_manifest.jsonl",
}
ITEMS = {
    "pv": "/home/gabriele/upb-runtime/exp/nc1/TFEOS-S66/items_gt_pv.jsonl",
    "pt": "/home/gabriele/upb-runtime/exp/nc1/TFEOS-S66/items_gt_pt.jsonl",
}
KINDS = {
    "base": ("0", None),
    "freeze": ("freeze", 25),
    "silence": ("silence", 25),
    "ftrunc": ("freeze-trunc", 25),
    "delete": ("delete", 0),
}


def make(template_cmd, cell):
    panel = cell[:2]
    kind_name = cell[2:]
    kind, frames = KINDS[kind_name]
    outdir = f"/home/gabriele/upb-runtime/exp/nc1/TFEOS-S66/D3A3000/{cell}"
    cmd = template_cmd
    cmd = cmd.replace(
        "--manifest /home/gabriele/upb-runtime/exp/s1/pt_dose/eval_manifest.jsonl",
        f"--manifest {MANIFEST[panel]}")
    cmd = cmd.replace(
        "--out /home/gabriele/upb-runtime/exp/nc1/TFEOS-S64/D3A3000/pt11v3f10/ev",
        f"--out {outdir}/ev")
    cmd = cmd.replace(
        "--tf-out /home/gabriele/upb-runtime/exp/nc1/TFEOS-S64/D3A3000/pt11v3f10/tf",
        f"--tf-out {outdir}/tf")
    cmd = cmd.replace(
        "--items /home/gabriele/upb-runtime/exp/nc1/TFEOS-S64/items.jsonl",
        f"--items {ITEMS[panel]}")
    if kind == "0":
        # BASE per sec.66: Tend_GT trim + sil25 via the v3 flags (unchanged)
        pass
    else:
        cmd = cmd.replace(" --trim-frac 1.0 --silence-continue 25",
                          f" --stretch-kind {kind} --stretch-frames {frames}")
    assert "pt11v3f10" not in cmd and "TFEOS-S64" not in cmd, cmd
    if kind != "0":
        assert "trim-frac" not in cmd and "silence-continue" not in cmd, cmd
    eid = f"SA-E1-DGX-TFEOS-S66-D3A3000-{cell}"
    return {
        "id": eid,
        "status": "PENDING",
        "command": cmd,
        "depends": [],
        "pass_statuses": ["COMPLETE"],
        "expect": {"version": 1, "stages": [
            {"name": "tf", "nonempty": [f"{outdir}/tf/TF_RECEIPT.json"]}]},
    }


def main():
    template = json.load(open(sys.argv[1]))
    cells = sys.argv[2].split(",")
    entries = [make(template["command"], c) for c in cells]
    json.dump(entries, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
