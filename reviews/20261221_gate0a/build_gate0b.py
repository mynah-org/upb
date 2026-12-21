#!/usr/bin/env python3
"""Build Track C Gate-0b (TRIM25P pool rerun of Gate-0a) entries for dgx2 (see DESIGN.md in this dir).

argv[1] = panel jsonl path used to derive pair bases (local copy or worker
path read via a relayed copy); argv[2] = output dir. Pair bases = filename
minus __base/__replace_nasal suffixes. Asserts: 15 pairs expected on the
PT nasal panel; every host/mod filename present exactly once.
"""
import json
import sys
from pathlib import Path

panel_path = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)

rows = [json.loads(l) for l in panel_path.read_text().splitlines() if l.strip()]
hosts = sorted(r["filename"] for r in rows if r["filename"].endswith("__base"))
mods = sorted(r["filename"] for r in rows if not r["filename"].endswith("__base"))
bases = sorted(h[: -len("__base")] for h in hosts)
assert len(bases) == 15, f"expected 15 PT pairs, got {len(bases)}"
assert len(mods) == 15 and all(m == b + "__replace_nasal" for b, m in zip(bases, mods))

CKPT = "/home/gabriele/upb-runtime/exp/nc1/SEQSTEP3TRIM25P-S23/train/checkpoint_000500.pt"
STAGE = "/home/gabriele/upb-runtime/staging-gate0b"
PANEL = "/home/gabriele/upb-runtime/staging-ptpatch/pt_nasal_pairs.jsonl"
EVAL = ("$HOME/upb-runtime/pinned/eval_0e369e685f9c7307e12294c1d6da089375565402_"
        "upbn_e58f996bf14dcca6486fed1dcf2f507a47853f05/eval_upb_native.py")
MODEL_DIR = "$HOME/fable-upb-staging/regression/upb_native/english24l"
POCKET = "/home/gabriele/upb-remote-evacuation-20261129/upb-pocket-tts"
PHON = "/home/gabriele/upb-remote-evacuation-20261129/upb-remote"
CAP_OUT = "/home/gabriele/upb-runtime/exp/nc1/PTPREFILL-CAPTURE-GATE0B"
PY = "/home/gabriele/mynah-s2s/.venv-v2/bin/python"
result_snippet = (
    "python3 -c 'import json,sys; r=int(sys.argv[2]); "
    "json.dump({{\"status\":\"COMPLETE\" if r==0 else \"FAILED\",\"rc\":r,\"log\":sys.argv[1]}},"
    "open(sys.argv[3],\"w\"),indent=1)' {run_dir}/gen.log $rc {run_dir}/results.json"
)

(out_dir / "items_capture_gate0b.json").write_text(json.dumps(bases) + "\n")
(out_dir / "items_hosts_gate0b.json").write_text(json.dumps(hosts) + "\n")
(out_dir / "items_mods_gate0b.json").write_text(json.dumps(mods) + "\n")

layers_flag = " ".join(
    f"--layers {p}" for p in
    ("transformer.layers.0", "transformer.layers.6", "transformer.layers.12",
     "transformer.layers.18", "transformer.layers.23",
     "encoder_output", "z_pre_eos", "flow_net"))
cap_cmd = (
    f"UPB_STAGE_ESTIMATE_H=0.3 {PY} $HOME/upb/experiments/prosody/activation_capture.py"
    f" --checkpoint {CKPT} --panel {PANEL} --mode pair"
    f" --items {STAGE}/items_capture_gate0b.json --out-dir {CAP_OUT} --prefill-capture"
    f" {layers_flag}"
    f" --evaluator {EVAL} --model-dir {MODEL_DIR} --pocket-root {POCKET}"
    f" --phoneme-root {PHON} --weights ema > {{run_dir}}/gen.log 2>&1; rc=$?; {result_snippet}"
)
cap_id = "SA-E1-DGX2-GATE0B-CAPTURE-1"
entries = [{"id": cap_id, "command": cap_cmd, "status": "PENDING", "depends": []}]

donors = {b: f"{CAP_OUT}/{b}__capture.npz" for b in bases}
cells = []
for layer_no in (0, 6, 12, 18, 23):
    for alpha in (0.5, 1.0):
        cells.append((f"L{layer_no}", layer_no, alpha, "host", "mod", "hosts"))
cells.append(("L12", 12, 0.0, "host", "mod", "hosts"))          # identity control
cells.append(("L12AB", 12, 1.0, "mod", "host", "mods"))          # abolition diagnostic

for tag, layer_no, alpha, target, donor, items_key in cells:
    layer = f"transformer.layers.{layer_no}"
    spec = {
        "schema": "upb-activation-patch/1",
        "name": f"gate0b-{tag.lower()}-a{alpha}-{target}<-{donor}",
        "checkpoint": CKPT,
        "donor_checkpoint": CKPT,
        "donor_captures": donors,
        "direction": {"target": target, "donor": donor},
        "anchored": {"mode": "A1", "k": 1},
        "sites": [{"layer": layer, "alpha": alpha}],
        "note": (f"Track C Gate-0b (TRIM25P pool rerun of Gate-0a) {tag} alpha={alpha} {donor}->{target} "
                 "(reviews/20261221_gate0a/DESIGN_GATE0B.md)"),
    }
    spec_name = f"spec_gate0a_{tag}_a{alpha}_{target}.json"
    spec_path = f"{STAGE}/{spec_name}"
    (out_dir / spec_name).write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
    out_run = ("/home/gabriele/upb-runtime/exp/nc1/"
               f"PTPREFILL-GATE0B-{tag}-a{alpha}-{target}")
    cmd = (
        f"UPB_STAGE_ESTIMATE_H=0.2 {PY} $HOME/upb/experiments/prosody/activation_patching.py"
        f" --spec {spec_path} --checkpoint {CKPT} --panel {PANEL}"
        f" --items {STAGE}/items_{items_key}_gate0b.json --out-dir {out_run}"
        f" --model-dir {MODEL_DIR} --pocket-root {POCKET} --phoneme-root {PHON}"
        f" --evaluator {EVAL} --weights ema > {{run_dir}}/gen.log 2>&1; rc=$?; {result_snippet}"
    )
    entries.append({
        "id": f"SA-E1-DGX2-GATE0B-{tag}-a{alpha}-{target.upper()}-1",
        "command": cmd,
        "status": "PENDING",
        "depends": [cap_id],
    })

(out_dir / "gate0b_entries.json").write_text(json.dumps(entries, indent=1) + "\n")
print("built:", len(entries), "entries;", len(cells), "patch cells x", len(bases), "pairs")
