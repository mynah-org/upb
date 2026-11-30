#!/usr/bin/env python3
"""Run matched free-running retention diagnostics after interface arms finish."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--runtime", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--model-dir", required=True)
ap.add_argument("--pocket-root", required=True)
ap.add_argument("--manifest", required=True)
ap.add_argument("--pkg", required=True)
args = ap.parse_args()
runtime = Path(args.runtime)
out_root = Path(args.out)
out_root.mkdir(parents=True, exist_ok=True)
prefixes = {
    "seg_seq_all": "DSA1-deepseek-interface-segseq-all-400-",
    "control_scramble": "DSA2R-deepseek-interface-scramble-400-check-fix-",
    "seg_seq_lower2": "DSA3-deepseek-interface-segseq-lower2-400-",
}
chosen = {}
for name, prefix in prefixes.items():
    candidates = sorted(runtime.glob(prefix + "*"))
    if not candidates:
        raise SystemExit(f"missing completed run for {name}: {prefix}")
    run = candidates[-1]
    checkpoint = next(run.glob("*.safetensors"), None)
    contract = run / "interface_contract.json"
    if checkpoint is None or not contract.is_file():
        raise SystemExit(f"incomplete run for {name}: {run}")
    chosen[name] = {"run": str(run), "checkpoint": str(checkpoint), "contract": str(contract)}

results = {}
for name, item in chosen.items():
    target = out_root / name
    cmd = [
        sys.executable, args.pkg + "/pkgA_interface/evaluate.py",
        "--model-dir", args.model_dir, "--pocket-root", args.pocket_root,
        "--manifest", args.manifest, "--contract", item["contract"],
        "--checkpoint", item["checkpoint"], "--out", str(target),
        "--rows", "16", "--seeds", "11,29", "--max-frames", "375",
        "--prompt", "independent", "--device", "cuda",
        # ``runtime`` is the worker ``runs`` directory: runs/dgx2/worker-runtime/
        # evac-root/upb-remote is the actual destination of the manifest paths.
        "--path-map", "/root/upb-remote=" + str(runtime.parent.parent.parent / "upb-remote"),
    ]
    proc = subprocess.run(cmd, text=True, capture_output=True)
    (target / "launcher_stdout.txt").parent.mkdir(parents=True, exist_ok=True)
    (target / "launcher_stdout.txt").write_text(proc.stdout)
    (target / "launcher_stderr.txt").write_text(proc.stderr)
    result_path = target / "results.json"
    results[name] = {
        **item,
        "returncode": proc.returncode,
        "result": json.loads(result_path.read_text()) if result_path.is_file() else None,
    }
out_root.joinpath("summary.json").write_text(json.dumps({"arms": results}, indent=2, default=str) + "\n")
print(json.dumps({name: {"returncode": item["returncode"], "status": (item["result"] or {}).get("status")}
                  for name, item in results.items()}))
