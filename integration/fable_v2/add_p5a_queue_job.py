#!/usr/bin/env python3
"""Append the Fable P5a layer-probe smoke and bounded run to a DGX2 queue."""
from __future__ import annotations

import json
import sys
from pathlib import Path

queue_path = Path(sys.argv[1])
remote = "/home/gabriele/upb-remote-evacuation-20261129"
root = "{root}"
py = "{python}"
fx = f"{remote}/worker-runtime/shared/fable-experiments-v2"
data = f"{remote}/worker-runtime/shared/agentB_repr/deepseek_doreco_mixed/train_fit.jsonl"
model = f"{root}/hf_v3"
pocket = "/home/gabriele/tyger-lab/pocket-delta/src/pocket-tts"
path_map = f"--path-map /root/upb-remote={remote}/upb-remote"


def command(out: str, max_rows: int, max_per_type: int) -> str:
    return (
        f"{py} {fx}/p5_composition/layer_probe.py "
        f"--model-dir {model} --pocket-root {pocket} --manifest {data} "
        f"--path-map /root/upb-remote={remote}/upb-remote --out {out} "
        f"--mode original --max-rows {max_rows} --max-per-type {max_per_type} "
        "--min-per-type 5 --batch-size 8 --prompt-seconds 3 --device cuda"
    )


def job(job_id: str, max_rows: int, max_per_type: int, depends: list[str]) -> dict:
    return {
        "id": job_id,
        "status": "PENDING",
        "command": command("{run_dir}/probe.json", max_rows, max_per_type),
        "depends": depends,
        "allow_dependency_status": ["COMPLETE", "INCONCLUSIVE"] if depends else [],
        "timeout_s": 14400,
        "result_file": "{run_dir}/probe.json",
        "hypothesis": "Fable P5a layerwise phonetic structure probe; teacher-forced diagnostic only",
        "package": "fable-experiments-v2/p5_composition",
        "scientific_gate": "No causal or free-running claim; two-language DoReCo pilot with genuine speaker labels.",
    }


queue = json.loads(queue_path.read_text())
ids = {x["id"] for x in queue}
if "D01-fable-p5a-layer-probe-device-smoke" not in ids:
    queue.append(job("D01-fable-p5a-layer-probe-device-smoke", 160, 8, []))
if "D02-fable-p5a-layer-probe-doreco" not in ids:
        queue.append(job("D02-fable-p5a-layer-probe-doreco", 290, 20,
                     ["D01-fable-p5a-layer-probe-device-smoke"]))
queue_path.write_text(json.dumps(queue, indent=2, ensure_ascii=False) + "\n")
print("queued", [x["id"] for x in queue[-2:]])
