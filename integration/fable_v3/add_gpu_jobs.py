#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

queue_path = Path(sys.argv[1])
worker = sys.argv[2]
remote = "/home/gabriele/upb-remote-evacuation-20261129"
stage = "/home/gabriele/fable-upb-staging"
data = stage + "/data/mls4"
fx = stage + "/fable-experiments"
if worker == "dgx1":
    pocket = "/home/gabriele/mynah-s2s/third_party/xproj/pocket-tts"
    job_id = "FABLE-P3A-MLS-GPU-counterfactual"
    command = (
        "{python} " + fx + "/bin/tf_counterfactual.py "
        "--model-dir {root}/hf_v3 --pocket-root " + pocket + " "
        "--manifest " + data + "/eval.jsonl --contrasts " + fx + "/examples/contrasts_mls.json "
        "--out {run_dir}/results.json --device cuda"
    )
    depends = []
    hypothesis = "Fable P3a real-model GPU counterfactual phonetic access on reader-disjoint MLS"
    package = "fable-upb-staging/fable-experiments/bin/tf_counterfactual.py"
    result_file = "{run_dir}/results.json"
else:
    pocket = "/home/gabriele/tyger-lab/pocket-delta/src/pocket-tts"
    job_id = "FABLE-P5A-MLS-GPU-layer-probe"
    command = (
        "{python} " + fx + "/p5_composition/layer_probe.py "
        "--model-dir {root}/hf_v3 --pocket-root " + pocket + " "
        "--manifest " + data + "/train.jsonl --max-rows 1000 "
        "--out {run_dir}/probe.json --device cuda"
    )
    depends = ["DSA4R2-deepseek-interface-free-running-retention-device-fix"]
    hypothesis = "Fable P5a identifies transferable layerwise phonetic structure on real MLS readers"
    package = "fable-upb-staging/fable-experiments/p5_composition/layer_probe.py"
    result_file = "{run_dir}/probe.json"
queue = json.loads(queue_path.read_text())
if job_id not in {entry["id"] for entry in queue}:
    queue.append({
        "id": job_id, "status": "PENDING", "command": command,
        "depends": depends,
        "allow_dependency_status": ["COMPLETE", "INCONCLUSIVE"] if depends else [],
        "timeout_s": 28800, "result_file": result_file,
        "hypothesis": hypothesis, "package": package,
        "scientific_gate": "Real MLS reader-disjoint experiment; CPU validation is implementation evidence only. P3a recognizer cannot score Spanish trill/tap; use acoustic/listening controls.",
    })
queue_path.write_text(json.dumps(queue, indent=2, ensure_ascii=False) + "\n")
print("queued", job_id)
