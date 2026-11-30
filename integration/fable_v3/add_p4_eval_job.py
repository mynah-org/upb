#!/usr/bin/env python3
"""Append the bounded P4 evaluation job without rewriting the live queue."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

queue_path = Path(sys.argv[1])
job_id = "FABLE-P4-MLS-GPU-es-trill-eval"
queue = json.loads(queue_path.read_text())
if job_id not in {entry["id"] for entry in queue}:
    queue.append({
        "id": job_id,
        "status": "PENDING",
        "command": "{python} /home/gabriele/upb-remote-evacuation-20261129/coordinator/run_p4_eval.py {run_dir}",
        "depends": ["FABLE-P4-MLS-GPU-es-trill-local-contrast"],
        "allow_dependency_status": ["COMPLETE", "INCONCLUSIVE"],
        "timeout_s": 28800,
        "result_file": "{run_dir}/summary.json",
        "hypothesis": "P4 local shared-noise acquisition changes the Spanish trill while preserving surrounding speech",
        "package": "fable-upb-staging/fable-experiments/p4_acquisition/eval_acquisition.py",
        "scientific_gate": "Require paired teacher-forced evidence, serving-decoder free-running behavior, calibrated acoustic measures, preservation and listening; CTC trill/tap score is invalid alone.",
    })
    tmp = queue_path.with_suffix(queue_path.suffix + ".tmp")
    tmp.write_text(json.dumps(queue, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, queue_path)
    print("queued", job_id)
else:
    print("already present", job_id)
