#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

queue_path = Path(sys.argv[1])
remote = "/home/gabriele/upb-remote-evacuation-20261130"
root = "/home/gabriele/upb-remote-evacuation-20261129"
run = root + "/worker-runtime/dgx2/runs/FABLE-P1-MLS-GPU-free-running-retention-20261130T164430Z"
job_id = "FABLE-P1-OMNI-ASR-preserved-audio"
command = (
    "{python} {coord}/scripts/evaluate_preserved_audio_omni.py "
    f"--results {run}/control/results.json --results {run}/mixed/results.json "
    f"--results {run}/compact/results.json "
    "--omni /home/gabriele/omni-pub/packs/omniasr-ctc-300m-v2/model.safetensors "
    "--tokens /home/gabriele/omni-pub/packs/omniasr-ctc-300m-v2/tokens.json "
    "--out {run_dir} --device cuda --precision bf16"
)
queue = json.loads(queue_path.read_text())
if job_id not in {x["id"] for x in queue}:
    queue.append({
        "id": job_id,
        "status": "PENDING",
        "command": command,
        "depends": ["DSA6-deepseek-interface-segseq-all-eos-fixed-free-running"],
        "allow_dependency_status": ["COMPLETE", "INCONCLUSIVE", "FAILED"],
        "timeout_s": 28800,
        "result_file": "{run_dir}/omni_paired_wer_cer.json",
        "hypothesis": "Independent Omni ASR recovery on preserved P1 free-running audio",
        "package": "coordinator/scripts/evaluate_preserved_audio_omni.py",
        "scientific_gate": "Paired-reference WER/CER only; report every language/condition separately, no aggregate evaluator gate.",
    })
retry_id = "FABLE-P1-OMNI-ASR-preserved-audio-R1"
retry_command = command.replace(
    "--omni /home/gabriele/omni-pub/packs/omniasr-ctc-300m-v2/model.safetensors",
    "--omni /home/gabriele/frankenstein-lab/omni_v2/omni300m_v2.safetensors",
)
if retry_id not in {x["id"] for x in queue}:
    queue.append({
        "id": retry_id,
        "status": "PENDING",
        "command": retry_command,
        "depends": ["FABLE-P1-OMNI-ASR-preserved-audio"],
        "allow_dependency_status": ["FAILED"],
        "timeout_s": 28800,
        "result_file": "{run_dir}/omni_paired_wer_cer.json",
        "hypothesis": "Independent Omni ASR recovery after correcting the safetensors metadata package",
        "package": "coordinator/scripts/evaluate_preserved_audio_omni.py",
        "scientific_gate": "Paired-reference WER/CER only; report every language/condition separately, no aggregate evaluator gate.",
    })
r2_id = "FABLE-P1-OMNI-ASR-preserved-audio-R2"
if r2_id not in {x["id"] for x in queue}:
    queue.append({
        "id": r2_id,
        "status": "PENDING",
        "command": retry_command,
        "depends": [retry_id],
        "allow_dependency_status": ["FAILED"],
        "timeout_s": 28800,
        "result_file": "{run_dir}/omni_paired_wer_cer.json",
        "hypothesis": "Independent Omni ASR recovery after correcting generated WAV path resolution",
        "package": "coordinator/scripts/evaluate_preserved_audio_omni.py",
        "scientific_gate": "Paired-reference WER/CER only; report every language/condition separately, no aggregate evaluator gate.",
    })
queue_path.write_text(json.dumps(queue, indent=2, ensure_ascii=False) + "\n")
print("queued", job_id, retry_id, r2_id)
