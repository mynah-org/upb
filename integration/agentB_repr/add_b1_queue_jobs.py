#!/usr/bin/env python3
"""Append the corrected DeepSeek B1 smoke/retry jobs to a DGX2 queue."""
from __future__ import annotations

import json
import sys
from pathlib import Path


QUEUE = Path(sys.argv[1])
REMOTE = "/home/gabriele/upb-remote-evacuation-20261129"
REMOTE_ROOT = f"{REMOTE}/upb-remote"
SHARED = f"{REMOTE}/worker-runtime/shared/agentB_repr"
PKG = f"{SHARED}/deepseek-experiments"
DATA = f"{SHARED}/deepseek_doreco_mixed"
PY = "{python}"
ROOT = "{root}"


def command(rows: int, out: str) -> str:
    return (
        f"{PY} {PKG}/pkgB_rekey/rekey_gap.py "
        f"--model-dir {ROOT}/hf_v3 "
        "--pocket-root /home/gabriele/tyger-lab/pocket-delta/src/pocket-tts "
        f"--vocab-manifest {DATA}/train_fit.jsonl "
        f"--manifest {DATA}/test_fit.jsonl "
        f"--rows {rows} --batch-size {min(8, rows)} --device cuda "
        f"--path-map /root/upb-remote={REMOTE_ROOT} --out {out}"
    )


def job(job_id: str, rows: int, depends: list[str]) -> dict:
    return {
        "id": job_id,
        "status": "PENDING",
        "command": command(rows, "{run_dir}"),
        "depends": depends,
        "allow_dependency_status": ["COMPLETE", "INCONCLUSIVE"] if depends else [],
        "timeout_s": 14400,
        "result_file": "{run_dir}/results.json",
        "hypothesis": "DeepSeek B1 re-key gap; device-safe minimal smoke" if rows == 4 else
                      "DeepSeek B1 limited eng+bej DoReCo re-key gap with order, wrong-text, deletion and position controls",
        "package": "agentB_repr/deepseek-experiments/pkgB_rekey",
        "scientific_gate": "Smoke is implementation-only; full run is teacher-forced and limited to two verified DoReCo languages.",
    }


queue = json.loads(QUEUE.read_text())
ids = {x["id"] for x in queue}
if "C02-deepseek-b1-device-smoke" not in ids:
    queue.append(job("C02-deepseek-b1-device-smoke", 4, []))
for item in queue:
    if item["id"] == "C03-deepseek-b1-rekey-gap-retry" and item["status"] == "PENDING":
        item["status"] = "SKIPPED"
        item["skip_reason"] = "Superseded after path-map smoke failure; corrected retry is C04/C05."
    if item["id"] == "C05-deepseek-b1-rekey-gap-retry-pathfix" and item["status"] == "PENDING":
        item["status"] = "SKIPPED"
        item["skip_reason"] = "Superseded after second device defect in expand_embedding; corrected retry is C06/C07."
if "C04-deepseek-b1-device-smoke-pathfix" not in ids:
    queue.append(job("C04-deepseek-b1-device-smoke-pathfix", 4, []))
if "C05-deepseek-b1-rekey-gap-retry-pathfix" not in ids:
    queue.append(job("C05-deepseek-b1-rekey-gap-retry-pathfix", 64, ["C04-deepseek-b1-device-smoke-pathfix"]))
if "C06-deepseek-b1-device-smoke-devicefix" not in ids:
    queue.append(job("C06-deepseek-b1-device-smoke-devicefix", 4, []))
if "C07-deepseek-b1-rekey-gap-retry-devicefix" not in ids:
    queue.append(job("C07-deepseek-b1-rekey-gap-retry-devicefix", 64, ["C06-deepseek-b1-device-smoke-devicefix"]))
QUEUE.write_text(json.dumps(queue, indent=2, ensure_ascii=False) + "\n")
print("appended", [x["id"] for x in queue[-2:]])
