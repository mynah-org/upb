#!/usr/bin/env python3
"""Run matched serving-decoder retention evaluation for completed P1 arms."""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
from pathlib import Path

REMOTE = "/home/gabriele/upb-remote-evacuation-20261129"
STAGE = "/home/gabriele/fable-upb-staging"
PYTHON = "/home/gabriele/mynah-s2s/.venv-v2/bin/python"
MODEL = REMOTE + "/upb-remote/hf_v3"
ROOT = REMOTE + "/upb-remote"
POCKET = "/home/gabriele/tyger-lab/pocket-delta/src/pocket-tts"
PACKAGE = STAGE + "/fable-experiments/bin"
MANIFEST = STAGE + "/data/mls4/test.jsonl"
CONTRACT = STAGE + "/run/contract/interface_contract.json"
CTC = sorted(glob.glob(ROOT + "/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*"))[0]


def latest_arm(label: str) -> Path:
    candidates = []
    for p in glob.glob(REMOTE + "/worker-runtime/dgx2/runs/FABLE-P1-MLS-GPU-" + label + "-*"):
        path = Path(p)
        if (path / "step_001000.safetensors").exists() and (path / "results.json").exists():
            candidates.append(path)
    if not candidates:
        raise FileNotFoundError(f"no completed {label} P1 run")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def run(cmd: list[str]) -> int:
    print("RUN", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=False).returncode


def main() -> int:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    failures = []
    for label in ("control", "mixed", "compact"):
        source = latest_arm(label)
        arm_out = out / label
        gen = [
            PYTHON, PACKAGE + "/generate_free_running.py",
            "--model-dir", MODEL, "--pocket-root", POCKET, "--phoneme-root", ROOT,
            "--manifest", MANIFEST, "--contract", CONTRACT,
            "--init-checkpoint", str(source / "step_000000.safetensors"),
            "--checkpoint", str(source / "step_001000.safetensors"),
            "--out", str(arm_out), "--device", "cuda", "--limit", "60",
            "--seed", "11", "--seed", "29",
        ]
        rc = run(gen)
        item = {"arm": label, "source": str(source), "generation_returncode": rc}
        if rc != 0:
            failures.append(f"{label}: generation rc={rc}")
        result = arm_out / "results.json"
        if result.exists():
            score_out = arm_out / "per.json"
            score = [
                PYTHON, PACKAGE + "/score_recognition.py", "--results", str(result),
                "--ctc-model-dir", CTC, "--out", str(score_out),
            ]
            score_rc = run(score)
            item["recognition_returncode"] = score_rc
            item["recognition_artifact"] = str(score_out)
            if score_rc != 0:
                failures.append(f"{label}: recognition rc={score_rc}")
        else:
            item["recognition_returncode"] = None
            failures.append(f"{label}: missing {result}")
        rows.append(item)
    summary = {
        "schema": "upb-p1-free-running-retention/1",
        "status": "COMPLETE" if not failures else "INCONCLUSIVE",
        "conditions": rows,
        "seeds": [11, 29],
        "limit": 60,
        "decoder": "fable-upb-staging generate_free_running.py serving path",
        "failures": failures,
        "interpretation": "Free-running retention and recognition diagnostic; compare duration/EOS, recognition deltas and preservation before any phonetic promotion.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
