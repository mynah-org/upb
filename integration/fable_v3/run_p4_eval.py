#!/usr/bin/env python3
"""Evaluate completed P4 replay/local-contrast deltas with paired and free-running gates."""
from __future__ import annotations

import glob
import json
import subprocess
import sys
from pathlib import Path

REMOTE = "/home/gabriele/upb-remote-evacuation-20261129"
STAGE = "/home/gabriele/fable-upb-staging"
PYTHON = "/home/gabriele/mynah-s2s/.venv-v2/bin/python"
MODEL = REMOTE + "/upb-remote/hf_v3"
ROOT = REMOTE + "/upb-remote"
POCKET = "/home/gabriele/mynah-s2s/third_party/xproj/pocket-tts"
PACKAGE = STAGE + "/fable-experiments"
PLAN = STAGE + "/run/p4/plan.json"
TRAIN = STAGE + "/data/mls4/train.jsonl"
EVAL = STAGE + "/data/mls4/eval.jsonl"
CTC = sorted(glob.glob(ROOT + "/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*"))[0]


def latest_delta(label: str) -> Path:
    paths = []
    for run in glob.glob(REMOTE + "/worker-runtime/dgx1/runs/FABLE-P4-MLS-GPU-es-trill-" + label + "-*"):
        p = Path(run) / "delta_001500.safetensors"
        if p.exists():
            paths.append(p)
    if not paths:
        raise FileNotFoundError(f"no completed P4 {label} delta")
    return max(paths, key=lambda p: p.stat().st_mtime)


def run(cmd: list[str]) -> int:
    print("RUN", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=False).returncode


def main() -> int:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    replay = latest_delta("replay")
    local = latest_delta("local-contrast")
    common = [
        "--model-dir", MODEL, "--pocket-root", POCKET, "--plan", PLAN,
        "--eval-manifest", EVAL, "--device", "cuda", "--max-items", "10",
    ]
    tf = [PYTHON, PACKAGE + "/p4_acquisition/eval_acquisition.py", *common,
          "--out", str(out / "teacher_forced.json"), "--draws", "2", "--seed", "11",
          "--delta", f"replay={replay}", "--delta", f"local_contrast={local}"]
    tf_rc = run(tf)
    gen = [
        PYTHON, PACKAGE + "/p4_acquisition/generate_acquisition.py",
        "--model-dir", MODEL, "--pocket-root", POCKET, "--phoneme-root", ROOT,
        "--plan", PLAN, "--eval-manifest", EVAL, "--device", "cuda",
        "--max-items", "10", "--seed", "11", "--n-bins", "4006",
        "--out", str(out / "free_running"), "--delta", f"replay={replay}",
        "--delta", f"local_contrast={local}",
    ]
    gen_rc = run(gen)
    score_rc = None
    score_artifact = out / "free_running" / "per.json"
    results = out / "free_running" / "results.json"
    if results.exists():
        score = [
            PYTHON, PACKAGE + "/bin/score_recognition.py", "--results", str(results),
            "--ctc-model-dir", CTC, "--reference-condition", "base",
            "--out", str(score_artifact),
        ]
        score_rc = run(score)
    summary = {
        "schema": "upb-p4-acquisition-eval/1",
        "status": "COMPLETE" if tf_rc == 0 and gen_rc == 0 and score_rc in (0, None) else "INCONCLUSIVE",
        "replay_delta": str(replay),
        "local_contrast_delta": str(local),
        "teacher_forced_returncode": tf_rc,
        "free_running_returncode": gen_rc,
        "recognition_returncode": score_rc,
        "recognition_artifact": str(score_artifact) if score_artifact.exists() else None,
        "max_items_per_role": 10,
        "interpretation": "Spanish tap/trill recognition is not a valid standalone gate; require calibrated acoustics, preservation, EOS/duration and listening.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return 0 if summary["status"] == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
