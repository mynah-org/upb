#!/usr/bin/env python3
"""Arm directories OLD / NEW of the matched micro-training, identical except the manifest (CPU, never overwrites).

    mk_arms.py --manifests MANIFEST_DIR (with OLD/ and NEW/ from relabel_v2.py) --arms ARMS_DIR

Each arm gets: smoke.yaml = arm N's config (pilot_xhsn/arms/N) with only data.train_jsonl / data.valid_jsonl /
run_dir changed; valid_ipa.jsonl = arm N's 192 balanced validation rows taken from the arm's own manifest (same paths,
same order; a row excluded by the relabel preflight is excluded in both); PLAN.json (parent N@14250 raw + EMA + AdamW,
seed 42, segments 15000 / 15500 at 2e-4, 16000 / 16250 at 5e-5); FRONTEND.json (arm N's, with the label source of the
nine African languages); ARM_FROZEN.sha256.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml

X = Path.home() / "frankenstein-lab/phon/pilot_xhsn"
N = X / "arms/N"
PARENT = {"step": 14250, "path": str(N / "milestones/checkpoint_00014250.pt"),
          "sha256": "55a375b3eaf05d510fd332f7febbd777f108f9bfccf3605bd6978703e34689f6",
          "optimizer_sidecar_sha256": "acd69887a7c0f926fc7bf15d5cf4444c6a20bb65450d6c1769cef054192cb0db",
          "what": "Mixed23 arm N endpoint 14250 (the released v3-mixed23-n-14250 lineage): raw + EMA + AdamW"}
SEGMENTS = [{"to": 15000, "lr": 2e-4}, {"to": 15500, "lr": 2e-4}, {"to": 16000, "lr": 5e-5}, {"to": 16250, "lr": 5e-5}]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", required=True); ap.add_argument("--arms", required=True)
    a = ap.parse_args()
    M, A = Path(a.manifests).resolve(), Path(a.arms).resolve()
    if A.exists():
        sys.exit(f"{A} exists")
    rep = json.loads((M / "REPORT.json").read_text())
    valid_paths = [json.loads(x)["path"] for x in (N / "valid_ipa.jsonl").read_text(encoding="utf-8").splitlines() if x]
    base = yaml.safe_load((N / "smoke.yaml").read_text())
    for arm in ("OLD", "NEW"):
        D = A / arm; D.mkdir(parents=True)
        by = {}
        for line in open(M / arm / "valid_ipa.jsonl", encoding="utf-8"):
            by.setdefault(json.loads(line)["path"], line)
        rows = [by[p] for p in valid_paths if p in by]
        (D / "valid_ipa.jsonl").write_text("".join(rows), encoding="utf-8")
        c = json.loads(json.dumps(base))
        c["data"]["train_jsonl"] = str(M / arm / "train_ipa.jsonl")
        c["data"]["valid_jsonl"] = str(D / "valid_ipa.jsonl")
        c["run_dir"] = str(D / "run"); c["max_steps"] = PARENT["step"]; c["optim"]["lr"] = SEGMENTS[0]["lr"]
        (D / "smoke.yaml").write_text(yaml.safe_dump(c, sort_keys=False, allow_unicode=True))
        plan = {"arm": f"g2p_microtrain_{arm}", "parent": PARENT, "seed": 42, "ema": True, "optimizer": True,
                "segments": SEGMENTS, "batch_size": 32, "e4": "EOS_PAD1=on (train_segments default)",
                "endpoint": 16250, "selection": "none (fixed endpoint)",
                "differs_from_twin_only_in": "the labels of zu xh sn yo ha lg rw sw am (OLD: original manifest; NEW: "
                                             "relabelled with the v2 frontend); same rows, order, weights, seed",
                "manifest_dir": str(M / arm), "manifest_report": str(M / "REPORT.json")}
        (D / "PLAN.json").write_text(json.dumps(plan, indent=1))
        fe = json.loads((N / "FRONTEND.json").read_text())
        fe["microtrain_arm"] = arm
        if arm == "NEW":
            fe["settings"]["g2p"] = {**{L: "rules" for L in ("zu", "xh", "sn", "yo", "ha", "lg", "rw", "sw", "am")},
                                     "*": "espeak"}
            fe["settings"]["g2p_tables"] = "v2"
            fe["label_source"] = {"code": rep["code"], "code_commit": rep["code_commit"],
                                  "tables_sha256": rep["tables_sha256"], "note": "sw am: rule tables, no word stress"}
        else:
            fe["label_source"] = "original Mixed23 manifest (pilot_xhsn/data_N), rows excluded by the v2 preflight removed"
        (D / "FRONTEND.json").write_text(json.dumps(fe, ensure_ascii=False, indent=1))
        (D / "ARM_FROZEN.sha256").write_text("".join(f"{sha(D / f)}  {f}\n" for f in ("PLAN.json", "FRONTEND.json",
                                                                                      "valid_ipa.jsonl")))
        print("ARM", arm, "valid rows", len(rows), "of", len(valid_paths), "train", c["data"]["train_jsonl"], flush=True)


if __name__ == "__main__":
    main()
