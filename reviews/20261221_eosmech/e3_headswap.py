#!/usr/bin/env python3
"""E3 (Neon #19): EOS head-swap discrimination on frozen dump states.

For each child arm (states from its own never-stop rollout dump):
  cell A: child head  -> reconstruction check vs stored logits, then
          diagnose-estimand replay (threshold -1.0, countdown 1).
  cell B: parent head (same train-seed family) on child states.
If premature-stop persists under the parent head, the locus is the
backbone STATE trajectory, not the head (head-locus falsified).
States are child-rollout states (closed-loop caveat recorded).
CPU/numpy only. Items joined by dump_index order (00000.npz = row 0).
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "experiments" / "r9" / "next"))
from eos_replay import classify, replay  # noqa: E402

THRESHOLD = -1.0  # diagnose receipt convention


def head(name):
    z = np.load(HERE / f"{name}.npz")
    return z["W"].astype(np.float64), z["b"].astype(np.float64)


def run_arm(dumpdir, items_path, heads):
    idx = [json.loads(l) for l in open(dumpdir / "dump_index.jsonl")]
    items = {}
    for l in open(items_path):
        r = json.loads(l)
        items[r["id"].split("|")[1]] = r
    out = {}
    agree = {}
    for hi, (hname, (W, b)) in enumerate(heads.items()):
        counts = Counter()
        maxdiff = 0.0
        agree_n = 0
        for i, row in enumerate(idx):
            fn = row["filename"]
            it = items.get(fn)
            if it is None or it.get("end_min") is None:
                continue
            z = np.load(dumpdir / "dump" / f"{i:05d}.npz")
            states, logits_stored = z["z"].astype(np.float64), z["logit"].astype(np.float64)
            logits = (states @ W.T).reshape(-1) + b[0]
            if hi == 0:
                maxdiff = max(maxdiff, float(np.max(np.abs(logits - logits_stored[:len(logits)]))))
            r = replay(it, THRESHOLD, countdown=1, logits=list(logits))
            cls = classify(r["frames"], r["fired"], it["end_min"], it["end_max"])
            counts[cls] += 1
            if cls in ("early", "empty"):
                agree_n += 1
        judged = sum(counts[c] for c in ("early", "empty", "good", "late"))
        out[hname] = {"judged": judged, "premature": counts["early"] + counts["empty"],
                      "premature_rate": (counts["early"] + counts["empty"]) / judged if judged else None,
                      "counts": dict(counts), "max_recon_diff": maxdiff if hi == 0 else None}
    return out


if __name__ == "__main__":
    res = {
        "R1_states": run_arm(HERE / "dump_R1", HERE / "R1" / "items.jsonl",
                             {"r1s11_child": head("r1s11"), "parent11": head("parent11")}),
        "D3A3000_states": run_arm(HERE / "dump_D3A3000", HERE / "D3A3000" / "items.jsonl",
                                  {"d3a3000_child": head("d3a3000"), "parent23": head("parent23")}),
    }
    (HERE / "e3_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
