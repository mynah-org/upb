#!/usr/bin/env python3
"""Pre-registered selection of the wave-2 training recipe from the wave-1 evaluations (rule fixed 2026-12-09,
before any wave-1 result existed).

For every wave-1 arm, its LAST evaluated step, both weight sets (raw, EMA) and both guidance settings
(cfg 1, cfg 2), true-language condition:
  score = mean phone error rate over the languages whose real-speech floor passed in EVERY evaluation read;
  a setting is admissible when cap_rate + empty_rate <= 0.05.
The arm with the lowest admissible score wins; arms within 0.01 of the best are tied and the earliest in
ORDER wins (fewest changes from the historical recipe first). The winning (weights, cfg) becomes the default
readout setting of wave 2. With no admissible arm the fallback is `old_drop` (contract repair only).

The peer machine's evaluations are fetched over ssh; if they are still missing after --wait-s the selection is
made from the local arms and marked PARTIAL.

usage: select_recipe.py RUNS_DIR PEER_HOST OUT.json [--wait-s N]
"""
import json
import subprocess
import sys
import time
from pathlib import Path

RUNS, PEER, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
WAIT = float(sys.argv[sys.argv.index("--wait-s") + 1]) if "--wait-s" in sys.argv else 10800.0
ORDER = ["W1-DROP", "W1-DROPFBM", "W1-R9", "W1-REPRO"]
LAST = {"W1-DROP": 4000, "W1-DROPFBM": 4000, "W1-REPRO": 4000, "W1-R9": 2000}
RECIPE = {
    "W1-REPRO": "--batch-size 8 --flow-batch-multiplier 1 --lr-backbone 1e-5 --lr-encoder 5e-4 --lr-min-ratio 1 --weight-decay 0 --text-dropout 0 --voice-dropout 0 --recipe old_nodrop",
    "W1-DROP": "--batch-size 8 --flow-batch-multiplier 1 --lr-backbone 1e-5 --lr-encoder 5e-4 --lr-min-ratio 1 --weight-decay 0 --recipe old_drop",
    "W1-DROPFBM": "--batch-size 8 --flow-batch-multiplier 4 --lr-backbone 1e-5 --lr-encoder 5e-4 --lr-min-ratio 1 --weight-decay 0 --recipe old_drop_fbm4",
    "W1-R9": "--batch-size 16 --flow-batch-multiplier 4 --lr-backbone 5e-5 --lr-encoder 5e-4 --lr-min-ratio 0.1 --weight-decay 0.01 --recipe r9",
}
PEER_DIR = RUNS.parent / "peer_runs"


def have(base: Path, arm: str) -> bool:
    return all((base / arm / f"eval_{LAST[arm]:06d}_{w}" / "recognition.json").exists() for w in ("raw", "ema"))


def fetch() -> None:
    PEER_DIR.mkdir(exist_ok=True)
    subprocess.run(["rsync", "-a", "--prune-empty-dirs", "--include=*/", "--include=recognition.json",
                    "--include=gen/results.json", "--include=progress.jsonl", "--include=config.json",
                    "--exclude=*", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=10", f"{PEER}:{RUNS}/", f"{PEER_DIR}/"],
                   check=False, capture_output=True)


def peer_selection():
    """A selection already written by the peer is adopted, so both machines train wave 2 with one recipe."""
    got = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", PEER, f"cat {OUT}"],
                         capture_output=True, text=True)
    try:
        sel = json.loads(got.stdout)
        return sel if sel.get("status") in ("SELECTED", "SELECTED_PARTIAL", "FALLBACK") else None
    except Exception:
        return None


def adopt(sel) -> None:
    sel["adopted_from_peer"] = PEER
    OUT.write_text(json.dumps(sel, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({"status": sel["status"], "selected_arm": sel["selected_arm"], "adopted_from_peer": PEER}))
    raise SystemExit(0)


if OUT.exists():
    raise SystemExit(f"{OUT} exists: refusing to overwrite a selection")
deadline = time.time() + WAIT
while True:
    if (sel := peer_selection()) is not None:
        adopt(sel)
    fetch()
    where = {a: (RUNS if have(RUNS, a) else PEER_DIR if have(PEER_DIR, a) else None) for a in ORDER}
    if all(where.values()) or time.time() > deadline:
        break
    time.sleep(300)

rows, valid_sets = [], []
for arm, base in where.items():
    if base is None:
        continue
    for w in ("raw", "ema"):
        d = base / arm / f"eval_{LAST[arm]:06d}_{w}"
        gen, rec = json.loads((d / "gen" / "results.json").read_text()), json.loads((d / "recognition.json").read_text())
        valid_sets.append({lg for lg, ok in rec["valid_languages"].items() if ok})
        for cfg in ("1", "2"):
            cond = f"upb_true_cfg{cfg}"
            per = {k.rsplit("|", 1)[1]: v["per"] for k, v in rec["by_condition_language"].items() if k.rsplit("|", 1)[0] == cond}
            s = gen["summary"][cond]
            rows.append({"arm": arm, "weights": w, "cfg": float(cfg), "per": per, "cap": s["cap_rate"],
                         "empty": s["empty_rate"], "n": s["n"]})
common = sorted(set.intersection(*valid_sets)) if valid_sets else []
for r in rows:
    r["score"] = sum(r["per"][lg] for lg in common) / len(common) if common and all(lg in r["per"] for lg in common) else None
    r["admissible"] = r["score"] is not None and r["cap"] + r["empty"] <= 0.05
best_by_arm = {}
for r in rows:
    if r["admissible"] and (r["arm"] not in best_by_arm or r["score"] < best_by_arm[r["arm"]]["score"]):
        best_by_arm[r["arm"]] = r
if best_by_arm:
    floor = min(r["score"] for r in best_by_arm.values())
    arm = next(a for a in ORDER if a in best_by_arm and best_by_arm[a]["score"] <= floor + 0.01)
    pick = best_by_arm[arm]
    status = "SELECTED" if all(where.values()) else "SELECTED_PARTIAL"
else:
    arm, pick, status = "W1-DROP", {"weights": "raw", "cfg": 2.0, "score": None}, "FALLBACK"
out = {"status": status, "rule": __doc__.split("usage:")[0].strip(), "selected_arm": arm, "recipe_args": RECIPE[arm],
       "batch_size": 16 if arm == "W1-R9" else 8, "weights": pick["weights"], "cfg": pick["cfg"],
       "score": pick["score"], "valid_languages": common, "missing_arms": [a for a, b in where.items() if b is None],
       "cfg2_minus_cfg1": {f"{a}/{w}": next((x["score"] for x in rows if x["arm"] == a and x["weights"] == w and x["cfg"] == 2.0), None)
                           and (next(x["score"] for x in rows if x["arm"] == a and x["weights"] == w and x["cfg"] == 2.0)
                                - next(x["score"] for x in rows if x["arm"] == a and x["weights"] == w and x["cfg"] == 1.0))
                           for a in ORDER for w in ("raw", "ema") if any(x["arm"] == a for x in rows) and common},
       "table": rows}
if (sel := peer_selection()) is not None:
    adopt(sel)
OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
print(json.dumps({k: out[k] for k in ("status", "selected_arm", "weights", "cfg", "score", "valid_languages", "missing_arms", "cfg2_minus_cfg1")}, indent=1))
