#!/usr/bin/env python3
"""Item-level DE decomposition for SEQSTEP3TRIM2 (dgx): top paired diffs vs TRIM/PARENT/S3TRIM."""
import json, sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("nc1mirror")

def load(rel):
    d = json.loads((ROOT / rel).read_text())
    return {(str(i["language"]), str(i["filename"]), str(i.get("seed"))): i for i in d["items"]}

def per(i):
    return i["edits"] / i["ref_len"] if i.get("ref_len") else None

cand = load("SEQSTEP3TRIM2-S11DE-EMA/SEQSTEP3TRIM2-S11DE-EMA_preserve/recognition.json")
for name, rel in [
    ("TRIM", "SEQTRIM-S11DE-EMA/SEQTRIM-S11DE-EMA_preserve/recognition.json"),
    ("PARENT", "DEACQ-S11E500-EMA/DEACQ-S11E500-EMA_preserve/recognition.json"),
    ("S3TRIM", "SEQSTEP3TRIM-S11DE-EMA/SEQSTEP3TRIM-S11DE-EMA_preserve/recognition.json"),
]:
    base = load(rel)
    rows = []
    for k in sorted(set(cand) & set(base)):
        rows.append((per(cand[k]) - per(base[k]), k, per(cand[k]), per(base[k]),
                     cand[k]["edits"], cand[k]["ref_len"], bool(cand[k]["hit_max_frames"]),
                     base[k]["edits"], bool(base[k]["hit_max_frames"])))
    rows.sort(reverse=True)
    print(f"=== vs {name}: mean diff {sum(r[0] for r in rows)/len(rows):+.4f}  top+5 / bottom5")
    for r in rows[:5] + rows[-5:]:
        print(f"  diff {r[0]:+.3f} {r[1]} candPER {r[2]:.3f} basePER {r[3]:.3f} candEdits {r[4]}/{r[5]} capC {r[6]} baseEdits {r[7]} capB {r[8]}")
    # pooled
    ce = sum(cand[k]["edits"] for k in cand); cr = sum(cand[k]["ref_len"] for k in cand)
    be = sum(base[k]["edits"] for k in base); br = sum(base[k]["ref_len"] for k in base)
    print(f"  pooled cand {ce/cr:.4f} ({ce}/{cr}) base {be/br:.4f} ({be}/{br}) pooledDiff {ce/cr-be/br:+.4f}")
    # leave-out sensitivity: remove top-1 diff unit
    rest = rows[1:]
    print(f"  mean diff without top1 unit: {sum(r[0] for r in rest)/len(rest):+.4f}")
    rest2 = [r for r in rows if abs(r[0]) < 0.5]
    print(f"  mean diff excluding |diff|>=0.5 units (n={len(rows)-len(rest2)} excluded): "
          f"{sum(r[0] for r in rest2)/len(rest2):+.4f} (sensitivity only, not a gate form)")
print("=== cand PER distribution top10")
top = sorted(((per(v), k, v["edits"], v["ref_len"], bool(v["hit_max_frames"])) for k, v in cand.items()), reverse=True)[:10]
for t in top:
    print(f"  PER {t[0]:.3f} {t[1]} edits {t[2]}/{t[3]} cap {t[4]}")
