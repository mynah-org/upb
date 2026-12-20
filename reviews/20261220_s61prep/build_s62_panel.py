#!/usr/bin/env python3
"""Build the section-62 enlarged q panel (CPU, fail-closed).

Run on dgx via cpu.sh:
  build_s62_panel.py HELDOUT_ALL CURRENT_ITEMS_TOKENS OUTDIR

Selection (preregistered in docs/SUPERVISED_TRACK.md section 62 +
Neon #17 addendum):
- Source pool: ar_heldout_all.jsonl (2900 rows / 200 speakers),
  same G2P lineage as the current written heldout pool.
- Eligible item: IPA contains 'q', audio file exists, duration in
  [1.0, 15.0] s (current panel range is inside this; asserted).
- Current 54 panel items (from section-60 probe tokens, q|k marked)
  are locked in first.
- Extension fills by seeded hash-shuffle order (sha256 of filename
  with seed 's62panel-v1'), per-speaker cap 6 items panel-wide.
- Targets: n >= 150 items, G >= 40 speakers; FAIL CLOSED if unmet.
- Receipt: counts, tier composition (written vs other),
  speaker/item hashes, durations. Manifest rows = full heldout rows
  re-dumped verbatim (original JSON objects).
"""
import hashlib
import json
import os
import sys
from collections import Counter

POOL, TOKENS, OUTDIR = sys.argv[1], sys.argv[2], sys.argv[3]
SEED = "s62panel-v1"
CAP = 6
TARGET_N, TARGET_G = 150, 40
DUR_LO, DUR_HI = 1.0, 15.0


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fail(m):
    raise SystemExit(f"FAIL CLOSED: {m}")


pool = [json.loads(l) for l in open(POOL)]
by_fn = {}
for r in pool:
    fn = r["filename"]
    assert fn not in by_fn, f"duplicate filename {fn}"
    by_fn[fn] = r

cur_items = []
seen = set()
for l in open(TOKENS):
    r = json.loads(l)
    if r["pair"] == "q|k" and r["member"] == "marked" and r["item"] not in seen:
        seen.add(r["item"])
        cur_items.append(r["item"])
marked_rows = sum(1 for l in open(TOKENS) if json.loads(l)["pair"] == "q|k" and json.loads(l)["member"] == "marked")
assert marked_rows == 54, f"current marked rows {marked_rows} != 54"
assert len(cur_items) == 34, f"current unique items {len(cur_items)} != 34"
for it in cur_items:
    assert it in by_fn, f"current item {it} not in pool"

def eligible(r):
    if "q" not in r.get("ipa", ""):
        return False
    if not (DUR_LO <= float(r.get("duration", 0)) <= DUR_HI):
        return False
    if not os.path.exists(r["audio"]):
        return False
    return True

for it in cur_items:
    if not eligible(by_fn[it]):
        fail(f"current panel item ineligible under panel rules: {it}")

counts = Counter()
selected = []
for it in cur_items:
    r = by_fn[it]
    selected.append(r)
    counts[r["speaker"]] += 1
assert max(counts.values()) <= CAP, "current panel already exceeds cap"

cand = [r for fn, r in by_fn.items() if fn not in seen and eligible(r)]
cand.sort(key=lambda r: hashlib.sha256(f"{SEED}:{r['filename']}".encode()).hexdigest())
n_written_ext = 0
for r in cand:
    if len(selected) >= TARGET_N and len(counts) >= TARGET_G:
        break
    if counts[r["speaker"]] >= CAP:
        continue
    selected.append(r)
    counts[r["speaker"]] += 1
    if r.get("vowels") == "written":
        n_written_ext += 1

if len(selected) < TARGET_N:
    fail(f"n={len(selected)} < target {TARGET_N}")
if len(counts) < TARGET_G:
    fail(f"G={len(counts)} < target {TARGET_G}")

os.makedirs(OUTDIR, exist_ok=True)
mpath = os.path.join(OUTDIR, "s62_q_panel.jsonl")
with open(mpath, "w") as f:
    for r in selected:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

def tier(r):
    return "written" if r.get("vowels") == "written" else "other"

receipt = {
    "pool": POOL,
    "pool_sha256": sha(POOL),
    "pool_rows": len(pool),
    "seed": SEED,
    "per_speaker_cap": CAP,
    "targets": {"n": TARGET_N, "G": TARGET_G},
    "n_items": len(selected),
    "n_speakers": len(counts),
    "max_per_speaker": max(counts.values()),
    "current_marked_rows": 54,
    "current_unique_items": len(cur_items),
    "extension_items": len(selected) - len(cur_items),
    "extension_written_tier": n_written_ext,
    "tier_counts": dict(Counter(tier(r) for r in selected)),
    "tier_counts_current54": dict(Counter(tier(by_fn[i]) for i in cur_items)),
    "manifest": mpath,
    "manifest_sha256": sha(mpath),
    "selected_filenames_sha256": hashlib.sha256(
        "\n".join(sorted(r["filename"] for r in selected)).encode()).hexdigest(),
    "duration_bounds_s": [DUR_LO, DUR_HI],
}
rpath = os.path.join(OUTDIR, "s62_q_panel.receipt.json")
json.dump(receipt, open(rpath, "w"), indent=1, ensure_ascii=False)
print(json.dumps(receipt, indent=1, ensure_ascii=False))
