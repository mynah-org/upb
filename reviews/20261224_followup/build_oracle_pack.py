"""Blind A/B pack for ES human-oracle (baseline stop vs K40-suppressed).

For each early-stop item (duration_ratio < 0.8 in the prevalence eval):
two blind comparisons are emitted with randomised side:
  base_vs_k40 : baseline wav vs oracle-K40 wav ("which completes the text?")
~20% of items duplicated with independent side randomisation (intra-rater
reliability). Files copied under opaque IDs; KEY.json kept from raters.

usage: build_oracle_pack.py OUT_DIR ORACLE_RESULTS_JSON PREVALENCE_RESULTS_JSON WAV_DIR
"""
import hashlib
import html as html_mod
import json
import os
import random
import shutil
import sys

out_dir, oracle_results, prev_results, wav_dir = sys.argv[1:5]
seed = 20261224
if "--seed" in sys.argv:
    seed = int(sys.argv[sys.argv.index("--seed") + 1])
rng = random.Random(seed)

prev = json.load(open(prev_results))
early = {}
for r in prev["records"]:
    if (r.get("duration_ratio") or 1.0) < 0.8:
        assert r["filename"] not in early, f"duplicate prevalence record {r['filename']}"
        early[r["filename"]] = r
ora = json.load(open(oracle_results))
recs = {}
for r in ora["records"]:
    if r["filename"] in early:
        assert r["filename"] not in recs, f"duplicate oracle record {r['filename']}"
        recs[r["filename"]] = r

wav_out = os.path.join(out_dir, "wav")
os.makedirs(wav_out, exist_ok=True)
key, items, missing, skipped = {}, [], [], []
counter = [0]


def emit_pair(filename, tag):
    r = recs.get(filename)
    if r is None or "40" not in (r.get("oracle_outputs") or {}):
        missing.append(filename)
        return
    fc = r.get("oracle_first_cross")
    k40_frames = r["oracle_outputs"]["40"]["frames"]
    if fc is None or k40_frames <= fc:
        skipped.append({"filename": filename, "tag": tag,
                        "reason": "no_crossing_or_k40_not_longer"})
        return
    base_rel = r["wav_file"]
    k40_rel = r["oracle_outputs"]["40"]["wav_file"]
    sides = [("base", base_rel), ("k40", k40_rel)]
    rng.shuffle(sides)
    entry = {}
    pair_id = f"pair{counter[0]:03d}"
    counter[0] += 1
    for pos_name, (cond_name, rel) in zip(("left", "right"), sides):
        src = os.path.join(wav_dir, rel)
        if not os.path.exists(src):
            missing.append(src)
            return
        digest = hashlib.sha256(f"{seed}:{pair_id}:{pos_name}".encode()).hexdigest()[:10]
        dst_name = f"{pair_id}_{pos_name}_{digest}.wav"
        shutil.copy2(src, os.path.join(wav_out, dst_name))
        entry[pos_name] = dst_name
        entry[f"cond_{pos_name}"] = cond_name
    key[pair_id] = {"filename": filename, "tag": tag,
                    "duration_ratio": early[filename].get("duration_ratio"),
                    "first_cross": fc, **entry}
    items.append({"pair_id": pair_id, "ipa": r.get("ipa"),
                  "left": entry["left"], "right": entry["right"]})


names = sorted(early)
dup = set(rng.sample(names, k=max(1, round(0.2 * len(names))))) if names else set()
for fn in names:
    emit_pair(fn, "main")
    if fn in dup:
        emit_pair(fn, "dup")
if missing:
    print(json.dumps({"error": "missing inputs, pack incomplete", "missing": missing}))
    sys.exit(2)
rng.shuffle(items)  # duplicates not adjacent to their main pair by construction order
html = ["<!doctype html><meta charset=utf-8><title>ES oracle blind A/B</title>",
        "<h1>ES EOS-oracle: baseline stop vs +40-frame suppression</h1>",
        "<p>Per pair: which side completes the IPA text intelligibly? "
        "(left / right / neither). IPA shown; duplicates included blindly.</p>"]
for it in items:
    html.append(f"<h3>{it['pair_id']}</h3><p>IPA: {html_mod.escape(str(it['ipa']))}</p>")
    for side in ("left", "right"):
        html.append(f"<p>{side}: <audio controls src='wav/{it[side]}'></audio></p>")
html.append("<p>Score with KEY.json after rating all pairs.</p>")
open(os.path.join(out_dir, "index.html"), "w").write("\n".join(html))
key_out = os.path.join(os.path.dirname(os.path.abspath(out_dir)),
                        "KEY_" + os.path.basename(os.path.abspath(out_dir)) + ".json")
json.dump(key, open(key_out, "w"), indent=1)
json.dump({"pairs": len(names), "comparisons": len(items), "skipped": skipped,
           "seed": seed, "key_out": key_out},
          open(os.path.join(out_dir, "pack_info.json"), "w"), indent=1)
print(json.dumps({"pairs": len(names), "comparisons": len(items),
                  "skipped": skipped, "key_out": key_out}))
