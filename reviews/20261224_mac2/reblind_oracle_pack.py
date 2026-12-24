"""Local re-blind of the delivered ES oracle pack v1 (no network, audio unchanged).

v1 defects (independent review, verdict UNSAFE-TO-USE): wav filenames encode
the condition (_base/_k40) and duplicate tag (_main/_dup); KEY.json sits
inside the pack folder. This script parses the v1 index.html for the
left/right presentation order, renames wavs to opaque hash names, rebuilds
index.html with shuffled pair order, moves the key OUTSIDE the pack folder,
and verifies no leaking strings remain in filenames. Audio bytes unchanged
(rename only). The canonical regeneration path remains the fixed builder
(build_oracle_pack.py) in the next LAN window.

usage: reblind_oracle_pack.py PACK_DIR [--seed 20261224]
"""
import hashlib
import html as html_mod
import json
import os
import random
import re
import sys

pack = sys.argv[1]
seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 20261224
rng = random.Random(seed)
key_old = json.load(open(os.path.join(pack, "KEY.json")))
html_old = open(os.path.join(pack, "index.html")).read()
wav_dir = os.path.join(pack, "wav")

# parse v1 items: <h3>pair_id</h3><p>IPA: ...</p> left/right audio lines
blocks = re.findall(
    r"<h3>([^<]+)</h3>\s*<p>IPA: ([^<]*)</p>\s*"
    r"<p>left: <audio controls src='wav/([^']+)'></audio></p>\s*"
    r"<p>right: <audio controls src='wav/([^']+)'></audio></p>", html_old)
assert blocks, "no pairs parsed from v1 index.html"
file2cond = {}
for pid, e in key_old.items():
    file2cond[e["base"]] = "base"
    file2cond[e["k40"]] = "k40"

new_key, items = {}, []
for idx, (pid_old, ipa, left_old, right_old) in enumerate(blocks):
    pair_id = f"pair{idx:03d}"
    renamed = {}
    conds = {}
    for side, old_name in (("left", left_old), ("right", right_old)):
        conds[side] = file2cond[old_name]
        digest = hashlib.sha256(f"{seed}:{pair_id}:{side}:{old_name}".encode()).hexdigest()[:12]
        new_name = f"{pair_id}_{side}_{digest}.wav"
        src = os.path.join(wav_dir, old_name)
        dst = os.path.join(wav_dir, new_name)
        assert os.path.exists(src), src
        if src != dst:
            os.rename(src, dst)
        renamed[side] = new_name
    src_entry = key_old[pid_old]
    new_key[pair_id] = {
        "filename": src_entry["filename"], "tag": src_entry.get("tag"),
        "duration_ratio": src_entry.get("duration_ratio"),
        "first_cross": src_entry.get("first_cross"),
        "left": renamed["left"], "right": renamed["right"],
        "cond_left": conds["left"], "cond_right": conds["right"],
    }
    items.append({"pair_id": pair_id, "ipa": ipa,
                  "left": renamed["left"], "right": renamed["right"]})

rng.shuffle(items)
lines = ["<!doctype html><meta charset=utf-8><title>ES oracle blind A/B (re-blinded)</title>",
         "<h1>ES EOS-oracle: baseline stop vs +40-frame suppression</h1>",
         "<p>Per pair: which side completes the IPA text intelligibly? "
         "(left / right / neither). Pairs shuffled; duplicates included blindly.</p>"]
for it in items:
    lines.append(f"<h3>{it['pair_id']}</h3><p>IPA: {html_mod.escape(it['ipa'])}</p>")
    for side in ("left", "right"):
        lines.append(f"<p>{side}: <audio controls src='wav/{html_mod.escape(it[side])}'></audio></p>")
lines.append("<p>Score with the KEY file kept OUTSIDE this pack folder.</p>")
open(os.path.join(pack, "index.html"), "w").write("\n".join(lines))

key_out = os.path.join(os.path.dirname(os.path.abspath(pack)),
                       "KEY_" + os.path.basename(os.path.abspath(pack)) + "_v2.json")
json.dump(new_key, open(key_out, "w"), indent=1)
os.remove(os.path.join(pack, "KEY.json"))
json.dump({"comparisons": len(items), "seed": seed, "reblinded": True,
           "note": "v1 filenames leaked condition (_base/_k40); renamed opaquely, audio unchanged"},
          open(os.path.join(pack, "pack_info.json"), "w"), indent=1)
leaks = [f for f in os.listdir(wav_dir)
         if any(t in f for t in ("_base", "_k40", "_main", "_dup"))]
print(json.dumps({"pairs": len(items), "key_out": key_out, "leaking_names": leaks}))
assert not leaks
