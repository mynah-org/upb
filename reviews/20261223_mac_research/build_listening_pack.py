#!/usr/bin/env python3
"""Blind A/B listening pack builder for the 15 PT nasal pairs (sec.69c
fallback measurer of record). Mac/DGX CPU; needs wavs (tonight on DGX):
Gate-0B clean anchors (base/replace_nasal) + A2 cells C9/C1 per pair.

For each pair, two blind comparisons are emitted with randomised side:
  anchor: clean_mod vs clean_host  ("which sounds more nasal?")
  steered: C1 vs C9                ("which sounds more nasal?")
Files are copied under opaque IDs; the key (pair -> {A: source, B:
source}) is written to KEY.json (keep from raters until scoring).
HTML page index.html plays files in-place (open via file://).

usage: build_listening_pack.py OUT_DIR ANCHOR_DIR C9_DIR C1_DIR \
    PAIRS_JSONL [--seed 20261223]
PAIRS_JSONL: lines {"filename": "<pair>__base", "ipa": ...} (panel file);
wav lookup mirrors acoustic_leg.find_wav (<pair>__<side>__*.wav).
"""
import glob
import hashlib
import json
import os
import random
import shutil
import sys


def find_wav(wav_dir, pair, side):
    pats = sorted(glob.glob(os.path.join(wav_dir, f"*__{pair}__{side}__*.wav")))
    return pats[0] if pats else None


def main(argv):
    out_dir, anchor_dir, c9_dir, c1_dir, pairs_path = argv[1:6]
    seed = 20261223
    if "--seed" in argv:
        seed = int(argv[argv.index("--seed") + 1])
    rng = random.Random(seed)
    os.makedirs(out_dir, exist_ok=True)
    ipas = {}
    for line in open(pairs_path):
        if line.strip():
            r = json.loads(line)
            ipas[r["filename"]] = str(r.get("ipa") or "")
    pairs = sorted({fn[:-len("__base")] for fn in ipas if fn.endswith("__base")})
    wav_dir = os.path.join(out_dir, "wav")
    os.makedirs(wav_dir, exist_ok=True)
    key, items, missing = {}, [], []
    for pair in pairs:
        srcs = {
            "clean_host": find_wav(anchor_dir, pair, "base"),
            "clean_mod": find_wav(anchor_dir, pair, "replace_nasal"),
            "C9": find_wav(c9_dir, pair, "base"),
            "C1": find_wav(c1_dir, pair, "base"),
        }
        if any(v is None for v in srcs.values()):
            missing.append({"pair": pair,
                            "missing": [k for k, v in srcs.items() if v is None]})
            continue
        for comp, (sa, sb) in (("anchor", ("clean_mod", "clean_host")),
                               ("steered", ("C1", "C9"))):
            order = [sa, sb]
            rng.shuffle(order)
            entry = {"pair": pair, "comparison": comp, "sides": {}}
            for side_name, src in zip(("A", "B"), order):
                h = hashlib.sha256(open(srcs[src], "rb").read()).hexdigest()[:12]
                dst_name = f"{pair}__{comp}__{side_name}__{h}.wav"
                shutil.copyfile(srcs[src], os.path.join(wav_dir, dst_name))
                entry["sides"][side_name] = {"file": dst_name, "source": src}
            key[f"{pair}|{comp}"] = entry["sides"]
            items.append(entry)
    with open(os.path.join(out_dir, "KEY.json"), "w") as f:
        json.dump({"seed": seed, "comparisons": key, "missing": missing},
                  f, indent=1, ensure_ascii=False)
    rows = []
    for it in items:
        a = it["sides"]["A"]["file"]
        b = it["sides"]["B"]["file"]
        rows.append(
            f'<div class="item"><h3>{it["pair"]} — {it["comparison"]}</h3>'
            f'<p>A: <audio controls src="wav/{a}"></audio></p>'
            f'<p>B: <audio controls src="wav/{b}"></audio></p>'
            f"<p>Which sounds more nasal? "
            f'<label><input type="radio" name="{it["pair"]}|{it["comparison"]}" value="A"> A</label> '
            f'<label><input type="radio" name="{it["pair"]}|{it["comparison"]}" value="B"> B</label> '
            f'<label><input type="radio" name="{it["pair"]}|{it["comparison"]}" value="none">/'
            f"can't tell</label></p></div>")
    html = ("<!DOCTYPE html><meta charset=utf-8><title>PT nasal A/B (blind)</title>"
            "<h1>Which sounds more nasal?</h1>"
            "<p>Answer per pair; \"can't tell\" is a valid answer. "
            "Do not open KEY.json until all answers are recorded.</p>"
            + "\n".join(rows))
    with open(os.path.join(out_dir, "index.html"), "w") as f:
        f.write(html)
    print(json.dumps({"pairs": len(pairs), "comparisons": len(items),
                      "missing": missing}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
