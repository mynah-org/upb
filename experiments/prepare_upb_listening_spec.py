#!/usr/bin/env python3
"""Select a small matched B/C listening pack from saved WAV manifests."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def rows(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def safe(s):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dgx1", required=True, type=Path)
    ap.add_argument("--dgx2", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    c = rows(args.dgx1)
    b = rows(args.dgx2)
    ref = {r["source_filename"]: r for r in c if r["system"] == "real_reference"}
    by = {}
    for r in c + b:
        by[(r["system"], r.get("source_filename"), r.get("condition"), r.get("seed"))] = r
    langs = sorted({r["lang"] for r in c if r["system"] != "real_reference"})
    samples, copies = [], {"dgx1": {}, "dgx2": {}}

    def add_copy(host, source, dest):
        if source:
            copies[host][dest] = source

    for lang in langs:
        candidates = [r for r in c if r["system"] == "C_orig_4K" and r.get("lang") == lang
                      and r.get("condition") == "cpe_true_lang" and r.get("seed") == 11]
        if not candidates:
            continue
        base = candidates[0]
        fn = base["source_filename"]
        key = f"{lang}_{safe(fn)}"
        rr = ref.get(fn)
        variants = []
        for system, host in [("B_orig_4K", "dgx2"), ("C_orig_4K", "dgx1"),
                             ("B_lr_cum4K", "dgx2"), ("C_lr_cum4K", "dgx1")]:
            r = by.get((system, fn, "cpe_true_lang", 11))
            if not r:
                continue
            dest = f"audio/{safe(system)}_{key}.wav"
            add_copy(host, r["audio"], dest)
            variants.append({"label": system, "audio": dest, "condition": r["condition"], "seed": r["seed"]})
        ref_dest = f"audio/reference_{key}.wav"
        prompt_dest = f"audio/prompt_{key}.wav"
        if rr:
            add_copy("dgx1", rr["audio"], ref_dest)
        add_copy("dgx1", base.get("voice_prompt"), prompt_dest)
        samples.append({"id": key, "category": "matched_checkpoint", "lang": lang,
                        "filename": fn, "ipa": base.get("ipa"),
                        "orthographic_text": None, "reference": ref_dest,
                        "prompt": prompt_dest, "variants": variants})

    # One explicit failure case, selected from an actually capped original clip.
    capped = next((r for r in b if r["system"] == "B_orig_8K" and r.get("condition") == "cpe_true_lang"
                   and r.get("hit_cap") and r.get("seed") == 11), None)
    if capped:
        fn = capped["source_filename"]
        rr = ref.get(fn)
        key = f"failure_{capped['lang']}_{safe(fn)}"
        variants = []
        for system, host in [("B_orig_8K", "dgx2"), ("C_orig_8K", "dgx1")]:
            r = by.get((system, fn, "cpe_true_lang", 11))
            if r:
                dest = f"audio/{safe(system)}_{key}.wav"
                add_copy(host, r["audio"], dest)
                variants.append({"label": system, "audio": dest, "condition": r["condition"], "seed": r["seed"],
                                 "hit_cap": r.get("hit_cap")})
        ref_dest = f"audio/reference_{key}.wav"
        prompt_dest = f"audio/prompt_{key}.wav"
        if rr: add_copy("dgx1", rr["audio"], ref_dest)
        add_copy("dgx1", capped.get("voice_prompt"), prompt_dest)
        samples.append({"id": key, "category": "failure_case_original_8K", "lang": capped["lang"],
                        "filename": fn, "ipa": capped.get("ipa"), "orthographic_text": None,
                        "reference": ref_dest, "prompt": prompt_dest, "variants": variants})

    spec = {"schema": "upb-native-listening-pack/1", "note": "All audio copied from existing saved artifacts except the separately labelled Italian 4K probe; no training was run.",
            "samples": samples, "copies": copies}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"samples": len(samples), "languages": sorted({s["lang"] for s in samples}),
                      "copies_dgx1": len(copies["dgx1"]), "copies_dgx2": len(copies["dgx2"])}, indent=2))


if __name__ == "__main__":
    main()
