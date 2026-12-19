#!/usr/bin/env python3
"""Arabic-fitted sˤ|s probe data inventory (pure; reads manifests only, no audio, no recogniser).

Counts label tokens and eligible (OK-flag) sˤ/s tokens per manifest under three segmentations
stit expected_phones (both worker copies tried, method recorded), and speaker overlap between
train manifests and the held-out pools. Output: JSON to stdout + file if OUT given.
usage: arprobe_scounts.py [OUT.json]
"""
from __future__ import annotations
import collections, json, sys
from pathlib import Path

HOME = Path.home()
DONOR = HOME / "disk/ft-audio/ar_donor_20261204/manifests_g2p_v2"
U6SET = HOME / "fable-upb-staging/regression/ar_donor/u6/prereg_set.jsonl"
OK_FLAGS = {"", "q_voicing"}  # kab_probe.OK_FLAGS; s/sˤ are not RULE_TWINS

seg = None
seg_src = None
for cand in (HOME / "stit-integration/src", HOME / "fable-upb-staging/regression/ar_donor/stit_06ba2d8/src"):
    sys.path.insert(0, str(cand))
    try:
        from stit.ctc_tail import expected_phones as ep  # noqa
        seg, seg_src = ep, str(cand)
        break
    except Exception:
        continue

def phones_of(word):
    if seg is not None:
        return seg(word)
    return [word]  # fallback never expected on dgx; recorded via seg_src=None

def scan(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    c = collections.Counter()
    spk_marked, spk_plain, rows_with = set(), set(), 0
    for r in rows:
        flags = r.get("ipa_flags")
        has = False
        for wi, w in enumerate(str(r.get("ipa", "")).split()):
            ph = phones_of(w)
            fl = flags[wi] if flags is not None and wi < len(flags) and len(flags[wi]) == len(ph) else None
            for j, p in enumerate(ph):
                b = p.replace("ː", "")
                if b not in ("sˤ", "s"):
                    continue
                c[f"label_{b}"] += 1
                if fl is not None and fl[j] in OK_FLAGS:
                    c[f"eligible_{b}"] += 1
                    has = True
                    (spk_marked if b == "sˤ" else spk_plain).add(r.get("speaker"))
                elif fl is None:
                    c[f"noflags_{b}"] += 1
        if has:
            rows_with += 1
    return {"rows": len(rows), "speakers": len({r.get("speaker") for r in rows}),
            "label_sˤ": c["label_sˤ"], "label_s": c["label_s"],
            "eligible_sˤ": c["eligible_sˤ"], "eligible_s": c["eligible_s"],
            "noflags_sˤ": c["noflags_sˤ"], "noflags_s": c["noflags_s"],
            "rows_with_eligible": rows_with,
            "speakers_marked_eligible": len(spk_marked), "speakers_plain_eligible": len(spk_plain),
            "_spk_marked": spk_marked, "_spk_plain": spk_plain,
            "_speakers": {r.get("speaker") for r in rows}}

out = {"segmentation": seg_src, "manifests": {}}
scans = {}
for name in ("ar_train_full", "ar_train_k1match", "ar_heldout_all", "ar_eval"):
    s = scan(DONOR / f"{name}.jsonl")
    scans[name] = s
    out["manifests"][name] = {k: v for k, v in s.items() if not k.startswith("_")}
prereg_speakers = {json.loads(l)["speaker"] for l in open(U6SET, encoding="utf-8") if l.strip()}
out["prereg_set_speakers"] = len(prereg_speakers)
for tr in ("ar_train_full", "ar_train_k1match"):
    out[f"overlap_{tr}_vs_heldout_all_speakers"] = len(scans[tr]["_speakers"] & scans["ar_heldout_all"]["_speakers"])
    out[f"overlap_{tr}_vs_preregset_speakers"] = len(scans[tr]["_speakers"] & prereg_speakers)
    out[f"marked_eligible_speakers_{tr}_in_heldout"] = len(scans[tr]["_spk_marked"] & scans["ar_heldout_all"]["_speakers"])
print(json.dumps(out, ensure_ascii=False, indent=1))
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
