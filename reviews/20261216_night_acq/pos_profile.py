#!/usr/bin/env python3
"""Positional/dedup checks on IPA labels (manifests only, no audio).

Usage: cpu.sh - MODE PATH FILTER
  v3a: duplicates by path; word-final obstruent voicing; doubled consonants
  upb: same on ipa field
Word-final: last segment of each word via STIT segment_word (plain mode);
stripped to base char for voicing class.
"""
import json, sys, collections, re
from stit.segmentation import segment_word, marks

def base(seg):
    return seg[0] if seg else seg

def main():
    mode, path, filt = sys.argv[1], sys.argv[2], sys.argv[3]
    rows = []
    for line in open(path, encoding="utf-8"):
        if not line.strip(): continue
        r = json.loads(line)
        if mode == "v3a":
            if filt not in r.get("path", ""): continue
            rows.append((r["path"], r.get("transcript", "")))
        else:
            if filt != "-" and r.get("language") != filt: continue
            rows.append((r.get("audio", ""), r.get("ipa", "")))
    out = {"mode": mode, "filter": filt, "rows": len(rows)}
    pc = collections.Counter(p for p, _ in rows)
    dups = {p: n for p, n in pc.items() if n > 1}
    out["unique_paths"] = len(pc)
    out["dup_paths"] = len(dups)
    out["dup_extra_rows"] = sum(n - 1 for n in dups.values())
    out["dup_examples"] = list(dups.items())[:5]
    final = collections.Counter()
    doubled = collections.Counter()
    total_words = 0
    for _, ipa in rows:
        for w in ipa.split():
            segs = [s for s in segment_word(w) if s not in ("ˈ", "ˌ")]
            if not segs: continue
            total_words += 1
            final[base(segs[-1])] += 1
            clean = w.replace("ˈ", "").replace("ˌ", "")
            for m in re.finditer(r"([bcdfghklmnprstvzʃʒç])\1", clean):
                doubled[m.group(0)] += 1
    out["words"] = total_words
    out["word_final_base_top"] = final.most_common(25)
    out["word_final_obstruents"] = {c: final.get(c, 0) for c in "ptkbdgfsʃzʒxçv"}
    out["doubled_consonant_pairs"] = doubled.most_common(20)
    print(json.dumps(out, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
