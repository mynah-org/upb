#!/usr/bin/env python3
"""Segment-level inventory via STIT pin segmenter (stit.ipa-seg/1).

Usage: PYTHONPATH=$UPB_STIT_CANONICAL cpu.sh - MODE PATH FILTER
  MODE=v3a FILTER=path-substring ; MODE=upb FILTER=language or '-'
Counts segments with stit.segmentation.segment_word, excluding stress marks
(kept attached per contract; SUPRA excluded as in stit.atlas). No audio read.
"""
import json, sys, collections
from stit.segmentation import segment_word

KEYS = ["ʏ","y","ø","œ","ʁ","ɣ","χ","ç","x","ɾ","r","ɻ","ɭ","ʈ","ɖ","ɳ","ʂ",
        "t͡s","d͡ʒ","t͡ʃ","ts","tʃ","dʒ","ʎ","ɲ","ŋ","θ","ð","ʝ","ɣ","β","ʒ","ʃ",
        "ħ","ʕ","q","sˤ","zˤ","tˤ","dˤ","ðˤ","kː","tː","pː","aː","eː","iː","oː","uː","yː","øː",
        "ɛ̃","ɑ̃","ɔ̃","ĩ","ã","õ","ũ","ə","ɐ","ɒ","ʔ","h","ɦ","ʰ","ʼ","ʲ","ʷ","̃"]

def main():
    mode, path, filt = sys.argv[1], sys.argv[2], sys.argv[3]
    cnt = collections.Counter()
    rows = 0
    for line in open(path, encoding="utf-8"):
        if not line.strip(): continue
        r = json.loads(line)
        if mode == "v3a":
            if filt not in r.get("path", ""): continue
            ipa = r.get("transcript", "")
        else:
            if filt != "-" and r.get("language") != filt: continue
            ipa = r.get("ipa", "")
        rows += 1
        for w in ipa.split():
            for s in segment_word(w):
                cnt[s] += 1
    out = {"mode": mode, "filter": filt, "rows": rows,
           "distinct_segments": len(cnt),
           "segments_ge50": sum(1 for v in cnt.values() if v >= 50),
           "segments_ge5": sum(1 for v in cnt.values() if v >= 5),
           "key_counts": {k: cnt.get(k, 0) for k in KEYS},
           "top40": cnt.most_common(40)}
    print(json.dumps(out, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
