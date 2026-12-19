#!/usr/bin/env python3
"""Probe PT pool segmentation + recogniser vocab for nasal vowels (pure text/vocab, no audio)."""
from __future__ import annotations
import collections, glob, hashlib, json, sys, unicodedata
from pathlib import Path

HOME = Path.home()
sys.path.insert(0, str(HOME / "upb-runtime/stit/8b9631f/src"))
from stit.ctc_tail import expected_phones  # noqa

def half_of(s):
    return int(hashlib.sha256(("identity-calib:" + str(s)).encode()).hexdigest(), 16) % 2

def main():
    pools = {}
    for name in ("R1", "eval"):
        p = HOME / f"upb-runtime/exp/s1/pt_dose/{name}.jsonl"
        pools[name] = [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]
    # vocab
    pat = str(HOME / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*/vocab.json")
    voc_paths = sorted(glob.glob(pat))
    print("vocab_paths", voc_paths)
    vocab = {}
    if voc_paths:
        vocab = json.loads(Path(voc_paths[0]).read_text(encoding="utf-8"))
    print("vocab size", len(vocab))
    # candidate forms: base+tilde in NFC and NFD
    bases = ["a","ɐ","e","ɛ","i","ĩ","o","ɔ","u","y"]
    cand = []
    for b in "aeiouɐɛɔ":
        cand += [b, unicodedata.normalize("NFC", b+"\u0303"), unicodedata.normalize("NFD", b+"\u0303")]
    # also precomposed latin nasal
    cand += list("ãẽĩõũÃ")
    seen=set()
    for c in cand:
        if c in seen: continue
        seen.add(c)
        print(f"vocab candidate {c!r} codepoints={[hex(ord(ch)) for ch in c]} in_vocab={c in vocab} NFC_in={unicodedata.normalize('NFC',c) in vocab} NFD_in={unicodedata.normalize('NFD',c) in vocab}")

    for name, rows in pools.items():
        seg_counts = collections.Counter()
        nasal_by_base_half = collections.Counter()
        plain_by_base_half = collections.Counter()
        speakers = set()
        examples = collections.defaultdict(list)
        segcheck_mismatch = 0; checked=0
        try:
            from stit.phonetics import segment as ph_seg
        except Exception:
            ph_seg = None
        for r in rows:
            speakers.add(str(r.get("speaker","")))
            h = half_of(r.get("speaker",""))
            for w in str(r.get("ipa","")).split():
                ph = expected_phones(w)
                if ph_seg is not None and checked < 2000:
                    checked += 1
                    try:
                        if [unicodedata.normalize("NFC", str(p)) for p in ph_seg(w)] != [unicodedata.normalize("NFC", str(p)) for p in ph]:
                            segcheck_mismatch += 1
                    except Exception:
                        segcheck_mismatch += 1
                for s in ph:
                    s_nfc = unicodedata.normalize("NFC", str(s))
                    s_nfd = unicodedata.normalize("NFD", str(s))
                    seg_counts[s_nfc] += 1
                    if "\u0303" in s_nfd:
                        base = s_nfd[0]
                        nasal_by_base_half[(s_nfc, base, h)] += 1
                        if len(examples[s_nfc]) < 3:
                            examples[s_nfc].append((w, [unicodedata.normalize("NFC",str(p)) for p in ph]))
                    else:
                        # plain vowel single char?
                        if len(s_nfc)==1 and s_nfc in "aeiouɐɛɔɨəɚɘɵʉʊyøœɜ":
                            plain_by_base_half[(s_nfc, h)] += 1
        print(f"\n== {name} rows={len(rows)} speakers={len(speakers)} half0={sum(1 for s in speakers if half_of(s)==0)} half1={sum(1 for s in speakers if half_of(s)==1)} segcheck_checked={checked} mismatch={segcheck_mismatch}")
        print("top segments:", seg_counts.most_common(40))
        print("nasal segments (NFC key, base, half):")
        for k,v in sorted(nasal_by_base_half.items(), key=lambda kv:-kv[1]):
            print(f"  {k[0]!r} cps={[hex(ord(c)) for c in k[0]]} base={k[1]!r} half{k[2]} n={v} in_vocab_NFC={k[0] in vocab} NFD_in_vocab={unicodedata.normalize('NFD',k[0]) in vocab} examples={examples[k[0]]}")
        print("plain vowels by base/half:")
        for k,v in sorted(plain_by_base_half.items()):
            print(f"  {k[0]!r} half{k[1]} n={v} in_vocab={k[0] in vocab}")
        # unmappable check: segments not in vocab (excluding blank/pad keys)
        unmap = {s:c for s,c in seg_counts.items() if s not in vocab}
        print("segments not in vocab (NFC):", sorted(unmap.items(), key=lambda kv:-kv[1])[:40], "total_tokens_unmapped", sum(unmap.values()), "distinct", len(unmap))
        # also NFD unmapped? exporter norm_seg is NFC, vocab lookup NFC seg
        # files containing at least one unmapped segment (NFC exact) -- exporter: tries exact, unlength, equiv; so approx
        files_unmap=0; files_any=0
        for r in rows:
            segs=[]
            for w in str(r.get("ipa","")).split():
                segs += [unicodedata.normalize("NFC",str(p)) for p in expected_phones(w)]
            if any(s not in vocab for s in segs):
                files_unmap+=1
        print(f"files with >=1 NFC-unmapped segment: {files_unmap}/{len(rows)}")

if __name__=="__main__":
    main()
