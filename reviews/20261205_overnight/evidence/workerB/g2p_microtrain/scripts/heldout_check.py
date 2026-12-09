#!/usr/bin/env python3
"""Are the evaluation sentences held out from training? (CPU, read-only)

    heldout_check.py --manifest TRAIN_ipa.jsonl --texts texts_af.json [--texts ...] --out REPORT.json

Per language: evaluation texts whose normalised form (lower case, letters and spaces only) equals a training
transcript_orig; real prompt recordings (`real`) whose path is a training row; and the FLEURS speaker question:
FLEURS publishes no speaker id, so speaker-disjointness is NOT VERIFIED (reported, never assumed). Exit 1 if a
sentence or a recording overlaps.
"""
import argparse, collections, json, re, sys, unicodedata

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True); ap.add_argument("--texts", action="append", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
norm = lambda s: re.sub(r"\s+", " ", "".join(c for c in unicodedata.normalize("NFC", s).lower()
                                             if unicodedata.category(c)[0] in "LM" or c.isspace())).strip()
train_txt, train_paths = collections.defaultdict(set), set()
for line in open(a.manifest, encoding="utf-8"):
    r = json.loads(line)
    p = r["path"].split("/data/"); L = p[1].split("/")[0].split(".")[0] if len(p) > 1 else "?"
    train_paths.add(r["path"])
    if r.get("transcript_orig"):
        train_txt[L].add(norm(r["transcript_orig"]))
rep = collections.defaultdict(collections.Counter); ex = []
for t in a.texts:
    for x in json.load(open(t, encoding="utf-8")):
        L = x["lang"]; s = rep[L]; s["items"] += 1
        if norm(x["text"]) in train_txt[L]:
            s["sentence_in_training"] += 1; ex.append(x)
        if x.get("real") and x["real"] in train_paths:
            s["recording_in_training"] += 1; ex.append(x)
bad = sum(v["sentence_in_training"] + v["recording_in_training"] for v in rep.values())
out = {"by_lang": {k: dict(v) for k, v in sorted(rep.items())}, "examples": ex[:20],
       "speaker_disjoint": "NOT VERIFIED (FLEURS has no speaker ids)", "verdict": "FAIL" if bad else "PASS"}
json.dump(out, open(a.out, "x"), ensure_ascii=False, indent=1)
print("HELDOUT", out["verdict"], out["by_lang"], flush=True)
sys.exit(1 if bad else 0)
