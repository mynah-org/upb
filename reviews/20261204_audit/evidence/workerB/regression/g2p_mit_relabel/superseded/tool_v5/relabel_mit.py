"""Relabel zu/yo/ha/lg/rw IPA in a training manifest with the MIT rule tables (labs/phoneme_tts/g2p, main).
usage: relabel_mit.py SRC_DIR OUT_DIR   (reads every *ipa*.jsonl in SRC_DIR, writes the same names in OUT_DIR)"""
import json, sys, os, unicodedata, collections, hashlib
from pathlib import Path
H = Path(__file__).parent; sys.path.insert(0, str(H))
from rule_g2p import load_map, apply_rules
LANGS = ["zu", "yo", "ha", "lg", "rw"]
RULES = {L: load_map((H / "g2p" / f"{L}.csv").read_text(encoding="utf-8")) for L in LANGS}
src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=False)
P = lambda s: "".join(c for c in s if unicodedata.category(c)[0] != "P")
def lang_of(p):
    for L in LANGS:
        if f"/data/{L}/" in p: return L
stats = collections.defaultdict(lambda: collections.Counter()); diffs = collections.defaultdict(collections.Counter)
uniq = collections.defaultdict(set)
for f in sorted(src.glob("*ipa*.jsonl")):
    with open(out / f.name, "w", encoding="utf-8") as fo:
        for line in open(f, encoding="utf-8"):
            r = json.loads(line); L = lang_of(r["path"])
            if L and r.get("transcript_orig"):
                ow, iw = r["transcript_orig"].split(), r["transcript"].split()
                new = [apply_rules(w, RULES[L]) for w in ow]
                # keep trailing punctuation the old IPA carried on each word
                newt = " ".join(new)
                first = r["path"] not in uniq[L]; uniq[L].add(r["path"])
                if first and f.name.startswith("train_ipa.jsonl"):
                    s = stats[L]; s["rows"] += 1
                    if len(ow) == len(iw):
                        for a, b in zip(new, iw):
                            s["words"] += 1
                            if P(a) == P(unicodedata.normalize("NFC", b)): s["same"] += 1
                            else: diffs[L][(P(b), P(a))] += 1
                    else: s["wordcount_mismatch"] += 1
                    s["sent_same"] += P(newt).replace(" ", "") == P(unicodedata.normalize("NFC", r["transcript"])).replace(" ", "")
                r["transcript_prev"] = r["transcript"]; r["transcript"] = newt; r["g2p"] = "mit_rule_tables"
                if isinstance(r.get("words"), list) and len(r["words"]) == len(new):
                    r["words"] = [dict(w, word=n) for w, n in zip(r["words"], new)]
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
rep = {L: {**stats[L], "word_agreement": round(stats[L]["same"] / max(1, stats[L]["words"]), 5),
           "sentence_identical": round(stats[L]["sent_same"] / max(1, stats[L]["rows"]), 4),
           "top_diffs": [[a, b, n] for (a, b), n in diffs[L].most_common(15)]} for L in LANGS}
rep["tables_commit"] = (H / "MAIN_COMMIT").read_text().strip()
rep["tables_sha256"] = {L: hashlib.sha256((H / "g2p" / f"{L}.csv").read_bytes()).hexdigest()[:16] for L in LANGS}
json.dump(rep, open(out / "RELABEL_REPORT.json", "w"), ensure_ascii=False, indent=1)
for L in LANGS: print(L, {k: rep[L][k] for k in ("rows", "words", "word_agreement", "sentence_identical", "wordcount_mismatch") if k in rep[L]})
print("RELABEL_DONE")
