"""Relabel the nine African languages of a manifest with the author's MIT tables through the real pipeline
(ipa_words.RuleG2P: rules + regex rewrites + clean). usage: relabel_all.py SRC_DIR OUT_DIR"""
import json, sys, unicodedata, collections, hashlib
from pathlib import Path
H = Path(__file__).parent; sys.path.insert(0, str(H))
import ipa_words as IW
import upb_phonetics as U
def keep(ch):
    q = U._parse_segment(ch, 2)
    return not q.unknown and "_punct" not in q.flags and unicodedata.category(ch)[0] != "P"
def upb_clean(w):
    return "".join(c for c in unicodedata.normalize("NFC", w) if keep(c))
LANGS = ["zu", "xh", "sn", "yo", "ha", "lg", "rw", "sw", "am"]
be = {L: IW.RuleG2P(L, tables=H / "g2p") for L in LANGS}
src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=False)
S = lambda s: "".join(c for c in unicodedata.normalize("NFC", s) if unicodedata.category(c)[0] != "P" and c not in "ˈˌ")
def lang(p):
    parts = p.split("/data/")
    L = parts[1].split("/")[0].split(".")[0] if len(parts) > 1 else None
    return L if L in be else None
st = collections.defaultdict(collections.Counter); seen = set()
for f in sorted(src.glob("*ipa*.jsonl")):
    with open(out / f.name, "w", encoding="utf-8") as fo:
        for line in open(f, encoding="utf-8"):
            r = json.loads(line); L = lang(r["path"])
            if L and r.get("transcript_orig"):
                ow = IW.words_of(r["transcript_orig"], L); new = [x for x in (upb_clean(w) for w in IW.phonemize_words(be[L], ow, keep_stress=False)) if x]
                old = r["transcript"].split()
                if f.name == "train_ipa.jsonl" and r["path"] not in seen:
                    seen.add(r["path"]); s = st[L]; s["utterances"] += 1
                    if len(old) == len(new):
                        s["words"] += len(new); s["same"] += sum(S(a) == S(b) for a, b in zip(new, old))
                r["transcript_prev"] = r["transcript"]; r["transcript"] = " ".join(new); r["g2p"] = "author_mit_tables"
                if isinstance(r.get("words"), list) and len(r["words"]) == len(new):
                    r["words"] = [dict(w, word=n) for w, n in zip(r["words"], new)]
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
rep = {L: {**st[L], "agreement_with_previous_labels_stress_ignored": round(st[L]["same"] / max(1, st[L]["words"]), 4)} for L in LANGS}
rep["tables_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted((H / "g2p").iterdir())}
json.dump(rep, open(out / "RELABEL_REPORT.json", "w"), ensure_ascii=False, indent=1)
for L in LANGS: print(L, rep[L])
print("RELABEL_DONE")
