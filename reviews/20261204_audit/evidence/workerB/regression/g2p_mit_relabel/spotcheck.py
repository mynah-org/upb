"""20 words per changed G2P rule: spelling, original label, new label. usage: spotcheck.py SRC_TRAIN NEW_TRAIN"""
import json, sys, re, hashlib, unicodedata
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "tool")); import ipa_words as IW
RULES = [("zu", "b (not bh/mb)", r"(?<![m])b(?!h)"), ("zu", "ng (non-click)", r"ng(?![cqx])"), ("zu", "x click", r"x"),
 ("zu", "mbh", r"mbh"), ("xh", "b (not bh/mb)", r"(?<![m])b(?!h)"), ("xh", "ng (non-click)", r"ng(?![cqx])"),
 ("xh", "nty/ndy", r"nt?yh?|ndy"), ("xh", "mbh", r"mbh"), ("sn", "mb", r"mb"), ("sn", "nd", r"nd"), ("sn", "ng", r"ng(?!')"),
 ("rw", "sh", r"sh(?!w)"), ("rw", "nk", r"nk"), ("rw", "ng", r"ng"), ("rw", "mb", r"mb"), ("lg", "nny", r"nny"),
 ("ha", "ts", r"ts"), ("ha", "'y", r"['’‘ʼ]y"), ("sw", "nk", r"nk"), ("sw", "class m + voiced", r"^m[jgdz]"),
 ("am", "ጸ/ፀ series", r"[ጸ-ጿፀ-ፆ]"), ("am", "ሏ", r"ሏ"), ("yo", "prevocalic n", r"n(?=[aeiouáàāéèēíìīóòōúùūẹọ])"),
 ("yo", "tone + nasal vowel", r"[áàíìúù]n(?![aeiouáàíìóòúùẹọ])|[ẹọ][́̀]n(?![aeiouáàíìóòúùẹọ])")]
src, new = sys.argv[1], sys.argv[2]
def lang(p):
    parts = p.split("/data/"); return parts[1].split("/")[0].split(".")[0] if len(parts) > 1 else None
newby = {}
for line in open(new, encoding="utf-8"):
    r = json.loads(line); newby.setdefault(r["path"], r["transcript"])
pairs = {}
for line in open(src, encoding="utf-8"):
    r = json.loads(line); L = lang(r["path"])
    if not L or not r.get("transcript_orig") or r["path"] not in newby: continue
    ow, old, nw = IW.words_of(r["transcript_orig"], L), r["transcript"].split(), newby[r["path"]].split()
    if not (len(ow) == len(old) == len(nw)): continue
    for a, b, c in zip(ow, old, nw):
        pairs.setdefault(L, {}).setdefault(unicodedata.normalize("NFC", a.lower()), (b, c))
for L, name, rx in RULES:
    hits = sorted((w for w in pairs.get(L, {}) if re.search(rx, w)), key=lambda w: hashlib.md5(w.encode()).hexdigest())
    ch = sum(1 for w in hits if pairs[L][w][0].replace("ˈ", "") != pairs[L][w][1])
    print(f"## {L} {name}: {len(hits)} distinct words match, {ch} changed")
    for w in hits[:20]:
        o, n = pairs[L][w]; print(f"   {w:22} old {o:26} new {n}")
