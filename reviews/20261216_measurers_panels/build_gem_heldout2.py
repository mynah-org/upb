#!/usr/bin/env python3
"""Held-out Italian gemination panel v2: utterance-disjoint from panel_it_gem (speaker-disjoint impossible: panel covers ~all MLS-it readers; speakers seen, utterances unseen).

Source: dgx2 v3a_train_ipa.jsonl rows with 'mls_itv' in path (same source the
original panel was built from). Excludes every filename and every speaker in
panel_it_gem.jsonl. Selection: intervocalic p/t/k tokens (gem or single)
present, <=3 utterances per speaker, deterministic order, cap N rows.
Output rows keep the panel_it_gem schema (filename/audio/ipa/language/
speaker/half/duration/words) so gem_interval.py consumes them unchanged.
usage: build_gem_heldout.py PANEL_ORIGINAL V3A_TRAIN STIT_SRC OUT.jsonl [MAX_ROWS]
"""
import hashlib, json, sys, unicodedata
from collections import Counter, defaultdict
sys.path.insert(0, sys.argv[3])
from stit.phonetics import segment  # noqa: E402
VOWELS = set("aeiouɛɔɑœɨʊɪɯɐəɘɵɜɞʌɒɘɵ")

def half(spk):
    return int(hashlib.sha256(("identity-calib:" + spk).encode()).hexdigest(), 16) % 2

def base(seg):
    return unicodedata.normalize("NFC", seg.replace("ː", "").replace("ˑ", ""))

def all_cons_tokens(ipa):
    """(j, seg, base_cons, kind) for every consonant token — same shape count_panels emits."""
    out, j = [], 0
    for w in ipa.split():
        for seg in segment(w):
            b = base(seg)
            if not b or b[0] in VOWELS or "̃" in b:
                j += 1
                continue
            out.append({"j": j, "seg": seg, "kind": "gem" if "ː" in seg else "single", "key": b})
            j += 1
    return out

def has_intervocalic_stop(ipa):
    stops = set("ptk")
    for w in ipa.split():
        ph = segment(w)
        for k, seg in enumerate(ph):
            if base(seg) and base(seg)[0] in stops:
                pv = k > 0 and ph[k-1] and ph[k-1][0] in VOWELS
                nv = k + 1 < len(ph) and ph[k+1][0] in VOWELS
                if pv and nv:
                    return True
    return False

panel = [json.loads(l) for l in open(sys.argv[1])]
used_files = {r["filename"] for r in panel}
used_spk = {r["speaker"] for r in panel}
max_rows = int(sys.argv[5]) if len(sys.argv) > 5 else 300
out, per_spk, stats = [], Counter(), Counter()
for line in open(sys.argv[2], encoding="utf-8"):
    if "mls_itv" not in line:
        continue
    r = json.loads(line)
    name = r["path"].rsplit("/", 1)[-1].rsplit(".", 1)[0]
    spk = "it-" + name.split("_")[0]
    if name in used_files:
        stats["excl_file"] += 1; continue
    if spk in used_spk:
        stats["speaker_seen"] += 1  # v2: utterance-disjoint only
    if per_spk[spk] >= 4:
        stats["excl_cap"] += 1; continue
    if not r.get("words") or not has_intervocalic_stop(r["transcript"]):
        stats["excl_no_token_or_words"] += 1; continue
    out.append({"filename": name, "audio": r["path"], "ipa": r["transcript"],
                "language": "it", "speaker": spk, "half": half(spk),
                "duration": r.get("duration"), "words": r["words"],
                "tokens": all_cons_tokens(r["transcript"])})
    per_spk[spk] += 1
    if len(out) >= max_rows:
        break
with open(sys.argv[4], "w", encoding="utf-8") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(json.dumps({"rows": len(out), "speakers": len(per_spk), "stats": dict(stats)}))
