#!/usr/bin/env python3
"""Relabelled COPIES of the Kabyle / Arabic manifests with the v2 donor G2Ps (kab_g2p_v2, ar_g2p_v2). The source
manifests are read only; every output goes to a new directory (exist_ok=False). Rows of other languages are copied
unchanged. A row the v2 G2P rejects is left out and counted. Per manifest: word / utterance agreement with the old
labels and the usable research-contrast tokens (targets with an accepted flag) old vs new.
usage: relabel_kabar_v2.py kab|ar OUT_DIR MANIFEST [MANIFEST ...]"""
import collections, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "kab_acq"), str(HERE.parent / "ar_donor"), str(HERE.parent / "ar_donor/stit_06ba2d8/src")]
from stit.ctc_tail import expected_phones  # noqa: E402
import kab_g2p as K1, kab_g2p_v2 as K2, ar_g2p as A1, ar_g2p_v2 as A2  # noqa: E402

lang, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=False)
KAB_T = set(K1.TARGETS); AR_T = set(A1.TARGETS)
def targets(ipa, flags, L):
    """Counter of usable contrast tokens: target phone and an accepted flag (Kabyle is_target; Arabic flag '')."""
    c = collections.Counter()
    if flags is None:
        return c, False
    for w, fl in zip(ipa.split(), flags):
        ph = expected_phones(w)
        if len(ph) != len(fl):
            return collections.Counter(), False
        for p, f in zip(ph, fl):
            b = p.replace("ː", "")
            if L == "kab" and b in KAB_T and f in ("", "q_voicing"):
                c[b] += 1
            if L == "ar" and b in AR_T and f == "":
                c[b] += 1
    return c, True
def new_label(r):
    if lang == "kab":
        g = K2.text_ipa(r["text"])
        if g is None:
            return None
        return {"ipa": g[0], "ipa_g2p": g[0], "spelling": g[1], "ipa_flags": g[2], "g2p": "kab_g2p_v2",
                "upb_feature_version": K2.UPB_FEATURE_VERSION}
    g = A2.sentence(r["text"])
    if g is None:
        return {"_reject": A2.reject_reason(r["text"]) or "empty"}
    return {"ipa": g["ipa"], "ipa_g2p": g["ipa"], "spelling": " ".join(g["words"]), "ipa_flags": g["ipa_flags"],
            "vowels": g["vowels"], "n_vowel_guess": g["n_vowel_guess"], "g2p": "ar_g2p_v2", "g2p_mode": g["mode"],
            "article_unresolved": g["article_unresolved"]}
report = {}
for src in sys.argv[3:]:
    src = Path(src); st = collections.Counter(); old_t = collections.Counter(); new_t = collections.Counter()
    rej = collections.Counter(); diffs = collections.Counter()
    with open(out / src.name, "w", encoding="utf-8") as fo:
        for line in open(src, encoding="utf-8"):
            r = json.loads(line)
            if r.get("language") != lang or not r.get("text"):
                st["other_rows"] += 1; fo.write(line); continue
            st["rows"] += 1
            n = new_label(r)
            if n is None or "_reject" in n:
                st["rejected"] += 1; rej[(n or {}).get("_reject", "rejected")] += 1; continue
            ot, ok_o = targets(r["ipa"], r.get("ipa_flags"), lang); nt, ok_n = targets(n["ipa"], n["ipa_flags"], lang)
            st["flags_mismatch_old"] += not ok_o; st["flags_mismatch_new"] += not ok_n
            old_t.update(ot); new_t.update(nt)
            ow, nw = r["ipa"].split(), n["ipa"].split()
            st["same_utt"] += ow == nw
            if len(ow) == len(nw):
                st["words"] += len(nw); st["same_words"] += sum(a == b for a, b in zip(ow, nw))
                diffs.update((a, b) for a, b in zip(ow, nw) if a != b)
            else:
                st["word_count_changed"] += 1
            r2 = dict(r, **{k: v for k, v in n.items()}, ipa_prev=r["ipa"], ipa_flags_prev=r.get("ipa_flags"))
            fo.write(json.dumps(r2, ensure_ascii=False) + "\n"); st["kept"] += 1
    report[src.name] = {"source": str(src), **st, "word_agreement": round(st["same_words"] / max(1, st["words"]), 4),
                        "utt_agreement": round(st["same_utt"] / max(1, st["rows"]), 4), "rejected_by_reason": dict(rej),
                        "usable_targets_old": dict(old_t), "usable_targets_new": dict(new_t),
                        "top_diffs": [[a, b, k] for (a, b), k in diffs.most_common(15)]}
    print(src.name, json.dumps({k: v for k, v in report[src.name].items() if k != "top_diffs"}, ensure_ascii=False), flush=True)
(out / "RELABEL_V2_REPORT.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("RELABEL_V2_DONE")
