#!/usr/bin/env python3
"""Which donor rows does a segment exclusion remove under trainer revision 6 and under the held revision 7? (CPU, pure
Python: no torch, no audio.) Evidence for the feature-equality contract of revision 7 on the manifests in use; it
deploys nothing.

Each side runs with ITS OWN `upbn` package on the path (they cannot share a process):
  PYTHONPATH=<tree of main>          rev7_exclusion_evidence.py side rev6 MANIFEST LANG CPE_CONFIG.json OUT.json  X Y ...
  PYTHONPATH=<export of trainer-rev7> rev7_exclusion_evidence.py side rev7 MANIFEST LANG CPE_CONFIG.json OUT.json  'X*' 'Y*' ...
  rev7_exclusion_evidence.py compare REV6.json REV7.json OUT.json
side rev6: the trainer's own lines (upbn/acquire3.py): a row goes when a token's stress-stripped text, with the long
           mark removed, equals an item's normalised key.
side rev7: upbn/argcheck.py of the branch: exclusion_sets + row_exclusion (items `X*` = every length, what a bare item
           meant up to revision 6); per removed row the reason (segment / doubled / unreadable) and the token strings
           that matched by feature-vector equality.
compare:   counts, rows removed by one side only (with their tokens), every distinct token spelling that revision 7
           matched, and the reasons' partition. CPE_CONFIG.json: the encoder configuration of the parent (its `stress`
           setting; e.g. the release's cpe_config.json): both sides use the trainer's own segmenter."""
import hashlib
import json
import sys


def segmenter(v2, cfg_path):
    """The trainer's segmenter: exactly what `EncoderConfig.segmenter` builds from the encoder configuration
    (upbn/encoder.py: SegmenterConfig(stress=<the configuration's stress>, feature_version=2))."""
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    return v2.SegmenterConfig(stress=cfg["stress"], feature_version=2), {"stress": cfg["stress"], "feature_version": 2}


def side(argv):
    which, manifest, lang, cfg_path, out, items = argv[0], argv[1], argv[2], argv[3], argv[4], argv[5:]
    from upbn import phonetics_v2 as v2
    seg_cfg, seg_raw = segmenter(v2, cfg_path)
    rows = [json.loads(line) for line in open(manifest, encoding="utf-8") if line.strip()]
    rows = [r for r in rows if str(r.get("language")) == lang]
    removed = {}
    if which == "rev6":
        excl = {v2.base_segment_key(v2.normalize_ipa(s.strip(), seg_cfg)) for s in items}
        for r in rows:
            hit = sorted({t.text for t in v2.segment_utterance(r["ipa"], seg_cfg) if v2.base_segment_key(t.text).replace("ː", "") in excl})
            if hit:
                removed[str(r["filename"])] = {"reason": "segment", "tokens": hit}
    elif which == "rev7":
        from upbn import argcheck
        sets = argcheck.exclusion_sets(",".join(items), seg_cfg)
        for r in rows:
            toks = [t.text for t in v2.segment_utterance(r["ipa"], seg_cfg)]
            why = argcheck.row_exclusion(toks, sets)
            if why:
                hit = sorted({t for t in toks if not argcheck._is_filler(t) and not argcheck.unreadable(t) and argcheck.token_excluded(t, sets)})
                bad = sorted({t for t in toks if not argcheck._is_filler(t) and argcheck.unreadable(t)})
                removed[str(r["filename"])] = {"reason": why, "tokens": hit, "unreadable_tokens": bad}
    else:
        raise SystemExit("side: rev6 or rev7")
    import upbn
    res = {"schema": "upb-exclusion-evidence/1", "side": which, "items": items, "language": lang, "rows_of_the_language": len(rows),
           "manifest_sha256": hashlib.sha256(open(manifest, "rb").read()).hexdigest(), "segmenter": seg_raw,
           "package": upbn.__path__[0] if hasattr(upbn, "__path__") else None, "removed": removed}
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(which, "rows", len(rows), "removed", len(removed))
    return 0


def compare(argv):
    a, b = json.load(open(argv[0], encoding="utf-8")), json.load(open(argv[1], encoding="utf-8"))
    if (a["side"], b["side"]) != ("rev6", "rev7") or a["manifest_sha256"] != b["manifest_sha256"] or a["language"] != b["language"]:
        raise SystemExit("compare needs a rev6 and a rev7 record of the same manifest and language")
    ra, rb = a["removed"], b["removed"]
    only6, only7 = sorted(set(ra) - set(rb)), sorted(set(rb) - set(ra))
    spell, reasons = {}, {}
    for r in rb.values():
        reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
        for t in r["tokens"]:
            spell[t] = spell.get(t, 0) + 1
    spell6 = {}
    for r in ra.values():
        for t in r["tokens"]:
            spell6[t] = spell6.get(t, 0) + 1
    res = {"schema": "upb-exclusion-comparison/1", "manifest_sha256": a["manifest_sha256"], "language": a["language"], "rows_of_the_language": a["rows_of_the_language"],
           "items_rev6": a["items"], "items_rev7": b["items"], "removed_rev6": len(ra), "removed_rev7": len(rb), "same_rows": not only6 and not only7,
           "only_rev6": {k: ra[k] for k in only6[:50]}, "only_rev7": {k: rb[k] for k in only7[:50]}, "only_rev6_count": len(only6), "only_rev7_count": len(only7),
           "rev7_reasons": reasons, "token_spellings_matched_rev7": dict(sorted(spell.items(), key=lambda kv: -kv[1])),
           "token_spellings_matched_rev6": dict(sorted(spell6.items(), key=lambda kv: -kv[1])),
           "spellings_rev7_matches_and_rev6_does_not": sorted(set(spell) - set(spell6))}
    json.dump(res, open(argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: res[k] for k in ("removed_rev6", "removed_rev7", "same_rows", "only_rev6_count", "only_rev7_count", "rev7_reasons", "spellings_rev7_matches_and_rev6_does_not")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("side", "compare"):
        print(__doc__, file=sys.stderr); raise SystemExit(2)
    raise SystemExit(side(sys.argv[2:]) if sys.argv[1] == "side" else compare(sys.argv[2:]))
