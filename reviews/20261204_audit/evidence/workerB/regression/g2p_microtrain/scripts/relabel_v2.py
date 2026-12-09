#!/usr/bin/env python3
"""Twin manifests for the matched micro-training: the original Mixed23 manifest (arm OLD) and the same rows relabelled
with the v2 frontend of a code snapshot (arm NEW), with ONE exclusion list applied to both (CPU, never overwrites).

    relabel_v2.py --src DATA_N --code CODE_SNAPSHOT --upb TOOLS_DIR --out NEW_DIR [--flags PACKS_TOOLS_DIR]
                  [--langs zu,xh,sn,yo,ha,lg,rw,sw,am]

Per unique row of a changed language (word IDs = the tokens the aligner saw, label_words.analyse):
  - every word ID gets an outcome (ok / split / expanded / numeral / empty / invalid); the count of word IDs must
    equal the row's aligned words (else "unaligned");
  - numerals: expanded only where a permissive, verified expander exists (CLDR spellout, `source: cldr`, plain
    integers), else the row is routed out;
  - structure preflight (UP3, ipa_structure.problems) on the NEW labels AND on the OLD labels (stress ignored);
  - UPB segmenter pinned to feature v2 (UP2): unknown characters in the NEW labels;
  - per-word ambiguity flags (`flags.py` of the packs, when given): counted; a flag listed in --exclude-flags (a
    feature-targeted cell uses it) excludes the row from both arms, any other flag is only recorded.
A row is excluded from BOTH arms if any of these fails; every outcome is counted per language against the same
denominator (unique rows; and lines, i.e. sampling weight) and written to REPORT.json with examples. Rows of the
other languages are copied unchanged into both arms. Output: OUT/OLD and OUT/NEW (train_ipa.jsonl,
train_ipa_latents.jsonl, valid_ipa.jsonl, the original latents meta and latents store links), REPORT.json,
EXCLUDED.tsv, SHA256SUMS. Agreement with the old labels is a measurement, not a target.
"""
import argparse
import collections
import hashlib
import json
import os
import re
import sys
import unicodedata
from pathlib import Path


def lang_of(path: str) -> str:
    parts = path.split("/data/")
    return parts[1].split("/")[0].split(".")[0] if len(parts) > 1 else "?"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--code", required=True)
    ap.add_argument("--upb", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--langs", default="zu,xh,sn,yo,ha,lg,rw,sw,am")
    ap.add_argument("--flags", default="", help="the packs' tools dir (flags.py: per-word ambiguity flags)")
    ap.add_argument("--exclude-flags", default="", help="comma list of flags a targeted cell uses: rows excluded")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    if out.exists():
        sys.exit(f"{out} exists: a manifest directory is never overwritten (pick a new name)")
    langs = set(a.langs.split(","))
    code = Path(a.code)
    sys.path.insert(0, str(code)); sys.path.insert(0, str(code / "labs" / "phoneme_tts")); sys.path.append(a.upb)
    import ipa_structure
    import ipa_words as IW
    import label_words as LW
    import upb_phonetics as U
    from hybrid.text import rbnf
    assert Path(IW.__file__).resolve().is_relative_to(code.resolve()), IW.__file__
    cfg = U.SegmenterConfig(feature_version=2)
    assert cfg.feature_version == 2 and U.FEATURE_DIM == len(U.segment_feature_vector("a", version=2))
    flag_fn, excl_flags = None, set(x for x in a.exclude_flags.split(",") if x)
    if a.flags:
        sys.path.insert(0, a.flags)
        import flags as FL                                   # noqa: E402 (the packs' per-word ambiguity flags)
        flag_fn = getattr(FL, "flags")

    def expander(lang):
        p = code / "hybrid" / "text" / "data" / "numbers" / f"{lang}.json"
        if not p.exists() or json.loads(p.read_text()).get("source") != "cldr":
            return None                                      # hand-written, not verified: route numerals out

        def ex(tok, L):
            return rbnf.spell(int(tok), L) if re.fullmatch(r"\d{1,9}", tok) else None
        return ex
    be = {L: IW.RuleG2P(L, version="v2") for L in langs}
    exp = {L: expander(L) for L in langs}
    tables = code / "labs" / "phoneme_tts" / "g2p" / "v2"
    nost = lambda s: s.replace("ˈ", "").replace("ˌ", "")  # noqa: E731

    decided = {}
    st = collections.defaultdict(collections.Counter)
    ex = collections.defaultdict(lambda: collections.defaultdict(list))

    def decide(r):
        L = lang_of(r["path"])
        s = st[L]; s["unique_rows"] += 1
        labels = LW.analyse(r.get("transcript_orig", ""), L, be[L], expand=exp[L])
        for w in labels:
            s["word_" + w.status] += 1
        reasons = []
        if not LW.usable(labels):
            reasons += sorted({"word_" + w.status for w in labels if w.status not in LW.USABLE}) or ["no_words"]
        ws = r.get("words") or []
        if len(labels) != len(ws):
            reasons.append("unaligned")
        new_words = [w.ipa for w in labels]
        old_bad = sorted({q for w in ws for q in ipa_structure.problems(nost(w["word"]))})
        if old_bad:
            reasons.append("old_structure:" + "+".join(old_bad))
        unk = [c for w in new_words for t in U.segment_utterance(w, cfg) for c in U._parse_segment(t.text, 2).unknown]
        if unk:
            reasons.append("upb_v2_unknown")
        fl = []
        if flag_fn:
            for w in labels:
                f = flag_fn(L, w.orth) or []            # packs/tools/flags.py: flags(lang, word)
                fl += list(f)
            for f in set(fl):
                s["rows_flag_" + f] += 1
            if set(fl) & excl_flags:
                reasons.append("flag:" + "+".join(sorted(set(fl) & excl_flags)))
        if reasons:
            s["rows_excluded"] += 1
            for x in reasons:
                s["excl_" + x] += 1
            if len(ex[L][reasons[0]]) < 5:
                ex[L][reasons[0]].append({"orth": r.get("transcript_orig", "")[:160],
                                          "labels": [(w.orth, w.status, w.ipa, w.problems) for w in labels][:40]})
            return None
        s["rows_kept"] += 1
        old = [nost(w["word"]) for w in ws]
        s["words_compared"] += len(old); s["words_same_as_old"] += sum(x == y for x, y in zip(new_words, old))
        nw = [dict(w, word=n) for w, n in zip(ws, new_words)]
        return {"transcript": " ".join(new_words), "words": nw, "g2p": f"v2 {tables}"}

    out.mkdir(parents=True)
    for arm in ("OLD", "NEW"):
        (out / arm).mkdir()
    lines = collections.defaultdict(collections.Counter)
    for name in ("train_ipa.jsonl", "train_ipa_latents.jsonl", "valid_ipa.jsonl"):
        with open(src / name, encoding="utf-8") as fi, open(out / "OLD" / name, "x", encoding="utf-8") as fo, \
                open(out / "NEW" / name, "x", encoding="utf-8") as fn:
            for line in fi:
                r = json.loads(line)
                L = lang_of(r["path"])
                if L not in langs:
                    fo.write(line); fn.write(line); continue
                key = (r["path"], r.get("transcript_orig"))
                if key not in decided:
                    decided[key] = decide(r)
                d = decided[key]
                lines[f"{name}:{L}"]["lines"] += 1
                if d is None:
                    lines[f"{name}:{L}"]["lines_excluded"] += 1
                    continue
                fo.write(line)
                fn.write(json.dumps({**r, **d}, ensure_ascii=False) + "\n")
    for arm in ("OLD", "NEW"):
        os.symlink(os.path.realpath(src / "train_ipa_latents.meta.json"), out / arm / "train_ipa_latents.meta.json")
        for l in ("latents_afr", "latents_eu", "latents_xhsn"):
            if (src / l).exists():
                os.symlink(os.path.realpath(src / l), out / arm / l)
    rep = {"src": str(src), "code": str(code), "code_commit": (code / "COMMIT").read_text().strip()
           if (code / "COMMIT").exists() else "", "tables_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                                                  for p in sorted(tables.iterdir()) if p.is_file()},
           "upb_feature_version": 2, "upb_feature_dim": U.FEATURE_DIM, "flags": a.flags or "NOT AVAILABLE",
           "exclude_flags": sorted(excl_flags), "expanders": {L: bool(exp[L]) for L in sorted(langs)},
           "by_lang": {L: {**dict(st[L]), "agreement_with_old_labels_stress_ignored":
                           round(st[L]["words_same_as_old"] / max(1, st[L]["words_compared"]), 4)}
                       for L in sorted(langs)},
           "lines": {k: dict(v) for k, v in sorted(lines.items())},
           "examples": {L: dict(v) for L, v in ex.items()}}
    json.dump(rep, open(out / "REPORT.json", "x"), ensure_ascii=False, indent=1)
    with open(out / "EXCLUDED.tsv", "x", encoding="utf-8") as f:
        f.write("path\tlang\n")
        for (p, _), d in sorted(decided.items()):
            if d is None:
                f.write(f"{p}\t{lang_of(p)}\n")
    for L in sorted(langs):
        s = st[L]
        print("RELABEL_V2", L, "unique", s["unique_rows"], "kept", s["rows_kept"], "excluded", s["rows_excluded"],
              {k: v for k, v in s.items() if k.startswith(("excl_", "rows_flag_"))},
              "agree_old", rep["by_lang"][L]["agreement_with_old_labels_stress_ignored"], flush=True)
    print("RELABEL_V2_DONE", out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
