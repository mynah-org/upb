#!/usr/bin/env python3
"""Structural checks of the two arms' labels (CPU, read-only): serving parity, segmenter unknowns, feature-v2
collisions, tokenizer rows the NEW labels need that the OLD labels never trained.

    label_checks.py --old OLD_train_ipa.jsonl --new NEW_train_ipa.jsonl --code CODE_SNAPSHOT --upb UPB_TOOL_DIR \
        --tokenizer ipa_sp4000_v3.json --langs zu,xh,sn,yo,ha,lg,rw,sw,am --out REPORT.json

1. Serving parity: the versioned frontend of CODE_SNAPSHOT (hybrid/tts/phonemes/frontend.PhonemeFrontend, "rules",
   g2p_tables v2) on each NEW row's `transcript_orig` must give the row's `transcript` (unique rows; per language the
   share of identical utterances and words). The same with v1 against OLD for the languages OLD labelled with tables
   (xh sn exactly; zu yo ha lg rw were africa-g2p labels, reproduced at ~.998-.9999; sw am were espeak-ng labels:
   reported, not gated).
2. UPB segmenter feature v2: unknown characters in the NEW labels (must be 0).
3. Feature-v2 collision audit: distinct NEW segments of the changed languages that map to the same feature vector
   (each collision listed; a contrast the labels make but the encoder merges).
4. Tokenizer: token ids present in NEW labels of the changed languages and absent from every OLD label (all
   languages): text-table rows the released weights never trained; UNK count.
Verdict: FAIL if the frontend reproduces fewer than 99.9 % of a language's NEW utterances, any unknown segment
character, or an UNK token; WARNING for a residual below 100 % (listed), collisions, or untrained token rows.
"""
import argparse
import collections
import json
import sys
from pathlib import Path


def lang_of(path: str) -> str:
    parts = path.split("/data/")
    return parts[1].split("/")[0].split(".")[0] if len(parts) > 1 else "?"


def unique_rows(path, langs=None):
    seen = set()
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r["path"] in seen:
            continue
        seen.add(r["path"])
        L = lang_of(r["path"])
        if langs is None or L in langs:
            yield L, r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True); ap.add_argument("--new", required=True)
    ap.add_argument("--code", required=True); ap.add_argument("--upb", required=True)
    ap.add_argument("--tokenizer", required=True); ap.add_argument("--langs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    langs = set(a.langs.split(","))
    sys.path.insert(0, a.code); sys.path.insert(0, str(Path(a.code) / "labs" / "phoneme_tts"))
    sys.path.append(a.upb)                              # last: the UPB tool dir has its own ipa_words.py
    from hybrid.tts.phonemes import frontend as PF
    import ipa_words
    import upb_phonetics as U
    assert Path(ipa_words.__file__).resolve().is_relative_to(Path(a.code).resolve()), ipa_words.__file__
    from tokenizers import Tokenizer
    assert Path(PF.__file__).resolve().is_relative_to(Path(a.code).resolve()), PF.__file__
    rep = {"code": a.code, "frontend_file": PF.__file__, "langs": sorted(langs)}

    # 1. serving parity
    fr = {v: PF.PhonemeFrontend({L: "rules" for L in langs}, g2p_tables=v) for v in ("v1", "v2")}
    par = {}
    for arm, path, v in (("NEW", a.new, "v2"), ("OLD", a.old, "v1")):
        st = collections.defaultdict(collections.Counter); ex = collections.defaultdict(list)
        for L, r in unique_rows(path, langs):
            nost = lambda x: x.replace("ˈ", "").replace("ˌ", "")  # noqa: E731 (OLD labels carry espeak stress)
            want = nost(r["transcript"])
            got = nost(fr[v].ipa(r.get("transcript_orig", ""), L))
            s = st[L]; s["utts"] += 1; s["utts_same"] += got == want
            gw, ww = got.split(), want.split()
            if len(gw) == len(ww):
                s["words"] += len(ww); s["words_same"] += sum(x == y for x, y in zip(gw, ww))
            else:
                s["word_count_differs"] += 1
            if got != want and len(ex[L]) < 5:
                ex[L].append({"orth": r.get("transcript_orig", "")[:100], "label": want[:100], "frontend": got[:100]})
        par[arm] = {L: {**dict(s), "utt_agreement": round(s["utts_same"] / max(1, s["utts"]), 5),
                        "word_agreement": round(s["words_same"] / max(1, s["words"]), 5), "examples": ex[L]}
                    for L, s in sorted(st.items())}
    rep["parity"] = par

    # 2 + 3. segmenter unknowns and feature-v2 collisions (NEW labels)
    cfg = U.SegmenterConfig(feature_version=2)
    unk = collections.defaultdict(collections.Counter); segs = collections.defaultdict(collections.Counter)
    for L, r in unique_rows(a.new, langs):
        for t in U.segment_utterance(r["transcript"], cfg):
            p = U._parse_segment(t.text, 2)
            for c in p.unknown:
                unk[L][c] += 1
            segs[L][t.text.replace("ˈ", "").replace("ˌ", "")] += 1
    rep["segmenter_v2_unknown"] = {L: dict(unk[L]) for L in sorted(langs)}
    by_vec = collections.defaultdict(set)
    for L in segs:
        for s in segs[L]:
            by_vec[tuple(U.segment_feature_vector(s, version=2))].add(s)
    rep["feature_v2_collisions"] = sorted(sorted(v) for v in by_vec.values() if len(v) > 1)
    rep["distinct_segments"] = sum(len(v) for v in by_vec.values())

    # 4. tokenizer rows
    tok = Tokenizer.from_file(a.tokenizer)
    unk_id = tok.token_to_id("<unk>")
    old_ids = set()
    for L, r in unique_rows(a.old):
        old_ids.update(tok.encode(r["transcript"]).ids)
    new_only = collections.Counter(); new_unk = 0; where = collections.defaultdict(collections.Counter)
    for L, r in unique_rows(a.new, langs):
        ids = tok.encode(r["transcript"]).ids
        new_unk += sum(1 for i in ids if unk_id is not None and i == unk_id)
        for i in ids:
            if i not in old_ids:
                new_only[i] += 1; where[i][L] += 1
    rep["tokenizer"] = {"file": a.tokenizer, "unk_tokens_in_new": new_unk,
                        "token_ids_new_only": {f"{i}:{tok.id_to_token(i)}": {"count": c, "langs": dict(where[i])}
                                               for i, c in new_only.most_common()}}
    fail = [f"parity NEW {L} {v['utt_agreement']}" for L, v in par["NEW"].items() if v["utt_agreement"] < 0.999]
    resid = [f"parity NEW {L} {v['utt_agreement']} (residual listed in examples)" for L, v in par["NEW"].items()
             if 0.999 <= v["utt_agreement"] < 1.0]
    fail += [f"segmenter v2 unknown {L} {dict(c)}" for L, c in unk.items() if c]
    fail += ["UNK tokens in NEW labels"] if new_unk else []
    warn = resid + (["feature-v2 collisions"] if rep["feature_v2_collisions"] else []) + \
           ([f"{len(new_only)} token rows used only by NEW labels"] if new_only else [])
    rep["verdict"] = "FAIL" if fail else "WARNING" if warn else "PASS"
    rep["reasons"] = fail + warn
    json.dump(rep, open(a.out, "x"), ensure_ascii=False, indent=1)
    for arm in ("NEW", "OLD"):
        print("PARITY", arm, {L: (v["utt_agreement"], v["word_agreement"]) for L, v in par[arm].items()}, flush=True)
    print("SEGMENTER_V2_UNKNOWN", {L: sum(c.values()) for L, c in unk.items()} or 0, "distinct", rep["distinct_segments"],
          "collisions", rep["feature_v2_collisions"], flush=True)
    print("TOKENS_NEW_ONLY", len(new_only), list(rep["tokenizer"]["token_ids_new_only"])[:12], "UNK", new_unk, flush=True)
    print("LABEL_CHECKS", rep["verdict"], rep["reasons"], flush=True)
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
