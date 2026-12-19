#!/usr/bin/env python3
"""Context stratification of the DE ç|x cell (QUOTABLE incl. codec tier) — pure JSONL, no audio.

Question: is DE ç (acquired in DEACQ-S11@500, cell validated in
reviews/20261217_contrasts/REPORT.md sections 4+6) reproduced only in trained
contexts, or does it generalise compositionally (unseen word types / unseen
contexts)? This script is observational: it stratifies existing exported token
rows (contrast_export.py output, night2 pipeline) by context recomputed from
the manifest IPA with the STIT pin segmentation (stit.ctc_tail.expected_phones,
the same segmentation the exporter used, so the global phone index j matches),
and labels every token with the train-pool (DE R1+R2, filename-deduped)
frequency of its stratum. It makes NO causal-control claim.

Stratum definitions (fixed here, applied identically to train and eval):
  prev_word_class / next_word_class: vowel_front (base in eiyøœɛɪʏæ) /
    vowel_back (aouɑɒɔʊʌɯ) / vowel_other / nasal (m n ɲ ŋ) / other_cons;
    within-word absence is word_start (prev) or word_end (next), NOT "start".
  prev_base / next_base: neighbouring segment with length marks (ː ˑ) stripped.
  position: initial/medial/final = segment index k in its word.
  syllable proxy: "onset" iff the next within-word segment is a vowel, else
    "coda" (next is a consonant or word_end). PROXY ONLY (next-segment rule,
    no syllable parser); nuclei_before = # vowel phones before it in the word.
  geminate_neighbour: within-word prev or next base == token base.
  word_seen_all: the token's word type (IPA word, stress marks ˈˌ removed)
    occurs anywhere in the deduped R1+R2 train manifests.
  word_seen_cx: that word type contains a ç/x token in train.
  word_pos_seen: (word_type, k, seg) occurs in train.
  combined_key: (seg, prev_word_class, next_word_class, position) train count
    binned absent (0) / rare (1-19) / common (>=20).
Judgement: identity_calib one-vs-rest feature replicated verbatim
(log max_post[ç] - log best other symbol in window; pos below the 0.001 floor
=> NO_EVIDENCE, never positive); threshold from calib_de_cx.json.
Rate reading: for seg=ç the judged-positive share is the recall analogue;
for seg=x it is the false-alarm analogue. n_read < 20 => INSUFFICIENT DATA
flag (mirrors the cell's >=20/class/half floor; the rate is still printed).

usage:
  stratify.py de TRAIN.jsonl... --eval-manifest M --exports name=FILE[,name=FILE]
              --calib CAL.json --stit-src DIR --out OUT.json [--tokens-out T.jsonl]
              [--check-manifest OTHER.jsonl]
  stratify.py xling --manifest SYS=M.jsonl --exports name=FILE[,name=FILE]
              --calib CAL.json --stit-src DIR --out OUT.json
  stratify.py count --manifest M.jsonl --segs "ç,x,ʁ,ʃ" --stit-src DIR --out OUT.json
Refuses to overwrite OUT/TOKENS.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
import unicodedata
from pathlib import Path

HOME = Path.home()
NO_EVIDENCE = -1e9
INSUFFICIENT_N = 20

VOWELS = set("aeiouyɑɐɒæɛɜəɘɚɨɪɔøœɵʉʊʌɯɤʏ")
FRONT_VOWELS = set("eiyøœɛɪʏæ")
BACK_VOWELS = set("aouɑɒɔʊʌɯ")
NASAL_CONS = {"m", "n", "ɲ", "ŋ"}


def norm_seg(seg):
    return unicodedata.normalize("NFC", str(seg))


def strip_length(seg):
    return norm_seg(seg).replace("ː", "").replace("ˑ", "")


def base(seg):
    b = strip_length(seg)
    return unicodedata.normalize("NFD", b)[0] if b else ""


def is_vowel(seg):
    if seg is None:
        return False
    if "̃" in unicodedata.normalize("NFD", strip_length(seg)):
        return False
    return base(seg) in VOWELS


def seg_class(seg, end_label):
    if seg is None:
        return end_label
    b = base(seg)
    if b in NASAL_CONS:
        return "nasal"
    if is_vowel(seg):
        if b in FRONT_VOWELS:
            return "vowel_front"
        if b in BACK_VOWELS:
            return "vowel_back"
        return "vowel_other"
    return "other_cons"


def position(k, n):
    return "initial" if k == 0 else "final" if k == n - 1 else "medial"


def word_type(word):
    return word.replace("ˈ", "").replace("ˌ", "")


def plan_tokens(row, phones_by_word, target_segs, word_seen_all=None,
                word_seen_cx=None, word_pos_seen=None):
    """Tokens with seg in target_segs, with full context (pure; segmenter injected)."""
    words = str(row.get("ipa", "")).split()
    flat = []
    for wi, ph in enumerate(phones_by_word):
        for k, p in enumerate(ph):
            flat.append((norm_seg(p), wi, k))
    out = []
    for idx, (seg, wi, k) in enumerate(flat):
        if seg not in target_segs:
            continue
        wph = phones_by_word[wi]
        prev_word = norm_seg(wph[k - 1]) if k > 0 else None
        next_word = norm_seg(wph[k + 1]) if k + 1 < len(wph) else None
        prev_utt = flat[idx - 1][0] if idx > 0 else None
        wt = word_type(words[wi]) if wi < len(words) else ""
        out.append({
            "filename": str(row.get("filename", "")), "speaker": str(row.get("speaker", "")),
            "language": str(row.get("language", "")), "j": idx, "seg": seg,
            "word_index": wi, "k": k, "n_phones_word": len(wph),
            "word": words[wi] if wi < len(words) else "", "word_type": wt,
            "position": position(k, len(wph)),
            "prev_word_seg": prev_word, "next_word_seg": next_word, "prev_utt_seg": prev_utt,
            "prev_base": strip_length(prev_word) if prev_word else None,
            "next_base": strip_length(next_word) if next_word else None,
            "prev_exact": prev_word, "next_exact": next_word,
            "prev_word_class": seg_class(prev_word, "word_start"),
            "next_word_class": seg_class(next_word, "word_end"),
            "prev_utt_class": seg_class(prev_utt, "utt_start"),
            "syllable_proxy": "onset" if is_vowel(next_word) else "coda",
            "nuclei_before_in_word": sum(1 for p in wph[:k] if is_vowel(norm_seg(p))),
            "geminate_neighbour": bool(
                (prev_word is not None and base(prev_word) == base(seg)) or
                (next_word is not None and base(next_word) == base(seg))),
            "word_seen_all": (wt in word_seen_all) if word_seen_all is not None else None,
            "word_seen_cx": (wt in word_seen_cx) if word_seen_cx is not None else None,
            "word_pos_seen": ((wt, k, seg) in word_pos_seen) if word_pos_seen is not None else None,
        })
    return out


DIMS = ["prev_word_class", "prev_base", "next_word_class", "next_base", "position",
        "syllable_proxy", "geminate_neighbour", "word_seen_all", "word_seen_cx",
        "word_pos_seen", "prev_utt_class"]


def feature_one_vs_rest(row, pos=("ç",)):
    mp = row.get("max_post")
    if not isinstance(mp, dict):
        return None
    floor = float(row.get("max_post_floor") or 0.001)
    p = max([float(mp.get(s, 0.0)) for s in pos] + [0.0])
    if p < floor:
        return NO_EVIDENCE
    n = max([float(v) for kk, v in mp.items() if kk not in pos] + [floor])
    return math.log(p) - math.log(n)


def judged_of(feature_value, threshold):
    """None (unread/abstained) stays None -- never counted as judged-negative."""
    return None if feature_value is None else (feature_value >= threshold)


def wilson(k, n, z=1.959964):
    if not n:
        return [None, None]
    phat = k / n
    den = 1 + z * z / n
    c = (phat + z * z / (2 * n)) / den
    h = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def rate_block(toks, threshold):
    """toks: list of dicts with seg and judged (None if unread)."""
    read = [t for t in toks if t.get("judged") is not None]
    k = sum(1 for t in read if t["judged"])
    n = len(read)
    return {"n_selected": len(toks), "n_read": n, "n_unread": len(toks) - n,
            "n_judged_positive": k,
            "rate": round(k / n, 4) if n else None,
            "wilson95": wilson(k, n),
            "insufficient_data": n < INSUFFICIENT_N}


def bin_train(n):
    return "absent_in_train" if n == 0 else "rare_in_train_1_19" if n < 20 else "common_in_train_ge20"


def _import_stit(stit_src):
    cands = [stit_src, os.environ.get("UPB_STIT_PIN_SRC"),
             str(HOME / "upb-runtime/stit/8b9631f/src"), str(HOME / "upb-runtime/stit/current/src")]
    for cand in cands:
        if cand and Path(cand, "stit", "ctc_tail.py").exists():
            sys.path.insert(0, cand)
            from stit.ctc_tail import expected_phones
            import stit
            return expected_phones, str(Path(stit.__file__).resolve())
    raise SystemExit("stit pin not importable: set --stit-src; refusing a fallback segmenter")


def read_jsonl(path):
    return [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]


def dedupe_rows(rows):
    seen, out = set(), []
    dup = 0
    for r in rows:
        fn = str(r.get("filename", ""))
        if fn in seen:
            dup += 1
            continue
        seen.add(fn)
        out.append(r)
    return out, dup


def load_exports(spec):
    out = {}
    for item in spec.split(","):
        name, path = item.split("=", 1)
        rows = {}
        for r in read_jsonl(path):
            rows[(str(r.get("filename", "")), int(r.get("j"))) ] = r
        out[name.strip()] = rows
    return out


def cmd_de(a):
    expected_phones, stit_path = _import_stit(a.stit_src)
    cal = json.loads(Path(a.calib).read_text(encoding="utf-8"))
    threshold = float(cal["threshold"])
    pos = tuple(cal.get("positive_symbols") or ["ç"])

    train_rows, dup = dedupe_rows([r for p in a.train for r in read_jsonl(p)])
    train_speakers = {str(r.get("speaker", "")) for r in train_rows}
    # word inventories first (need two passes over train token plans)
    all_word_types, cx_word_types, pos_seen = set(), set(), set()
    train_tokens = []
    for r in train_rows:
        words = str(r.get("ipa", "")).split()
        all_word_types.update(word_type(w) for w in words)
    for r in train_rows:
        pbw = [expected_phones(w) for w in str(r.get("ipa", "")).split()]
        toks = plan_tokens(r, pbw, {"ç", "x"})
        for t in toks:
            if t["seg"] in ("ç", "x"):
                cx_word_types.add(t["word_type"])
                pos_seen.add((t["word_type"], t["k"], t["seg"]))
        train_tokens.extend(toks)
    # second pass labels so train tokens carry the same flags (for completeness of counts)
    for t in train_tokens:
        t["word_seen_all"] = t["word_type"] in all_word_types
        t["word_seen_cx"] = t["word_type"] in cx_word_types
        t["word_pos_seen"] = (t["word_type"], t["k"], t["seg"]) in pos_seen

    def dim_counts(toks):
        out = {}
        for d in DIMS:
            c = collections.Counter()
            for t in toks:
                c[(t["seg"], str(t.get(d)))] += 1
            out[d] = {f"{s}::{v}": n for (s, v), n in sorted(c.items())}
        return out

    def combined_counts(toks):
        c = collections.Counter()
        for t in toks:
            c[(t["seg"], t["prev_word_class"], t["next_word_class"], t["position"])] += 1
        return c

    train_combined = combined_counts(train_tokens)
    train_by_dim = dim_counts(train_tokens)

    eval_rows = read_jsonl(a.eval_manifest)
    eval_speakers = {str(r.get("speaker", "")) for r in eval_rows}
    # prompt speaker parse: prompt_audio basename first field vs speaker digits
    prompt_match = prompt_mismatch = prompt_noaudio = 0
    mismatch_ex = []
    policy_counts = collections.Counter()
    for r in eval_rows:
        policy_counts[str(r.get("prompt_policy", ""))] += 1
        pa = str(r.get("prompt_audio", ""))
        sp = str(r.get("speaker", ""))
        digits = sp.split("-", 1)[-1]
        if not pa:
            prompt_noaudio += 1
            continue
        first = Path(pa).name.split("_")[0]
        if first == digits:
            prompt_match += 1
        else:
            prompt_mismatch += 1
            if len(mismatch_ex) < 5:
                mismatch_ex.append({"filename": r.get("filename"), "speaker": sp, "prompt_audio": pa})
    prompt_block = {"eval_rows": len(eval_rows), "prompt_speaker_match": prompt_match,
                    "prompt_speaker_mismatch": prompt_mismatch, "no_prompt_audio_field": prompt_noaudio,
                    "mismatch_examples": mismatch_ex,
                    "prompt_policy_counts": dict(sorted(policy_counts.items())),
                    "note": "same-speaker mate prompt by construction for every row; zero variance "
                            "in match status => prompt/speaker dependence NOT identifiable from these gens"}

    check_block = None
    if a.check_manifest:
        other = {str(r.get("filename", "")): str(r.get("ipa", "")) for r in read_jsonl(a.check_manifest)}
        mine = {str(r.get("filename", "")): str(r.get("ipa", "")) for r in eval_rows}
        check_block = {"other": str(a.check_manifest), "mine_files": len(mine), "other_files": len(other),
                       "filename_sets_equal": set(mine) == set(other),
                       "ipa_mismatches": sum(1 for k in mine if k in other and mine[k] != other[k])}

    eval_tokens_base = []
    for r in eval_rows:
        pbw = [expected_phones(w) for w in str(r.get("ipa", "")).split()]
        eval_tokens_base.extend(plan_tokens(r, pbw, {"ç", "x"}, all_word_types, cx_word_types, pos_seen))

    exports = load_exports(a.exports)
    systems = {}
    token_rows_out = []
    for name, exp in exports.items():
        toks = []
        sym_mismatch = 0
        exp_unmatched = 0
        seen_keys = set()
        for t in eval_tokens_base:
            key = (t["filename"], t["j"])
            seen_keys.add(key)
            er = exp.get(key)
            nt = dict(t)
            if er is None:
                nt["judged"] = None
                nt["feature"] = None
                nt["export_status"] = "missing_from_export"
            else:
                if str(er.get("sym", "")) != t["seg"]:
                    sym_mismatch += 1
                f = feature_one_vs_rest(er, pos)
                nt["feature"] = f
                nt["judged"] = judged_of(f, threshold)
                nt["export_status"] = str(er.get("status", ""))
                nt["max_post_c"] = (er.get("max_post") or {}).get("ç") if isinstance(er.get("max_post"), dict) else None
            toks.append(nt)
        exp_unmatched = len(set(exp) - seen_keys)
        # combined-key train bin per token
        for t in toks:
            ck = (t["seg"], t["prev_word_class"], t["next_word_class"], t["position"])
            t["combined_train_n"] = train_combined.get(ck, 0)
            t["combined_train_bin"] = bin_train(t["combined_train_n"])
            t["system"] = name
            token_rows_out.append(t)
        per_dim = {}
        for d in DIMS:
            groups = collections.defaultdict(list)
            for t in toks:
                groups[(t["seg"], str(t.get(d)))].append(t)
            per_dim[d] = {}
            for (seg, val), g in sorted(groups.items()):
                blk = rate_block(g, threshold)
                blk["train_n_same_seg_value"] = train_by_dim[d].get(f"{seg}::{val}", 0)
                blk["train_bin"] = bin_train(blk["train_n_same_seg_value"])
                per_dim[d][f"{seg}::{val}"] = blk
        combined = {}
        groups = collections.defaultdict(list)
        for t in toks:
            groups[(t["seg"], t["prev_word_class"], t["next_word_class"], t["position"])].append(t)
        for kk, g in sorted(groups.items()):
            blk = rate_block(g, threshold)
            blk["train_n"] = train_combined.get(kk, 0)
            blk["train_bin"] = bin_train(blk["train_n"])
            combined["|".join(kk)] = blk
        # crux cross-tab: seg x combined train bin x word_seen_all
        crux = {}
        groups = collections.defaultdict(list)
        for t in toks:
            groups[(t["seg"], t["combined_train_bin"], str(t.get("word_seen_all")))].append(t)
        for kk, g in sorted(groups.items()):
            crux["|".join(kk)] = rate_block(g, threshold)
        # per-speaker (descriptive; text confounded with speaker)
        spk = {}
        groups = collections.defaultdict(list)
        for t in toks:
            if t["seg"] == "ç":
                groups[t["speaker"]].append(t)
        for sname, g in sorted(groups.items()):
            spk[sname] = rate_block(g, threshold)
        systems[name] = {
            "overall": {seg: rate_block([t for t in toks if t["seg"] == seg], threshold) for seg in ("ç", "x")},
            "export_sym_mismatch": sym_mismatch,
            "export_rows_unmatched_to_eval_plan": exp_unmatched,
            "per_dim": per_dim, "combined_key": combined, "crux_seg_x_trainbin_x_wordseen": crux,
            "per_speaker_c_descriptive": spk,
        }

    out = {
        "schema": "upb-cedilla-stratify/1",
        "question": "DE c-cedilla: trained-context reproduction vs context/compositional generalisation (observational strata, no causal claim)",
        "calib": {"name": cal.get("name"), "status": cal.get("status"), "threshold": threshold,
                  "positive_symbols": list(pos), "feature": "log max_post[pos] - log best-other (one-vs-rest); pos<floor => NO_EVIDENCE"},
        "stit_module": stit_path,
        "train": {"pools": [str(p) for p in a.train], "rows_unique": len(train_rows),
                  "rows_duplate_filename_skipped": dup, "speakers_n": len(train_speakers),
                  "tokens": {seg: sum(1 for t in train_tokens if t["seg"] == seg) for seg in ("ç", "x")},
                  "word_types_all_n": len(all_word_types), "word_types_cx_n": len(cx_word_types),
                  "by_dim": train_by_dim,
                  "combined": {"|".join(k): v for k, v in sorted(train_combined.items())}},
        "eval": {"manifest": str(a.eval_manifest), "rows": len(eval_rows),
                 "speakers_n": len(eval_speakers),
                 "speaker_overlap_with_train": sorted(eval_speakers & train_speakers),
                 "speaker_overlap_n": len(eval_speakers & train_speakers),
                 "tokens_planned": {seg: sum(1 for t in eval_tokens_base if t["seg"] == seg) for seg in ("ç", "x")},
                 "check_manifest": check_block, "prompt": prompt_block},
        "systems": systems,
        "insufficient_rule": f"n_read < {INSUFFICIENT_N} flagged insufficient_data (rate still printed)",
    }
    if a.out.exists():
        print(f"{a.out} exists: refusing to overwrite", file=sys.stderr)
        return 6
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if a.tokens_out:
        if a.tokens_out.exists():
            print(f"{a.tokens_out} exists: refusing to overwrite", file=sys.stderr)
            return 6
        with open(a.tokens_out, "w", encoding="utf-8") as fo:
            for t in token_rows_out:
                fo.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(json.dumps({"out": str(a.out), "train_tokens": out["train"]["tokens"],
                      "eval_tokens": out["eval"]["tokens_planned"],
                      "systems": {k: v["overall"] for k, v in systems.items()}}, ensure_ascii=False, indent=1))
    return 0


def cmd_xling(a):
    expected_phones, stit_path = _import_stit(a.stit_src)
    cal = json.loads(Path(a.calib).read_text(encoding="utf-8"))
    threshold = float(cal["threshold"])
    pos = tuple(cal.get("positive_symbols") or ["ç"])
    manifests = {}
    for item in a.manifest:
        name, path = item.split("=", 1)
        manifests[name.strip()] = path
    exports = load_exports(a.exports)
    systems = {}
    for name, mpath in manifests.items():
        rows = read_jsonl(mpath)
        planned = []
        for r in rows:
            pbw = [expected_phones(w) for w in str(r.get("ipa", "")).split()]
            planned.extend(plan_tokens(r, pbw, {"ç", "x", "ʁ", "ʃ"}))
        exp = exports.get(name, {})
        toks = []
        for t in planned:
            er = exp.get((t["filename"], t["j"]))
            nt = dict(t)
            if er is None:
                nt["judged"] = None
                nt["feature"] = None
            else:
                f = feature_one_vs_rest(er, pos)
                nt["feature"] = f
                nt["judged"] = judged_of(f, threshold)
                nt["export_status"] = str(er.get("status", ""))
            toks.append(nt)
        by_seg = {}
        for seg in sorted({t["seg"] for t in toks}):
            by_seg[seg] = rate_block([t for t in toks if t["seg"] == seg], threshold)
        by_seg_prevclass = {}
        for seg in sorted({t["seg"] for t in toks}):
            groups = collections.defaultdict(list)
            for t in toks:
                if t["seg"] == seg:
                    groups[t["prev_word_class"]].append(t)
            by_seg_prevclass[seg] = {v: rate_block(g, threshold) for v, g in sorted(groups.items())}
        systems[name] = {"manifest": str(mpath), "rows": len(rows),
                         "planned_tokens_by_seg": dict(collections.Counter(t["seg"] for t in planned)),
                         "export_rows": len(exp), "by_seg": by_seg,
                         "by_seg_x_prev_word_class": by_seg_prevclass}
    out = {"schema": "upb-cedilla-xling/1", "stit_module": stit_path,
           "calib": {"name": cal.get("name"), "threshold": threshold, "positive_symbols": list(pos)},
           "systems": systems,
           "note": "judged-positive = DE c|x one-vs-rest rule fired on the token window; "
                   "for seg!=c the share is a false-friend/false-alarm analogue, not a recall"}
    if a.out.exists():
        print(f"{a.out} exists: refusing to overwrite", file=sys.stderr)
        return 6
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


def cmd_count(a):
    expected_phones, stit_path = _import_stit(a.stit_src)
    segs = {s for s in a.segs.split(",") if s}
    rows = read_jsonl(a.manifest_path)
    planned = []
    for r in rows:
        pbw = [expected_phones(w) for w in str(r.get("ipa", "")).split()]
        planned.extend(plan_tokens(r, pbw, segs))
    out = {"schema": "upb-cedilla-count/1", "manifest": str(a.manifest_path), "rows": len(rows),
           "stit_module": stit_path,
           "counts_by_seg": dict(sorted(collections.Counter(t["seg"] for t in planned).items())),
           "by_seg_prev_class": {seg: dict(sorted(collections.Counter(
               t["prev_word_class"] for t in planned if t["seg"] == seg).items()))
               for seg in sorted({t["seg"] for t in planned})}}
    if a.out.exists():
        print(f"{a.out} exists: refusing to overwrite", file=sys.stderr)
        return 6
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("de", "xling", "count"):
        print(__doc__, file=sys.stderr)
        return 2
    mode, rest = argv[0], argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--stit-src")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--calib")
    ap.add_argument("--exports")
    ap.add_argument("--tokens-out", type=Path)
    ap.add_argument("--eval-manifest")
    ap.add_argument("--check-manifest")
    ap.add_argument("--manifest", action="append", default=[])
    ap.add_argument("--segs", default="ç,x,ʁ,ʃ")
    ap.add_argument("train", nargs="*")
    a = ap.parse_args(rest)
    if mode == "de":
        if not a.train or not a.exports or not a.calib or not a.eval_manifest:
            print("de mode needs TRAIN pools, --eval-manifest, --exports, --calib", file=sys.stderr)
            return 2
        return cmd_de(a)
    if mode == "xling":
        if not a.manifest or not a.exports or not a.calib:
            print("xling mode needs --manifest name=FILE (repeatable), --exports, --calib", file=sys.stderr)
            return 2
        return cmd_xling(a)
    if not a.manifest and not a.eval_manifest:
        print("count mode needs --manifest FILE", file=sys.stderr)
        return 2
    a.manifest_path = a.eval_manifest or a.manifest[0].split("=", 1)[-1]
    # count reuses --manifest as a plain path in this mode
    return cmd_count(a)


if __name__ == "__main__":
    raise SystemExit(main())
