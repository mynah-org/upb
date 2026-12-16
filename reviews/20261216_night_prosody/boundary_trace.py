#!/usr/bin/env python3
"""Pure-Python boundary-representation trace (dev machine, no torch, no audio).

Runs the actual repo code paths:
  - upbn.phonetics_v2.normalize_ipa / segment_word / segment_utterance /
    segment_feature_vector  (schema v2)
  - upbn.schema_v3.segment_feature_vector (boundary_mode none/typed)
  - a line-for-line replication of upbn.encoder._segment_tokens /
    _is_punctuation_segment policy (encoder.py:49-82), labelled as replication
    because importing upbn.encoder needs torch.

Answers, with executed evidence:
  * are spaces preserved/dropped/collapsed at segmentation?
  * attached vs standalone punctuation -> token list, word_initial/word_final
  * do comma / period / question / exclamation / no-punctuation produce
    distinct vectors in v2 and v3-none? (collision check)
  * does trailing punctuation steal word_final under the historical policy,
    and does the encoder phonetic_word_boundaries policy fix it?
  * stress attach vs separate; length mark handling; keep_punctuation=False
  * typed mode: which token carries boundary_*, what happens without sidecar
Output: boundary_trace.json next to this script (deterministic, sorted).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from upbn import phonetics_v2 as v2          # noqa: E402
from upbn import schema_v3 as v3             # noqa: E402

CFG = v2.SegmenterConfig(stress="attach", keep_punctuation=True, feature_version=2)
CFG_NOPUNCT = v2.SegmenterConfig(stress="attach", keep_punctuation=False, feature_version=2)
CFG_SEPSTRESS = v2.SegmenterConfig(stress="separate", keep_punctuation=True, feature_version=2)


def toks(text, cfg=CFG):
    return [{"text": t.text, "word_initial": t.word_initial, "word_final": t.word_final}
            for t in v2.segment_utterance(text, cfg)]


def v2vec(seg, wi, wf):
    v = v2.segment_feature_vector(seg, wi, wf, version=2)
    return [v2.FEATURE_NAMES[i] for i, x in enumerate(v) if x]


def v3vec(seg, wi, wf, **kw):
    v = v3.segment_feature_vector(seg, wi, wf, **kw)
    names = list(v3.FEATURE_NAMES) + (list(v3.BOUNDARY_NAMES) if len(v) > v3.FEATURE_DIM else [])
    return [names[i] for i, x in enumerate(v) if x]


def is_punct_segment(segment):  # replication of upbn/encoder.py:49-58
    if not segment:
        return False
    parsed = v3.parse(__import__("unicodedata").normalize("NFD", segment))
    return not parsed.bases and not parsed.unknown and (
        parsed.punct or parsed.flags or parsed.tones or parsed.tone_marks)


def encoder_tokens(text, phonetic_boundaries):  # replication of upbn/encoder.py:61-82
    norm = v2.normalize_ipa(text, CFG)
    out = []
    for wi, raw in enumerate(norm.split()):
        segs = v2.segment_word(raw, CFG)
        if phonetic_boundaries:
            phon = [i for i, s in enumerate(segs) if not is_punct_segment(s)]
            first = phon[0] if phon else None
            last = phon[-1] if phon else None
        else:
            first = 0 if segs else None
            last = len(segs) - 1 if segs else None
        out.extend({"text": s, "word_initial": first is not None and i == first,
                    "word_final": last is not None and i == last, "word_index": wi}
                   for i, s in enumerate(segs))
    return out


def main():
    cases = [
        "hɛlˈoʊ wˈɜːld",          # no punctuation, stress + length present
        "hɛlˈoʊ, wˈɜːld.",        # attached comma + final period
        "hɛlˈoʊ , wˈɜːld .",      # standalone punctuation tokens
        "hɛlˈoʊ; wˈɜːld?",        # semicolon + question
        "hɛlˈoʊ! wˈɜːld…",        # exclamation + ellipsis
        "hɛlˈoʊ  wˈɜːld",         # double space
        "hɛlˈoʊ,wˈɜːld",          # no space after comma (one whitespace-word)
        "a ˈ b",                  # stress-only token between words
        ",",
        "ˈ",
    ]
    seg_cases = []
    for text in cases:
        seg_cases.append({
            "ipa": text,
            "tokens_keep_punct": toks(text),
            "tokens_drop_punct": toks(text, CFG_NOPUNCT),
            "tokens_separate_stress": toks(text, CFG_SEPSTRESS),
            "encoder_historical": encoder_tokens(text, False),
            "encoder_phonetic": encoder_tokens(text, True),
        })

    # collision checks: same phones, only boundary type / presence differs
    def stream(text, version):
        out = []
        for t in v2.segment_utterance(text, CFG):
            if version == 2:
                out.append(v2.segment_feature_vector(t.text, t.word_initial, t.word_final, version=2))
            else:
                out.append(v3.segment_feature_vector(t.text, t.word_initial, t.word_final, boundary_mode="none"))
        return out

    variants = {
        "none": "hɛlˈoʊ wˈɜːld",
        "comma_attached": "hɛlˈoʊ, wˈɜːld",
        "period_attached": "hɛlˈoʊ. wˈɜːld",
        "question_attached": "hɛlˈoʊ? wˈɜːld",
        "semicolon_attached": "hɛlˈoʊ; wˈɜːld",
        "comma_standalone": "hɛlˈoʊ , wˈɜːld",
        "period_standalone": "hɛlˈoʊ . wˈɜːld",
        "final_period": "hɛlˈoʊ wˈɜːld.",
        "final_question": "hɛlˈoʊ wˈɜːld?",
        "final_exclamation": "hɛlˈoʊ wˈɜːld!",
    }
    collisions = {}
    for ver in (2, 3):
        streams = {k: stream(v, ver) for k, v in variants.items()}
        collisions[f"schema_v{ver}_none"] = {
            "stream_lengths": {k: len(s) for k, s in streams.items()},
            "equal_to_none": {k: streams[k] == streams["none"] for k in variants},
            "comma_eq_period_attached": streams["comma_attached"] == streams["period_attached"],
            "comma_eq_question_attached": streams["comma_attached"] == streams["question_attached"],
            "final_period_eq_final_question": streams["final_period"] == streams["final_question"],
            "comma_attached_eq_standalone": streams["comma_attached"] == streams["comma_standalone"],
        }

    # per-segment active feature names for the punctuation tokens themselves
    punct_feats = {}
    for p in [",", ".", "?", "!", ";", ":", "…", "-", "—", '"', "'"]:
        punct_feats[p] = {
            "v2_word_final": v2vec(p, False, True),
            "v2_medial": v2vec(p, False, False),
            "v3_word_final": v3vec(p, False, True, boundary_mode="none"),
            "tokens_in_word": toks(f"a{p}b"),
        }

    # typed mode: boundary lane sits on the word-final token only (encoder.py:383-396)
    typed = {
        "minor_on_final": v3vec("oʊ", False, True, boundary_mode="typed",
                                boundary_type="minor", boundary_known=True),
        "major_on_final": v3vec("oʊ", False, True, boundary_mode="typed",
                                boundary_type="major", boundary_known=True),
        "question_on_final": v3vec("oʊ", False, True, boundary_mode="typed",
                                   boundary_type="question", boundary_known=True),
        "known_none_on_final": v3vec("oʊ", False, True, boundary_mode="typed",
                                     boundary_type=None, boundary_known=True),
        "unknown_on_final": v3vec("oʊ", False, True, boundary_mode="typed",
                                  boundary_type=None, boundary_known=False),
        "minor_on_nonfinal_rejected_by_encoder_contract": "encoder attaches typed events only when tok.word_final (encoder.py:386); schema alone would accept the vector",
    }
    errs = {}
    for name, kw in {
        "typed_event_without_known": dict(boundary_type="minor", boundary_mode="typed", boundary_known=False),
        "typed_in_none_mode": dict(boundary_type="minor", boundary_mode="none"),
        "known_in_none_mode": dict(boundary_mode="none", boundary_known=True),
    }.items():
        try:
            v3.segment_feature_vector("a", False, True, **kw)
            errs[name] = "NO ERROR"
        except ValueError as e:
            errs[name] = str(e)

    out = {
        "config": {"stress": CFG.stress, "keep_punctuation": CFG.keep_punctuation,
                   "feature_version": CFG.feature_version},
        "punctuation_set_v2": sorted(v2.PUNCTUATION),
        "segment_cases": seg_cases,
        "collisions": collisions,
        "punctuation_segment_features": punct_feats,
        "typed_mode": typed,
        "typed_mode_errors": errs,
        "schema_constants": {
            "v2_FEATURE_DIM": v2.FEATURE_DIM,
            "v3_FEATURE_DIM": v3.FEATURE_DIM,
            "v3_BOUNDARY_TYPES": list(v3.BOUNDARY_TYPES),
            "v3_BOUNDARY_DIM": v3.BOUNDARY_DIM,
            "v2_is_punctuation_is_single_bit": "is_punctuation" in v2.FEATURE_NAMES,
            "v3_is_punctuation_is_single_bit": "is_punctuation" in v3.SEGMENT_NAMES,
        },
    }
    dest = Path(__file__).with_name("boundary_trace.json")
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(dest), "cases": len(seg_cases),
                      "collisions_v3": collisions["schema_v3_none"]}, ensure_ascii=False)[:2000])


if __name__ == "__main__":
    main()
