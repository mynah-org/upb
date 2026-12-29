#!/usr/bin/env python3
"""Exposure audit of held-out segments, second version (ledger NCR-06). Pure reading; writes the structure
holdouts.exposure_reasons consumes. Differences from acq/xz/exposure_audit.py, which stays as it is:

- segments are the ENCODER's segments (stress-free keys, geminate counted with its singleton), never substrings;
- EVERY phone field of a row is scanned (ipa, phonemes, ipa_g2p, prompt_ipa ...), not the first non-empty one: an
  alternative transcription that holds the segment is exposure of the audio whatever field the trainer reads;
- equivalent spellings are counted, each under its own name: another pharyngealisation / velarisation / retraction
  mark on the same base, the base followed by a free ʕ or ʁ-less "sequence spelling" (zʕ), upper case;
- the orthography is scanned for declared equivalents (e.g. ẓ for zˤ): a hit there means the AUDIO may hold the sound
  although the phone string does not, which is exactly what a composition claim must exclude;
- each manifest's sha256 and row count are recorded; corpora that cannot be read are listed as NOT AUDITED and the
  result says so (the base model's pretraining data is never on the lab machines).

A hit of ANY kind counts as exposure: over-counting is the conservative direction for a gate that must refuse.
--kept NAME: corpus NAME is filtered first as the acquisition trainer filters the donor rows (rows whose phone
string holds an audited segment are dropped), so that what remains is searched for OTHER spellings, other phone
fields and the orthography: the corpus name the holdout gate requires is acquisition_kept.
usage: exposure_audit2.py SEG[,SEG...] OUT.json [--orth SEG=CHARS ...] [--not-audited NAME ...] [--kept NAME ...] NAME=MANIFEST.jsonl [...]"""
import hashlib
import json
import os
import sys
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))

PHONE_FIELDS = ("ipa", "phonemes", "ipa_g2p", "prompt_ipa", "phones", "ipa_alt")
TEXT_FIELDS = ("text", "sentence", "orthography", "prompt_text", "raw_text")
CANON = "ˤ"
MARKS = {"ˁ": "reversed glottal stop modifier", "ˠ": "velarised", "̴": "tilde overlay", "̣": "dot below", "̙": "retracted tongue root"}
SEQUENCE = ("ʕ",)                                   # base + free pharyngeal: a sequence spelling of the emphatic


def keys(ipa: str) -> list[str]:
    from upbn import phonetics_v2 as v2
    cfg = v2.SegmenterConfig(stress="attach", feature_version=2)
    return [v2.base_segment_key(t.text).replace("ː", "") for w in str(ipa).split() for t in v2.segment_utterance(w, cfg)]


def _modifier_equivalence_classes() -> dict[str, list[str]]:
    """Modifier name -> sorted glyphs, from upbn.phonetics_v2's declared tables.

    Only SPACING_MODIFIERS and COMBINING glyphs are grouped: PREFIX_MODIFIERS_V2 (ᵑ/ᶢ) are
    written BEFORE the base, so substituting one in place would invent a spelling position;
    tone marks are suprasegmentals, not segment modifiers, and are likewise excluded.
    A class with a single glyph declares no equivalent and yields no spellings."""
    from upbn import phonetics_v2 as v2
    classes: dict[str, list[str]] = {}
    for glyph, name in {**v2.SPACING_MODIFIERS, **v2.COMBINING}.items():
        classes.setdefault(name, []).append(glyph)
    return {name: sorted(glyphs) for name, glyphs in sorted(classes.items())}


def spellings(seg: str) -> dict[str, str]:
    """Equivalent raw spellings of a marked segment -> the name they are counted under.

    Pharyngealisation with the canonical ˤ keeps its historical map byte-identical (MARKS
    alternates + the ʕ sequence spelling) -- the regression oracle. For any other segment, a
    spelling is produced only where phonetics_v2 declares the carried modifier glyph part of
    an equivalence class (same modifier name, another glyph: e.g. velarized ˠ ~ combining
    U+0334): the alt spelling replaces that one glyph, in place, by each other class glyph.
    Where v2 declares no equivalent for every modifier the segment carries, {} is returned
    (documented limitation -- no equivalence is invented here). Conservative direction kept:
    any alt-spelling hit counts as exposure of the audited segment."""
    if CANON in seg:
        base = seg.replace(CANON, "")
        out = {base + m: f"{seg} spelled with {name}" for m, name in MARKS.items()}
        out.update({base + s: f"{seg} spelled as the sequence {base}{s}" for s in SEQUENCE})
        return out
    classes = _modifier_equivalence_classes()
    glyph_name = {glyph: name for name, glyphs in classes.items() for glyph in glyphs}
    decomposed = unicodedata.normalize("NFD", seg)   # a precomposed vowel (ä) still exposes its modifier glyphs
    out: dict[str, str] = {}
    seen_glyphs: list[str] = []
    for glyph in decomposed:
        if glyph in seen_glyphs:
            continue
        seen_glyphs.append(glyph)
        name = glyph_name.get(glyph)
        if name is None:
            continue
        for alt in classes.get(name, []):
            if alt == glyph:
                continue
            out[decomposed.replace(glyph, alt, 1)] = (
                f"{seg} spelled with {name} written as U+{ord(alt):04X}")
    return out


def scan_row(row: dict, segments: list[str], orth: dict[str, str]) -> dict[str, int]:
    """Hits of one row by kind: {"<seg>": n, "<seg> spelled ...": n, "<seg> in orthography": n}. Counts are summed
    over the phone fields (a segment transcribed in two fields is counted in both: the unit is evidence, not tokens)."""
    hits: dict[str, int] = {}
    def add(k, n):
        if n:
            hits[k] = hits.get(k, 0) + n
    for f in PHONE_FIELDS:
        if not row.get(f):
            continue
        raw = unicodedata.normalize("NFD", str(row[f]))
        low = raw.lower()
        ks, kl = keys(unicodedata.normalize("NFC", raw)), keys(unicodedata.normalize("NFC", low)) if low != raw else None
        for s in segments:
            n = ks.count(s)
            add(s, n)
            if kl is not None:
                add(s + " (upper case)", max(0, kl.count(s) - n))        # only what the lower-cased string adds
            for sp, name in spellings(s).items():
                sp = unicodedata.normalize("NFD", sp)
                add(name, raw.count(sp))
                if kl is not None:
                    add(name + " (upper case)", max(0, low.count(sp) - raw.count(sp)))
    for f in TEXT_FIELDS:
        if not row.get(f):
            continue
        txt = unicodedata.normalize("NFC", str(row[f])).lower()
        for s, chars in orth.items():                    # `chars`: one equivalent per NFC character (a decomposed letter is ONE equivalent)
            add(f"{s} in orthography", sum(txt.count(c.lower()) for c in unicodedata.normalize("NFC", chars) if not unicodedata.combining(c)))
    return hits


def kept_rows(rows: list[dict], excluded: list[str]) -> tuple[list[dict], int]:
    """The rows the acquisition trainer keeps when `excluded` segments are held out: a row is dropped when its `ipa`
    holds one of them by the encoder's segmentation, length ignored (the trainer's own rule, upbn/acquire3.py)."""
    ex = set(excluded)
    keep = [r for r in rows if not (set(keys(r.get("ipa") or "")) & ex)]
    return keep, len(rows) - len(keep)


def audit(corpora: dict[str, list[dict]], segments: list[str], orth: dict[str, str] | None = None, not_audited=()) -> dict:
    orth = orth or {}
    if not segments or any(not s for s in segments):
        raise ValueError("no segment to audit")
    if set(orth) - set(segments):
        raise ValueError(f"orthography declared for segments that are not audited: {sorted(set(orth) - set(segments))}")
    out = {}
    for name, rows in corpora.items():
        kinds: dict[str, int] = {}
        per_seg = {s: 0 for s in segments}
        rows_hit, fields = 0, {}
        for r in rows:
            for f in PHONE_FIELDS + TEXT_FIELDS:
                if r.get(f):
                    fields[f] = fields.get(f, 0) + 1
            h = scan_row(r, segments, orth)
            rows_hit += bool(h)
            for k, n in h.items():
                kinds[k] = kinds.get(k, 0) + n
                seg = next(s for s in sorted(segments, key=len, reverse=True) if k.startswith(s))
                per_seg[seg] += n
        out[name] = {"rows": len(rows), "rows_with_a_hit": rows_hit, "hits": per_seg, "hits_by_kind": dict(sorted(kinds.items())),
                     "fields_present": dict(sorted(fields.items())), "rows_without_phone_field": sum(1 for r in rows if not any(r.get(f) for f in PHONE_FIELDS))}
    return {"schema": "upb-exposure-audit/2", "segments": segments, "orthography": orth, "corpora": out,
            "not_audited": sorted(not_audited),
            "complete": bool(out) and not not_audited and all(v["rows"] > 0 and v["rows_without_phone_field"] == 0 for v in out.values())}


def main(argv: list[str]) -> int:
    a, orth, na, specs, kept_names = list(argv), {}, [], [], []
    segments, out = [s for s in a.pop(0).split(",") if s], a.pop(0)
    while a:
        x = a.pop(0)
        if x == "--orth":
            s, _, c = a.pop(0).partition("=")
            orth[s] = orth.get(s, "") + c
        elif x == "--not-audited":
            na.append(a.pop(0))
        elif x == "--kept":
            kept_names.append(a.pop(0))
        else:
            specs.append(x)
    if os.path.exists(out):
        print(f"{out} exists", file=sys.stderr)
        return 6
    corpora, shas = {}, {}
    names = [x.partition("=")[0] for x in specs]
    if not specs or any("=" not in x for x in specs) or len(set(names)) != len(names) or set(kept_names) - set(names):
        print("give NAME=MANIFEST corpora with distinct names; --kept must name one of them", file=sys.stderr)
        return 2
    for spec in specs:
        name, _, path = spec.partition("=")
        data = open(path, "rb").read()
        shas[name] = {"manifest": os.path.abspath(path), "sha256": hashlib.sha256(data).hexdigest()}
        corpora[name] = [json.loads(x) for x in data.decode("utf-8").splitlines() if x.strip()]
        if name in kept_names:                       # this corpus is read as the trainer keeps it with the segments held out
            corpora[name], dropped = kept_rows(corpora[name], segments)
            shas[name]["rows_dropped_as_the_trainer_does"] = dropped
    res = audit(corpora, segments, orth, na)
    for name in corpora:
        res["corpora"][name].update(shas[name])
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    os.replace(tmp, out)
    for name, v in res["corpora"].items():
        print(name, v["rows"], "rows;", v["hits"], "; kinds", v["hits_by_kind"])
    print("complete" if res["complete"] else f"INCOMPLETE: not audited {res['not_audited']}")
    readable = all(v["rows"] > 0 and v["rows_without_phone_field"] == 0 for v in res["corpora"].values())
    return 0 if readable else 4                   # a corpus DECLARED not audited is reported, one that could not be searched fails


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
