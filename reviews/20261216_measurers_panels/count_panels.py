#!/usr/bin/env python3
"""Count panel tokens per class per identity_calib speaker-half for the nasalization
and quantity measurer panels. Pure counting over IPA manifests (no audio, no model).

Segmentation is STIT pin `stit.phonetics.segment` per word (same as
`stit.ctc_tail.expected_phones`), so token index j below is the flattened
utterance phone index an identity_extract-style exporter would emit.

Modes:
  fr     dgx2 v3a_train_ipa.jsonl rows with 'mls_frv' in path; speaker fr-<reader>
  it     dgx2 v3a_train_ipa.jsonl rows with 'mls_itv' in path; speaker it-<reader>
  itg1   dgx r9pool7s/train.jsonl language=it (speaker field as-is)
  csg1   dgx r9pool7s/train.jsonl language=cs (speaker field is per-utterance pseudo-id)
  kab    dgx kab_realign/train.jsonl (speaker field as-is)
  bej    dgx run/beja train.jsonl (language=bej, ipa) + eval.jsonl (phones)
Usage: count_panels.py MODE SOURCE STIT_SRC [PANEL_OUT TARGET_PER_CELL_HALF]
With PANEL_OUT, also writes a panel manifest JSONL (one row per utterance with
eligible tokens in the primary cells) to PANEL_OUT on this machine.
"""
import hashlib
import json
import sys
import unicodedata
from collections import Counter, defaultdict

sys.path.insert(0, sys.argv[3])
from stit.phonetics import segment  # noqa: E402

VOWELS = set("aeiouɛɔɑœɨʊɪɯɐəɘɵɜɞʌɒɘɵ")
NASAL_C = {"m", "n", "ɲ", "ŋ"}
NASAL_V = {"ɑ̃", "ɔ̃", "ɛ̃", "œ̃", "ɐ̃", "ã", "õ", "ẽ", "ĩ", "ũ"}


def half(spk: str) -> int:
    return int(hashlib.sha256(("identity-calib:" + spk).encode()).hexdigest(), 16) % 2


def base(seg: str) -> str:
    return unicodedata.normalize("NFC", seg.replace("ː", "").replace("ˑ", ""))


def is_nasal_vowel(seg: str) -> bool:
    return base(seg) in NASAL_V or "̃" in unicodedata.normalize("NFD", seg)


def words_of(ipa: str):
    return [segment(w) for w in ipa.split()]


def fr_tokens(ipa: str):
    """Yield (j, seg, cls, vowel, excl_reason|None) for oral/nasal vowel tokens."""
    out, j = [], 0
    for wi, ph in enumerate(words_of(ipa)):
        for k, seg in enumerate(ph):
            b = base(seg)
            prev = ph[k - 1] if k > 0 else None
            nxt = ph[k + 1] if k + 1 < len(ph) else None
            nasal_adj = (
                (prev is not None and (base(prev) in NASAL_C or is_nasal_vowel(prev)))
                or (nxt is not None and (base(nxt) in NASAL_C or is_nasal_vowel(nxt)))
            )
            if is_nasal_vowel(seg):
                v = unicodedata.normalize("NFD", b)[0]
                out.append((j, seg, "nasal", v, "nasal_adjacent" if nasal_adj else None, wi))
            elif seg in ("a", "ɑ", "ɔ", "ɛ", "œ"):
                # this frontend writes the oral twin of ɑ̃ as "a" (not ɑ); merge a/ɑ
                v = "ɑ" if seg in ("a", "ɑ") else seg
                out.append((j, seg, "oral", v, "nasal_adjacent" if nasal_adj else None, wi))
            j += 1
    return out


def gem_tokens(ipa: str):
    """Yield (j, seg, base_cons, kind, ctx, wi) kind=gem|single, ctx in
    intervocalic|initial|final|other (within word)."""
    out, j = [], 0
    for wi, ph in enumerate(words_of(ipa)):
        for k, seg in enumerate(ph):
            b = base(seg)
            if not b or b[0] in VOWELS or "̃" in b:
                j += 1
                continue
            prev_v = k > 0 and base(ph[k - 1]) and ph[k - 1][0] in VOWELS
            next_v = k + 1 < len(ph) and ph[k + 1][0] in VOWELS
            if prev_v and next_v:
                ctx = "intervocalic"
            elif k == 0:
                ctx = "initial"
            elif k == len(ph) - 1:
                ctx = "final"
            else:
                ctx = "other"
            if "ː" in seg:
                out.append((j, seg, b, "gem", ctx, wi))
            else:
                out.append((j, seg, b, "single", ctx, wi))
            j += 1
    return out


def vlen_tokens(ipa: str):
    """Yield (j, seg, vowel, kind, wi) kind=long|short for plain vowels."""
    out, j = [], 0
    for wi, ph in enumerate(words_of(ipa)):
        for seg in ph:
            b = base(seg)
            if b in VOWELS and len(b) == 1 and "̃" not in unicodedata.normalize("NFD", seg):
                out.append((j, seg, b, "long" if "ː" in seg else "short", wi))
            j += 1
    return out


def load_v3a(path, needle):
    for line in open(path, encoding="utf-8"):
        if needle not in line:
            continue
        r = json.loads(line)
        name = r["path"].rsplit("/", 1)[-1].rsplit(".", 1)[0]
        spk = name.split("_")[0]
        yield {"filename": name, "audio": r["path"], "ipa": r["transcript"],
               "speaker": spk, "duration": r.get("duration"), "words": r.get("words")}


def load_jsonl_lang(path, lang):
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("language") == lang:
            yield r


def main():
    mode, source = sys.argv[1], sys.argv[2]
    panel_out = sys.argv[4] if len(sys.argv) > 4 else None
    target = int(sys.argv[5]) if len(sys.argv) > 5 else 60
    counts = Counter()
    speakers = defaultdict(set)
    excl = Counter()
    utts_with = Counter()
    panel_rows = []

    def add(row, toks, cellfn):
        spk = row["_spk"]
        h = half(spk) if spk else None
        speakers[h].add(spk)
        kept = []
        for t in toks:
            cell = cellfn(t)
            if cell is None:
                continue
            kind, key, reason = cell
            if reason:
                excl[(kind, key, reason)] += 1
                continue
            counts[(kind, key, h)] += 1
            utts_with[(kind, key, h)] += 0  # placeholder touch
            kept.append((t, kind, key))
        if kept:
            panel_rows.append((row, kept))

    def fr_cell(t):
        j, seg, cls, v, reason, wi = t
        return (cls, v, reason)

    def gem_cell(t):
        j, seg, b, kind, ctx, wi = t
        if ctx != "intervocalic":
            return (kind, ctx, "context")
        return (kind, b, None)

    def vlen_cell(t):
        j, seg, v, kind, wi = t
        return (kind, v, None)

    def run(rows, tokfn, cellfn, spkfn):
        for r in rows:
            r = dict(r)
            r["_spk"] = spkfn(r)
            if r.get("ipa"):
                add(r, tokfn(r["ipa"]), cellfn)

    if mode == "fr":
        run(load_v3a(source, "mls_frv"), fr_tokens, fr_cell, lambda r: "fr-" + r["speaker"])
    elif mode == "it":
        run(load_v3a(source, "mls_itv"), gem_tokens, gem_cell, lambda r: "it-" + r["speaker"])
    elif mode == "itg1":
        run(load_jsonl_lang(source, "it"), gem_tokens, gem_cell, lambda r: r.get("speaker"))
    elif mode == "csg1":
        run(load_jsonl_lang(source, "cs"), vlen_tokens, vlen_cell, lambda r: None)
    elif mode == "kab":
        run(load_jsonl_lang(source, "kab"), gem_tokens, gem_cell, lambda r: r.get("speaker"))
    elif mode == "bej":
        run(load_jsonl_lang(source, "bej"), vlen_tokens, vlen_cell, lambda r: r.get("speaker"))
        # eval.jsonl carries a phones list instead of ipa
        for line in open(source.replace("train.jsonl", "eval.jsonl"), encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            phones = r.get("phones") or []
            toks, j = [], 0
            for seg in phones:
                b = base(seg)
                if b in VOWELS and len(b) == 1:
                    toks.append((j, seg, b, "long" if "ː" in seg else "short", 0))
                j += 1
            r2 = dict(r)
            r2["_spk"] = r.get("speaker")
            r2["ipa"] = " ".join(phones)
            add(r2, toks, vlen_cell)
    else:
        raise SystemExit(f"unknown mode {mode}")

    result = {
        "mode": mode,
        "source": source,
        "counts": {f"{k}|{key}|half={h}": n for (k, key, h), n in sorted(counts.items(), key=lambda x: str(x[0]))},
        "excluded": {f"{k}|{key}|{r}": n for (k, key, r), n in sorted(excl.items(), key=lambda x: str(x[0]))},
        "speakers_per_half": {str(h): sorted(s for s in v if s)[:5] + [f"...({len(v)} total)"] for h, v in speakers.items()},
        "n_speakers_per_half": {str(h): len(v) for h, v in speakers.items()},
        "utterances_with_eligible": len(panel_rows),
    }
    print(json.dumps(result, ensure_ascii=False, indent=1))

    panel_exclude = set()
    if len(sys.argv) > 6:
        for line in open(sys.argv[6], encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                fn = str(r.get("filename", ""))
                panel_exclude.add(fn[3:] if fn.startswith("fr__") else fn)
    if panel_out:
        # Greedy deterministic panel: sort utterances by sha256(filename), cap 3 utts/speaker.
        # fr: require target per (kind, vowel, half); other modes: per (kind, half) pooled,
        # per-key counts reported as-is in the printed summary.
        usable = []
        for row, kept in panel_rows:
            if str(row.get("filename", "")) in panel_exclude:
                continue
            h = half(row["_spk"]) if row["_spk"] else None
            usable.append((hashlib.sha256(str(row.get("filename", "")).encode()).hexdigest(), row, kept, h))
        usable.sort(key=lambda x: x[0])
        need = Counter()
        per_spk = Counter()
        chosen = []
        for _, row, kept, h in usable:
            if h is None:
                continue
            if mode == "fr":
                cells = {(kind, key, h) for _, kind, key in kept}
            else:
                cells = {(kind, h) for _, kind, _ in kept}
            if all(need[c] >= target for c in cells):
                continue
            if per_spk[row["_spk"]] >= 3:
                continue
            chosen.append((row, kept, h))
            per_spk[row["_spk"]] += 1
            for _, kind, key in kept:
                need[(kind, h)] += 1
                if mode == "fr":
                    need[(kind, key, h)] += 1
        with open(panel_out, "w", encoding="utf-8") as f:
            for row, kept, h in chosen:
                f.write(json.dumps({
                    "filename": row.get("filename"), "audio": row.get("audio"),
                    "ipa": row.get("ipa"), "language": row.get("language", mode),
                    "speaker": row["_spk"], "half": h, "duration": row.get("duration"),
                    "words": row.get("words"),
                    "tokens": [{"j": t[0], "seg": t[1], "kind": kind, "key": key} for t, kind, key in kept],
                }, ensure_ascii=False) + "\n")
        print(json.dumps({"panel_out": panel_out, "chosen_utterances": len(chosen),
                          "panel_tokens": {"|".join(map(str, c)): n for c, n in sorted(need.items(), key=lambda x: str(x[0]))}},
                         ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
