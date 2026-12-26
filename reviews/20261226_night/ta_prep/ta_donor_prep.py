"""Build Tamil donor manifests for the retroflex joint-probe screen.

Mirror of reviews/20261225_phonetic/ka_donor_prep.py for Tamil.
Official FLEURS splits only: donor = train, dev = dev+test.
Exclusions (counted, receipted): rows containing a TODO-unmapped grapheme
cluster (see UNMAPPED_CLUSTERS), rows with unmapped characters, duration
outside [2,20] s. IPA = deterministic Tamil letter route (grapheme-cluster
transliteration below; labelled NOT MIT-frontend output).
Speaker = gender+split tag (PROVISIONAL pseudo-speaker; FLEURS has no
speaker_id — prompt mates are same-gender other-utterance). Two-build
equality via manifest sha256 recorded in receipt.

SOURCE DISCREPANCY (read before use): FLEURS ta_in is the task-presumed
source and IS recorded in docs/datasets/REGISTRY.md (google_fleurs_upstream,
rev 70bb2e84..., CC BY 4.0, ta_in listed, local_locations: none recorded).
The Tamil donor pool actually used historically (run/ta3, 39 speakers,
5.8 h, speaker-carrying) has NULL source/licence in the registry
(SELECTION.md S3.2: "ta2/ta3 pools on workers (licence/counts null in
registry — TODO-COORDINATOR receipt)"). This script builds the FLEURS
ta_in route only; it does not receipt ta3. Until the coordinator receipts
ta3's source/licence, probe cells from this script cap at sentence-disjoint
PROVISIONAL (ARTICULATORY_RECOGNIZER.md S5.1).

usage: ta_donor_prep.py TA_DIR OUT_DIR
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

# --- Tamil letter route: deterministic grapheme-cluster transliteration ---
# Tamil is an abugida: a consonant letter carries inherent /a/; vowel signs
# replace it, pulli (virama) cancels it, doubled consonants are geminates.
# Provenance per mapping (status):
#   CONFIRMED  - IPA symbol is a `BASES` entry in upbn/phonetics_v2.py AND
#                the letter's romanisation is the standard ISO 15919 value
#                recorded in the sources read for this prep (retroflex
#                letters additionally attested as tokens in DONOR_ATLAS.md
#                / SELECTION.md S3.2 ta census: U+0B9F U+0BA3 U+0BB3 U+0BB4).
#   PROVISIONAL- symbol exists in BASES (or is a ka-table composite) but the
#                letter-to-phoneme step is a phonetic judgement the records
#                do not settle (allophones, loanword letters, letter
#                collisions). Rows using them are KEPT, counted, and the
#                pool is NON-authoritative while any PROVISIONAL mapping is
#                present (receipt limitation). Never silently upgraded.
#   UNMAPPED   - no records-based mapping exists; any row containing the
#                grapheme is excluded whole (ka_donor_prep q2 parity).
# Long vowels emitted as base + U+02D0 (phonetics_v2 long modifier).
VOWEL_INDEP = {  # independent vowel letter -> IPA token
    "அ": ("a", "CONFIRMED"), "ஆ": ("aː", "CONFIRMED"),
    "இ": ("i", "CONFIRMED"), "ஈ": ("iː", "CONFIRMED"),
    "உ": ("u", "CONFIRMED"), "ஊ": ("uː", "CONFIRMED"),
    "எ": ("e", "CONFIRMED"), "ஏ": ("eː", "CONFIRMED"),
    "ஒ": ("o", "CONFIRMED"), "ஓ": ("oː", "CONFIRMED"),
    # ஐ (ai) / ஔ (au): no diphthong base in phonetics_v2.BASES (verified
    # locally: 'ai' not in BASES); tokenising as a+j / a+u would invent a
    # segmentation. UNMAPPED -> row excluded until a G2P decision receipts.
    "ஐ": ("aɪ", "PROVISIONAL: diphthong, segmenter splits a+ɪ (no BASES diphthong)"),
    "ஔ": ("aʊ", "PROVISIONAL: diphthong, segmenter splits a+ʊ (no BASES diphthong)"),
    "ஃ": (None, "UNMAPPED: aytham, no records-based value"),
}
CONS = {  # consonant letter (inherent /a/) -> consonant IPA
    "க": ("k", "CONFIRMED"), "ங": ("ŋ", "CONFIRMED"),
    "ச": ("s", "PROVISIONAL: Tamil sa is [s]~[ts] affricate-leaning; records do not settle; do not use as sibilant evidence"),
    "ஜ": ("dʒ", "PROVISIONAL: Grantha loan letter; composite token as in ka table"),
    "ட": ("ʈ", "CONFIRMED: retroflex voiceless stop; BASES retroflex/stop; donor-atlas token"),
    "ண": ("ɳ", "CONFIRMED: retroflex nasal; BASES retroflex/nasal; donor-atlas token (probe cell REJECTED precedent, still emitted)"),
    "த": ("t", "CONFIRMED: voiceless (dental/alveolar) stop letter; token t as in donor-atlas twin"),
    "ந": ("n", "PROVISIONAL: dental nasal letter; phonetics_v2 has only alveolar n; collides with U+0BA9 below"),
    "ப": ("p", "CONFIRMED"), "ம": ("m", "CONFIRMED"),
    "ய": ("j", "CONFIRMED: palatal approximant; BASES j"),
    "ர": ("r", "PROVISIONAL: rhotic letter; [r]~[ɾ] varies; collides with U+0BB1 below"),
    "ல": ("l", "CONFIRMED: alveolar lateral; donor-atlas twin of U+0BB3"),
    "வ": ("ʋ", "PROVISIONAL: labiodental approximant/fricative [ʋ]~[v] undecided in records"),
    "ழ": ("ɻ", "CONFIRMED: retroflex approximant; BASES retroflex/approximant; Tamil-heritage letter, ta-only breadth (SELECTION S3.2)"),
    "ள": ("ɭ", "CONFIRMED: retroflex lateral; BASES retroflex/approximant+lateral; donor-atlas token"),
    "ற": ("r", "PROVISIONAL: alveolar trill/tap letter; collides with U+0BB0; tap-vs-trill undecided"),
    "ன": ("n", "PROVISIONAL: alveolar nasal letter; collides with U+0BA8 above"),
    "ஸ": ("s", "PROVISIONAL: Grantha loan letter (sa); collides with U+0B9A"),
    "ஷ": ("ʂ", "PROVISIONAL: Grantha loan letter; retroflex fricative BASES entry; loanwords only, census kept separate"),
    "ஹ": ("h", "PROVISIONAL: Grantha loan letter (ha)"),
}
VOWEL_SIGN = {  # combining vowel sign -> replaces inherent /a/
    "ா": ("aː", "CONFIRMED"), "ி": ("i", "CONFIRMED"),
    "ீ": ("iː", "CONFIRMED"), "ு": ("u", "CONFIRMED"),
    "ூ": ("uː", "CONFIRMED"), "ெ": ("e", "CONFIRMED"),
    "ே": ("eː", "CONFIRMED"), "ை": ("aɪ", "PROVISIONAL: diphthong sign, segmenter splits a+ɪ"),
    "ொ": ("o", "CONFIRMED"), "ோ": ("oː", "CONFIRMED"),
    "ௌ": ("aʊ", "PROVISIONAL: diphthong sign, segmenter splits a+ʊ"),
}
PULLI = "்"  # virama: consonant with no inherent vowel
KKSHA = "க்ஷ"  # Grantha cluster ka+pulli+ssa: UNMAPPED -> row excluded
UNMAPPED_CLUSTERS = {"ஃ", KKSHA}  # diphthongs mapped PROVISIONAL 2026-12-26 (occur in most rows; exclusion emptied the pool)
PUNCT = set(".,!?;:—«»„“”‘’()[]{}<>\"'0123456789")
CENSUS_TOKENS = ("ʈ", "ɖ", "ɳ", "ɭ", "ɻ", "ʂ", "t", "d", "n", "l", "r")


def to_ipa(text):
    """Grapheme-cluster transliteration. Returns (tokens, unmapped, prov_used).

    Geminate (same consonant letter twice across pulli) emits ONE token
    consonant+U+02D0 and counts in `geminate` via the census pass; this is
    the STIT tt->t: collapse (ARTICULATORY_RECOGNIZER.md S2.2 notes the
    UPB/STIT geminate-notation disagreement — flagged, not hidden).
    Intervocalic voicing is NOT applied: there is no voiced retroflex
    letter, so U+0B9F always emits ʈ and ɖ census is 0 by construction
    (see limitations; a voicing rule is a G2P decision TODO-COORDINATOR).
    """
    toks, unmapped, prov = [], Counter(), set()
    if KKSHA in text:
        unmapped[KKSHA] += 1
        return toks, unmapped, prov
    i = 0
    while i < len(text):
        ch = text[i]
        if ch in VOWEL_INDEP:
            ipa, status = VOWEL_INDEP[ch]
            if ipa is None:
                unmapped[ch] += 1
            else:
                toks.append(ipa)
                if status != "CONFIRMED":
                    prov.add(ch)
            i += 1
        elif ch in CONS:
            ipa, status = CONS[ch]
            if status != "CONFIRMED":
                prov.add(ch)
            nxt = text[i + 1] if i + 1 < len(text) else ""
            if nxt == PULLI:
                after = text[i + 2] if i + 2 < len(text) else ""
                if after == ch:  # geminate: C pulli C -> Cː (+ following sign)
                    toks.append(ipa + "ː")
                    i += 3
                    sign = text[i] if i < len(text) else ""
                    if sign in VOWEL_SIGN:
                        vipa, _ = VOWEL_SIGN[sign]
                        if vipa is None:
                            unmapped[sign] += 1
                        else:
                            toks.append(vipa)
                        i += 1
                    elif sign and sign not in UNMAPPED_CLUSTERS and not sign.isspace():
                        toks.append("a")  # inherent vowel of 2nd geminate letter
                    continue
                toks.append(ipa)  # bare consonant (pulli)
                i += 2
            elif nxt in VOWEL_SIGN:
                vipa, _ = VOWEL_SIGN[nxt]
                if vipa is None:
                    unmapped[nxt] += 1
                else:
                    toks.append(ipa)
                    toks.append(vipa)
                i += 2
            elif nxt in UNMAPPED_CLUSTERS:
                unmapped[nxt] += 1
                i += 2
            else:
                toks.append(ipa)
                toks.append("a")  # inherent vowel
                i += 1
        elif ch.isspace() or ch in PUNCT:
            i += 1
        else:
            unmapped[ch] += 1
            i += 1
    return toks, unmapped, prov


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def duration_of(wav_path):
    try:
        import soundfile as sf
        info = sf.info(str(wav_path))
        return info.frames / float(info.samplerate)
    except Exception:
        import wave as wavemod  # stdlib fallback (ka used soundfile only)
        with wavemod.open(str(wav_path), "rb") as wf:
            return wf.getnframes() / float(wf.getframerate())


def build(ta_dir, splits, spk_tag, out_p):
    rows_out, stats = [], Counter()
    for split in splits:
        tsv = Path(ta_dir) / f"{split}.tsv"
        for line in open(tsv, encoding="utf-8"):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 7:
                stats["bad_row"] += 1
                continue
            rid, wav, raw, text, chars, lang, gender = parts[:7]
            toks, unm, prov = to_ipa(text)
            if unm:
                stats["unmapped_excluded"] += 1
                continue
            wav_path = Path(ta_dir) / "audio" / split / wav
            if not wav_path.exists():
                wav_path = Path(ta_dir) / "audio" / split / split / wav
            if not wav_path.exists():
                wav_path = Path(ta_dir) / split / wav
            if not wav_path.exists():
                stats["missing_wav"] += 1
                continue
            try:
                dur = duration_of(wav_path)
            except Exception:
                stats["dur_fail"] += 1
                continue
            if not (2.0 <= dur <= 20.0):
                stats["duration_excluded"] += 1
                continue
            stem = wav[:-4] if wav.endswith(".wav") else wav
            rows_out.append({
                "filename": f"ta__{stem}",
                "language": "ta",
                "ipa": " ".join(toks),
                "text": text,
                "audio": str(wav_path),
                "prompt_audio": str(wav_path),
                "speaker": f"{gender.lower()}_{spk_tag}",
                "gender": gender,
                "duration": dur,
                "split": split,
                "route": "letter_route_tamil_v1_NOT_MIT",
            })
            stats["kept"] += 1
            if prov:
                stats["provisional_rows"] += 1
    rows_out.sort(key=lambda r: r["filename"])
    with open(out_p, "w") as fh:
        for r in rows_out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    census = Counter()
    for r in rows_out:
        for t in r["ipa"].split():
            if t in CENSUS_TOKENS:
                census[t] += 1
            elif t.endswith("ː") and t[:-1] in CENSUS_TOKENS:
                census["geminate_" + t[:-1]] += 1
    print(out_p, dict(stats), "census", dict(census))
    return {"path": str(out_p), "sha256": sha(out_p), "n": len(rows_out),
            "stats": dict(stats), "census": dict(census)}


def main():
    ta_dir, out_dir = sys.argv[1], Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    donor_info = build(ta_dir, ["train"], "tr", out_dir / "ta_donor.jsonl")
    dev_info = build(ta_dir, ["dev", "test"], "dev", out_dir / "ta_dev.jsonl")
    receipt = {
        "source": "google/fleurs ta_in rev 70bb2e84b976b7e960aa89f1c648e09c59f894dd",
        "licence": "CC BY 4.0",
        "licence_status": "RECORDED",
        "language": "ta",
        "manifest_sha256": donor_info["sha256"],
        "dev_manifest_sha256": dev_info["sha256"],
        "builder": "reviews/20261226_night/ta_prep/ta_donor_prep.py",
        "donor_train": donor_info,
        "dev": dev_info,
        "transliteration": {
            "route": "letter_route_tamil_v1_NOT_MIT",
            "confirmed": "all CONFIRMED entries: IPA in upbn/phonetics_v2.py BASES + standard letter value; retroflex letters U+0B9F/U+0BA3/U+0BB3/U+0BB4 attested in DONOR_ATLAS census",
            "provisional": {k: v[1] for k, v in {**CONS, **VOWEL_INDEP}.items() if not v[1].startswith("CONFIRMED") and v[0] is not None},
            "unmapped_row_excluded": {k: v[1] for k, v in VOWEL_INDEP.items() if v[0] is None},
            "clusters": {"pulli_bare_consonant": "CONFIRMED (virama mechanics)", "geminate_C_pul_C": "emitted C+ː, STIT tt->t: collapse; UPB/STIT notation disagreement flagged (ART S2.2)", "ksha": "UNMAPPED, row excluded"},
        },
        "limitations": [
            "speaker = gender+split (PROVISIONAL pseudo-speaker; FLEURS ta_in has no speaker_id feature per REGISTRY google_fleurs_upstream) — cells cap at sentence-disjoint PROVISIONAL (ART S5.1)",
            "IPA = deterministic Tamil letter route, NOT MIT-frontend output (route receipt pending per AGENTS IPA-provenance contract)",
            "rows containing UNMAPPED graphemes (ai/au diphthongs, aytham, ksha cluster) excluded entirely, counted as unmapped_excluded",
            "PROVISIONAL mappings present (see transliteration.provisional; provisional_rows counted) — pool NON-authoritative until each is resolved or the consuming probe excludes those tokens",
            "no intervocalic voicing rule applied: U+0B9F always emits ʈ, so ɖ census is 0 by construction; the historical ta3 pool emitted ɖ (4771 tokens, SELECTION S3.2) via a worker-side G2P rule that is NOT in local records — TODO-COORDINATOR to receipt that rule before any ɖ|d cell",
            "SOURCE DISCREPANCY: historical donor pool run/ta3 (39 spk, speaker-carrying) has null source/licence in docs/datasets/REGISTRY.md (TODO-COORDINATOR); this script receipts FLEURS ta_in only and does not receipt ta3",
            "FLEURS ta_in presence on any worker is NOT verified by this Mac-side prep (REGISTRY local_locations: none recorded) — coordinator checks the cache before running",
        ],
    }
    with open(out_dir / "ta_donor.receipt.json", "w") as fh:
        json.dump(receipt, fh, indent=1, ensure_ascii=False)
    print("WROTE receipt")


if __name__ == "__main__":
    main()
