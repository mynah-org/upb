"""Build Georgian donor manifests for the downgraded ejective screen.

Official FLEURS splits only: donor = train, dev = dev+test.
Exclusions (counted, receipted): rows containing ყ (qʼ) entirely, rows with
unmapped characters, duration outside [2,20] s. IPA = deterministic
Mkhedruli letter route (ka_gate table; labelled NOT MIT-frontend output).
Speaker = gender+split tag (PROVISIONAL pseudo-speaker; FLEURS has no
speaker_id — prompt mates are same-gender other-utterance). Two-build
equality via manifest sha256 recorded in receipt.

usage: ka_donor_prep.py KA_DIR OUT_DIR
"""
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

LETTER2IPA = {
    "ა": "ɑ", "ბ": "b", "გ": "ɡ", "დ": "d", "ე": "ɛ", "ვ": "v", "ზ": "z",
    "თ": "tʰ", "ი": "i", "კ": "kʰ", "ლ": "l", "მ": "m", "ნ": "n", "ო": "ɔ",
    "პ": "pʼ", "ჟ": "ʒ", "რ": "r", "ს": "s", "ტ": "tʼ", "უ": "u", "ფ": "pʰ",
    "ქ": "kʼ", "ღ": "ʁ", "ყ": "qʼ", "შ": "ʃ", "ჩ": "tʃʰ", "ც": "tsʰ",
    "ძ": "dz", "წ": "tsʼ", "ჭ": "tʃʼ", "ხ": "χ", "ჯ": "dʒ", "ჰ": "h",
}
PUNCT = set(".,!?;:—«»„“”‘’()[]{}<>\"'")


def to_ipa(text):
    toks, unmapped = [], Counter()
    for ch in text:
        if ch in LETTER2IPA:
            toks.append(LETTER2IPA[ch])
        elif ch.isspace() or ch in PUNCT:
            continue
        else:
            unmapped[ch] += 1
    return toks, unmapped


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def build(ka_dir, splits, spk_tag, out_p):
    import wave as wavemod
    rows_out, stats = [], Counter()
    for split in splits:
        tsv = Path(ka_dir) / f"{split}.tsv"
        for line in open(tsv, encoding="utf-8"):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 7:
                stats["bad_row"] += 1
                continue
            rid, wav, raw, text, chars, lang, gender = parts[:7]
            if "ყ" in text:
                stats["q2_excluded"] += 1
                continue
            toks, unm = to_ipa(text)
            if unm:
                stats["unmapped_excluded"] += 1
                continue
            wav_path = Path(ka_dir) / "audio" / split / wav
            if not wav_path.exists():
                # KA-GATE layout fallback
                wav_path = Path(ka_dir) / "audio" / split / wav
            if not wav_path.exists():
                stats["missing_wav"] += 1
                continue
            try:
                import soundfile as sf
                info = sf.info(str(wav_path))
                dur = info.frames / float(info.samplerate)
            except Exception:
                stats["dur_fail"] += 1
                continue
            if not (2.0 <= dur <= 20.0):
                stats["duration_excluded"] += 1
                continue
            stem = wav[:-4] if wav.endswith(".wav") else wav
            rows_out.append({
                "filename": f"ka__{stem}",
                "language": "ka",
                "ipa": " ".join(toks),
                "text": text,
                "audio": str(wav_path),
                "prompt_audio": str(wav_path),
                "speaker": f"{gender.lower()}_{spk_tag}",
                "gender": gender,
                "duration": dur,
                "split": split,
                "route": "letter_route_mkhedruli_v1_NOT_MIT",
            })
            stats["kept"] += 1
    rows_out.sort(key=lambda r: r["filename"])
    with open(out_p, "w") as fh:
        for r in rows_out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    census = Counter()
    for r in rows_out:
        for t in r["ipa"].split():
            if t in ("pʼ", "tʼ", "kʼ", "pʰ", "tʰ", "kʰ", "b", "d", "ɡ"):
                census[t] += 1
    print(out_p, dict(stats), "census", dict(census))
    return {"path": str(out_p), "sha256": sha(out_p), "n": len(rows_out),
            "stats": dict(stats), "census": dict(census)}


def main():
    ka_dir, out_dir = sys.argv[1], Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    donor_info = build(ka_dir, ["train"], "tr", out_dir / "ka_donor.jsonl")
    dev_info = build(ka_dir, ["dev", "test"], "dev", out_dir / "ka_dev.jsonl")
    receipt = {
        "source": "google/fleurs ka_ge rev 70bb2e84b976b7e960aa89f1c648e09c59f894dd",
        "licence": "CC BY 4.0",
        "licence_status": "RECORDED",
        "language": "ka",
        "manifest_sha256": donor_info["sha256"],
        "dev_manifest_sha256": dev_info["sha256"],
        "builder": "reviews/20261225_phonetic/ka_donor_prep.py",
        "donor_train": donor_info,
        "dev": dev_info,
        "limitations": [
            "speaker = gender+split (PROVISIONAL pseudo-speaker; FLEURS ka_ge has no speaker_id)",
            "IPA = deterministic Mkhedruli letter route, NOT MIT-frontend output (route receipt pending)",
            "qʼ (ყ) rows excluded entirely at utterance level",
        ],
    }
    with open(out_dir / "ka_donor.receipt.json", "w") as fh:
        json.dump(receipt, fh, indent=1, ensure_ascii=False)
    print("WROTE receipt")


if __name__ == "__main__":
    main()
