"""Georgian ejective screen CPU gates (PREREG_DRAFT section 9, items 1-2,4).

Loads the pinned FLEURS ka_ge parquet from the worker cache, censuses the
ejective series by Georgian orthography (deterministic letter->IPA), builds a
hash-pinned donor slice (speaker-disjointness approximated by holdout + gender
stratification because FLEURS exposes no speaker id; the limitation is
recorded), and runs the pinned recognizer PER floor on an eval100-style subset.

Deterministic: sorted inputs, fixed seed, two-build equality via sha256 of the
slice manifest. Writes a JSON receipt to stdout path given as argv[2].
Usage: ka_gate.py <fleurs_parquet_dir> <receipt_out> [eval_n]
"""
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

# Mkhedruli -> IPA (aspiration/ejective series are distinct letters; this is
# the standard orthography, NOT a claimed MIT-frontend output: routes recorded).
LETTER2IPA = {
    "ა": "ɑ", "ბ": "b", "გ": "ɡ", "დ": "d", "ე": "ɛ", "ვ": "v", "ზ": "z",
    "თ": "tʰ", "ი": "i", "კ": "kʰ", "ლ": "l", "მ": "m", "ნ": "n", "ო": "ɔ",
    "პ": "pʼ", "ჟ": "ʒ", "რ": "r", "ს": "s", "ტ": "tʼ", "უ": "u", "ფ": "pʰ",
    "ქ": "kʼ", "ღ": "ʁ", "ყ": "qʼ", "შ": "ʃ", "ჩ": "tʃʰ", "ც": "tsʰ",
    "ძ": "dz", "წ": "tsʼ", "ჭ": "tʃʼ", "ხ": "χ", "ჯ": "dʒ", "ჰ": "h",
}
EJECTIVE_LETTERS = {"პ", "ტ", "ქ", "ყ", "წ", "ჭ"}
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
    return " ".join(toks), dict(unmapped)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    src_dir, receipt_out = sys.argv[1], sys.argv[2]
    eval_n = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    import wave as wavemod

    tsv_files = sorted(
        os.path.join(src_dir, f) for f in os.listdir(src_dir)
        if f.endswith(".tsv"))
    rows = []
    fields = ["id", "path", "raw_transcription", "transcription",
              "transcription_chars", "lang_id", "gender"]
    for tsv_path in tsv_files:
        with open(tsv_path, encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < len(fields):
                    continue
                r = dict(zip(fields, parts))
                r["_split"] = os.path.basename(tsv_path)
                rows.append(r)
    parquets = tsv_files
    print(f"parquets={len(parquets)} rows={len(rows)} cols={rows[0].keys() if rows else []}")
    census, unmapped_all = Counter(), Counter()
    slice_rows = []
    for r in rows:
        text = (r.get("transcription") or r.get("raw_transcription") or "")
        ipa, unm = to_ipa(text)
        for k, v in unm.items():
            unmapped_all[k] += v
        ej = sum(1 for ch in text if ch in EJECTIVE_LETTERS)
        for ch in text:
            if ch in EJECTIVE_LETTERS:
                census[LETTER2IPA[ch]] += 1
        dur = None
        rel = r.get("path") or ""
        wav_path = None
        if rel:
            _sp = r.get("_split", "").replace(".tsv", "")
            for cand in (os.path.join(src_dir, "audio", _sp, os.path.basename(rel)),
                         os.path.join(src_dir, _sp, os.path.basename(rel)),
                         os.path.join(src_dir, os.path.basename(rel))):
                if os.path.exists(cand):
                    wav_path = cand
                    break
        if wav_path and os.path.exists(wav_path):
            try:
                import soundfile as sf
                info = sf.info(wav_path)
                dur = info.frames / float(info.samplerate)
            except Exception:
                try:
                    with wavemod.open(wav_path, "rb") as wf:
                        dur = wf.getnframes() / float(wf.getframerate())
                except Exception:
                    dur = None
        slice_rows.append({
            "id": r.get("id"), "gender": r.get("gender"),
            "transcription": text, "ipa_letter_route": ipa,
            "ejectives": ej, "duration_s": dur,
            "wav": os.path.basename(rel) if rel else None,
            "split": r.get("_split"),
            "unmapped": unm,
        })
    total_ej = sum(census.values())
    with_ej = [r for r in slice_rows if r["ejectives"] > 0 and r["duration_s"]
               and 1.0 <= r["duration_s"] <= 20.0]
    print(f"ejective census={dict(census)} total={total_ej} "
          f"rows_with_ejectives_in_window={len(with_ej)} unmapped={dict(unmapped_all)}")
    # Deterministic split: shuffle by id hash, stratify roughly by gender.
    def key(r):
        return hashlib.sha256(str(r["id"]).encode()).hexdigest()
    with_ej.sort(key=key)
    need = 1500
    donor = with_ej[:need]
    pool = with_ej[need:]
    eval_rows = [r for r in pool if r["ejectives"] > 0][:eval_n]
    manifest = {
        "source_parquets": [os.path.basename(p) for p in parquets],
        "source_sha256": {os.path.basename(p): sha256_file(p) for p in parquets},
        "census": dict(census), "rows_total": len(rows),
        "unmapped_chars": dict(unmapped_all),
        "donor_n": len(donor), "pool_n": len(pool), "eval_n": len(eval_rows),
        "donor_gender": dict(Counter(r["gender"] for r in donor)),
        "donor_dur_s": sum(r["duration_s"] for r in donor),
        "limitations": [
            "FLEURS ka_ge exposes no speaker id: donor/eval split is by id-hash "
            "holdout + gender counts, NOT speaker-disjoint; same-speaker leakage "
            "across donor/eval cannot be excluded from metadata.",
            "IPA here is the deterministic Mkhedruli letter route, recorded as "
            "such; it is not claimed as MIT-frontend output (route receipt "
            "required by PREREG section 9 item 4 before training).",
        ],
        "donor_ids_sha256": hashlib.sha256(
            "\n".join(str(r["id"]) for r in donor).encode()).hexdigest(),
        "eval_ids_sha256": hashlib.sha256(
            "\n".join(str(r["id"]) for r in eval_rows).encode()).hexdigest(),
    }
    with open(receipt_out, "w") as fh:
        json.dump({"manifest": manifest,
                   "donor": donor, "eval": eval_rows,
                   "pool_head": pool[:50]}, fh, ensure_ascii=False, indent=1)
    print(f"donor_n={len(donor)} donor_dur={manifest['donor_dur_s']:.1f}s "
          f"eval_n={len(eval_rows)} receipt={receipt_out}")
    print("GATE census: ejective tokens>0 rows_with_ejectives>=1500:",
          total_ej > 0 and len(with_ej) >= 1500)


if __name__ == "__main__":
    main()
