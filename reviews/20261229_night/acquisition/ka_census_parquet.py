#!/usr/bin/env python3
"""KA-VEL2 VE1 remainder census from FLEURS ka_ge parquet (test+validation).

Letter route + exclusions replicated from reviews/20261225_phonetic/
ka_donor_prep.py (q2 rows out, unmapped out, duration [2,20] out);
PRIMARY ctx from ka_readout.py. Used-id subtraction by TEXT join against
dose panel (ka_panel) + KAVEL v1/v2 panels + KABIG-vel donor rows, since
parquet ids do not match donor filename ids. Deterministic JSON out.
usage (worker cpu.sh): ka_census_parquet.py WORKER_DIR OUT.json
"""
import hashlib
import io
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import soundfile as sf

LETTER2IPA = {
    "ა": "ɑ", "ბ": "b", "გ": "ɡ", "დ": "d", "ე": "ɛ", "ვ": "v", "ზ": "z",
    "თ": "tʰ", "ი": "i", "კ": "kʰ", "ლ": "l", "მ": "m", "ნ": "n", "ო": "ɔ",
    "პ": "pʼ", "ჟ": "ʒ", "რ": "r", "ს": "s", "ტ": "tʼ", "უ": "u", "ფ": "pʰ",
    "ქ": "kʼ", "ღ": "ʁ", "ყ": "qʼ", "შ": "ʃ", "ჩ": "tʃʰ", "ც": "tsʰ",
    "ძ": "dz", "წ": "tsʼ", "ჭ": "tʃʼ", "ხ": "χ", "ჯ": "dʒ", "ჰ": "h",
}
PUNCT = set(".,!?;:—«»„“”‘’()[]{}<>\"'")
VOW = {"ɑ", "ɛ", "i", "ɔ", "u"}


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


def ctx_of(toks, idx):
    prev = toks[idx - 1] if idx > 0 else "|"
    nxt = toks[idx + 1] if idx + 1 < len(toks) else "|"
    if prev in VOW and nxt in VOW:
        return "intervocalic"
    if prev == "|" and nxt in VOW:
        return "initial"
    return "other"


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def main():
    W = Path(sys.argv[1])
    ST1 = Path("/home/gabriele/upb-runtime/staging-ka1")
    S0 = Path("/home/gabriele/upb-runtime/staging-stage0")
    dump = load(ST1 / "readout_big_fs0_pertoken.jsonl")
    kabig_vel = {r["sentence_id"] for r in dump if r.get("place") == "vel" and r.get("cls") == "EJ"}
    donor = load(ST1 / "ka_donor.jsonl")
    used_texts = set()
    for rows, key in ((load(ST1 / "ka_panel.jsonl"), "text"),
                      (load(S0 / "kavel_v1/kavel_v1_panel.jsonl"), "text"),
                      (load(S0 / "kavel_v2/kavel_v2add_panel.jsonl"), "text")):
        used_texts |= {str(r.get(key)) for r in rows}
    used_texts |= {str(r.get("text")) for r in donor if str(r.get("filename")) in kabig_vel}

    report = {"used_texts_n": len(used_texts), "per_split": {}, "total": Counter()}
    for split in ("test", "validation"):
        p = W / "fleurs_ka" / "ka_ge" / split / "0000.parquet"
        df = pd.read_parquet(p)
        c = Counter()
        c["raw_rows"] = len(df)
        text_col = "transcription" if "transcription" in df.columns else "raw_transcription"
        for _, row in df.iterrows():
            text = str(row[text_col])
            if "ყ" in text:
                c["q_excluded"] += 1
                continue
            toks, unm = to_ipa(text)
            if unm:
                c["unmapped_excluded"] += 1
                continue
            audio = row["audio"]
            raw = audio.get("bytes") if isinstance(audio, dict) else None
            if raw is None:
                c["no_audio_bytes"] += 1
                continue
            info = sf.info(io.BytesIO(raw))
            dur = info.frames / float(info.samplerate)
            if not (2.0 <= dur <= 20.0):
                c["duration_excluded"] += 1
                continue
            c["kept"] += 1
            k_any = primary = 0
            for i, t in enumerate(toks):
                if t == "kʼ":
                    k_any += 1
                    if ctx_of(toks, i) in ("intervocalic", "initial"):
                        primary += 1
            c["k_any_tokens"] += k_any
            c["primary_tokens"] += primary
            is_used = text in used_texts
            c["rows_used_text"] += int(is_used)
            if not is_used:
                c["supply_rows"] += 1
                c["supply_k_any"] += k_any
                c["supply_primary_tokens"] += primary
                c["supply_rows_with_primary"] += int(primary > 0)
        report["per_split"][split] = dict(c)
        report["total"].update(c)
        print(split, dict(c))
    report["total"] = dict(report["total"])
    report["targets"] = {"paired_primary_tokens": 150, "sentence_clusters": 100}
    report["parquet_sha256"] = {
        s: hashlib.sha256((W / "fleurs_ka" / "ka_ge" / s / "0000.parquet").read_bytes()).hexdigest()
        for s in ("test", "validation")}
    json.dump(report, open(sys.argv[2], "w"), indent=1, sort_keys=True, ensure_ascii=False)
    print("wrote", sys.argv[2])


if __name__ == "__main__":
    main()
