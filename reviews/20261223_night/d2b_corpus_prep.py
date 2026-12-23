"""D2B corpus prep: FLEURS pt_br parquets -> TRAIN_CTC/VAL_CTC manifest.

- Audio decoded from parquet `audio.bytes` to 16 kHz mono wav on disk.
- IPA targets via UPB training G2P route (labs/phoneme_tts/ipa_words,
  backend("pt","espeak"), keep_stress=False; espeak-ng 1.51). Convention
  verified 60/60 exact vs recipe_eu pool references (2026-12-23).
- Splits follow FLEURS own splits: train+validation -> TRAIN_CTC,
  test -> VAL_CTC (utterance-disjoint; FLEURS exposes no speaker IDs,
  recorded limitation).
- Exclusions (conservative, counted): normalized-IPA equality with any
  battery item; audio md5 equality with any battery audio file;
  QC failures (duration bounds, STIT audio.analyze speech presence).
- Output: <out>/audio/*.wav, <out>/manifest.jsonl, <out>/inventory.json,
  <out>/prep_report.json (counts per exclusion reason, hashes).

usage: python3 d2b_corpus_prep.py <parquet_dir> <battery_pool.jsonl>
       <stit_src> <labs_phoneme_tts_dir> <out_dir>
"""
import hashlib
import json
import os
import sys
import unicodedata

import numpy as np

parq_dir, battery_pool, stit_src, labs_dir, out_dir = sys.argv[1:6]
sys.path.insert(0, stit_src)
sys.path.insert(0, labs_dir)
import soundfile as sf  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from stit.audio import speech_mask  # noqa: E402
from stit.ctc_tail import expected_phones  # noqa: E402
import ipa_words  # noqa: E402

SR = 16000
os.makedirs(os.path.join(out_dir, "audio"), exist_ok=True)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pcm_md5(x16_float):
    xi = np.clip(np.rint(x16_float * 32767.0), -32768, 32767).astype(np.int16)
    return hashlib.md5(xi.tobytes()).hexdigest()


def phone_tuple(ipa):
    return tuple(p for w in ipa.split() for p in expected_phones(w))


report = {"excluded": {}, "kept": {}}


def bump(k):
    report["excluded"][k] = report["excluded"].get(k, 0) + 1


# --- battery overlap sets (fail-closed; review B2) ------------------------
# Route-independent keys: phone tuples via expected_phones and decoded-PCM
# md5 at 16 kHz on BOTH sides. Any missing battery row/path aborts prep.
from scipy.signal import resample_poly  # noqa: E402
from math import gcd  # noqa: E402

batt_tuples = set()
batt_pcm_md5 = set()
batt_pt_count = 0
for line in open(battery_pool):
    r = json.loads(line)
    if r.get("language") != "pt":
        continue
    batt_pt_count += 1
    ipa = r.get("ipa") or ""
    assert ipa.strip(), f"battery row without IPA: {r.get('filename')}"
    batt_tuples.add(phone_tuple(ipa))
    p = r.get("audio") or ""
    assert p and os.path.exists(p), f"battery audio missing: {r.get('filename')} -> {p}"
    x, sr = sf.read(p, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        g = gcd(int(sr), SR)
        x = resample_poly(x, SR // g, int(sr) // g).astype("float32")
    batt_pcm_md5.add(pcm_md5(x))
assert batt_pt_count == 196, f"battery pt count {batt_pt_count} != 196 (wrong pool?)"
assert batt_tuples and batt_pcm_md5, "battery exclusion sets empty (fail open)"
print(f"battery sets: tuples={len(batt_tuples)} pcm_md5={len(batt_pcm_md5)} pt={batt_pt_count}", flush=True)

be = ipa_words.backend("pt", "espeak")
inventory = set()
rows_out = []


split_counter = {}


def process(parquet_file, split_name):
    """Returns (n_in, n_kept, n_excluded) for accounting asserts."""
    t = pq.read_table(parquet_file)
    data = t.to_pylist()
    kept = 0
    excl0 = sum(report["excluded"].values())
    for row in data:
        text = (row.get("transcription") or "").strip()
        raw = (row.get("raw_transcription") or "").strip()
        if not text:
            bump("no_transcript")
            continue
        words = text.split()
        try:
            ipa_words_out = ipa_words.phonemize_words(be, words, False)
        except Exception:
            bump("g2p_error")
            continue
        if len(ipa_words_out) != len(words):
            bump("g2p_word_mismatch")
            continue
        ipa = " ".join(ipa_words_out)
        if not ipa.strip():
            bump("g2p_empty")
            continue
        phones = list(phone_tuple(ipa))
        if not phones:
            bump("no_phones")
            continue
        if tuple(phones) in batt_tuples:
            bump("phone_tuple_overlap_battery")
            continue
        audio = row.get("audio") or {}
        bts = audio.get("bytes")
        if not bts:
            bump("no_audio_bytes")
            continue
        try:
            x, sr = sf.read(__import__("io").BytesIO(bts), dtype="float32", always_2d=True)
        except Exception:
            bump("audio_decode_error")
            continue
        x = x.mean(axis=1)
        if sr != SR:
            bump("unexpected_sr")
            continue
        amd5 = hashlib.md5(bts).hexdigest()
        if pcm_md5(x) in batt_pcm_md5:
            bump("pcm_overlap_battery")
            continue
        dur = len(x) / SR
        if dur < 0.5 or dur > 30.0:
            bump("duration_bounds")
            continue
        # QC BEFORE writing (review M6): STIT speech presence required.
        try:
            has_speech = bool(speech_mask(x, SR).any())
        except Exception:
            bump("stit_qc_error")
            continue
        if not has_speech:
            bump("no_speech_qc")
            continue
        n = split_counter.get(split_name, 0)
        split_counter[split_name] = n + 1
        fn = f"fleurs_ptbr_{split_name}_{n:05d}.wav"
        path = os.path.join(out_dir, "audio", fn)
        assert not os.path.exists(path), f"filename collision: {path}"
        sf.write(path, x, SR)
        inventory.update(phones)
        part = "VAL_CTC" if split_name == "test" else "TRAIN_CTC"
        rows_out.append({
            "filename": fn[:-4], "audio": path, "text": text,
            "raw_text": raw, "ipa": ipa, "duration": round(dur, 3),
            "split": part, "source": f"google/fleurs pt_br {split_name}",
            "frontend_route": "hybrid.tts.phonemes ipa_words backend(pt,espeak) keep_stress=False (espeak-ng 1.51 TRAINED_ESPEAK; declared pt route in frontend eu profile, convention verified 60/60 vs pool references)",
            "audio_md5": amd5})
        kept += 1
    n_in = len(data)
    n_excl = sum(report["excluded"].values()) - excl0
    assert n_in == kept + n_excl, \
        f"{split_name} accounting broken: in={n_in} kept={kept} excl={n_excl}"
    report["kept"][split_name] = report["kept"].get(split_name, 0) + kept
    report.setdefault("inputs", {})[split_name] = \
        report.get("inputs", {}).get(split_name, 0) + n_in
    print(f"{split_name}: in={n_in} kept={kept} excl={n_excl}", flush=True)


for split_name in ("train", "validation", "test"):
    cand = [f for f in os.listdir(parq_dir) if f.startswith(split_name)]
    assert cand, f"no parquet for {split_name} in {parq_dir}: {os.listdir(parq_dir)}"
    for f in sorted(cand):
        process(os.path.join(parq_dir, f), split_name)

# battery phones into inventory (union; recognizer must cover battery)
for line in open(battery_pool):
    r = json.loads(line)
    if r.get("language") == "pt":
        for w in (r.get("ipa") or "").split():
            inventory.update(expected_phones(w))

with open(os.path.join(out_dir, "manifest.jsonl"), "w") as fh:
    for r in rows_out:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
inv = sorted(inventory)
with open(os.path.join(out_dir, "inventory.json"), "w") as fh:
    json.dump({"phones": inv, "n": len(inv)}, fh, ensure_ascii=False, indent=1)
report["inventory_n"] = len(inv)
report["rows_total"] = len(rows_out)
report["train_ctc"] = sum(1 for r in rows_out if r["split"] == "TRAIN_CTC")
report["val_ctc"] = sum(1 for r in rows_out if r["split"] == "VAL_CTC")
report["train_hours"] = round(sum(r["duration"] for r in rows_out if r["split"] == "TRAIN_CTC") / 3600, 3)
report["val_hours"] = round(sum(r["duration"] for r in rows_out if r["split"] == "VAL_CTC") / 3600, 3)
# Provenance + pre-registered gates (review M4/M7/M8)
report["battery_pool_sha256"] = sha256_file(battery_pool)
report["battery_pt_count"] = batt_pt_count
report["stit_src"] = stit_src
report["parquet_files_sha256"] = {
    f: sha256_file(os.path.join(parq_dir, f))
    for f in sorted(os.listdir(parq_dir)) if f.endswith(".parquet")}
try:
    report["espeak_backend_version"] = str(be.version())
except Exception:
    report["espeak_backend_version"] = "unknown"
report["inventory_sha256"] = sha256_file(os.path.join(out_dir, "inventory.json"))
report["manifest_sha256"] = sha256_file(os.path.join(out_dir, "manifest.jsonl"))
n_in_total = sum(report.get("inputs", {}).values())
g2p_fail = sum(report["excluded"].get(k, 0) for k in
               ("g2p_error", "g2p_word_mismatch", "g2p_empty"))
report["g2p_fail_rate"] = round(g2p_fail / max(n_in_total, 1), 5)
assert report["g2p_fail_rate"] <= 0.01, f"G2P failure rate {report['g2p_fail_rate']} > 1%"
assert report["train_hours"] >= 1.5, f"train hours {report['train_hours']} < 1.5 minimum"
with open(os.path.join(out_dir, "prep_report.json"), "w") as fh:
    json.dump(report, fh, indent=1)
print(json.dumps(report, indent=1))
print("DONE")
