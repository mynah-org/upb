#!/usr/bin/env python3
"""Larger contract-clean training pool for the seven UPB-native languages (CPU only, new files only).

Keeps every training row of the base clean manifest and adds unseen recordings from the aligned source corpus,
split with the base manifest's own rule (regression/enc_cond/build_clean_mls23.py: prompt = start .. widest
inter-word pause with a word end in [2, 5] s, target = rest, >= 1.5 s of target, 0.1 s margin). A recording
used anywhere in the base train / dev / test manifests is never added; for the reader corpus the readers of
dev / test are excluded as speakers. Labels are the source corpus's own IPA (same lineage as the base rows).

usage: build_pool.py BASE_DIR SOURCE_ALIGNED.jsonl DST_DIR CAP_PER_LANGUAGE
"""
import collections
import hashlib
import json
import sys
from pathlib import Path

import soundfile as sf

BASE, SOURCE, DST, CAP = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
LANG_OF = {"recipe_eu/data/en": "en", "recipe_eu/data/hi": "hi", "recipe_eu/data/cs": "cs", "recipe_eu/data/cs.cv": "cs",
           "mls_itv": "it", "recipe_eu/data/it.fleurs": "it", "recipe_africa/data/sw": "sw",
           "recipe_africa/data/sw.cv": "sw", "recipe_africa/data/yo": "yo"}
LANGS = ("cs", "en", "hi", "it", "sw", "xh", "yo")
if (DST / "train.jsonl").exists():
    sys.exit(f"{DST}/train.jsonl exists: refusing to overwrite")
W = DST / "wav"
(W / "prompt").mkdir(parents=True, exist_ok=True)
(W / "target").mkdir(parents=True, exist_ok=True)


def source_of(row: dict) -> str:
    return (row.get("split") or {}).get("source_audio") or row["audio"]


used, heldout_speakers, base_train = set(), set(), []
for split in ("train", "dev", "test"):
    for line in open(BASE / f"{split}.jsonl", encoding="utf-8"):
        r = json.loads(line)
        used.add(source_of(r))
        if r.get("prompt_audio"):
            used.add(r["prompt_audio"])
        if split != "train":
            heldout_speakers.add((r["language"], str(r["speaker"])))
        elif r["language"] in LANGS:
            base_train.append(r)

counts = collections.Counter(r["language"] for r in base_train)
stats = collections.defaultdict(collections.Counter)
seen, candidates = set(), collections.defaultdict(list)
for line in open(SOURCE, encoding="utf-8"):
    r = json.loads(line)
    path = r["path"]
    key = path.split("/phon/")[1].rsplit("/", 2)[0]
    lang = LANG_OF.get(key)
    if lang is None or path in seen:
        continue
    seen.add(path)
    if path in used:
        stats[lang]["excluded_used_in_base"] += 1
        continue
    stem = Path(path).stem
    speaker = f"it-{stem.split('_')[0]}" if key == "mls_itv" else f"{lang}-utt-{stem}"
    if key == "mls_itv" and any(lg == "it" and (s == speaker or s.split("-")[-1] == stem.split("_")[0]) for lg, s in heldout_speakers):
        stats[lang]["excluded_heldout_speaker"] += 1
        continue
    candidates[lang].append((hashlib.sha256(path.encode()).hexdigest(), key, speaker, r))

added = []
for lang in sorted(candidates):
    for _, key, speaker, r in sorted(candidates[lang], key=lambda c: c[0]):
        path = r["path"]
        if counts[lang] >= CAP:
            stats[lang]["not_needed_over_cap"] += 1
            continue
        allw = r.get("words") or []
        ws = [w for w in allw if w.get("start") is not None and w.get("end") is not None]
        mw = r["transcript"].split()
        if len(ws) < 6 or len(ws) != len(allw):
            stats[lang]["dropped_no_alignment"] += 1
            continue
        if len(mw) != len(allw):
            stats[lang]["dropped_ipa_word_mismatch"] += 1
            continue
        best = None
        for k in range(2, len(ws) - 3):
            e, s = ws[k - 1]["end"], ws[k]["start"]
            gap = s - e
            if 2.0 <= e <= 5.0 and gap >= 0.06 and ws[-1]["end"] - s >= 1.5 and (best is None or gap > best[1]):
                best = (k, gap)
        if best is None:
            stats[lang]["dropped_no_pause"] += 1
            continue
        k, gap = best
        m = min(gap / 2, 0.1)
        try:
            x, sr = sf.read(path, dtype="float32", always_2d=True)
        except Exception:
            stats[lang]["dropped_unreadable"] += 1
            continue
        x = x.mean(1)
        a, b = int((ws[k - 1]["end"] + m) * sr), int(max(0.0, ws[k]["start"] - m) * sr)
        if a < sr or len(x) - b < 1.5 * sr or b < a or (len(x) - b) / sr > 20.0:
            stats[lang]["dropped_short_or_long"] += 1
            continue
        name = f"{lang}__r9__{Path(path).stem}"
        pf, tf = W / "prompt" / (name + ".wav"), W / "target" / (name + ".wav")
        sf.write(pf, x[:a], sr)
        sf.write(tf, x[b:], sr)
        added.append({"filename": name, "audio": str(tf), "ipa": " ".join(mw[k:]), "language": lang,
                      "duration": round((len(x) - b) / sr, 3), "speaker": speaker, "prompt_audio": str(pf),
                      "self_prompt": True, "source_corpus": key,
                      "split": {"source_audio": path, "source_duration": r["duration"], "prompt_s": round(a / sr, 3),
                                "target_start_s": round(b / sr, 3), "pause_s": round(gap, 3), "words_prompt": k,
                                "words_target": len(ws) - k, "ipa_full": r["transcript"]}})
        counts[lang] += 1
        stats[lang]["added"] += 1

rows = base_train + added
# every row must point at its own recording (2026-12-09: a stale loop variable gave all rows one source)
sources = [r["split"]["source_audio"] for r in added]
assert len(set(sources)) == len(sources) and len({r["audio"] for r in rows}) == len(rows), "rows share audio"
assert all(Path(r["split"]["source_audio"]).stem in r["filename"] for r in added)
(DST / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
audit = {"rule": __doc__.split("usage:")[0].strip(), "base": str(BASE), "source": str(SOURCE), "cap": CAP,
         "rows": len(rows), "base_rows": len(base_train), "added_rows": len(added),
         "hours": round(sum(float(r["duration"]) for r in rows) / 3600, 3),
         "per_language": {lg: {"rows": counts[lg], "base_rows": sum(r["language"] == lg for r in base_train),
                               "hours": round(sum(float(r["duration"]) for r in rows if r["language"] == lg) / 3600, 3),
                               **dict(stats[lg])} for lg in LANGS}}
(DST / "pool_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(json.dumps({k: audit[k] for k in ("rows", "base_rows", "added_rows", "hours", "per_language")}, indent=1))
