#!/usr/bin/env python3
"""Kabyle acquisition set from Common Voice 17 (CC0-1.0, mirror fsicoli/common_voice_17_0), bounded subset.

Reuses the Common Voice helpers of the earlier preparation (prepare_cv.durations / rows_of / choose, imported, not
copied) and mirrors the Tamil row format of prepare_newlang.py ({filename, audio, ipa, language, speaker, duration,
text} + ipa_g2p), absolute audio paths, mono wav at the source rate (PCM 16), as the Tamil set.

Split: TRAIN rows come only from the Common Voice *train* split, restricted to the clips inside the downloaded
shards (kab_train_0, kab_train_1); EVAL rows come only from the *test* split. Common Voice makes these splits
speaker- and sentence-disjoint; this script re-checks both (client_id and the normalised spelling) and drops any
eval row whose normalised sentence also occurs in train (count reported).
Selection (before any audio is read): no digit, up votes > down votes, 2-12 s (Tamil window), every word accepted by
kab_g2p (rows with a non-Kabyle letter are rejected and counted). Speakers are filled round robin with a per-speaker
cap; within a speaker, rows that contain a target letter (ḥ ɛ ṭ ḍ ṣ ẓ q x) come first (stable hash order inside each
group) -- a declared enrichment, reported as target-row share before / after.

usage: kab_build.py OUT_DIR WAV_DIR [--train-hours 10] [--train-cap-min 15] [--eval-hours 1.5] [--eval-cap-s 120] [--eval-min-speaker-s 60]
       [--list-only]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HOME = Path.home()
sys.path.insert(0, str(HOME / "frankenstein-lab/code-L2-a245897/labs/phoneme_tts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_cv  # noqa: E402  (durations, rows_of, choose)
import kab_g2p  # noqa: E402

SNAP = next((HOME / "fable-upb-staging/data/kab_raw/hf_cache/datasets--fsicoli--common_voice_17_0/snapshots").iterdir())
TSV = SNAP / "transcript/kab"
TARS = {"train": [SNAP / "audio/kab/train/kab_train_0.tar", SNAP / "audio/kab/train/kab_train_1.tar"],
        "test": [SNAP / "audio/kab/test/kab_test_0.tar"]}
TARGET_LETTERS = set("ḥɛṭḍṣẓqx")


def h(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def members(tar: Path, cache: Path) -> list:
    if cache.exists():
        return json.loads(cache.read_text())
    with tarfile.open(tar) as t:
        names = [Path(m.name).name for m in t if m.isfile()]
    cache.write_text(json.dumps(names))
    return names


def candidates(split: str, dur: dict, allowed: set, skipped: collections.Counter) -> list:
    rows = prepare_cv.rows_of((TSV / f"{split}.tsv").read_text(encoding="utf-8"), dur, 12.0)
    out = []
    for r in rows:
        if r["clip"] not in allowed:
            skipped[f"{split}_not_in_downloaded_shards"] += 1
            continue
        if r["duration"] < 2.0:
            skipped[f"{split}_under_2s"] += 1
            continue
        g = kab_g2p.text_ipa(r["text"])
        if g is None:
            skipped[f"{split}_g2p_rejected"] += 1
            continue
        ipa, spelling, flags = g
        r.update(ipa=ipa, spelling=spelling, flags=flags,
                 has_target=bool(TARGET_LETTERS & set(kab_g2p.normalise(r["text"]))))
        out.append(r)
    return out


def ordered(rows: list) -> list:
    """per speaker: target-bearing rows first, stable hash order inside each group (choose() keeps list order)"""
    return sorted(rows, key=lambda r: (r["speaker"], not r["has_target"], h(r["clip"])))


def extract(job):
    tar, want, wav_dir = job
    import soundfile as sf
    got = {}
    with tarfile.open(tar) as t:
        for m in t:
            name = Path(m.name).name
            if name not in want:
                continue
            x, sr = sf.read(io.BytesIO(t.extractfile(m).read()), dtype="float32")
            x = x if x.ndim == 1 else x.mean(1)
            p = Path(wav_dir) / (Path(name).stem + ".wav")
            if not p.exists():
                sf.write(str(p), x, sr, subtype="PCM_16")
            got[name] = (str(p), round(len(x) / sr, 3), sr)
    return got


def counts(rows: list) -> dict:
    """token counts per phone: all / unflagged (= usable as a target or twin token)"""
    allc, clean = collections.Counter(), collections.Counter()
    for r in rows:
        for sw, fl in zip(r["spelling"].split(), r["ipa_flags"]):
            phones, _ = kab_g2p.word(sw)
            for p, f in zip(phones, fl):
                b = p.replace("ː", "")
                allc[b] += 1
                if not f or f == "q_voicing":
                    clean[b] += 1
    return {"all": dict(allc.most_common()), "unflagged": dict(clean.most_common())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("wav_dir", type=Path)
    ap.add_argument("--train-hours", type=float, default=10.0)
    ap.add_argument("--train-cap-min", type=float, default=15.0)
    ap.add_argument("--eval-hours", type=float, default=1.5)
    ap.add_argument("--eval-cap-s", type=float, default=120.0)
    ap.add_argument("--eval-min-speaker-s", type=float, default=60.0,
                    help="eval speakers need this much candidate audio (fewer, better-covered eval voices)")
    ap.add_argument("--list-only", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    a.wav_dir.mkdir(parents=True, exist_ok=True)
    dur = prepare_cv.durations((TSV / "clip_durations.tsv").read_text(encoding="utf-8"))
    allowed = {s: set() for s in TARS}
    for s, tars in TARS.items():
        for t in tars:
            allowed[s] |= set(members(t, a.out / f"members_{t.stem}.json"))
    skipped = collections.Counter()
    tr, te = candidates("train", dur, allowed["train"], skipped), candidates("test", dur, allowed["test"], skipped)
    # disjointness re-check
    tr_spk, tr_txt = {r["speaker"] for r in tr}, {r["spelling"] for r in tr}
    full_train_txt = set()
    for r in prepare_cv.rows_of((TSV / "train.tsv").read_text(encoding="utf-8"), dur, 10 ** 9):
        g = kab_g2p.words_of(r["text"])
        full_train_txt.add(" ".join(g))
    n0 = len(te)
    te = [r for r in te if r["speaker"] not in tr_spk and r["spelling"] not in full_train_txt]
    skipped["test_dropped_text_or_speaker_overlap"] = n0 - len(te)
    have = collections.Counter()
    for r in te:
        have[r["speaker"]] += r["duration"]
    n1 = len(te)
    te = [r for r in te if have[r["speaker"]] >= a.eval_min_speaker_s]
    skipped["test_speaker_under_min_audio"] = n1 - len(te)
    pick_tr = prepare_cv.choose(ordered(tr), a.train_hours * 3600, a.train_cap_min * 60)
    pick_te = prepare_cv.choose(ordered(te), a.eval_hours * 3600, a.eval_cap_s)
    info = {"candidates": {"train": len(tr), "test": len(te), "train_speakers": len(tr_spk),
                           "test_speakers": len({r["speaker"] for r in te}),
                           "train_hours": round(sum(r["duration"] for r in tr) / 3600, 2)},
            "target_row_share": {"train_candidates": round(sum(r["has_target"] for r in tr) / max(1, len(tr)), 3),
                                 "train_picked": round(sum(r["has_target"] for r in pick_tr) / max(1, len(pick_tr)), 3),
                                 "eval_candidates": round(sum(r["has_target"] for r in te) / max(1, len(te)), 3),
                                 "eval_picked": round(sum(r["has_target"] for r in pick_te) / max(1, len(pick_te)), 3)},
            "picked": {"train_rows": len(pick_tr), "train_hours_tsv": round(sum(r["duration"] for r in pick_tr) / 3600, 2),
                       "train_speakers": len({r["speaker"] for r in pick_tr}), "eval_rows": len(pick_te),
                       "eval_hours_tsv": round(sum(r["duration"] for r in pick_te) / 3600, 2),
                       "eval_speakers": len({r["speaker"] for r in pick_te})},
            "skipped": dict(skipped)}
    print(json.dumps(info, ensure_ascii=False, indent=1), flush=True)
    if a.list_only:
        return 0
    jobs = []
    for s, pick in (("train", pick_tr), ("test", pick_te)):
        want = {r["clip"] for r in pick}
        jobs += [(str(t), want, str(a.wav_dir)) for t in TARS[s]]
    got = {}
    with ProcessPoolExecutor(3) as ex:
        for g in ex.map(extract, jobs):
            got.update(g)
    res = {}
    for name, pick in (("kab_train", pick_tr), ("kab_eval", pick_te)):
        rows = []
        for r in pick:
            if r["clip"] not in got:
                skipped[name + "_audio_missing"] += 1
                continue
            p, d, sr = got[r["clip"]]
            rows.append({"filename": Path(r["clip"]).stem, "audio": p, "ipa": r["ipa"], "language": "kab",
                         "speaker": "kab-" + r["speaker"][:12], "duration": d, "text": r["text"],
                         "ipa_g2p": r["ipa"], "spelling": r["spelling"], "ipa_flags": r["flags"],
                         "sample_rate": sr, "source": "cv17-" + ("train" if name == "kab_train" else "test")})
        res[name] = rows
        (a.out / f"{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows),
                                             encoding="utf-8")
    # novel words: eval words (spelling) carrying an unflagged target, absent from the training rows
    train_words = {w for r in res["kab_train"] for w in r["spelling"].split()}
    novel = collections.Counter()
    for r in res["kab_eval"]:
        for sw, fl in zip(r["spelling"].split(), r["ipa_flags"]):
            ph, _ = kab_g2p.word(sw)
            if sw not in train_words and any(kab_g2p.is_target(p, f) for p, f in zip(ph, fl)):
                novel["".join(ph)] += 1
    (a.out / "kab_novel_words.json").write_text(json.dumps(
        {"definition": "eval IPA words with >= 1 unflagged target phone whose spelling never occurs in kab_train",
         "n_types": len(novel), "n_tokens": sum(novel.values()), "words": dict(novel.most_common())},
        ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    spk = {k: collections.Counter() for k in res}
    for k, rows in res.items():
        for r in rows:
            spk[k][r["speaker"]] += r["duration"]
    audit = {**info, "skipped": dict(skipped),
             "written": {k: {"rows": len(v), "hours": round(sum(r["duration"] for r in v) / 3600, 3),
                             "speakers": len(spk[k]),
                             "speaker_seconds_max_share": round(max(spk[k].values()) / max(1, sum(spk[k].values())), 4),
                             "sample_rates": dict(collections.Counter(r["sample_rate"] for r in v)),
                             "phone_tokens": counts(v)} for k, v in res.items()},
             "overlap": {"speakers": len(set(spk["kab_train"]) & set(spk["kab_eval"])),
                         "spelling_sentences": len({r["spelling"] for r in res["kab_train"]} & {r["spelling"] for r in res["kab_eval"]})},
             "novel_word_types": len(novel)}
    (a.out / "kab_build_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(audit["written"], ensure_ascii=False)[:4000])
    print("KAB_BUILD_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
