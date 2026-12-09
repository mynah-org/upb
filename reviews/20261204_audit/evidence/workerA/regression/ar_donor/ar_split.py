#!/usr/bin/env python3
"""Audit-filtered, speaker-disjoint Arabic donor candidate split (CV17-ar only). CPU, read-only on audio.

Row filters (reasons counted in split_stats.json; excluded rows listed in excluded.jsonl):
  scan_defect     STIT scan flags near_silent / clipped / low_snr / silent (Kabyle kab_quality.py rule + silent)
  scan_missing    no scan record
  flags_absent    ipa_flags could not be aligned with the segmenter
  dup_speaker_text  same speaker, same spelling (first filename kept)
Held-out: 200 CV17 TEST speakers with >= 3 passing rows, chosen by sha256(speaker + SALT); all their rows ->
ar_heldout_all.jsonl, at most 8 per speaker -> ar_eval.jsonl. No training row may share a speaker with them, and
training rows whose spelling occurs in the held-out set are dropped (text_in_heldout).
Train: every other CV17 row (train, validation, other test speakers) of speakers with >= 2 passing rows (an
independent same-speaker prompt must exist) -> ar_train_full.jsonl; plus ar_train_k1match.jsonl = round-robin over
speakers (hash order, <= CAP rows each) up to the hours of Kabyle K1 (run/kab1b/kab_train.jsonl).
Prompts: prompt_audio / prompt_filename / prompt_text / prompt_speaker = another row of the same speaker with a
different spelling (independent recording, never the target itself); eval prompts come from the speaker's
held-out rows outside ar_eval when possible.
usage: ar_split.py POOL.jsonl SCAN_RECORDS.jsonl OUT_DIR [--heldout-speakers 200] [--cap 80]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

HOME = Path.home()
sys.path.insert(0, str(Path(__file__).resolve().parent / "stit_06ba2d8/src"))
from stit.scan import FLAGS  # noqa: E402

SALT = "ar_donor_20261204"
DROP = ("near_silent", "clipped", "low_snr", "silent")


def h(s):
    return hashlib.sha256((s + SALT).encode()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pool", type=Path)
    ap.add_argument("scan", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--heldout-speakers", type=int, default=200)
    ap.add_argument("--cap", type=int, default=80)
    ap.add_argument("--eval-cap", type=int, default=8)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    scan = {}
    for l in open(a.scan, encoding="utf-8"):
        r = json.loads(l)
        scan[r["path"]] = r
    st = collections.Counter()
    excl = []
    keep = []
    seen = set()
    for l in open(a.pool, encoding="utf-8"):
        r = json.loads(l)
        if not r["source"].startswith("cv17"):
            continue
        st["cv_rows"] += 1
        s = scan.get(r["audio"])
        if s is None or s.get("status") != "MEASURED":
            excl.append({"filename": r["filename"], "reason": "scan_missing"})
            continue
        fl = [k for k, f in FLAGS.items() if f(s["measures"])]
        bad = [k for k in fl if k in DROP]
        if bad:
            excl.append({"filename": r["filename"], "reason": "scan_defect", "flags": bad})
            st["scan_defect"] += 1
            continue
        if r["ipa_flags"] is None:
            excl.append({"filename": r["filename"], "reason": "flags_absent"})
            st["flags_absent"] += 1
            continue
        k = (r["speaker"], r["spelling"])
        if k in seen:
            excl.append({"filename": r["filename"], "reason": "dup_speaker_text"})
            st["dup_speaker_text"] += 1
            continue
        seen.add(k)
        r["scan_flags"] = fl
        keep.append(r)
    keep.sort(key=lambda r: r["filename"])
    by_spk = collections.defaultdict(list)
    for r in keep:
        by_spk[r["speaker"]].append(r)
    test_spk = sorted({r["speaker"] for r in keep if r["source"] == "cv17-test" and len(by_spk[r["speaker"]]) >= 3}, key=h)
    held = set(test_spk[: a.heldout_speakers])
    held_rows = [r for r in keep if r["speaker"] in held]
    held_text = {r["spelling"] for r in held_rows}
    train = []
    for r in keep:
        if r["speaker"] in held:
            continue
        if r["spelling"] in held_text:
            excl.append({"filename": r["filename"], "reason": "text_in_heldout"})
            st["text_in_heldout"] += 1
            continue
        train.append(r)
    tr_spk = collections.defaultdict(list)
    for r in train:
        tr_spk[r["speaker"]].append(r)
    train = [r for r in train if len(tr_spk[r["speaker"]]) >= 2]
    st["dropped_single_row_speaker"] = sum(len(v) == 1 for v in tr_spk.values())

    def add_prompts(rows, pool_of):
        out = []
        for r in rows:
            cands = sorted((x for x in pool_of[r["speaker"]] if x["filename"] != r["filename"] and x["spelling"] != r["spelling"]),
                           key=lambda x: h(r["filename"] + x["filename"]))
            if not cands:
                st["no_prompt"] += 1
                continue
            p = cands[0]
            out.append({**r, "prompt_audio": p["audio"], "prompt_filename": p["filename"], "prompt_text": p["text"],
                        "prompt_speaker": p["speaker"], "prompt_relation": "independent_same_speaker"})
        return out

    tr_pool = collections.defaultdict(list)
    for r in train:
        tr_pool[r["speaker"]].append(r)
    train_full = add_prompts(train, tr_pool)
    for r in train_full:
        r["split"] = "train"
    # Kabyle K1 hours
    kab = [json.loads(l) for l in open(HOME / "fable-upb-staging/run/kab1b/kab_train.jsonl", encoding="utf-8")]
    kab_h = sum(r["duration"] for r in kab) / 3600
    rr = collections.defaultdict(list)
    for r in train_full:
        rr[r["speaker"]].append(r)
    for v in rr.values():
        v.sort(key=lambda x: h(x["filename"]))
    order = sorted(rr, key=h)
    k1, tot, i = [], 0.0, 0
    while tot < kab_h * 3600 and i < a.cap:
        for s in order:
            if i < len(rr[s]) and tot < kab_h * 3600:
                k1.append(rr[s][i])
                tot += rr[s][i]["duration"]
        i += 1
    # held-out: eval rows capped per speaker, prompts preferably from the speaker's other held-out rows
    hs = collections.defaultdict(list)
    for r in held_rows:
        hs[r["speaker"]].append(r)
    ev = []
    for s in sorted(hs, key=h):
        ev += sorted(hs[s], key=lambda x: h(x["filename"]))[: a.eval_cap]
    ev = add_prompts(ev, hs)
    for r in ev:
        r["split"] = "eval"
    held_all = add_prompts(held_rows, hs)
    for r in held_all:
        r["split"] = "heldout"

    def dump(name, rows):
        with open(a.out / name, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dump("ar_train_full.jsonl", train_full)
    dump("ar_train_k1match.jsonl", k1)
    dump("ar_heldout_all.jsonl", held_all)
    dump("ar_eval.jsonl", ev)
    dump("excluded.jsonl", excl)
    spk = lambda rows: len({r["speaker"] for r in rows})  # noqa: E731
    hrs = lambda rows: round(sum(r["duration"] for r in rows) / 3600, 2)  # noqa: E731
    st.update({})
    rep = {"filters": dict(st), "kabyle_k1_hours": round(kab_h, 2), "cap_rows_per_speaker_k1match": a.cap,
           "sets": {n: {"rows": len(x), "hours": hrs(x), "speakers": spk(x),
                        "max_speaker_share": round(max(collections.Counter(r["speaker"] for r in x).values()) / len(x), 4),
                        "vowels_written_rows": sum(r["vowels"] == "written" for r in x),
                        "by_source": dict(collections.Counter(r["source"] for r in x))}
                    for n, x in (("train_full", train_full), ("train_k1match", k1), ("heldout_all", held_all), ("eval", ev))},
           "speaker_overlap_train_heldout": len({r["speaker"] for r in train_full} & held),
           "text_overlap_train_heldout": len({r["spelling"] for r in train_full} & held_text)}
    (a.out / "split_stats.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
