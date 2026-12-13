#!/usr/bin/env python3
"""A STIT generation manifest (stit.generation/0) from generation directories of the pinned evaluator, so that
STIT's own audio observations and paired regression gates read them (`stit observe-audio`, `stit regress`): no
stopping or duration statistic is re-implemented here.

usage: stit_manifest.py OUT.jsonl SYSTEM=GEN_DIR [SYSTEM=GEN_DIR ...]
One row per generated file: item = the sentence id (the same in every system: the matched key is item + seed),
audio = the file's absolute path (WAV, or the FLAC that standalone/audio_to_flac.py left in its place), hit_cap and
frames from the generator's own record, settings = the evaluator's effective configuration plus the weights it
recorded (raw / ema) and the checkpoint's hash. A directory without results.json, a record whose audio is missing
in both forms, or the same (item, seed) twice in one system is an error: a manifest with holes would be read as a
smaller panel."""
import json
import os
import sys


def rows_of(system: str, gen_dir: str) -> list:
    res = os.path.join(gen_dir, "results.json")
    d = json.load(open(res, encoding="utf-8"))
    ck = d["contract"]["checkpoint"]
    settings = {**(d.get("effective_config") or {}), "weights": ck.get("weights"), "checkpoint_sha256": ck.get("sha256"), "checkpoint_step": ck.get("step")}
    out, seen = [], set()
    for r in d["records"]:
        key = (str(r["filename"]), r.get("seed"))
        if key in seen:
            raise SystemExit(f"{res}: {key} twice")
        seen.add(key)
        wav = os.path.join(gen_dir, r["wav_file"])
        audio = wav if os.path.exists(wav) else os.path.splitext(wav)[0] + ".flac"
        if not os.path.exists(audio):
            raise SystemExit(f"{res}: no audio for {key} ({r['wav_file']}, as WAV or FLAC)")
        if r.get("hit_max_frames") is None or r.get("frames") is None:
            raise SystemExit(f"{res}: {key} has no frame count or cap record")
        out.append({"item": str(r["filename"]), "system": system, "seed": r.get("seed"), "audio": os.path.abspath(audio), "lang": str(r["language"]), "ipa": r["ipa"],
                    "condition": str(r.get("condition")), "kind": "sentence", "settings": settings, "hit_cap": bool(r["hit_max_frames"]), "frames": int(r["frames"])})
    if not out:
        raise SystemExit(f"{res}: no record")
    return out


def main(argv):
    if len(argv) < 2:
        print(__doc__, file=sys.stderr); return 2
    out = argv[0]
    if os.path.exists(out):
        print(f"{out} exists", file=sys.stderr); return 6
    rows, names = [], set()
    for spec in argv[1:]:
        system, gen = spec.split("=", 1)
        if system in names:
            raise SystemExit(f"system {system} given twice")
        names.add(system)
        rows += rows_of(system, gen)
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} rows, systems {sorted(names)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
