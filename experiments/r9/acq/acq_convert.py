#!/usr/bin/env python3
"""Adapt an evaluator result to the input of an existing scorer (metadata only, written next to the result).
usage: acq_convert.py kab|h1 GEN_RESULTS.json OUT.json LABEL CONDITION_PREFIX [H1_CONDITION]"""
import json
import sys
from pathlib import Path

kind, src, dst, label, prefix = sys.argv[1:6]
src, dst = Path(src), Path(dst)
if dst.parent.resolve() != src.parent.resolve():
    raise SystemExit("the adapted file must sit next to the generation result (relative wav paths)")
run = json.loads(src.read_text(encoding="utf-8"))
recs = [r for r in run["records"] if r["condition"].startswith(prefix)]
if not recs:
    raise SystemExit(f"no records with condition prefix {prefix!r}")
if kind == "kab":
    rows = [json.loads(x) for x in (src.parent / "eval_manifest.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    out = {"records": [{"model": label, "role": r["condition"], "filename": r["filename"], "language": r["language"],
                        "ipa": r["ipa"], "file": r["wav_file"], "seed": r["seed"]} for r in recs if r["seed"] == recs[0]["seed"]],
           "references": [{"filename": r["filename"], "language": r["language"], "ipa": r["ipa"], "audio": r["audio"]} for r in rows]}
else:
    cond = sys.argv[6]
    seed = recs[0]["seed"]
    out = {"records": [{"system": label, "condition": cond, "text_id": r["filename"], "language": r["language"],
                        "tag": r.get("requested_lang"), "file": r["wav_file"], "frames": r["frames"],
                        "hit_max_frames": r["hit_max_frames"], "duration_s": r["duration_s"]}
                       for r in recs if r["seed"] == seed and r["condition"] == prefix]}
dst.write_text(json.dumps(out, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps({"kind": kind, "records": len(out["records"])}))
