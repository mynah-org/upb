#!/usr/bin/env python3
"""Build the section-62 eval manifest from the frozen q panel.

Run on a worker (audio paths resolved there):
  build_s62_eval_manifest.py POOL PANEL OUTDIR
Prompt rule verbatim from build_xz_panel2.build (same speaker,
different recording+text, digest choice, segment-holding prompts
only when no free candidate, flagged). FAILS CLOSED if any frozen
panel item has no independent prompt in the pool.
Output rows carry the ar500_eval_manifest field set plus prompt
provenance. Receipt records counts + prompt_holds strata.
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "experiments", "r9", "acq", "xz"))
sys.path.insert(0, "/home/gabriele/upb/experiments/r9/acq/xz")
from build_xz_panel2 import build  # noqa: E402

POOL, PANEL, OUTDIR = sys.argv[1], sys.argv[2], sys.argv[3]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


pool = [json.loads(l) for l in open(POOL)]
panel = [json.loads(l) for l in open(PANEL)]
panel_fns = [r["filename"] for r in panel]
assert len(panel_fns) == len(set(panel_fns)) == 150

rows, info = build(pool, "q")
by_fn = {r["filename"]: r for r in rows}
missing = [fn for fn in panel_fns if fn not in by_fn]
if missing:
    raise SystemExit(f"FAIL CLOSED: panel items without prompt: {missing[:5]}... n={len(missing)}")

out = []
for fn in panel_fns:
    r = by_fn[fn]
    out.append({
        "filename": fn,
        "audio": str(r["audio"]),
        "ipa": str(r["ipa"]),
        "language": str(r.get("language", "ar")),
        "speaker": str(r["speaker"]),
        "duration": r.get("duration"),
        "prompt_audio": str(r["prompt_audio"]),
        "prompt_ipa": str(r["prompt_ipa"]),
        "prompt_filename": str(r["prompt_filename"]),
        "prompt_holds_segment": bool(r["prompt_holds_segment"]),
        "prompt_policy": "explicit_independent",
        "split": "eval",
    })

os.makedirs(OUTDIR, exist_ok=True)
mpath = os.path.join(OUTDIR, "s62_eval_manifest.jsonl")
with open(mpath, "w") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

receipt = {
    "pool": POOL, "pool_sha256": sha(POOL),
    "panel": PANEL, "panel_sha256": sha(PANEL),
    "n_items": len(out),
    "n_speakers": len({r["speaker"] for r in out}),
    "rows_prompt_holds_segment": sum(r["prompt_holds_segment"] for r in out),
    "manifest": mpath, "manifest_sha256": sha(mpath),
    "prompt_rule": info["prompt_rule"],
}
rpath = os.path.join(OUTDIR, "s62_eval_manifest.receipt.json")
json.dump(receipt, open(rpath, "w"), indent=1, ensure_ascii=False)
print(json.dumps(receipt, indent=1, ensure_ascii=False))
