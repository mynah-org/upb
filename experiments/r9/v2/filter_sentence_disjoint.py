#!/usr/bin/env python3
"""Sentence-disjoint variant of a training manifest: drops every training row cut from a sentence that the
dev / test manifests also contain (same language, same full label). Audio is shared with the source pool.
Also writes, per dev / test row, whether its sentence occurs in the BASE training manifest and in the source
pool, so earlier evaluations can be stratified.
usage: filter_sentence_disjoint.py POOL_TRAIN.jsonl BASE_DIR OUT_DIR"""
import collections
import json
import sys
from pathlib import Path

pool, base, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
if (out / "train.jsonl").exists():
    sys.exit("refusing to overwrite")
out.mkdir(parents=True, exist_ok=True)
load = lambda p: [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]  # noqa: E731
full = lambda r: str((r.get("split") or {}).get("ipa_full") or r["ipa"]).strip()  # noqa: E731
rows, base_train = load(pool), load(base / "train.jsonl")
held = {s: load(base / f"{s}.jsonl") for s in ("dev", "test")}
held_sent = {(r["language"], full(r)) for rs in held.values() for r in rs}
keep = [r for r in rows if (r["language"], full(r)) not in held_sent]
removed = collections.Counter(r["language"] for r in rows if (r["language"], full(r)) in held_sent)
(out / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep), encoding="utf-8")
in_base = {(r["language"], full(r)) for r in base_train}
in_pool = {(r["language"], full(r)) for r in rows}
flags = {s: {r["filename"]: {"language": r["language"], "sentence_in_base_train": (r["language"], full(r)) in in_base,
                             "sentence_in_pool": (r["language"], full(r)) in in_pool} for r in rs} for s, rs in held.items()}
(out / "heldout_sentence_flags.json").write_text(json.dumps(flags, ensure_ascii=False) + "\n", encoding="utf-8")
audit = {"source": str(pool), "rows_in": len(rows), "rows_kept": len(keep), "removed_by_language": dict(removed),
         "hours_kept": round(sum(float(r["duration"]) for r in keep) / 3600, 3),
         "rows_by_language": dict(collections.Counter(r["language"] for r in keep))}
(out / "pool_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(json.dumps(audit, ensure_ascii=False))
