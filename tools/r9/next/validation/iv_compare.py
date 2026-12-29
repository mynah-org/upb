#!/usr/bin/env python3
"""Comparison of two generations of the same rows by the pinned evaluator, one standard and one through a launcher.

  parity BASE_DIR OTHER_DIR OUT.json
      Every recording of the standard run must exist in the other with the same frames, cap flag, EOS trace and
      audio bytes (sha256 of the wav), and nothing else may exist. Used for the null intervention (bit parity).
  effect BASE_DIR IV_DIR OUT.json
      Reads IV_DIR/intervention.json. Recordings whose text had NO selected token (front site) and NO patched
      position (output site) must be bit-identical to the standard run (locality at the level of the whole output),
      and at least `min_untouched` such recordings must exist (default 1: on a panel where every row is touched the
      check would be empty); touched recordings are compared and at least `min_changed` (default 1) must differ, or
      the intervention did not reach the generation. A recording whose audio or trace is missing on either side is
      a failure, never a "change". A language override touches every recording: only the counts are reported.
BASE_DIR holds results.json; the other holds results.json or results.intervened.json. Exit 0 / 4."""
from __future__ import annotations

import hashlib
import json
import os
import sys


def sha(path: str) -> str | None:
    if not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(d: str) -> dict:
    for name in ("results.json", "results.intervened.json"):
        p = os.path.join(d, name)
        if os.path.exists(p):
            res = json.load(open(p, encoding="utf-8"))
            break
    else:
        raise FileNotFoundError(f"no result in {d}")
    traces = {}
    tp = os.path.join(d, "eos_traces.jsonl")
    if os.path.exists(tp):
        for line in open(tp, encoding="utf-8"):
            if line.strip():
                t = json.loads(line)
                traces[(t["condition"], t["filename"], t["seed"])] = t["eos"]
    out = {}
    for r in res.get("records") or []:
        k = (r["condition"], r["filename"], r["seed"])
        if k in out:
            raise ValueError(f"duplicate record {k}")
        out[k] = {"frames": r["frames"], "hit_max_frames": r["hit_max_frames"], "ipa": r["ipa"], "wav_sha256": sha(os.path.join(d, r["wav_file"])), "trace": traces.get(k)}
    return {"status": res.get("status"), "records": out}


def same(a: dict, b: dict) -> bool:
    return all(a[k] == b[k] and a[k] is not None for k in ("frames", "hit_max_frames", "wav_sha256", "trace"))


def parity(base: dict, other: dict) -> dict:
    A, B = base["records"], other["records"]
    missing, extra = sorted(set(A) - set(B)), sorted(set(B) - set(A))
    diff = [list(k) for k in sorted(set(A) & set(B)) if not same(A[k], B[k])]
    ok = base["status"] == other["status"] == "COMPLETE" and bool(A) and not missing and not extra and not diff
    return {"schema": "upb-iv-parity/1", "status": "COMPLETE" if ok else "FAILED", "records": len(A), "missing": [list(k) for k in missing][:10],
            "extra": [list(k) for k in extra][:10], "differing": diff[:10], "n_differing": len(diff)}


def effect(base: dict, iv: dict, record: dict, min_changed: int = 1, min_untouched: int = 1, all_touched_change: bool = False) -> dict:
    A, B = base["records"], iv["records"]
    spec = record["specification"]
    per_text = "language" not in spec
    texts = record.get("texts") or {}
    problems, changed, unchanged_selected, leaked, untouched = [], 0, 0, [], 0
    if set(A) != set(B):
        problems.append(f"record sets differ ({len(set(A) ^ set(B))} keys)")
    for k in sorted(set(A) & set(B)):
        t = texts.get(hashlib.sha256(A[k]["ipa"].encode()).hexdigest())
        if t is None:
            problems.append(f"{k[1]}: the launcher logged no encoding of this text")
            continue
        if any(x[f] is None for x in (A[k], B[k]) for f in ("wav_sha256", "trace")):
            problems.append(f"{k[1]}: audio or EOS trace missing")
            continue
        differs = not same(A[k], B[k])
        if per_text and not t.get("selected") and not t.get("patched"):
            untouched += 1
            if differs:
                leaked.append(k[1])
        else:
            changed += differs
            unchanged_selected += not differs
    if leaked:
        problems.append(f"{len(leaked)} recordings without a selected token changed (first: {leaked[:3]})")
    if changed < min_changed:
        problems.append(f"{changed} recordings changed, at least {min_changed} expected")
    if all_touched_change and unchanged_selected:
        problems.append(f"{unchanged_selected} recordings with a selected token did not change")
    if per_text and untouched < min_untouched:
        problems.append(f"{untouched} untouched recordings, at least {min_untouched} needed for the locality check to mean anything")
    ok = base["status"] == iv["status"] == "COMPLETE" and record.get("status") == "COMPLETE" and not record.get("null") and not problems
    return {"schema": "upb-iv-effect/1", "status": "COMPLETE" if ok else "FAILED", "records": len(A), "per_text_selection": per_text,
            "tokens_selected_total": record.get("tokens_selected_total"), "changed": changed, "selected_but_identical": unchanged_selected,
            "untouched_verified_identical": untouched - len(leaked), "problems": problems}


def main(argv: list[str]) -> int:
    mode, a, b, out = argv[:4]
    A, B = load(a), load(b)
    body = parity(A, B) if mode == "parity" else effect(A, B, json.load(open(os.path.join(b, "intervention.json"), encoding="utf-8")), all_touched_change="--all-touched-change" in argv)
    body.update({"base": a, "other": b})
    with open(out + ".tmp", "w", encoding="utf-8") as f:
        json.dump(body, f, ensure_ascii=False, indent=1); f.flush(); os.fsync(f.fileno())
    os.replace(out + ".tmp", out)
    print(json.dumps(body, ensure_ascii=False))
    return 0 if body["status"] == "COMPLETE" else 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
