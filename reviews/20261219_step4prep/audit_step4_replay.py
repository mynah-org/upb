#!/usr/bin/env python3
"""Independent audit of the step-4 trimmed replay union pool (dgx, CPU-only).

Separate code path from build_step4_replay.py: kept/dropped counts are
recomputed by GROUP ARITHMETIC (kept = self-exempt rows + non-self rows in
(language,speaker) groups of size >= 2; no Random mate picks), the union is
rebuilt with a plain dict-by-filename loop, and object equality against the
two source manifests is checked row by row. Actual audio durations are
measured with soundfile info (the cache_audio_rows stage the builder does
not simulate) to give the final predicted trainer count:
prompt-kept (cap3000 chain) minus rows whose actual duration exceeds 20.0 s.

Usage (dgx via cpu.sh):
  audit_step4_replay.py --dees ... --pt ... --pool ... --receipt ...
Prints AUDIT_PASS / AUDIT_FAIL and one JSON object; exit 0 iff PASS.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
from pathlib import Path


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fn_sha(fn: str) -> str:
    return hashlib.sha256(fn.encode("utf-8")).hexdigest()


def group_kept(rows):
    """Kept filenames by group arithmetic (no mate simulation)."""
    groups = collections.Counter((str(r["language"]), str(r["speaker"])) for r in rows)
    kept, dropped = [], []
    for r in rows:
        if r.get("self_prompt") and r.get("prompt_audio"):
            kept.append(r["filename"])
        elif groups[(str(r["language"]), str(r["speaker"]))] >= 2:
            kept.append(r["filename"])
        else:
            dropped.append(r["filename"])
    return kept, dropped


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dees", required=True)
    ap.add_argument("--pt", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--cap", type=int, default=3000)
    args = ap.parse_args(argv)
    errors = []

    def load(p):
        return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]

    dees, pt, pool = load(args.dees), load(args.pt), load(args.pool)
    receipt = json.loads(Path(args.receipt).read_text(encoding="utf-8"))

    # Rebuild union independently: dict insertion order = dees first.
    union = {}
    for r in dees + pt:
        union.setdefault(r["filename"], r)
    union_rows = list(union.values())

    pool_fn = [r["filename"] for r in pool]
    if len(pool_fn) != len(set(pool_fn)):
        errors.append("pool has duplicate filenames")
    if set(pool_fn) != set(union):
        errors.append(f"pool filename set != union set (pool-only {sorted(set(pool_fn)-set(union))[:3]}, "
                      f"union-only {sorted(set(union)-set(pool_fn))[:3]})")
    if pool_fn != sorted(pool_fn, key=fn_sha):
        errors.append("pool order is not sha256(filename) ascending")
    bad_obj = [r["filename"] for r in pool if union.get(r["filename"]) != r]
    if bad_obj:
        errors.append(f"{len(bad_obj)} pool rows differ from source objects (e.g. {bad_obj[:3]})")

    pool_by_lang = dict(sorted(collections.Counter(str(r["language"]) for r in pool).items()))
    if pool_by_lang != receipt["output"]["pool_by_language"]:
        errors.append(f"pool_by_language mismatch: {pool_by_lang} vs receipt {receipt['output']['pool_by_language']}")
    if sha_file(Path(args.pool)) != receipt["output"]["sha256"]:
        errors.append("pool sha256 != receipt output sha256")

    # Group arithmetic: uncapped.
    kept_u, dropped_u = group_kept(union_rows)
    sim_u = receipt["simulations"]["uncapped_seed13"]
    uncapped = {"pool_rows": len(union_rows), "effective": len(kept_u), "dropped": len(dropped_u),
                "effective_by_language": dict(sorted(collections.Counter(
                    str(union[f]["language"]) for f in kept_u).items()))}
    if uncapped["effective"] != sim_u["effective_total"] or uncapped["effective_by_language"] != sim_u["effective_by_language"]:
        errors.append(f"uncapped group arithmetic {uncapped} != receipt {sim_u['effective_total']} {sim_u['effective_by_language']}")
    drop_u_by_lang = {}
    for f in dropped_u:
        drop_u_by_lang.setdefault(str(union[f]["language"]), []).append(f)
    for lg, fns in drop_u_by_lang.items():
        if sorted(fns) != sim_u["dropped_filenames_by_language"].get(lg, []):
            errors.append(f"uncapped dropped list mismatch for {lg}")

    # Group arithmetic: cap3000 (sha-sorted truncation, then groups).
    capped = sorted(union_rows, key=lambda r: fn_sha(r["filename"]))[:args.cap]
    kept_c, dropped_c = group_kept(capped)
    sim_c = receipt["simulations"]["cap3000_seed13"]
    capped_rec = {"after_cap_rows": len(capped), "effective": len(kept_c), "dropped": len(dropped_c),
                  "effective_by_language": dict(sorted(collections.Counter(
                      str(union[f]["language"]) for f in kept_c).items()))}
    if capped_rec["effective"] != sim_c["effective_total"] or capped_rec["effective_by_language"] != sim_c["effective_by_language"]:
        errors.append(f"cap3000 group arithmetic {capped_rec} != receipt {sim_c['effective_total']} {sim_c['effective_by_language']}")
    drop_c_by_lang = {}
    for f in dropped_c:
        drop_c_by_lang.setdefault(str(union[f]["language"]), []).append(f)
    for lg, fns in drop_c_by_lang.items():
        if sorted(fns) != sim_c["dropped_filenames_by_language"].get(lg, []):
            errors.append(f"cap3000 dropped list mismatch for {lg}")

    # Audio existence + self-prompt guard.
    missing_audio = [r["filename"] for r in pool if not os.path.exists(r["audio"])]
    self_rows = [r for r in pool if r.get("self_prompt") and r.get("prompt_audio")]
    self_prompt_missing = [r["filename"] for r in self_rows if not os.path.exists(r["prompt_audio"])]
    self_same = [r["filename"] for r in self_rows if r["prompt_audio"] == r["audio"]]
    nonself_prompt_present = [r for r in pool if not (r.get("self_prompt") and r.get("prompt_audio")) and r.get("prompt_audio")]
    nonself_prompt_missing = [r["filename"] for r in nonself_prompt_present if not os.path.exists(r["prompt_audio"])]
    if missing_audio:
        errors.append(f"{len(missing_audio)} pool audio files missing")
    if self_prompt_missing:
        errors.append(f"{len(self_prompt_missing)} self-prompt files missing")
    if self_same:
        errors.append(f"{len(self_same)} self-prompt rows with prompt==target")

    # Actual durations (cache stage): soundfile info on every pool audio.
    import soundfile as sf
    over20, max_dur, undecodable = [], 0.0, []
    for r in pool:
        try:
            info = sf.info(r["audio"])
            d = info.frames / info.samplerate if info.samplerate else 0.0
        except Exception:
            undecodable.append(r["filename"])
            continue
        max_dur = max(max_dur, d)
        if d > 20.0:
            over20.append({"filename": r["filename"], "language": str(r["language"]),
                           "actual_s": round(d, 3), "manifest_s": r.get("duration")})
    kept_c_set = set(kept_c)
    cache_drops_among_kept = [o for o in over20 if o["filename"] in kept_c_set]
    final_predicted = len(kept_c) - len(cache_drops_among_kept)
    if undecodable:
        errors.append(f"{len(undecodable)} pool audios undecodable by sf.info (e.g. {undecodable[:3]})")

    result = {
        "pool": str(args.pool), "pool_sha256": sha_file(Path(args.pool)),
        "pool_rows": len(pool), "pool_by_language": pool_by_lang,
        "uncapped_group_arithmetic": uncapped,
        "cap3000_group_arithmetic": capped_rec,
        "cap_truncated_rows": len(union_rows) - len(capped),
        "audio_missing": missing_audio,
        "self_prompt_rows": len(self_rows),
        "self_prompt_missing": self_prompt_missing,
        "self_prompt_equals_target": self_same,
        "non_self_rows_with_prompt_audio_field": len(nonself_prompt_present),
        "non_self_prompt_audio_missing": nonself_prompt_missing,
        "actual_duration_max_s": round(max_dur, 3),
        "actual_duration_gt_20_rows": over20,
        "actual_gt20_among_cap3000_prompt_kept": cache_drops_among_kept,
        "final_predicted_effective_cap3000_after_cache": final_predicted,
        "errors": errors,
    }
    print("AUDIT_PASS" if not errors else "AUDIT_FAIL", flush=True)
    print(json.dumps(result, ensure_ascii=False, indent=1, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
