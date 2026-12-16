#!/usr/bin/env python3
"""Per-language same/different-speaker calibration cells from real rows of an embeddings file.

Reuses STIT's `stit.calibration.pair_cell` (same/different-speaker REAL-speech
pairs -> AUC of same over different + equal-error threshold; cell passes at
AUC >= 0.90 with >= 30 pairs of each kind) on cosine similarities of unit
embeddings from the embeddings JSONL produced by embed_manifest.py. If STIT is
not importable, a local fallback with the identical AUC/EER formulas is used
and recorded in the output (`pair_cell_source`).

Pairs are drawn from NON-generated rows only (prompt + reference = real
recordings), grouped by language prefix of the speaker id (fr-*, it-*).
Same-speaker pairs: all unordered utterance pairs within a speaker.
Different-speaker pairs: all unordered pairs across speakers of the language.
Both lists are deterministically stride-subsampled (sorted by key first) to
--max-same / --max-diff pairs for pair_cell's O(n*m) AUC; subsampling is
evenly spaced over the sorted pair lists, not random.

Caveat (stated in the report, repeated here): this calibrates the embedder's
same/different-speaker discrimination on REAL fr/it read speech. It does not
calibrate the generated-vs-real domain gap, and the leakage margin (0.05) is a
pre-registered placeholder on the sim difference, not an EER-derived constant.

Usage: calibrate.py --embeddings EMB.jsonl --out-prefix calibration
       [--stit-src ~/upb-runtime/stit/current/src] [--max-same 2000] [--max-diff 4000]
Writes calibration_<lang>.json       (flat {auc, same_pairs, different_pairs,
                                       eer_threshold, lang, scope} for
                                       speaker_leakage.py --calibration)
       calibration_<lang>_paircell.json  (full STIT pair_cell output)
and prints a summary per language.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path


def unit(vec):
    import numpy as np
    arr = np.asarray(vec, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if n == 0.0 or not np.isfinite(arr).all():
        raise ValueError("bad embedding vector")
    return arr / n


def stride_sample(items: list, cap: int) -> list:
    if len(items) <= cap:
        return items
    return [items[i * len(items) // cap] for i in range(cap)]


def local_pair_cell(same: list, different: list, min_auc: float = 0.90, min_pairs: int = 30) -> dict:
    """Identical formulas to stit.calibration.pair_cell (fallback only)."""
    if len(same) < min_pairs or len(different) < min_pairs:
        return {"tests": {}, "threshold": None}
    auc = sum((a > b) + 0.5 * (a == b) for a in same for b in different) / (len(same) * len(different))
    best = None
    for t in sorted(set(same) | set(different)):
        frr = sum(a < t for a in same) / len(same)
        far = sum(b >= t for b in different) / len(different)
        if best is None or abs(frr - far) < best[0]:
            best = (abs(frr - far), t, (frr + far) / 2)
    return {"tests": {"real_speech": {"same_pairs": len(same), "different_pairs": len(different),
                                      "auc": round(auc, 4), "eer": round(best[2], 4),
                                      "min_auc": min_auc, "pass": auc >= min_auc}},
            "threshold": best[1]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--embeddings", required=True, type=Path)
    ap.add_argument("--out-prefix", required=True, type=Path, help="e.g. .../calibration")
    ap.add_argument("--stit-src", type=Path, default=Path("/home/gabriele/upb-runtime/stit/current/src"))
    ap.add_argument("--max-same", type=int, default=2000)
    ap.add_argument("--max-diff", type=int, default=4000)
    a = ap.parse_args()

    rows = [json.loads(l) for l in a.embeddings.read_text(encoding="utf-8").splitlines() if l.strip()]
    real = [r for r in rows if r["role"] != "generated"]
    embedder_id = rows[0].get("embedder") if rows else None

    pair_cell = None
    pair_cell_source = "local_fallback"
    stit_cal_path = a.stit_src / "stit" / "calibration.py"
    if stit_cal_path.is_file():
        sys.path.insert(0, str(a.stit_src))
        try:
            from stit.calibration import pair_cell as _pc
            pair_cell = _pc
            pair_cell_source = (f"stit.calibration.pair_cell {stit_cal_path} sha256="
                                + hashlib.sha256(stit_cal_path.read_bytes()).hexdigest())
        except Exception as e:
            print(f"calibrate: STIT pair_cell import failed ({type(e).__name__}: {e}); local fallback",
                  file=sys.stderr)

    by_lang: dict[str, list[dict]] = defaultdict(list)
    for r in real:
        lang = str(r["speaker"]).split("-")[0]
        by_lang[lang].append(r)

    summary = {"embedder": embedder_id, "pair_cell_source": pair_cell_source, "cells": {}}
    for lang in sorted(by_lang):
        lrows = sorted(by_lang[lang], key=lambda r: r["key"])
        units = {r["key"]: unit(r["embedding"]) for r in lrows}
        by_speaker: dict[str, list[str]] = defaultdict(list)
        for r in lrows:
            by_speaker[r["speaker"]].append(r["key"])
        same_sims: list[float] = []
        for spk in sorted(by_speaker):
            ks = sorted(by_speaker[spk])
            for i in range(len(ks)):
                for j in range(i + 1, len(ks)):
                    same_sims.append(float(units[ks[i]] @ units[ks[j]]))
        diff_sims: list[float] = []
        keys_sorted = [r["key"] for r in lrows]
        spk_of = {r["key"]: r["speaker"] for r in lrows}
        for i in range(len(keys_sorted)):
            for j in range(i + 1, len(keys_sorted)):
                if spk_of[keys_sorted[i]] != spk_of[keys_sorted[j]]:
                    diff_sims.append(float(units[keys_sorted[i]] @ units[keys_sorted[j]]))
        same_used = stride_sample(same_sims, a.max_same)
        diff_used = stride_sample(diff_sims, a.max_diff)
        evaluator = {"name": "builtin:rawnet3-leakage-embedder", "version": embedder_id}
        if pair_cell is not None:
            cell = pair_cell(evaluator, "spk_cosine", same_used, diff_used, lang=lang,
                             source="voice-leakage activation 2026-12-16: real rows of "
                                    "embeddings.jsonl, deterministic stride subsample",
                             date="2026-12-16")
        else:
            cell = local_pair_cell(same_used, diff_used)
            cell = {"evaluator": evaluator, "measure": "spk_cosine",
                    "scope": {"lang": lang, "feature": None, "condition": None}, **cell}
        tests = (cell.get("tests") or {}).get("real_speech") or {}
        flat = {"auc": tests.get("auc"), "same_pairs": tests.get("same_pairs"),
                "different_pairs": tests.get("different_pairs"),
                "eer_threshold": tests.get("eer", cell.get("threshold")),
                "lang": lang, "scope": "real_speech_pairs",
                "pass_min_auc_0.90": tests.get("pass"), "min_auc": tests.get("min_auc"),
                "speakers": len(by_speaker), "real_rows": len(lrows),
                "same_pairs_all": len(same_sims), "different_pairs_all": len(diff_sims),
                "same_pairs_used": len(same_used), "different_pairs_used": len(diff_used)}
        a.out_prefix.parent.mkdir(parents=True, exist_ok=True)
        flat_path = a.out_prefix.with_name(f"{a.out_prefix.name}_{lang}.json")
        cell_path = a.out_prefix.with_name(f"{a.out_prefix.name}_{lang}_paircell.json")
        flat_path.write_text(json.dumps(flat, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        cell_path.write_text(json.dumps(cell, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        summary["cells"][lang] = flat
        print(f"{lang}: auc={flat['auc']} eer={flat['eer_threshold']} same={flat['same_pairs']} "
              f"diff={flat['different_pairs']} pass={flat['pass_min_auc_0.90']} "
              f"(speakers={flat['speakers']}, real_rows={flat['real_rows']})", flush=True)
    print(json.dumps(summary, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
