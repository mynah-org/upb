#!/usr/bin/env python3
"""Build the coverage-selected 25% replay pool (COV25), Neon #10 Q1 screen (d).

Deterministic, CPU-only, stdlib + the checkout's canonical IPA segmenter
(``upbn/phonetics_v2.py``, loaded by path so no package/torch import is
needed). Mirrors the PROP25 builder's conventions where the task requires a
matched control; every difference is in the selection rule only.

Method (binding definitions):
- Source rows are deduplicated by ``filename`` (first occurrence), exactly
  as ``staging-prop25/build_prop25.py`` did (trainer-effective set).
- Per-language target counts are supplied on the command line and asserted
  against the PROP25 pool's actual per-language counts (fail closed).
- Segmentation: ``SegmenterConfig(stress="attach", keep_punctuation=True,
  feature_version=2)`` -- the same config as
  ``experiments/prosody/phonetic_coverage.py``. IPA text is split on spaces
  into words; each word is segmented with diacritic/tie-combined segments
  kept whole; segment identity is the stress-stripped segment text
  (``base_segment_key``: ``\\u02c8k`` == ``k``). Punctuation-only segment
  keys are excluded from the phonetic universe (counted in the receipt).
- A row's features are its segment set and its within-word adjacent segment
  bigrams. Word-count and duration buckets are computed per row (fixed bins
  below) and reported as diagnostics; they are NOT part of the greedy gain
  or the coverage universe (task METHOD step 2 defines gain over
  segment+bigram features only).
- Greedy per language: repeatedly pick the remaining row maximising
  (# uncovered segments + # uncovered bigrams); tie-break by ascending
  sha256(filename) hexdigest. Stop at the target count.
- Output rows are the original source JSON objects, re-dumped with
  ``json.dumps(r, ensure_ascii=False)`` (PROP25 formatting), sorted by
  sha256(filename), one per line with a trailing newline.
- Receipt is deterministic (no timestamps, output recorded by basename),
  so two builds to different directories produce byte-identical manifests
  and receipts.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path


def load_phonetics(path: str):
    spec = importlib.util.spec_from_file_location("phonetics_v2_for_cov25", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses look the module up during class creation
    spec.loader.exec_module(mod)
    return mod


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fn_key(row: dict) -> str:
    return row.get("filename") or row.get("audio") or ""


def fn_sha(row: dict) -> str:
    return sha256_bytes(fn_key(row).encode("utf-8"))


def load_rows(path: Path):
    rows = []
    blanks = 0
    text = path.read_text(encoding="utf-8")
    for line in text.splitlines():
        if not line.strip():
            blanks += 1
            continue
        rows.append(json.loads(line))
    return rows, blanks


def word_bucket(n_words: int) -> str:
    if n_words <= 3:
        return "1-3"
    if n_words <= 6:
        return "4-6"
    if n_words <= 10:
        return "7-10"
    if n_words <= 15:
        return "11-15"
    return "16+"


def duration_bucket(value) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "unknown"
    if not math.isfinite(value) or value < 0:
        return "unknown"
    d = float(value)
    if d < 3:
        return "0-3"
    if d < 6:
        return "3-6"
    if d < 10:
        return "6-10"
    if d < 15:
        return "10-15"
    return ">=15"


class Features:
    __slots__ = ("segments", "bigrams", "word_bucket", "duration_bucket",
                 "n_words", "duration", "excluded_punct")

    def __init__(self, segments, bigrams, wb, db, n_words, duration, excluded_punct):
        self.segments = segments
        self.bigrams = bigrams
        self.word_bucket = wb
        self.duration_bucket = db
        self.n_words = n_words
        self.duration = duration
        self.excluded_punct = excluded_punct


def row_features(row: dict, v2, cfg) -> Features:
    ipa = row.get("ipa")
    if not isinstance(ipa, str) or not ipa.strip():
        raise ValueError(f"row {fn_key(row)!r} has no usable 'ipa' string")
    words = ipa.split()
    segments: set[str] = set()
    bigrams: set[tuple[str, str]] = set()
    excluded: set[str] = set()
    for word in words:
        raw = v2.segment_word(word, cfg)
        keys = []
        for seg in raw:
            key = v2.base_segment_key(seg)
            if not key:
                continue
            if key in v2.PUNCTUATION:
                excluded.add(key)
                continue
            keys.append(key)
        segments.update(keys)
        bigrams.update(zip(keys, keys[1:]))
    dur = row.get("duration")
    dur_val = float(dur) if (isinstance(dur, (int, float)) and not isinstance(dur, bool)
                              and math.isfinite(dur) and dur >= 0) else None
    return Features(segments, bigrams, word_bucket(len(words)),
                    duration_bucket(dur), len(words), dur_val, excluded)


def pool_coverage(rows_by_lang_feat):
    """rows_by_lang_feat: lang -> list[Features]. Returns per-lang covered sets."""
    cov = {}
    for lang, feats in rows_by_lang_feat.items():
        segs: set[str] = set()
        bigs: set[tuple[str, str]] = set()
        for f in feats:
            segs |= f.segments
            bigs |= f.bigrams
        cov[lang] = (segs, bigs)
    return cov


def bucket_coverage(feats):
    return (sorted({f.word_bucket for f in feats}),
            sorted({f.duration_bucket for f in feats}))


def pool_diagnostics(rows, feats):
    durations = [f.duration for f in feats if f.duration is not None]
    return {
        "rows": len(rows),
        "distinct_speakers": len({str(r.get("speaker")) for r in rows
                                  if r.get("speaker") not in (None, "")}),
        "duration_total_s": round(sum(durations), 3) if durations else None,
        "duration_mean_s": round(sum(durations) / len(durations), 3) if durations else None,
        "duration_missing": len(rows) - len(durations),
        "word_bucket_counts": dict(sorted(collections.Counter(
            f.word_bucket for f in feats).items())),
        "duration_bucket_counts": dict(sorted(collections.Counter(
            f.duration_bucket for f in feats).items())),
        "mean_words": round(sum(f.n_words for f in feats) / len(feats), 3) if feats else None,
    }


def pct(n: int, total: int):
    return round(100.0 * n / total, 2) if total else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="coverage-selected 25% replay pool builder")
    ap.add_argument("--source", required=True)
    ap.add_argument("--prop25", required=True)
    ap.add_argument("--out", required=True, help="output JSONL path")
    ap.add_argument("--receipt", required=True, help="receipt JSON path")
    ap.add_argument("--phonetics-v2", required=True, help="path to upbn/phonetics_v2.py")
    ap.add_argument("--targets", required=True,
                    help="comma-separated lang=count, e.g. cs=85,de=121")
    args = ap.parse_args(argv)

    targets = {}
    for part in args.targets.split(","):
        lang, _, val = part.partition("=")
        targets[lang.strip()] = int(val)
    if not targets or any(v <= 0 for v in targets.values()):
        ap.error("--targets must give positive counts")

    v2 = load_phonetics(args.phonetics_v2)
    cfg = v2.SegmenterConfig(stress="attach", keep_punctuation=True, feature_version=2)

    source_path, prop_path = Path(args.source), Path(args.prop25)
    out_path, receipt_path = Path(args.out), Path(args.receipt)

    raw_rows, blank_lines = load_rows(source_path)
    # Dedup by filename, first occurrence (PROP25 builder convention).
    seen: dict[str, dict] = {}
    dup_dropped = 0
    for r in raw_rows:
        key = fn_key(r)
        if not key:
            raise ValueError("source row without filename/audio key")
        if key in seen:
            dup_dropped += 1
            continue
        seen[key] = r
    source_rows = list(seen.values())

    prop_raw, _ = load_rows(prop_path)
    prop_seen: dict[str, dict] = {}
    for r in prop_raw:
        prop_seen.setdefault(fn_key(r), r)
    if len(prop_seen) != len(prop_raw):
        raise ValueError("PROP25 pool has duplicate filenames; counts basis unclear")
    prop_counts = collections.Counter(r.get("language") for r in prop_seen.values())
    if dict(sorted(prop_counts.items())) != dict(sorted(targets.items())):
        raise ValueError(
            f"targets {targets} do not match PROP25 actual per-language counts "
            f"{dict(sorted(prop_counts.items()))}; refusing to build a mismatched pool")
    missing = [fn for fn in prop_seen if fn not in seen]
    if missing:
        raise ValueError(f"{len(missing)} PROP25 rows absent from deduped source "
                         f"(e.g. {missing[:3]}); universe comparison invalid")

    by_lang: dict[str, list[dict]] = collections.defaultdict(list)
    for r in source_rows:
        by_lang[r.get("language")].append(r)
    feat_by_fn: dict[str, Features] = {}
    for r in source_rows:
        feat_by_fn[fn_key(r)] = row_features(r, v2, cfg)
    empty_rows = [fn for fn, f in feat_by_fn.items() if not f.segments]

    universe = {}
    for lang, rows in by_lang.items():
        segs: set[str] = set()
        bigs: set[tuple[str, str]] = set()
        punct: set[str] = set()
        for r in rows:
            f = feat_by_fn[fn_key(r)]
            segs |= f.segments
            bigs |= f.bigrams
            punct |= f.excluded_punct
        universe[lang] = {"segments": segs, "bigrams": bigs, "punct_excluded": punct}

    # Greedy max-coverage per language.
    selected_by_lang: dict[str, list[dict]] = {}
    greedy_report = {}
    for lang in sorted(targets):
        rows = by_lang.get(lang, [])
        if len(rows) < targets[lang]:
            raise ValueError(f"language {lang}: {len(rows)} source rows < target {targets[lang]}")
        remaining = list(rows)
        covered_seg: set[str] = set()
        covered_big: set[tuple[str, str]] = set()
        chosen: list[dict] = []
        gain_trace = []
        for _ in range(targets[lang]):
            best, best_gain = None, -1
            # Scan in sha order so the first maximal row wins the tie-break;
            # strict '>' keeps the earliest (smallest sha256) on equal gain.
            for r in sorted(remaining, key=fn_sha):
                f = feat_by_fn[fn_key(r)]
                gain = (len(f.segments - covered_seg)
                        + len(f.bigrams - covered_big))
                if gain > best_gain:
                    best, best_gain = r, gain
            f = feat_by_fn[fn_key(best)]
            covered_seg |= f.segments
            covered_big |= f.bigrams
            gain_trace.append(best_gain)
            chosen.append(best)
            remaining.remove(best)
        selected_by_lang[lang] = chosen
        greedy_report[lang] = {
            "target": targets[lang],
            "gain_first_pick": gain_trace[0] if gain_trace else None,
            "gain_last_pick": gain_trace[-1] if gain_trace else None,
            "zero_gain_picks": sum(1 for g in gain_trace if g == 0),
        }

    cov_rows = [r for lang in sorted(selected_by_lang) for r in selected_by_lang[lang]]
    cov_rows_sorted = sorted(cov_rows, key=fn_sha)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_text = "\n".join(json.dumps(r, ensure_ascii=False) for r in cov_rows_sorted) + "\n"
    out_path.write_text(out_text, encoding="utf-8")
    out_sha = sha256_bytes(out_text.encode("utf-8"))

    # Coverage comparison on the shared source universe.
    def feats_for(rows):
        grouped: dict[str, list[Features]] = collections.defaultdict(list)
        for r in rows:
            grouped[r.get("language")].append(feat_by_fn[fn_key(r)])
        return grouped

    cov_cov = pool_coverage(feats_for(cov_rows))
    prop_cov = pool_coverage(feats_for(list(prop_seen.values())))
    table = {}
    tot = {"seg_u": 0, "big_u": 0, "cov_seg": 0, "prop_seg": 0, "cov_big": 0, "prop_big": 0}
    for lang in sorted(targets):
        u_seg, u_big = universe[lang]["segments"], universe[lang]["bigrams"]
        c_seg, c_big = cov_cov[lang]
        p_seg, p_big = prop_cov[lang]
        row = {
            "source_rows_deduped": len(by_lang[lang]),
            "target_rows": targets[lang],
            "universe_segments": len(u_seg),
            "universe_bigrams": len(u_big),
            "cov25_segments": len(c_seg & u_seg),
            "cov25_segments_pct": pct(len(c_seg & u_seg), len(u_seg)),
            "prop25_segments": len(p_seg & u_seg),
            "prop25_segments_pct": pct(len(p_seg & u_seg), len(u_seg)),
            "segment_delta_pp": round(pct(len(c_seg & u_seg), len(u_seg))
                                       - pct(len(p_seg & u_seg), len(u_seg)), 2)
            if u_seg else None,
            "cov25_bigrams": len(c_big & u_big),
            "cov25_bigrams_pct": pct(len(c_big & u_big), len(u_big)),
            "prop25_bigrams": len(p_big & u_big),
            "prop25_bigrams_pct": pct(len(p_big & u_big), len(u_big)),
            "bigram_delta_pp": round(pct(len(c_big & u_big), len(u_big))
                                      - pct(len(p_big & u_big), len(u_big)), 2)
            if u_big else None,
            "punct_segment_types_excluded": len(universe[lang]["punct_excluded"]),
            "overlap_with_prop25_rows": len(
                {fn_key(r) for r in selected_by_lang[lang]}
                & {fn for fn, r in prop_seen.items() if r.get("language") == lang}),
            "greedy": greedy_report[lang],
        }
        table[lang] = row
        tot["seg_u"] += len(u_seg); tot["big_u"] += len(u_big)
        tot["cov_seg"] += row["cov25_segments"]; tot["prop_seg"] += row["prop25_segments"]
        tot["cov_big"] += row["cov25_bigrams"]; tot["prop_big"] += row["prop25_bigrams"]

    cov_feats = [feat_by_fn[fn_key(r)] for r in cov_rows]
    prop_feats = [feat_by_fn[fn_key(r)] for r in prop_seen.values()]
    src_feats = [feat_by_fn[fn_key(r)] for r in source_rows]
    wb_src, db_src = bucket_coverage(src_feats)
    wb_cov, db_cov = bucket_coverage(cov_feats)
    wb_prop, db_prop = bucket_coverage(prop_feats)

    receipt = {
        "schema": "upb-cov25-replay/1",
        "method": (
            "per-language greedy max-coverage over (segment set + within-word "
            "segment bigrams) from the deduped source pool; gain = number of "
            "uncovered segments+bigrams; tie-break ascending sha256(filename); "
            "fixed per-language targets equal to PROP25 actual counts; output "
            "sorted by sha256(filename) with PROP25 JSON formatting"),
        "segmentation": {
            "config": {"stress": "attach", "keep_punctuation": True, "feature_version": 2},
            "segment_identity": "stress-stripped segment text (phonetics_v2.base_segment_key); "
                                "diacritic/tie-combined segments kept whole (segment_word)",
            "bigrams": "adjacent segment pairs within a space-delimited word (post punctuation exclusion)",
            "punctuation": "punctuation-only segment keys excluded from universe; types counted per language",
            "word_bucket_bins": "<=3, 4-6, 7-10, 11-15, >=16 words",
            "duration_bucket_bins": "<3, 3-6, 6-10, 10-15, >=15 s (field 'duration'); invalid -> 'unknown'",
            "buckets_in_gain": False,
        },
        "builder_sha256": sha256_file(Path(__file__).resolve()),
        "phonetics_v2_path": args.phonetics_v2,
        "phonetics_v2_sha256": sha256_file(Path(args.phonetics_v2)),
        "source": {"path": str(source_path), "sha256": sha256_file(source_path),
                   "rows_raw": len(raw_rows), "blank_lines": blank_lines,
                   "duplicate_filenames_dropped": dup_dropped,
                   "rows_deduped": len(source_rows),
                   "rows_with_empty_segment_set": len(empty_rows)},
        "prop25": {"path": str(prop_path), "sha256": sha256_file(prop_path),
                   "rows": len(prop_raw),
                   "counts": dict(sorted(prop_counts.items()))},
        "output": {"basename": out_path.name, "sha256": out_sha,
                   "rows": len(cov_rows_sorted),
                   "counts": {lang: len(selected_by_lang[lang]) for lang in sorted(targets)}},
        "coverage_by_language": table,
        "coverage_totals_summed_over_languages": {
            "universe_segments": tot["seg_u"], "universe_bigrams": tot["big_u"],
            "cov25_segments": tot["cov_seg"],
            "cov25_segments_pct_of_summed_universe": pct(tot["cov_seg"], tot["seg_u"]),
            "prop25_segments": tot["prop_seg"],
            "prop25_segments_pct_of_summed_universe": pct(tot["prop_seg"], tot["seg_u"]),
            "cov25_bigrams": tot["cov_big"],
            "cov25_bigrams_pct_of_summed_universe": pct(tot["cov_big"], tot["big_u"]),
            "prop25_bigrams": tot["prop_big"],
            "prop25_bigrams_pct_of_summed_universe": pct(tot["prop_big"], tot["big_u"]),
        },
        "bucket_diagnostics": {
            "source_word_buckets_present": wb_src,
            "cov25_word_buckets_present": wb_cov,
            "prop25_word_buckets_present": wb_prop,
            "source_duration_buckets_present": db_src,
            "cov25_duration_buckets_present": db_cov,
            "prop25_duration_buckets_present": db_prop,
        },
        "pool_diagnostics": {
            "cov25": pool_diagnostics(cov_rows, cov_feats),
            "prop25": pool_diagnostics(list(prop_seen.values()), prop_feats),
        },
        "overlap_rows_cov25_x_prop25": len(
            {fn_key(r) for r in cov_rows} & set(prop_seen)),
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
        encoding="utf-8")
    print("counts", receipt["output"]["counts"], "total", len(cov_rows_sorted))
    print("sha256", out_sha)
    print("receipt", str(receipt_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
