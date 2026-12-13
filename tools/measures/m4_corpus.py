#!/usr/bin/env python3
"""Summarise corpus, speaker and channel confounds from manifest rows and STIT scans."""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path


TARGETS = ("q", "zˤ", "sˤ")
REQUIRED_PARENT_LANGUAGES = {"cs", "en", "hi", "it", "sw", "xh", "yo"}
CLEAN_SNR_MIN_DB = 20.0
CLEAN_EDGE_MAX_S = 0.5


def _mean(values):
    values = [float(x) for x in values if isinstance(x, (int, float))]
    return None if not values else sum(values) / len(values)


def _norm_audio(value):
    if not value:
        return None
    return str(Path(str(value)).expanduser().resolve(strict=False))


def _clean_scan(row):
    measures = row.get("measures", {})
    return (row.get("status") == "MEASURED" and not measures.get("silent", False)
            and float(measures.get("clip_frac", 1.0)) == 0.0
            and float(measures.get("snr_db_est", -999.0)) >= CLEAN_SNR_MIN_DB
            and float(measures.get("lead_s_est", 999.0)) <= CLEAN_EDGE_MAX_S
            and float(measures.get("trail_s_est", 999.0)) <= CLEAN_EDGE_MAX_S)


def summarize_rows(rows: list[dict], *, scan_rows: list[dict] | None = None, panel_rows: list[dict] | None = None,
                  segmenter=None) -> dict:
    """Pure summary; ``segmenter`` is injected so tests do not need STIT."""
    by_lang = defaultdict(list)
    for row in rows:
        by_lang[str(row.get("language", "?"))].append(row)
    scan_by_audio = {
        _norm_audio(r.get("audio") or r.get("path")): r
        for r in (scan_rows or [])
        if r.get("audio") or r.get("path")
    }
    panels = defaultdict(set)
    for row in panel_rows or []:
        panels[str(row.get("language", "?"))].add(str(row.get("speaker")))
    out = {}
    for lang, group in sorted(by_lang.items()):
        speakers = Counter(str(r.get("speaker")) for r in group)
        source = Counter(str(r.get("source")) for r in group if r.get("source"))
        audit_inputs = Counter(str(r.get("audit_source", "unknown_input")) for r in group)
        durations = [r.get("duration") for r in group]
        scans = [scan_by_audio[_norm_audio(r.get("audio"))] for r in group
                 if _norm_audio(r.get("audio")) in scan_by_audio]
        scan_statuses = Counter(str(r.get("status", "MISSING")) for r in scans)
        values = {}
        for key in ("snr_db_est", "edge_lead_s_est", "edge_trail_s_est", "active_s_est", "duration_s"):
            scan_key = {"edge_lead_s_est": "lead_s_est", "edge_trail_s_est": "trail_s_est"}.get(key, key)
            values[key] = _mean([r.get("measures", {}).get(scan_key, r.get(scan_key)) for r in scans])
        hard = Counter()
        hard_all = Counter()
        if lang == "kab" and segmenter is not None:
            for row in group:
                segments = [x for word in str(row.get("ipa", "")).split() for x in segmenter(word)]
                hard_all.update(x for x in segments if x in TARGETS)
                scan = scan_by_audio.get(_norm_audio(row.get("audio")))
                if not scan or not _clean_scan(scan):
                    continue
                for word in str(row.get("ipa", "")).split():
                    hard.update(x for x in segmenter(word) if x in TARGETS)
        panel_speakers = panels.get(lang, set())
        overlap = sorted((set(speakers) & panel_speakers) - {"None"})
        share = (max(speakers.values()) / len(group)) if group else None
        flags = []
        if share is not None and share > 0.5:
            flags.append("largest speaker above 50%")
        if overlap:
            flags.append("panel speakers present in training")
        if lang == "kab":
            flags.extend(f"fewer than 300 clean {target} tokens" for target in TARGETS if hard[target] < 300)
        out[lang] = {"rows": len(group), "speakers": len(speakers), "speaker_counts": dict(speakers),
                     "largest_speaker": speakers.most_common(1)[0][0] if speakers else None,
                     "largest_speaker_share": share, "source_corpus_counts": dict(source),
                     "audit_input_counts": dict(audit_inputs),
                     "source_field_missing_rows": sum(not r.get("source") for r in group),
                     "hours": sum(float(x) for x in durations if isinstance(x, (int, float))) / 3600,
                     "hard_sound_tokens": dict(hard), "hard_sound_tokens_all": dict(hard_all),
                     "scan_rows": len(scans), "scan_status_counts": dict(scan_statuses),
                     "scan_missing_rows": len(group) - len(scans), "stit_acoustic_means": values,
                     "panel_speakers": sorted(panel_speakers), "shared_speakers": overlap, "flags": flags}
    return out


def load_jsonl(path: str | os.PathLike[str]) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--rows", action="append", required=True, metavar="NAME=JSONL")
    ap.add_argument("--panel", action="append", required=True, metavar="NAME=JSONL")
    ap.add_argument("--scan", type=Path, action="append", default=[])
    args = ap.parse_args(argv)
    audit_root = Path.home() / "upb-runtime" / "audit" / "measures_20261213"
    if audit_root.resolve() not in args.out.expanduser().resolve().parents:
        raise SystemExit("output must remain under ~/upb-runtime/audit/measures_20261213/")
    try:
        from stit.recognition import ref_segments
        segmenter = lambda word: ref_segments(word)
    except Exception as exc:
        raise SystemExit(f"STIT is required for M4 phone segmentation: {exc}")
    rows = []
    row_names = []
    for name, path in (x.split("=", 1) for x in args.rows):
        row_names.append(name)
        rows.extend({**r, "audit_source": r.get("audit_source", name)} for r in load_jsonl(path))
    panels = []
    panel_names = []
    panel_counts = {}
    panel_languages = {}
    for name, path in (x.split("=", 1) for x in args.panel):
        panel_names.append(name)
        loaded = load_jsonl(path)
        panel_counts[name] = len(loaded)
        panel_languages[name] = sorted({str(r.get("language", "?")) for r in loaded})
        panels.extend(loaded)
    scans = []
    for path in args.scan:
        p = path / "records.jsonl" if path.is_dir() else path
        if p.exists(): scans.extend(load_jsonl(p))
    scan_keys = [_norm_audio(r.get("audio") or r.get("path")) for r in scans]
    if len(scan_keys) != len(set(scan_keys)):
        raise SystemExit("duplicate STIT scan audio keys; refusing an ambiguous join")
    table = summarize_rows(rows, scan_rows=scans, panel_rows=panels, segmenter=segmenter)
    complete_scan = all(v["scan_missing_rows"] == 0 and v["scan_status_counts"].get("MEASURED", 0) == v["rows"]
                        for v in table.values()) if table else False
    required_panel_names = {"parent", "kab_z", "kab_s", "kab_q"}
    panel_coverage = ("parent" in panel_counts and REQUIRED_PARENT_LANGUAGES.issubset(set(panel_languages.get("parent", [])))
                      and all(name in panel_counts and "kab" in panel_languages.get(name, [])
                              for name in ("kab_z", "kab_s", "kab_q")))
    required_inputs = {"rows": {name: name in row_names for name in ("parent", "kabyle", "french")},
                       "panels_present": panel_coverage, "panel_names": panel_names,
                       "panel_counts": panel_counts, "panel_languages": panel_languages,
                       "clean_definition": {"status": "MEASURED", "silent": False, "clip_frac": 0.0,
                                             "snr_db_est_min": CLEAN_SNR_MIN_DB,
                                             "lead_s_est_max": CLEAN_EDGE_MAX_S,
                                             "trail_s_est_max": CLEAN_EDGE_MAX_S}}
    inputs_complete = all(required_inputs["rows"].values()) and required_inputs["panels_present"]
    out = {"schema": "upb-measures-m4/1", "status": "MEASURED" if complete_scan and inputs_complete and
           all(v["source_field_missing_rows"] == 0 for v in table.values()) else "UNSUPPORTED",
           "source_corpus_status": "MEASURED" if all(v["source_field_missing_rows"] == 0 for v in table.values()) else "UNSUPPORTED",
           "required_inputs": required_inputs,
           "rows": len(rows), "panels": len(panels),
           "scan_rows": len(scans), "languages": table,
           "flags": {lang: rec["flags"] for lang, rec in table.items() if rec["flags"]}}
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"status": out["status"], "languages": len(table), "flagged": len(out["flags"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

