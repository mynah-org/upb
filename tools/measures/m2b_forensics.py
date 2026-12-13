#!/usr/bin/env python3
"""M2b stop forensics with an energy primary and fail-closed classes.

The primary observation is independent of the phone recogniser: the estimated
speech end, the file end, and their difference are taken from STIT's
``observe-audio`` observations.  Recognition is used only for the two
recogniser-dependent classes and is never allowed to turn an invalid language
cell into a zero.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Iterable


PARENT_SYSTEMS = ("G1-EMA", "G1-RAW", "K0L", "K0Lb", "K0Xb4k-EMA")
SPECIFIED_PARENT_LANGUAGES = ("cs", "en", "hi", "it", "sw", "xh", "yo")
SILENT_TAIL_S = 2.0
BABBLE_AFTER_FINAL_S = 1.0
STALL_TO_CAP_S = 1.0
STALL_RECOGNITION_FRACTION = 0.80
CAP_FRAME_S = 0.08


def load_jsonl(path: str | os.PathLike[str]) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def parent_manifest_rows(system: str, results_path: str | os.PathLike[str]) -> list[dict]:
    """Convert one evaluator result file into the STIT generation-manifest shape."""
    data = json.loads(Path(results_path).read_text(encoding="utf-8"))
    rows = []
    base = Path(results_path).parent
    for rec in data.get("records", []):
        item = f"{rec['filename']}#s{rec['seed']}"
        wav = Path(rec["wav_file"])
        audio = str(wav if wav.is_absolute() else (base / wav).resolve())
        rows.append({
            "item": item,
            "system": system,
            "seed": rec["seed"],
            "audio": audio,
            "language": rec["language"],
            "ipa": rec["ipa"],
            "hit_cap": bool(rec["hit_max_frames"]),
            "frames": rec.get("frames"),
            "stratum": "parent",
        })
    return rows


def load_parent_rows(specs: Iterable[str]) -> list[dict]:
    rows = []
    for spec in specs:
        system, path = spec.split("=", 1)
        if system not in PARENT_SYSTEMS:
            raise ValueError(f"unexpected parent system {system!r}")
        rows.extend(parent_manifest_rows(system, path))
    return rows


def load_kabyle_rows(path: str | os.PathLike[str]) -> list[dict]:
    rows = []
    for row in load_jsonl(path):
        rows.append({**row, "item": f"{row['item']}#s{row['seed']}",
                     "language": row.get("lang", row.get("language")),
                     "stratum": "kabyle", "audio": row["audio"]})
    return rows


def _validate_unique(rows: Iterable[dict]) -> None:
    seen = set()
    for row in rows:
        key = (str(row["system"]), str(row["item"]))
        if key in seen:
            raise ValueError(f"duplicate generation key {key}")
        seen.add(key)


def write_manifest(rows: list[dict], path: str | os.PathLike[str]) -> None:
    _validate_unique(rows)
    Path(path).write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
                          encoding="utf-8")


def _alignment_rows(expected: list[str], observed: list[str], times: list | None,
                    aligner: Callable[[list[str], list[str]], list[dict]]) -> tuple[int, float | None, list[dict]]:
    """Return exact matches, final expected-phone end, and the alignment."""
    ops = aligner(expected, observed)
    exact = sum(op["op"] == "equal" for op in ops if op.get("expected_index") is not None)
    final = None
    final_index = len(expected) - 1
    for op in ops:
        if op.get("expected_index") == final_index and op.get("observed_index") is not None:
            idx = op["observed_index"]
            if times is not None and idx < len(times) and len(times[idx]) == 2:
                final = float(times[idx][1])
            break
    return exact, final, ops


def _default_segmenter(ipa: str) -> list[str]:
    from stit.recognition import ref_segments
    return list(ref_segments(ipa))


def _default_aligner(expected: list[str], observed: list[str]) -> list[dict]:
    # Kept local so the CLI can run with only STIT's segmenter.  The tie order
    # matches the original M2 implementation: equality/substitution, deletion,
    # insertion.
    n, m = len(expected), len(observed)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = i
    for j in range(1, m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j - 1] + (expected[i - 1] != observed[j - 1]),
                          d[i - 1][j] + 1, d[i][j - 1] + 1)
    i, j, out = n, m, []
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (expected[i - 1] != observed[j - 1]):
            out.append({"op": "equal" if expected[i - 1] == observed[j - 1] else "sub",
                        "expected": expected[i - 1], "observed": observed[j - 1],
                        "expected_index": i - 1, "observed_index": j - 1})
            i -= 1
            j -= 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            out.append({"op": "del", "expected": expected[i - 1], "observed": None,
                        "expected_index": i - 1, "observed_index": None})
            i -= 1
        else:
            out.append({"op": "ins", "expected": None, "observed": observed[j - 1],
                        "expected_index": None, "observed_index": j - 1})
            j -= 1
    return list(reversed(out))


def _validity_map(validity_paths: Iterable[str]) -> dict[str, dict]:
    out = {}
    for spec in validity_paths:
        system, path = spec.split("=", 1)
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        out[system] = {"status": data.get("status"),
                       "valid_languages": dict(data.get("valid_languages") or {})}
    return out


def _observations(path: str | os.PathLike[str]) -> dict[tuple[str, str], dict]:
    out: dict[tuple[str, str], dict] = defaultdict(dict)
    for row in load_jsonl(path):
        if row.get("measure") in {"duration_s", "trail_s_est"}:
            out[(str(row["system"]), str(row["item"]))][row["measure"]] = row.get("value")
    return dict(out)


def _recognition(path: str | os.PathLike[str]) -> dict[tuple[str, str], dict]:
    out = {}
    for row in load_jsonl(path):
        key = (str(row["system"]), str(row["item"]))
        if key in out:
            raise ValueError(f"duplicate recognition record {key}")
        out[key] = row
    return out


def _describe_raw(rows: list[dict], capped: list[dict], supported: list[dict], unsupported: int) -> str:
    if not rows:
        return "No generation rows were supplied."
    tails = [r["tail_s"] for r in rows if r["tail_s"] is not None]
    capped_tails = [r["tail_s"] for r in capped if r["tail_s"] is not None]
    counts = Counter(r["class"] for r in supported)
    if not capped:
        return (f"The parent stratum has {len(rows)} measured items and no capped item; its energy tail is "
                f"{min(tails):.2f}–{max(tails):.2f} s (median {sorted(tails)[len(tails)//2]:.2f} s).")
    cls = ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "no recogniser-classified capped items"
    tail_text = (f"capped energy tails span {min(capped_tails):.2f}–{max(capped_tails):.2f} s"
                 if capped_tails else "capped energy tails are missing")
    return (f"The raw table shows {len(capped)} capped items; {tail_text}. Among the {len(supported)} capped "
            f"items whose language has a valid recogniser cell, the classes are {cls}; {unsupported} capped "
            "items are unsupported for recogniser-based classes. This description is written before the frozen "
            "thresholds are read.")


def _self_check(supported: list[dict], decision_candidate: str) -> dict:
    counts = Counter(r["class"] for r in supported)
    total = sum(counts.values())
    dominant = counts.most_common(1)[0] if counts else (None, 0)
    reasons = []
    if not supported:
        reasons.append("no capped item has a valid recogniser class")
    if total and dominant[1] / total >= 0.90:
        reasons.append(f"{dominant[0]} holds {dominant[1]}/{total} classifiable capped items, so the rule cannot discriminate")
    # A branch is contradictory when the table's dominant class says one thing
    # and the threshold branch names the opposite mechanism.  This is kept
    # explicit so a future frozen-rule change cannot silently hide the check.
    if dominant[0] == "SILENT TAIL" and decision_candidate == "ALIGNMENT FAILURE":
        reasons.append("the selected alignment branch contradicts a raw table dominated by silent tails")
    if dominant[0] in {"STALL", "BABBLE"} and decision_candidate == "STOP HEAD / INFERENCE RATE BOUND":
        reasons.append("the selected stop-head branch contradicts a raw table dominated by continuing speech/text failures")
    return {"accepted": not reasons, "reasons": reasons, "class_counts": dict(counts),
            "dominant_class": dominant[0], "dominant_fraction": (dominant[1] / total if total else None)}


def analyse(manifest: list[dict], observations: list[dict], recognition: list[dict], validity: dict[str, dict],
            *, segmenter: Callable[[str], list[str]] | None = None,
            aligner: Callable[[list[str], list[str]], list[dict]] | None = None) -> dict:
    """Return aggregated M2b evidence; per-item rows are deliberately not returned."""
    _validate_unique(manifest)
    segmenter = segmenter or _default_segmenter
    aligner = aligner or _default_aligner
    obs = _observations_from_rows(observations)
    rec = {(str(r["system"]), str(r["item"])): r for r in recognition}
    per_system = defaultdict(list)
    missing_obs, missing_rec, invalid_rec = [], [], []
    all_summary = []
    for row in manifest:
        key = (str(row["system"]), str(row["item"]))
        o = obs.get(key, {})
        duration = o.get("duration_s")
        trail = o.get("trail_s_est")
        speech_end = None if duration is None or trail is None else float(duration) - float(trail)
        entry = {"system": str(row["system"]), "language": str(row.get("language")),
                 "stratum": str(row.get("stratum", "parent")), "hit_cap": bool(row.get("hit_cap")),
                 "duration_s": duration, "estimated_speech_end_s": speech_end,
                 "tail_s": None if trail is None else float(trail),
                 "silent_tail_margin_s": None if trail is None else float(trail) - SILENT_TAIL_S,
                 "class": "NOT_CAPPED" if not row.get("hit_cap") else "UNSUPPORTED",
                 "recogniser_valid": False, "recognised_fraction": None,
                 "recognition_margin_s": None, "stall_margin_s": None,
                 "babble_margin_s": None, "alignment": None}
        if duration is None or trail is None:
            missing_obs.append(key)
        if row.get("hit_cap"):
            vd = validity.get(str(row["system"]), {})
            entry["recogniser_valid"] = bool((vd.get("valid_languages") or {}).get(str(row.get("language")), False))
            # Energy is primary and can classify a long quiet tail without a recogniser.
            if trail is not None and float(trail) >= SILENT_TAIL_S:
                entry["class"] = "SILENT TAIL"
            else:
                valid = entry["recogniser_valid"]
                rr = rec.get(key)
                if rr is None:
                    missing_rec.append(key)
                elif rr.get("status") != "MEASURED" or not isinstance(rr.get("phones"), list):
                    invalid_rec.append({"key": key, "status": rr.get("status"), "reason": rr.get("reason")})
                elif valid and speech_end is not None:
                    expected = segmenter(str(row.get("ipa", "")))
                    exact, final_end, ops = _alignment_rows(expected, list(rr.get("phones") or []), rr.get("times"), aligner)
                    frac = exact / len(expected) if expected else None
                    entry["recognised_fraction"] = frac
                    entry["recognition_margin_s"] = None if frac is None else STALL_RECOGNITION_FRACTION - frac
                    entry["stall_margin_s"] = float(speech_end) - (float(duration) - STALL_TO_CAP_S)
                    entry["babble_margin_s"] = None if final_end is None else float(speech_end) - final_end - BABBLE_AFTER_FINAL_S
                    entry["alignment"] = {"expected_phones": len(expected), "exact_matches": exact,
                                          "final_expected_end_s": final_end}
                    if entry["babble_margin_s"] is not None and entry["babble_margin_s"] >= 0:
                        entry["class"] = "BABBLE"
                    elif (frac is not None and frac < STALL_RECOGNITION_FRACTION and
                          entry["stall_margin_s"] >= 0):
                        entry["class"] = "STALL"
                    else:
                        entry["class"] = "NO FROZEN CLASS"
                elif not valid:
                    entry["class"] = "UNSUPPORTED"
        per_system[str(row["system"])].append(entry)
        all_summary.append(entry)

    def summary_for(rows: list[dict]) -> dict:
        capped = [r for r in rows if r["hit_cap"]]
        primary = [r["tail_s"] for r in rows if r["tail_s"] is not None]
        counts = Counter(r["class"] for r in capped)
        valid = [r for r in capped if r["recogniser_valid"] and r["class"] != "UNSUPPORTED"]
        unsupported = sum(r["class"] == "UNSUPPORTED" for r in capped)
        tail_stats = {"items": len(primary),
                      "mean_s": sum(primary) / len(primary) if primary else None,
                      "min_s": min(primary) if primary else None,
                      "max_s": max(primary) if primary else None,
                      "median_s": sorted(primary)[len(primary) // 2] if primary else None,
                      "at_least_2s": sum(x >= SILENT_TAIL_S for x in primary)}
        candidate = None
        if capped and counts.get("SILENT TAIL", 0) / len(capped) >= 0.70:
            candidate = "STOP HEAD / INFERENCE RATE BOUND"
        elif capped and ((counts.get("STALL", 0) + counts.get("BABBLE", 0)) / len(capped) >= 0.30):
            candidate = "ALIGNMENT FAILURE"
        else:
            candidate = "NO FROZEN BRANCH"
        check = _self_check(valid, candidate)
        branch = candidate if check["accepted"] and unsupported == 0 else "NOT ACCEPTED BY SELF-CHECK" if not check["accepted"] else "UNSUPPORTED"
        return {"items": len(rows), "capped_items": len(capped), "languages": sorted({r["language"] for r in rows}),
                "class_counts": dict(counts), "tail_primary": tail_stats,
                "recogniser_classifiable_capped_items": len(valid), "recogniser_unsupported_capped_items": unsupported,
                "frozen_candidate": candidate, "self_check": check, "branch": branch,
                "raw_description": _describe_raw(rows, capped, valid, unsupported)}

    by_stratum = {}
    for stratum in sorted({str(r.get("stratum", "parent")) for r in manifest}):
        by_stratum[stratum] = {}
        for system in sorted({str(r["system"]) for r in manifest if str(r.get("stratum", "parent")) == stratum}):
            by_stratum[stratum][system] = summary_for([r for r in all_summary if r["stratum"] == stratum and r["system"] == system])
    return {"schema": "upb-measures-m2b/1",
            "status": "MEASURED" if not missing_obs else "UNSUPPORTED",
            "primary": "STIT observe-audio energy speech_end_s_est and duration_s; tail_s = duration_s - speech_end_s_est",
            "thresholds": {"silent_tail_s": SILENT_TAIL_S, "babble_after_final_phone_s": BABBLE_AFTER_FINAL_S,
                           "stall_to_cap_s": STALL_TO_CAP_S, "stall_recognised_fraction": STALL_RECOGNITION_FRACTION,
                           "frozen_original_silent_tail_fraction": 0.70, "frozen_original_stall_babble_fraction": 0.30},
            "specified_parent_languages": list(SPECIFIED_PARENT_LANGUAGES),
            "actual_parent_languages": sorted({str(r["language"]) for r in manifest if r.get("stratum") == "parent"}),
            "strata": by_stratum,
            "missing": {"energy_observations": missing_obs, "recognition": missing_rec, "invalid_recognition": invalid_rec}}


def _observations_from_rows(rows: list[dict]) -> dict[tuple[str, str], dict]:
    out: dict[tuple[str, str], dict] = defaultdict(dict)
    for row in rows:
        if row.get("measure") in {"duration_s", "trail_s_est"}:
            out[(str(row["system"]), str(row["item"]))][row["measure"]] = row.get("value")
    return dict(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--observations", type=Path)
    ap.add_argument("--recognition", type=Path)
    ap.add_argument("--parent-result", action="append", default=[], metavar="SYSTEM=RESULTS_JSON")
    ap.add_argument("--kabyle-manifest", type=Path)
    ap.add_argument("--build-manifest", type=Path, help="write a combined derived manifest and exit")
    ap.add_argument("--validity", action="append", default=[], metavar="SYSTEM=RECOGNITION_JSON")
    ap.add_argument("--detail-out", type=Path, help="worker-only per-item detail; never commit this file")
    args = ap.parse_args(argv)
    audit_root = Path.home() / "upb-runtime" / "audit" / "measures_20261213"
    for path in (args.out, args.manifest, args.observations, args.recognition, args.detail_out):
        if path is not None and audit_root.resolve() not in path.expanduser().resolve().parents:
            raise SystemExit("all M2b files must remain under ~/upb-runtime/audit/measures_20261213/")
    if args.build_manifest:
        if audit_root.resolve() not in args.build_manifest.expanduser().resolve().parents:
            raise SystemExit("combined manifest must remain under ~/upb-runtime/audit/measures_20261213/")
        rows = load_parent_rows(args.parent_result)
        if args.kabyle_manifest:
            rows.extend(load_kabyle_rows(args.kabyle_manifest))
        write_manifest(rows, args.build_manifest)
        print(json.dumps({"manifest": str(args.build_manifest), "items": len(rows),
                          "parent_items": sum(r.get("stratum") == "parent" for r in rows),
                          "kabyle_items": sum(r.get("stratum") == "kabyle" for r in rows)}))
        return 0
    if not all((args.out, args.manifest, args.observations, args.recognition)):
        ap.error("--out, --manifest, --observations and --recognition are required unless --build-manifest is used")
    manifest = load_jsonl(args.manifest)
    observations = load_jsonl(args.observations)
    recognition = load_jsonl(args.recognition)
    result = analyse(manifest, observations, recognition, _validity_map(args.validity))
    if args.detail_out:
        # Deliberately separate and explicitly labelled: this file is not an
        # aggregate and must stay on the worker/local untracked evidence store.
        details = []
        obs = _observations_from_rows(observations)
        rec = {(str(r["system"]), str(r["item"])): r for r in recognition}
        for row in manifest:
            o = obs.get((str(row["system"]), str(row["item"])), {})
            details.append({"system": row["system"], "item": row["item"], "language": row.get("language"),
                            "stratum": row.get("stratum"), "hit_cap": row.get("hit_cap"),
                            "duration_s": o.get("duration_s"), "trail_s_est": o.get("trail_s_est"),
                            "recognition_present": (str(row["system"]), str(row["item"])) in rec})
        args.detail_out.write_text(json.dumps({"schema": "upb-measures-m2b-detail/1", "items": details},
                                               ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "strata": result["strata"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
