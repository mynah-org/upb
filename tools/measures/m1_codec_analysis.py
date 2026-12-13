#!/usr/bin/env python3
"""Apply the frozen M1 rule to paired real/codec Kabyle probe tokens."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


TARGETS = {"q|k": ("q", "k"), "zˤ|z": ("zˤ", "z"), "sˤ|s": ("sˤ", "s")}
REQUIRED_PARENT_LANGUAGES = ("cs", "en", "hi", "it", "sw", "xh", "yo")


def paired_probe_rows(rows: list[dict], *, codec_model: str, targets=("q", "zˤ", "sˤ")) -> dict:
    grouped = defaultdict(dict)
    calibration = defaultdict(set)
    for row in rows:
        if row.get("rec") != "token":
            continue
        score_map = row.get("scores") or {}
        pair_names = [pair for pair in TARGETS if pair in score_map]
        if len(pair_names) != 1:
            continue
        pair = pair_names[0]
        key = (str(row.get("filename")), int(row.get("j")), pair)
        model = str(row.get("model"))
        if model == codec_model:
            side = "codec"
        elif model == "real_reference":
            side = "real"
        else:
            continue
        if key in grouped and side in grouped[key]:
            raise ValueError(f"duplicate {side} token {key}")
        grouped[key][side] = {**row, "judged_marked": float(score_map[pair]) > 0.0}
        calibration[pair].add(row.get("calibration", "unknown"))
    result = {}
    for pair in ("q|k", "zˤ|z", "sˤ|s"):
        common = [(key, value) for key, value in grouped.items() if key[2] == pair and set(value) == {"real", "codec"}]
        real_hits = [bool(v["real"].get("judged_marked")) for _, v in common]
        codec_hits = [bool(v["codec"].get("judged_marked")) for _, v in common]
        missing = sum(1 for key, v in grouped.items() if key[2] == pair and set(v) != {"real", "codec"})
        mismatched = [key for key, value in common
                      if any(value[condition].get(field) != value["real"].get(field)
                             for condition in ("codec",) for field in ("sym", "position", "word_index"))]
        result[pair] = {"tokens_real": sum(real_hits), "tokens_codec": sum(codec_hits), "paired_tokens": len(common),
                        "missing_real_or_codec": missing, "reference_metadata_mismatches": mismatched,
                        "coverage_complete": not missing and not mismatched,
                        "calibration_statuses": sorted(calibration[pair]),
                        "real_rate": sum(real_hits) / len(real_hits) if real_hits else None,
                        "codec_rate": sum(codec_hits) / len(codec_hits) if codec_hits else None,
                        "pairs": [(f"{key[0]}|j{key[1]}", float(c), float(r)) for (key, v), c, r in zip(common, codec_hits, real_hits)]}
    return result


def decide_probe(pair: dict, compare=None) -> dict:
    if not pair.get("paired_tokens") or pair.get("real_rate") is None:
        return {"status": "UNSUPPORTED", "reason": "no paired real/codec target tokens"}
    if not pair.get("coverage_complete", True):
        return {"status": "UNSUPPORTED", "reason": "real/codec probe token coverage or metadata is incomplete"}
    if not any(x == "validated" for x in pair.get("calibration_statuses", [])):
        return {"status": "UNSUPPORTED", "reason": "the Kabyle probe cell is not validated"}
    pairs = pair["pairs"]
    if compare is not None:
        stat = compare(pairs, kind="numeric", interval="t", min_units=2, min_items=2)
    else:
        values = [c - r for _, c, r in pairs]
        mean = sum(values) / len(values)
        if len(values) > 1:
            var = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
            h = 1.96 * (var / len(values)) ** 0.5
            stat = {"mean_change": mean, "interval95": [mean - h, mean + h], "units": len(values)}
        else:
            stat = {"mean_change": mean, "interval95": None, "units": len(values)}
    threshold = 0.9 * pair["real_rate"]
    below = pair["codec_rate"] <= threshold
    interval_excludes_zero = bool(stat.get("interval95") and stat["interval95"][1] < 0)
    return {"status": "MEASURED", "real_rate": pair["real_rate"], "codec_rate": pair["codec_rate"],
            "threshold_0.90_real": threshold, "paired_difference_codec_minus_real": stat,
            "below_0.90": below, "interval_excludes_zero_below": interval_excludes_zero,
            "decision": "CEILING" if below and interval_excludes_zero else "NO CEILING"}


def _align(expected: list[str], observed: list[str]) -> list[tuple[str | None, str | None]]:
    n, m = len(expected), len(observed)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1): d[i][0] = i
    for j in range(1, m + 1): d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j - 1] + (expected[i - 1] != observed[j - 1]),
                          d[i - 1][j] + 1, d[i][j - 1] + 1)
    i, j, out = n, m, []
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (expected[i - 1] != observed[j - 1]):
            out.append((expected[i - 1], observed[j - 1])); i -= 1; j -= 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            out.append((expected[i - 1], None)); i -= 1
        else:
            out.append((None, observed[j - 1])); j -= 1
    return list(reversed(out))


def recognizer_pairs(rows: list[dict]) -> dict:
    grouped = defaultdict(dict)
    for row in rows:
        if row.get("language") != "kab" or row.get("condition") not in {"real", "codec"}:
            continue
        key = (str(row.get("filename")), str(row.get("seed")))
        condition = str(row["condition"])
        if condition in grouped[key]:
            raise ValueError(f"duplicate recognizer {condition} item {key}")
        grouped[key][condition] = row
    out = {}
    for pair, (target, twin) in TARGETS.items():
        common = [(key, value) for key, value in grouped.items() if set(value) == {"real", "codec"}]
        stats = {condition: {"target_total": 0, "target_hits": 0, "twin_total": 0, "twin_false_alarms": 0}
                 for condition in ("real", "codec")}
        invalid = []
        for key, value in common:
            for condition, row in value.items():
                ref, hyp = list(row.get("ref") or []), list(row.get("hyp") or [])
                aligned = _align(ref, hyp)
                for expected, observed in aligned:
                    if expected == target:
                        stats[condition]["target_total"] += 1
                        stats[condition]["target_hits"] += int(observed == target)
                    elif expected == twin:
                        stats[condition]["twin_total"] += 1
                        stats[condition]["twin_false_alarms"] += int(observed == target)
                if row.get("hit_max_frames"):
                    invalid.append(key)
        if invalid or not common or any(stats[c][field] == 0 for c in stats for field in ("target_total", "twin_total")):
            out[pair] = {"status": "UNSUPPORTED", "common_items": len(common),
                         "invalid_max_frame_items": sorted(set(invalid)),
                         "missing_pairs": len(grouped) - len(common)}
            continue
        for condition, value in stats.items():
            value["target_recall"] = (value["target_hits"] / value["target_total"]
                                       if value["target_total"] else None)
            value["twin_false_alarm"] = (value["twin_false_alarms"] / value["twin_total"]
                                          if value["twin_total"] else None)
        out[pair] = {"status": "MEASURED", "common_items": len(common), "missing_pairs": len(grouped) - len(common),
                     "invalid_max_frame_items": [], "conditions": stats}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tokens", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--codec-model", default="M1-CODEC")
    ap.add_argument("--probe-report", type=Path)
    ap.add_argument("--recognition-report", type=Path, required=True)
    args = ap.parse_args(argv)
    audit_root = Path.home() / "upb-runtime" / "audit" / "measures_20261213"
    if audit_root.resolve() not in args.out.expanduser().resolve().parents:
        raise SystemExit("output must remain under ~/upb-runtime/audit/measures_20261213/")
    rows = [json.loads(x) for x in args.tokens.read_text(encoding="utf-8").splitlines() if x.strip()]
    try:
        from stit.paired import compare
    except Exception as exc:
        raise SystemExit(f"STIT is required for M1 paired intervals: {exc}")
    pairs = paired_probe_rows(rows, codec_model=args.codec_model)
    if args.probe_report:
        report = json.loads(args.probe_report.read_text(encoding="utf-8"))
        for pair_name, value in pairs.items():
            statuses = set()
            for cell in report.get("cells", {}).values():
                if cell.get("pair") == pair_name and cell.get("novelty") == "all":
                    statuses.add(cell.get("calibration", "unknown"))
            value["calibration_statuses"] = sorted(statuses)
    report = json.loads(args.recognition_report.read_text(encoding="utf-8"))
    recognition = recognizer_pairs(report.get("items", []))
    decisions = {}
    for key, value in pairs.items():
        probe_decision = decide_probe(value, compare)
        if probe_decision.get("status") != "MEASURED":
            decisions[key] = {**probe_decision, "recognizer": recognition.get(key, {})}
        else:
            decisions[key] = {**probe_decision, "recognizer": recognition.get(key, {}),
                              "recognizer_note": ("the ordinary recognizer cannot represent this emphatic target"
                                                  if recognition.get(key, {}).get("status") != "MEASURED" else None)}
    q = decisions.get("q|k", {})
    parent_languages = list(REQUIRED_PARENT_LANGUAGES)
    by_condition = report.get("by_condition_language", {})
    parent_coverage = {lang: all(by_condition.get(f"{condition}|{lang}", {}).get("utterances", 0) > 0
                                 for condition in ("real", "codec")) for lang in parent_languages}
    required_parent_valid = all(report.get("valid_languages", {}).get(lang) is True for lang in parent_languages)
    report_status_valid = report.get("status") == "COMPLETE"
    required_recognizer_valid = (report_status_valid and report.get("valid_languages", {}).get("kab") is True
                                 and required_parent_valid and all(parent_coverage.values()))
    status = "MEASURED" if all(v.get("status") == "MEASURED" for v in decisions.values()) and required_recognizer_valid else "UNSUPPORTED"
    recognizer_status = "MEASURED" if all(v.get("status") == "MEASURED" for v in recognition.values()) else "PARTLY MEASURED"
    out = {"schema": "upb-measures-m1/1", "status": status, "pairs": pairs,
           "recognizer_status": recognizer_status,
           "recognizer_valid_languages": report.get("valid_languages", {}),
           "recognizer_validation": {"kab_and_parent_cells_valid": required_recognizer_valid,
                                      "report_status_complete": report_status_valid,
                                      "parent_languages_seen": parent_languages,
                                      "parent_coverage": parent_coverage},
           "recognizer": recognition, "decisions": decisions,
           "q_training_reading": "STOP: read q as a codec ceiling, not a training problem" if q.get("decision") == "CEILING" and q.get("codec_rate", 1) <= 0.75 * q.get("real_rate", 0) else "continue q training reading"}
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"status": out["status"], "decisions": {k: v.get("decision", v.get("status")) for k, v in decisions.items()}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

