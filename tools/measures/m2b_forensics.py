#!/usr/bin/env python3
"""M2b stop forensics with an energy-primary, fail-closed contract.

The evaluator treats STIT's energy tail as the primary observation. Phone
recognition is a secondary diagnostic and is never allowed to turn an invalid
language cell into a zero. The CLI refuses a manifest that is not the
registered parent panel, so an accidental extra language cannot become a
scientific result.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Callable, Iterable


PARENT_SYSTEMS = ("G1-EMA", "G1-RAW", "K0L", "K0Lb", "K0Xb4k-EMA")
SPECIFIED_PARENT_LANGUAGES = ("cs", "en", "hi", "it", "sw", "xh", "yo")
SILENT_TAIL_S = 2.0
BABBLE_AFTER_FINAL_S = 1.0
STALL_TO_CAP_S = 1.0
STALL_RECOGNITION_FRACTION = 0.80
CAP_FRAME_S = 0.08
MEASURES = ("duration_s", "trail_s_est")


def load_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def canonical_item(item: str) -> str:
    """Collapse the known STIT observe-audio duplicate seed suffix."""
    value = str(item)
    while True:
        match = re.match(r"^(.*#s(\d+))#s\2$", value)
        if not match:
            return value
        value = match.group(1)


def _key(row: dict) -> tuple[str, str]:
    return str(row["system"]), canonical_item(str(row["item"]))


def _validate_unique(rows: Iterable[dict], *, what: str = "rows") -> None:
    seen = set()
    for row in rows:
        key = _key(row)
        if key in seen:
            raise ValueError(f"duplicate {what} key after item canonicalisation: {key}")
        seen.add(key)


def parent_manifest_rows(system: str, results_path: str | Path) -> list[dict]:
    data = json.loads(Path(results_path).read_text(encoding="utf-8"))
    base = Path(results_path).parent
    rows = []
    for rec in data.get("records", []):
        if not isinstance(rec.get("hit_max_frames"), bool):
            raise ValueError(f"hit_max_frames is not boolean for {rec.get('filename')!r}")
        wav = Path(rec["wav_file"])
        rows.append({"item": f"{rec['filename']}#s{rec['seed']}", "system": system,
                     "seed": rec["seed"], "audio": str(wav if wav.is_absolute() else (base / wav).resolve()),
                     "language": rec["language"], "ipa": rec["ipa"],
                     "hit_cap": bool(rec["hit_max_frames"]), "frames": rec.get("frames"), "stratum": "parent"})
    return rows


def load_parent_rows(specs: Iterable[str]) -> list[dict]:
    rows = []
    seen_systems = set()
    for spec in specs:
        system, path = spec.split("=", 1)
        if system not in PARENT_SYSTEMS:
            raise ValueError(f"unexpected parent system {system!r}")
        if system in seen_systems:
            raise ValueError(f"duplicate parent-result specification for {system!r}")
        seen_systems.add(system)
        rows.extend(parent_manifest_rows(system, path))
    return rows


def load_kabyle_rows(path: str | Path) -> list[dict]:
    rows = []
    for raw in load_jsonl(path):
        if raw.get("lang", raw.get("language")) != "kab":
            raise ValueError(f"Kabyle stratum contains non-Kabyle row: {raw.get('item')!r}")
        item = str(raw["item"])
        if raw.get("seed") is not None and not item.endswith(f"#s{raw['seed']}"):
            item = f"{item}#s{raw['seed']}"
        hit_cap = raw.get("hit_cap", raw.get("hit_max_frames"))
        if not isinstance(hit_cap, bool):
            raise ValueError(f"Kabyle row has no boolean hit_cap: {raw.get('item')!r}")
        rows.append({**raw, "item": item, "hit_cap": hit_cap, "language": "kab", "stratum": "kabyle",
                     "audio": raw["audio"]})
    return rows


def write_manifest(rows: list[dict], path: str | Path) -> None:
    _validate_unique(rows, what="manifest")
    Path(path).write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
                          encoding="utf-8")


def _validate_manifest(manifest: list[dict]) -> None:
    _validate_unique(manifest, what="manifest")
    required = {"system", "item", "language", "ipa", "hit_cap", "stratum", "frames"}
    for row in manifest:
        missing = required - set(row)
        if missing or not isinstance(row["hit_cap"], bool):
            raise ValueError(f"invalid manifest row {row.get('item')!r}: missing={sorted(missing)}")
        if not all(isinstance(row.get(field), str) and row[field].strip() for field in
                   ("system", "item", "language", "ipa")):
            raise ValueError(f"manifest identity/IPA is not a non-empty string: {row.get('item')!r}")
        frame_count = _numeric(row.get("frames"))
        if frame_count is None or frame_count < 0:
            raise ValueError(f"manifest frames is not a finite non-negative number: {row.get('item')!r}")
        if row["system"] not in PARENT_SYSTEMS:
            raise ValueError(f"unexpected system {row['system']!r}")
        if row["stratum"] == "kabyle" and row["language"] != "kab":
            raise ValueError(f"Kabyle row is not language kab: {row['item']!r}")
        if row["stratum"] not in {"parent", "kabyle"}:
            raise ValueError(f"unexpected stratum {row['stratum']!r}")
    parent = [r for r in manifest if r["stratum"] == "parent"]
    systems = {str(r["system"]) for r in parent}
    if systems != set(PARENT_SYSTEMS):
        raise ValueError(f"parent systems mismatch: expected {PARENT_SYSTEMS}, got {sorted(systems)}")
    actual = {str(r["language"]) for r in parent}
    if actual != set(SPECIFIED_PARENT_LANGUAGES):
        raise ValueError("parent language panel mismatch: "
                         f"expected {sorted(SPECIFIED_PARENT_LANGUAGES)}, got {sorted(actual)}")
    kab_systems = {str(r["system"]) for r in manifest if r["stratum"] == "kabyle"}
    if kab_systems != set(PARENT_SYSTEMS):
        raise ValueError(f"Kabyle system panel mismatch: expected {PARENT_SYSTEMS}, got {sorted(kab_systems)}")
    panels: dict[tuple[str, str], set[str]] = {}
    for system in PARENT_SYSTEMS:
        rows = [r for r in parent if r["system"] == system]
        languages = {str(r["language"]) for r in rows}
        if languages != set(SPECIFIED_PARENT_LANGUAGES):
            raise ValueError(f"{system} parent language panel mismatch: {sorted(languages)}")
        panels[("parent", system)] = {canonical_item(r["item"]) for r in rows}
        kab = [r for r in manifest if r["stratum"] == "kabyle" and r["system"] == system]
        if kab:
            panels[("kabyle", system)] = {canonical_item(r["item"]) for r in kab}
    for stratum in {key[0] for key in panels}:
        reference = next(value for (kind, _), value in panels.items() if kind == stratum)
        for (kind, system), value in panels.items():
            if kind == stratum and value != reference:
                raise ValueError(f"{stratum} panels are not paired across systems: {system}")
    metadata: dict[tuple[str, str], tuple[str, str]] = {}
    for row in manifest:
        key = (str(row["stratum"]), canonical_item(row["item"]))
        value = (str(row["language"]), row["ipa"])
        if key in metadata and metadata[key] != value:
            raise ValueError(f"paired item metadata mismatch: {key}")
        metadata[key] = value


def _parse_valid_languages(raw: object, *, system: str) -> dict[str, bool]:
    if not isinstance(raw, dict):
        raise ValueError(f"validity[{system}].valid_languages must be dict[str, bool]")
    result = {}
    for language, flag in raw.items():
        if not isinstance(language, str) or not isinstance(flag, bool):
            raise ValueError(f"validity[{system}].valid_languages[{language!r}] must be bool")
        result[language] = flag
    return result


def _validity_map(validity_paths: Iterable[str]) -> dict[str, dict]:
    out = {}
    for spec in validity_paths:
        system, path = spec.split("=", 1)
        if system in out:
            raise ValueError(f"duplicate validity specification for {system!r}")
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        out[system] = {"status": data.get("status"),
                       "valid_languages": _parse_valid_languages(data.get("valid_languages"), system=system)}
    return out


def _observation_map(rows: list[dict]) -> dict[tuple[str, str], dict]:
    out: dict[tuple[str, str], dict] = defaultdict(dict)
    for row in rows:
        if row.get("measure") not in MEASURES:
            continue
        key = _key(row)
        measure = row["measure"]
        if measure in out[key]:
            raise ValueError(f"duplicate observation {key} / {measure}")
        out[key][measure] = {"status": row.get("status"), "value": row.get("value"),
                             "reason": row.get("reason", "")}
    return dict(out)


def _recognition_map(rows: list[dict]) -> dict[tuple[str, str], dict]:
    out = {}
    for row in rows:
        key = _key(row)
        if key in out:
            raise ValueError(f"duplicate recognition key after canonicalisation: {key}")
        out[key] = row
    return out


def _numeric(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _observation_values(observations: dict, key: tuple[str, str]) -> tuple[float | None, float | None, str | None]:
    records = [observations.get(key, {}).get(measure) for measure in MEASURES]
    if any(record is None for record in records):
        return None, None, "missing observation"
    if any(record.get("status") != "MEASURED" for record in records):
        return None, None, "observation not MEASURED"
    duration, trail = (_numeric(record.get("value")) for record in records)
    if duration is None or trail is None or duration <= 0 or trail < 0 or trail > duration:
        return None, None, "invalid duration/trail observation"
    return duration, trail, None


def _alignment_rows(expected: list[str], observed: list[str], times: list | None,
                    aligner: Callable[[list[str], list[str]], list[dict]],
                    duration_s: float) -> tuple[int, float | None, bool, list[dict]]:
    if (not expected or not observed or
            not all(isinstance(phone, str) and phone.strip() for phone in [*expected, *observed]) or
            not isinstance(times, list) or len(times) != len(observed)):
        return 0, None, False, []
    previous_end = 0.0
    for span in times[:len(observed)]:
        if not isinstance(span, (list, tuple)) or len(span) != 2 or _numeric(span[0]) is None or _numeric(span[1]) is None:
            return 0, None, False, []
        start, end = float(span[0]), float(span[1])
        if start < 0 or end < start or end > duration_s + 0.25 or start < previous_end - 1e-6:
            return 0, None, False, []
        previous_end = end
    ops = aligner(expected, observed)
    exact = sum(op["op"] == "equal" for op in ops if op.get("expected_index") is not None)
    final = next((op for op in ops if op.get("expected_index") == len(expected) - 1), None)
    if final is None or final.get("op") != "equal" or final.get("observed_index") is None:
        return exact, None, True, ops
    return exact, float(times[int(final["observed_index"])][1]), True, ops


def _default_segmenter(ipa: str) -> list[str]:
    from stit.recognition import ref_segments
    return list(ref_segments(ipa))


def _default_aligner(expected: list[str], observed: list[str]) -> list[dict]:
    """Align expected phones to the optimal earliest prefix of observed phones."""
    insert_cost, substitute_cost, delete_cost = 1, 2, 3
    n, m = len(expected), len(observed)
    # Keep exact-match count as a secondary objective.  A scalar edit cost is
    # insufficient here: two substitutions can tie an insertion/equal/deletion
    # path, and the latter contains more real phone matches.
    d = [[(0, 0)] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = (i * delete_cost, 0)
    for j in range(1, m + 1):
        d[0][j] = (j * insert_cost, 0)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            equal = expected[i - 1] == observed[j - 1]
            candidates = [
                (d[i - 1][j - 1][0] + (0 if equal else substitute_cost),
                 d[i - 1][j - 1][1] + int(equal), 0),
                (d[i - 1][j][0] + delete_cost, d[i - 1][j][1], 1),
                (d[i][j - 1][0] + insert_cost, d[i][j - 1][1], 2),
            ]
            cost, matches, _ = min(candidates, key=lambda candidate: (candidate[0], -candidate[1], candidate[2]))
            d[i][j] = (cost, matches)
    def end_key(j: int) -> tuple[int, int, int, int]:
        final_exact = int(j > 0 and expected[n - 1] == observed[j - 1]
                         and d[n][j][1] == d[n - 1][j - 1][1] + 1)
        return d[n][j][0], -d[n][j][1], 0 if final_exact else 1, j

    end = min(range(m + 1), key=end_key)
    i, j, out = n, end, []
    while i or j:
        equal = bool(i and j and expected[i - 1] == observed[j - 1])
        candidates = []
        if i and j:
            candidates.append((d[i - 1][j - 1][0] + (0 if equal else substitute_cost),
                              d[i - 1][j - 1][1] + int(equal), 0, "diag"))
        if i:
            candidates.append((d[i - 1][j][0] + delete_cost, d[i - 1][j][1], 1, "del"))
        if j:
            candidates.append((d[i][j - 1][0] + insert_cost, d[i][j - 1][1], 2, "ins"))
        _, _, _, operation = min(candidates, key=lambda candidate: (candidate[0], -candidate[1], candidate[2]))
        if operation == "diag":
            out.append({"op": "equal" if expected[i - 1] == observed[j - 1] else "sub",
                        "expected": expected[i - 1], "observed": observed[j - 1],
                        "expected_index": i - 1, "observed_index": j - 1})
            i -= 1
            j -= 1
        elif operation == "del":
            out.append({"op": "del", "expected": expected[i - 1], "observed": None,
                        "expected_index": i - 1, "observed_index": None})
            i -= 1
        else:
            out.append({"op": "ins", "expected": None, "observed": observed[j - 1],
                        "expected_index": None, "observed_index": j - 1})
            j -= 1
    return list(reversed(out))


def _wilson(k: int, n: int) -> list[float] | None:
    if not n:
        return None
    z = 1.959963984540054
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def _wilson_envelope(known: int, unknown: int, n: int) -> list[float] | None:
    if not n:
        return None
    lower = _wilson(known, n)
    upper = _wilson(known + unknown, n)
    return [lower[0], upper[1]]


def _stats(values: list[float]) -> dict:
    return {"n": len(values), "mean_s": round(sum(values) / len(values), 4) if values else None,
            "median_s": round(float(median(values)), 4) if values else None,
            "min_s": round(min(values), 4) if values else None,
            "max_s": round(max(values), 4) if values else None,
            "at_least_2s": sum(value >= SILENT_TAIL_S for value in values)}


def _describe_raw(rows: list[dict], capped: list[dict]) -> str:
    tails = [float(row["tail_s"]) for row in capped if row.get("tail_s") is not None
             and row.get("uncertainty") != "zero speech / all-silent audio"]
    stratum = rows[0]["stratum"] if rows else "unknown"
    if not capped:
        return f"The {stratum} stratum has no capped item."
    if not tails:
        return f"The {stratum} stratum has {len(capped)} capped items but no measured energy tails."
    return (f"The {stratum} stratum has {len(capped)} capped items; raw energy tails span "
            f"{min(tails):.2f}–{max(tails):.2f} s (median {median(tails):.2f} s).")


def _classify_summary(rows: list[dict]) -> dict:
    capped = [row for row in rows if row["hit_cap"]]
    non_capped = [row for row in rows if not row["hit_cap"]]
    counts = Counter(row["class"] for row in capped)
    n = len(capped)
    silent_known = counts.get("SILENT TAIL", 0)
    missing_energy = sum(row.get("uncertainty") in {"missing observation", "observation not MEASURED",
                                                    "invalid duration/trail observation", "frame/duration mismatch"}
                         for row in capped)
    zero_speech_capped = sum(row.get("uncertainty") == "zero speech / all-silent audio" for row in capped)
    zero_speech_non_capped = sum(row.get("uncertainty") == "zero speech / all-silent audio" for row in non_capped)
    recogniser_unknown = sum(row["class"] == "UNSUPPORTED" and row.get("uncertainty") in {
        "recogniser unsupported", "missing recognition", "invalid recognition", "invalid alignment",
        "final phone unmatched"
    } for row in capped)
    silent_unknown = missing_energy + zero_speech_capped
    silent_bounds = None if not n else [round(silent_known / n, 4),
                                        round((silent_known + silent_unknown) / n, 4)]
    alignment_known = counts.get("STALL", 0) + counts.get("BABBLE", 0)
    alignment_unknown = missing_energy + recogniser_unknown + zero_speech_capped
    alignment_bounds = None if not n else [round(alignment_known / n, 4),
                                           round((alignment_known + alignment_unknown) / n, 4)]
    silent_hit = bool(n and silent_known * 10 >= 7 * n)
    align_hit = bool(n and alignment_known * 10 >= 3 * n)
    silent_upper_below = bool(n and (silent_known + silent_unknown) * 10 < 7 * n)
    align_upper_below = bool(n and (alignment_known + alignment_unknown) * 10 < 3 * n)
    if silent_hit and align_hit:
        candidate = "CONFLICTING BRANCHES"
    elif silent_hit and align_upper_below:
        candidate = "STOP HEAD / INFERENCE RATE BOUND"
    elif align_hit and silent_upper_below:
        candidate = "ALIGNMENT FAILURE"
    elif n and silent_upper_below and align_upper_below:
        candidate = "NO FROZEN BRANCH"
    else:
        candidate = "INCONCLUSIVE BOUNDS"
    consistency = []
    unsupported_expected = missing_energy + zero_speech_capped + recogniser_unknown
    if counts.get("UNSUPPORTED", 0) != unsupported_expected:
        consistency.append("UNSUPPORTED count disagrees with the unknown-cell partition")
    for row in rows:
        if not row["hit_cap"] and row["class"] != "NOT_CAPPED":
            consistency.append(f"non-capped item has capped class: {row['item']}")
        if row["hit_cap"] and row["class"] == "NOT_CAPPED":
            consistency.append(f"capped item has NOT_CAPPED class: {row['item']}")
        if row["class"] in {"STALL", "BABBLE", "NO FROZEN CLASS"} and not row.get("recogniser_valid"):
            consistency.append(f"recogniser-dependent class lacks valid recogniser: {row['item']}")
        if (row["hit_cap"] and row.get("uncertainty") == "zero speech / all-silent audio"
                and row["class"] != "UNSUPPORTED"):
            consistency.append(f"zero-speech item has measured class: {row['item']}")
    measured_tail_silent = sum(r.get("tail_s") is not None and r.get("uncertainty") != "zero speech / all-silent audio"
                               and r["tail_s"] >= SILENT_TAIL_S for r in capped)
    if counts.get("SILENT TAIL", 0) != measured_tail_silent:
        consistency.append("SILENT TAIL count disagrees with the energy threshold")
    for row in capped:
        tail = row.get("tail_s")
        if row["class"] == "SILENT TAIL" and (tail is None or tail < SILENT_TAIL_S):
            consistency.append(f"silent tail threshold mismatch: {row['item']}")
        if row["class"] == "STALL" and (tail is None or tail > STALL_TO_CAP_S):
            consistency.append(f"stall threshold mismatch: {row['item']}")
        if row["class"] == "STALL" and (row.get("recognised_fraction") is None
                                         or row["recognised_fraction"] >= STALL_RECOGNITION_FRACTION):
            consistency.append(f"stall recognition mismatch: {row['item']}")
        if row["class"] == "BABBLE" and (row.get("babble_margin_s") is None
                                          or row["babble_margin_s"] < 0
                                          or (row.get("recognised_fraction") or 0) < STALL_RECOGNITION_FRACTION):
            consistency.append(f"babble alignment mismatch: {row['item']}")
    expected_silent_bounds = None if not n else [round(silent_known / n, 4),
                                                 round((silent_known + silent_unknown) / n, 4)]
    if silent_bounds != expected_silent_bounds:
        consistency.append("silent-tail bounds disagree with the unknown-cell partition")
    valid_capped_tails = [r["tail_s"] for r in capped if r.get("tail_s") is not None
                         and r.get("uncertainty") != "zero speech / all-silent audio"]
    return {"items": len(rows), "capped_items": n, "cap_rate": round(n / len(rows), 4) if rows else None,
            "class_counts": dict(counts), "zero_speech_items": zero_speech_capped,
            "zero_speech_non_capped": zero_speech_non_capped,
            "tail_capped": _stats(valid_capped_tails),
            "tail_non_capped": _stats([r["tail_s"] for r in non_capped if r.get("tail_s") is not None
                                        and r.get("uncertainty") != "zero speech / all-silent audio"]),
            "silent_tail_bounds": silent_bounds, "stall_babble_bounds": alignment_bounds,
            "wilson_silent_tail": _wilson_envelope(silent_known, silent_unknown, n),
            "wilson_stall_babble": _wilson_envelope(alignment_known, alignment_unknown, n),
            "unknown_energy_items": missing_energy, "unknown_recogniser_items": recogniser_unknown,
            "frozen_candidate": candidate, "raw_description": _describe_raw(rows, capped),
            "self_check": {"accepted": not consistency, "reasons": consistency}}


def _panel_overlap(manifest: list[dict]) -> dict:
    by_stratum: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for row in manifest:
        if row["hit_cap"]:
            by_stratum[row["stratum"]][canonical_item(row["item"])].add(str(row["system"]))
    result = {}
    for stratum, items in by_stratum.items():
        distribution = Counter(len(systems) for systems in items.values())
        pairs = Counter()
        systems = sorted({s for values in items.values() for s in values})
        for i, left in enumerate(systems):
            for right in systems[i + 1:]:
                pairs[f"{left} & {right}"] = sum(left in values and right in values for values in items.values())
        result[stratum] = {"items_with_cap_by_system_count": dict(distribution),
                           "pairwise_shared_cap_items": dict(pairs), "distinct_capped_items": len(items)}
    return result


def analyse(manifest: list[dict], observations: list[dict], recognition: list[dict], validity: dict[str, dict], *,
            segmenter: Callable[[str], list[str]] | None = None,
            aligner: Callable[[list[str], list[str]], list[dict]] | None = None,
            validate_contract: bool = True) -> dict:
    if validate_contract:
        _validate_manifest(manifest)
        if set(validity) != set(PARENT_SYSTEMS):
            raise ValueError(f"validity systems mismatch: expected {PARENT_SYSTEMS}, got {sorted(validity)}")
        actual_languages = {str(row["language"]) for row in manifest}
        for system in PARENT_SYSTEMS:
            valid_languages = _parse_valid_languages(validity[system].get("valid_languages"), system=system)
            validity[system] = {**validity[system], "valid_languages": valid_languages}
            if set(valid_languages) != actual_languages:
                raise ValueError(f"validity language panel mismatch for {system!r}: "
                                 f"expected {sorted(actual_languages)}, got {sorted(valid_languages)}")
        invalid_status = [system for system in PARENT_SYSTEMS if validity[system].get("status") != "MEASURED"]
        if invalid_status:
            raise ValueError(f"validity status is not MEASURED for {invalid_status}")
    else:
        _validate_unique(manifest, what="manifest")
    segmenter = segmenter or _default_segmenter
    aligner = aligner or _default_aligner
    obs = _observation_map(observations)
    rec = _recognition_map(recognition)
    all_rows = []
    missing = {"energy_observations": [], "recognition": [], "invalid_recognition": []}
    for row in manifest:
        key = _key(row)
        duration, trail, observation_issue = _observation_values(obs, key)
        frames = _numeric(row.get("frames"))
        if observation_issue is None and frames is not None and abs(frames * CAP_FRAME_S - duration) > 0.12:
            observation_issue = "frame/duration mismatch"
        if observation_issue:
            duration = trail = None
            missing["energy_observations"].append({"key": key, "reason": observation_issue})
        speech_end = None if duration is None or trail is None else duration - trail
        zero_speech = speech_end is not None and (speech_end <= 0.05 or trail >= duration - 0.05)
        entry = {"system": str(row["system"]), "item": canonical_item(row["item"]), "language": str(row["language"]),
                 "stratum": str(row["stratum"]), "hit_cap": bool(row["hit_cap"]), "frames": row.get("frames"),
                 "duration_s": duration, "estimated_speech_end_s": speech_end, "tail_s": trail,
                 "class": "NOT_CAPPED" if not row["hit_cap"] else "UNSUPPORTED", "uncertainty": observation_issue,
                 "zero_speech": zero_speech,
                 "recogniser_valid": False, "recognised_fraction": None, "recognition_margin": None,
                 "stall_margin_s": None, "babble_margin_s": None, "alignment": None}
        if zero_speech and observation_issue is None:
            entry["uncertainty"] = "zero speech / all-silent audio"
        if row["hit_cap"] and observation_issue is None:
            v = validity.get(str(row["system"]), {})
            valid = v.get("status") == "MEASURED" and ((v.get("valid_languages") or {}).get(str(row["language"])) is True)
            entry["recogniser_valid"] = valid
            if zero_speech:
                entry["class"] = "UNSUPPORTED"
                entry["uncertainty"] = "zero speech / all-silent audio"
            elif trail >= SILENT_TAIL_S:
                entry["class"] = "SILENT TAIL"
                if valid:
                    rr = rec.get(key)
                    if rr is not None and rr.get("status") == "MEASURED" and isinstance(rr.get("phones"), list):
                        expected = segmenter(str(row.get("ipa", "")))
                        exact, final_end, ok, _ = _alignment_rows(expected, rr["phones"], rr.get("times"), aligner, duration)
                        if ok and expected:
                            entry["recognised_fraction"] = exact / len(expected)
                            entry["recognition_margin"] = STALL_RECOGNITION_FRACTION - entry["recognised_fraction"]
                            entry["alignment"] = {"expected_phones": len(expected), "observed_phones": len(rr["phones"]),
                                                  "exact_matches": exact, "final_matched": final_end is not None,
                                                  "final_end_s": final_end}
            elif not valid:
                entry["uncertainty"] = "recogniser unsupported"
            else:
                rr = rec.get(key)
                if rr is None:
                    entry["uncertainty"] = "missing recognition"
                    missing["recognition"].append(key)
                elif rr.get("status") != "MEASURED" or not isinstance(rr.get("phones"), list):
                    entry["uncertainty"] = "invalid recognition"
                    missing["invalid_recognition"].append({"key": key, "status": rr.get("status")})
                else:
                    expected = segmenter(str(row.get("ipa", "")))
                    exact, final_end, ok, _ = _alignment_rows(expected, rr["phones"], rr.get("times"), aligner, duration)
                    if not ok or not expected:
                        entry["uncertainty"] = "invalid alignment"
                        missing["invalid_recognition"].append({"key": key, "reason": "empty/malformed alignment"})
                    else:
                        fraction = exact / len(expected)
                        entry["recognised_fraction"] = fraction
                        entry["recognition_margin"] = STALL_RECOGNITION_FRACTION - fraction
                        entry["stall_margin_s"] = speech_end - (duration - STALL_TO_CAP_S)
                        entry["babble_margin_s"] = None if final_end is None else speech_end - final_end - BABBLE_AFTER_FINAL_S
                        entry["alignment"] = {"expected_phones": len(expected), "observed_phones": len(rr["phones"]),
                                              "exact_matches": exact, "final_matched": final_end is not None,
                                              "final_end_s": final_end}
                        if final_end is not None and fraction >= STALL_RECOGNITION_FRACTION and entry["babble_margin_s"] >= 0:
                            entry["class"] = "BABBLE"
                            entry["uncertainty"] = None
                        elif fraction >= STALL_RECOGNITION_FRACTION and final_end is None:
                            entry["uncertainty"] = "final phone unmatched"
                        elif fraction < STALL_RECOGNITION_FRACTION and trail <= STALL_TO_CAP_S:
                            entry["class"] = "STALL"
                            entry["uncertainty"] = None
                        else:
                            entry["class"] = "NO FROZEN CLASS"
                            entry["uncertainty"] = None
        all_rows.append(entry)
    summaries = {}
    for stratum in sorted({row["stratum"] for row in all_rows}):
        summaries[stratum] = {}
        for system in PARENT_SYSTEMS:
            rows = [row for row in all_rows if row["stratum"] == stratum and row["system"] == system]
            if rows:
                summaries[stratum][system] = _classify_summary(rows)
    by_language = {}
    for stratum in sorted({row["stratum"] for row in all_rows}):
        by_language[stratum] = {}
        for system in PARENT_SYSTEMS:
            languages = sorted({row["language"] for row in all_rows if row["stratum"] == stratum and row["system"] == system})
            for language in languages:
                rows = [row for row in all_rows if row["stratum"] == stratum and row["system"] == system and row["language"] == language]
                by_language[stratum][f"{system}|{language}"] = _classify_summary(rows)
    checks_ok = all(summary["self_check"]["accepted"] for group in summaries.values() for summary in group.values())
    checks_ok = checks_ok and all(summary["self_check"]["accepted"]
                                  for group in by_language.values() for summary in group.values())
    result = {"schema": "upb-measures-m2b/2", "status": "MEASURED" if not any(missing.values()) and checks_ok else "INCONCLUSIVE",
              "primary": "STIT trail_s_est (duration_s - speech_end_s_est); energy estimate, not VAD",
              "thresholds": {"silent_tail_s": SILENT_TAIL_S, "babble_after_final_phone_s": BABBLE_AFTER_FINAL_S,
                             "stall_to_cap_s": STALL_TO_CAP_S, "stall_recognised_fraction": STALL_RECOGNITION_FRACTION,
                             "dead_zone_s": [STALL_TO_CAP_S, SILENT_TAIL_S]},
              "specified_parent_languages": list(SPECIFIED_PARENT_LANGUAGES),
              "actual_parent_languages": sorted({row["language"] for row in manifest if row["stratum"] == "parent"}),
              "strata": summaries, "by_language": by_language, "cap_overlap": _panel_overlap(manifest),
              "missing": missing, "validity": {system: {"status": validity.get(system, {}).get("status"),
                                                          "valid_languages": sorted(language for language, flag in
                                                                                     (validity.get(system, {}).get("valid_languages") or {}).items()
                                                                                     if flag is True)}
                                          for system in sorted(validity)},
              "self_checks_ok": checks_ok, "canonicalised_observation_keys": True, "details": all_rows}
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--observations", type=Path)
    ap.add_argument("--recognition", type=Path)
    ap.add_argument("--parent-result", action="append", default=[], metavar="SYSTEM=RESULTS_JSON")
    ap.add_argument("--kabyle-manifest", type=Path)
    ap.add_argument("--build-manifest", type=Path)
    ap.add_argument("--filter-parent-languages", action="store_true")
    ap.add_argument("--validity", action="append", default=[], metavar="SYSTEM=VALIDITY_JSON")
    ap.add_argument("--detail-out", type=Path)
    args = ap.parse_args(argv)
    audit_root = Path.home() / "upb-runtime" / "audit" / "measures_20261213"
    for path in (args.out, args.manifest, args.observations, args.recognition, args.detail_out, args.build_manifest):
        if path is not None and audit_root.resolve() not in path.expanduser().resolve().parents:
            raise SystemExit("all M2b files must remain under ~/upb-runtime/audit/measures_20261213/")
    if args.build_manifest:
        rows = load_parent_rows(args.parent_result)
        if args.kabyle_manifest:
            rows.extend(load_kabyle_rows(args.kabyle_manifest))
        if args.filter_parent_languages:
            rows = [row for row in rows if row["stratum"] != "parent" or row["language"] in SPECIFIED_PARENT_LANGUAGES]
        _validate_manifest(rows)
        write_manifest(rows, args.build_manifest)
        print(json.dumps({"manifest": str(args.build_manifest), "items": len(rows)}))
        return 0
    if not all((args.out, args.manifest, args.observations, args.recognition)):
        ap.error("--out, --manifest, --observations and --recognition are required unless --build-manifest is used")
    try:
        result = analyse(load_jsonl(args.manifest), load_jsonl(args.observations), load_jsonl(args.recognition),
                         _validity_map(args.validity))
    except (ValueError, KeyError) as exc:
        raise SystemExit(f"M2b REFUSED BY INPUT CONTRACT: {exc}") from exc
    details = result.pop("details")
    if args.detail_out:
        args.detail_out.write_text(json.dumps({"schema": "upb-measures-m2b-detail/2", "items": details},
                                               ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "strata": result["strata"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

