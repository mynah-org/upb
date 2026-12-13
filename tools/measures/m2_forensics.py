#!/usr/bin/env python3
"""Classify capped generations and expose shared stop frames.

The worker-side command joins a STIT generation manifest, STIT audio
observations, STIT phone-recogniser records (which carry phone times), and
the evaluator's saved EOS traces.  The pure functions in this module are
also usable without STIT and are covered by the repository's pure tests.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable


FRAME_S = 0.08
SPEECH_EPSILON_S = 0.0


def load_jsonl(path: str | os.PathLike[str]) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def align(expected: list[str], observed: list[str]) -> list[dict]:
    """Deterministically align two phone lists and retain both indices."""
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
        # Substitution/equality wins ties, then deletion, then insertion.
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


def _time_end(times: list | None, index: int | None) -> float | None:
    if times is None or index is None or index >= len(times):
        return None
    t = times[index]
    if not isinstance(t, (list, tuple)) or len(t) != 2:
        return None
    try:
        return float(t[1])
    except (TypeError, ValueError):
        return None


def classify_cap(expected: list[str], observed: list[str], times: list | None,
                 speech_end_s: float | None, *, duration_s: float | None = None) -> dict:
    """Classify one capped item under the frozen M2 categories.

    A recogniser substitution still counts as reaching the text position;
    a missing final expected phone is a STALL.  BABBLE requires a recogniser
    phone after the final expected position, or an audio speech end later
    than that position by one codec frame.  Otherwise the remaining cap is a
    SILENT TAIL.  The raw alignment is returned so the classification is
    auditable rather than a count-only shortcut.
    """
    ops = align(expected, observed)
    last_expected = len(expected) - 1
    last = next((o for o in reversed(ops) if o["expected_index"] == last_expected), None)
    finished = last is not None and last["op"] == "equal" and last["observed_index"] is not None
    last_expected_end = _time_end(times, last["observed_index"]) if finished else None
    trailing = [o for o in ops if o["expected_index"] is None and o["observed_index"] is not None]
    trailing_after_last = []
    if finished:
        last_obs = last["observed_index"]
        trailing_after_last = [o for o in trailing if o["observed_index"] > last_obs]
    if finished and (times is None or last_expected_end is None or speech_end_s is None):
        return {"category": "UNSUPPORTED", "reason": "finished alignment lacks complete phone or acoustic timing",
                "text_finished": None, "last_expected_end_s": last_expected_end,
                "speech_end_s": speech_end_s, "duration_s": duration_s,
                "post_text_phones": None, "speech_after_text": None, "alignment": ops}
    speech_after = (finished and speech_end_s is not None and last_expected_end is not None
                    and speech_end_s > last_expected_end + SPEECH_EPSILON_S)
    if not finished:
        category = "STALL"
        reason = "the final expected phone is deleted or no observed phone reaches it"
    elif trailing_after_last or speech_after:
        category = "BABBLE"
        reason = "recognised material or estimated active speech continues after the final expected phone"
    else:
        category = "SILENT TAIL"
        reason = "the final expected phone is reached and no post-text speech is observed"
    return {"category": category, "reason": reason, "text_finished": finished,
            "last_expected_end_s": last_expected_end, "speech_end_s": speech_end_s,
            "duration_s": duration_s, "post_text_phones": len(trailing_after_last),
            "speech_after_text": bool(speech_after), "alignment": ops}


def stop_frame_rows(manifest: Iterable[dict], observations: Iterable[dict], traces: dict[tuple[str, str], list[float]]) -> list[dict]:
    """Return stop-frame and speech-end offsets for every joined generation."""
    obs = defaultdict(dict)
    for row in observations:
        if row.get("measure") in {"duration_s", "trail_s_est"}:
            obs[(str(row["system"]), str(row["item"]))][row["measure"]] = row.get("value")
    out = []
    for row in manifest:
        system = str(row["system"])
        key = f"{row['item']}#s{row['seed']}"
        trace = traces.get((system, key))
        if trace is None:
            continue
        item_obs = obs.get((system, key), {})
        duration = item_obs.get("duration_s")
        trail = item_obs.get("trail_s_est")
        speech_end = None if duration is None or trail is None else float(duration) - float(trail)
        stop = len(trace) - 1
        speech_frame = None if speech_end is None else int(round(speech_end / FRAME_S))
        out.append({"system": system, "item": str(row["item"]), "seed": row["seed"],
                    "hit_cap": bool(row["hit_cap"]), "frames": len(trace),
                    "stop_frame": stop, "speech_end_frame": speech_frame,
                    "offset_after_speech_end_frames": None if speech_frame is None else stop - speech_frame,
                    "offset_after_speech_end_s": None if speech_frame is None else round((stop - speech_frame) * FRAME_S, 4),
                    "trace_complete": True})
    return out


def shared_stop_frames(rows: Iterable[dict]) -> dict:
    by_system = defaultdict(list)
    for row in rows:
        by_system[row["system"]].append(row)
    result = {}
    for system, values in sorted(by_system.items()):
        counts = Counter(v["stop_frame"] for v in values)
        result[system] = [{"stop_frame": frame, "items": count,
                           "fraction": round(count / len(values), 6),
                           "examples": [v["item"] for v in values if v["stop_frame"] == frame][:8]}
                          for frame, count in sorted(counts.items(), key=lambda x: (-x[1], x[0]))]
    return result


def _read_traces(spec: str) -> tuple[str, dict[tuple[str, str], list[float]]]:
    system, directory = spec.split("=", 1)
    result = {}
    path = Path(directory) / "eos_traces.jsonl"
    for row in load_jsonl(path):
        key = (system, f"{row['filename']}#s{row['seed']}")
        if key in result:
            raise SystemExit(f"duplicate EOS trace for {key}")
        if not row.get("eos"):
            raise SystemExit(f"empty EOS trace for {key}")
        result[key] = [float(x) for x in row["eos"]]
    return system, result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", type=Path)
    ap.add_argument("observations", type=Path)
    ap.add_argument("recognition", type=Path, help="STIT recognition/0 JSONL")
    ap.add_argument("out", type=Path)
    ap.add_argument("--traces", action="append", required=True, metavar="SYSTEM=DIR")
    args = ap.parse_args(argv)
    audit_root = Path.home() / "upb-runtime" / "audit" / "measures_20261213"
    if audit_root.resolve() not in args.out.expanduser().resolve().parents:
        raise SystemExit("output must remain under ~/upb-runtime/audit/measures_20261213/")
    manifest = load_jsonl(args.manifest)
    manifest_keys = [(str(row["system"]), f"{row['item']}#s{row['seed']}") for row in manifest]
    if len(manifest_keys) != len(set(manifest_keys)):
        raise SystemExit("duplicate manifest item keys; refusing an ambiguous join")
    observations = load_jsonl(args.observations)
    recognition = {}
    for row in load_jsonl(args.recognition):
        key = (str(row["system"]), str(row["item"]))
        if key in recognition:
            raise SystemExit(f"duplicate recognition record for {key}")
        recognition[key] = row
    traces = {}
    for spec in args.traces:
        _, part = _read_traces(spec)
        traces.update(part)
    # STIT is the segmentation contract.  The pure API remains list-based.
    try:
        from stit.recognition import ref_segments
    except Exception as exc:
        raise SystemExit(f"STIT is required for M2 reference segmentation: {exc}")
    expected_keys = {(str(row["system"]), f"{row['item']}#s{row['seed']}") for row in manifest}
    recognition_keys = set(recognition)
    invalid_recognition = sorted(key for key, row in recognition.items()
                                if row.get("status") not in {"MEASURED", "COMPLETE"})
    trace_keys = set(traces)
    empty_traces = sorted(key for key, trace in traces.items() if not trace)
    obs_map = defaultdict(dict)
    for row in observations:
        if row.get("measure") in {"duration_s", "trail_s_est"}:
            key = (str(row["system"]), str(row["item"]))
            if row["measure"] in obs_map[key]:
                raise SystemExit(f"duplicate acoustic observation for {key} {row['measure']}")
            obs_map[key][row["measure"]] = row.get("value")
    missing_recognition = sorted(expected_keys - recognition_keys)
    missing_traces = sorted(expected_keys - trace_keys)
    missing_observations = sorted(key for key in expected_keys
                                  if not {"duration_s", "trail_s_est"}.issubset(obs_map.get(key, {})))
    capped, all_rows = [], []
    for row in manifest:
        system = str(row["system"])
        item = f"{row['item']}#s{row['seed']}"
        rec = recognition.get((system, item))
        trace = traces.get((system, item))
        if rec is None or trace is None or not trace:
            continue
        oo = obs_map.get((system, item), {})
        speech_end = None
        if oo.get("duration_s") is not None and oo.get("trail_s_est") is not None:
            speech_end = float(oo["duration_s"]) - float(oo["trail_s_est"])
        expected = ref_segments(str(row["ipa"]))
        diagnosis = classify_cap(expected, rec.get("phones") or [], rec.get("times"), speech_end,
                                 duration_s=oo.get("duration_s"))
        entry = {"system": system, "item": str(row["item"]), "seed": row["seed"],
                 "hit_cap": bool(row["hit_cap"]), "language": row.get("lang"),
                 "phones_expected": expected, "phones_observed": rec.get("phones") or [],
                 "recognition_status": rec.get("status"), **diagnosis}
        all_rows.append(entry)
        if row["hit_cap"]:
            capped.append(entry)
    frame_rows = stop_frame_rows(manifest, observations, traces)
    counts = Counter(r["category"] for r in capped)
    missing_traces = sorted(set(missing_traces) | set(empty_traces))
    incomplete = bool(missing_recognition or missing_traces or missing_observations or invalid_recognition or
                      any(r.get("category") == "UNSUPPORTED" for r in all_rows))
    status = "UNSUPPORTED" if incomplete else "MEASURED"
    cap_total = len(capped)
    silent_fraction = counts.get("SILENT TAIL", 0) / cap_total if cap_total else None
    stall_babble_fraction = (counts.get("STALL", 0) + counts.get("BABBLE", 0)) / cap_total if cap_total else None
    if status != "MEASURED" or not cap_total:
        branch = "UNSUPPORTED"
        branch_reason = "complete capped-item joins and timings are required"
    elif silent_fraction >= 0.70:
        branch = "STOP HEAD / INFERENCE RATE BOUND"
        branch_reason = "SILENT TAIL is at least 70% of cap hits"
    elif stall_babble_fraction >= 0.30:
        branch = "ALIGNMENT FAILURE / PROGRESS CONDITIONING AHEAD OF TRIM"
        branch_reason = "STALL plus BABBLE is at least 30% of cap hits"
    else:
        branch = "NO FROZEN BRANCH"
        branch_reason = "neither frozen cap threshold is reached"
    global_frames = Counter(r["stop_frame"] for r in frame_rows)
    constant_frames = [frame for frame, count in global_frames.items() if count == len(frame_rows)] if frame_rows else []
    out = {"schema": "upb-measures-m2/1", "status": status, "stit_capability": "observe-audio + recognition + align-phones",
           "classification_rule": "STALL if the final expected phone is not reached; BABBLE if post-text recognised speech or active speech remains; otherwise SILENT TAIL",
           "capped_items": capped, "all_items": all_rows, "stop_frames": frame_rows,
           "shared_stop_frames": shared_stop_frames(frame_rows),
           "decision": {"branch": branch, "reason": branch_reason, "silent_tail_fraction": silent_fraction,
                        "stall_babble_fraction": stall_babble_fraction,
                        "constant_absolute_stop_frames": sorted(constant_frames),
                        "constant_absolute_frame_triggered": bool(constant_frames)},
           "missing": {"manifest": len(manifest) - len(all_rows), "capped": sum(bool(r["hit_cap"]) for r in manifest) - len(capped),
                       "recognition": missing_recognition, "traces": missing_traces,
                       "observations": missing_observations, "invalid_recognition": invalid_recognition}}
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"status": out["status"], "items": len(all_rows), "capped": len(capped), "categories": counts}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

