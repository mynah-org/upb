#!/usr/bin/env python3
"""E-F #351-style detectors + #319 simulation on EXISTING generations (CPU only).

Pure functions (no audio, no torch) over recognition.json items
(ref/hyp are phone-token lists; frames = kept generated frames;
hit_max_frames = cap flag) and eos_traces.jsonl (eos logit per frame).

Detector definitions (EXPLORATORY, phone-level analogues of upstream #351's
word-level checks; upstream uses ASR word transcripts, UPB recognition
items carry phone lists with no word boundaries):

clean_strict(seq): drop stress tokens 'ˈ','ˌ' only.
clean_loose(seq):  drop 'ˈ','ˌ','ː'.

ENDREP_STRICT: exists k in 3..10 such that hyp[-k:] == hyp[-2k:-k] == ref[-k:]
  (clean_strict) -- the final k phones are an exact immediate repetition of
  themselves and equal the reference's final k phones ("...an hour an hour").
ENDREP_LOOSE4: exists k in 4..6 such that lev(hyp[-k:], hyp[-2k:-k]) <= 1 AND
  lev(hyp[-k:], ref[-k:]) <= 1 (clean_loose). A 3-phone/1-edit variant was
  tried during development and discarded: hits were inspected and were
  recogniser/ref-internal near-repeats, not end repeats.

EMPTY: len(clean_strict(hyp)) == 0.
CAP: hit_max_frames is truthy.
SHORT_GEN: frames <= 6 (kept frames; 6 frames = 0.48 s at 80 ms/frame).
Shortest-quartile stratum: items whose ref_len (clean_strict) is at or below
the 25th percentile of ref_len within the set (numpy linear percentile,
per set, items counting each seed separately).

#319 simulation (eos_traces replay, threshold -1.0, crossing defined as
eos >= -1.0 per the task; the pinned evaluator stops on eos > -1.0 with
countdown=1, so the crossing frame is the LAST trace element and is not
kept; verified empirically: no trace has a crossing before its last index):
first_cross = smallest index i (0-based) with eos[i] >= -1.0, or None.
premature<G: first_cross is not None and first_cross < G, for G in {6, 12}.
Guard replay on traces only: a guard that suppresses crossings at indices
<G changes nothing for traces whose first_cross >= G or is None (original
caps: first_cross is None -- they remain caps). Traces with first_cross < G
have NO later crossing recorded (trace truncated at the first crossing), so
in trace-only replay they become "no recorded crossing >= G" -- this is a
truncation artifact, NOT a prediction that a real guarded run would cap:
in a real run generation would continue past frame G with new states.

Pacing is in pacing.py (needs audio); this script needs no audio.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def clean_strict(seq):
    return [p for p in seq if p not in ("ˈ", "ˌ")]


def clean_loose(seq):
    return [p for p in seq if p not in ("ˈ", "ˌ", "ː")]


def lev(a, b):
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        nd = [i]
        for j, cb in enumerate(b, 1):
            nd.append(min(dp[j] + 1, nd[-1] + 1, dp[j - 1] + (ca != cb)))
        dp = nd
    return dp[-1]


def endrep_strict(hyp, ref):
    h, r = clean_strict(hyp), clean_strict(ref)
    for k in range(10, 2, -1):
        if len(h) >= 2 * k and len(r) >= k and h[-k:] == h[-2 * k:-k] == r[-k:]:
            return k
    return None


def endrep_loose4(hyp, ref):
    h, r = clean_loose(hyp), clean_loose(ref)
    for k in (6, 5, 4):
        if len(h) >= 2 * k and len(r) >= k and lev(h[-k:], h[-2 * k:-k]) <= 1 \
                and lev(h[-k:], r[-k:]) <= 1:
            return k
    return None


def percentile(values, q):
    vals = sorted(values)
    if not vals:
        return None
    if len(vals) == 1:
        return float(vals[0])
    pos = q / 100.0 * (len(vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(vals) - 1)
    return vals[lo] * (1 - (pos - lo)) + vals[hi] * (pos - lo)


def rate(num, den):
    return round(num / den, 4) if den else None


def analyze_set(label, root, recognition_path, traces_path):
    root = Path(root).expanduser()
    manifest = {}
    mp = root / "eval_manifest.jsonl"
    if mp.exists():
        for l in mp.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                manifest[r["filename"]] = r
    rec = json.loads(Path(recognition_path).expanduser().read_text())
    items = rec["items"]
    ref_lens = [len(clean_strict(it["ref"])) for it in items]
    q1 = percentile(ref_lens, 25)
    rows = []
    for it in items:
        h = clean_strict(it.get("hyp") or [])
        r = clean_strict(it.get("ref") or [])
        rows.append({
            "filename": it.get("filename"), "seed": it.get("seed"),
            "language": it.get("language"),
            "cap": bool(it.get("hit_max_frames")),
            "empty": len(h) == 0,
            "short_gen_frames_le6": (it.get("frames") is not None and it["frames"] <= 6),
            "frames": it.get("frames"), "ref_len": len(r), "hyp_len": len(h),
            "len_diff": len(h) - len(r),
            "endrep_strict_k": endrep_strict(it.get("hyp") or [], it.get("ref") or []),
            "endrep_loose4_k": endrep_loose4(it.get("hyp") or [], it.get("ref") or []),
            "duration_manifest_s": (manifest.get(it.get("filename")) or {}).get("duration"),
            "in_shortest_quartile": len(r) <= q1,
        })

    def block(sub):
        n = len(sub)
        return {
            "n": n,
            "n_cap": sum(r["cap"] for r in sub), "cap_rate": rate(sum(r["cap"] for r in sub), n),
            "n_empty": sum(r["empty"] for r in sub),
            "empty_rate": rate(sum(r["empty"] for r in sub), n),
            "n_short_gen_le6": sum(r["short_gen_frames_le6"] for r in sub),
            "n_endrep_strict": sum(r["endrep_strict_k"] is not None for r in sub),
            "endrep_strict_rate": rate(sum(r["endrep_strict_k"] is not None for r in sub), n),
            "n_endrep_loose4": sum(r["endrep_loose4_k"] is not None for r in sub),
            "endrep_loose4_rate": rate(sum(r["endrep_loose4_k"] is not None for r in sub), n),
            "len_diff_median": percentile([r["len_diff"] for r in sub], 50),
        }

    out = {
        "label": label, "root": str(root), "n_items": len(rows),
        "ref_len_q1_threshold": q1,
        "all": block(rows),
        "caps_only": block([r for r in rows if r["cap"]]),
        "noncaps": block([r for r in rows if not r["cap"]]),
        "shortest_quartile": block([r for r in rows if r["in_shortest_quartile"]]),
        "quartile_blocks": {},
        "endrep_strict_examples": [r for r in rows if r["endrep_strict_k"] is not None][:10],
        "endrep_loose4_examples": [r for r in rows if r["endrep_loose4_k"] is not None][:10],
        "recogniser": rec.get("recogniser"),
        "rows": rows,
    }
    for qi, (lo_q, hi_q) in enumerate([(0, 25), (25, 50), (50, 75), (75, 100)], start=1):
        lo = percentile(ref_lens, lo_q)
        hi = percentile(ref_lens, hi_q)
        sub = [r for r in rows if lo < r["ref_len"] <= hi] if qi > 1 else \
              [r for r in rows if r["ref_len"] <= hi]
        out["quartile_blocks"][f"Q{qi}"] = block(sub)

    # ---- #319 simulation on eos_traces.jsonl ----
    traces = [json.loads(l) for l in Path(traces_path).expanduser().read_text().splitlines() if l.strip()]
    sim = {"n_traces": len(traces), "threshold": -1.0,
           "crossing_def": "eos[i] >= -1.0, i 0-based",
           "n_no_crossing_anywhere": 0, "guards": {}}
    firsts = []
    multi_before_last = 0
    for t in traces:
        eos = t["eos"]
        idx = [i for i, v in enumerate(eos) if v >= -1.0]
        fc = idx[0] if idx else None
        firsts.append(fc)
        if fc is None:
            sim["n_no_crossing_anywhere"] += 1
        if idx and idx[0] != len(eos) - 1:
            multi_before_last += 1
    sim["n_first_crossing_not_at_last_index"] = multi_before_last
    for G in (6, 12):
        premature = [i for i, fc in enumerate(firsts) if fc is not None and fc < G]
        # trace-only replay: suppress crossings < G; a later recorded crossing >= G?
        later = 0
        for t, fc in zip(traces, firsts):
            if fc is not None and fc < G:
                if any(v >= -1.0 for v in t["eos"][G:]):
                    later += 1
        sim["guards"][f"min_{G}_frames"] = {
            "premature_first_cross_lt_G": len(premature),
            "premature_rate": rate(len(premature), len(traces)),
            "premature_with_later_recorded_crossing_ge_G": later,
            "original_caps_no_crossing": sim["n_no_crossing_anywhere"],
            "original_caps_remain_caps_under_guard": sim["n_no_crossing_anywhere"],
        }
    sim["first_cross_min"] = min((f for f in firsts if f is not None), default=None)
    sim["first_cross_median"] = percentile([f for f in firsts if f is not None], 50)
    out["sim319"] = sim
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="json list of {label,root,recognition,traces}")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    results = [analyze_set(c["label"], c["root"], c["recognition"], c["traces"]) for c in cfg]
    Path(args.out).write_text(json.dumps(results, indent=1, ensure_ascii=False))
    for r in results:
        s = r["sim319"]
        print(r["label"], "n=", r["n_items"], "cap=", r["all"]["n_cap"],
              "endrep_strict=", r["all"]["n_endrep_strict"],
              "endrep_loose4=", r["all"]["n_endrep_loose4"],
              "premature<6=", s["guards"]["min_6_frames"]["premature_first_cross_lt_G"],
              "premature<12=", s["guards"]["min_12_frames"]["premature_first_cross_lt_G"],
              "nocross=", s["n_no_crossing_anywhere"])


if __name__ == "__main__":
    main()
