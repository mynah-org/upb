#!/usr/bin/env python3
"""The stop logit of every generated frame, read against the measured end of speech (CPU, existing files only).
The pinned evaluator writes one stop logit per frame (`eos_traces.jsonl`) and stops at the first frame whose logit
exceeds its threshold (−1); STIT's audio observations give where speech ended in each generation (duration minus
trailing non-speech). Per system, over the generations of one panel:
  speech        mean stop logit while speech lasts (up to 3 frames before its end)
  after         mean and maximum stop logit in the half second after the end of speech (how fast the head reacts)
  frames_to_stop  frames from the end of speech to the stop (the trailing time, from the generator's own frames)
  sweep         for lower thresholds: at the first frame above the threshold — the share of generations that would
                stop BEFORE the end of speech (more than 2 frames early: a truncation), the mean trailing time of
                the others, and how many would still reach the frame cap. A threshold can only be LOWERED here:
                nothing was generated after the actual stop.
It measures; the reading rules are the pre-registration's. usage:
  eos_trace_summary.py OUT.json MANIFEST.jsonl OBSERVATIONS.jsonl SYSTEM=GEN_DIR [SYSTEM=GEN_DIR ...]
MANIFEST / OBSERVATIONS: as for stit_stop_summary.py (the observations need duration_s and trail_s_est)."""
import json
import os
import sys

FRAME_S = 0.08
THRESHOLDS = (-1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -8.0)
ROUNDING = 0.00051                  # the traces are saved with three decimals
EARLY = 2                           # frames before the measured end of speech that still count as "at the end"


def mean(v):
    return round(sum(v) / len(v), 4) if v else None


def one(trace, end_frame, cap):
    """Per-generation numbers from its trace (list of logits), the frame where speech ended, and the cap flag."""
    n = len(trace)
    e = max(0, min(end_frame, n - 1))
    speech = trace[:max(0, e - 3)]
    after = trace[e:e + 7]                                   # about half a second
    out = {"speech": mean(speech), "after_mean": mean(after), "after_max": round(max(after), 4) if after else None,
           "frames_to_stop": None if cap else (n - 1) - e, "sweep": {}, "ambiguous": {}, "n": n,
           "default_crossing": next((i for i, v in enumerate(trace) if v > -1.0), None)}
    for th in THRESHOLDS:
        stop = next((i for i, v in enumerate(trace) if v > th), None)
        out["sweep"][th] = "cap" if stop is None else "early" if stop < e - EARLY else (stop - e)
        # the evaluator compares full-precision logits and SAVES three decimals: a saved value equal to the threshold
        # may have been above it online. Such a frame before the replayed stop makes the replay of this item ambiguous.
        out["ambiguous"][th] = any(abs(v - th) <= ROUNDING for v in (trace if stop is None else trace[:stop]))
    return out


def summarise(rows):
    res = {"generations": len(rows), "at_cap": sum(r["cap"] for r in rows),
           "speech_logit": mean([r["speech"] for r in rows if r["speech"] is not None]),
           "after_mean_logit": mean([r["after_mean"] for r in rows if r["after_mean"] is not None]),
           "after_max_logit": mean([r["after_max"] for r in rows if r["after_max"] is not None]),
           "trailing_s_by_frames": mean([r["frames_to_stop"] * FRAME_S for r in rows if r["frames_to_stop"] is not None]), "sweep": {}}
    for th in THRESHOLDS:
        v = [r["sweep"][th] for r in rows]
        ok = [x for x in v if isinstance(x, int)]
        res["sweep"][str(th)] = {"would_stop_early": v.count("early"), "still_at_cap": v.count("cap"), "trailing_s_of_the_others": mean([x * FRAME_S for x in ok]),
                                 "ambiguous_by_rounding": sum(bool(r["ambiguous"][th]) for r in rows)}
    # does the saved trace reproduce what the generation did at its own threshold (-1)? Per item, not assumed.
    normal = [r for r in rows if not r["cap"]]
    res["replay_of_the_default"] = {
        "stopped_normally": len(normal),
        "crossing_at_the_last_saved_frame": sum(r["default_crossing"] == r["n"] - 1 for r in normal),
        "crossing_earlier_than_the_last_saved_frame": sum(r["default_crossing"] is not None and r["default_crossing"] < r["n"] - 1 for r in normal),
        "no_crossing_in_the_saved_trace": sum(r["default_crossing"] is None for r in normal),
        "at_cap_but_a_crossing_in_the_trace": sum(r["cap"] and r["default_crossing"] is not None for r in rows)}
    return res


def main(argv):
    if len(argv) < 4:
        print(__doc__, file=sys.stderr); return 2
    out, manifest, observations = argv[0], argv[1], argv[2]
    if os.path.exists(out):
        print(f"{out} exists", file=sys.stderr); return 6
    end = {}
    dur, trail = {}, {}
    for line in open(observations, encoding="utf-8"):
        if line.strip():
            o = json.loads(line)
            if o.get("measure") == "duration_s":
                dur[(o["system"], o["item"])] = o["value"]
            elif o.get("measure") == "trail_s_est":
                trail[(o["system"], o["item"])] = o["value"]
    for k in dur:
        if k in trail:
            end[k] = int(round((dur[k] - trail[k]) / FRAME_S))
    cap = {}
    for line in open(manifest, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            cap[(r["system"], f"{r['item']}#s{r['seed']}")] = bool(r["hit_cap"])
    res = {"schema": "upb-eos-trace-summary/1", "frame_s": FRAME_S, "stop_threshold_of_the_generation": -1.0, "systems": {}}
    for spec in argv[3:]:
        system, d = spec.split("=", 1)
        rows, missing, seen = [], 0, set()
        for line in open(os.path.join(d, "eos_traces.jsonl"), encoding="utf-8"):
            if not line.strip():
                continue
            t = json.loads(line)
            key = (system, f"{t['filename']}#s{t['seed']}")
            if key in seen:
                raise SystemExit(f"{system}: the trace of {key[1]} appears twice (a duplicated join would count it twice)")
            seen.add(key)
            if key not in end or key not in cap:
                missing += 1
                continue
            rows.append({"cap": cap[key], **one(t["eos"], end[key], cap[key])})
        if not rows:
            raise SystemExit(f"{system}: no trace could be matched to an observation (wrong manifest or observations?)")
        untraced = sum(1 for k in cap if k[0] == system and k not in seen)
        res["systems"][system] = {**summarise(rows), "traces_without_an_observation": missing, "manifest_generations_without_a_trace": untraced,
                                  "complete": missing == 0 and untraced == 0}
        s = res["systems"][system]
        print(f"{system:14} n {s['generations']:4} cap {s['at_cap']:3}  logit in speech {s['speech_logit']}  after the end: mean {s['after_mean_logit']} max {s['after_max_logit']}  trailing {s['trailing_s_by_frames']} s | "
              + "  ".join(f"th {th}: early {v['would_stop_early']}, cap {v['still_at_cap']}, trail {v['trailing_s_of_the_others']}" for th, v in s["sweep"].items() if th in ("-2.0", "-4.0", "-6.0")))
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
