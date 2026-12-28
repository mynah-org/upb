#!/usr/bin/env python3
"""Permanent EOS battery readout over preserve-panel generation dirs.

Per arm (gen_pv dir with results.json, eos_traces.jsonl, wav/, eval_manifest.jsonl):
- evaluator summary passthrough (cap/long/short rates),
- STIT speech_bounds terminal silence (trail_s_est) distribution:
  p50/p90/p95/max + tail rates >0.5/1/2/5/10 s, overall and per language,
- capped items from EOS traces (len(eos) == max_frames proxy 175 = 14 s),
- duration-ratio cells vs panel reference duration (proxy, labelled),
- seed sensitivity: matched filename pairs seeds 11 vs 29 (cap discordance,
  |log duration ratio| spread).
Missing wav/trace rows are counted explicitly, never imputed.
usage: analyze_battery.py OUT.json LABEL=GEN_DIR [LABEL=GEN_DIR ...]
"""
import importlib.util
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

SB_PATH = "/home/gabriele/upb-runtime/stit/current/src/stit/speech_bounds.py"
spec = importlib.util.spec_from_file_location("stit_sb_batt", SB_PATH)
sb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sb)
SB_SHA = Path(SB_PATH).read_bytes()
import hashlib

MAX_FRAMES = 175  # 14 s at 12.5 fps (preserve --max-seconds 14)


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, math.ceil(q * len(xs)) - 1))
    return round(xs[i], 3)


def tail_rates(xs):
    n = len(xs)
    return {f">{t}s": (round(sum(1 for x in xs if x > t) / n, 4) if n else None)
            for t in (0.5, 1, 2, 5, 10)}


def analyze(gen_dir):
    gen_dir = Path(gen_dir)
    res = json.load(open(gen_dir / "results.json"))
    manifest = {}
    man_path = gen_dir / "eval_manifest.jsonl"
    if man_path.exists():
        for line in open(man_path):
            if line.strip():
                r = json.loads(line)
                manifest[r.get("filename")] = r
    traces = {}
    tr_path = gen_dir / "eos_traces.jsonl"
    if tr_path.exists():
        for line in open(tr_path):
            if line.strip():
                t = json.loads(line)
                traces[(t.get("filename"), t.get("seed"))] = t.get("eos") or []
    wav_dir = gen_dir / "wav"
    wavs = sorted(wav_dir.glob("*.wav")) if wav_dir.exists() else []
    rows, missing_wav, no_speech = [], 0, 0
    # wav names look like <condition>__<filename>__s<seed>.wav: recover
    # (filename, seed) by matching the longest manifest/trace filename that
    # is a substring of the stem, plus the trailing __s<seed> suffix.
    import re
    known_fns = sorted({fn for (fn, _s) in traces} | set(manifest), key=len, reverse=True)
    for w in wavs:
        mseed = re.search(r"__s(\d+)$", w.stem)
        seed = int(mseed.group(1)) if mseed else None
        fn = next((k for k in known_fns if k in w.stem), w.stem)
        m = sb.measure_file(str(w))
        if not m.get("speech_found"):
            no_speech += 1
        ref_dur = (manifest.get(fn) or {}).get("duration")
        rows.append({
            "filename": fn, "seed": seed, "language": (manifest.get(fn) or {}).get("language"),
            "wav": w.name, "duration_s": m.get("total_s"),
            "trail_s": m.get("trail_s_est"), "lead_s": m.get("lead_s_est"),
            "speech_found": bool(m.get("speech_found")),
            "speech_span_s": m.get("effective_speech_s_est"),
            "ref_duration_s": ref_dur,
            "dur_ratio": (round(m["total_s"] / ref_dur, 3)
                          if ref_dur and m.get("total_s") else None),
            "trace_frames": len(traces.get((fn, seed), [])),
            "capped_trace": len(traces.get((fn, seed), [])) >= MAX_FRAMES,
        })
    by_lang = defaultdict(list)
    for r in rows:
        if r["trail_s"] is not None:
            by_lang[str(r["language"])].append(r["trail_s"])
    trails = [r["trail_s"] for r in rows if r["trail_s"] is not None]
    # seed sensitivity on matched filenames present at both seeds
    seeds_by_fn = defaultdict(dict)
    for r in rows:
        if r["seed"] is not None:
            seeds_by_fn[r["filename"]][r["seed"]] = r
    both = {f: s for f, s in seeds_by_fn.items() if len(s) >= 2}
    cap_disc = sum(1 for s in both.values()
                   if len({v["capped_trace"] for v in s.values()}) > 1)
    log_spread = []
    for s in both.values():
        ds = [v["duration_s"] for v in s.values() if v["duration_s"]]
        if len(ds) >= 2 and min(ds) > 0:
            log_spread.append(math.log(max(ds) / min(ds)))
    expected = {(fn, sd) for fn in manifest for sd in (11, 29)} if manifest else set()
    return {
        "summary_passthrough": res.get("summary"),
        "contract_weights": (res.get("contract") or {}).get("weights")
        or ((res.get("effective_config") or {}).get("weights")),
        "n_wav": len(wavs), "n_manifest_rows": len(manifest),
        "n_traces": len(traces), "no_speech_wavs": no_speech,
        "missing_expected_pairs": len(expected - set(traces)) if expected else None,
        "trail_s": {"p50": pct(trails, 0.50), "p90": pct(trails, 0.90),
                    "p95": pct(trails, 0.95), "max": max(trails) if trails else None,
                    "tail_rates": tail_rates(trails), "n": len(trails)},
        "trail_by_language": {lg: {"n": len(xs), "p50": pct(xs, 0.5), "p90": pct(xs, 0.9),
                                   "p95": pct(xs, 0.95), "max": max(xs),
                                   "tail": tail_rates(xs)}
                              for lg, xs in sorted(by_lang.items())},
        "capped_trace_items": sum(1 for r in rows if r["capped_trace"]),
        "suspicious_short_ratio_lt_0.6": sum(1 for r in rows
                                             if r["dur_ratio"] is not None and r["dur_ratio"] < 0.6),
        "suspicious_long_ratio_gt_1.6": sum(1 for r in rows
                                            if r["dur_ratio"] is not None and r["dur_ratio"] > 1.6),
        "seed_sensitivity": {"matched_filenames": len(both),
                             "cap_discordant_pairs": cap_disc,
                             "median_log_duration_spread": (round(statistics.median(log_spread), 3)
                                                            if log_spread else None)},
        "rows": rows,
    }


def main():
    out = {"stit_speech_bounds_sha256": hashlib.sha256(SB_SHA).hexdigest(),
           "stit_path": SB_PATH, "arms": {}}
    for arg in sys.argv[2:]:
        label, path = arg.split("=", 1)
        out["arms"][label] = analyze(path)
        print("done", label)
    json.dump(out, open(sys.argv[1], "w"), indent=1, sort_keys=True)
    print("wrote", sys.argv[1])


if __name__ == "__main__":
    main()
