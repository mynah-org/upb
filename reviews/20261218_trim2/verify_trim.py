#!/usr/bin/env python3
"""Verification for staging-trim2 trimmed manifests (Task B-TRIM)."""
import collections
import hashlib
import json
import os
import sys

sys.path.insert(0, "/home/gabriele/upb-runtime/stit/current/src")
import soundfile as sf
from stit.audio import analyze
from stit.speech_bounds import measure_file


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def check(label, src_man, out_man, receipt_p, audio_dir, expect_lang_counts=None):
    src, out = load(src_man), load(out_man)
    rec = json.load(open(receipt_p))
    res = {"label": label, "src_rows": len(src), "out_rows": len(out)}
    assert len(src) == len(out), "row count changed"
    assert collections.Counter(r["language"] for r in src) == \
        collections.Counter(r["language"] for r in out), "language counts changed"
    res["languages"] = dict(sorted(collections.Counter(r["language"] for r in out).items()))
    if expect_lang_counts:
        assert res["languages"] == expect_lang_counts, res["languages"]
    assert rec["manifest_sha256"] == sha(out_man), "receipt manifest sha mismatch"
    assert rec["source_manifest_sha256"] == sha(src_man), "receipt source sha mismatch"
    assert len(rec["per_row"]) == len(src)
    files = {f for f in os.listdir(audio_dir) if f.endswith(".flac")}
    res["audio_files_in_dir"] = len(files)
    trimmed_files = set()
    spot = []
    trail_out_all = []
    for i, (s, o) in enumerate(zip(src, out)):
        pr = rec["per_row"][i]
        assert pr["source_audio"] == s["audio"] and pr["target_audio"] == o["audio"]
        assert os.path.exists(o["audio"]), o["audio"]
        # every field except audio/duration preserved (prompt_audio included)
        for k in set(s) | set(o):
            if k in ("audio", "duration"):
                continue
            assert s.get(k) == o.get(k), (label, i, k)
        if pr["action"] == "trim":
            trimmed_files.add(os.path.basename(o["audio"]))
            assert o["audio"] != s["audio"]
            info = sf.info(o["audio"])
            assert o["duration"] == round(info.frames / info.samplerate, 2), (i, o["duration"], info.frames / info.samplerate)
            assert sha(o["audio"]) == pr["target_sha256"]
            assert sha(s["audio"]) == pr["source_sha256"]
            # re-measure output with stit.audio: residual trail should be ~pad
            a = analyze(o["audio"])
            exact = info.frames / info.samplerate
            if a["speech_end_est"] is not None:
                trail_out_all.append(round(exact - a["speech_end_est"], 3))
            if len(spot) < 3 and i % 97 == 0:
                spot.append({
                    "row": i, "language": o["language"], "filename": o.get("filename"),
                    "src_audio": s["audio"], "src_dur_manifest": s["duration"],
                    "out_audio": o["audio"], "out_dur_manifest": o["duration"],
                    "out_seconds_exact": round(exact, 3),
                    "recheck_stit_audio": a,
                    "recheck_speech_bounds_out": measure_file(o["audio"]),
                })
        else:
            assert o["audio"] == s["audio"] and o["duration"] == s["duration"], (label, i)
            assert pr["target_sha256"] == pr["source_sha256"]
            if pr["trail_s_exact"] is not None:
                assert pr["trail_s_exact"] <= 0.25 + 1e-9, (label, i, pr)
        if pr["action"] == "trim":
            assert pr["trail_s_exact"] > 0.25, (label, i, pr)
            assert abs(pr["cut_s"] - (pr["speech_end_est_s"] + 0.15)) < 1e-9
    assert trimmed_files <= files, "trimmed file missing from audio dir"
    res["trimmed_rows"] = rec["trimmed_rows"]
    res["trimmed_unique_files"] = len(trimmed_files)
    res["verbatim_rows"] = rec["verbatim_rows"] + rec["verbatim_no_speech_rows"]
    res["no_speech_rows"] = rec["verbatim_no_speech_rows"]
    res["duration_before_s"] = rec["duration_seconds_exact_before_sum_per_row"]
    res["duration_after_s"] = rec["duration_seconds_exact_after_sum_per_row"]
    res["trail_stats"] = {k: rec[k] for k in
                          ("trail_s_exact", "trail_s_exact_trimmed_rows", "trail_s_exact_verbatim_rows")}
    if trail_out_all:
        t = sorted(trail_out_all)
        res["output_residual_trail_stit_audio"] = {
            "n": len(t), "min": t[0], "median": t[len(t) // 2],
            "p90": t[int(0.9 * len(t))], "max": t[-1],
            "counter_top": collections.Counter(t).most_common(5)}
    res["spot_checks"] = spot
    res["src_manifest_sha256"] = sha(src_man)
    res["out_manifest_sha256"] = sha(out_man)
    return res


def donor_guard():
    rec = json.load(open("/home/gabriele/upb-runtime/staging-trim2/es_dose/R1.receipt.json"))
    man = "/home/gabriele/upb-runtime/staging-trim2/es_dose/R1.jsonl"
    dev = "/home/gabriele/upb-runtime/exp/s1/es_dose/dev.jsonl"
    bad = []
    if rec.get("manifest_sha256") != sha(man):
        bad.append("manifest_sha256")
    if rec.get("dev_manifest_sha256") != sha(dev):
        bad.append("dev_manifest_sha256")
    if rec.get("language") != "es":
        bad.append("language")
    if str(rec.get("licence_status", "")).upper() not in ("VERIFIED", "RECORDED"):
        bad.append("licence_status")
    for k in ("source", "licence"):
        if not str(rec.get(k) or "").strip():
            bad.append(k)
    return {"bad": bad, "dev_sha256": sha(dev)}


def main():
    H = "/home/gabriele"
    results = []
    results.append(check(
        "replay", f"{H}/upb-runtime/exp/s1/seqrep_replay/replay_mixed.jsonl",
        f"{H}/upb-runtime/staging-trim2/replay_trim.jsonl",
        f"{H}/upb-runtime/staging-trim2/replay_trim.receipt.json",
        f"{H}/upb-runtime/staging-trim2/audio",
        expect_lang_counts={"cs": 340, "de": 724, "en": 327, "hi": 284,
                            "it": 374, "sw": 360, "xh": 70, "yo": 345}))
    results.append(check(
        "es_donor", f"{H}/upb-runtime/exp/s1/es_dose/R1.jsonl",
        f"{H}/upb-runtime/staging-trim2/es_dose/R1.jsonl",
        f"{H}/upb-runtime/staging-trim2/es_dose/R1.receipt.json",
        f"{H}/upb-runtime/staging-trim2/es_dose/audio",
        expect_lang_counts={"es": 241}))
    out = {"checks": results, "donor_guard_simulation": donor_guard(),
           "source_manifest_shas_after_build": {
               "seqrep": sha(f"{H}/upb-runtime/exp/s1/seqrep_replay/replay_mixed.jsonl"),
               "es_R1": sha(f"{H}/upb-runtime/exp/s1/es_dose/R1.jsonl"),
               "es_dev": sha(f"{H}/upb-runtime/exp/s1/es_dose/dev.jsonl")}}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0 if not out["donor_guard_simulation"]["bad"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
