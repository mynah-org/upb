#!/usr/bin/env python3
"""Verification for staging-trim4 trimmed PT donor manifest (trim4 prep).

Adapted from reviews/20261218_trim2/verify_trim.py check() for the single
pt_dose R1 -> staging-trim4/pt_dose/R1 manifest, plus: full expected source
sha, builder sha, original PT receipt fields, donor-guard simulation, and
deterministic 3-row spot checks (first trimmed, middle trimmed, last trimmed)
re-measured with both estimators.
Run on dgx via $STAGE/cpu.sh. Exit 0 iff every assert passes.
"""
import collections
import hashlib
import json
import os
import sys

sys.path.insert(0, "/home/gabriele/upb-runtime/stit/current/src")
import soundfile as sf
from stit.audio import analyze
from stit.speech_bounds import measure_file

H = "/home/gabriele"
SRC_MAN = f"{H}/upb-runtime/exp/s1/pt_dose/R1.jsonl"
EXPECTED_SRC_SHA = "e86516cf55ba8075bd49f6e8557c56651ad32111893e358ae94e4f9825741036"
SRC_RECEIPT = f"{H}/upb-runtime/exp/s1/pt_dose/R1.receipt.json"
DEV_MAN = f"{H}/upb-runtime/exp/s1/pt_dose/dev.jsonl"
OUT_MAN = f"{H}/upb-runtime/staging-trim4/pt_dose/R1.jsonl"
RECEIPT = f"{H}/upb-runtime/staging-trim4/pt_dose/R1.receipt.json"
AUDIO_DIR = f"{H}/upb-runtime/staging-trim4/pt_dose/audio"
BUILDER = f"{H}/upb-runtime/staging-trim4/build_trim_manifests.py"
EXPECTED_LANGS = {"pt": 196}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def donor_guard():
    rec = json.load(open(RECEIPT))
    bad = []
    if rec.get("manifest_sha256") != sha(OUT_MAN):
        bad.append("manifest_sha256")
    if rec.get("dev_manifest_sha256") != sha(DEV_MAN):
        bad.append("dev_manifest_sha256")
    if rec.get("language") != "pt":
        bad.append("language")
    if str(rec.get("licence_status", "")).upper() not in ("VERIFIED", "RECORDED"):
        bad.append("licence_status")
    for k in ("source", "licence"):
        if not str(rec.get(k) or "").strip():
            bad.append(k)
    return {"bad": bad, "dev_sha256": sha(DEV_MAN),
            "manifest_sha256": sha(OUT_MAN), "language": rec.get("language"),
            "licence": rec.get("licence"), "licence_status": rec.get("licence_status")}


def main():
    assert sha(SRC_MAN) == EXPECTED_SRC_SHA, "source sha mismatch"
    src, out = load(SRC_MAN), load(OUT_MAN)
    dev = load(DEV_MAN)
    rec = json.load(open(RECEIPT))
    orig_rec = json.load(open(SRC_RECEIPT))
    res = {"label": "pt_dose_trim", "src_rows": len(src), "out_rows": len(out),
           "dev_rows": len(dev)}
    assert len(src) == len(out) == 196, "row count changed"
    assert collections.Counter(r["language"] for r in src) == \
        collections.Counter(r["language"] for r in out), "language counts changed"
    res["languages"] = dict(sorted(collections.Counter(r["language"] for r in out).items()))
    assert res["languages"] == EXPECTED_LANGS, res["languages"]
    assert collections.Counter(r["language"] for r in dev) == {"pt": 8}
    # original PT receipt (frtrim-form source of truth for licence/source)
    assert orig_rec["manifest_sha256"] == EXPECTED_SRC_SHA, orig_rec
    assert orig_rec["language"] == "pt" and orig_rec["licence"] == "CC0-1.0"
    assert orig_rec["licence_status"] == "RECORDED"
    assert orig_rec["dev_manifest_sha256"] == sha(DEV_MAN)
    res["source_receipt"] = {k: orig_rec.get(k) for k in
                             ("manifest_sha256", "source", "licence",
                              "licence_status", "dev_manifest_sha256", "language")}
    res["source_receipt_sha256"] = sha(SRC_RECEIPT)
    # new receipt
    assert rec["manifest_sha256"] == sha(OUT_MAN), "receipt manifest sha mismatch"
    assert rec["source_manifest_sha256"] == sha(SRC_MAN), "receipt source sha mismatch"
    assert rec["builder_sha256"] == sha(BUILDER), "builder sha mismatch"
    res["builder_sha256"] = rec["builder_sha256"]
    assert rec["language"] == "pt" and rec["licence"] == "CC0-1.0"
    assert rec["licence_status"] == "RECORDED"
    assert rec["dev_manifest"] == DEV_MAN
    assert rec["dev_manifest_sha256"] == sha(DEV_MAN)
    assert len(rec["per_row"]) == len(src)
    files = {f for f in os.listdir(AUDIO_DIR) if f.endswith(".flac")}
    res["audio_files_in_dir"] = len(files)
    trimmed_files = set()
    trimmed_idx = []
    trail_out_all = []
    for i, (s, o) in enumerate(zip(src, out)):
        pr = rec["per_row"][i]
        assert pr["source_audio"] == s["audio"] and pr["target_audio"] == o["audio"]
        assert os.path.exists(o["audio"]), o["audio"]
        for k in set(s) | set(o):
            if k in ("audio", "duration"):
                continue
            assert s.get(k) == o.get(k), (i, k)
        if pr["action"] == "trim":
            trimmed_idx.append(i)
            trimmed_files.add(os.path.basename(o["audio"]))
            assert o["audio"] != s["audio"]
            info = sf.info(o["audio"])
            assert o["duration"] == round(info.frames / info.samplerate, 2), \
                (i, o["duration"], info.frames / info.samplerate)
            assert sha(o["audio"]) == pr["target_sha256"]
            assert sha(s["audio"]) == pr["source_sha256"]
            a = analyze(o["audio"])
            exact = info.frames / info.samplerate
            if a["speech_end_est"] is not None:
                trail_out_all.append(round(exact - a["speech_end_est"], 3))
            assert pr["trail_s_exact"] > 0.25, (i, pr)
            assert abs(pr["cut_s"] - (pr["speech_end_est_s"] + 0.15)) < 1e-9
        else:
            assert o["audio"] == s["audio"] and o["duration"] == s["duration"], (i)
            assert pr["target_sha256"] == pr["source_sha256"]
            if pr["trail_s_exact"] is not None:
                assert pr["trail_s_exact"] <= 0.25 + 1e-9, (i, pr)
    assert trimmed_files <= files, "trimmed file missing from audio dir"
    assert trimmed_files == files, "audio dir has unexpected files"
    res["trimmed_rows"] = rec["trimmed_rows"]
    res["trimmed_unique_files"] = len(trimmed_files)
    res["verbatim_rows"] = rec["verbatim_rows"] + rec["verbatim_no_speech_rows"]
    res["no_speech_rows"] = rec["verbatim_no_speech_rows"]
    res["duration_before_s"] = rec["duration_seconds_exact_before_sum_per_row"]
    res["duration_after_s"] = rec["duration_seconds_exact_after_sum_per_row"]
    res["trail_stats"] = {k: rec[k] for k in
                          ("trail_s_exact", "trail_s_exact_trimmed_rows",
                           "trail_s_exact_verbatim_rows")}
    if trail_out_all:
        t = sorted(trail_out_all)
        res["output_residual_trail_stit_audio"] = {
            "n": len(t), "min": t[0], "median": t[len(t) // 2],
            "p90": t[int(0.9 * len(t))], "max": t[-1],
            "counter_top": collections.Counter(t).most_common(5)}

    picks = []
    if trimmed_idx:
        picks = [trimmed_idx[0], trimmed_idx[len(trimmed_idx) // 2], trimmed_idx[-1]]
    assert len(picks) == 3, picks
    spot = []
    for i in picks:
        s, o, pr = src[i], out[i], rec["per_row"][i]
        info = sf.info(o["audio"])
        exact = info.frames / info.samplerate
        a_out = analyze(o["audio"])
        sb_out = measure_file(o["audio"])
        sb_end = sb_out.get("speech_end_s_est") if isinstance(sb_out, dict) else None
        spot.append({
            "row": i, "language": o["language"], "filename": o.get("filename"),
            "receipt": {"trail_s_exact": pr["trail_s_exact"],
                        "speech_end_est_s": pr["speech_end_est_s"],
                        "cut_s": pr["cut_s"], "action": pr["action"]},
            "src_audio": s["audio"], "src_dur_manifest": s["duration"],
            "src_seconds_exact": pr["source_seconds_exact"],
            "out_audio": o["audio"], "out_dur_manifest": o["duration"],
            "out_seconds_exact": round(exact, 6),
            "residual_trail_stit_audio_s": (
                round(exact - a_out["speech_end_est"], 6)
                if a_out.get("speech_end_est") is not None else None),
            "residual_trail_speech_bounds_s": (
                round(exact - sb_end, 6) if sb_end is not None else None),
            "recheck_stit_audio_out": a_out,
            "recheck_speech_bounds_out": sb_out,
        })
    res["spot_checks"] = spot
    res["spot_rule"] = "first trimmed, middle trimmed, last trimmed row"
    res["src_manifest_sha256"] = sha(SRC_MAN)
    res["out_manifest_sha256"] = sha(OUT_MAN)
    res["receipt_sha256"] = sha(RECEIPT)
    res["dev_manifest_sha256"] = sha(DEV_MAN)
    res["donor_guard_simulation"] = donor_guard()
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0 if not res["donor_guard_simulation"]["bad"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
