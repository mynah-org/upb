"""H1 Phase-0 pool census (checklist steps 2-4, H1_PREP.md).

For each manifest: full-pool STIT speech_bounds measures (trail/lead
quantiles per language, frac trail >0.25/>0.34, speech_found rate,
seconds sums), estimator cross-check vs stit.audio.analyze on a stride
sample, and removed-tail energy for rows the H1 rule (pad 0.24 s,
min-saving 0.10 s, i.e. trim iff trail > 0.34 s) would trim.

Usage (worker via cpu.sh):
  cpu.sh h1_census.py <manifest> <label> <out.json> [--sample 300]
"""
import hashlib
import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.expanduser("~/upb-runtime/stit/8b9631f/src"))
from stit.speech_bounds import measure_file  # noqa: E402
from stit.audio import analyze as stit_analyze  # noqa: E402

PAD, MIN_SAVING = 0.24, 0.10


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def quantiles(xs):
    if not xs:
        return None
    xs = sorted(xs)
    def q(p):
        i = min(len(xs) - 1, max(0, int(round(p * (len(xs) - 1)))))
        return xs[i]
    return {"n": len(xs), "mean": statistics.mean(xs), "median": q(0.5),
            "p75": q(0.75), "p90": q(0.90), "p99": q(0.99), "max": xs[-1]}


def main(argv):
    manifest_path, label, out_path = argv[1:4]
    sample_n = 300
    if "--sample" in argv:
        sample_n = int(argv[argv.index("--sample") + 1])
    import soundfile as sf
    rows = [json.loads(l) for l in open(manifest_path) if l.strip()]
    cache = {}

    def measure(path):
        if path not in cache:
            info = sf.info(path)
            total = info.frames / info.samplerate
            m = measure_file(path)
            cache[path] = {"total_s": total,
                           "speech_end_s": m.get("speech_end_s_est"),
                           "speech_start_s": m.get("speech_start_s_est"),
                           "speech_found": bool(m.get("speech_found")),
                           "noise_floor_dbfs": m.get("noise_floor_dbfs_p10")}
        return cache[path]

    per_lang = {}
    tails_flagged = 0
    tails_checked = 0
    missing = 0
    recs = []
    for row in rows:
        path = str(row["audio"])
        lang = str(row.get("language", "?"))
        try:
            mm = measure(path)
        except Exception as e:  # noqa: BLE001 - census must not die on one file
            missing += 1
            recs.append({"language": lang, "error": repr(e)})
            continue
        rec = {"language": lang, **mm}
        recs.append(rec)
        per_lang.setdefault(lang, []).append(rec)

    # estimator cross-check on stride sample (unique paths)
    uniq = [r for r in recs if "total_s" in r]
    stride = max(1, len(uniq) // max(1, sample_n))
    deltas, flips = [], 0
    seen_paths = {}
    idx = 0
    for row in rows:
        path = str(row["audio"])
        if path in seen_paths:
            continue
        seen_paths[path] = 1
        idx += 1
        if idx % stride:
            continue
        mm = cache.get(path)
        if not mm or mm["speech_end_s"] is None:
            continue
        try:
            a = stit_analyze(path)
        except Exception:  # noqa: BLE001
            continue
        end_audio = a.get("speech_end_est")
        if end_audio is None:
            continue
        deltas.append(mm["speech_end_s"] - float(end_audio))
        t_sb = (mm["total_s"] - mm["speech_end_s"]) > PAD + MIN_SAVING
        t_sa = (mm["total_s"] - float(end_audio)) > PAD + MIN_SAVING
        flips += int(t_sb != t_sa)

    # removed-tail energy for would-trim rows (unique paths)
    for path, mm in cache.items():
        if mm["speech_end_s"] is None:
            continue
        trail = mm["total_s"] - mm["speech_end_s"]
        if trail <= PAD + MIN_SAVING:
            continue
        cut = mm["speech_end_s"] + PAD
        try:
            data, sr = sf.read(path, dtype="float32", always_2d=True)
        except Exception:  # noqa: BLE001
            continue
        i0, i1 = int(cut * sr), int(mm["total_s"] * sr)
        j0 = int((mm["speech_start_s"] or 0) * sr)
        j1 = int(mm["speech_end_s"] * sr)
        tail = data[i0:i1]
        speech = data[j0:j1]
        if tail.size == 0 or speech.size == 0:
            continue
        tails_checked += 1
        rms_tail = float((tail.astype("float64") ** 2).mean() ** 0.5)
        rms_speech = float((speech.astype("float64") ** 2).mean() ** 0.5)
        if rms_speech > 0 and rms_tail > 0:
            rel_db = 20 * math.log10(rms_tail / rms_speech)
            if rel_db > -20.0:  # tail within 20 dB of speech: above-floor guard
                tails_flagged += 1

    langs = {}
    for lang, rs in per_lang.items():
        trails = [r["total_s"] - r["speech_end_s"] for r in rs
                  if r["speech_end_s"] is not None]
        leads = [r["speech_start_s"] for r in rs
                 if r["speech_start_s"] is not None]
        secs = sum(r["total_s"] for r in rs)
        saved = sum(max(0.0, (r["total_s"] - r["speech_end_s"]) - PAD)
                    for r in rs if r["speech_end_s"] is not None
                    and (r["total_s"] - r["speech_end_s"]) > PAD + MIN_SAVING)
        langs[lang] = {
            "rows": len(rs),
            "seconds": secs,
            "speech_found_frac": (sum(1 for r in rs if r["speech_found"])
                                  / max(1, len(rs))),
            "trail": quantiles(trails),
            "lead": quantiles(leads),
            "frac_trail_gt025": (sum(1 for t in trails if t > 0.25)
                                 / max(1, len(trails))),
            "frac_trail_gt034": (sum(1 for t in trails if t > PAD + MIN_SAVING)
                                 / max(1, len(trails))),
            "saved_s_pad024": saved,
            "saved_frames_pad024": saved * 12.5,
        }
    report = {
        "label": label, "manifest": manifest_path,
        "manifest_sha256": sha256_file(manifest_path),
        "n_rows": len(rows), "n_unique_audio": len(cache),
        "n_missing_or_unreadable": missing,
        "per_language": langs,
        "estimator_crosscheck": {
            "n": len(deltas),
            "median_delta_speechbounds_minus_audio": (
                statistics.median(deltas) if deltas else None),
            "frac_decision_flips_at_pad024": (
                flips / max(1, len(deltas))),
        },
        "tail_energy_guard": {"n_would_trim_checked": tails_checked,
                              "n_tails_within_20db_of_speech_rms": tails_flagged,
                              "frac_flagged": (tails_flagged
                                                / max(1, tails_checked))},
        "stit_pin": "8b9631f", "pad_s": PAD, "min_saving_s": MIN_SAVING,
    }
    with open(out_path, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({"label": label, "n_rows": len(rows),
                      "per_language": {k: {"rows": v["rows"],
                                           "frac_trail_gt034": round(v["frac_trail_gt034"], 3),
                                           "trail_median": v["trail"]["median"] if v["trail"] else None,
                                           "saved_s": round(v["saved_s_pad024"], 1)}
                                       for k, v in langs.items()},
                      "crosscheck": report["estimator_crosscheck"],
                      "tail_guard": report["tail_energy_guard"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
