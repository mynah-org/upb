#!/usr/bin/env python3
"""E-F pacing: effective-speech ratio gen/ref by item-length stratum (CPU only).

For each recognition item in a generation set, measures the generated wav
({root}/wav/upb_true_cfg2__{filename}__s{seed}.wav) and the reference target
wav (eval_manifest.jsonl `audio`) with stit.speech_bounds.measure_file at the
worker-pinned STIT.

Definitions (exploratory):
  eff_ratio   = gen.effective_speech_s_est / ref.effective_speech_s_est
                (None if either speech_found is False or ref effective == 0)
  total_ratio = gen.total_s / ref.total_s
Strata: quartiles of ref_len (clean_strict phone count, as in ef_detectors.py)
within the set; caps (hit_max_frames) reported separately from non-caps --
a capped generation's total includes up to 240 frames (19.2 s), and its
effective span may include trailing babble, so mixing caps into the median
would conflate pacing with non-termination.
Also reports gen trail_s_est median (wasted-trail proxy on generated audio)
for caps vs non-caps.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

def clean_strict(seq):
    return [p for p in seq if p not in ("ˈ", "ˌ")]


def pct(values, q):
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    if len(vals) == 1:
        return round(float(vals[0]), 4)
    pos = q / 100.0 * (len(vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(vals) - 1)
    return round(float(vals[lo] * (1 - (pos - lo)) + vals[hi] * (pos - lo)), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="json list of {label,root,recognition}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stit-src", default="/home/gabriele/upb-runtime/stit/current/src")
    args = ap.parse_args()
    sys.path.insert(0, args.stit_src)
    from stit.speech_bounds import measure_file

    cfg = json.loads(Path(args.config).read_text())
    ref_cache = {}
    results = []
    for c in cfg:
        root = Path(c["root"]).expanduser()
        manifest = {}
        for l in (root / "eval_manifest.jsonl").read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                manifest[r["filename"]] = r
        rec = json.loads(Path(c["recognition"]).expanduser().read_text())
        items = rec["items"]
        ref_lens = [len(clean_strict(it["ref"])) for it in items]
        bounds = [pct(ref_lens, q) for q in (25, 50, 75)]
        rows = []
        for it in items:
            fn, seed = it["filename"], it["seed"]
            mrow = manifest.get(fn) or {}
            gen_wav = root / "wav" / f"upb_true_cfg2__{fn}__s{seed}.wav"
            rec_row = {"filename": fn, "seed": seed, "language": it.get("language"),
                       "cap": bool(it.get("hit_max_frames")),
                       "ref_len": len(clean_strict(it["ref"])),
                       "gen_wav": str(gen_wav), "status": "ok"}
            try:
                g = measure_file(str(gen_wav))
            except Exception as e:
                rec_row.update({"status": f"ERROR gen {type(e).__name__}: {e}",
                                "eff_ratio": None, "total_ratio": None,
                                "gen_trail_s": None, "gen_effective_s": None,
                                "gen_total_s": None})
                rows.append(rec_row)
                continue
            ref_audio = mrow.get("audio")
            if ref_audio not in ref_cache:
                try:
                    ref_cache[ref_audio] = measure_file(ref_audio)
                except Exception as e:
                    ref_cache[ref_audio] = {"error": f"{type(e).__name__}: {e}"}
            r = ref_cache[ref_audio]
            rec_row.update({
                "gen_total_s": g["total_s"], "gen_trail_s": g["trail_s_est"],
                "gen_lead_s": g["lead_s_est"], "gen_effective_s": g["effective_speech_s_est"],
                "gen_speech_found": g["speech_found"],
                "ref_total_s": r.get("total_s"), "ref_effective_s": r.get("effective_speech_s_est"),
                "ref_trail_s": r.get("trail_s_est"), "ref_speech_found": r.get("speech_found"),
                "eff_ratio": (round(g["effective_speech_s_est"] / r["effective_speech_s_est"], 4)
                              if g["speech_found"] and r.get("speech_found") and r.get("effective_speech_s_est") else None),
                "total_ratio": (round(g["total_s"] / r["total_s"], 4)
                                if r.get("total_s") else None),
            })
            rl = rec_row["ref_len"]
            rec_row["quartile"] = 1 if rl <= bounds[0] else 2 if rl <= bounds[1] else 3 if rl <= bounds[2] else 4
            rows.append(rec_row)

        def block(sub):
            return {
                "n": len(sub),
                "n_ok": sum(1 for r in sub if r["status"] == "ok"),
                "eff_ratio_median": pct([r.get("eff_ratio") for r in sub], 50),
                "eff_ratio_p90": pct([r.get("eff_ratio") for r in sub], 90),
                "total_ratio_median": pct([r.get("total_ratio") for r in sub], 50),
                "gen_trail_median_s": pct([r.get("gen_trail_s") for r in sub], 50),
                "gen_trail_p90_s": pct([r.get("gen_trail_s") for r in sub], 90),
                "gen_lead_median_s": pct([r.get("gen_lead_s") for r in sub], 50),
                "frac_gen_speech_not_found": round(
                    sum(1 for r in sub if r.get("gen_speech_found") is False) / len(sub), 4) if sub else None,
            }

        res = {"label": c["label"], "root": str(root),
               "ref_len_quartile_bounds": bounds,
               "all": block(rows),
               "noncaps": block([r for r in rows if not r["cap"]]),
               "caps": block([r for r in rows if r["cap"]]),
               "by_quartile_noncaps": {},
               "rows": rows}
        for q in (1, 2, 3, 4):
            res["by_quartile_noncaps"][f"Q{q}"] = block(
                [r for r in rows if not r["cap"] and r.get("quartile") == q])
        results.append(res)
        print(c["label"], res["all"], "noncaps:", res["noncaps"])
    Path(args.out).write_text(json.dumps(results, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
