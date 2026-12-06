#!/usr/bin/env python3
"""Summarise the saved UPB free-running audio readout.

The report intentionally separates deterministic audio observations from the
partial recogniser readout.  It does not turn energy estimates or an
uncalibrated phone recogniser into a phonetic PASS.
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def load_jsonl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 3) if xs else None


def pct(n, d):
    return round(100.0 * n / d, 1) if d else None


def edit_counts(ref, hyp):
    # Deterministic Levenshtein alignment with substitution preferred over an
    # insertion/deletion tie.  This is a content readout, not a phonetic gate.
    n, m = len(ref), len(hyp)
    dp = [[(0, 0, 0, 0) for _ in range(m + 1)] for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = (i, i, 0, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, j, 0)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                continue
            sub = dp[i - 1][j - 1]
            dele = dp[i - 1][j]
            ins = dp[i][j - 1]
            candidates = [(sub[0] + 1, sub[1], sub[2], sub[3] + 1),
                          (dele[0] + 1, dele[1] + 1, dele[2], dele[3]),
                          (ins[0] + 1, ins[1], ins[2] + 1, ins[3])]
            dp[i][j] = min(candidates, key=lambda x: (x[0], x[1], x[2], x[3]))
    return dp[n][m][1:]


def recognition_cell(path, lang, condition="cpe_true_lang"):
    if not path or not Path(path).exists():
        return {"status": "NOT_SCORED"}
    x = json.loads(Path(path).read_text(encoding="utf-8"))
    valid = bool((x.get("valid_languages") or {}).get(lang, False))
    cell = (x.get("by_condition_language") or {}).get(f"{condition}|{lang}")
    if not cell:
        return {"status": "NOT_SCORED"}
    items = [r for r in x.get("items", []) if r.get("language") == lang and r.get("condition") == condition]
    dels = ins = subs = total = 0
    for r in items:
        d, i, s = edit_counts(r.get("ref") or [], r.get("hyp") or [])
        dels += d; ins += i; subs += s; total += len(r.get("ref") or [])
    return {"status": "CALIBRATED_CONTENT" if valid else "EXPLORATORY_CONTENT",
            "per": cell.get("per"), "utterances": cell.get("utterances"),
            "deletion_rate": round(dels / total, 4) if total else None,
            "insertion_rate": round(ins / total, 4) if total else None,
            "substitution_rate": round(subs / total, 4) if total else None,
            "hit_max_frames_rate": cell.get("hit_max_frames_rate"),
            "recogniser": x.get("recogniser"),
            "real_floor_per": (x.get("real_speech_floor", {}).get(lang) or {}).get("per")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dgx1-generation", required=True, type=Path)
    ap.add_argument("--dgx1-observations", required=True, type=Path)
    ap.add_argument("--dgx2-generation", required=True, type=Path)
    ap.add_argument("--dgx2-observations", required=True, type=Path)
    ap.add_argument("--recognition-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    gen1, obs1 = load_jsonl(args.dgx1_generation), load_jsonl(args.dgx1_observations)
    gen2, obs2 = load_jsonl(args.dgx2_generation), load_jsonl(args.dgx2_observations)
    gens = gen1 + [r for r in gen2 if r["system"] != "real_reference"]
    obs = obs1 + [r for r in obs2 if r["system"] != "real_reference"]
    systems = sorted({r["system"] for r in gens if r["system"] != "real_reference"},
                     key=lambda s: (s[0], 99 if "lr" in s else int(s.rsplit("_", 1)[-1][:-1])))
    langs = sorted({r.get("lang") for r in gens if r.get("lang") and r["system"] != "real_reference"})
    ref = [r for r in gen1 if r["system"] == "real_reference"]
    ref_dur = {l: med([r.get("source_duration_s") for r in ref if r.get("lang") == l]) for l in langs}

    # One row per system/language for the true-language condition.
    measures = defaultdict(dict)
    for o in obs:
        measures[(o["system"], o["item"], o["measure"])] = o
    rows = []
    recognition = {}
    for p in sorted(args.recognition_dir.glob("dgx*_/[12468]K_recognition.json")):
        arm = "C" if p.parent.name.startswith("dgx1") else "B"
        step = p.stem.replace("_recognition", "")
        recognition[(arm, step)] = p
    for system in systems:
        arm = system[0]
        step = system.split("_")[-1] if "orig" in system else ("4K" if system.endswith("cum4K") else "6K")
        condition = "cpe_true_lang"
        for lang in langs:
            rr = [r for r in gens if r["system"] == system and r.get("lang") == lang and r.get("condition") == condition]
            if not rr:
                continue
            def vals(measure):
                return [measures[(system, f"{r['source_filename']}|{condition}#s{r['seed']}", measure)]["value"]
                        for r in rr if (system, f"{r['source_filename']}|{condition}#s{r['seed']}", measure) in measures
                        and measures[(system, f"{r['source_filename']}|{condition}#s{r['seed']}", measure)]["status"] == "MEASURED"]
            def rate(measure):
                v = vals(measure); return pct(sum(bool(x) for x in v), len(v))
            row = {"system": system, "arm": arm, "checkpoint": step, "lang": lang,
                   "n": len(rr), "real_duration_s": ref_dur.get(lang),
                   "duration_s": med(vals("duration_s")), "active_s_est": med(vals("active_s_est")),
                   "duration_ratio": (round(med(vals("duration_s")) / ref_dur[lang], 3)
                                      if med(vals("duration_s")) is not None and ref_dur.get(lang) else None),
                   "cap_rate_pct": rate("cap_hit"), "empty_rate_pct": rate("empty"),
                   "near_silent_rate_pct": rate("near_silent"), "lead_pause_rate_pct": rate("long_lead"),
                   "trail_pause_rate_pct": rate("long_trail"), "internal_pause_rate_pct": rate("internal_pause"),
                   "premature_rate_pct": rate("premature_end"), "overlong_rate_pct": rate("overlong"),
                   "phonetic_contrast": "NOT_MEASURED: no calibrated target-contrast observations in saved panel"}
            if "orig" in system:
                row["recognition"] = recognition_cell(recognition.get((arm, step)), lang)
            else:
                row["recognition"] = {"status": "NOT_SCORED: existing saved readout has no reduced-LR recogniser pass"}
            rows.append(row)

    # Language/checkpoint matrix in a compact machine-readable form.
    (args.out_dir / "per_language.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    headers = ["system", "lang", "n", "gen_s", "real_s", "ratio", "cap%", "empty%", "trail%", "pause%", "early%", "long%", "content/recognition"]
    lines = ["# UPB-native morning checkpoint readout", "",
             "Audio rows are existing free-running WAVs scored by STIT `genaudio@1`/`acoustic@1`. Percentages are energy/timing estimates, not calibrated phonetic judgments. `content/recognition` is the saved XLS-R CTC readout: only cells with a valid real-speech floor are labelled calibrated for content comparison; it is not a phonetic-contrast evaluator.", "",
             "## Per-language true-language panel", "", "| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        rec = r["recognition"]
        content = rec.get("status", "")
        if rec.get("per") is not None:
            content += f" PER={rec['per']:.3f}; del={rec.get('deletion_rate')}; ins={rec.get('insertion_rate')}; sub={rec.get('substitution_rate')}"
        vals = [r["system"], r["lang"], r["n"], r["duration_s"], r["real_duration_s"], r["duration_ratio"],
                r["cap_rate_pct"], r["empty_rate_pct"], r["trail_pause_rate_pct"], r["internal_pause_rate_pct"],
                r["premature_rate_pct"], r["overlong_rate_pct"], content]
        lines.append("| " + " | ".join(str(x) for x in vals) + " |")
    italian_saved = any(r.get("lang") == "it" and r["system"] != "real_reference" for r in gens)
    italian_note = ("- Italian is represented by a separate two-seed 4K prompt-complete probe because the original overnight evaluator had no independent prompt for its single test row; it is not mixed into the other checkpoint trajectories."
                    if italian_saved else
                    "- The saved evaluation panel contains six acoustic training languages (`cs,en,hi,sw,xh,yo`) plus held-out `rw`; the Italian row is present in `eval_manifest.jsonl` but produced no saved free-running record in these runs. It is therefore not silently represented as a result.")
    lines += ["", "## Interpretation limits", "",
              italian_note,
              "- `rw` has no train/dev acoustic rows. Its true-language prompt condition is still target-language prompt conditioning, so it is an exploratory held-out composition probe, not pure language-only zero-shot.",
              "- Missing/repeated content is reported only through the saved recogniser alignment where available. Reduced-LR WAVs were not regenerated or re-recognised; their content status is `NOT_SCORED`.",
              "- No calibrated target-contrast observations were present in the saved free-running records. Phonetic correctness remains `NOT_MEASURED`; no B/C acoustic superiority is promoted.",
              "- EOS is represented by `cap_rate` plus truncation/early-end proxies. The generator did not save an independent calibrated EOS posterior trace.", ""]
    (args.out_dir / "PER_LANGUAGE.md").write_text("\n".join(lines), encoding="utf-8")

    summary = {"systems": systems, "languages": langs, "rows": len(rows),
               "stit_evaluator": "genaudio@1 -> acoustic@1",
               "recognition_evaluator": sorted({str(p) for p in recognition.values()}),
               "reference_rows": len(ref),
               "italian_saved_free_running": any(r.get("lang") == "it" and r["system"] != "real_reference" for r in gens)}
    (args.out_dir / "SUMMARY.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
