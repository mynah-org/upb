# CUM3 COPY of regression/cumulative2/cum2_summary.py (untouched): ids / dirs renamed to CUM3 / run/cum_tk3; costs add the per-arm EOS dump stage.
"""CUM3 COPY of regression/cumulative/cum_summary.py (original untouched): arms of run/cum_tk3 (Kabyle stage from the
h-balanced run/kab1c), readouts regression/cumulative3/combined_<arm>*, gates regression/night/adapt_gate_cum3_<arm>.json
(priors ta:ta_orig AND kab:kab_orig = K2 c4000), costs regression/night/acquisition_costs3.json; output
regression/night/cumulative2_summary.{json,txt}. Every verdict keeps the flags leakage_evaluator_uncalibrated and
contrast_original_languages_not_measured; probes are validated on Kabyle / Tamil speech only; no listening.
----- original docstring -----
Milestone C summary (CPU, read-only on inputs): for every cumulative arm that has a combined readout
(regression/cumulative/combined_<arm>*), per language the probe rate judged as the marked member for Mixed23 (base), the
ORIGINAL single-language acquisition checkpoint (ta_orig / kab_orig), the arm and real speech; cumulative forgetting =
original - arm (Tamil); twin confusion; the full-gate verdict per dimension (regression/night/adapt_gate_cum_<arm>.json);
cost (regression/night/acquisition_costs.json rows of the arm's CUM-* runs). Only validated / USABLE probe cells are
printed with numbers. Output: regression/night/cumulative_summary.{json,txt}. usage: cum_summary.py"""
import glob, json, os
from pathlib import Path
S = Path.home() / "fable-upb-staging"; W = S / "regression/cumulative3"; N = S / "regression/night"
TA_M = ["ɻ", "ɖ", "ʈ", "ɭ", "ɳ"]; TA_T = ["r", "d", "t", "l", "n"]
KAB = [("ħ|h", "ħ", "h"), ("ħ|χ", "ħ", "χ"), ("ʕ|ħ", "ʕ", "ħ"), ("q|k", "q", "k"), ("zˤ|z", "zˤ", "z"), ("sˤ|s", "sˤ", "s"), ("ðˤ|ð", "ðˤ", "ð")]
costs = json.load(open(N / "acquisition_costs3.json")) if (N / "acquisition_costs3.json").exists() else {"training": [], "evaluation": []}
out, L = {}, ["MILESTONE C (CUM3, Kabyle = h-balanced K2) - cumulative acquisition Tamil -> Kabyle (probes only, no listening; leakage evaluator uncalibrated; contrasts of the 23 original languages not measured)", ""]
sel = json.load(open(S / "run/cum_tk3/selection.json")) if (S / "run/cum_tk3/selection.json").exists() else {}
L.append(f"Tamil original checkpoint: {sel.get('selected')} ({sel.get('ta_delta')}); unlocked with flags {sel.get('unlocked_with_flags')}")
for arm in ("seqR", "joint", "seqN"):
    dirs = sorted(d for d in glob.glob(str(W / f"combined_{arm}*")) if os.path.isdir(d))
    if not dirs:
        L.append(f"\n== {arm}: no readout yet"); continue
    d = Path(dirs[-1]); r = {"combined_dir": str(d)}
    pt = json.load(open(d / "probes_ta.json")) if (d / "probes_ta.json").exists() else None
    pk = json.load(open(d / "probes_kab.json")) if (d / "probes_kab.json").exists() else None
    g = json.load(open(N / f"adapt_gate_cum3_{arm}.json")) if (N / f"adapt_gate_cum3_{arm}.json").exists() else None
    L.append(f"\n== {arm}  gate {g and g['status']} flags {g and g.get('flags')}  ({d})")
    if g:
        m = g["models"][arm]
        r["gate"] = {k: (m[k]["status"] if isinstance(m.get(k), dict) and "status" in m[k] else None) for k in ("1_content", "2_completeness", "3_leakage", "4_onset")}
        r["gate"].update({"5a": m["5_contrast"]["a_twin_confusion"]["status"], "5b": m["5_contrast"]["b_prior_acquisitions"]["status"], "verdict": m["status"]})
        L.append("   gate dims: " + " ".join(f"{k}={v}" for k, v in r["gate"].items()))
    if pt:
        rows = {}
        for model in ("base", "ta_orig", arm, "real_speech"):
            rows[model] = {s: (pt["cells"].get(f"{model}|{s}|all") or {}).get("rate_above_half") for s in TA_M + TA_T}
        r["tamil"] = rows
        r["tamil_forgetting_marked"] = {s: (round(rows["ta_orig"][s] - rows[arm][s], 3) if rows["ta_orig"][s] is not None and rows[arm][s] is not None else None) for s in TA_M}
        L.append("   Tamil (rate judged retroflex)      " + "  ".join(f"{s:>5}" for s in TA_M + TA_T))
        for model, v in rows.items():
            L.append(f"     {model:<12}                   " + "  ".join(f"{(v[s] if v[s] is not None else float('nan')):5.2f}" for s in TA_M + TA_T))
        L.append("     forgetting ta_orig - arm (marked) " + "  ".join(f"{(r['tamil_forgetting_marked'][s] if r['tamil_forgetting_marked'][s] is not None else float('nan')):+5.2f}" for s in TA_M))
    if pk:
        rows = {}
        for model in ("base", "kab_orig", arm, "real_reference"):
            v = {}
            for pair, mk, pl in KAB:
                for ph in (mk, pl):
                    c = pk["cells"].get(f"{model}|{pair}|{ph}|*|all")
                    v[f"{ph}({pair})"] = c["rate_judged_marked"] if c and c.get("calibration") == "validated" else None
            rows[model] = v
        r["kabyle"] = rows
        keys = list(rows["base"])
        L.append("   Kabyle (rate judged marked; pooled validated cells; None = not validated) ")
        L.append("     " + " ".join(f"{k:>10}" for k in keys))
        for model, v in rows.items():
            L.append(f"     {model:<12} " + " ".join(f"{(v[k] if v[k] is not None else float('nan')):10.2f}" for k in keys))
    r["cost"] = {"training": [t for t in costs["training"] if t["run"].startswith(f"CUM3-{arm}-")],
                 "evaluation": [e for e in costs["evaluation"] if e["run"].startswith(f"CUM3-{arm}-")]}
    for t in r["cost"]["training"]:
        L.append(f"   cost train {t['run']}: steps {t['start_step']}->{t['final_step']} loop {t['train_loop_s']} s wall {t['job_wall_s']} s audio fed {t['audio_fed_h']} h")
    for e in r["cost"]["evaluation"]:
        L.append(f"   cost eval  {e['run']}: wall {e['job_wall_s']} s generation {e['generation_s']} s records {e['records']}")
    out[arm] = r
r_gpu = costs.get("cum3_per_arm", {})
L += ["", "GPU seconds per arm (train + eval job walls): " + json.dumps({k: v.get("gpu_wall_s") for k, v in r_gpu.items()}) + f"  total {costs.get('cum3_gpu_wall_s')}"]
json.dump({"selection": sel, "arms": out, "gpu_per_arm": r_gpu, "limitations": ["leakage_evaluator_uncalibrated", "contrast_original_languages_not_measured", "probes validated on Kabyle / Tamil speech only", "no listening"], "rule": __doc__}, open(N / "cumulative2_summary.json", "w"), ensure_ascii=False, indent=1)
(N / "cumulative2_summary.txt").write_text("\n".join(L) + "\n"); print("\n".join(L))
