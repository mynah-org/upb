"""Builds regression/adapt_gate_v2.py from regression/adapt_gate.py (read only). Every replacement must match once."""
from pathlib import Path
S = Path.home() / "fable-upb-staging/regression"
src = (S / "adapt_gate.py").read_text()
assert not (S / "adapt_gate_v2.py").exists(), "adapt_gate_v2.py exists: refusing to overwrite"
HDR = '''"""ADAPTATION GATE v2 (owner GO 2026-12-04; rule + pre-registration regression/adapt_gate_v2_RULE.md, hashed in
regression/gate_v2/V2_FROZEN_sha256.txt BEFORE any v2 run). v1 = regression/adapt_gate.py (sha dd3d752c), untouched.
THE ONLY RULE CHANGE vs v1: completeness `frames_rel_replay` (same replay rows, same paired ratio, same item-cluster
bootstrap, same thresholds: FAIL if |mean| > 0.10 and the interval excludes 0; PASS if the interval lies inside
[-0.10, +0.10]; else INCONCLUSIVE) is computed on the EFFECTIVE SPEECH DURATION of each output (speech end - speech
start, `stit.speech_bounds` estimates from --bounds, internal pauses included) instead of total frames. Pairs need the
base output to have speech found and >= 0.3 s of effective speech; a model output with no speech found counts -1.0.
Without --bounds, or when --detector-validation is not status VALID, the check is NOT_MEASURED (-> completeness
INCONCLUSIVE, never PASS). The v1 total-frames ratio is reported as `frames_rel_replay_total` (REPORTED, not deciding),
and an `efficiency` block reports the serving benefit of less trailing silence (not deciding). Everything else is v1.
Why: total frames mix content with appended trailing silence; base trails silence (v1 long_trail already calls it a
defect); trailing silence is not content. Truncation still lowers effective speech and is caught by last_phone_missing
and empty (unchanged).

v1 docstring follows (its frames line is superseded by the paragraph above).
'''
reps = [
    ('"""Full adaptation gate', HDR + 'Full adaptation gate'),
    ('    ap.add_argument("--stit")\n',
     '    ap.add_argument("--stit")\n    ap.add_argument("--bounds", help="v2: stit.speech_bounds JSONL per output (bounds.py)")\n'
     '    ap.add_argument("--detector-validation", help="v2: validation JSON; the length check decides only if status VALID")\n'),
    ('    pclass = collections.Counter()\n',
     '''    # v2: speech-boundary estimates per output
    BND, det_ok, det_reason = {}, False, "no --detector-validation"
    if a.detector_validation and Path(a.detector_validation).exists():
        dv = json.load(open(a.detector_validation)); det_ok = dv.get("status") == "VALID"; det_reason = f"detector validation {dv.get('status')}"
    if a.bounds and Path(a.bounds).exists():
        for l in open(a.bounds):
            o = json.loads(l); BND[(o["system"], o["item"])] = o
    else:
        limitations.append("v2: no speech-boundary file: frames_rel_replay NOT_MEASURED")
    if not det_ok:
        limitations.append(f"v2: {det_reason}: frames_rel_replay NOT_MEASURED")
    pclass = collections.Counter()
'''),
    ('        tr = obs.get((x["model"], f"{x[\'role\']}/{x[\'filename\']}#s{x[\'seed\']}"), {}).get("trail_s_est")\n',
     '''        bd = BND.get((x["model"], f"{x['role']}/{x['filename']}#s{x['seed']}"))
        if bd is not None:
            m["speech_found"] = float(bool(bd["speech_found"])); m["eff_s"] = float(bd["effective_speech_s_est"] or 0.0)
            m["total_s"] = float(bd["total_s"]); m["trail_s"] = float(bd["trail_s_est"] or 0.0); m["lead_s"] = float(bd["lead_s_est"] or 0.0)
        tr = obs.get((x["model"], f"{x['role']}/{x['filename']}#s{x['seed']}"), {}).get("trail_s_est")
'''),
    ('    def level(model, metric, pred):\n',
     '''    def paired_eff(model, pred):
        """v2 length check: effective speech ratio model / base - 1; base needs speech >= 0.3 s; no model speech = -1."""
        d, dropped = collections.defaultdict(list), 0
        for k, v in M[model].items():
            b = M[REF].get(k)
            if b is None or not pred(k[0], lang_of[(k[0], k[1])]):
                continue
            if "eff_s" not in v or "eff_s" not in b or not b["speech_found"] or b["eff_s"] < 0.3:
                dropped += 1; continue
            d[(k[0], k[1])].append(-1.0 if not v["speech_found"] else v["eff_s"] / b["eff_s"] - 1.0)
        r = boot(d)
        return None if r is None else {**r, "pairs_dropped": dropped}

    def efficiency(model, pred):
        rows = [(v, M[REF][k]) for k, v in M[model].items() if k in M[REF] and "total_s" in v and "total_s" in M[REF][k]
                and pred(k[0], lang_of[(k[0], k[1])])]
        if not rows:
            return {"status": "NOT_MEASURED"}
        n = len(rows); bt = sum(b["total_s"] for _, b in rows) / n; mt = sum(v["total_s"] for v, _ in rows) / n
        btr = sum(b["trail_s"] for _, b in rows) / n; mtr = sum(v["trail_s"] for v, _ in rows) / n
        return {"status": "REPORTED", "n_pairs": n, "base_total_s": round(bt, 3), "model_total_s": round(mt, 3),
                "saved_s_per_utt": round(bt - mt, 3), "saved_frames_per_utt": round((bt - mt) * 12.5, 1),
                "saved_pct": round(100 * (bt - mt) / bt, 1) if bt else None, "base_trail_s": round(btr, 3),
                "model_trail_s": round(mtr, 3), "trail_saved_s_per_utt": round(btr - mtr, 3)}

    def level(model, metric, pred):
'''),
    ('''        fr = paired(model, "frames", replay, ratio=True)
        if fr is None:
            checks["frames_rel_replay"] = {"status": "NOT_MEASURED"}
        else:
            st = "FAIL" if abs(fr["mean"]) > 0.10 and (fr["lo"] > 0 or fr["hi"] < 0) else ("PASS" if -0.10 <= fr["lo"] and fr["hi"] <= 0.10 else "INCONCLUSIVE")
            checks["frames_rel_replay"] = {**fr, "status": st}
''',
     '''        fr = paired_eff(model, replay) if (BND and det_ok) else None
        if fr is None:
            checks["frames_rel_replay"] = {"status": "NOT_MEASURED", "measure": "effective speech (v2)"}
        else:
            st = "FAIL" if abs(fr["mean"]) > 0.10 and (fr["lo"] > 0 or fr["hi"] < 0) else ("PASS" if -0.10 <= fr["lo"] and fr["hi"] <= 0.10 else "INCONCLUSIVE")
            checks["frames_rel_replay"] = {**fr, "status": st, "measure": "effective speech (v2)"}
        ft = paired(model, "frames", replay, ratio=True)
        checks["frames_rel_replay_total"] = {**(ft or {}), "status": "REPORTED", "measure": "total frames (v1 quantity, not deciding)"}
'''),
    ('''        r["2_completeness"] = {"status": combine([v["status"] for k, v in checks.items() if not k.endswith("exploratory")]),''',
     '''        r["efficiency"] = {"all": efficiency(model, allrows), "replay": efficiency(model, replay)}
        r["2_completeness"] = {"status": combine([v["status"] for k, v in checks.items() if not k.endswith("exploratory") and v["status"] != "REPORTED"]),'''),
    ('"schema": "upb-adapt-gate/1"', '"schema": "upb-adapt-gate/2"'),
    ('''        L.append(f"  3 leakage      {r['3_leakage']['status']}   prompt classes {r['3_leakage']['rows_by_prompt_class']}")''',
     '''        for part, e in r["efficiency"].items():
            L.append(f"      efficiency[{part}] (not deciding) " + " ".join(f"{k}={v}" for k, v in e.items()))
        L.append(f"  3 leakage      {r['3_leakage']['status']}   prompt classes {r['3_leakage']['rows_by_prompt_class']}")'''),
    ('L = [f"ADAPT GATE {G}', 'L = [f"ADAPT GATE v2 {G}'),
]
for a, b in reps:
    assert src.count(a) == 1, ("no unique match", a[:80])
    src = src.replace(a, b)
(S / "adapt_gate_v2.py").write_text(src)
print("written")
