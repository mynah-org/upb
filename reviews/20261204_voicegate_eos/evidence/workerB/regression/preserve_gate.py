"""Deterministic preservation gate for a backbone adaptation (rule fixed 2026-12-03 before the corrected-replay result).
usage: preserve_gate.py EVAL_GEN_DIR OUT.json MODEL [MODEL ...]   (first MODEL decides the status; others are reported)
Reads per.json / preservation.json written by the evaluation job; reference = "base" (immutable Mixed23), role eval_replay.
PASS: pooled paired phone-error delta upper 95% bound <= +0.03 AND no recogniser-valid language with delta > +0.10
      AND voice-similarity drop <= 0.02 AND cap-rate increase <= 0.02.
FAIL: pooled delta lower bound > 0 and mean > +0.03, or voice / cap limit broken.
INCONCLUSIVE otherwise. Languages outside the recogniser's valid set are listed as exploratory and never decide."""
import json, sys
from pathlib import Path
g = Path(sys.argv[1]); out = sys.argv[2]; models = sys.argv[3:]
per = json.load(open(g / "per.json")); pres = json.load(open(g / "preservation.json"))
cells = per["by_condition_language"]; valid = per.get("valid_languages", {}); pc = pres["cells"]
langs = sorted({k.split("|")[1] for k in cells if k.startswith("base@eval_replay|")})
rep = {}
for m in models:
    pk = f"per: {m}@eval_replay - base@eval_replay"; pd = per["paired_per_delta"].get(pk)
    if pd is None: rep[m] = {"status": "NOT_MEASURED", "reason": f"no {pk}"}; continue
    bl = {}; vs = []; cp = []
    for l in langs:
        a, b = cells.get(f"{m}@eval_replay|{l}"), cells.get(f"base@eval_replay|{l}")
        if not a or not b: continue
        bl[l] = {"delta": round(a["per"] - b["per"], 4), "base": round(b["per"], 4), "n": a["utterances"], "valid": bool(valid.get(l))}
        x, y = pc.get(f"{m}@eval_replay|{l}"), pc.get(f"base@eval_replay|{l}")
        if x and y: vs.append(x["voice_cos"] - y["voice_cos"]); cp.append(x["cap"] - y["cap"])
    worst = {l: v for l, v in bl.items() if v["valid"] and v["delta"] > 0.10}
    vd = sum(vs) / max(1, len(vs)); cd = sum(cp) / max(1, len(cp)); lo, hi = pd["ci95"]; mean = pd["mean_delta"]
    hard = vd < -0.02 or cd > 0.02
    if hard or (lo > 0 and mean > 0.03): st = "FAIL"
    elif hi <= 0.03 and not worst: st = "PASS"
    else: st = "INCONCLUSIVE"
    rep[m] = {"status": st, "pooled_paired_delta": mean, "ci95": [lo, hi], "n": pd["n"], "voice_cos_delta": round(vd, 4), "cap_delta": round(cd, 4),
              "valid_languages_over_0.10": worst, "by_language": bl,
              "target_deltas": {k: v for k, v in per["paired_per_delta"].items() if f": {m}@" in k and "eval_replay" not in k}}
res = {"schema": "upb-preserve-gate/1", "status": rep[models[0]]["status"], "decides": models[0], "source": str(g), "models": rep,
       "not_covered": ["contrast preservation of earlier acquisitions", "prompt leakage", "onset"], "rule": __doc__}
json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
for m, r in rep.items(): print(m, r["status"], r.get("pooled_paired_delta"), r.get("ci95"), "voice", r.get("voice_cos_delta"), "over.10", list(r.get("valid_languages_over_0.10", {})))
print("GATE", res["status"])
