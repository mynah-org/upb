"""Synthetic smoke of u2_summary.py (CPU, stdlib): fabricated score records for every sub2x2 text x system x condition
with fixed hit / false-alarm probabilities per scenario; checks that each verdict branch is reachable.
usage: u2_synth.py ITEMS_X.json REALCAL.json MANIP.json OUTDIR"""
import json, random, subprocess, sys
from pathlib import Path
items, realcal, manip, outd = sys.argv[1:5]
outd = Path(outd); outd.mkdir(parents=True, exist_ok=True)
it = json.load(open(items, encoding="utf-8"))
pairs = [p for p in it["pairs"] if p.get("sub2x2")]
COND = {"host": "host", "KV": "hosttag_kabvoice", "sH": "scr_hostvoice", "sK": "scr_kabvoice", "fH": "fine_hostvoice", "fK": "fine_kabvoice"}
SYS = ["kab+realign", "base+upb", "kab+table", "kab+realign_replay"]
# scenario -> {(system, kind): (hit, fa)}; unspecified = (.05, .05)
SC = {
    "speaker": {("kab+realign", "host"): (.25, .05), ("kab+realign", "KV"): (.55, .05), ("kab+realign", "sH"): (.25, .05), ("kab+realign", "sK"): (.55, .05)},
    "content": {("kab+realign", "host"): (.25, .05), ("kab+realign", "KV"): (.55, .05), ("kab+realign", "sH"): (.25, .05), ("kab+realign", "sK"): (.25, .05)},
    "noeffect": {("kab+realign", "host"): (.25, .05), ("kab+realign", "KV"): (.27, .05), ("kab+realign", "sH"): (.25, .05), ("kab+realign", "sK"): (.27, .05)},
    "hostprior": {("kab+realign", "host"): (.20, .05), ("kab+realign", "KV"): (.55, .05), ("kab+realign", "sH"): (.50, .05), ("kab+realign", "sK"): (.55, .05)},
}
for name, spec in SC.items():
    rng = random.Random(0)
    recs = []
    for s in SYS:
        for k, cond in COND.items():
            h, f = spec.get((s, k), (.05, .05))
            for p in pairs:
                for tid, prob in ((p["edited"], h), (p["control"], f)):
                    sc = 1.0 if rng.random() < prob else -1.0
                    vc = .5 if k in ("KV", "sK", "fK") else .9
                    recs.append({"system": s, "condition": cond, "text_id": tid, "voice_cos": vc,
                                 "targets": {str(p["phone_index"]): {"status": "ok", "scores": {p["contrast"]: sc}}}})
    # several pairs share a control text: keep the first record per key (the summary keys by system, condition, text)
    f = outd / f"{name}_scores.json"
    json.dump({"records": recs}, open(f, "w"), ensure_ascii=False)
    pre = outd / f"out_{name}"
    r = subprocess.run([sys.executable, str(Path(__file__).parent / "u2_summary.py"), items, realcal, manip, str(pre), str(f)], capture_output=True, text=True)
    print(name, "->", [l.strip() for l in r.stdout.splitlines() if l.startswith("  ") and ("SPEAKER" in l or "CONTENT" in l or "BOTH" in l or "INCONCLUSIVE" in l or "HOST-PRIOR" in l or "FLAG" in l)], r.stderr[-300:])
