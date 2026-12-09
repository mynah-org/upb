import json, sys, numpy as np, soundfile as sf
from pathlib import Path
rd, b, br = sys.argv[1:]
ref = {(r["model"], r["role"], r["filename"], r["seed"]): f"{b}/dev/{r['file']}" for r in json.load(open(f"{b}/dev/results.json"))["records"]}
rows = []
for r in json.load(open(f"{rd}/tie/results.json"))["records"]:
    p = ref.get((r["model"], r["role"], r["filename"], r["seed"]))
    if p:
        x = sf.read(f"{rd}/tie/{r['file']}", dtype="float32")[0]; y = sf.read(p, dtype="float32")[0]
        rows.append(bool(len(x) == len(y) and np.array_equal(x, y)))
st = "PASS" if len(rows) == 36 and all(rows) else "FAIL"
json.dump({"status": st, "rule": "bitwise identity of 36 control re-renders (12 items x base / ta_orig / kab_orig) vs the B25 dev controls",
           "summary": {"pairs": len(rows), "identical": sum(rows)}}, open(f"{rd}/parity.json", "w"), indent=1)
absf = lambda d, r: {**r, "file": r["file"] if Path(r["file"]).is_absolute() else str(Path(d) / r["file"])}
for sub in ("dev", "stress"):
    j0 = json.load(open(f"{br}/{sub}/results.json"))
    recs = [absf(f"{br}/{sub}", r) for r in j0["records"]]
    have = {r["model"] for r in recs}
    jb = json.load(open(f"{b}/{sub}/results.json"))
    recs += [absf(f"{b}/{sub}", r) for r in jb["records"] if r["model"] == "conflict" and "conflict" not in have]
    jn = json.load(open(f"{rd}/{sub}_cand/results.json"))
    recs += [absf(f"{rd}/{sub}_cand", r) for r in jn["records"]]
    Path(f"{rd}/{sub}").mkdir(exist_ok=True)
    json.dump({**{k: v for k, v in j0.items() if k != "records"}, "status": "COMPLETE", "records": recs}, open(f"{rd}/{sub}/results.json", "w"), ensure_ascii=False, indent=1)
    print(sub, len(recs), sorted({r["model"] for r in recs}))
print("TIE", st, sum(rows), "/", len(rows))
