import glob, json, sys
from pathlib import Path
sys.path.insert(0, "/home/gabriele/fable-upb-staging/regression/weekend_dgx1/a10/u7code_from_B")
import u7_readout as R
runs = Path("/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/dgx1/runs")
a10 = Path(sorted(glob.glob(str(runs / "A10-eval-2*")))[-1]); n = Path(sorted(glob.glob(str(runs / "A31N-eval-2*")))[-1])
out = Path("/home/gabriele/fable-upb-staging/regression/weekend_dgx1/a31/A31N_donor_merged"); out.mkdir(exist_ok=True)
with open(out / "s2_tokens.jsonl", "w") as f:
    for l in open(a10 / "s2_tokens.jsonl"):
        if json.loads(l)["model"] == "base": f.write(l)
    f.write(open(n / "s2_tokens.jsonl").read())
g1, g2 = json.load(open(a10 / "gen_s2/results.json")), json.load(open(n / "gen_s2/results.json"))
json.dump({**g1, "records": [x for x in g1["records"] if x["model"] == "base"] + g2["records"]}, open(out / "gen_s2.json", "w"))
R.s2("/home/gabriele/fable-upb-staging/regression/weekend_dgx1/a10/u7code_from_B/u7s2_items.json", str(out / "s2_tokens.jsonl"), str(out / "gen_s2.json"), "/home/gabriele/fable-upb-staging/regression/weekend_dgx1/a31/A31N_donor_s2")
s = json.load(open("/home/gabriele/fable-upb-staging/regression/weekend_dgx1/a31/A31N_donor_s2.json"))["q|k"]["complete_case"]
print({k: v["d"] for k, v in s["systems"].items()}, s["vs_base"].get("d"))
