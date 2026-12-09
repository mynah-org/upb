"""A31 amendment 2 (EXPLORATORY, registered 2026-12-05 03:05 UTC before any A31R generation): identity / pool arms versus the matched
NEUTRAL arm on the same manifest (A10 b: train_r1, same weekend/donor/u7_b, seed 20261202, same panels / seeds / code), paired on
the same host pairs. The A10 b outputs are merged as system "c", so u7_readout.panel's fixed contrast "c-a" = neutral - identity
(sign flipped here) and "b-c" = pool - neutral, both paired over the same host sentences.
usage: a31_vs_neutral.py A31_EVAL_RUNDIR OUT_PREFIX [NEUTRAL_EVAL_RUNDIR]
Amendment 3: with NEUTRAL_EVAL_RUNDIR (an A31N run, system "d" = train_r1 neutral at the A31R seed) the neutral "c" comes from that
run instead of the A10 b arm (seed-matched comparison); base still from A10-eval."""
import glob
import json
import sys
from pathlib import Path

W = Path.home() / "fable-upb-staging/regression/weekend_dgx1"
CODE = W / "a10/u7code_from_B"
sys.path[:0] = [str(CODE), str(W / "a10")]
import u7_readout as R  # noqa: E402
import a10_readout as A  # noqa: E402

ITEMS_U7 = str(Path.home() / "fable-upb-staging/regression/u7_redundancy/items_u7.json")
RUNS = Path.home() / "upb-remote-evacuation-20261129/worker-runtime/dgx1/runs"


def neg(ci):
    return None if ci is None or ci[0] is None else [round(-ci[1], 3), round(-ci[0], 3)]


def main():
    rd, outp = Path(sys.argv[1]), sys.argv[2]
    nrun = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    a10 = Path(sorted(glob.glob(str(RUNS / "A10-eval-2*")))[-1])
    m = rd / "merged_vs_neutral" if nrun is None else Path(outp + "_merged")  # never write into another run's directory
    m.mkdir(exist_ok=True)
    for sd in (11, 12):
        recs = []
        for x in json.load(open(a10 / f"panel_s{sd}.json"))["records"]:
            s = x["system"].replace("+table", "")
            if s == "base":
                recs.append(x)
            elif s == "b" and nrun is None:
                recs.append({**x, "system": "c+table"})
        if nrun is not None:
            recs += [{**x, "system": "c+table"} for x in json.load(open(nrun / f"panel_s{sd}.json"))["records"] if x["system"].replace("+table", "") == "d"]
        recs += json.load(open(rd / f"panel_s{sd}.json"))["records"]
        json.dump({"records": recs}, open(m / f"panel_s{sd}.json", "w"))
    ip, sp = A.pooled(m)
    host, _ = R.panel(ip, sp, ["base", "a", "b", "c"], ["host"], "q|k", lambda p: p["x_source"] == "heldout")
    C = host.get("contrasts", {})
    ca = C.get("host|c-a")
    res = {"schema": "a31-vs-neutral/1", "exploratory": True, "a10_eval_run": str(a10), "run": str(rd), "neutral_run": str(nrun) if nrun else "A10 b (seed 20261202)",
           "identity_minus_neutral": None if not ca else {"delta_d": -ca["delta_d"], "ci95": neg(ca["ci95"]), "delta_fa": -ca["delta_fa"], "delta_fa_ci95": neg(ca["delta_fa_ci95"])},
           "systems": {s: host.get("systems", {}).get(s, {}).get("host") for s in ("base", "a", "b", "c")},
           "pool_minus_neutral": C.get("host|b-c")}
    sy = res["systems"]
    json.dump(res, open(outp + ".json", "w"), indent=1, ensure_ascii=False)
    L = ["# A31 vs matched neutral (A10 b), EXPLORATORY (amendment 2)", "host pooled systems: " + json.dumps(sy, ensure_ascii=False),
         f"identity - neutral: {res['identity_minus_neutral']}", f"pool - neutral: {res['pool_minus_neutral']}"]
    open(outp + ".txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
