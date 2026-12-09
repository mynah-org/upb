"""A10 readout (CPU). Rules: regression/weekend_dgx1/a10/PREREG_A10.md. Reuses u7_readout.py (worker B version, copied)
unchanged: s2() for donor competence, panel() for the strict held-out host panel per seed and pooled over seeds 11+12.
usage: a10_readout.py RUNDIR OUT_PREFIX"""
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent / "u7code_from_B"
sys.path.insert(0, str(CODE))
import u7_readout as R  # noqa: E402

ITEMS_U7 = "/home/gabriele/fable-upb-staging/regression/u7_redundancy/items_u7.json"
SYS = ["base", "a", "b", "c"]


def pooled(rd):
    it = json.load(open(ITEMS_U7, encoding="utf-8"))
    pairs, recs = [], []
    for sd in (11, 12):
        for p in it["pairs"]:
            pairs.append({**p, "edited": f"{p['edited']}@s{sd}", "control": f"{p['control']}@s{sd}"})
        for r in json.load(open(f"{rd}/panel_s{sd}.json", encoding="utf-8"))["records"]:
            recs.append({**r, "text_id": f"{r['text_id']}@s{sd}"})
    ip, sp = f"{rd}/pooled_items.json", f"{rd}/pooled_scores.json"
    json.dump({**it, "pairs": pairs}, open(ip, "w"), ensure_ascii=False)
    json.dump({"records": recs}, open(sp, "w"), ensure_ascii=False)
    return ip, sp


def big(c):
    return bool(c and c["delta_d"] >= .15 and c["ci95"][0] is not None and c["ci95"][0] > 0)


def fa_ok(c):
    return bool(c and c["delta_fa_ci95"][1] is not None and c["delta_fa_ci95"][1] <= .05)


def eq(c):
    return bool(c and c["ci95"][0] is not None and c["ci95"][0] >= -.10 and c["ci95"][1] <= .10)


def main():
    rd, outp = sys.argv[1], sys.argv[2]
    R.s2(f"{CODE}/u7s2_items.json", f"{rd}/s2_tokens.jsonl", f"{rd}/gen_s2/results.json", outp + "_s2")
    s2 = json.load(open(outp + "_s2.json"))["q|k"]["complete_case"]
    held = lambda p: p["x_source"] == "heldout"  # noqa: E731
    res = {"schema": "a10-readout/1", "prereg": "regression/weekend_dgx1/a10/PREREG_A10.md", "donor_s2": s2}
    for sd in (11, 12):
        res[f"host_s{sd}"], _ = R.panel(ITEMS_U7, f"{rd}/panel_s{sd}.json", SYS, ["host"], "q|k", held)
    ip, sp = pooled(rd)
    res["host_pooled"], _ = R.panel(ip, sp, SYS, ["host"], "q|k", held)
    gates = {}
    for a in ("a", "b", "c"):
        try:
            gates[a] = json.load(open(f"{rd}/gate_{a}.json"))["status"]
        except Exception as e:  # noqa: BLE001
            gates[a] = f"NOT_MEASURED ({type(e).__name__})"
    res["preserve_gates"] = gates
    dn = {a: s2["systems"].get(a, {}).get("d") for a in ("a", "b", "c")}
    C = res["host_pooled"].get("contrasts", {})
    ba, bc, ca = C.get("host|b-a"), C.get("host|b-c"), C.get("host|c-a")
    why = []
    competent = {a: (dn[a] is not None and dn[a] >= .30) for a in dn}
    comp_single = [dn[a] for a in ("a", "c") if competent[a]]
    best = max(comp_single) if comp_single else None
    if not all(competent.values()):
        verdict = "INCONCLUSIVE"
        why.append(f"donor floor .30 not met in every deciding arm: {dn}")
    elif gates.get("b") == "FAIL" and gates.get("a") != "FAIL":
        verdict = "FAIL"
        why.append(f"b has a preservation cost: {gates}")
    elif big(ba) and big(bc) and fa_ok(ba) and fa_ok(bc) and (best is None or dn["b"] >= best - .10) and gates.get("b") == "PASS":
        verdict = "PASS"
        why.append("b >> a and b >> c on the strict held-out host panel, FA guard, donor floor, preservation")
    elif eq(ba) and eq(ca):
        verdict = "FAIL"
        why.append("competent comparison: b ~ a and c ~ a (CI inside +-.10)")
    else:
        verdict = "INCONCLUSIVE"
        why.append("mixed evidence or wide interval")
    spk = bool(ca and ca["delta_d"] > 0 and ca["ci95"][0] is not None and ca["ci95"][0] > 0 and eq(bc))
    res.update({"verdict": verdict, "why": why, "donor_d": dn, "speaker_diversity_reading": spk,
                "limits": "European host cells are calibrated for false alarm only: the host endpoint is a probe endpoint; an "
                          "acoustic reuse claim stays INCONCLUSIVE without positive-class validation. The Arabic half uses the "
                          "same 20 speakers as U7 b."})
    json.dump(res, open(outp + ".json", "w"), indent=1, ensure_ascii=False)
    L = [f"# A10 readout - verdict {verdict}", f"donor (U7S2 native, complete case) d: {dn}",
         "donor vs base: " + json.dumps(s2.get("vs_base"), ensure_ascii=False),
         "donor pairwise: " + json.dumps(s2.get("pairwise"), ensure_ascii=False), f"preservation gates: {gates}"]
    for k in ("host_s11", "host_s12", "host_pooled"):
        h = res[k]
        L.append(f"{k}: n_pairs {h.get('n_pairs')} units {h.get('n_units')} "
                 + json.dumps({s: h.get("systems", {}).get(s, {}).get("host") for s in SYS}, ensure_ascii=False))
        for c in ("host|b-a", "host|b-c", "host|c-a", "host|a-base", "host|b-base", "host|c-base"):
            v = h.get("contrasts", {}).get(c)
            if v:
                L.append(f"   {c}: dd {v['delta_d']:+.3f} {v['ci95']} [{v['rel']}] dfa {v['delta_fa']:+.3f} {v['delta_fa_ci95']}")
    L += why + [f"speaker-diversity reading (c>a, b~c): {spk}", res["limits"]]
    open(outp + ".txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print("A10_READOUT_DONE")


if __name__ == "__main__":
    main()
