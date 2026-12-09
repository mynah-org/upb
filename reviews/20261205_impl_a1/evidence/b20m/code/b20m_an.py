"""B20A-mechanism readout v2 (CPU, stdlib). Rule: weekend2_dgx1/b20m/PREREG_B20M.md (frozen before any B20M training).
v2 = LM2 scorer correction, written before any B20M training: a fixed text-only expected-token contract per item (ta_contract.json,
common/ta_contract.py, validated (pair, position) cells only: ɻ|r MEDIAL = primary, ɖ|d MEDIAL = secondary), complete cases
intersected per contrast pair, every contract token scored in the all-expected (MF) denominator (marked missing -> 0, plain
missing -> 1), speaker -> item two-stage resampling (pdose_an.two_stage, 2,000, seed 0) on both denominators.
Token exports: ssl_probe_score.py PROBE_TOKENS_OUT (unchanged) for the B20A-eval-r outputs (table, upb = S1, realign_ta = arm i,
realign_replay = historical B20A control) and the new arms (neut = ii, nor = iii, rep = iv); seeds 11 / 12; judged = p > .5.
usage: b20m_an.py OUT_PREFIX EXPOSURE.json TA_CONTRACT.json TOKENS.jsonl [TOKENS.jsonl ...]"""
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "fable-upb-staging/regression/voice_inv"))
from pdose_an import two_stage  # noqa: E402

pre, expo_p, con_p, tok_ps = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
for ext in (".json", ".txt"):
    assert not Path(pre + ext).exists(), f"{pre}{ext} exists"
NAME = {"b11+realign_ta": "i_ta", "b11+neut": "ii_neut", "b11+nor": "iii_nor", "b11+rep": "iv_rep", "b11+realign_replay": "b20a_ctl",
        "b11+table": "table", "b11+upb": "S1"}
CON = json.load(open(con_p, encoding="utf-8"))
ITEMS = CON["items"]                     # filename -> {ipa, speaker, ok, tokens}
SEEDS = (11, 12)
J, seen_sys = {}, set()
for tp in tok_ps:
    for line in open(tp):
        d = json.loads(line)
        m = NAME.get(d["model"])
        if m is None:
            continue
        seen_sys.add(m)
        J[(m, d["filename"], d["seed"], d["tok"])] = (d["phone"], None if d["p"] is None else int(d["p"] > .5))
SYS = sorted(seen_sys)


def judged(m, f, s, t):
    x = J.get((m, f, s, t["tok"]))
    if x is None:
        return None
    assert x[0] == t["phone"], (m, f, s, t, x)
    return x[1]


def tallies(f, pair, den, syss):
    out = {s: [0, 0, 0, 0] for s in syss}
    for t in ITEMS[f]["tokens"]:
        if t["pair"] != pair or not t["validated"]:
            continue
        for seed in SEEDS:
            v = {s: judged(s, f, seed, t) for s in syss}
            if any(x is None for x in v.values()):
                if den == "CC":
                    continue
                v = {s: (x if x is not None else (0 if t["member"] == "marked" else 1)) for s, x in v.items()}
            for s, x in v.items():
                if t["member"] == "marked":
                    out[s][0] += x; out[s][1] += 1
                else:
                    out[s][2] += x; out[s][3] += 1
    return out


def dv(vs, s, w="d"):
    hs = sum(v[s][0] for v in vs); hn = sum(v[s][1] for v in vs); fs = sum(v[s][2] for v in vs); fn = sum(v[s][3] for v in vs)
    if not hn or not fn:
        return None
    return {"d": hs / hn - fs / fn, "hit": hs / hn, "fa": fs / fn}[w]


def units_for(pair, den, syss):
    un = collections.defaultdict(list)
    for f, it in ITEMS.items():
        if it["ok"]:
            un[it["speaker"]].append(tallies(f, pair, den, syss))
    return un


def analyse(pair, den):
    out = {"systems": {}, "contrasts": {}}
    for s in SYS:
        un = units_for(pair, den, [s]); allv = [v for vs in un.values() for v in vs]
        out["systems"][s] = {w: (None if dv(allv, s, w) is None else round(dv(allv, s, w), 4)) for w in ("d", "hit", "fa")}
        out["systems"][s]["ci95_d"] = two_stage(un, lambda vs, s=s: dv(vs, s))
        out["systems"][s]["n_marked"] = sum(v[s][1] for v in allv)
    for a, b in [("i_ta", "ii_neut"), ("ii_neut", "iv_rep"), ("iii_nor", "iv_rep"), ("i_ta", "iv_rep"), ("i_ta", "iii_nor"), ("ii_neut", "S1"),
                 ("iv_rep", "S1"), ("i_ta", "table"), ("ii_neut", "iii_nor"), ("iv_rep", "b20a_ctl")]:
        if a not in SYS or b not in SYS:
            continue
        un = units_for(pair, den, [a, b]); allv = [v for vs in un.values() for v in vs]
        for w in ("d", "fa"):
            fn = lambda vs, a=a, b=b, w=w: (None if dv(vs, a, w) is None or dv(vs, b, w) is None else dv(vs, a, w) - dv(vs, b, w))
            pv = fn(allv)
            out["contrasts"][f"{a}-{b}:{w}"] = {"value": None if pv is None else round(pv, 4), "ci95": two_stage(un, fn),
                                                 "n_marked_pair": sum(v[a][1] for v in allv)}
    out["n_items"] = sum(1 for it in ITEMS.values() if it["ok"]); out["n_speakers"] = len({it["speaker"] for it in ITEMS.values() if it["ok"]})
    return out


R = {pair: {den: analyse(pair, den) for den in ("CC", "MF")} for pair in ("ɻ|r", "ɖ|d")}
P = "ɻ|r"
both = lambda fn: all(fn(d) for d in ("CC", "MF"))
c = lambda d, n: R[P][d]["contrasts"].get(n, {"value": None, "ci95": [None, None]})
reasons = []
need = {"i_ta", "ii_neut", "iv_rep"}
if not need <= set(SYS):
    verdict = "TECHNICAL_FAILURE"; reasons.append(f"missing systems {need - set(SYS)}")
else:
    pss = both(lambda d: c(d, "i_ta-ii_neut:d")["ci95"][0] is not None and c(d, "i_ta-ii_neut:d")["ci95"][0] > 0 and c(d, "i_ta-ii_neut:d")["value"] >= .10)
    neut_ni = both(lambda d: c(d, "i_ta-ii_neut:d")["ci95"][1] is not None and c(d, "i_ta-ii_neut:d")["ci95"][1] <= .10)
    dom = both(lambda d: c(d, "ii_neut-iv_rep:d")["ci95"][0] is not None and c(d, "ii_neut-iv_rep:d")["ci95"][0] > 0)
    if pss and dom:
        verdict = "BOTH_COMPONENTS"; reasons.append("ɻ labels add >= .10 over ɻ->r labels on the same audio (lower > 0) AND neutralised Tamil rows beat replay")
    elif pss:
        verdict = "PHONETIC_SPECIFIC_SUPPORTED"; reasons.append("ɻ-labelled supervision adds >= .10 over the same audio with ɻ->r labels (lower > 0); domain effect not shown")
    elif neut_ni and dom:
        verdict = "DOMAIN_ADAPTATION_SUPPORTED"; reasons.append("neutralised labels within .10 of full labels (upper (i - ii) <= .10) and above replay")
    else:
        verdict = "INCONCLUSIVE"
        reasons.append("; ".join(f"{d}: i-ii {c(d, 'i_ta-ii_neut:d')}, ii-iv {c(d, 'ii_neut-iv_rep:d')}" for d in ("CC", "MF")))
expo = json.load(open(expo_p))
out = {"schema": "b20m-readout/2", "prereg": "weekend2_dgx1/b20m/PREREG_B20M.md", "verdict": verdict, "reasons": reasons, "results": R,
       "exposure_ledger": {k: {x: v.get(x) for x in ("retained", "consumed_frames", "consumed_frames_ta", "consumed_rr_label_tokens", "consumed_rows_with_rr_audio",
                                                       "retained_rel_diff_vs_ta", "consumed_frames_rel_diff_vs_ta")} for k, v in expo["ledger"].items()},
       "matching_mode": expo.get("matching_mode"), "contract": con_p,
       "limits": "ta3_x panel (107 items); one training seed per arm; probe endpoint; the open-licence Tamil dev panel is a separate readout; no listening."}
json.dump(out, open(pre + ".json", "w"), indent=1, ensure_ascii=False)
L = [f"# B20A mechanism readout (v2) — {verdict}", *reasons, ""]
for pair in R:
    for den in ("CC", "MF"):
        L.append(f"## {pair} {den} (items {R[pair][den]['n_items']}, speakers {R[pair][den]['n_speakers']})")
        for s, x in R[pair][den]["systems"].items():
            L.append(f"  {s:9s} d {x['d']} {x['ci95_d']} hit {x['hit']} fa {x['fa']} n_marked {x['n_marked']}")
        for k, v in R[pair][den]["contrasts"].items():
            L.append(f"  {k:22s} {v['value']} {v['ci95']} n_marked {v['n_marked_pair']}")
L.append("exposure " + json.dumps(out["exposure_ledger"]))
open(pre + ".txt", "w").write("\n".join(L) + "\n")
print("\n".join(L)); print("B20M_AN_DONE")
