"""P-DOSE readout (CPU, stdlib + stit.paired). Pre-registered: regression/voice_inv/PREREG_PDOSE.md.
Also the V0 paired transition table (co-review correction 1) from a token-level re-score of the V0 audio.

usage: pdose_an.py GEN_RESULTS.json TOKENS.jsonl OUT_PREFIX [--v0 V0_RESULTS.json V0_TOKENS.jsonl V0_PROBES.json]
                  [--acoustic PDOSE_ACOUSTIC.json]
Shape (amendment A1, before generation): FLAT / THRESHOLDED / MONOTONIC-GRADED / IRREGULAR from the paired gains over
the dose ladder (judged and continuous score separately); context dependence = medial vs final and adjacent-vowel class.
Token export = kab_probe_score.py --tokens-out. Pairing is by item (filename) and by the ordinal of the ð-family phone
(ð or ðˤ) in the utterance, which the generator recorded for the target and the neighbour.
Intervals: two-stage cluster bootstrap (speakers, then items within each drawn speaker), 2000 resamples, seed 0.
"""
import collections
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "stit-integration/src"))
from stit.paired import compare  # noqa: E402

# replication hook (PLAN_PDOSE_REPLICATION.md R-ZH): env PDOSE_BASE = plain base symbol (default ð: P-DOSE, unchanged),
# PDOSE_TARGET_POS = the validated target positions of that probe pair, first = medial (default "medial,final")
BASE_SYM = os.environ.get("PDOSE_BASE", "ð")
TPOS = tuple(os.environ.get("PDOSE_TARGET_POS", "medial,final").split(","))
MARKED = os.environ.get("PDOSE_MARKED", BASE_SYM + "ˤ")
SYSTEM = os.environ.get("PDOSE_SYSTEM", "kab")
FAM = (BASE_SYM, MARKED)
PR = f"{MARKED}|{BASE_SYM}"
_OFF_ALL = {"q_hit": ("q|k", "q"), "k_fa": ("q|k", "k"), "zh_hit": ("zˤ|z", "zˤ"), "z_fa": ("zˤ|z", "z"),
            "dh_hit": ("ðˤ|ð", "ðˤ"), "dh_fa": ("ðˤ|ð", "ð")}
OFF = {k: v for k, v in _OFF_ALL.items() if v[0] != PR and not (BASE_SYM == "ð" and k.startswith("dh_"))}
VALID_POS = {"ðˤ|ð": {"medial", "final"}, "q|k": {"medial", "final", "*"}, "zˤ|z": {"medial", "initial"}}
JUDGE = "Kabyle L12 probe score > 0"
if SYSTEM == "ta":  # R-RETRO: Tamil SSL L12 probe cells (PLAN_PDOSE_REPLICATION.md); tokens via pdose_ta_tokens.py (score = logit p)
    OFF = {"tt_hit": ("ʈ|t", "ʈ"), "t_fa": ("ʈ|t", "t"), "rr_hit": ("ɻ|r", "ɻ"), "r_fa": ("ɻ|r", "r"), "ll_hit": ("ɭ|l", "ɭ"), "l_fa": ("ɭ|l", "l")}
    VALID_POS = {"ɖ|d": {"initial", "medial", "final"}, "ʈ|t": {"medial"}, "ɻ|r": {"initial", "medial", "final"}, "ɭ|l": {"final"}}
    JUDGE = "Tamil SSL L12 probe p > .5"
NB = 2000
EPS_BAND = .15


def two_stage(units, fn, n=NB, seed=0):
    """units: {speaker: [item values...]} -> 95 % interval of fn(list of values) (pure, seeded)."""
    rng = random.Random(seed)
    spk = [s for s in units if units[s]]
    if len(spk) < 2:
        return [None, None]
    vals = []
    for _ in range(n):
        rows = []
        for s in (rng.choice(spk) for _ in spk):
            its = units[s]
            rows += [rng.choice(its) for _ in its]
        v = fn(rows)
        if v is not None:
            vals.append(v)
    if not vals:
        return [None, None]
    vals.sort()
    return [round(vals[int(.025 * len(vals))], 4), round(vals[int(.975 * len(vals)) - 1], 4)]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def stat(per_item, spk_of):
    """per_item: {item: value} -> {value, ci95, n_items, n_speakers}."""
    units = collections.defaultdict(list)
    for it, v in per_item.items():
        if v is not None:
            units[spk_of[it]].append(v)
    vals = [v for vs in units.values() for v in vs]
    if not vals:
        return {"value": None, "ci95": [None, None], "n_items": 0, "n_speakers": 0}
    return {"value": round(mean(vals), 4), "ci95": two_stage(units, mean), "n_items": len(vals), "n_speakers": len(units)}


def load_tokens(path):
    files, toks = {}, collections.defaultdict(list)
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        key = (r["model"], r["filename"])
        if r["rec"] == "file":
            files[key] = r
        elif r["rec"] == "token":
            toks[key].append(r)
    for k in toks:
        toks[k].sort(key=lambda t: t["j"])
    return files, toks


def judged(t, pair=PR):
    if t is None or t.get("status") != "ok" or pair not in t.get("scores", {}):
        return None
    return 1 if t["scores"][pair] > 0 else 0


def score(t, pair=PR):
    if t is None or t.get("status") != "ok" or pair not in t.get("scores", {}):
        return None
    return t["scores"][pair]


def main():
    a = sys.argv[1:]
    gen_p, tok_p, pre = Path(a[0]), Path(a[1]), a[2]
    for ext in (".txt", ".json"):
        if Path(pre + ext).exists():
            sys.exit(f"{pre}{ext} exists: refusing to overwrite")
    g = json.load(open(gen_p, encoding="utf-8"))
    files, toks = load_tokens(tok_p)
    items = {i["filename"]: i for i in g["items"]}
    spk_of = {f: i["speaker"] for f, i in items.items()}
    models = sorted({r["model"] for r in g["records"]})
    out = {"schema": "pdose/1", "prereg": g.get("prereg"), "n_items": len(items), "n_speakers": len(set(spk_of.values())),
           "irrelevant_feature": [g.get("irrelevant_feature"), g.get("irrelevant_value")], "not_generated": g.get("not_generated"),
           "skipped_items": len(g.get("skipped_items", [])), "conditions": {}, "contrasts": {}, "readings": [], "mapping": {}}
    title = os.environ.get("PDOSE_TITLE", "P-DOSE single-position pharyngealized dose on the U3-ho encoder, adapted backbone")
    L = [f"# {title} ({len(items)} items, "
         f"{out['n_speakers']} speakers); judged = {JUDGE} on {PR}"]

    # per (model, item): target / neighbour token, ð-family list, off-target tokens, file record
    cell = {}
    mism = collections.Counter()
    for r in g["records"]:
        m, f = r["model"], r["filename"]
        it = items[f]
        fam = [t for t in toks.get((m, f), []) if t["sym"] in FAM]
        fr = files.get((m, f))
        if fr is None:
            mism["file_not_scored"] += 1
            cell[(m, f)] = None
            continue
        if fr.get("status") != "ok":
            mism[f"file_{fr.get('status')}"] += 1
        if fam and len(fam) != it["n_fam"]:
            mism["family_count_mismatch"] += 1
            fam = []
        tg = fam[it["target_ord"]] if fam else None
        nb = fam[it["neighbour_ord"]] if fam else None
        other = {t["j"]: t for t in toks.get((m, f), []) if t["sym"] not in FAM}
        rest = {k: t for k, t in enumerate(fam) if k not in (it["target_ord"], it["neighbour_ord"])}
        cell[(m, f)] = {"tg": tg, "nb": nb, "other": other, "rest": rest, "file": fr, "rec": r}
    out["mapping"] = dict(mism)

    def get(m, f, what):
        c = cell.get((m, f))
        return None if c is None else c[what]

    base = "pd:d0.00:s11"
    conds = [m for m in models]
    # per-condition marginal and paired-vs-d0 statistics
    for m in conds:
        tj = {f: judged(get(m, f, "tg")) for f in items}
        nj = {f: judged(get(m, f, "nb")) for f in items}
        row = {"target_rate": stat(tj, spk_of), "neighbour_rate": stat(nj, spk_of),
               "target_rate_missing_as_not_marked": stat({f: (v if v is not None else (0 if (m, f) in cell else None)) for f, v in tj.items()}, spk_of),
               "target_located": sum(v is not None for v in tj.values()), "generated": sum((m, f) in cell for f in items)}
        if m != base and m.endswith(":s11") or m == "pd:d1.00:s12":
            b = base if m.endswith(":s11") else "pd:d0.00:s12"
            d_t = {f: (judged(get(m, f, "tg")) - judged(get(b, f, "tg"))) if None not in (judged(get(m, f, "tg")), judged(get(b, f, "tg"))) else None for f in items}
            d_n = {f: (judged(get(m, f, "nb")) - judged(get(b, f, "nb"))) if None not in (judged(get(m, f, "nb")), judged(get(b, f, "nb"))) else None for f in items}
            s_t = {f: (score(get(m, f, "tg")) - score(get(b, f, "tg"))) if None not in (score(get(m, f, "tg")), score(get(b, f, "tg"))) else None for f in items}
            s_n = {f: (score(get(m, f, "nb")) - score(get(b, f, "nb"))) if None not in (score(get(m, f, "nb")), score(get(b, f, "nb"))) else None for f in items}
            sel = {f: (d_t[f] - d_n[f]) if None not in (d_t[f], d_n[f]) else None for f in items}
            vn = {f for f, i in items.items() if i["neighbour_pos"] in VALID_POS[PR]}  # validated probe cells
            sel_v = {f: v for f, v in sel.items() if f in vn}
            d_nv = {f: v for f, v in d_n.items() if f in vn}
            tr = collections.Counter()
            for f in items:
                x, y = judged(get(b, f, "tg")), judged(get(m, f, "tg"))
                if None not in (x, y):
                    tr[f"{x}->{y}"] += 1
            sp = [(spk_of[f], judged(get(m, f, "tg")), judged(get(b, f, "tg"))) for f in items]
            row.update({"vs": b, "target_delta": stat(d_t, spk_of), "neighbour_delta": stat(d_n, spk_of),
                        "target_score_delta": stat(s_t, spk_of), "neighbour_score_delta": stat(s_n, spk_of),
                        "selectivity": stat(sel, spk_of), "selectivity_validated_neighbour": stat(sel_v, spk_of),
                        "neighbour_delta_validated": stat(d_nv, spk_of), "target_transitions": dict(tr),
                        "sign_test_speaker_units": {k: v for k, v in compare([(u, -y if y is not None else None, -x if x is not None else None) for u, y, x in sp], kind="binary").items()
                                                    if k in ("units", "units_worse", "units_better", "p_sign", "mean_change")}})
            # off-target: paired tokens by phone index j, same file pair
            offs = {}
            for nm, (pair, sym) in OFF.items():
                per = {}
                for f in items:
                    om, ob = get(m, f, "other"), get(b, f, "other")
                    if om is None or ob is None:
                        continue
                    ds = [judged(om[j], pair) - judged(ob[j], pair) for j in om if j in ob and om[j]["sym"] == sym
                          and om[j]["position"] in VALID_POS[pair] and None not in (judged(om[j], pair), judged(ob[j], pair))]
                    if ds:
                        per[f] = mean(ds)
                offs[nm] = {**stat(per, spk_of), "n_tokens_items": len(per)}
            per = {}
            for f in items:  # the other ð-family tokens of the carrier (neither target nor neighbour), e.g. original ðˤ
                rm, rb = get(m, f, "rest"), get(b, f, "rest")
                if rm is None or rb is None:
                    continue
                ds = [judged(rm[k]) - judged(rb[k]) for k in rm if k in rb and None not in (judged(rm[k]), judged(rb[k]))]
                if ds:
                    per[f] = mean(ds)
            offs["other_dh_family"] = {**stat(per, spk_of), "n_tokens_items": len(per)}
            row["off_target"] = offs
            # duration / EOS / last phone
            dd, df, pc, last = {}, {}, {}, {}
            for f in items:
                cm, cb = cell.get((m, f)), cell.get((b, f))
                if cm is None or cb is None:
                    continue
                dd[f] = cm["rec"]["duration_s"] - cb["rec"]["duration_s"]
                df[f] = cm["rec"]["frames"] - cb["rec"]["frames"]
                tm, tb = cm["file"].get("tail") or {}, cb["file"].get("tail") or {}
                if tm.get("p_complete") is not None and tb.get("p_complete") is not None:
                    pc[f] = tm["p_complete"] - tb["p_complete"]
                if tm.get("k_hat") is not None and tb.get("k_hat") is not None:
                    last[f] = int(tm["k_hat"] == tm["L"]) - int(tb["k_hat"] == tb["L"])
            row["duration_delta_s"] = stat(dd, spk_of)
            row["frames_delta"] = stat(df, spk_of)
            row["tail_p_complete_delta"] = stat(pc, spk_of)
            row["last_phone_reached_delta"] = stat(last, spk_of)
            row["hit_max_frames"] = sum(bool(cell[(m, f)]["rec"]["hit_max_frames"]) for f in items if cell.get((m, f)))
        out["conditions"][m] = row

    C = out["conditions"]
    # dose slope over 0..1 per item (judged and score), items located at all five doses
    ladder = [("pd:d0.00:s11", 0.0), ("pd:d0.25:s11", .25), ("pd:d0.50:s11", .5), ("pd:d0.75:s11", .75), ("pd:d1.00:s11", 1.0)]
    have = [x for x in ladder if x[0] in conds]

    def slope(vals):
        xs, ys = zip(*vals)
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        den = sum((x - mx) ** 2 for x in xs)
        return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else None
    for kind, fn in (("judged", judged), ("score", score)):
        per = {}
        for f in items:
            v = [(d, fn(get(m, f, "tg"))) for m, d in have]
            if len(have) >= 3 and all(y is not None for _, y in v):
                per[f] = slope(v)
        out["contrasts"][f"slope_0_1_{kind}"] = {**stat(per, spk_of), "doses": [d for _, d in have]}

    # response shape from the paired gains g(d) = target change vs d0 (judged; and mean score change)
    def shape(key):
        g = {d: (C.get(m) or {}).get(key) for m, d in ladder}
        if any(g[d] is None for d in (0.25, 0.5, 0.75, 1.0)):
            have_d = [d for d in (0.25, 0.5, 0.75, 1.0) if g[d] is not None]
            if 1.0 not in have_d:
                return {"shape": "NOT MEASURED", "gains": {}}
        gv = {0.0: 0.0, **{d: g[d]["value"] for d in (0.25, 0.5, 0.75, 1.0) if g[d] is not None and g[d]["value"] is not None}}
        G, lo1 = gv.get(1.0), g[1.0]["ci95"][0]
        res = {"gains": {str(d): v for d, v in sorted(gv.items())}, "ci_d1": g[1.0]["ci95"]}
        if G is None or lo1 is None or lo1 <= 0 or G <= 0:
            res["shape"] = "FLAT (no gain shown at dose 1)"
            return res
        ds = sorted(gv)
        if len(ds) < 4:
            res["shape"] = f"GAIN SHOWN, SHAPE UNRESOLVED (only doses {ds} measured)"
            return res
        steps = [(ds[i], ds[i + 1], gv[ds[i + 1]] - gv[ds[i]]) for i in range(len(ds) - 1)]
        big = max(steps, key=lambda x: x[2])
        before = sum(st[2] for st in steps if st[1] <= big[0])
        mid = gv.get(0.5)
        if len(ds) >= 4 and big[2] >= .75 * G and before < .25 * G:
            res["shape"] = f"THRESHOLDED (>= 75 % of the gain between dose {big[0]} and {big[1]})"
        elif mid is not None and all(st[2] >= -.05 * max(1, G) for st in steps) and .25 * G <= mid <= .75 * G:
            res["shape"] = "MONOTONIC GRADED"
        elif all(st[2] >= -.05 * max(1, G) for st in steps):
            # label reworded after the independent audit (2026-12-04): the rule is unchanged, but no plateau is tested,
            # so the old wording "saturating early or late" is not used
            res["shape"] = "MONOTONIC, NOT GRADED (g(.5) outside [.25 G, .75 G]; no plateau tested)"
        else:
            res["shape"] = "IRREGULAR (non-monotonic ladder)"
        if (C.get("pd:d1.25:s11") or {}).get(key):
            res["d1.25_gain_extrapolative"] = C["pd:d1.25:s11"][key]["value"]
        return res
    out["shape"] = {"judged": shape("target_delta"), "score": shape("target_score_delta")}

    # context dependence: medial vs final difference, adjacent-vowel class strata (d1 vs d0)
    def vclass(f):
        fr = files.get((base, f))
        if not fr:
            return None
        ph = fr["phones"]
        fam = [j for j, p in enumerate(ph) if p.replace("ː", "") in FAM]
        if len(fam) != items[f]["n_fam"]:
            return None
        jt = fam[items[f]["target_ord"]]
        for k in (jt + 1, jt - 1):
            if 0 <= k < len(ph):
                b = "".join(c for c in ph[k] if c.isalpha())
                if b and b[0] in "ieɛɪe":
                    return "front"
                if b and b[0] in "uoɔʊ":
                    return "back"
                if b and b[0] in "aəɐɑɨ":
                    return "central_open"
        return "no_adjacent_vowel"
    if "pd:d1.00:s11" in conds:
        d1t = {f: (judged(get("pd:d1.00:s11", f, "tg")) - judged(get(base, f, "tg"))) for f in items
               if None not in (judged(get("pd:d1.00:s11", f, "tg")), judged(get(base, f, "tg")))}
        grp = collections.defaultdict(dict)
        for f, v in d1t.items():
            grp[vclass(f)][f] = v
        out["contrasts"]["context_vowel_class"] = {str(k): stat(v, spk_of) for k, v in grp.items()}
        med = {f: v for f, v in d1t.items() if items[f]["target_pos"] == TPOS[0]}
        fin = {f: v for f, v in d1t.items() if items[f]["target_pos"] == TPOS[1]}
        units = collections.defaultdict(list)
        for f, v in d1t.items():
            units[spk_of[f]].append((items[f]["target_pos"], v))

        def mdiff(rows):
            a_ = [v for p, v in rows if p == TPOS[0]]
            b_ = [v for p, v in rows if p == TPOS[1]]
            return (sum(a_) / len(a_) - sum(b_) / len(b_)) if a_ and b_ else None
        allrows = [x for v in units.values() for x in v]
        out["contrasts"][f"context_{TPOS[0]}_minus_{TPOS[1]}"] = {"value": None if mdiff(allrows) is None else round(mdiff(allrows), 4),
                                                                 "ci95": two_stage(units, mdiff), f"n_{TPOS[0]}": len(med), f"n_{TPOS[1]}": len(fin)}

    def diff_of(m1, m2):  # paired target-delta difference between two conditions (both vs d0)
        per = {}
        for f in items:
            a1, a2, b0 = judged(get(m1, f, "tg")), judged(get(m2, f, "tg")), judged(get(base, f, "tg"))
            if None not in (a1, a2, b0):
                per[f] = (a1 - b0) - (a2 - b0)
        return stat(per, spk_of)
    for ctl in ("sham", "irr", "far", "vowel", "other"):
        m2 = f"pd:{ctl}:s11"
        if m2 in conds and "pd:d1.00:s11" in conds:
            out["contrasts"][f"d1_minus_{ctl}"] = diff_of("pd:d1.00:s11", m2)
    # strata
    for nm, pred in ((f"target_{TPOS[0]}", lambda i: i["target_pos"] == TPOS[0]), (f"target_{TPOS[1]}", lambda i: i["target_pos"] == TPOS[1]),
                     ("neighbour_within_3", lambda i: i["distance_segments"] <= 3), ("neighbour_beyond_3", lambda i: i["distance_segments"] > 3)):
        sub = {f for f, i in items.items() if pred(i)}
        if "pd:d1.00:s11" in conds:
            d_t = {f: (judged(get("pd:d1.00:s11", f, "tg")) - judged(get(base, f, "tg"))) for f in sub
                   if None not in (judged(get("pd:d1.00:s11", f, "tg")), judged(get(base, f, "tg")))}
            sel = {f: d_t[f] - (judged(get("pd:d1.00:s11", f, "nb")) - judged(get(base, f, "nb"))) for f in d_t
                   if None not in (judged(get("pd:d1.00:s11", f, "nb")), judged(get(base, f, "nb")))}
            out["contrasts"][f"stratum_{nm}"] = {"target_delta": stat(d_t, spk_of), "selectivity": stat(sel, spk_of)}
    # literal vs toggled
    lc = [i["literal_check"] for i in items.values()]
    lit = {"items": len(lc), "features_equal": sum(c["features_equal"] for c in lc), "seg_ids_equal": sum(c["seg_ids_equal"] for c in lc),
           "same_length": sum(c["same_length"] for c in lc),
           "encoder_out_max_abs_diff_max": max((c.get("encoder_out_max_abs_diff", 0) for c in lc), default=None)}
    if "pd:literal:s11" in conds and "pd:d1.00:s11" in conds:
        pairs = [(cell[("pd:literal:s11", f)], cell[("pd:d1.00:s11", f)]) for f in items
                 if cell.get(("pd:literal:s11", f)) and cell.get(("pd:d1.00:s11", f))]
        lit["wav_identical"] = sum(x["rec"]["wav_sha1"] == y["rec"]["wav_sha1"] for x, y in pairs)
        lit["pairs"] = len(pairs)
        lit["literal_minus_d1"] = diff_of("pd:literal:s11", "pd:d1.00:s11")
    out["literal"] = lit

    # readings
    R = out["readings"]
    d1 = C.get("pd:d1.00:s11", {})
    lo = lambda s: s and s.get("ci95", [None])[0]
    hi = lambda s: s and s.get("ci95", [None, None])[1]
    within = lambda s: s and s.get("value") is not None and lo(s) is not None and lo(s) >= -EPS_BAND and hi(s) <= EPS_BAND
    td = d1.get("target_delta")
    if not td or td["n_items"] < 20:
        R.append("INCONCLUSIVE: < 20 items with the target located at dose 0 and dose 1")
    else:
        sl = out["contrasts"].get("slope_0_1_judged")
        r1 = td["value"] >= .15 and lo(td) is not None and lo(td) > 0 and sl and lo(sl) is not None and lo(sl) > 0
        R.append(("R1 DOSE-RESPONSE holds" if r1 else "R1 DOSE-RESPONSE not shown") +
                 f": target judged-marked change at dose 1 {td['value']} {td['ci95']}; slope over 0..1 {sl and sl['value']} {sl and sl['ci95']}")
        sel, sh, ir = d1.get("selectivity_validated_neighbour"), out["contrasts"].get("d1_minus_sham"), out["contrasts"].get("d1_minus_irr")
        r2 = all(x and lo(x) is not None and lo(x) > 0 for x in (sel, sh, ir))
        R.append(("R2 LOCAL holds" if r2 else "R2 LOCAL not shown") +
                 f": selectivity (validated-position neighbours) {sel and sel['value']} {sel and sel['ci95']}; d1 - sham {sh and sh['value']} {sh and sh['ci95']}; "
                 f"d1 - irrelevant {ir and ir['value']} {ir and ir['ci95']}")
        bad, inc = [], []
        nd = d1.get("neighbour_delta_validated")
        if nd is None or nd["n_items"] < 20:
            inc.append(f"neighbour (n={nd and nd['n_items']} items)")
        elif not within(nd):
            bad.append(f"neighbour {nd['value']} {nd['ci95']}")
        for nm, s in (d1.get("off_target") or {}).items():
            if s["n_items"] < 20:
                inc.append(f"{nm} (n={s['n_items']} items)")
            elif not within(s):
                bad.append(f"{nm} {s['value']} {s['ci95']}")
        R.append(("R3 CONFINED holds" if not bad else "R3 SPILLOVER / not confined: " + "; ".join(bad)) +
                 (f" (INCONCLUSIVE cells: {', '.join(inc)})" if inc else ""))
        if lit["items"]:
            if lit["features_equal"] == lit["items"] and lit["seg_ids_equal"] < lit["items"]:
                note = "feature packs equal; seg_ids differ (unused by the contextual_factorized arm)"
            else:
                note = f"feature packs equal on {lit['features_equal']}/{lit['items']}"
            R.append(f"R5 LITERAL: {note}; identical waveforms literal vs dose 1: {lit.get('wav_identical')}/{lit.get('pairs')}")
        dur = d1.get("duration_delta_s")
        R.append(f"R6 DURATION/EOS (dose 1 - dose 0): duration {dur and dur['value']} s {dur and dur['ci95']}; "
                 f"hit_max_frames {d1.get('hit_max_frames')} vs {C.get(base, {}).get('hit_max_frames')}; "
                 f"tail p_complete {d1.get('tail_p_complete_delta', {}).get('value')} {d1.get('tail_p_complete_delta', {}).get('ci95')}")
    if td and td["n_items"] >= 20:
        R.append(f"SHAPE (judged): {out['shape']['judged'].get('shape')}; SHAPE (score): {out['shape']['score'].get('shape')}")
        cm = out["contrasts"].get(f"context_{TPOS[0]}_minus_{TPOS[1]}")
        R.append(f"CONTEXT: {TPOS[0]} - {TPOS[1]} gain at dose 1 {cm and cm['value']} {cm and cm['ci95']}; by adjacent vowel: "
                 + "; ".join(f"{k} {v['value']} {v['ci95']} (n={v['n_items']})" for k, v in out["contrasts"].get("context_vowel_class", {}).items()))
    if "--acoustic" in a:
        ac = json.load(open(a[a.index("--acoustic") + 1], encoding="utf-8"))
        out["acoustic"] = ac
        c1 = ac["conditions"].get("pd:d1.00:s11", {})
        sh = ac["conditions"].get("pd:sham:s11", {})
        f = lambda c, k: f"{c.get(k, {}).get('value')} {c.get(k, {}).get('ci95')}"
        R.append("R7 ACOUSTIC (ESTIMATES, d1 - no-edit twin, Hz): target centroid " + f(c1, "target|centroid") + ", target F2 " + f(c1, "target|F2")
                 + ", adjacent vowel F2 " + f(c1, "target_vowel|F2") + ", neighbour centroid " + f(c1, "neighbour|centroid")
                 + ", neighbour vowel F2 " + f(c1, "neighbour_vowel|F2") + "; sham: adjacent vowel F2 " + f(sh, "target_vowel|F2")
                 + ", target F2 " + f(sh, "target|F2") + ", target centroid " + f(sh, "target|centroid")
                 + ". UNCALIBRATED ESTIMATES (no calibrated cell for generated speech; acoustic identity not established); "
                   "lowering = upper 95 % < 0; descriptive only, read only against the sham")
    R.append("scope: probe response only (no listening, no native judgement); one backbone, one encoder")

    # V0 paired transition table
    if "--v0" in a:
        i = a.index("--v0")
        v0r, v0t, v0p = Path(a[i + 1]), Path(a[i + 2]), Path(a[i + 3])
        out["v0_paired"] = v0_paired(v0r, v0t, v0p)

    # text
    L.append(f"mapping issues: {out['mapping'] or 'none'}; not generated: {out['not_generated'] or 'none'}")
    L.append(f"{'condition':<16}{'gen':>5}{'loc':>5}  target rate [CI]            delta vs d0 [CI]          neighbour delta [CI]       selectivity [CI]")
    for m, r in C.items():
        f = lambda s: "-" if not s or s.get("value") is None else f"{s['value']:+.3f} {s['ci95']}"
        L.append(f"{m:<16}{r['generated']:>5}{r['target_located']:>5}  {f(r['target_rate']):<28}{f(r.get('target_delta')):<26}"
                 f"{f(r.get('neighbour_delta')):<27}{f(r.get('selectivity'))}")
    L.append("shape: " + json.dumps(out["shape"], ensure_ascii=False))
    L.append("contrasts: " + json.dumps(out["contrasts"], ensure_ascii=False))
    L.append("literal: " + json.dumps(out["literal"], ensure_ascii=False))
    if "v0_paired" in out:
        L.append("V0 paired (re-scored token level): " + json.dumps(out["v0_paired"].get("summary"), ensure_ascii=False))
    L += ["", "readings:"] + ["  " + x for x in R]
    json.dump(out, open(pre + ".json", "w"), indent=1, ensure_ascii=False)
    open(pre + ".txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print("PDOSE_AN_DONE")


def v0_paired(res_p, tok_p, probes_p):
    """Token-level paired transition table of V0 from the re-score; reproduction check against the original cells."""
    res = json.load(open(res_p, encoding="utf-8"))
    spk_of = {r["filename"]: r["speaker"] for r in res["records"]}
    files, toks = load_tokens(tok_p)
    tok = {}
    for (m, f), ts in toks.items():
        for t in ts:
            if t["sym"] in FAM:
                tok[(m, f, t["j"])] = t
    out = {"summary": {}}
    for cond, sym in (("kab+HOtogon", "ð"), ("kab+HOtogoff", "ðˤ"), ("kab+HOshuf", "ð"), ("kab+HOshuf", "ðˤ")):
        for pos in ("medial", "final"):
            tr, per = collections.Counter(), collections.defaultdict(list)
            for (m, f, j), t in tok.items():
                if m != "kab+HO" or t["sym"] != sym or t["position"] != pos:
                    continue
                u = tok.get((cond, f, j))
                x, y = judged(t), judged(u)
                if x is None or y is None:
                    tr["missing_" + ("base" if x is None else "edited")] += 1
                    continue
                tr[f"{x}->{y}"] += 1
                per[f].append(y - x)
            item = {f: mean(v) for f, v in per.items()}
            out["summary"][f"{cond}|{sym}|{pos}"] = {"transitions": dict(tr), "paired_delta": stat(item, spk_of)}
    # reproduction: re-scored cells vs the original V0 probe cells (same scorer, same audio)
    new_cells = None
    orig = json.load(open(probes_p, encoding="utf-8"))["cells"]
    rescored = Path(str(tok_p).replace("v0_tokens.jsonl", "v0_probes_rescored.json"))
    if rescored.exists():
        new_cells = json.load(open(rescored, encoding="utf-8"))["cells"]
        out["reproduction"] = {"cells_identical": new_cells == orig, "n_cells": len(orig)}
    return out


if __name__ == "__main__":
    main()
