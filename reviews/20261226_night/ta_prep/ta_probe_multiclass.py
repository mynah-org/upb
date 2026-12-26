"""Per-family multiclass ridge probe for Tamil retroflex joint identity.

Mirror of reviews/20261225_phonetic/ka_probe_multiclass.py (+ codec tier of
ka_probe_codec.py) for the TA_JOINT_PROBE_PLAN.md design (same directory
as this file). Per manner family -- stop_voiceless, stop_voiced (BLOCKED:
no letter-route source, plan S4-B2), nasal, approximant, lateral -- a
RET-vs-rest ridge head per context cell (intervocalic/initial/final;
geminate and other are never cells; pooled is descriptive only):

  positives   RET tokens of the family (source=ta, prov excluded, see below)
  negatives   TWIN same family (FA_twin), HULLPLAIN alveolar t from hull
              rows (FA_hull; stop_voiceless only -- hull has no n/r/l plain
              nasals/liquids in the ka hull manifest), OTHER = hull p/k
              (stop_voiceless place-identity leg, plan S1 joint criterion c)

Splits (both computed by default):
  sentence    hash(filename) mod 3 (ka precedent) -- PRIMARY; ceiling
              sentence-disjoint PROVISIONAL (FLEURS has no speaker_id).
  speaker-proxy hash(speaker) mod 3 where speaker is the ta_donor_prep
              gender+split tag -- labelled PROXY everywhere in the receipt;
              it is NOT speaker-disjoint evidence (4 tag values).
Train = part 0, threshold/dev = part 1, test = part 2 (both modes).
Threshold: highest dev BA subject to dev FA_twin<=.05 and dev FA_hull<=.10
(ka rule generalised). Layer selection (plan S1): lowest layer of
[h8, h12, h16, h20] whose DEV BA>=.85 at its frozen threshold; selection
uses dev only, never test or generated audio. Primary arm h12 (Tamil
precedent L12); h8/h16/h20 challengers; h12+acoustic registered arm.

Gates (plan S2, binding): real AUC>=.90, BA>=.85, FA_twin<=.05,
FA_hull<=.10; min 20 train+test positives and per-subclass negatives else
SKIPPED-small (never silently passed). Codec tier (--rt-tokens, frozen
real thresholds, test partition of RT tokens): AUC-lo95 (utterance
bootstrap over filenames) >=.80, BA>=.75, FA_twin<=.15; FA_hull reported
and gated <=.15 (owed leg in plan S2). Without --rt-tokens the codec tier
is NOT_RUN. Joint verdict additionally needs the place-identity leg
(FA_other<=.10 when OTHER n>=20); a cell failing only that leg is
MARKING_LEVEL, never joint (NDR-02).

PROVISIONAL twins: r/n twin tokens carry prov=true from colliding letters.
Per plan S1 they are KEPT (the confirmed-letter-only rule would empty the
cells) and the cell receipt carries twin_route=PROVISIONAL with the
verdict capped at MARKING_LEVEL_MAX. All other prov tokens are excluded
from calibration cells. stop_voiced reports BLOCKED_NO_SOURCE when no
voiced-pair tokens exist.

usage: ta_probe_multiclass.py TOKENS OUT.json [--rt-tokens PATH]
       [--split both|sentence|speaker-proxy]
       [--arms h12,h8,h16,h20,h12+ac] [--primary-layer h12]
       [--context all|primary]   (primary = per-family primary contexts)
"""
import argparse
import hashlib
import json
import sys
from collections import Counter

import numpy as np

FAMILIES = ["stop_voiceless", "stop_voiced", "nasal", "approximant", "lateral"]
CELL_CTX = ["intervocalic", "initial", "final"]
# Primary contexts per family (plan S1 precedents); final is always reported.
PRIMARY_CTX = {f: {"intervocalic", "initial"} for f in FAMILIES}
PRIMARY_CTX["lateral"] = {"intervocalic", "initial", "final"}  # final validated
GATES_REAL = {"auc": 0.90, "ba": 0.85, "fa_twin": 0.05, "fa_hull": 0.10}
GATES_RT = {"auc_lo95": 0.80, "ba": 0.75, "fa_twin": 0.15, "fa_hull": 0.15}
MIN_N = 20
ACOUSTIC = ["closure_voicing", "burst_rise_frame", "post60_hf_ratio",
            "burst_hf_ratio", "seg_rms", "span_ms"]
ARM_LAYER = {"h8": 8, "h12": 12, "h16": 16, "h20": 20}


def F(r, arm):
    if arm == "acoustic":
        return np.array([r[k] for k in ACOUSTIC], dtype=np.float64)
    if arm == "h12+ac":
        return np.concatenate([np.array(r["h12"], dtype=np.float64),
                               [r[k] for k in ACOUSTIC]])
    return np.array(r[arm], dtype=np.float64)


def arm_ok(r, arm):
    try:
        F(r, arm)
        return all(k in r for k in ACOUSTIC) if arm in ("acoustic", "h12+ac") else arm in r
    except Exception:
        return False


def ridge_fit(X, y, lam=10.0):
    Xm = X.mean(0); Xc = X - Xm; ym = y.mean()
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ (y - ym))
    return w, Xm, ym


def ridge_pred(m, X):
    w, Xm, ym = m
    return ym + (X - Xm) @ w


def auc_q(pos, neg):
    """Rank AUC with tie averaging (ka_probe_multiclass semantics)."""
    if not len(pos) or not len(neg):
        return None
    s = np.concatenate([pos, neg])
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    ss = s[order]
    r_sorted = ranks[order].copy()
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            r_sorted[i:j + 1] = r_sorted[i:j + 1].mean()
        i = j + 1
    ranks[order] = r_sorted
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def part_of(r, mode):
    key = r["filename"] if mode == "sentence" else str(r.get("speaker", ""))
    return int(hashlib.sha256(key.encode()).hexdigest(), 16) % 3


def keep_for_cell(r, family):
    """PROVISIONAL handling (plan S1): exclude prov except r/n twins."""
    if r.get("source") not in ("ta", "hull"):
        return False
    if r.get("family") != family:
        return False
    if r.get("prov") and not (r.get("cls") == "TWIN" and r.get("tok") in ("n", "r")):
        return False
    return True


def prov_twin(r):
    return bool(r.get("prov")) and r.get("cls") == "TWIN"


def eval_scores(m, thr, arm, pos, negs):
    """Test metrics at a frozen threshold. negs: {subclass: rows}."""
    out = {"n_pos": len(pos)}
    if not pos:
        return out
    sp = ridge_pred(m, np.array([F(r, arm) for r in pos]))
    out["recall"] = float((sp >= thr).mean())
    out["scores_pos"] = sp
    fas, alln = {}, []
    for k, nrs in negs.items():
        if not nrs:
            fas[k] = None
            continue
        sn = ridge_pred(m, np.array([F(r, arm) for r in nrs]))
        alln.append(sn)
        fas[k] = {"fa": float((sn >= thr).mean()), "n": len(nrs),
                  "auc_vs_ret": auc_q(sp, sn), "scores": sn}
    out["fa_by_class"] = fas
    if alln:
        sn_all = np.concatenate(alln)
        out["auc_pooled"] = auc_q(sp, sn_all)
        out["ba_pooled"] = 0.5 * (out["recall"] + float((sn_all < thr).mean()))
    return out


def strip_scores(ev):
    ev.pop("scores_pos", None)
    for v in (ev.get("fa_by_class") or {}).values():
        if v:
            v.pop("scores", None)
    return ev


def utterance_auc_lo95(pos_rows, neg_rows, sp, sn, seed=0, n_boot=200):
    """Lo95 of AUC under utterance (filename) bootstrap, plan S2 codec leg."""
    def by_file(rows, scores):
        d = {}
        for r, s in zip(rows, scores):
            d.setdefault(r["filename"], []).append(s)
        return d
    dp, dn = by_file(pos_rows, sp), by_file(neg_rows, sn)
    if not dp or not dn:
        return None
    fp, fn = sorted(dp), sorted(dn)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        bp = np.concatenate([dp[f] for f in rng.choice(fp, len(fp), replace=True)])
        bn = np.concatenate([dn[f] for f in rng.choice(fn, len(fn), replace=True)])
        bs.append(auc_q(bp, bn))
    return float(np.quantile(bs, 0.025))


def gate_verdict(cell):
    """Real-tier gates + joint leg -> verdict string (pure; unit-tested)."""
    if cell.get("skipped") or cell.get("blocked"):
        return cell.get("skipped") or cell.get("blocked")
    g = cell.get("gates_real") or {}
    if not all(g.get(k) for k in ("auc", "ba", "fa_twin", "fa_hull")):
        return "FAIL_REAL"
    if not g.get("place_identity", True):
        return "MARKING_LEVEL"
    rt = cell.get("codec")
    if rt is None or rt.get("status") == "NOT_RUN":
        return "CALIBRATED_REAL_ONLY"
    if rt.get("status") == "SKIPPED-small":
        return "CALIBRATED_REAL_ONLY"
    rg = rt.get("gates") or {}
    if all(rg.get(k) for k in ("auc_lo95", "ba", "fa_twin", "fa_hull")):
        return "JOINT_CALIBRATED"
    return "MARKING_LEVEL_RT_FAIL"


def ctx_ok(r, ctx):
    return r.get("ctx") in CELL_CTX if ctx == "pooled" else r.get("ctx") == ctx


def cell(family, ctx, arm, mode, rows, rt_rows):
    pool = [r for r in rows if keep_for_cell(r, family) and ctx_ok(r, ctx)]
    pos = [r for r in pool if r.get("cls") == "RET"]
    twin = [r for r in pool if r.get("cls") == "TWIN"]
    hull = [r for r in pool if r.get("cls") == "HULLPLAIN"
            and (r.get("tok") == "t" or r.get("place") == "alveolar")]
    other = [r for r in pool if r.get("cls") == "HULLPLAIN"
             and r.get("tok") in ("p", "k")]
    out = {"family": family, "ctx": ctx, "arm": arm, "split_mode": mode,
           "primary_ctx": ctx in PRIMARY_CTX[family],
           "twin_route": ("PROVISIONAL" if any(prov_twin(r) for r in twin)
                          else "CONFIRMED")}
    if family == "stop_voiced" and not pos and not twin:
        out["blocked"] = "BLOCKED_NO_SOURCE"
        return out
    if not all(arm_ok(r, arm) for r in pos + twin + hull) or not pos:
        out["skipped"] = "small"
        out["n"] = {"pos": len(pos), "twin": len(twin), "hull": len(hull)}
        return out
    def part(rs, p):
        return [r for r in rs if part_of(r, mode) == p]
    subs = {"TWIN": twin, "HULL": hull, "OTHER": other}
    tr_p, te_p = part(pos, 0), part(pos, 2)
    tr_sub = {k: part(v, 0) for k, v in subs.items()}
    te_sub = {k: part(v, 2) for k, v in subs.items()}
    req = ["TWIN"] + (["HULL"] if family == "stop_voiceless" else [])
    small = (len(tr_p) < MIN_N or len(te_p) < MIN_N or len(part(pos, 1)) < MIN_N
             or any(len(tr_sub[k]) < MIN_N or len(te_sub[k]) < MIN_N for k in req))
    out["n"] = {"train_pos": len(tr_p), "dev_pos": len(part(pos, 1)),
                "test_pos": len(te_p),
                **{f"test_{k.lower()}": len(v) for k, v in te_sub.items()}}
    if small:
        out["skipped"] = "small"
        return out
    cap = 2 * len(tr_p)
    tr_n = []
    for k in ("TWIN", "HULL", "OTHER"):
        sub = sorted(tr_sub[k], key=lambda r: hashlib.sha256(r["filename"].encode()).hexdigest())
        tr_n.extend(sub[:cap])
    Xtr = np.array([F(r, arm) for r in tr_p + tr_n])
    ytr = np.array([1.0] * len(tr_p) + [0.0] * len(tr_n))
    m = ridge_fit(Xtr, ytr)
    # Threshold on dev: highest BA s.t. dev FA_twin<=.05, FA_hull<=.10.
    dv_p = part(pos, 1)
    dv_sub = {k: part(v, 1) for k, v in subs.items()}
    s_dvp = ridge_pred(m, np.array([F(r, arm) for r in dv_p]))
    s_dv = {k: (ridge_pred(m, np.array([F(r, arm) for r in v])) if v else np.array([]))
            for k, v in dv_sub.items()}
    dv_all = np.concatenate([s_dvp] + [v for v in s_dv.values() if len(v)])
    best_t, best_ba = None, -1.0
    for t in np.quantile(dv_all, np.linspace(0.02, 0.995, 80)):
        fa_t = float((s_dv["TWIN"] >= t).mean()) if len(s_dv["TWIN"]) else 0.0
        fa_h = float((s_dv["HULL"] >= t).mean()) if len(s_dv["HULL"]) else 0.0
        if fa_t > GATES_REAL["fa_twin"] or fa_h > GATES_REAL["fa_hull"]:
            continue
        rec = float((s_dvp >= t).mean())
        neg_all = np.concatenate([v for v in s_dv.values() if len(v)]) if any(len(v) for v in s_dv.values()) else np.array([])
        ba = 0.5 * (rec + float((neg_all < t).mean()))
        if ba > best_ba:
            best_ba, best_t = ba, float(t)
    if best_t is None:
        best_t, best_ba = float(np.quantile(dv_all, 0.99)), -1.0
    out["thr"], out["dev_ba"] = best_t, best_ba
    ev = eval_scores(m, best_t, arm, te_p, te_sub)
    sp, fas = ev.pop("scores_pos"), ev.get("fa_by_class") or {}
    out["recall_ret"], out["n_pos_te"] = ev.get("recall"), ev.get("n_pos")
    out["fa_by_class"] = {k: ({"fa": v["fa"], "n": v["n"], "auc_vs_ret": v["auc_vs_ret"]}
                              if v else None) for k, v in fas.items()}
    out["auc_pooled"], out["ba_pooled"] = ev.get("auc_pooled"), ev.get("ba_pooled")
    fa_twin = (fas.get("TWIN") or {}).get("fa")
    fa_hull = (fas.get("HULL") or {}).get("fa") if family == "stop_voiceless" else None
    fa_other = (fas.get("OTHER") or {}).get("fa")
    n_other = (fas.get("OTHER") or {}).get("n", 0)
    out["gates_real"] = {
        "auc": bool(out["auc_pooled"] is not None and out["auc_pooled"] >= GATES_REAL["auc"]),
        "ba": bool(out["ba_pooled"] is not None and out["ba_pooled"] >= GATES_REAL["ba"]),
        "fa_twin": bool(fa_twin is not None and fa_twin <= GATES_REAL["fa_twin"]),
        "fa_hull": bool(fa_hull is None or fa_hull <= GATES_REAL["fa_hull"]),
        "place_identity": bool(n_other < MIN_N or (fa_other is not None and fa_other <= 0.10)),
    }
    # Codec tier: frozen real threshold on RT test partition.
    if rt_rows is None:
        out["codec"] = {"status": "NOT_RUN"}
    else:
        rpool = [r for r in rt_rows if keep_for_cell(r, family) and ctx_ok(r, ctx)]
        rpos = [r for r in part([r for r in rpool if r.get("cls") == "RET"], 2)]
        rsub = {k: part([r for r in rpool if (r.get("cls") == "TWIN" if k == "TWIN"
                    else r.get("cls") == "HULLPLAIN" and (r.get("tok") == "t" if k == "HULL" else r.get("tok") in ("p", "k")))], 2)
                for k in ("TWIN", "HULL", "OTHER")}
        if len(rpos) < MIN_N or len(rsub["TWIN"]) < MIN_N or not and_ok(rpos, rsub, arm):
            out["codec"] = {"status": "SKIPPED-small", "n": {"pos": len(rpos), "twin": len(rsub["TWIN"])}}
        else:
            rev = eval_scores(m, best_t, arm, rpos, rsub)
            rsp = rev.pop("scores_pos")
            rfas = rev.get("fa_by_class") or {}
            rall = [r for k in ("TWIN", "HULL", "OTHER") for r in rsub[k]]
            rsn = np.concatenate([v["scores"] for v in rfas.values() if v]) if any(rfas.values()) else np.array([])
            lo = utterance_auc_lo95(rpos, rall, rsp, rsn) if len(rsn) else None
            rfa_t = (rfas.get("TWIN") or {}).get("fa")
            rfa_h = (rfas.get("HULL") or {}).get("fa") if family == "stop_voiceless" else None
            out["codec"] = {
                "status": "RUN", "auc_pooled": rev.get("auc_pooled"),
                "auc_lo95_utterance": lo, "ba_pooled": rev.get("ba_pooled"),
                "recall_ret": rev.get("recall"),
                "fa_by_class": {k: ({"fa": v["fa"], "n": v["n"]} if v else None)
                                for k, v in rfas.items()},
                "gates": {
                    "auc_lo95": bool(lo is not None and lo >= GATES_RT["auc_lo95"]),
                    "ba": bool(rev.get("ba_pooled") is not None and rev["ba_pooled"] >= GATES_RT["ba"]),
                    "fa_twin": bool(rfa_t is not None and rfa_t <= GATES_RT["fa_twin"]),
                    "fa_hull": bool(rfa_h is None or rfa_h <= GATES_RT["fa_hull"]),
                }}
            strip_scores(rev)
    out["verdict"] = gate_verdict(out)
    if out["twin_route"] == "PROVISIONAL" and out["verdict"] == "JOINT_CALIBRATED":
        out["verdict"] = "MARKING_LEVEL_MAX"
    return out


def and_ok(pos, subs, arm):
    return bool(pos) and all(arm_ok(r, arm) for r in pos + subs["TWIN"] + subs["HULL"])


def load(p):
    with open(p, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("tokens")
    ap.add_argument("out")
    ap.add_argument("--rt-tokens", default=None,
                    help="codec round-trip token JSONL (frozen thresholds)")
    ap.add_argument("--split", choices=["both", "sentence", "speaker-proxy"],
                    default="both")
    ap.add_argument("--arms", default="h12,h8,h16,h20,h12+ac")
    ap.add_argument("--primary-layer", default="h12")
    ap.add_argument("--contexts", choices=["all", "primary"], default="all",
                    help="all = every cell context plus pooled descriptive")
    args = ap.parse_args()
    rows = load(args.tokens)
    rt_rows = load(args.rt_tokens) if args.rt_tokens else None
    modes = {"both": ["sentence", "speaker-proxy"],
             "sentence": ["sentence"], "speaker-proxy": ["speaker-proxy"]}[args.split]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    ctxs = CELL_CTX + ["pooled"]
    if args.contexts == "primary":
        ctxs = [c for c in CELL_CTX]  # per-family primacy flagged per cell
    results = {}
    for mode in modes:
        results[mode] = {}
        for arm in arms:
            results[mode][arm] = {}
            for fam in FAMILIES:
                results[mode][arm][fam] = {}
                for ctx in ctxs:
                    if args.contexts == "primary" and ctx != "pooled" \
                            and ctx not in PRIMARY_CTX[fam]:
                        continue
                    c = cell(fam, ctx, arm, mode, rows, rt_rows)
                    if ctx == "pooled":
                        c["descriptive_only"] = True
                    results[mode][arm][fam][ctx] = c
                    print(mode, arm, fam, ctx, c.get("verdict", c.get("skipped") or c.get("blocked")),
                          "auc", c.get("auc_pooled"), "ba", c.get("ba_pooled"),
                          flush=True)
    # Lowest-passing-layer selection on DEV BA only (plan S1), per family/ctx.
    selected = {}
    layer_arms = sorted([a for a in arms if a in ARM_LAYER], key=lambda a: ARM_LAYER[a])
    for mode in modes:
        selected[mode] = {}
        for fam in FAMILIES:
            selected[mode][fam] = {}
            for ctx in CELL_CTX:
                pick = None
                for a in layer_arms:
                    c = results[mode].get(a, {}).get(fam, {}).get(ctx) or {}
                    if c.get("dev_ba") is not None and c["dev_ba"] >= GATES_REAL["ba"] \
                            and not c.get("skipped") and not c.get("blocked"):
                        pick = a
                        break
                selected[mode][fam][ctx] = pick
    receipt = {
        "script": "ta_probe_multiclass.py",
        "tokens": args.tokens, "n_tokens": len(rows),
        "rt_tokens": args.rt_tokens,
        "primary_layer": args.primary_layer,
        "gates_real": GATES_REAL, "gates_codec": GATES_RT, "min_n": MIN_N,
        "primary_ctx": {k: sorted(v) for k, v in PRIMARY_CTX.items()},
        "split_modes": modes,
        "ceilings": {
            "sentence": "sentence-disjoint PROVISIONAL (FLEURS ta_in has no speaker_id; plan S1)",
            "speaker-proxy": "PROXY ONLY: hash of gender+split tag, NOT speaker-disjoint evidence",
        },
        "blocked_families": {"stop_voiced": "BLOCKED_NO_SOURCE (no letter route emits the voiced pair; plan S4-B2)"},
        "selected_layer_on_dev": selected,
        "results": results,
        "limitations": [
            "Pooled-across-contexts cells are descriptive_only (plan S1/S2: never pooled-blind).",
            "FA_hull exists only for stop_voiceless (hull plain stops); other families gate on FA_twin + pooled AUC/BA.",
            "Codec tier NOT_RUN unless --rt-tokens is given; RT hull FA gated <=.15 (owed leg, plan S2).",
            "PROVISIONAL r/n twins kept per plan S1; those cells cap at MARKING_LEVEL_MAX.",
            "Nasal cell is an expected-fail control (retroflex-nasal precedent REJECTED, plan S4-B4).",
        ],
        "token_census": dict(Counter((r.get("source"), r.get("family"), r.get("cls"), r.get("ctx"))
                                      for r in rows)),
    }
    # Counter keys are tuples; make JSON-stable string keys.
    receipt["token_census"] = {"/".join(str(x) for x in k): v
                               for k, v in receipt["token_census"].items()}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(receipt, fh, indent=1, ensure_ascii=False, default=str)
    print("WROTE", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())


