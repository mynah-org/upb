#!/usr/bin/env python3
"""Arabic U6 codec-tier recompute: Real vs Mimi-roundtripped posteriors (pure stdlib; no model, no audio).

Ports verbatim from reviews/20261219_arprobe/arprobe_recompute.py: auc_rank, best_threshold,
half, pct_ci, rates (same >= convention at thr=0, so Real-side numbers reproduce arprobe
exactly). Reads the REAL saved tokens (u6/prereg/tokens.jsonl) and the CODEC tokens
(ar_probe_score.py output on roundtripped audio, same Kabyle L12 probes, same scorer),
filters both to CV items (item startswith common_voice_ar_) x the 4 tasked pairs, and
recomputes at the FROZEN Kabyle LDA threshold 0: AUC, recall, twin-FA, BA, speaker-cluster
bootstrap 95% CIs (B=2000, seed 12345/pair/side default), registry-threshold (Kabyle pooled
Youden) sensitivity, speaker-hash halves, within-position permutation null (B=500, seed 2),
per-position breakdowns, score quartiles, and per-pair coverage (codec n / real n).

REGRESSION GATE on the Real side (fail closed, exit 5): point AUC/BA/recall/FA at thr=0 must
reproduce reviews/20261219_arprobe/REPORT.md §3 (4-decimal) within 0.001 for all 4 pairs.

CODEC VERDICT RULE (stated in this docstring before any codec tokens existed; PT precedent
reviews/20261218_ptnasal/REPORT.md §2.4 + arprobe §2 gates):
- REJECTED  if any codec point gate fails (AUC<0.90, BA<0.85, recall<0.80, FA>0.15)
  OR auc_drop = real_AUC - codec_AUC > 0.05 (stated tolerance, not calibrated);
- QUOTABLE  else iff every codec cluster-CI bound passes (AUC-lo>=0.90, BA-lo>=0.85,
  recall-lo>=0.80, FA-hi<=0.15) and BA@0>=0.85 in both speaker halves;
- PROVISIONAL otherwise (point gates + drop pass, a CI bound or a half fails).
The Real-side verdict is recomputed with the arprobe rule for context and never overrides
the codec verdict. Probe-sha identity between the two ar_probe_score summaries (if both
given) is checked in-script; a mismatch is recorded and fails the run (exit 5).

usage: arcodec_recompute.py OUTDIR --real-tokens T --codec-tokens T2
       [--real-summary S] [--codec-summary S2] [--nboot 2000] [--seed 12345] [--only-pair P]
       [--selftest]
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import random
import statistics
import sys
from pathlib import Path

PAIRS = ["q|k", "ħ|h", "ʕ|ħ", "sˤ|s"]
STEM = {"q|k": "q_k", "ħ|h": "ħ_h", "ʕ|ħ": "ʕ_ħ", "sˤ|s": "sˤ_s"}
# Kabyle registry pooled Youden thresholds (arprobe §2; validate/registry_<stem>.json cell[0])
REG_THR = {"q|k": -4.37375, "ħ|h": -0.40829, "ʕ|ħ": -4.40540, "sˤ|s": -0.72838}
# arprobe REPORT §3 frozen-thr0 point values (regression gate, tol 0.001)
REF_REAL = {
    "q|k": {"auc": 0.9910, "ba": 0.9514, "recall": 0.9128, "fa": 0.0100},
    "ħ|h": {"auc": 0.9904, "ba": 0.9320, "recall": 0.9853, "fa": 0.1214},
    "ʕ|ħ": {"auc": 0.9983, "ba": 0.9825, "recall": 0.9768, "fa": 0.0117},
    "sˤ|s": {"auc": 0.9118, "ba": 0.8357, "recall": 0.7370, "fa": 0.0656},
}
AUC_DROP_TOL = 0.05
NPERM, PSEED = 500, 2


def half(speaker: str) -> int:  # identity_calib.py:63-64 verbatim (via arprobe)
    return int(hashlib.sha256(("identity-calib:" + str(speaker)).encode()).hexdigest(), 16) % 2


def auc_rank(pos, neg):  # arprobe_recompute.py verbatim (identity_calib.auc)
    if not pos or not neg:
        return None
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        r = (i + j + 1) / 2.0
        rank_sum += r * sum(1 for k in range(i, j) if allv[k][1] == 1)
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def best_threshold(pos, neg):  # arprobe_recompute.py verbatim
    best = (-1.0, 0.0)
    for t in sorted(set(pos + neg)):
        s = sum(v >= t for v in pos) / len(pos) + sum(v < t for v in neg) / len(neg)
        if s > best[0]:
            best = (s, t)
    return best[1]


def pct_ci(sorted_vals, lo=2.5, hi=97.5):  # arprobe_recompute.py verbatim (bootstrap_ci.pct_ci)
    if not sorted_vals:
        return [None, None]
    n = len(sorted_vals)
    return [sorted_vals[max(0, min(n - 1, int(math.floor(lo / 100 * n))))],
            sorted_vals[max(0, min(n - 1, int(math.ceil(hi / 100 * n)) - 1))]]


def rates(pos_vals, neg_vals, t):
    if not pos_vals or not neg_vals:
        return None, None, None
    rec = sum(v >= t for v in pos_vals) / len(pos_vals)
    fa = sum(v >= t for v in neg_vals) / len(neg_vals)
    return rec, fa, auc_rank(pos_vals, neg_vals)


def quantile(sorted_vals, q):
    if not sorted_vals:
        return None
    i = min(len(sorted_vals) - 1, max(0, int(q * len(sorted_vals))))
    return sorted_vals[i]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def selftest() -> int:
    assert auc_rank([10.0, 9.0], [0.0, 1.0]) == 1.0
    assert auc_rank([0.0], [1.0]) == 0.0
    assert auc_rank([1.0, 1.0], [1.0]) == 0.5
    assert best_threshold([5.0, 6.0], [0.0, 1.0]) == 5.0
    assert half("ar-test") == half("ar-test") and half("ar-test") in (0, 1)
    assert pct_ci([float(i) for i in range(100)]) == [2.0, 97.0]
    assert pct_ci([]) == [None, None]
    r, f, a = rates([2.0, -1.0], [3.0, -2.0], 0.0)
    assert (r, f) == (0.5, 0.5) and a == 0.5
    print("SELFTEST PASS")
    return 0


def side_stats(rows_pair, reg_thr, nboot, seed):
    """Point + bootstrap + halves + null + positions for one pair on one side (arprobe form)."""
    pos_r = [r for r in rows_pair if r["member"] == "marked"]
    neg_r = [r for r in rows_pair if r["member"] == "plain"]
    pos = [float(r["score"]) for r in pos_r]
    neg = [float(r["score"]) for r in neg_r]
    rec0, fa0, A0 = rates(pos, neg, 0.0)
    ba0 = (rec0 + (1 - fa0)) / 2 if rec0 is not None else None
    recr, far, _ = rates(pos, neg, reg_thr)
    bar = (recr + (1 - far)) / 2 if recr is not None else None
    by_spk = {}
    for r in rows_pair:
        by_spk.setdefault(r["speaker"], ([], []))
        by_spk[r["speaker"]][0 if r["member"] == "marked" else 1].append(float(r["score"]))
    spks = sorted(by_spk)
    rng = random.Random(seed)
    boot = {k: [] for k in ("auc", "recall0", "fa0", "ba0", "recallr", "far", "bar")}
    for _ in range(nboot):
        bp, bn = [], []
        for _i in range(len(spks)):
            s = spks[rng.randrange(len(spks))]
            bp += by_spk[s][0]
            bn += by_spk[s][1]
        if not bp or not bn:
            continue
        r2, f2, a2 = rates(bp, bn, 0.0)
        boot["auc"].append(a2); boot["recall0"].append(r2); boot["fa0"].append(f2)
        boot["ba0"].append((r2 + 1 - f2) / 2)
        r3, f3, _ = rates(bp, bn, reg_thr)
        boot["recallr"].append(r3); boot["far"].append(f3); boot["bar"].append((r3 + 1 - f3) / 2)
    for k in boot:
        boot[k].sort()
    ci = {k: pct_ci(v) for k, v in boot.items()}
    halves = {}
    for h in (0, 1):
        hp = [float(r["score"]) for r in pos_r if half(r["speaker"]) == h]
        hn = [float(r["score"]) for r in neg_r if half(r["speaker"]) == h]
        rh, fh, ah = rates(hp, hn, 0.0)
        halves[str(h)] = {"n_pos": len(hp), "n_neg": len(hn),
                          "speakers_pos": len({r["speaker"] for r in pos_r if half(r["speaker"]) == h}),
                          "speakers_neg": len({r["speaker"] for r in neg_r if half(r["speaker"]) == h}),
                          "auc": ah, "recall_at0": rh, "fa_at0": fh,
                          "ba_at0": (rh + 1 - fh) / 2 if rh is not None else None}
    rngp = random.Random(PSEED)
    by_pos = collections.defaultdict(list)
    for r in rows_pair:
        by_pos[r["position"]].append(r)
    null_vals = []
    for _ in range(NPERM):
        pp, nn = [], []
        for _pn, grp in by_pos.items():
            labs = [r["member"] == "marked" for r in grp]
            rngp.shuffle(labs)
            for r, lab in zip(grp, labs):
                (pp if lab else nn).append(float(r["score"]))
        v = auc_rank(pp, nn)
        if v is not None:
            null_vals.append(v)
    null_vals.sort()
    null = {"n": len(null_vals), "mean": round(statistics.mean(null_vals), 4) if null_vals else None,
            "p99": round(null_vals[int(0.99 * len(null_vals))], 4) if null_vals else None,
            "observed_auc": A0, "seed": PSEED, "strata": "position"}
    posns = {}
    for pname in ("initial", "medial", "final"):
        mp = [float(r["score"]) for r in pos_r if r["position"] == pname]
        np_ = [float(r["score"]) for r in neg_r if r["position"] == pname]
        rp2, fp2, ap2 = rates(mp, np_, 0.0)
        posns[pname] = {"n_marked": len(mp), "n_plain": len(np_), "recall_at0": rp2,
                        "fa_at0": fp2, "auc": ap2}
    sp_u, sn_u = sorted(pos), sorted(neg)
    gates = {
        "auc_ge_0.90": A0 is not None and A0 >= 0.90, "ba_at0_ge_0.85": ba0 is not None and ba0 >= 0.85,
        "recall_ge_0.80": rec0 is not None and rec0 >= 0.80, "fa_le_0.15": fa0 is not None and fa0 <= 0.15,
        "auc_ci_lo_ge_0.90": ci["auc"][0] is not None and ci["auc"][0] >= 0.90,
        "ba_ci_lo_ge_0.85": ci["ba0"][0] is not None and ci["ba0"][0] >= 0.85,
        "recall_ci_lo_ge_0.80": ci["recall0"][0] is not None and ci["recall0"][0] >= 0.80,
        "fa_ci_hi_le_0.15": ci["fa0"][1] is not None and ci["fa0"][1] <= 0.15,
        "halves_ba_at0_ge_0.85_both": all(halves[str(h)]["ba_at0"] is not None and halves[str(h)]["ba_at0"] >= 0.85 for h in (0, 1)),
        "n_ge_20_each_class": len(pos) >= 20 and len(neg) >= 20,
        "speakers_ge_5_each_class": len({r["speaker"] for r in pos_r}) >= 5 and len({r["speaker"] for r in neg_r}) >= 5,
    }
    point_ok = gates["auc_ge_0.90"] and gates["ba_at0_ge_0.85"] and gates["recall_ge_0.80"] and gates["fa_le_0.15"]
    ci_ok = gates["auc_ci_lo_ge_0.90"] and gates["ba_ci_lo_ge_0.85"] and gates["recall_ci_lo_ge_0.80"] and gates["fa_ci_hi_le_0.15"]
    real_verdict = ("QUOTABLE (Real->Real)" if point_ok and ci_ok and gates["halves_ba_at0_ge_0.85_both"]
                    else "PROVISIONAL (Real->Real)" if point_ok else "REJECTED (at frozen thr=0)")
    return {
        "n_marked": len(pos), "n_plain": len(neg),
        "speakers_marked": len({r["speaker"] for r in pos_r}), "speakers_plain": len({r["speaker"] for r in neg_r}),
        "items_marked": len({r["item"] for r in pos_r}), "items_plain": len({r["item"] for r in neg_r}),
        "speakers_pool": len(spks),
        "frozen_thr0": {"auc": A0, "recall": rec0, "twin_fa": fa0, "ba": ba0,
                        "auc_ci95": ci["auc"], "recall_ci95": ci["recall0"], "fa_ci95": ci["fa0"], "ba_ci95": ci["ba0"]},
        "registry_thr": {"threshold": reg_thr, "recall": recr, "twin_fa": far, "ba": bar,
                         "recall_ci95": ci["recallr"], "fa_ci95": ci["far"], "ba_ci95": ci["bar"]},
        "halves": halves, "permutation_null_within_position": null,
        "positions_at0": posns,
        "score_quartiles_marked": {"q25": quantile(sp_u, .25), "median": quantile(sp_u, .5), "q75": quantile(sp_u, .75)},
        "score_quartiles_plain": {"q25": quantile(sn_u, .25), "median": quantile(sn_u, .5), "q75": quantile(sn_u, .75)},
        "bootstrap": {"nboot": nboot, "seed": seed, "speakers_pool": len(spks),
                      "n_valid": {k: len(v) for k, v in boot.items()}},
        "gates": gates, "point_ok": bool(point_ok), "ci_ok": bool(ci_ok),
        "real_rule_verdict": real_verdict,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outdir", type=Path, nargs="?")
    ap.add_argument("--real-tokens", type=Path)
    ap.add_argument("--codec-tokens", type=Path)
    ap.add_argument("--real-summary", type=Path, default=None)
    ap.add_argument("--codec-summary", type=Path, default=None)
    ap.add_argument("--nboot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--only-pair", type=str, default=None)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if a.outdir is None or a.real_tokens is None or a.codec_tokens is None:
        ap.error("OUTDIR --real-tokens --codec-tokens required (or --selftest)")
    pairs = [a.only_pair] if a.only_pair else list(PAIRS)
    assert all(p in PAIRS for p in pairs)
    out = a.outdir
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        print(f"{out} not empty: refusing", file=sys.stderr)
        return 6

    def load(p):
        return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

    real_all, codec_all = load(a.real_tokens), load(a.codec_tokens)
    inv = {
        "real_tokens_path": str(a.real_tokens), "real_tokens_sha256": sha256_file(a.real_tokens),
        "real_tokens_rows_all_pairs": len(real_all),
        "codec_tokens_path": str(a.codec_tokens), "codec_tokens_sha256": sha256_file(a.codec_tokens),
        "codec_tokens_rows_all_pairs": len(codec_all),
        "nboot": a.nboot, "seed": a.seed, "auc_drop_tolerance": AUC_DROP_TOL,
    }
    # probe-sha identity between summaries (same U6 probes), if both given
    if a.real_summary is not None and a.codec_summary is not None:
        rs = json.loads(Path(a.real_summary).read_text(encoding="utf-8"))
        cs = json.loads(Path(a.codec_summary).read_text(encoding="utf-8"))
        chk = {}
        for pair in PAIRS:
            chk[pair] = {"real_sha256": rs["probes"][pair]["sha256"],
                         "codec_sha256": cs["probes"][pair]["sha256"],
                         "match": rs["probes"][pair]["sha256"] == cs["probes"][pair]["sha256"]}
        inv["probe_sha_check"] = chk
        inv["codec_summary_stats"] = cs.get("stats")
        inv["codec_summary_manifest_sha256"] = cs.get("manifest_sha256")
        inv["real_summary_stats"] = rs.get("stats")
        if not all(v["match"] for v in chk.values()):
            (out / "results.json").write_text(json.dumps({"inventory": inv}, ensure_ascii=False, indent=1), encoding="utf-8")
            print("PROBE SHA MISMATCH: refusing", file=sys.stderr)
            return 5
    real_cv = [r for r in real_all if r["item"].startswith("common_voice_ar_") and r["pair"] in PAIRS]
    codec_cv = [r for r in codec_all if r["item"].startswith("common_voice_ar_") and r["pair"] in PAIRS]
    inv["real_cv_4pair_tokens"] = len(real_cv)
    inv["codec_cv_4pair_tokens"] = len(codec_cv)
    inv["codec_coverage_overall"] = (len(codec_cv) / len(real_cv)) if real_cv else None
    inv["real_cv_items_4pair"] = len({r["item"] for r in real_cv})
    inv["codec_cv_items_4pair"] = len({r["item"] for r in codec_cv})

    results, summary_csv, halves_csv, pos_csv = {}, [], [], []
    max_ref_diff = 0.0
    for pair in pairs:
        real_side = side_stats([r for r in real_cv if r["pair"] == pair], REG_THR[pair], a.nboot, a.seed)
        codec_side = side_stats([r for r in codec_cv if r["pair"] == pair], REG_THR[pair], a.nboot, a.seed)
        # regression gate: real point values vs arprobe §3
        f0 = real_side["frozen_thr0"]
        for key, refkey in (("auc", "auc"), ("ba", "ba"), ("recall", "recall"), ("twin_fa", "fa")):
            max_ref_diff = max(max_ref_diff, abs(f0[key] - REF_REAL[pair][refkey]))
        drop = (f0["auc"] - codec_side["frozen_thr0"]["auc"]
                if f0["auc"] is not None and codec_side["frozen_thr0"]["auc"] is not None else None)
        if not codec_side["point_ok"] or drop is None or drop > AUC_DROP_TOL:
            codec_verdict = "REJECTED (codec tier)"
        elif codec_side["ci_ok"] and codec_side["gates"]["halves_ba_at0_ge_0.85_both"]:
            codec_verdict = "QUOTABLE (codec tier)"
        else:
            codec_verdict = "PROVISIONAL (codec tier)"
        cov = {
            "marked": (codec_side["n_marked"] / real_side["n_marked"]) if real_side["n_marked"] else None,
            "plain": (codec_side["n_plain"] / real_side["n_plain"]) if real_side["n_plain"] else None,
            "items_marked": (codec_side["items_marked"] / real_side["items_marked"]) if real_side["items_marked"] else None,
            "items_plain": (codec_side["items_plain"] / real_side["items_plain"]) if real_side["items_plain"] else None,
        }
        results[pair] = {
            "pair": pair,
            "real": real_side, "codec": codec_side,
            "auc_drop_real_minus_codec": drop, "auc_drop_tolerance": AUC_DROP_TOL,
            "coverage_codec_over_real": cov,
            "codec_verdict": codec_verdict,
            "h_initial_fa": {"real": real_side["positions_at0"]["initial"]["fa_at0"],
                             "codec": codec_side["positions_at0"]["initial"]["fa_at0"]} if pair == "ħ|h" else None,
        }
        for side_name, side in (("real", real_side), ("codec", codec_side)):
            for h in (0, 1):
                halves_csv.append({"pair": pair, "side": side_name, "half": h, **side["halves"][str(h)]})
            for pname in ("initial", "medial", "final"):
                pos_csv.append({"pair": pair, "side": side_name, "position": pname,
                                **side["positions_at0"][pname]})
        cf = codec_side["frozen_thr0"]
        summary_csv.append({
            "pair": pair, "codec_verdict": codec_verdict, "real_rule_verdict": real_side["real_rule_verdict"],
            "n_marked_real": real_side["n_marked"], "n_plain_real": real_side["n_plain"],
            "n_marked_codec": codec_side["n_marked"], "n_plain_codec": codec_side["n_plain"],
            "auc_real": f0["auc"], "auc_codec": cf["auc"], "auc_drop": drop,
            "auc_codec_lo": cf["auc_ci95"][0], "auc_codec_hi": cf["auc_ci95"][1],
            "ba_real": f0["ba"], "ba_codec": cf["ba"], "ba_codec_lo": cf["ba_ci95"][0], "ba_codec_hi": cf["ba_ci95"][1],
            "recall_real": f0["recall"], "recall_codec": cf["recall"],
            "recall_codec_lo": cf["recall_ci95"][0], "recall_codec_hi": cf["recall_ci95"][1],
            "fa_real": f0["twin_fa"], "fa_codec": cf["twin_fa"],
            "fa_codec_lo": cf["fa_ci95"][0], "fa_codec_hi": cf["fa_ci95"][1],
            "cov_marked": cov["marked"], "cov_plain": cov["plain"],
            "fa_initial_real": real_side["positions_at0"]["initial"]["fa_at0"],
            "fa_initial_codec": codec_side["positions_at0"]["initial"]["fa_at0"],
        })
        print(f"{pair}: real AUC={f0['auc']:.4f} BA={f0['ba']:.4f} rec={f0['recall']:.3f} FA={f0['twin_fa']:.3f} | "
              f"codec AUC={cf['auc']} BA={cf['ba']} rec={cf['recall']} FA={cf['twin_fa']} drop={drop} -> {codec_verdict}",
              flush=True)

    inv["max_abs_diff_vs_arprobe_ref"] = max_ref_diff
    doc = {"schema": "arcodec-recompute/1", "method": {
        "population": "CV items only (item startswith common_voice_ar_), 4 tasked pairs, frozen thr=0 primary",
        "bootstrap": f"speaker-cluster, B={a.nboot}, seed {a.seed} per pair per side, percentile 2.5/97.5 (arprobe port)",
        "codec_verdict_rule": "REJECTED if codec point gates fail or auc_drop>0.05; QUOTABLE iff point+drop pass and all CI bounds pass and both halves BA>=0.85; else PROVISIONAL",
        "permutation_null": f"within-position, B={NPERM}, seed {PSEED} (diagnostic)"},
        "inventory": inv, "results": results}
    (out / "results.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for name, rows_csv in (("summary.csv", summary_csv), ("halves.csv", halves_csv), ("positions.csv", pos_csv)):
        if rows_csv:
            with open(out / name, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
                w.writeheader(); w.writerows(rows_csv)
    print("ARCODEC_RECOMPUTE_DONE max_ref_diff=", max_ref_diff)
    if max_ref_diff > 0.001:
        print(f"REAL-SIDE REGRESSION GATE FAIL: max diff {max_ref_diff}", file=sys.stderr)
        return 5
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
