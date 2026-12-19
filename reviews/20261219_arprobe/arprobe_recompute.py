#!/usr/bin/env python3
"""Arabic U6 Kabyle-probe revalidation from SAVED per-token scores (pure stdlib; no model, no audio).

Reads dgx ar_donor/u6/prereg/tokens.jsonl (17,265 token x probe rows) and recomputes, for the
four tasked pairs (q|k, ħ|h, ʕ|ħ, sˤ|s) on CV17 held-out items only (item startswith
common_voice_ar_): AUC, recall/twin-FA/balanced-accuracy at the FROZEN Kabyle LDA threshold 0
(the pre-registered U6 operating point, PREREG_U6_label_accuracy.md: "judged marked = LDA
score > 0", no threshold tuned on Arabic), speaker-cluster bootstrap 95% CIs (resample
speakers, B=2000, seed 12345 per pair), sensitivity at the STIT-registry pooled Youden
threshold fitted on Kabyle held-out tokens only (validate/registry_*.json cell[0], frozen),
speaker-hash half diagnostics (identity_calib.half) incl. Arabic Youden-transfer both ways
(DIAGNOSTIC ONLY - never the claim), position/geminate breakdowns, and a within-position
label-permutation null (STIT contrast.shuffled form, B=500, seed 2).

Ports verbatim: identity_calib.auc / best_threshold / half
(experiments/r9/next/identity_calib.py:63-88) and bootstrap_ci.pct_ci
(reviews/20261217_ptnasal/bootstrap_ci.py:88-94). Regression gate: recomputed recall/FA at
thr=0 must reproduce u6/prereg/summary.json cells and prereg_cells.json rates within their
3-decimal rounding, else the run fails closed (exit 5).

usage: arprobe_recompute.py OUTDIR [--selftest]
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import os
import random
import statistics
import sys
from pathlib import Path

HOME = Path.home()
U6 = HOME / "fable-upb-staging/regression/ar_donor/u6"
PROBE_DIR = HOME / "fable-upb-staging/regression/kab_acq/probe_L12_neutral"
DONOR = HOME / "disk/ft-audio/ar_donor_20261204"
PAIRS = ["q|k", "ħ|h", "ʕ|ħ", "sˤ|s"]
STEM = {"q|k": "q_k", "ħ|h": "ħ_h", "ʕ|ħ": "ʕ_ħ", "sˤ|s": "sˤ_s"}
VALID_POS = {"ħ|h": ["*"], "ħ|χ": ["*"], "ʕ|ħ": ["*"], "ʕ|ʁ": ["initial", "medial"],
             "ðˤ|ð": ["medial", "final"], "sˤ|s": ["*"], "zˤ|z": ["*"], "q|k": ["*"], "tˤ|t": []}
NBOOT, SEED = 2000, 12345
NPERM, PSEED = 500, 2


def half(speaker: str) -> int:  # identity_calib.py:63-64 verbatim
    return int(hashlib.sha256(("identity-calib:" + str(speaker)).encode()).hexdigest(), 16) % 2


def auc_rank(pos, neg):  # identity_calib.py:67-79 verbatim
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


def best_threshold(pos, neg):  # identity_calib.py:82-88 verbatim (smallest t wins ties)
    best = (-1.0, 0.0)
    for t in sorted(set(pos + neg)):
        s = sum(v >= t for v in pos) / len(pos) + sum(v < t for v in neg) / len(neg)
        if s > best[0]:
            best = (s, t)
    return best[1]


def pct_ci(sorted_vals, lo=2.5, hi=97.5):  # bootstrap_ci.py:88-94 verbatim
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
    assert best_threshold([1.0], [1.0]) == 1.0  # tie: sens+spec equal at sole t
    assert half("ar-test") in (0, 1) and half("ar-test") == half("ar-test")
    assert pct_ci([float(i) for i in range(100)]) == [2.0, 97.0]
    assert pct_ci([]) == [None, None]
    r, f, a = rates([2.0, -1.0], [3.0, -2.0], 0.0)
    assert (r, f) == (0.5, 0.5) and a == 0.5
    print("SELFTEST PASS")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outdir", type=Path, nargs="?")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if a.outdir is None:
        ap.error("OUTDIR required (or --selftest)")
    out = a.outdir
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        print(f"{out} not empty: refusing", file=sys.stderr)
        return 6

    tok_path = U6 / "prereg/tokens.jsonl"
    sum_path = U6 / "prereg/summary.json"
    cells_path = U6 / "prereg_cells.json"
    set_path = U6 / "prereg_set.jsonl"
    calib = json.loads((PROBE_DIR / "calibration.json").read_text(encoding="utf-8"))
    summary = json.loads(sum_path.read_text(encoding="utf-8"))
    cells_doc = json.loads(cells_path.read_text(encoding="utf-8"))

    rows = [json.loads(l) for l in open(tok_path, encoding="utf-8") if l.strip()]
    inv = {
        "tokens_path": str(tok_path), "tokens_sha256": sha256_file(tok_path), "tokens_rows": len(rows),
        "summary_sha256": sha256_file(sum_path), "prereg_cells_sha256": sha256_file(cells_path),
        "prereg_set_sha256": sha256_file(set_path),
        "manifest_sha256_in_summary": summary.get("manifest_sha256"),
        "manifest_sha_matches_prereg_set": sha256_file(set_path) == summary.get("manifest_sha256"),
        "summary_stats": summary.get("stats"),
        "judged_vs_score_gt0_mismatches": sum(1 for r in rows if bool(r["judged_marked"]) != (float(r["score"]) > 0)),
        "exact_duplicate_rows": len(rows) - len({json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows}),
        "distinct_speakers_all": len({r["speaker"] for r in rows}),
        "pair_row_counts": dict(sorted(collections.Counter(r["pair"] for r in rows).items())),
        "source_vs_item_prefix_disagreements": sum(
            1 for r in rows if (r["source"] == "cv17") != r["item"].startswith("common_voice_ar")),
    }
    # probe file hashes vs summary (the arprep record)
    inv["probe_sha_check"] = {}
    for pair in PAIRS:
        pf = PROBE_DIR / f"probe_{STEM[pair]}_L12.npz"
        inv["probe_sha_check"][pair] = {
            "file_sha256": sha256_file(pf), "summary_sha256": summary["probes"][pair]["sha256"],
            "match": sha256_file(pf) == summary["probes"][pair]["sha256"],
            "usable_on_kabyle": summary["probes"][pair]["usable_on_kabyle"]}
    # prereg_set inventory: audio presence by source
    prows = [json.loads(l) for l in open(set_path, encoding="utf-8") if l.strip()]
    inv["prereg_set"] = {"rows": len(prows)}
    for src in sorted({str(r.get("source")) for r in prows}):
        sub = [r for r in prows if str(r.get("source")) == src]
        inv["prereg_set"][src] = {"rows": len(sub), "speakers": len({r.get("speaker") for r in sub}),
                                   "missing_audio": sum(1 for r in sub if not os.path.exists(str(r.get("audio", ""))))}
    # registry pooled thresholds (Kabyle held-out), cell[0] is "*" in validate() groups order
    reg_thr, reg_meta = {}, {}
    for pair in PAIRS:
        rp = PROBE_DIR / f"validate/registry_{STEM[pair]}.json"
        doc = json.loads(rp.read_text(encoding="utf-8"))
        c0 = doc["cells"][0]
        rs = c0["tests"]["real_speech"]
        nev = calib["pairs"][pair]["n_eval"]
        assert [rs["n_marked"], rs["n_plain"]] == list(nev), (pair, rs, nev)
        reg_thr[pair] = float(c0["threshold"])
        reg_meta[pair] = {"registry_file": rp.name, "registry_sha256": sha256_file(rp),
                          "kabyle_heldout_n_marked_plain": [rs["n_marked"], rs["n_plain"]],
                          "kabyle_heldout_auc": rs["auc"], "status": c0.get("status")}

    cv = [r for r in rows if r["item"].startswith("common_voice_ar")]
    results, max_repro_diff = {}, 0.0
    summary_csv, halves_csv, pos_csv = [], [], []
    for pair in PAIRS:
        pr = [r for r in cv if r["pair"] == pair]
        pos_r = [r for r in pr if r["member"] == "marked"]
        neg_r = [r for r in pr if r["member"] == "plain"]
        pos = [float(r["score"]) for r in pos_r]
        neg = [float(r["score"]) for r in neg_r]
        rec0, fa0, A0 = rates(pos, neg, 0.0)
        ba0 = (rec0 + (1 - fa0)) / 2 if rec0 is not None else None
        recr, far, _ = rates(pos, neg, reg_thr[pair])
        bar = (recr + (1 - far)) / 2 if recr is not None else None
        # --- speaker-cluster bootstrap (pooled speakers of this pair) ---
        by_spk = {}
        for r in pr:
            by_spk.setdefault(r["speaker"], ([], []))
            by_spk[r["speaker"]][0 if r["member"] == "marked" else 1].append(float(r["score"]))
        spks = sorted(by_spk)
        rng = random.Random(SEED)
        boot = {k: [] for k in ("auc", "recall0", "fa0", "ba0", "recallr", "far", "bar")}
        for _ in range(NBOOT):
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
            r3, f3, _ = rates(bp, bn, reg_thr[pair])
            boot["recallr"].append(r3); boot["far"].append(f3); boot["bar"].append((r3 + 1 - f3) / 2)
        for k in boot:
            boot[k].sort()
        ci = {k: pct_ci(v) for k, v in boot.items()}
        # --- speaker-hash halves + Youden transfer (diagnostic) ---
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
            halves_csv.append({"pair": pair, "half": h, **halves[str(h)]})
        def transfer(fit_h, read_h):
            fp = [float(r["score"]) for r in pos_r if half(r["speaker"]) == fit_h]
            fn = [float(r["score"]) for r in neg_r if half(r["speaker"]) == fit_h]
            t = best_threshold(fp, fn)
            rp_ = [float(r["score"]) for r in pos_r if half(r["speaker"]) == read_h]
            rn_ = [float(r["score"]) for r in neg_r if half(r["speaker"]) == read_h]
            rr, fr, ar = rates(rp_, rn_, t)
            return {"fit_half": fit_h, "read_half": read_h, "threshold_fit": t,
                    "recall": rr, "fa": fr, "ba": (rr + 1 - fr) / 2 if rr is not None else None, "auc": ar}
        trans = [transfer(0, 1), transfer(1, 0)]
        pooled_youden = best_threshold(pos, neg)
        # --- permutation null within position (STIT shuffled form) ---
        rngp = random.Random(PSEED)
        by_pos = collections.defaultdict(list)
        for r in pr:
            by_pos[r["position"]].append(r)
        null_vals = []
        for _ in range(NPERM):
            pp, nn = [], []
            for _posname, grp in by_pos.items():
                labs = [r["member"] == "marked" for r in grp]
                rngp.shuffle(labs)
                for r, lab in zip(grp, labs):
                    (pp if lab else nn).append(float(r["score"]))
            v = auc_rank(pp, nn)
            if v is not None:
                null_vals.append(v)
        null_vals.sort()
        null = {"n": len(null_vals), "mean": round(statistics.mean(null_vals), 4) if null_vals else None,
                "p95": round(null_vals[int(0.95 * len(null_vals))], 4) if null_vals else None,
                "p99": round(null_vals[int(0.99 * len(null_vals))], 4) if null_vals else None,
                "observed_auc": A0, "seed": PSEED, "strata": "position"}
        # --- positions / geminate / recognised / score quantiles ---
        posns = {}
        for pname in ("initial", "medial", "final"):
            mp = [float(r["score"]) for r in pos_r if r["position"] == pname]
            np_ = [float(r["score"]) for r in neg_r if r["position"] == pname]
            rp2, fp2, ap2 = rates(mp, np_, 0.0)
            posns[pname] = {"n_marked": len(mp), "n_plain": len(np_), "recall_at0": rp2,
                            "fa_at0": fp2, "auc": ap2}
            pos_csv.append({"pair": pair, "position": pname, **posns[pname]})
        gem = {}
        for gval, gname in ((True, "geminate"), (False, "non_geminate")):
            mp = [float(r["score"]) for r in pos_r if bool(r["geminate"]) == gval]
            np_ = [float(r["score"]) for r in neg_r if bool(r["geminate"]) == gval]
            gem[gname] = {"n_marked": len(mp), "n_plain": len(np_),
                          "recall_at0": (sum(v > 0 for v in mp) / len(mp) if mp else None),
                          "fa_at0": (sum(v > 0 for v in np_) / len(np_) if np_ else None)}
        miss_marked = collections.Counter(r["recognised"] for r in pos_r if not r["judged_marked"])
        fa_plain = collections.Counter(r["recognised"] for r in neg_r if r["judged_marked"])
        sp_u, sn_u = sorted(pos), sorted(neg)
        # --- reproduction of U6 rates (regression gate) ---
        for mem, rr_ in (("marked", pos_r), ("plain", neg_r)):
            rate = sum(1 for r in rr_ if r["judged_marked"]) / len(rr_)
            c1 = summary["cells"][f"cv17|{pair}|{mem}"]["rate_judged_marked"]
            c2 = cells_doc["cells"][f"cv17_heldout|{pair}|{mem}"]["rate"]
            max_repro_diff = max(max_repro_diff, abs(rate - c1), abs(rate - c2))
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
        verdict = ("QUOTABLE (Real->Real only)" if point_ok and ci_ok and gates["halves_ba_at0_ge_0.85_both"]
                   else "PROVISIONAL (Real->Real only)" if point_ok else "REJECTED (at frozen thr=0)")
        results[pair] = {
            "pair": pair, "n_marked": len(pos), "n_plain": len(neg),
            "speakers_marked": len({r["speaker"] for r in pos_r}), "speakers_plain": len({r["speaker"] for r in neg_r}),
            "items_marked": len({r["item"] for r in pos_r}), "items_plain": len({r["item"] for r in neg_r}),
            "valid_positions": VALID_POS[pair],
            "frozen_thr0": {"auc": A0, "recall": rec0, "twin_fa": fa0, "ba": ba0,
                            "auc_ci95": ci["auc"], "recall_ci95": ci["recall0"], "fa_ci95": ci["fa0"], "ba_ci95": ci["ba0"]},
            "registry_thr": {"threshold": reg_thr[pair], "recall": recr, "twin_fa": far, "ba": bar,
                             "recall_ci95": ci["recallr"], "fa_ci95": ci["far"], "ba_ci95": ci["bar"],
                             "meta": reg_meta[pair]},
            "halves": halves, "youden_transfer_diagnostic_only": trans,
            "arabic_pooled_youden_diagnostic_only": pooled_youden,
            "permutation_null_within_position": null,
            "positions_at0": posns, "geminate_at0": gem,
            "recognised_on_marked_misses_top6": miss_marked.most_common(6),
            "recognised_on_plain_fa_top6": fa_plain.most_common(6),
            "score_quartiles_marked": {"q25": quantile(sp_u, .25), "median": quantile(sp_u, .5), "q75": quantile(sp_u, .75)},
            "score_quartiles_plain": {"q25": quantile(sn_u, .25), "median": quantile(sn_u, .5), "q75": quantile(sn_u, .75)},
            "bootstrap": {"nboot": NBOOT, "seed_per_pair": SEED, "speakers_pool": len(spks),
                          "n_valid": {k: len(v) for k, v in boot_nonempty(boot)}},
            "gates": gates, "suggested_verdict": verdict,
        }
        summary_csv.append({"pair": pair, "n_marked": len(pos), "n_plain": len(neg),
                            "speakers_marked": results[pair]["speakers_marked"], "speakers_plain": results[pair]["speakers_plain"],
                            "auc": A0, "auc_lo": ci["auc"][0], "auc_hi": ci["auc"][1], "ba0": ba0,
                            "ba0_lo": ci["ba0"][0], "ba0_hi": ci["ba0"][1], "recall0": rec0,
                            "recall0_lo": ci["recall0"][0], "recall0_hi": ci["recall0"][1], "fa0": fa0,
                            "fa0_lo": ci["fa0"][0], "fa0_hi": ci["fa0"][1], "reg_thr": reg_thr[pair],
                            "recall_reg": recr, "fa_reg": far, "ba_reg": bar, "verdict": verdict})
        print(f"{pair}: n={len(pos)}/{len(neg)} AUC={A0:.4f} BA@0={ba0:.4f} rec={rec0:.3f} FA={fa0:.3f} -> {verdict}", flush=True)

    inv["max_abs_repro_diff_vs_u6_rates"] = max_repro_diff
    if max_repro_diff > 0.001:
        print(f"REPRODUCTION GATE FAIL: max diff {max_repro_diff}", file=sys.stderr)
        (out / "results.json").write_text(json.dumps({"inventory": inv, "results": results}, ensure_ascii=False, indent=1), encoding="utf-8")
        return 5
    doc = {"schema": "arprobe-recompute/1", "method": {
        "population": "CV17 held-out items only (item startswith common_voice_ar_); FLEURS rows excluded from all cluster claims",
        "primary_threshold": "0.0 (Kabyle LDA decision boundary, fitted on Kabyle train speakers only; pre-registered U6 operating point)",
        "registry_threshold": "STIT validate pooled Youden on Kabyle held-out tokens (validate/registry_*.json cells[0]); frozen, Kabyle-side only",
        "bootstrap": f"speaker-cluster, B={NBOOT}, seed {SEED} per pair, percentile 2.5/97.5 (bootstrap_ci.pct_ci port)",
        "permutation_null": f"within-position label permutation, B={NPERM}, seed {PSEED}, STIT shuffled index convention",
        "halves": "sha256('identity-calib:'+speaker)%2 (identity_calib.half); Arabic Youden transfer is diagnostic only"},
        "inventory": inv, "results": results}
    (out / "results.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for name, rows_csv in (("summary.csv", summary_csv), ("halves.csv", halves_csv), ("positions.csv", pos_csv)):
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
            w.writeheader(); w.writerows(rows_csv)
    print("ARPROBE_RECOMPUTE_DONE max_repro_diff=", max_repro_diff)
    return 0


def boot_nonempty(boot):
    return boot.items()


if __name__ == "__main__":
    raise SystemExit(main())
