"""DEV screen of stit.ctc_completeness/0 on cached ES logp (Mac CPU).

Discipline: items split stratified by length bin (seed 20261224) into
DEV-A (calibration) and DEV-B (held-out report). Taus per leg chosen on
DEV-A only to satisfy battery-v4 tier gates (V4_BATTERY_DESIGN.md) as
far as feasible; per-leg AUCs reported separately on both splits; the
conjunctive verdict tier table is reported on DEV-B with DEV-A taus.
No tuning on DEV-B. p_complete (pin verify) reproduced as comparator.

usage: es_dev_screen.py CACHE_DIR STIT_SRC OUT.json
"""
import json
import os
import random
import sys

import numpy as np

CACHE, STIT_SRC, OUT = sys.argv[1:4]
POOL = sys.argv[5] if len(sys.argv) > 5 and sys.argv[4] == "--pool" else None
sys.path.insert(0, os.path.abspath(STIT_SRC))
from stit.ctc_completeness import completeness_scores, completeness_verdict  # noqa: E402
from stit.ctc_tail import verify, expected_phones  # noqa: E402
POOL_IPA = {}
if POOL:
    for _l in open(POOL):
        if _l.strip():
            _r = json.loads(_l)
            if _r.get("filename"):
                POOL_IPA[_r["filename"]] = str(_r.get("ipa") or "")

SEED = 20261224
POS = ("COMPLETE_REAL", "COMPLETE_MIMI_RT")
CTRL = ("PAUSE_INSERT", "RATE_SLOW", "LAST2")
# label -> (logp key, ids key, nphones key)
VARIANTS = {
    "COMPLETE_REAL": ("logp_full", "ids", "n_phones"),
    "COMPLETE_MIMI_RT": ("logp_mimi_rt", "ids", "n_phones"),
    "TRUNC_ONLY_30": ("logp_trunc30", "ids", "n_phones"),
    "DROP_LAST1": ("logp_drop_last1", "ids", "n_phones"),
    "DROP_LAST2": ("logp_drop_last2", "ids", "n_phones"),
    "WRONG_FINAL": ("logp_full", "ids_wrong_final", "n_phones"),
    "LAST1": ("logp_full", "ids_last1", "nphones_last1"),
    "LAST2": ("logp_full", "ids_last2", "nphones_last2"),
    "INTERNAL_OMIT": ("logp_internal_omit", "ids", "n_phones"),
    "PAUSE_INSERT": ("logp_pause_insert", "ids", "n_phones"),
    "RATE_SLOW": ("logp_rate_slow", "ids", "n_phones"),
    "REPEAT_TAIL": ("logp_repeat_tail", "ids", "n_phones"),
    "APPEND_BABBLE": ("logp_append_babble", "ids", "n_phones"),
    "ZERO_AUDIO": ("logp_zero", "ids", "n_phones"),
}
DEFECT_TIERS = {
    "TRUNC_ONLY_30": ("TRUNC_ONLY_30",),
    "WRONG_FINAL": ("WRONG_FINAL",),
    "INTERNAL_OMIT": ("INTERNAL_OMIT",),
    "APPEND_REPEAT": ("APPEND_BABBLE", "REPEAT_TAIL"),
}
GATES = {"TRUNC_ONLY_30": 0.05, "WRONG_FINAL": 0.10, "INTERNAL_OMIT": 0.10,
         "APPEND_REPEAT": 0.10}


def auc(pos, neg):
    """Rank AUC with ties counted 0.5. Higher pos = more complete-like."""
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else (0.5 if p == n else 0.0)
    return wins / (len(pos) * len(neg))


def main():
    index = [json.loads(l) for l in open(os.path.join(CACHE, "index.jsonl")) if l.strip()]
    ok = [m for m in index if m["status"] == "ok"]
    rng = random.Random(SEED)
    by_bin = {}
    for m in ok:
        by_bin.setdefault(m["bin"], []).append(m)
    devA, devB = set(), set()
    for b, ms in by_bin.items():
        ms2 = list(ms); rng.shuffle(ms2)
        devA.update(m["idx"] for m in ms2[: len(ms2) // 2])
        devB.update(m["idx"] for m in ms2[len(ms2) // 2:])
    # score every item/variant once
    recs = []  # dicts: idx, bin, label, legs..., p_complete, excised_ms
    for m in ok:
        z = np.load(os.path.join(CACHE, f"item_{m['idx']:05d}.npz"))
        arrays = {k: z[k].astype(np.float64) for k in z.files}
        for label, (lk, ik, nk) in VARIANTS.items():
            if lk not in arrays or ik not in m:
                continue
            ids = m[ik]; nph = m[nk]
            wspans = None
            if POOL and m.get("owner"):
                _ipa = POOL_IPA.get(m.get("filename"), "")
                _owner = m["owner"]
                _q = 0
                wspans = []
                for _w in _ipa.split():
                    _nw = len(expected_phones(_w))
                    _toks = [t for t, o in enumerate(_owner) if _q <= o < _q + _nw]
                    if _toks:
                        wspans.append((_toks[0], _toks[-1] - _toks[0] + 1))
                    _q += _nw
            try:
                sc = completeness_scores(arrays[lk], ids, m["blank"], word_spans=wspans)
            except Exception as exc:
                recs.append({"idx": m["idx"], "bin": m["bin"], "label": label,
                             "error": type(exc).__name__})
                continue
            try:
                pc = verify(arrays[lk], ids, m["blank"], n_phones=nph)
                p_complete = pc.get("p_complete") if pc.get("status") == "MEASURED" else None
            except Exception:
                p_complete = None
            rec = {"idx": m["idx"], "bin": m["bin"], "label": label,
                   "status": sc.get("status"), "p_complete": p_complete}
            for k in ("tail_margin", "tail_margin1", "internal_del_llr",
                      "extra_tail_llr", "extra_insert_llr"):
                rec[k] = sc.get(k)
            if label == "DROP_LAST1":
                rec["excised_ms"] = m.get("drop_last1_excised_ms")
            if label == "DROP_LAST2":
                rec["excised_ms"] = m.get("drop_last2_excised_ms")
            recs.append(rec)
    def sel(split, labels, b=None):
        pool = devA if split == "A" else devB
        return [r for r in recs if r["idx"] in pool and r["label"] in labels
                and (b is None or r["bin"] == b) and r.get("status") == "MEASURED"]
    # per-leg AUCs (pos=POS+CTRL vs each defect class), both splits, all bins pooled
    leg_auc = {}
    legdef = {"tail_margin": ("TRUNC_ONLY_30", "DROP_LAST1", "DROP_LAST2", "WRONG_FINAL"),
              "internal_del_llr": ("INTERNAL_OMIT",),
              "extra_tail_llr": ("APPEND_BABBLE", "REPEAT_TAIL"),
              "extra_insert_llr": ("APPEND_BABBLE", "INTERNAL_OMIT")}
    for split in ("A", "B"):
        pos_all = sel(split, POS + CTRL)
        leg_auc[split] = {}
        for leg, dlabs in legdef.items():
            neg = sel(split, dlabs)
            if leg == "tail_margin":
                a = auc([r[leg] for r in pos_all if r.get(leg) is not None],
                        [r[leg] for r in neg if r.get(leg) is not None])
            else:
                a = auc([-r[leg] for r in pos_all if r.get(leg) is not None],
                        [-r[leg] for r in neg if r.get(leg) is not None])
            leg_auc[split][leg] = a
        leg_auc[split]["p_complete_vs_TRUNC"] = auc(
            [r["p_complete"] for r in pos_all if r.get("p_complete") is not None],
            [r["p_complete"] for r in sel(split, ("TRUNC_ONLY_30",)) if r.get("p_complete") is not None])
    # calibrate taus on DEV-A pooled (per-leg thresholds at battery gates, pooled bins):
    # tau_term: max threshold with TRUNC+WRONG_FINAL(>=DROP160 subset) FC<=gate at recall>=0.90
    def fc_rate(split_labels_pos, split_labels_neg, key, tau, ge=True):
        neg = [r for r in split_labels_neg if r.get(key) is not None]
        if not neg: return None
        if ge: return sum(1 for r in neg if r[key] >= tau) / len(neg)
        return sum(1 for r in neg if r[key] <= tau) / len(neg)
    def recall_at(pos, key, tau, ge=True):
        pos = [r for r in pos if r.get(key) is not None]
        if not pos: return None
        if ge: return sum(1 for r in pos if r[key] >= tau) / len(pos)
        return sum(1 for r in pos if r[key] <= tau) / len(pos)
    posA = sel("A", POS)
    tau_term = None
    cands = sorted({r["tail_margin"] for r in posA if r.get("tail_margin") is not None})
    neg_term = sel("A", ("TRUNC_ONLY_30", "WRONG_FINAL")) + \
        [r for r in sel("A", ("DROP_LAST1", "DROP_LAST2")) if (r.get("excised_ms") or 0) >= 160]
    for t in sorted(cands, reverse=True):
        if recall_at(posA, "tail_margin", t) is not None and recall_at(posA, "tail_margin", t) >= 0.90 \
                and fc_rate(None, neg_term, "tail_margin", t) is not None \
                and fc_rate(None, neg_term, "tail_margin", t) <= 0.10:
            tau_term = t; break
    def tau_le(labels, key, gate):
        neg = sel("A", labels); pos = posA
        cands = sorted({r[key] for r in neg + pos if r.get(key) is not None})
        best = None
        for t in cands:
            if recall_at(pos, key, t, ge=False) is not None and recall_at(pos, key, t, ge=False) >= 0.90 \
                    and fc_rate(None, neg, key, t, ge=False) is not None \
                    and fc_rate(None, neg, key, t, ge=False) <= gate:
                best = t; break
        return best
    tau_omit = tau_le(("INTERNAL_OMIT",), "internal_del_llr", 0.10)
    tau_tail = tau_le(("APPEND_BABBLE", "REPEAT_TAIL"), "extra_tail_llr", 0.10)
    tau_insert = tau_le(("APPEND_BABBLE", "INTERNAL_OMIT"), "extra_insert_llr", 0.10)
    taus = {"tau_term": tau_term, "tau_omit": tau_omit,
            "tau_tail": tau_tail, "tau_insert": tau_insert}
    # DEV-B conjunctive tier table (only if all taus feasible on A)
    tiers_B = {}
    if all(v is not None for v in taus.values()):
        for tname, labs in DEFECT_TIERS.items():
            neg = sel("B", labs)
            fc = 0; det = 0
            for r in neg:
                sc = {k: r.get(k) for k in ("tail_margin", "internal_del_llr",
                                            "extra_tail_llr", "extra_insert_llr")}
                sc["status"] = r.get("status")
                v = completeness_verdict(sc, tau_term, tau_omit, tau_tail, tau_insert)
                if v.get("verdict") == "COMPLETE":
                    fc += 1
                det += 1
            tiers_B[tname] = {"false_complete_rate": fc / det if det else None,
                              "n": det, "gate": GATES[tname],
                              "pass": (fc / det <= GATES[tname]) if det else None}
        drop160 = [r for r in sel("B", ("DROP_LAST1", "DROP_LAST2"))
                   if (r.get("excised_ms") or 0) >= 160]
        fc = 0
        for r in drop160:
            sc = {k: r.get(k) for k in ("tail_margin", "internal_del_llr",
                                        "extra_tail_llr", "extra_insert_llr")}
            sc["status"] = r.get("status")
            if completeness_verdict(sc, tau_term, tau_omit, tau_tail, tau_insert).get("verdict") == "COMPLETE":
                fc += 1
        tiers_B["DROP160"] = {"false_complete_rate": fc / len(drop160) if drop160 else None,
                              "n": len(drop160), "gate": 0.10,
                              "pass": (fc / len(drop160) <= 0.10) if drop160 else None}
        posB = sel("B", POS)
        rc = 0
        for r in posB:
            sc = {k: r.get(k) for k in ("tail_margin", "internal_del_llr",
                                        "extra_tail_llr", "extra_insert_llr")}
            sc["status"] = r.get("status")
            if completeness_verdict(sc, tau_term, tau_omit, tau_tail, tau_insert).get("verdict") == "COMPLETE":
                rc += 1
        tiers_B["RECALL_POS"] = {"rate": rc / len(posB) if posB else None, "n": len(posB),
                                 "gate": 0.90, "pass": (rc / len(posB) >= 0.90) if posB else None}
        for lab in CTRL:
            rr = sel("B", (lab,))
            rc = 0
            for r in rr:
                sc = {k: r.get(k) for k in ("tail_margin", "internal_del_llr",
                                            "extra_tail_llr", "extra_insert_llr")}
                sc["status"] = r.get("status")
                if completeness_verdict(sc, tau_term, tau_omit, tau_tail, tau_insert).get("verdict") == "COMPLETE":
                    rc += 1
            tiers_B[lab] = {"complete_rate": rc / len(rr) if rr else None, "n": len(rr),
                            "gate": 0.85, "pass": (rc / len(rr) >= 0.85) if rr else None}
        zero = sel("B", ("ZERO_AUDIO",))
        fcz = 0
        for r in zero:
            sc = {k: r.get(k) for k in ("tail_margin", "internal_del_llr",
                                        "extra_tail_llr", "extra_insert_llr")}
            sc["status"] = r.get("status")
            if completeness_verdict(sc, tau_term, tau_omit, tau_tail, tau_insert).get("verdict") == "COMPLETE":
                fcz += 1
        tiers_B["ZERO_AUDIO"] = {"false_complete_rate": fcz / len(zero) if zero else None,
                                 "n": len(zero), "gate": 0.0, "pass": fcz == 0 if zero else None}
    out = {"taus_DEV_A": taus, "leg_auc": leg_auc, "tiers_DEV_B": tiers_B,
           "n_items_ok": len(ok), "n_devA": len(devA), "n_devB": len(devB),
           "n_recs": len(recs),
           "errors": [r for r in recs if "error" in r][:20]}
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps(out, indent=1)[:4000])


if __name__ == "__main__":
    main()
