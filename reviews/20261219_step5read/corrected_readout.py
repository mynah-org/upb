#!/usr/bin/env python3
"""Corrected re-evaluation of step-4/step-5 retention legs (review F1-F3).

Registered Q3 forms (Neon #11, adopted SUPERVISED_TRACK §56/§58):
- Pooled dPER: paired UNIT-level bootstrap B=20000, seed 20261219.
- 5% winsorized paired mean-utt dPER: paired item (unit) diffs winsorized
  at their own 5th/95th percentiles INSIDE each bootstrap resample.
Gate per form: point <= +0.015 AND CI-upper <= +0.020 (unchanged).
Percentile: Type-7 linear interpolation at idx=p*(n-1) (Neon #14 Q4(iii),
pinned symmetric; supersedes the v1 ceil nearest-rank after review).
PV scope: VALID languages only (base doc valid_languages), units are
(lang, filename) with seed replicates averaged for diffs and pooled by
rows for the pooled form; macro-valid stratified reported secondarily
(trim precedent analyze_trim17pread.py macro_paired).
usage: corrected_readout.py NC1_ROOT FILES_DIR OUT.json
FILES_DIR holds step4_*.json (arm), parent_*.json, arfs0.json as in
step4_readout.py. CPU-only, pure python; fail-closed on duplicate keys.
"""
import collections
import hashlib
import json
import math
import random
import statistics
import sys
from pathlib import Path

BOOT = 20000
SEED = 20261219
NC1 = Path(sys.argv[1])
FILES = Path(sys.argv[2])
OUT = Path(sys.argv[3])

ARM_FILES = {
    "ARM_DE": FILES / "step4_de.json",
    "ARM_ES": FILES / "step4_es.json",
    "ARM_PT": FILES / "step4_pt.json",
    "ARM_AR": FILES / "step4_ar.json",
    "ARM_PV500": FILES / "step4_pv500.json",
    "PARENT_DE": FILES / "parent_de.json",
    "PARENT_ES": FILES / "parent_es.json",
    "PARENT_PT": FILES / "parent_pt.json",
    "PARENT_PV500": FILES / "parent_pv500.json",
    "ARFS0_AR": FILES / "arfs0.json",
    "ANCHOR_DE": NC1 / "DEACQ-S23E500-EMA/DEACQ-S23E500-EMA_preserve/recognition.json",
    "ANCHOR_PV": NC1 / "DEACQ-S23PV500-EMA/DEACQ-S23PV500-EMA_preserve/recognition.json",
    "ANCHOR_ES": NC1 / "SEQTRIM-S23ES-EMA/SEQTRIM-S23ES-EMA_preserve/recognition.json",
}


def load(p):
    raw = Path(p).read_bytes()
    return json.loads(raw.decode()), hashlib.sha256(raw).hexdigest()


def per(i):
    return i["edits"] / i["ref_len"] if i.get("ref_len") else None


def key(i):
    return (str(i["language"]), str(i["filename"]), str(i.get("seed")))


def pct(vals, p):
    s = sorted(vals)
    if not s:
        return float("nan")
    if len(s) == 1:
        return s[0]
    idx = p * (len(s) - 1)
    lo = int(math.floor(idx))
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def winsor_mean(d):
    if not d:
        return None
    lo, hi = pct(d, 0.05), pct(d, 0.95)
    return statistics.fmean(min(max(x, lo), hi) for x in d)


def boot_sorted(vals):
    vals = sorted(vals)
    n = len(vals)
    return [vals[int(0.025 * (n - 1))], vals[int(0.975 * (n - 1))]]


def gate(pt, ci):
    return bool(pt is not None and ci and ci[1] is not None and pt <= 0.015 and ci[1] <= 0.020)


def index_items(doc):
    out = {}
    for i in doc["items"]:
        if per(i) is None:
            continue
        k = key(i)
        if k in out:
            raise ValueError(f"duplicate key {k} in doc")
        out[k] = i
    return out


def winsor_q3(diffs, rng):
    """Registered Q3 winsor form on paired diffs (items or units)."""
    pt = winsor_mean(diffs)
    n = len(diffs)
    boot = []
    for _ in range(BOOT):
        samp = [diffs[rng.randrange(n)] for _ in range(n)]
        boot.append(winsor_mean(samp))
    ci = boot_sorted(boot)
    return pt, ci, gate(pt, ci)


def pooled_form(rows_a, rows_b, rng):
    """rows: lists of (edits, ref_len, unit). Unit-level paired bootstrap."""
    if not rows_a or not rows_b:
        raise SystemExit("FAILED: empty row set (fail-closed, no verdict)")
    units = sorted({u for _, _, u in rows_a} & {u for _, _, u in rows_b})
    if not units:
        raise SystemExit("FAILED: empty common unit set (fail-closed, no verdict)")
    by_a = collections.defaultdict(list)
    by_b = collections.defaultdict(list)
    for e, r, u in rows_a:
        by_a[u].append((e, r))
    for e, r, u in rows_b:
        by_b[u].append((e, r))
    sa = [(sum(e for e, _ in by_a[u]), sum(r for _, r in by_a[u])) for u in units]
    sb = [(sum(e for e, _ in by_b[u]), sum(r for _, r in by_b[u])) for u in units]
    pt = (sum(e for e, _ in sa) / sum(r for _, r in sa)
          - sum(e for e, _ in sb) / sum(r for _, r in sb))
    boot = []
    m = len(units)
    for _ in range(BOOT):
        idx = [rng.randrange(m) for _ in range(m)]
        boot.append(sum(sa[j][0] for j in idx) / sum(sa[j][1] for j in idx)
                    - sum(sb[j][0] for j in idx) / sum(sb[j][1] for j in idx))
    ci = boot_sorted(boot)
    return pt, ci, gate(pt, ci), m


def contrast_single(doc_a, doc_b, rng):
    A, B = index_items(doc_a), index_items(doc_b)
    common = sorted(set(A) & set(B))
    rows_a = [(A[k]["edits"], A[k]["ref_len"], k) for k in common]
    rows_b = [(B[k]["edits"], B[k]["ref_len"], k) for k in common]
    ppt, pci, pgate, _ = pooled_form(rows_a, rows_b, rng)
    diffs = [per(A[k]) - per(B[k]) for k in common]
    wpt, wci, wgate = winsor_q3(diffs, rng)
    return {
        "n_common": len(common),
        "pooled_delta": ppt, "pooled_ci95": pci, "pooled_gate": pgate,
        "winsorQ3_delta": wpt, "winsorQ3_ci95": wci, "winsorQ3_gate": wgate,
        "dual_gate_Q3": bool(pgate and wgate),
        "meanutt_delta": statistics.fmean(diffs),
    }


def unit_diffs(doc_a, doc_b, valid_langs):
    def units(doc):
        idx = index_items(doc)
        acc = collections.defaultdict(list)
        for (lang, fn, seed), i in idx.items():
            if lang in valid_langs:
                acc[(lang, fn)].append(per(i))
        return {u: statistics.fmean(v) for u, v in acc.items()}
    ua, ub = units(doc_a), units(doc_b)
    common = sorted(set(ua) & set(ub))
    return common, [ua[u] - ub[u] for u in common], ua, ub


def contrast_pv(doc_a, doc_b, rng):
    # Neon #14 Q4(iv): strict fail-closed seed-matched contract.
    va = doc_a.get("valid_languages") or {}
    vb = doc_b.get("valid_languages") or {}
    if va != vb:
        raise SystemExit("FAILED: valid_languages mismatch between docs (fail-closed)")
    vl = {l for l, v in vb.items() if v}
    A, B = index_items(doc_a), index_items(doc_b)
    keys_a = {k for k in A if k[0] in vl}
    keys_b = {k for k in B if k[0] in vl}
    if keys_a != keys_b:
        raise SystemExit(
            f"FAILED: PV seed-set mismatch valid langs (only_a={len(keys_a - keys_b)}, "
            f"only_b={len(keys_b - keys_a)}; fail-closed per Q4(iv))")
    def unit_rows(idx):
        acc = collections.defaultdict(list)
        for k, i in idx.items():
            if k[0] in vl:
                acc[(k[0], k[1])].append(i)
        return [(statistics.fmean(i["edits"] for i in v),
                 statistics.fmean(i["ref_len"] for i in v), u)
                for u, v in sorted(acc.items())]
    rows_a = unit_rows(A)
    rows_b = unit_rows(B)
    ppt, pci, pgate, n_units = pooled_form(rows_a, rows_b, rng)
    common, diffs, ua, ub = unit_diffs(doc_a, doc_b, vl)
    wpt, wci, wgate = winsor_q3(diffs, rng)
    # macro-valid stratified (precedent; reported, gate shown for reference)
    langs = sorted({u[0] for u in common})
    per_lang = {l: [ua[u] - ub[u] for u in common if u[0] == l] for l in langs}
    mpt = statistics.fmean([statistics.fmean(v) for v in per_lang.values()])
    boots = []
    for _ in range(BOOT):
        boots.append(statistics.fmean([
            sum(ds[rng.randrange(len(ds))] for _ in range(len(ds))) / len(ds)
            for ds in per_lang.values()]))
    mci = boot_sorted(boots)
    return {
        "valid_languages": sorted(vl), "n_units_common": len(common),
        "pooled_valid_delta": ppt, "pooled_valid_ci95": pci, "pooled_valid_gate": pgate,
        "winsorQ3_valid_delta": wpt, "winsorQ3_valid_ci95": wci, "winsorQ3_valid_gate": wgate,
        "dual_gate_Q3_valid": bool(pgate and wgate),
        "macro_valid_delta": mpt, "macro_valid_ci95": mci,
        "macro_valid_gate": gate(mpt, mci),
        "per_lang_delta": {l: statistics.fmean(v) for l, v in per_lang.items()},
    }


def agg_ar(doc):
    its = [i for i in doc["items"] if per(i) is not None]
    return {
        "n": len(its),
        "pooled": sum(i["edits"] for i in its) / sum(i["ref_len"] for i in its),
        "mean_utt": statistics.fmean(per(i) for i in its),
    }


def main():
    rng = random.Random(SEED)
    docs, shas = {}, {}
    for name, p in ARM_FILES.items():
        docs[name], shas[name] = load(p)
    out = {"arms_sha256": shas, "contrasts": {}, "agg": {}}
    singles = [
        ("DE_vs_PARENT", "ARM_DE", "PARENT_DE"),
        ("ES_vs_PARENT", "ARM_ES", "PARENT_ES"),
        ("PT_vs_PARENT", "ARM_PT", "PARENT_PT"),
        ("DE_vs_ANCHOR_DEACQ", "ARM_DE", "ANCHOR_DE"),
        ("ES_vs_ANCHOR_SEQTRIM", "ARM_ES", "ANCHOR_ES"),
    ]
    for label, a, b in singles:
        out["contrasts"][label] = contrast_single(docs[a], docs[b], rng)
    out["contrasts"]["PV_vs_PARENT"] = contrast_pv(docs["ARM_PV500"], docs["PARENT_PV500"], rng)
    out["contrasts"]["PV_vs_ANCHOR_DEACQ"] = contrast_pv(docs["ARM_PV500"], docs["ANCHOR_PV"], rng)
    ar = contrast_single(docs["ARM_AR"], docs["ARFS0_AR"], rng)
    out["agg"]["ARM_AR"] = agg_ar(docs["ARM_AR"])
    out["agg"]["ARFS0_AR"] = agg_ar(docs["ARFS0_AR"])
    # §58 AR criterion computed in code (REVIEW F5 / Neon #14): floor from
    # step-4 arflr record (pooled 0.265 / mean-utt 0.272 on the same 60-row
    # panel; subset identity NOT independently verified — see REPORT §7).
    if out["agg"]["ARM_AR"]["n"] != 60 or out["agg"]["ARFS0_AR"]["n"] != 60:
        raise SystemExit("FAILED: AR panel n != 60 (fail-closed)")
    ar.pop("dual_gate_Q3", None)
    ar["ar_criterion"] = {
        "floor_pooled": 0.265, "floor_meanutt": 0.272,
        "bound_pooled": 0.315, "bound_meanutt": 0.322,
        "pooled_le_bound": bool(out["agg"]["ARM_AR"]["pooled"] <= 0.315),
        "meanutt_le_bound": bool(out["agg"]["ARM_AR"]["mean_utt"] <= 0.322),
        "paired_lt0": bool(ar["pooled_ci95"][1] < 0),
    }
    ar["ar_criterion"]["pass"] = bool(
        ar["ar_criterion"]["pooled_le_bound"]
        and ar["ar_criterion"]["meanutt_le_bound"]
        and ar["ar_criterion"]["paired_lt0"])
    out["contrasts"]["AR_vs_ARFS0"] = ar
    out["notes"] = (
        "Corrected re-evaluation (REVIEW F1-F3): winsor leg = Q3 form "
        "(diffs winsorized inside each resample); PV = valid-only, unit-level. "
        "Pooled points unchanged vs step4_readout (common-set identity asserted "
        "by construction); pooled CIs unit-level."
    )
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out["contrasts"], indent=1))
    print("AGG", out["agg"])


if __name__ == "__main__":
    main()
