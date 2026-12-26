#!/usr/bin/env python3
"""Paired sentence-cluster bootstrap + Manski bounds for ka ejective readouts.

Consumes TWO per-token readout dumps (control arm, e.g. FS0 or parent, and
dose arm) scored on the SAME panel, and emits a verdict JSON against the
PREREG_V2 H1 point/CI gates (lab/vel primary; cor exploratory).

Why this file exists: reviews/20261225_phonetic/ka_readout.py emits only
AGGREGATE rates/Wilson CIs -- no per-token rows -- so the preregistered
paired sentence-cluster bootstrap leg (delta CI-lo >= +.20) is not computable
from its receipts (KA_DOSE_READOUT_V1.md; COMPOSITIONAL_DESIGN.md sec.6).
This tool implements that leg for the sec.6 dump format:

  one JSON row per scored token:
    {item_id, sentence_id, checkpoint, arm, gen_seed, prompt_id,
     place (lab/cor/vel), cls (EJ/ASP/VOI), segment, ctx,
     following_vowel, score, thr, aligned (bool), frames}
  plus one row per UNALIGNED item {item_id, sentence_id, aligned: false,
  reason} so coverage denominators are recomputed from rows.

Required fields (fail closed if absent): sentence_id (or item_id), item_id
(or sentence_id), place, cls, score, thr on aligned rows. Optional fields
(segment, ctx, following_vowel, gen_seed, prompt_id) join the token key when
present in BOTH dumps; field-presence parity between dumps is enforced.

Token key: (sentence_id, item_id, place, cls, segment?, ctx?,
following_vowel?, occ) where occ is the 0-based occurrence index of the
preceding tuple within its dump in file order. The two dumps must have
IDENTICAL aligned token-key sets, identical total/aligned/unaligned sentence
sets, and one frozen threshold per place across both dumps. Any mismatch
exits 2 and writes no verdict (fail closed; never silently drop tokens).

Statistics:
  - Point recall/FA per arm/place/cls (hit = score >= thr).
  - Paired sentence-cluster bootstrap: resample sentences (clusters) with
    replacement, all tokens of a sentence together, both arms identically;
    percentile 95% CI for dose recall, control recall, delta, and FA rates.
    --reps must be >= 2000 (default 10000, COMPOSITIONAL_DESIGN sec.6);
    --seed fixed (default 23) and recorded.
  - Manski bounds reuse the semantics of
    reviews/20261226_macwindow/ka_manski_bounds.py exactly: with item
    coverage cov = aligned sentences / total sentences and density
    multiplier s, m = s*n*(1-cov)/cov unaligned tokens are assumed present;
    lo = k/(n+m), hi = (k+m)/(n+m); delta bounds take independent worst
    cases (lo_dose-hi_ctrl, hi_dose-lo_ctrl). s=1 is headline; s in
    {0.5, 1.5, 2} reported as sensitivity. Without a density assumption the
    bounds are vacuous [0,1] -- recorded agents must not read s=1 as
    assumption-free.
  - Generation-domain AUC (EJ scores vs ASP+VOI scores, Mann-Whitney with
    tie-corrected ranks) is DIAGNOSTIC only. The registered AUC/FA_RTASP/
    FA_TTS legs are frozen measurer-validation quantities (PREREG_V2); they
    are evaluated only if supplied via --measurer JSON, else reported
    NOT_SUPPLIED and the place verdict is INCONCLUSIVE (fail closed), never
    PASS. Manski includes-zero is reported, never gated (PREREG_V2 requires
    bounds reported beside every rate, not bounded away from zero).

Gates (PREREG_V2 sec. H1, per place; copied, none weakened):
  recall leg PASS iff dose recall_EJ >= .40 OR (delta >= +.30 AND CI-lo >= +.20)
  measurer legs (when supplied): FA_RTASP pt <= .05 AND CI-up <= .15;
  FA_TTSplain twin pt <= .10; AUC >= .85.
  Place verdict: FAIL if recall leg fails; INCONCLUSIVE if recall passes but
  any measurer leg is NOT_SUPPLIED; PASS only if recall + all measurer legs
  pass. Coronal rows are computed identically but labelled EXPLORATORY and
  never enter the overall verdict. Overall = lab AND vel conjunctively.

Exit codes: 0 = analysis computed (verdict JSON written; read the verdict,
exit 0 does NOT mean gates pass); 2 = rejected input / usage (fail closed).

usage:
  python3 ka_paired_bootstrap.py CTRL_DUMP.jsonl DOSE_DUMP.jsonl \
      [--out verdict.json] [--reps 10000] [--seed 23] \
      [--measurer measurer.json]
numpy + stdlib only.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PLACES = ("lab", "vel", "cor")
CLASSES = ("EJ", "ASP", "VOI")
SENS = (0.5, 1.0, 1.5, 2.0)
OPTIONAL_KEY_FIELDS = ("segment", "ctx", "following_vowel")
PAIRED_FIELDS = ("gen_seed", "prompt_id")  # must match per token when present
GATE_RECALL_PT = 0.40
GATE_DELTA_PT = 0.30
GATE_DELTA_CI_LO = 0.20
GATE_FA_RTASP_PT = 0.05
GATE_FA_RTASP_CI_UP = 0.15
GATE_FA_TTS_PT = 0.10
GATE_AUC = 0.85


class DumpError(ValueError):
    """Raised on any malformed/mismatched dump (fail closed, exit 2)."""


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _raw_rows(path: Path):
    """Read JSONL rows (or a whole-file JSON list). Fail closed otherwise."""
    text = path.read_text(encoding="utf-8")
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            break  # fall through to whole-file parse below
        if not isinstance(obj, dict):
            raise DumpError(f"{path}: row is not a JSON object: {line[:120]!r}")
        if any(isinstance(obj.get(p), dict) for p in PLACES):
            raise DumpError(
                f"{path}: aggregate ka_readout receipt (per-place rates only); "
                "a per-token dump (COMPOSITIONAL_DESIGN sec.6) is required -- "
                "aggregate JSONs cannot feed the paired bootstrap")
        rows.append(obj)
    else:
        if rows:
            return rows
        raise DumpError(f"{path}: no rows found")
    # Whole-file JSON (list of rows) fallback.
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DumpError(f"{path}: neither JSONL nor JSON list ({exc})") from exc
    if isinstance(obj, dict) and any(p in obj for p in PLACES):
        raise DumpError(
            f"{path}: aggregate ka_readout receipt (per-place rates only); "
            "a per-token dump (COMPOSITIONAL_DESIGN sec.6) is required -- "
            "aggregate JSONs cannot feed the paired bootstrap")
    if not isinstance(obj, list) or not all(isinstance(r, dict) for r in obj):
        raise DumpError(f"{path}: expected a list of per-token row objects")
    return obj


def normalize_dump(path: Path):
    """Split a dump into aligned token rows + item universe. Fail closed."""
    raw = _raw_rows(path)
    aligned, unaligned_sentences = [], set()
    total_sentences = set()
    present_fields = set()
    for i, r in enumerate(raw):
        present_fields.update(r.keys())
        sentence = r.get("sentence_id", r.get("item_id"))
        item = r.get("item_id", r.get("sentence_id"))
        if sentence is None or item is None:
            raise DumpError(f"{path}: row {i} lacks sentence_id/item_id: {r!r}")
        sentence, item = str(sentence), str(item)
        total_sentences.add(sentence)
        is_unaligned = (
            r.get("aligned") is False
            or str(r.get("cls", "")).upper() == "UNALIGNED"
            or r.get("score") is None
        )
        if is_unaligned:
            unaligned_sentences.add(sentence)
            continue
        place, cls = r.get("place"), r.get("cls")
        if place not in PLACES:
            raise DumpError(f"{path}: row {i} bad place {place!r}")
        if cls not in CLASSES:
            raise DumpError(f"{path}: row {i} bad cls {cls!r}")
        if r.get("thr") is None:
            raise DumpError(f"{path}: row {i} (aligned) lacks thr")
        try:
            score, thr = float(r["score"]), float(r["thr"])
        except (TypeError, ValueError) as exc:
            raise DumpError(f"{path}: row {i} non-numeric score/thr") from exc
        row = {
            "sentence_id": sentence,
            "item_id": item,
            "place": place,
            "cls": cls,
            "score": score,
            "thr": thr,
            "hit": bool(score >= thr),
        }
        for f in OPTIONAL_KEY_FIELDS + PAIRED_FIELDS + ("checkpoint", "arm"):
            if r.get(f) is not None:
                row[f] = r[f]
        aligned.append(row)
    if not aligned:
        raise DumpError(f"{path}: zero aligned token rows")
    # Token keys with file-order occurrence index disambiguating repeats.
    counter = Counter()
    for row in aligned:
        base = [row["sentence_id"], row["item_id"], row["place"], row["cls"]]
        for f in OPTIONAL_KEY_FIELDS:
            base.append(str(row[f]) if f in row else None)
        occ = counter[tuple(base)]
        counter[tuple(base)] += 1
        row["key"] = tuple(base) + (occ,)
    aligned_sentences = {r["sentence_id"] for r in aligned}
    # A sentence is unaligned iff it has an unaligned row and no aligned row.
    unaligned_only = unaligned_sentences - aligned_sentences
    meta = {
        "path": str(path),
        "sha256": sha256_file(path),
        "n_rows": len(raw),
        "n_aligned_tokens": len(aligned),
        "total_sentences": sorted(total_sentences),
        "aligned_sentences": sorted(aligned_sentences),
        "unaligned_sentences": sorted(unaligned_only),
        "fields_present": sorted(present_fields),
        "checkpoints": sorted({str(r["checkpoint"]) for r in aligned
                               if "checkpoint" in r}),
    }
    return aligned, meta


def validate_pair(ctrl, ctrl_meta, dose, dose_meta):
    """Fail closed unless both dumps describe the identical paired panel."""
    def mismatch(what, a, b):
        only_c = sorted(set(a) - set(b))[:5]
        only_d = sorted(set(b) - set(a))[:5]
        raise DumpError(
            f"{what} mismatch (fail closed): ctrl-only={only_c} "
            f"dose-only={only_d} |ctrl|={len(a)} |dose|={len(b)}; "
            "dumps must cover the identical panel/tokens")

    for name in ("total_sentences", "aligned_sentences", "unaligned_sentences"):
        if ctrl_meta[name] != dose_meta[name]:
            mismatch(name, ctrl_meta[name], dose_meta[name])
    ctrl_keys = [r["key"] for r in ctrl]
    dose_keys = [r["key"] for r in dose]
    if len(ctrl_keys) != len(set(ctrl_keys)) or len(dose_keys) != len(set(dose_keys)):
        raise DumpError("duplicate token keys within a dump (fail closed)")
    if set(ctrl_keys) != set(dose_keys):
        mismatch("aligned token keys", ctrl_keys, dose_keys)
    dose_map = {r["key"]: r for r in dose}
    # Field-presence parity for optional key/paired fields.
    for f in OPTIONAL_KEY_FIELDS + PAIRED_FIELDS:
        in_c = any(f in r for r in ctrl)
        in_d = any(f in r for r in dose)
        if in_c != in_d:
            raise DumpError(f"field {f!r} present in one dump only (fail closed)")
        if in_c and any((f in r) != (f in dose_map[r["key"]]) for r in ctrl):
            raise DumpError(f"field {f!r} presence differs per token (fail closed)")
    # One frozen threshold per place across both dumps.
    thr_by_place = defaultdict(set)
    for r in ctrl + dose:
        thr_by_place[r["place"]].add(r["thr"])
    for place, thrs in sorted(thr_by_place.items()):
        if len(thrs) > 1:
            raise DumpError(
                f"place {place}: multiple thresholds {sorted(thrs)} across dumps; "
                "probes are frozen -- dumps are not paired (fail closed)")
    # Paired generation conditions must agree per token when recorded.
    for r in ctrl:
        d = dose_map[r["key"]]
        for f in PAIRED_FIELDS:
            if f in r and str(r[f]) != str(d.get(f)):
                raise DumpError(
                    f"token {r['key']}: {f} mismatch ctrl={r[f]!r} "
                    f"dose={d.get(f)!r} (fail closed)")


def per_sentence_counts(ctrl, dose, place, cls):
    """Per-sentence (k_ctrl, k_dose, n) over sentences carrying this cell."""
    agg = {}
    for rows, slot in ((ctrl, 0), (dose, 1)):
        for r in rows:
            if r["place"] != place or r["cls"] != cls:
                continue
            cell = agg.setdefault(r["sentence_id"], [0, 0, 0])
            # n is paired-identical by validation; count from ctrl side only.
            if slot == 0:
                cell[2] += 1
                cell[0] += int(r["hit"])
            else:
                cell[1] += int(r["hit"])
    sentences = sorted(agg)
    kc = np.array([agg[s][0] for s in sentences], dtype=np.float64)
    kd = np.array([agg[s][1] for s in sentences], dtype=np.float64)
    n = np.array([agg[s][2] for s in sentences], dtype=np.float64)
    return sentences, kc, kd, n


def cluster_bootstrap(kc, kd, n, reps, rng):
    """Resample sentences with replacement, paired identically in both arms."""
    s_total = len(n)
    idx = rng.integers(0, s_total, size=(reps, s_total))
    nd = n[idx].sum(axis=1)
    rc = kc[idx].sum(axis=1) / nd
    rd = kd[idx].sum(axis=1) / nd
    return rc, rd, rd - rc


def pct_ci(values):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return [round(float(lo), 6), round(float(hi), 6)]


def manski(k, n, cov, s):
    """ka_manski_bounds.manski semantics: density extrapolation, s*n*(1-cov)/cov."""
    if cov <= 0:
        raise DumpError("coverage <= 0: Manski denominators undefined (fail closed)")
    m = s * n * (1.0 - cov) / cov
    return k / (n + m), (k + m) / (n + m), m


def rank_auc(pos_scores, neg_scores):
    """Mann-Whitney AUC with average ranks for ties; None if degenerate."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return None
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv), dtype=np.float64)
    sorted_vals = allv[order]
    i = 0
    while i < len(sorted_vals):
        j = i
        while j + 1 < len(sorted_vals) and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0  # 1-based average rank
        i = j + 1
    rank_pos = ranks[:len(pos)].sum()
    return float((rank_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def _cell(ctrl, dose, place, cls, cov, reps, rng, sensitivity=False):
    """Point rates + paired cluster CIs + Manski bounds for one cell."""
    sentences, kc, kd, n = per_sentence_counts(ctrl, dose, place, cls)
    kc_t, kd_t, n_t = int(kc.sum()), int(kd.sum()), int(n.sum())
    if n_t == 0:
        return {"k_ctrl": 0, "k_dose": 0, "n": 0, "rate_ctrl": None,
                "rate_dose": None, "ci95_ctrl": None, "ci95_dose": None,
                "delta_pt": None, "delta_ci95": None, "n_clusters": 0,
                "manski": {}}
    rc, rd, delta = cluster_bootstrap(kc, kd, n, reps, rng)
    out = {
        "k_ctrl": kc_t, "k_dose": kd_t, "n": n_t,
        "rate_ctrl": round(kc_t / n_t, 6), "rate_dose": round(kd_t / n_t, 6),
        "ci95_ctrl": pct_ci(rc), "ci95_dose": pct_ci(rd),
        "delta_pt": round((kd_t - kc_t) / n_t, 6),
        "delta_ci95": pct_ci(delta), "n_clusters": len(sentences),
        "manski": {},
    }
    cut = SENS if sensitivity else (1.0,)
    for s in cut:
        lo_c, hi_c, m_c = manski(kc_t, n_t, cov, s)
        lo_d, hi_d, m_d = manski(kd_t, n_t, cov, s)
        dlo, dhi = lo_d - hi_c, hi_d - lo_c  # independent worst cases
        out["manski"][str(s)] = {
            "m_ctrl": round(m_c, 6), "m_dose": round(m_d, 6),
            "ctrl_bounds": [round(lo_c, 6), round(hi_c, 6)],
            "dose_bounds": [round(lo_d, 6), round(hi_d, 6)],
            "delta_bounds": [round(dlo, 6), round(dhi, 6)],
            "delta_includes_zero": bool(dlo <= 0.0 <= dhi),
        }
    return out


def _measurer_leg(meas, place, key, threshold, ci_up_key=None, ci_up_max=None):
    """Return PASS/FAIL/NOT_SUPPLIED for one frozen measurer leg."""
    if not meas or place not in meas or key not in meas[place]:
        return "NOT_SUPPLIED"
    v = float(meas[place][key])
    ok = v <= threshold
    if ci_up_key is not None:
        if ci_up_key not in meas[place]:
            return "NOT_SUPPLIED"
        ok = ok and float(meas[place][ci_up_key]) <= ci_up_max
    return "PASS" if ok else "FAIL"


def analyze_place(ctrl, dose, place, cov, reps, rng, measurer):
    ej = _cell(ctrl, dose, place, "EJ", cov, reps, rng, sensitivity=True)
    asp = _cell(ctrl, dose, place, "ASP", cov, reps, rng)
    voi = _cell(ctrl, dose, place, "VOI", cov, reps, rng)
    auc = {}
    for label, rows in (("ctrl", ctrl), ("dose", dose)):
        pos = [r["score"] for r in rows if r["place"] == place and r["cls"] == "EJ"]
        neg = [r["score"] for r in rows
               if r["place"] == place and r["cls"] in ("ASP", "VOI")]
        v = rank_auc(pos, neg)
        auc[label] = round(v, 6) if v is not None else None
    block = {
        "place": place,
        "exploratory": place == "cor",
        "EJ_recall": ej,
        "ASP_FA_generation_diagnostic": asp,
        "VOI_FA_generation_diagnostic": voi,
        "AUC_generation_diagnostic": auc,
        "note": "generation-domain FA/AUC are diagnostics; registered "
                "FA_RTASP/FA_TTS/AUC legs are frozen measurer-validation "
                "quantities (PREREG_V2), evaluated only via --measurer",
    }
    if ej["n"] == 0 or ej["delta_ci95"] is None:
        block["legs"] = {"recall": "INCONCLUSIVE_NO_TOKENS"}
        block["verdict"] = "INCONCLUSIVE"
        return block
    delta_pt, ci_lo = ej["delta_pt"], ej["delta_ci95"][0]
    recall_pt = ej["rate_dose"] >= GATE_RECALL_PT
    delta_ok = delta_pt >= GATE_DELTA_PT and ci_lo >= GATE_DELTA_CI_LO
    recall_leg = recall_pt or delta_ok
    fa_rtasp = _measurer_leg(measurer, place, "fa_rtasp_pt", GATE_FA_RTASP_PT,
                             "fa_rtasp_ci_up", GATE_FA_RTASP_CI_UP)
    fa_tts = _measurer_leg(measurer, place, "fa_tts_pt", GATE_FA_TTS_PT)
    auc_leg = "NOT_SUPPLIED"
    if measurer and place in measurer and "auc" in measurer[place]:
        auc_leg = "PASS" if float(measurer[place]["auc"]) >= GATE_AUC else "FAIL"
    block["legs"] = {
        "recall_pt_ge_0.40": bool(recall_pt),
        "delta_pt_ge_+0.30": bool(delta_pt >= GATE_DELTA_PT),
        "delta_ci_lo_ge_+0.20": bool(ci_lo >= GATE_DELTA_CI_LO),
        "recall_leg": "PASS" if recall_leg else "FAIL",
        "fa_rtasp_leg": fa_rtasp, "fa_tts_leg": fa_tts, "auc_leg": auc_leg,
    }
    if not recall_leg:
        block["verdict"] = "FAIL"
    elif "NOT_SUPPLIED" in (fa_rtasp, fa_tts, auc_leg):
        block["verdict"] = "INCONCLUSIVE"
    elif "FAIL" in (fa_rtasp, fa_tts, auc_leg):
        block["verdict"] = "FAIL"
    else:
        block["verdict"] = "PASS"
    return block


def overall_verdict(places):
    """lab AND vel conjunctive; cor never enters. FAIL > INCONCLUSIVE > PASS."""
    verdicts = [places[p]["verdict"] for p in ("lab", "vel") if p in places]
    if not verdicts:
        return "INCONCLUSIVE"
    if "FAIL" in verdicts:
        return "FAIL"
    if "INCONCLUSIVE" in verdicts:
        return "INCONCLUSIVE"
    return "PASS"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ctrl", help="control-arm per-token dump (JSONL)")
    ap.add_argument("dose", help="dose-arm per-token dump (JSONL), same panel")
    ap.add_argument("--out", help="verdict JSON path (default: stdout only)")
    ap.add_argument("--reps", type=int, default=10000,
                    help="bootstrap replicates, >= 2000 (default 10000)")
    ap.add_argument("--seed", type=int, default=23,
                    help="bootstrap RNG seed, fixed and recorded (default 23)")
    ap.add_argument("--measurer",
                    help="frozen measurer-validation JSON: {place: "
                         "{fa_rtasp_pt, fa_rtasp_ci_up, fa_tts_pt, auc}}")
    ap.add_argument("--places", default="lab,vel,cor",
                    help="comma list subset of lab,vel,cor (default all)")
    args = ap.parse_args(argv)
    if args.reps < 2000:
        print(f"error: --reps {args.reps} < 2000 minimum (fail closed)",
              file=sys.stderr)
        return 2
    places = [p.strip() for p in args.places.split(",") if p.strip()]
    if not places or any(p not in PLACES for p in places):
        print(f"error: bad --places {args.places!r}", file=sys.stderr)
        return 2
    try:
        ctrl, ctrl_meta = normalize_dump(Path(args.ctrl))
        dose, dose_meta = normalize_dump(Path(args.dose))
        validate_pair(ctrl, ctrl_meta, dose, dose_meta)
        cov = (len(ctrl_meta["aligned_sentences"])
               / len(ctrl_meta["total_sentences"]))
        measurer = None
        if args.measurer:
            measurer = json.loads(Path(args.measurer).read_text())
        rng = np.random.default_rng(args.seed)
        blocks = {p: analyze_place(ctrl, dose, p, cov, args.reps, rng, measurer)
                  for p in places}
    except DumpError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    pair_counts = {
        f"{p}/{c}": sum(1 for r in ctrl if r["place"] == p and r["cls"] == c)
        for p in PLACES for c in CLASSES
    }
    verdict = {
        "schema": "upb-ka-paired-bootstrap/1",
        "gates_source": "reviews/20261225_phonetic/PREREG_V2.md sec. H1 "
                        "(lab/vel primary; cor exploratory)",
        "params": {"reps": args.reps, "seed": args.seed,
                   "manski_sensitivity": list(SENS), "cov": round(cov, 6)},
        "ctrl_dump": ctrl_meta, "dose_dump": dose_meta,
        "paired_token_counts_ctrl_eq_dose": pair_counts,
        "places": blocks,
        "overall_verdict_lab_vel": overall_verdict(blocks),
        "limitations": [
            "Manski bounds assume unaligned items carry tokens at s x the "
            "aligned per-item density (ka_manski_bounds.py semantics); "
            "assumption-free bounds are vacuous [0,1]",
            "delta Manski bounds use independent worst cases per arm "
            "(conservative; unaligned items are the same items in both arms)",
            "generation-domain FA/AUC are diagnostics, not the frozen "
            "measurer-validation legs; without --measurer the place verdict "
            "cannot PASS (fail closed)",
            "coronal is exploratory (codec-tier measurer below gates) and "
            "never enters the overall verdict",
            "Wilson/Fisher token-level statistics are not computed here; "
            "the registered leg is this paired cluster bootstrap",
        ],
    }
    text = json.dumps(verdict, indent=1, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
