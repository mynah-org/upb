#!/usr/bin/env python3
"""Track C A2 readout (worker-side, CPU): LOPO steering cells C1/C2/C3/C9 at the A2 segment-final anchor (SUPERVISED_TRACK sec.68). Clone of readout_a3.py with A2 cell table/dirs and the sec.68 decision embedded; frozen A3 readout untouched.

Clone of reviews/20261222_a3impl/readout_a3.py (frozen A3 readout,
unchanged) with sec.68 adaptations only:
- Cell roots globbed as ``A2-C*/**/patch_run.json``, CELL_DIMS limited
  to the A2 set {C1 tgt a1.0, C2 tgt a0.5, C3 wrong a1.0, C9 tgt a0.0}
  at L12 (build_a2.py naming ``A2-{cell}-L{layer}-a{alpha}``); unknown,
  mismatched or duplicate dirs are recorded skips, never guessed.
- Scratch namespace a2_* (no cache collision with the A3 readout).
- Extraction (frozen atilde legs, exporter subprocess, per-pair
  results structure) identical to readout_a3.py.
- Embedded decision is decide_a2 below (SUPERVISED_TRACK sec.68),
  reusing frozen a3_decide conventions; a failure records a
  fail-closed INCONCLUSIVE instead of losing the readout.

usage: readout_a2.py PAIRS CAPTURE_DIR SWEEP_ROOT R1_PREFIX R1_EXTRACT \
       EXPORTER_DIR STIT_SRC OUT.json
"""
import glob  # noqa: F401  (kept for parity with readout_gate0a.py)
import json
import re
import subprocess
import sys
from pathlib import Path

# Canonical cell -> (layer, alpha), transcribed from build_a3.py CELLS
# (reviews/20261222_a3impl/build_a3.py:36-49; out_run naming at :88).
CELL_DIMS = {
    "C1": (12, 1.0), "C2": (12, 0.5), "C3": (12, 1.0), "C9": (12, 0.0),
}
_DIR_RE = re.compile(r"^A2-(C\d+)-L(\d+)-a([0-9]*\.?[0-9]+)$")


def parse_cell_dir(name):
    """Dirname -> (cell, layer, alpha) by syntax only, or None."""
    m = _DIR_RE.match(name or "")
    if not m:
        return None
    return m.group(1), int(m.group(2)), float(m.group(3))


def expected_cell_dir(name):
    """Dirname -> canonical cell id iff syntax AND the locked (layer,
    alpha) in CELL_DIMS match exactly; otherwise None (fail closed)."""
    parsed = parse_cell_dir(name)
    if parsed is None:
        return None
    cell, layer, alpha = parsed
    if CELL_DIMS.get(cell) != (layer, alpha):
        return None
    return cell


def _skip_reason(name, kept_dirs):
    parsed = parse_cell_dir(name)
    if parsed is None:
        return "unrecognised_cell_dirname"
    cell, layer, alpha = parsed
    if cell not in CELL_DIMS:
        return f"unknown_cell:{cell}"
    if CELL_DIMS[cell] != (layer, alpha):
        exp_layer, exp_alpha = CELL_DIMS[cell]
        return (f"layer_alpha_mismatch:{cell}:got_L{layer}-a{alpha}"
                f":expected_L{exp_layer}-a{exp_alpha}")
    return f"duplicate_cell:{cell}:kept={kept_dirs[cell]}"


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 8:
        print(__doc__, file=sys.stderr)
        return 2
    import hashlib

    import numpy as np

    pairs_p, cap_dir, sweep_root = Path(argv[0]), Path(argv[1]), Path(argv[2])
    r1_prefix, r1_extract = argv[3], argv[4]
    exporter_dir, stit_src, out_p = Path(argv[5]), argv[6], Path(argv[7])
    sys.path.insert(0, str(exporter_dir))
    import feat_candidates as F  # noqa: E402
    import probe_fit as PF  # noqa: E402

    pairs = [json.loads(l) for l in open(pairs_p, encoding="utf-8") if l.strip()]
    by_fn = {r["filename"]: r for r in pairs}
    bases = sorted({r["filename"][: -len("__base")] for r in pairs if r["filename"].endswith("__base")})
    assert bases, "no pairs in panel"

    def one_wav(d, pat):
        hits = sorted(Path(d).glob(pat))
        assert len(hits) == 1, (d, pat, hits)
        return str(hits[0])

    # clean capture-run frames per filename (integrity reference), when present
    clean_frames = {}
    cap_results = cap_dir / "evaluator/results.json"
    if cap_results.exists():
        doc = json.loads(cap_results.read_text())
        for row in doc.get("rows", []):
            if row.get("filename") and row.get("frames") is not None:
                clean_frames[str(row["filename"])] = int(row["frames"])

    rows, cell_info = [], {}
    skipped_cell_dirs = []
    skipped_nonpatched_items = 0
    kept_dirs = {}
    for base in bases:
        for suffix in ("__base", "__replace_nasal"):
            src = by_fn[base + suffix]
            rows.append({"filename": src["filename"],
                         "audio": one_wav(cap_dir / "evaluator/wav", f"*__{base}{suffix}__s11.wav"),
                         "ipa": src["ipa"], "language": "pt",
                         "speaker": src.get("speaker", "pt")})
    prs = sorted(sweep_root.glob("A2-C*/**/patch_run.json"))
    for pr in prs:
        dirname = pr.parent.name  # cell root, e.g. A2-C1-L12-a1.0
        cell = expected_cell_dir(dirname)
        if cell is None or cell in kept_dirs:
            reason = _skip_reason(dirname, kept_dirs)
            print("SKIP cell dir:", dirname, reason, pr, flush=True)
            skipped_cell_dirs.append({"path": str(pr), "dir": dirname, "reason": reason})
            continue
        kept_dirs[cell] = dirname
        run = json.loads(pr.read_text())
        for it in run.get("items", []):
            if it.get("mode") != "patched":
                skipped_nonpatched_items += 1
                continue
            fn = it.get("filename")
            src = by_fn.get(fn, {})
            key = f"{cell}::{fn}"
            info = {"target_filename": fn, "patch_status": it.get("patch_status"),
                    "live_steps": it.get("live_steps"), "frames": it.get("frames"),
                    "clean_frames": clean_frames.get(fn), "run_status": run.get("status"),
                    "cell": cell, "cell_dir": dirname}
            cell_info[key] = info
            try:
                wav = one_wav(pr.parent / "evaluator/wav", f"*__{fn}__s11.wav")
            except AssertionError as ex:
                print("SKIP cell item without single wav:", key, ex)
                info["skipped_no_wav"] = True
                continue
            rows.append({"filename": key, "audio": wav,
                         "ipa": src.get("ipa", ""), "language": "pt",
                         "speaker": src.get("speaker", "pt")})

    panel_text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    scratch = Path("/tmp/a2_readout_" + hashlib.sha256(panel_text.encode()).hexdigest()[:12])
    scratch.mkdir(exist_ok=True)
    panel_p = scratch / "a2_panel.jsonl"
    panel_p.write_text(panel_text)
    prefix = str(scratch / "a2_hidden")
    if not Path(prefix + "_meta.jsonl").exists():
        cmd = [sys.executable, str(exporter_dir / "pt_hidden_export.py"), str(panel_p), prefix,
               "--exporter-dir", str(exporter_dir), "--stit-src", stit_src]
        print("export:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    else:
        print("export reused:", prefix, flush=True)

    g_meta, g_span, g_win, g_layers = PF.load(prefix)
    r1_meta, r1_span, r1_win, r1_layers = PF.load(r1_prefix)
    assert g_layers == r1_layers
    li = {L: i for i, L in enumerate(g_layers)}
    POS, NEG = F.CELLS["atilde"]

    def fit_leg(pool_r1, L, rel):
        rp = np.array([str(m["sym"]).replace("ː", "") == POS for m in r1_meta])
        rn = np.array([str(m["sym"]).replace("ː", "") == NEG for m in r1_meta])
        fit = PF.fit_lda(pool_r1[rp], pool_r1[rn], rel)
        t = PF.best_threshold(list(PF.score(pool_r1[rp], fit)), list(PF.score(pool_r1[rn], fit)))
        return fit, float(t)

    legs = {}
    for tag, poolname, L, rel in (("frozen", "win", 10, 1.0), ("primary", "span", 12, 0.1)):
        pool_r1 = (r1_win if poolname == "win" else r1_span)[:, li[L], :]
        pool_g = (g_win if poolname == "win" else g_span)[:, li[L], :]
        fit, t = fit_leg(pool_r1, L, rel)
        legs[tag] = {"threshold": t, "scores": PF.score(pool_g, fit)}

    rows_by_key = {}
    for line in open(prefix + ".jsonl", encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            rows_by_key[(str(r.get("filename")), int(r.get("j")))] = r

    def post_value(r):
        if r is None:
            return None
        fv = F.features(r, "atilde")
        return None if fv is None else fv["f5_diph_pair_twin"]

    fp, fn_ = [], []
    for line in open(r1_extract, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        sym = str(r.get("sym", "")).replace("ː", "")
        if sym not in (POS, NEG):
            continue
        v = post_value(r)
        if v is not None:
            (fp if sym == POS else fn_).append(v)
    post_t = F.best_threshold(fp, fn_)

    target_j = {}
    for base in bases:
        js = sorted(set(m["j"] for m in g_meta if m["filename"] == base + "__replace_nasal" and m.get("kind") == "marked"))
        assert js, (base, js)
        target_j[base] = js

    score_by_key = {tag: {(str(m["filename"]), int(m["j"])): float(legs[tag]["scores"][i])
                          for i, m in enumerate(g_meta)} for tag in legs}

    def token_call(fn, j):
        r = rows_by_key.get((fn, j))
        out = {"filename": fn, "j": j, "status": (r or {}).get("status")}
        for tag in ("frozen", "primary"):
            s = score_by_key[tag].get((fn, j))
            out[f"probe_{tag}_score"] = s
            out[f"probe_{tag}_nasal"] = None if s is None else bool(s >= legs[tag]["threshold"])
        v = post_value(r)
        out["posterior_f5"] = v
        out["posterior_nasal"] = None if v is None else bool(v >= post_t)
        return out

    def summarize(calls):
        summ = {}
        for leg in ("probe_frozen_nasal", "probe_primary_nasal", "posterior_nasal"):
            vals = [c.get(leg) for c in calls]
            summ[leg] = {"n_nasal": sum(1 for v in vals if v), "n": sum(1 for v in vals if v is not None)}
        for leg in ("probe_frozen_score", "probe_primary_score", "posterior_f5"):
            vals = [c.get(leg) for c in calls if c.get(leg) is not None]
            summ[leg + "_vals"] = vals
        return summ

    def base_of(info):
        tf = str(info.get("target_filename") or "")
        for suf in ("__replace_nasal", "__base"):
            if tf.endswith(suf):
                return tf[: -len(suf)]
        return None

    results = {"thresholds": {"probe_frozen": legs["frozen"]["threshold"],
                              "probe_primary": legs["primary"]["threshold"],
                              "posterior_f5": float(post_t)},
               "skipped_cell_dirs": skipped_cell_dirs,
               "skipped_nonpatched_items": skipped_nonpatched_items,
               "pairs": {}}
    for base in bases:
        js = target_j[base]
        entry = {"target_js": js,
                 "clean_host": [token_call(base + "__base", j) for j in js],
                 "clean_mod": [token_call(base + "__replace_nasal", j) for j in js],
                 "cells": {}}
        for key, info in sorted(cell_info.items()):
            cell, _, fn = key.partition("::")
            if base_of(info) != base:
                continue
            calls = [token_call(key, j) for j in js]
            c = {"tokens": calls, "summary": summarize(calls)}
            c.update(info)
            entry["cells"][cell] = c
        results["pairs"][base] = entry

    # Embedded sec.68 decision. A failure here must not lose the readout
    # itself: record a fail-closed INCONCLUSIVE decision instead.
    try:
        results["a2_decision"] = decide_a2(results)
    except Exception as ex:  # noqa: BLE001 - recorded, not swallowed silently
        print("A2 DECISION SKIPPED (recorded):", repr(ex), flush=True)
        results["a2_decision"] = {"verdict": "INCONCLUSIVE",
                                  "reasons": [f"a2_decide_failed:{ex!r}"]}

    out_p.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: results[k] for k in ("thresholds",)}, indent=1))
    print("pairs:", len(results["pairs"]), "cell items:", len(cell_info),
          "skipped_cell_dirs:", len(skipped_cell_dirs))
    print("a2 verdict:", results["a2_decision"].get("verdict"),
          results["a2_decision"].get("reasons"))
    return 0


def decide_a2(results, *, seed=20261222, n_bootstrap=2000):
    """Sec.68 decision over the readout results dict (pure; reuses the
    frozen a3_decide token-mean/median/bootstrap conventions).

    Per-pair delta d(cell) = token-mean(probe_frozen_score, ok tokens)
    minus own clean_host token-mean, cap-frame items (frames >=
    CAP_FRAMES) excluded and counted. SUPPORTED-directional iff
    median d(C1) >= 0.25 x median clean gap AND specificity
    S = median[d(C1)-d(C3)] bootstrap CI95 lower bound > 0 AND
    median d(C2) <= median d(C1). NEGATIVE-A2-form iff median d(C1)
    below the floor with its CI95 entirely below the floor. C9
    identity (every usable per-pair delta exactly 0.0) is a machinery
    prerequisite: failure voids the batch (INCONCLUSIVE, never PASS).
    """
    import math
    import random as _random
    from collections import Counter

    # Locate the repo root by walking up from this file (the worker copy
    # lives in /tmp, where parents[2] does not exist); fall back to cwd.
    _found = None
    for _up in Path(__file__).resolve().parents:
        if (_up / "experiments" / "prosody" / "a3_decide.py").exists():
            _found = _up
            break
    if _found is None and (Path.cwd() / "experiments" / "prosody" / "a3_decide.py").exists():
        _found = Path.cwd()
    if _found is not None:
        sys.path.insert(0, str(_found))
    from experiments.prosody import a3_decide as D

    pairs = results.get("pairs") if isinstance(results, dict) else None
    report = {"verdict": "INCONCLUSIVE", "reasons": [], "n_pairs": 0,
              "clean_gap_median": None, "floor_25pct": None,
              "cells_median": {}, "specificity_S": None, "specificity_ci95": None,
              "c1_ci95": None, "c9_identity": {"exact_zero": None, "n": 0,
                                                "max_abs_delta": None},
              "cap_excluded": {}, "per_pair_deltas": {}}
    if not isinstance(pairs, dict) or not pairs:
        report["reasons"].append("missing_or_malformed_pairs")
        return report
    report["n_pairs"] = len(pairs)
    gaps, per_pair = {}, {}
    cap_excl = Counter()
    for pair in sorted(pairs, key=str):
        entry = pairs[pair] if isinstance(pairs[pair], dict) else {}
        ch = D._pair_mean(entry.get("clean_host"))
        cm = D._pair_mean(entry.get("clean_mod"))
        if ch is not None and cm is not None:
            gaps[pair] = cm - ch
        deltas = {}
        cells = entry.get("cells") if isinstance(entry.get("cells"), dict) else {}
        for cell in ("C1", "C2", "C3", "C9"):
            centry = cells.get(cell)
            if not isinstance(centry, dict):
                deltas[cell] = None
                continue
            frames = centry.get("frames")
            if (isinstance(frames, (int, float)) and not isinstance(frames, bool)
                    and math.isfinite(float(frames)) and float(frames) >= D.CAP_FRAMES):
                cap_excl[cell] += 1
                deltas[cell] = None
                continue
            cmean = D._pair_mean(centry.get("tokens"))
            deltas[cell] = (cmean - ch) if cmean is not None and ch is not None else None
        per_pair[pair] = deltas
    report["per_pair_deltas"] = per_pair
    report["cap_excluded"] = dict(cap_excl)
    gap_med = D._median(gaps.values())
    report["clean_gap_median"] = gap_med
    floor = (0.25 * gap_med) if gap_med is not None else None
    report["floor_25pct"] = floor

    def med_cell(c):
        return D._median([d[c] for d in per_pair.values() if d.get(c) is not None])

    meds = {c: med_cell(c) for c in ("C1", "C2", "C3", "C9")}
    report["cells_median"] = meds
    c9_vals = [d["C9"] for d in per_pair.values() if d.get("C9") is not None]
    # F7 strengthening: identity is per-token, not only token-mean —
    # matched-j probe_frozen_score lists (ok tokens) must be identical
    # to clean_host for every pair with a usable C9 cell.
    def _tok_list(tokens):
        out = []
        for t in tokens or []:
            s = D._token_score(t)
            if s is not None and isinstance(t, dict) and "j" in t:
                out.append((t["j"], s))
        return sorted(out)

    c9_token_exact = True
    for pair in sorted(pairs, key=str):
        entry = pairs[pair] if isinstance(pairs[pair], dict) else {}
        centry = (entry.get("cells") or {}).get("C9")
        if not isinstance(centry, dict):
            continue
        if per_pair[pair].get("C9") is None:
            continue  # cap-excluded/unusable: mean gate already excludes it
        if _tok_list(centry.get("tokens")) != _tok_list(entry.get("clean_host")):
            c9_token_exact = False
    report["c9_identity"] = {
        "exact_zero": bool(c9_vals) and all(v == 0.0 for v in c9_vals) and c9_token_exact,
        "token_exact": c9_token_exact,
        "n": len(c9_vals),
        "max_abs_delta": max((abs(v) for v in c9_vals), default=None)}
    s_vals = [d["C1"] - d["C3"] for d in per_pair.values()
              if d.get("C1") is not None and d.get("C3") is not None]
    report["specificity_S"] = D._median(s_vals)
    report["specificity_ci95"] = D._bootstrap_ci(s_vals, _random.Random(seed), n_bootstrap)
    report["c1_ci95"] = D._bootstrap_ci(
        [d["C1"] for d in per_pair.values() if d.get("C1") is not None],
        _random.Random(seed), n_bootstrap)
    reasons = report["reasons"]
    if not report["c9_identity"]["exact_zero"]:
        reasons.append("c9_identity_not_exact_voids_batch")
        return report
    if meds["C1"] is None or floor is None or gap_med is None:
        reasons.append("primary_unavailable")
        return report
    s_ci = report["specificity_ci95"]
    if (meds["C1"] >= floor and s_ci is not None and s_ci[0] > 0
            and meds["C2"] is not None and meds["C2"] <= meds["C1"]):
        report["verdict"] = "SUPPORTED-directional"
        reasons.append("sec68_primary_specificity_dose_pass")
        return report
    c1_ci = report["c1_ci95"]
    if meds["C1"] < floor and c1_ci is not None and c1_ci[1] < floor:
        report["verdict"] = "NEGATIVE-A2-form"
        reasons.append("c1_below_floor_ci_excludes_floor")
        return report
    reasons.append("sec68_gates_not_met")
    return report


if __name__ == "__main__":
    sys.exit(main())
