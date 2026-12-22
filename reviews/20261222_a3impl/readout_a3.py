#!/usr/bin/env python3
"""Track C A3 readout (worker-side, CPU): LOPO steering cells C1-C12.

Adapted from reviews/20261221_gate0a/readout_gate0a.py: same frozen atilde
legs (win/L10 rel1.0 + span/L12 rel0.1 LDA on R1 pools, posterior f5 R1
threshold), same exporter subprocess, same per-pair results structure
(clean_host/clean_mod token calls + per-cell token calls with
probe_frozen_score primary). Differences for A3 (DESIGN_A3 sec.4/6):

- Cell roots are globbed as ``A3-C*/**/patch_run.json`` under SWEEP_ROOT
  (build_a3.py naming: ``A3-{cell}-L{layer}-a{alpha}``). The directory
  name is mapped to the canonical cell id C1..C12 by an explicit
  layer/alpha table (CELL_DIMS below, from build_a3.CELLS); an unknown
  or layer/alpha-mismatched directory, or a duplicate root for a cell
  already kept, is a recorded skip in results["skipped_cell_dirs"],
  never silent and never guessed.
- Results cells are keyed by canonical cell id ("C1".."C12"); the raw
  cell-root directory is preserved per cell as "cell_dir".
- The pure decision module experiments/prosody/a3_decide.py (DESIGN
  sec.8 thresholds) is run on the assembled results dict and embedded
  under results["a3_decision"].
- Unlike readout_gate0a.py (which executes at import), this script is
  importable with no side effects: everything runs inside main() under
  a __main__ guard, and worker-only imports (numpy, feat_candidates,
  probe_fit) live inside main() so the pure tag-mapping helpers can be
  unit-tested on the development machine.

usage: readout_a3.py PAIRS CAPTURE_DIR SWEEP_ROOT R1_PREFIX R1_EXTRACT \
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
    "C1": (12, 1.0), "C2": (12, 0.5), "C3": (12, 1.0), "C4": (12, 0.5),
    "C5": (12, 1.0), "C6": (12, 1.0), "C7": (12, 1.0), "C8": (12, 1.0),
    "C9": (12, 0.0), "C10": (0, 1.0), "C11": (12, 1.0), "C12": (12, 1.0),
}
_DIR_RE = re.compile(r"^A3-(C\d+)-L(\d+)-a([0-9]*\.?[0-9]+)$")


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
    prs = sorted(sweep_root.glob("A3-C*/**/patch_run.json"))
    for pr in prs:
        dirname = pr.parent.name  # cell root, e.g. A3-C1-L12-a1.0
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
    scratch = Path("/tmp/a3_readout_" + hashlib.sha256(panel_text.encode()).hexdigest()[:12])
    scratch.mkdir(exist_ok=True)
    panel_p = scratch / "a3_panel.jsonl"
    panel_p.write_text(panel_text)
    prefix = str(scratch / "a3_hidden")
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

    # Embedded A3 decision (DESIGN sec.8). A failure here must not lose the
    # readout itself: record a fail-closed INCONCLUSIVE decision instead.
    try:
        repo_root = Path(__file__).resolve().parents[2]
        if (repo_root / "experiments" / "prosody" / "a3_decide.py").exists():
            sys.path.insert(0, str(repo_root))
        from experiments.prosody.a3_decide import decide as a3_decide_fn
        results["a3_decision"] = a3_decide_fn(results)
    except Exception as ex:  # noqa: BLE001 - recorded, not swallowed silently
        print("A3 DECISION SKIPPED (recorded):", repr(ex), flush=True)
        results["a3_decision"] = {"verdict": "INCONCLUSIVE",
                                  "reasons": [f"a3_decide_failed:{ex!r}"]}

    out_p.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: results[k] for k in ("thresholds",)}, indent=1))
    print("pairs:", len(results["pairs"]), "cell items:", len(cell_info),
          "skipped_cell_dirs:", len(skipped_cell_dirs))
    print("a3 verdict:", results["a3_decision"].get("verdict"),
          results["a3_decision"].get("reasons"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
