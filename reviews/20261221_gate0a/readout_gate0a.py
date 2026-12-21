#!/usr/bin/env python3
"""Track C Gate-0a readout (worker-side, CPU): multi-item anchored cells.

Adapted from reviews/20261220_trackc/sweep_readout_falsify.py: same frozen
atilde legs (win/L10 rel1.0 + span/L12 rel0.1 LDA on R1 pools, posterior f5
R1 threshold), but Gate-0a cells carry 15 patched items per patch_run.json
instead of one. Cells are globbed as PTPREFILL-GATE0* roots under
SWEEP_ROOT (Gate-0a/0b); each patched item contributes one export row keyed
"<cell_tag>::<filename>". Endpoints per (pair, cell, item): token calls at
the pair's target js (from clean mod marked tokens) with continuous probe
scores; integrity (frames/live_steps/patch_status) recorded per item and
compared to the clean capture-run frames when available.
usage: readout_gate0a.py PAIRS CAPTURE_DIR SWEEP_ROOT R1_PREFIX R1_EXTRACT \
       EXPORTER_DIR STIT_SRC OUT.json
"""
import glob
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

pairs_p, cap_dir, sweep_root = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
r1_prefix, r1_extract = sys.argv[4], sys.argv[5]
exporter_dir, stit_src, out_p = Path(sys.argv[6]), sys.argv[7], Path(sys.argv[8])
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
for base in bases:
    for suffix in ("__base", "__replace_nasal"):
        src = by_fn[base + suffix]
        rows.append({"filename": src["filename"],
                     "audio": one_wav(cap_dir / "evaluator/wav", f"*__{base}{suffix}__s11.wav"),
                     "ipa": src["ipa"], "language": "pt",
                     "speaker": src.get("speaker", "pt")})
prs = sorted(sweep_root.glob("PTPREFILL-GATE0*/**/patch_run.json")) + \
    sorted(sweep_root.glob("PTPREFILL-WRONGMOD-*/**/patch_run.json"))
for pr in prs:
    tag = pr.parent.name  # cell root, e.g. PTPREFILL-GATE0A-L12-a1.0-host
    run = json.loads(pr.read_text())
    for it in run.get("items", []):
        if it.get("mode") != "patched":
            continue
        fn = it.get("filename")
        src = by_fn.get(fn, {})
        key = f"{tag}::{fn}"
        info = {"target_filename": fn, "patch_status": it.get("patch_status"),
                "live_steps": it.get("live_steps"), "frames": it.get("frames"),
                "clean_frames": clean_frames.get(fn), "run_status": run.get("status")}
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

import hashlib
panel_text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
scratch = Path("/tmp/gate0a_readout_" + hashlib.sha256(panel_text.encode()).hexdigest()[:12])
scratch.mkdir(exist_ok=True)
panel_p = scratch / "gate0a_panel.jsonl"
panel_p.write_text(panel_text)
prefix = str(scratch / "gate0a_hidden")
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


results = {"thresholds": {"probe_frozen": legs["frozen"]["threshold"],
                          "probe_primary": legs["primary"]["threshold"],
                          "posterior_f5": float(post_t)},
           "pairs": {}}
for base in bases:
    js = target_j[base]
    entry = {"target_js": js,
             "clean_host": [token_call(base + "__base", j) for j in js],
             "clean_mod": [token_call(base + "__replace_nasal", j) for j in js],
             "cells": {}}
    for key, info in sorted(cell_info.items()):
        tag, _, fn = key.partition("::")
        if not fn.startswith(base):
            continue
        calls = [token_call(key, j) for j in js]
        c = {"tokens": calls, "summary": summarize(calls)}
        c.update(info)
        entry["cells"][tag] = c
    results["pairs"][base] = entry

out_p.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n")
print(json.dumps({k: results[k] for k in ("thresholds",)}, indent=1))
print("pairs:", len(results["pairs"]), "cell items:", len(cell_info))
