#!/usr/bin/env python3
"""§57 sweep readout FALSIFIER VARIANT (worker-side, CPU): cells grouped by patch_run target_filename (tags AB-/BA- do not carry the pair base). Original: reviews/20261219_ptpatch/sweep_readout.py §57 sweep readout (worker-side, CPU). Builds one export panel (clean
host/mod per aligned pair + every patched cell wav), runs pt_hidden_export
once, fits the frozen atilde legs on R1 pools (gen_apply form: LDA on all
R1 pos/neg tokens, threshold = best_threshold in-sample; posterior f5 at
R1-fitted threshold), and scores the target token per condition.
Endpoints (§57): flips vs clean conditions; integrity = patch_run
frames/status + exporter status at target.
usage: sweep_readout.py PAIRS CAPTURE_DIR SWEEP_ROOT R1_PREFIX R1_EXTRACT \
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

pairs = [json.loads(l) for l in open(pairs_p, encoding="utf-8")]
by_fn = {r["filename"]: r for r in pairs}
bases = []
for r in pairs:
    if r["filename"].endswith("__base"):
        b = r["filename"][: -len("__base")]
        if (cap_dir / f"{b}__capture.npz").exists() and b not in bases:
            bases.append(b)


def one_wav(d, pat):
    hits = sorted(Path(d).glob(pat))
    assert len(hits) == 1, (d, pat, hits)
    return str(hits[0])


rows, cell_info = [], {}
for base in bases:
    for suffix in ("__base", "__replace_nasal"):
        src = by_fn[base + suffix]
        rows.append({"filename": src["filename"],
                     "audio": one_wav(cap_dir / "evaluator/wav", f"*__{base}{suffix}__s11.wav"),
                     "ipa": src["ipa"], "language": "pt",
                     "speaker": src.get("speaker", "pt")})
for pr in sorted(sweep_root.glob("*/patch_run.json")):
    tag = pr.parent.name
    run = json.loads(pr.read_text())
    patched = [it for it in run.get("items", []) if it.get("mode") == "patched"]
    if len(patched) != 1:
        print("WARN cell items != 1:", tag, len(patched))
    it = patched[0] if patched else {}
    target_fn = it.get("filename")
    src = by_fn.get(target_fn, {})
    cell_info[tag] = {"target_filename": target_fn, "patch_status": it.get("patch_status"),
                      "live_steps": it.get("live_steps"), "frames": it.get("frames"),
                      "run_status": run.get("status")}
    try:
        wav = one_wav(pr.parent / "evaluator/wav", "*.wav")
    except AssertionError as ex:
        print("SKIP cell without single wav:", tag, ex)
        cell_info[tag]["skipped_no_wav"] = True
        continue
    rows.append({"filename": tag, "audio": wav,
                 "ipa": src.get("ipa", ""), "language": "pt",
                 "speaker": src.get("speaker", "pt")})

import hashlib
panel_text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
scratch = Path("/tmp/ptpatch_readout_" + hashlib.sha256(panel_text.encode()).hexdigest()[:12])
scratch.mkdir(exist_ok=True)
panel_p = scratch / "sweep_panel.jsonl"
panel_p.write_text(panel_text)
prefix = str(scratch / "sweep_hidden")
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


# R1 posterior threshold (gen_apply spill form)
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

# target js per pair from clean mod marked tokens (1-2 per pair observed)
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
    # Falsifier variant: cell tags (AB-CRE-L6-A10) do not start with the pair
    # base; group by the patch_run target filename recorded in cell_info.
    def _base_of(tag, info):
        tf = str(info.get("target_filename") or "")
        for suf in ("__replace_nasal", "__base"):
            if tf.endswith(suf):
                return tf[: -len(suf)]
        return base if tag.startswith(base) else None
    for tag, info in sorted(cell_info.items()):
        if _base_of(tag, info) != base:
            continue
        calls = [token_call(tag, j) for j in js]
        summ = {}
        for leg in ("probe_frozen_nasal", "probe_primary_nasal", "posterior_nasal"):
            vals = [c.get(leg) for c in calls]
            summ[leg] = {"n_nasal": sum(1 for v in vals if v), "n": sum(1 for v in vals if v is not None)}
        c = {"tokens": calls, "summary": summ}
        c.update(info)
        entry["cells"][tag] = c
    results["pairs"][base] = entry

out_p.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n")
print(json.dumps(results, indent=1, ensure_ascii=False))
