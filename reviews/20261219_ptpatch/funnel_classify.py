#!/usr/bin/env python3
"""§58 Track C v2 clean-separation funnel (worker dgx, CPU).
Exports hidden states for ALL88 clean capture wavs (host+mod), fits frozen
atilde legs on R1 (gen_apply form), classifies each pair:
  aligned       capture npz written (equal-length generations)
  separated     every marked token: mod probe>=thr AND host probe<thr (frozen);
                posterior-f5 analogue reported alongside
Funnel counts reported inside vs outside the aligned subset (bias audit).
usage: funnel_classify.py PAIRS CAPTURE_DIR R1_PREFIX R1_EXTRACT EXPORTER_DIR STIT_SRC OUT.json"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

pairs_p, cap_dir = Path(sys.argv[1]), Path(sys.argv[2])
r1_prefix, r1_extract = sys.argv[3], sys.argv[4]
exporter_dir, stit_src, out_p = Path(sys.argv[5]), sys.argv[6], Path(sys.argv[7])
sys.path.insert(0, str(exporter_dir))
import feat_candidates as F  # noqa: E402
import probe_fit as PF  # noqa: E402

pairs = [json.loads(l) for l in open(pairs_p, encoding="utf-8")]
wavdir = cap_dir / "evaluator/wav"
rows = []
missing = []
for r in pairs:
    hits = sorted(wavdir.glob(f"*__{r['filename']}__s11.wav"))
    if len(hits) != 1:
        missing.append((r["filename"], len(hits)))
        continue
    rows.append({"filename": r["filename"], "audio": str(hits[0]), "ipa": r["ipa"],
                 "language": "pt", "speaker": r.get("speaker", "pt")})
print(f"panel rows {len(rows)} missing {len(missing)}", flush=True)
assert not missing, missing[:5]

scratch = Path("/tmp/ptpatch_funnel")
scratch.mkdir(exist_ok=True)
panel_p = scratch / "funnel_panel.jsonl"
panel_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
prefix = str(scratch / "funnel_hidden")
if not Path(prefix + "_meta.jsonl").exists():
    cmd = [sys.executable, str(exporter_dir / "pt_hidden_export.py"), str(panel_p), prefix,
           "--exporter-dir", str(exporter_dir), "--stit-src", stit_src]
    print("export:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)

g_meta, g_span, g_win, g_layers = PF.load(prefix)
r1_meta, r1_span, r1_win, r1_layers = PF.load(r1_prefix)
assert g_layers == r1_layers
li = {L: i for i, L in enumerate(g_layers)}
POS, NEG = F.CELLS["atilde"]


def fit_leg(pool_r1, pool_g, L, rel):
    rp = np.array([str(m["sym"]).replace("ː", "") == POS for m in r1_meta])
    rn = np.array([str(m["sym"]).replace("ː", "") == NEG for m in r1_meta])
    fit = PF.fit_lda(pool_r1[rp], pool_r1[rn], rel)
    t = PF.best_threshold(list(PF.score(pool_r1[rp], fit)), list(PF.score(pool_r1[rn], fit)))
    return fit, float(t), PF.score(pool_g, fit)


fit_f, thr_f, scores_f = fit_leg(r1_win[:, li[10], :], g_win[:, li[10], :], 10, 1.0)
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
post_t = float(F.best_threshold(fp, fn_))

score_by_key = {(str(m["filename"]), int(m["j"])): float(scores_f[i]) for i, m in enumerate(g_meta)}
bases = []
for r in pairs:
    if r["filename"].endswith("__base"):
        bases.append(r["filename"][: -len("__base")])

out = {"thresholds": {"probe_frozen": thr_f, "posterior_f5": post_t}, "pairs": {}}
funnel = {"total": 0, "aligned": 0, "separated_probe": 0, "separated_posterior": 0,
          "aligned_separated_probe": 0, "aligned_total": 0,
          "unaligned_separated_probe": 0, "unaligned_total": 0}
for base in bases:
    js = sorted(set(m["j"] for m in g_meta
                    if m["filename"] == base + "__replace_nasal" and m.get("kind") == "marked"))
    if not js:
        continue
    aligned = (cap_dir / f"{base}__capture.npz").exists()
    toks = []
    sep_probe = True
    sep_post = True
    for j in js:
        sh = score_by_key.get((base + "__base", j))
        sm = score_by_key.get((base + "__replace_nasal", j))
        ph = post_value(rows_by_key.get((base + "__base", j)))
        pm = post_value(rows_by_key.get((base + "__replace_nasal", j)))
        toks.append({"j": j, "probe_host": sh, "probe_mod": sm,
                     "post_host": ph, "post_mod": pm})
        if sh is None or sm is None or not (sm >= thr_f and sh < thr_f):
            sep_probe = False
        if ph is None or pm is None or ph <= -1e8 or pm <= -1e8 or not (pm >= post_t and ph < post_t):
            sep_post = False
    out["pairs"][base] = {"aligned": aligned, "n_marked": len(js),
                          "separated_probe": sep_probe, "separated_posterior": sep_post,
                          "tokens": toks}
    funnel["total"] += 1
    if aligned:
        funnel["aligned"] += 1
        funnel["aligned_total"] += 1
        funnel["aligned_separated_probe"] += int(sep_probe)
    else:
        funnel["unaligned_total"] += 1
        funnel["unaligned_separated_probe"] += int(sep_probe)
    funnel["separated_probe"] += int(sep_probe)
    funnel["separated_posterior"] += int(sep_post)
out["funnel"] = funnel
out_p.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
print(json.dumps(funnel, indent=1))
print("thresholds:", out["thresholds"])
