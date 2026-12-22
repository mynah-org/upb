"""Track C post-A3 geometry check (Phase 0 / 3b, analysis only).

Question: why does Gate-0b span transplant (+1.15 pooled) not translate
into A3 LOPO mean-delta steering (C1 median +0.21)? Candidate geometry
explanations, computed from the Gate-0A captures (same 15 pairs):

  H-het: per-pair deltas d_i (L12 anchored-span mean, mod-host) are
         heterogeneous in direction -> the LOPO mean applied by A3 is
         misaligned with pair i's own delta (cos(d_i, LOPO_i) << 1),
         attenuating the causal push along the pair's own direction.
  H-norm: ||d_i|| varies widely -> fixed alpha=1.0 mean-delta over/under-
          shoots per pair.
  H-shrink: LOPO mean norm < typical ||d_i|| (averaging shrinkage) ->
          effective dose < 1 own-delta unit.

Also: probe-direction alignment is NOT computed here (probe weights live
in the frozen readout); attenuation is reported in own-delta units.

Usage: trackc_geometry.py <captures_dir>   (capture_gate0a layout)
Prints JSON summary.
"""
import json
import os
import statistics
import sys

import numpy as np

LAYER_KEY = "transformer.layers.12_prefill@t0.00__{}"


def pair_delta(npz_path, layer=12):
    d = np.load(npz_path)
    seg_h = [str(s) for s in d["segments__host"].tolist()]
    seg_m = [str(s) for s in d["segments__mod"].tolist()]
    if len(seg_h) != len(seg_m):
        return None, f"segment length mismatch {len(seg_h)} vs {len(seg_m)}"
    diffs = [i for i, (a, b) in enumerate(zip(seg_h, seg_m)) if a != b]
    if len(diffs) != 1:
        return None, f"diff count {len(diffs)} != 1 (positions {diffs[:5]})"
    pos = diffs[0] + 1  # A1 suffix k=1: first segment AFTER the diff (anchored_span.py:126)
    if pos >= len(seg_h):
        return None, "diff at last segment: A1 suffix undefined"
    key = LAYER_KEY.format("{}")
    out = {}
    for side in ("host", "mod"):
        mat = d[key.format(side)]
        off = int(d[f"prefill_offset__{side}"])
        out[side] = mat[off + pos]
        out[side + "_row"] = off + pos
    return {"pos": pos, "host_sym": seg_h[pos], "mod_sym": seg_m[pos],
            "delta": (out["mod"] - out["host"]).astype(np.float64),
            "host_vec": out["host"].astype(np.float64)}, None


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else None


def main(argv):
    capdir = argv[1]
    files = sorted(f for f in os.listdir(capdir) if f.endswith("__capture.npz"))
    deltas, meta, failures = {}, {}, []
    for f in files:
        pair = f.replace("__capture.npz", "")
        r, err = pair_delta(os.path.join(capdir, f))
        if err:
            failures.append({"pair": pair, "reason": err})
            continue
        deltas[pair] = r["delta"]
        meta[pair] = {"pos": r["pos"], "host_sym": r["host_sym"],
                      "mod_sym": r["mod_sym"],
                      "norm": float(np.linalg.norm(r["delta"]))}
    pairs = sorted(deltas)
    norms = [meta[p]["norm"] for p in pairs]
    cos_lopo, atten = [], []
    for p in pairs:
        others = [deltas[q] for q in pairs if q != p]
        lopo = np.mean(others, axis=0)
        c = cos(deltas[p], lopo)
        cos_lopo.append(c)
        # component of LOPO along own-delta direction, in own-delta units
        atten.append(float(lopo @ deltas[p] / (deltas[p] @ deltas[p])))
    pooled = np.mean([deltas[p] for p in pairs], axis=0)
    cos_pool = [cos(deltas[p], pooled) for p in pairs]
    # pairwise cosine matrix summary
    pc = []
    for i, p in enumerate(pairs):
        for q in pairs[i + 1:]:
            pc.append(cos(deltas[p], deltas[q]))
    summary = {
        "n_pairs": len(pairs), "failures": failures,
        "norm_median": statistics.median(norms),
        "norm_min": min(norms), "norm_max": max(norms),
        "norm_cv": statistics.pstdev(norms) / statistics.mean(norms),
        "cos_to_lopo_median": statistics.median(cos_lopo),
        "cos_to_lopo_min": min(cos_lopo),
        "cos_to_pooled_median": statistics.median(cos_pool),
        "pairwise_cos_median": statistics.median(pc),
        "pairwise_cos_p25": sorted(pc)[len(pc) // 4],
        "attenuation_own_units_median": statistics.median(atten),
        "attenuation_own_units_min": min(atten),
        "attenuation_own_units_max": max(atten),
        "lopo_norm_vs_median_own_norm": (
            float(np.linalg.norm(pooled)) / statistics.median(norms)),
        "per_pair": {p: {"norm": round(meta[p]["norm"], 2),
                         "cos_lopo": round(cos_lopo[pairs.index(p)], 3),
                         "atten": round(atten[pairs.index(p)], 3),
                         "host_sym": meta[p]["host_sym"],
                         "mod_sym": meta[p]["mod_sym"]} for p in pairs},
    }
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
