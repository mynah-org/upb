#!/usr/bin/env python3
"""Harness check of an EOS-repair evaluation against the reference evaluation it re-runs (PREREG_20261204.md §4).
usage: er_harness.py NEW_results.json REF_results.json "new=ref,new=ref"
For each mapped model pair, over (role, filename, seed) pairs present in both: share of identical frame counts (all
pairs, and pairs whose REFERENCE output is > 8 frames: a stop floor of <= 6 steps cannot change those), and the number
of <= 3-frame outputs. VALID iff every mapped pair has identical frames on >= 95 % of the > 8-frame pairs."""
import json, sys
new, ref, spec = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3]
key = lambda x: (x["role"], x["filename"], x["seed"])
N = {(x["model"],) + key(x): x["frames"] for x in new["records"]}; R = {(x["model"],) + key(x): x["frames"] for x in ref["records"]}
out, ok = {}, True
for pair in [p for p in spec.split(",") if p]:
    a, b = pair.split("=")
    ks = [k[1:] for k in N if k[0] == a and (b,) + k[1:] in R]
    same = [N[(a,) + k] == R[(b,) + k] for k in ks]; long_ = [N[(a,) + k] == R[(b,) + k] for k in ks if R[(b,) + k] > 8]
    r = {"pairs": len(ks), "identical_all": round(sum(same) / max(1, len(same)), 4), "identical_ref_gt8": round(sum(long_) / max(1, len(long_)), 4),
         "n_ref_gt8": len(long_), "le3_new": sum(N[(a,) + k] <= 3 for k in ks), "le3_ref": sum(R[(b,) + k] <= 3 for k in ks)}
    ok &= bool(ks) and r["identical_ref_gt8"] >= 0.95; out[pair] = r
print(json.dumps({"harness": "VALID" if ok else "INVALID", "pairs": out}, indent=1))
