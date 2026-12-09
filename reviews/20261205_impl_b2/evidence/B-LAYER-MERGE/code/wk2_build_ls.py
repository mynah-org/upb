#!/usr/bin/env python3
"""B-LAYER-MERGE: build the layer-selective (LS) and norm-matched scalar (NMS) deltas from SELECTION.json (CPU).

    wk2_build_ls.py SELECTION.json B11.safetensors KC.safetensors SUM11.safetensors OUT_DIR

Audits (any failure -> exit 2, nothing kept): pinned shas of B11 / KC / sum11; identical key sets; fp32; no out_eos key;
B11 + KC reproduces the preserved sum11 tensors bitwise; LS = per-key coefficients of SELECTION.json (text table = sum11's);
NMS = c * (B11 + KC) on the 96 layer tensors, table = sum11's, with ||NMS layers|| == ||LS layers|| (rel. 1e-6).
Writes delta_ls.safetensors / delta_nms.safetensors + .json (research lineage, never production) and BUILD.json.
"""
import hashlib, json, math, re, sys
from pathlib import Path
import torch, safetensors.torch as st

PIN = {"B11": "a65b2fedfd2ed82d5ce6aa5c7d80893de1a490738a793e208277ab909454bee9",
       "KC": "1a90071546fa612b32dfc46b94638ee91c17a96e0f1b75c6e7a353cd4bc33ec4",
       "sum11": "76faf5a60e29ade0a9294acd25a87725bede796d533a9d9011ab80cc53cbea4c"}
BASE = "08d0698a0efceeceef8d2563b42d1f01b7c16438d358624cb2de9e7550840d7e"
TABLE = "conditioner.embed.weight"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    selp, tap, kbp, sump, out = sys.argv[1:6]
    out = Path(out)
    if out.exists():
        sys.exit(f"refuse: {out} exists")
    sel = json.loads(Path(selp).read_text())
    if sel.get("status") != "SELECTED" or sel.get("smoke"):
        sys.exit(f"SELECTION status {sel.get('status')} smoke={sel.get('smoke')}: nothing to build")
    bad = [f"{n} sha" for n, p in (("B11", tap), ("KC", kbp), ("sum11", sump)) if sha(p) != PIN[n]]
    TA, KB, SU = st.load_file(tap), st.load_file(kbp), st.load_file(sump)
    if not (set(TA) == set(KB) == set(SU)):
        bad.append("key sets differ")
    for k in TA:
        if "out_eos" in k or TA[k].dtype != torch.float32 or KB[k].dtype != torch.float32:
            bad.append(f"{k}: dtype / EOS key")
        elif not torch.equal(TA[k] + KB[k], SU[k]):
            bad.append(f"{k}: B11 + KC != preserved sum11")
    ca, cb = sel["LS_coeffs"]["B11"], sel["LS_coeffs"]["KC"]
    if TABLE in ca or TABLE in cb:
        bad.append("selection touches the text table")
    lay = [k for k in TA if re.search(r"layers\.\d+\.", k)]
    LS = {k: (ca.get(k, 1.0) * TA[k] + cb.get(k, 1.0) * KB[k]).contiguous() if k != TABLE else SU[k].clone() for k in TA}
    c = float(sel["NMS_scale"])
    NMS = {k: (c * SU[k]).contiguous() if k in lay else SU[k].clone() for k in TA}
    nls = math.sqrt(sum(float((LS[k].double() ** 2).sum()) for k in lay))
    nnm = math.sqrt(sum(float((NMS[k].double() ** 2).sum()) for k in lay))
    if abs(nls - nnm) / nls > 1e-6:
        bad.append(f"norm match failed {nls} vs {nnm}")
    if bad:
        print(json.dumps(bad[:20])); sys.exit(2)
    out.mkdir(parents=True)
    rep = {"selection": selp, "selection_sha256": sha(selp), "parents": {n: PIN[n] for n in PIN}, "base_model_sha256": BASE,
           "selected_ops": sel["selected_ops"], "nms_scale": c, "layer_norm": {"LS": nls, "NMS": nnm,
           "sum11": math.sqrt(sum(float((SU[k].double() ** 2).sum()) for k in lay))}}
    for name, D in (("ls", LS), ("nms", NMS)):
        p = out / f"delta_{name}.safetensors"; st.save_file(D, str(p)); s = sha(p)
        meta = {"schema": "upb-r1-acquisition/1", "arm": name, "step": 0, "base_model_sha256": BASE,
                "plan_sha256": "none (zero-update research merge; PREREG_BLAYER.md)", "label": "RESEARCH_ONLY_EOS_LIMITED",
                "rule": "layer-selective merge (training-only interference criterion)" if name == "ls" else
                        f"norm-matched scalar merge c={c:.6f} on layer tensors, sum11 table",
                "selected_ops": sel["selected_ops"], "parents": rep["parents"], "never_production": True,
                "never_cum3_input": True, "sha256": s, "tool": "regression/weekend2_dgx2/blayer/code/wk2_build_ls.py"}
        p.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
        rep[name] = {"file": str(p), "sha256": s}
    (out / "BUILD.json").write_text(json.dumps(rep, indent=1))
    print("BUILT", json.dumps({k: rep[k] for k in ("selected_ops", "nms_scale", "ls", "nms")}))


if __name__ == "__main__":
    main()
