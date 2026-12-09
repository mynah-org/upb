#!/usr/bin/env python3
"""C-MERGE (RESEARCH_ONLY_EOS_LIMITED; PREREG_CMERGE.md) step 1, CPU: additive merge of two base-relative deltas.
  merged = delta_ta + delta_kab, tensor by tensor (fp32), written as OUT/delta_cmerge.safetensors + .json.
Audit (any failure -> exit 2, nothing written):
  1. parent hashes: each delta file's sha256 == its meta rebound_from.delta_sha256 == sha256 of the original training-run
     delta it was rebound from (px_rebind.py byte copy); both metas carry the same base_model_sha256 == sha256(hf_v3 model);
  2. layout: identical key sets, shapes and dtypes; every key is a backbone parameter of the same shape; no EOS-head key
     (out_eos.*): head parameters stay out of the accumulation;
  3. table rows (conditioner.embed.weight): rows touched by each donor, overlap; overlapping rows are SUMMED (pre-declared
     additive rule, no reweighting) and listed with both donors' norms and cosine; target / twin symbol rows named;
  4. tied weights: every base-model tensor of the table's shape is listed (a tied copy would receive the table delta twice);
  5. per-tensor and per-layer diagnostics (informational): norms of each delta, cosine alignment, sign-conflict fraction,
     ||a+b|| / (||a||+||b||) (interference: 1 = aligned, ~.71 = orthogonal, < .71 = opposing);
  6. order parity: merge(ta, kab) == merge(kab, ta) bit for bit; merged - kab == ta within fp32 rounding (max abs reported);
     sequential application W + ta + kab vs W + merged on the real backbone tensors (max abs, informational).
The merged file is a research artifact: never a training parent, never a production candidate, never a CUM3 input.
usage: cmerge_delta.py OUT_DIR TA_DELTA.safetensors KAB_DELTA.safetensors"""
import hashlib, json, sys
from pathlib import Path
import torch, safetensors.torch as st
from safetensors import safe_open

M = Path.home() / "upb-remote-evacuation-20261129/upb-remote/hf_v3"
TABLE = "conditioner.embed.weight"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    out, pa, pb = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    dst = out / "delta_cmerge.safetensors"
    if dst.exists():
        sys.exit(f"refusing to overwrite {dst}")
    rep, bad = {"schema": "cmerge-audit/1", "label": "RESEARCH_ONLY_EOS_LIMITED"}, []
    metas, ds = {}, {}
    base_sha = sha(M / "model.safetensors")
    for name, p in (("ta", pa), ("kab", pb)):
        m = json.loads(p.with_suffix(".json").read_text()); metas[name] = m
        s = sha(p); rb = m.get("rebound_from", {})
        orig = rb.get("delta")
        so = sha(orig) if orig and Path(orig).exists() else None
        rep[f"parent_{name}"] = {"file": str(p), "sha256": s, "rebound_from": orig, "rebound_from_sha256_meta": rb.get("delta_sha256"),
                                 "rebound_from_sha256_now": so, "base_model_sha256": m["base_model_sha256"], "step": m["step"],
                                 "spec": m.get("spec", {}).get("name"), "target": m.get("spec", {}).get("target"), "twin": m.get("spec", {}).get("twin"),
                                 "twin_trainer": m.get("twin", {}).get("trainer")}
        if not (s == rb.get("delta_sha256") == so):
            bad.append(f"{name}: parent hash chain broken ({s[:12]} / {str(rb.get('delta_sha256'))[:12]} / {str(so)[:12]})")
        if m["base_model_sha256"] != base_sha:
            bad.append(f"{name}: base_model_sha256 != sha256(hf_v3/model.safetensors)")
        ds[name] = st.load_file(str(p))
    a, b = ds["ta"], ds["kab"]
    with safe_open(str(M / "model.safetensors"), "pt") as f:
        bkeys = set(f.keys())
        bshape = {k: tuple(f.get_slice(k).get_shape()) for k in bkeys}
    if set(a) != set(b):
        bad.append(f"key sets differ: {sorted(set(a) ^ set(b))[:5]}")
    for k in sorted(set(a) & set(b)):
        if a[k].shape != b[k].shape or a[k].dtype != b[k].dtype:
            bad.append(f"{k}: shape/dtype differ")
        if a[k].dtype != torch.float32:
            bad.append(f"{k}: dtype {a[k].dtype} (fp32 expected)")
        if "out_eos" in k:
            bad.append(f"{k}: EOS head parameter in a delta")
        mk = next((x for x in (k, f"flow.{k}", f"flow_lm.{k}") if x in bkeys), None)
        if mk is None or bshape[mk] != tuple(a[k].shape):
            bad.append(f"{k}: not a backbone parameter of that shape ({mk})")
    rep["layout"] = {"keys": len(a), "dtypes": sorted({str(t.dtype) for t in a.values()}), "params": int(sum(t.numel() for t in a.values())),
                     "contiguous": all(t.is_contiguous() for t in list(a.values()) + list(b.values()))}
    tshape = tuple(a[TABLE].shape) if TABLE in a else None
    rep["tied_candidates"] = sorted(k for k, s in bshape.items() if s == tshape)
    if TABLE in a:
        ra, rb_ = a[TABLE].abs().sum(1) > 0, b[TABLE].abs().sum(1) > 0
        ov = (ra & rb_).nonzero().flatten().tolist()
        cos = torch.nn.functional.cosine_similarity(a[TABLE][ov], b[TABLE][ov], dim=1) if ov else torch.zeros(0)
        vocab = {}
        try:
            tv = json.loads((M / "tokenizer.json").read_text())["model"]["vocab"]  # unigram: list of [piece, score], row = id
            vocab = {i: p[0] for i, p in enumerate(tv)} if isinstance(tv, list) else {v: k for k, v in tv.items()}
        except Exception:  # noqa: BLE001
            pass
        named = {}
        for name in ("ta", "kab"):
            for sym in (metas[name].get("spec", {}).get("target"), metas[name].get("spec", {}).get("twin")):
                # exact piece, or the UTF-8 byte-fallback pieces of a symbol without its own piece
                ids = [i for i, s in vocab.items() if s == sym] or \
                      [i for i, s in vocab.items() if s in {f"<0x{b:02X}>" for b in (sym or "").encode()}]
                for i in ids:
                    named[f"{name}:{sym}:{i}"] = {"ta_norm": round(float(a[TABLE][i].norm()), 5), "kab_norm": round(float(b[TABLE][i].norm()), 5),
                                                  "cos": round(float(torch.nn.functional.cosine_similarity(a[TABLE][i:i + 1], b[TABLE][i:i + 1])[0]), 4)
                                                  if a[TABLE][i].norm() > 0 and b[TABLE][i].norm() > 0 else None}
        rep["table_rows"] = {"rows": tshape[0], "touched_ta": int(ra.sum()), "touched_kab": int(rb_.sum()), "overlap": len(ov),
                             "only_ta": int((ra & ~rb_).sum()), "only_kab": int((rb_ & ~ra).sum()), "rule": "overlapping rows summed (additive)",
                             "only_ta_pieces": [vocab.get(i) for i in (ra & ~rb_).nonzero().flatten().tolist()],
                             "only_kab_pieces": [vocab.get(i) for i in (rb_ & ~ra).nonzero().flatten().tolist()],
                             "overlap_cos_mean": round(float(cos.mean()), 4) if ov else None,
                             "overlap_cos_min": round(float(cos.min()), 4) if ov else None, "target_twin_rows": named,
                             "overlap_rows_top_kab_norm": [{"row": i, "sym": vocab.get(i), "ta_norm": round(float(a[TABLE][i].norm()), 5),
                                                            "kab_norm": round(float(b[TABLE][i].norm()), 5)}
                                                           for i in sorted(ov, key=lambda i: -float(b[TABLE][i].norm()))[:20]]}
    # per-tensor / per-layer diagnostics (CPU, informational): norms, cosine, sign conflict, interference ratio
    import re
    per, lay = {}, {}
    for k in sorted(set(a) & set(b)):
        x, y = a[k].flatten().double(), b[k].flatten().double()
        nx, ny = float(x.norm()), float(y.norm())
        nz = (x != 0) & (y != 0)
        per[k] = {"norm_ta": round(nx, 5), "norm_kab": round(ny, 5),
                  "cos": round(float(x @ y / (nx * ny)), 4) if nx and ny else None,
                  "sign_conflict_frac": round(float(((x * y) < 0).sum() / max(1, int(nz.sum()))), 4),
                  "norm_sum_over_sum_norms": round(float((x + y).norm()) / (nx + ny), 4) if nx + ny else None}
        m = re.search(r"layers\.(\d+)\.", k)
        L = int(m.group(1)) if m else -1
        g = lay.setdefault(L, {"dot": 0.0, "nx2": 0.0, "ny2": 0.0, "conf": 0, "nz": 0})
        g["dot"] += float(x @ y); g["nx2"] += nx * nx; g["ny2"] += ny * ny; g["conf"] += int(((x * y) < 0).sum()); g["nz"] += int(nz.sum())
    rep["per_tensor"] = per
    rep["per_layer"] = {("table" if L < 0 else str(L)): {"norm_ta": round(g["nx2"] ** .5, 4), "norm_kab": round(g["ny2"] ** .5, 4),
                                                       "cos": round(g["dot"] / (g["nx2"] * g["ny2"]) ** .5, 4) if g["nx2"] and g["ny2"] else None,
                                                       "sign_conflict_frac": round(g["conf"] / max(1, g["nz"]), 4)}
                        for L, g in sorted(lay.items())}
    if bad:
        rep["status"] = "AUDIT_FAILED"; rep["failures"] = bad
        out.mkdir(parents=True, exist_ok=True); (out / "cmerge_audit.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n")
        print(json.dumps(bad)); sys.exit(2)
    ab = {k: (a[k] + b[k]).contiguous() for k in a}
    ba = {k: (b[k] + a[k]).contiguous() for k in a}
    rep["order_parity_bitwise"] = all(torch.equal(ab[k], ba[k]) for k in a)
    rep["merged_minus_kab_vs_ta_max_abs"] = max(float((ab[k] - b[k] - a[k]).abs().max()) for k in a)
    seq = 0.0
    with safe_open(str(M / "model.safetensors"), "pt") as f:
        for k in a:
            mk = next(x for x in (k, f"flow.{k}", f"flow_lm.{k}") if x in bkeys)
            w = f.get_tensor(mk).float()
            seq = max(seq, float(((w + a[k]) + b[k] - (w + ab[k])).abs().max()))
    rep["sequential_vs_merged_application_max_abs"] = seq
    if not rep["order_parity_bitwise"]:
        rep["status"] = "AUDIT_FAILED"; rep["failures"] = ["merge(ta,kab) != merge(kab,ta)"]
        out.mkdir(parents=True, exist_ok=True); (out / "cmerge_audit.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n"); sys.exit(2)
    out.mkdir(parents=True, exist_ok=True)
    st.save_file(ab, str(dst))
    meta = {"schema": "upb-r1-acquisition/1", "arm": "cmerge", "step": 4000, "base_model_sha256": base_sha,
            "plan_sha256": "none (research merge; evaluated with u7_gen.py, no plan guard)", "label": "RESEARCH_ONLY_EOS_LIMITED",
            "rule": "additive: merged = delta_ta + delta_kab (fp32, every tensor; overlapping table rows summed)",
            "parents": {k: rep[f"parent_{k}"] for k in ("ta", "kab")}, "never_a_training_parent": True, "never_production": True,
            "never_cum3_input": True, "merged_sha256": sha(dst), "tool": "regression/cumulative3/cmerge_delta.py"}
    dst.with_suffix(".json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
    rep.update(status="COMPLETE", merged=str(dst), merged_sha256=meta["merged_sha256"])
    (out / "cmerge_audit.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: rep[k] for k in ("status", "layout", "order_parity_bitwise", "merged_minus_kab_vs_ta_max_abs",
                                          "sequential_vs_merged_application_max_abs", "tied_candidates")}, ensure_ascii=False))
    print("per_layer", json.dumps(rep["per_layer"]))
    print("table", json.dumps({k: v for k, v in rep.get("table_rows", {}).items() if k != "overlap_rows_top_kab_norm"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
