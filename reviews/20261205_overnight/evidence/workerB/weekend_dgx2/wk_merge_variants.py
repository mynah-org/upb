#!/usr/bin/env python3
"""Weekend DGX2 B25 merge variants (DGX2_PLAN_REVISED.md B25; research lineage, never a training parent for production,
never a CUM3 / selector input). CPU. Inputs: the pinned base-relative deltas B11 (sha a65b2fed...) and KC (1a900715...)
on Mixed23 (08d0698a...), stock EOS head (no out_eos key).
Audits (any failure -> exit 2, nothing written): file sha256 == pinned; meta base_model_sha256 == sha256(hf_v3 model);
identical key sets / shapes / dtype fp32; every key a backbone parameter of that shape; no out_eos key.
Variants (fp32, tensor by tensor):
  sum11    = ta + kab                         (reproduces the historical C-MERGE additive delta; sha compared to 76faf5a6...)
  c75_75   = .75 ta + .75 kab
  c1_75    = 1 ta + .75 kab
  conflict = (ta + kab) / 2 on every tensor of the top sign-conflict quartile layers (recomputed from the deltas: the six
             layers with the highest sign-conflict fraction), ta + kab elsewhere; table rows: overlapping rows (both
             donors non-zero) averaged, non-overlapping rows kept (sum, one donor is zero there).
usage: wk_merge_variants.py OUT_DIR"""
import hashlib, json, re, sys
from pathlib import Path
import torch, safetensors.torch as st
from safetensors import safe_open
E = Path.home() / "upb-remote-evacuation-20261129"; M = E / "upb-remote/hf_v3"; TABLE = "conditioner.embed.weight"
TA = E / "worker-runtime/dgx2/runs/B11-ta3-lora4000-20261204T031320Z/train/delta_004000.safetensors"
KAB = E / "worker-runtime/dgx2/runs/KC-kab1c-twin-lora-20261204T061654Z/train/delta_004000.safetensors"
PIN = {"ta": "a65b2fedfd2ed82d5ce6aa5c7d80893de1a490738a793e208277ab909454bee9", "kab": "1a90071546fa612b32dfc46b94638ee91c17a96e0f1b75c6e7a353cd4bc33ec4"}
HIST_SUM = "76faf5a60e29ade0a9294acd25a87725bede796d533a9d9011ab80cc53cbea4c"
SPEC_LAYERS = [8, 9, 10, 11, 12, 18]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
out = Path(sys.argv[1])
if out.exists(): sys.exit(f"refusing to overwrite {out}")
bad, rep = [], {"schema": "wk-merge-variants/1", "label": "RESEARCH_ONLY_EOS_LIMITED"}
base_sha = sha(M / "model.safetensors"); rep["base_model_sha256"] = base_sha
d, metas = {}, {}
for n, p in (("ta", TA), ("kab", KAB)):
    s = sha(p); m = json.loads(p.with_suffix(".json").read_text()); metas[n] = m
    rep[f"parent_{n}"] = {"file": str(p), "sha256": s, "pinned": PIN[n], "base_model_sha256": m["base_model_sha256"], "step": m["step"]}
    if s != PIN[n]: bad.append(f"{n}: sha {s[:12]} != pinned {PIN[n][:12]}")
    if m["base_model_sha256"] != base_sha: bad.append(f"{n}: base sha mismatch")
    d[n] = st.load_file(str(p))
a, b = d["ta"], d["kab"]
with safe_open(str(M / "model.safetensors"), "pt") as f:
    bkeys = set(f.keys()); bshape = {k: tuple(f.get_slice(k).get_shape()) for k in bkeys}
if set(a) != set(b): bad.append("key sets differ")
for k in a:
    if k not in b: continue
    if a[k].shape != b[k].shape or a[k].dtype != torch.float32 or b[k].dtype != torch.float32: bad.append(f"{k}: shape/dtype")
    if "out_eos" in k: bad.append(f"{k}: EOS head key")
    mk = next((x for x in (k, f"flow.{k}", f"flow_lm.{k}") if x in bkeys), None)
    if mk is None or bshape[mk] != tuple(a[k].shape): bad.append(f"{k}: not a backbone parameter")
lay = {}
for k in a:
    mm = re.search(r"layers\.(\d+)\.", k)
    if not mm: continue
    x, y = a[k].flatten(), b[k].flatten(); nz = (x != 0) & (y != 0)
    g = lay.setdefault(int(mm.group(1)), [0, 0]); g[0] += int(((x * y) < 0).sum()); g[1] += int(nz.sum())
conf = {L: g[0] / max(1, g[1]) for L, g in lay.items()}
order = sorted(conf, key=lambda L: -conf[L]); q = max(1, len(order) // 4); top = sorted(order[:q])
rep["conflict"] = {"per_layer_sign_conflict": {str(L): round(conf[L], 4) for L in sorted(conf)}, "top_quartile_recomputed": top,
                   "spec_listed": SPEC_LAYERS, "agrees_with_spec": top == SPEC_LAYERS,
                   "note": "rule = top sign-conflict quartile (PREREG_CMERGE Amendment 1 (b)); the recomputed set is used"}
if bad:
    rep["status"] = "AUDIT_FAILED"; rep["failures"] = bad; print(json.dumps(bad)); sys.exit(2)
ra, rb = a[TABLE].abs().sum(1) > 0, b[TABLE].abs().sum(1) > 0; ov = ra & rb
rep["table"] = {"touched_ta": int(ra.sum()), "touched_kab": int(rb.sum()), "overlap": int(ov.sum())}
def L_of(k):
    mm = re.search(r"layers\.(\d+)\.", k); return int(mm.group(1)) if mm else None
V = {"sum11": lambda k: a[k] + b[k], "c75_75": lambda k: .75 * a[k] + .75 * b[k], "c1_75": lambda k: a[k] + .75 * b[k]}
def conflict(k):
    if k == TABLE:
        t = a[k] + b[k]; t[ov] = (a[k][ov] + b[k][ov]) / 2; return t
    return (a[k] + b[k]) / 2 if L_of(k) in top else a[k] + b[k]
V["conflict"] = conflict
out.mkdir(parents=True)
for name, fn in V.items():
    t = {k: fn(k).contiguous() for k in a}
    p = out / f"delta_{name}.safetensors"; st.save_file(t, str(p)); s = sha(p)
    meta = {"schema": "upb-r1-acquisition/1", "arm": name, "step": 4000, "base_model_sha256": base_sha,
            "plan_sha256": "none (research merge variant; evaluated with wk_gen.py / u7_gen.py, no plan guard)", "label": "RESEARCH_ONLY_EOS_LIMITED",
            "rule": __doc__.split("usage")[0].split("Variants")[1].strip(), "parents": {k: rep[f"parent_{k}"] for k in ("ta", "kab")},
            "never_production": True, "never_cum3_input": True, "sha256": s, "tool": "regression/weekend_dgx2/wk_merge_variants.py"}
    if name == "conflict": meta["conflict_layers"] = top
    p.with_suffix(".json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
    rep[name] = {"file": str(p), "sha256": s, "max_abs": max(float(v.abs().max()) for v in t.values())}
    del t
rep["sum11_reproduces_historical_cmerge"] = rep["sum11"]["sha256"] == HIST_SUM
rep["status"] = "COMPLETE"
(out / "variants_audit.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n")
print(json.dumps({k: rep[k] for k in ("status", "conflict", "table", "sum11_reproduces_historical_cmerge")}))
for n in V: print(n, rep[n]["sha256"])
