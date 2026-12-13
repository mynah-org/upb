# Is the averaged model a LAGGED copy of the raw path, or does it also remove noise? Weight space, saved checkpoints only (CPU).
import torch, os, sys, json, glob, re
H = os.path.expanduser; STRIDE = 16
def vecs(path, keys=None, want="both"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    ema = ck.get("ema") or {}
    raw = {**{"model." + k: v for k, v in ck["model"].items()}, **{"cpe." + k: v for k, v in (ck.get("cpe") or {}).items()}}
    keys = keys or sorted(k for k in ema if k in raw and hasattr(ema[k], "is_floating_point") and ema[k].is_floating_point() and raw[k].shape == ema[k].shape)
    f = lambda d: torch.cat([d[k].float().flatten()[::STRIDE] for k in keys]).double()
    out = (f(raw), f(ema), len(keys), (ck.get("config") or {}).get("ema_decay"))
    del ck; return out
def run(name, start_vec, files, beta, keys=None):
    print("==", name, "beta", beta)
    path = [(0, start_vec)]; e_pred = start_vec.clone(); res = []
    for st, fp in files:
        raw, ema, nk, _ = vecs(fp, keys)
        s0, r0 = path[-1]; n = st - s0
        w = sum((1 - beta) * beta ** (n - j) * (j / n) for j in range(1, n + 1))
        e_pred = beta ** n * e_pred + (1 - beta ** n) * r0 + w * (raw - r0)
        path.append((st, raw))
        d = raw - start_vec; g = ema - raw; gp = e_pred - raw
        alpha = float((ema - start_vec) @ d / (d @ d))
        # nearest point of the saved raw path to the averaged weights
        best = (1e99, None)
        for (sa, ra), (sb, rb) in zip(path, path[1:]):
            u = rb - ra; t = float(((ema - ra) @ u) / (u @ u)); t = min(1, max(0, t))
            dist = float((ema - (ra + t * u)).norm()); best = min(best, (dist, sa + t * (sb - sa)))
        row = {"step": st, "travel": round(float(d.norm()), 3), "ema_minus_raw_over_travel": round(float(g.norm() / d.norm()), 3), "progress_fraction": round(alpha, 3),
               "cos_gap_vs_smooth_lag": round(float(g @ gp / (g.norm() * gp.norm() + 1e-30)), 3), "smooth_lag_norm_over_gap": round(float(gp.norm() / g.norm()), 3),
               "gap_unexplained_by_smooth_lag": round(float((g - gp).norm() / g.norm()), 3), "nearest_raw_step_on_path": round(best[1]), "dist_to_path_over_gap": round(best[0] / float(g.norm()), 3)}
        print(json.dumps(row)); res.append(row)
    return res
A = H("~/fable-upb-staging/regression/upb_native_r9/runs/W2-HYBRID/train/")
out = {}
pck = torch.load(A + "checkpoint_008000.pt", map_location="cpu", weights_only=False); pema = pck["ema"]; del pck
for arm in sys.argv[1:]:
    fs = sorted(glob.glob(H(f"~/upb-runtime/exp/nc1/{arm}/train/checkpoint_*.pt")))
    ck = torch.load(fs[0], map_location="cpu", weights_only=False)
    raw = {**{"model." + k: v for k, v in ck["model"].items()}, **{"cpe." + k: v for k, v in (ck.get("cpe") or {}).items()}}
    keys = sorted(k for k in ck["ema"] if k in raw and k in pema and ck["ema"][k].is_floating_point() and raw[k].shape == ck["ema"][k].shape == pema[k].shape); del ck, raw
    pe = torch.cat([pema[k].float().flatten()[::STRIDE] for k in keys]).double()
    out[arm] = run(arm + " (continuation from the anchor's EMA; %d keys)" % len(keys), pe, [(int(re.search(r"_(\d+)\.pt", f).group(1)), f) for f in fs], 0.999, keys)
json.dump(out, open(H("~/upb-runtime/audit/ema_lag_cont_20261213.json"), "w"), indent=1)
