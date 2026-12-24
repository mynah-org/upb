"""M1 MLP probe (BD_PREREG probe-family check, worker CPU torch).
Trains 1-hidden-layer MLP (128) on BASE train items per feature tap,
tests terminal AUC on suffix/mismatch + MAE on pause/slow/fast/trunc.
Speaker split identical to m1_analysis (even speakers train).
usage: m1_mlp.py ROOT MANIFEST_PT OUT.json [feat ...]
"""
import importlib.util, json, os, sys
import numpy as np

spec = importlib.util.spec_from_file_location("m1a", "/tmp/m1_analysis.py")
m1a = importlib.util.module_from_spec(spec); spec.loader.exec_module(m1a)

def main():
    root, manifest_pt, out_path = sys.argv[1:4]
    feats_want = sys.argv[4:] or ["z", "L4", "L12", "L20"]
    import torch, torch.nn as nn
    torch.set_num_threads(4)
    man = {}
    for l in open(manifest_pt):
        if l.strip():
            r = json.loads(l)
            if r.get("filename"): man[r["filename"]] = r
    cells = ["ptbase", "ptslow", "ptfast", "ptpause", "pttrunc", "ptsuffix", "ptmismatch"]
    data = {c: m1a.cell_arrays(root, c, man) for c in cells}
    base = data["ptbase"]
    tr_spk = m1a.speaker_split(base)
    def split(rows):
        return ([r for r in rows if str(r["speaker"]) in tr_spk],
                [r for r in rows if str(r["speaker"]) not in tr_spk])
    base_tr, base_te = split(base)
    results = {"feats": {}}
    for fk in feats_want:
        Xtr = np.concatenate([r["feats"][fk] for r in base_tr]).astype(np.float32)
        ytr = np.concatenate([r["p"] for r in base_tr]).astype(np.float32)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Xn = (Xtr - mu) / sd
        model = nn.Sequential(nn.Linear(Xn.shape[1], 128), nn.GELU(),
                              nn.Linear(128, 1))
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        Xt = torch.from_numpy(Xn); yt = torch.from_numpy(ytr)
        n = len(Xt); g = torch.Generator().manual_seed(0)
        for ep in range(60):
            perm = torch.randperm(n, generator=g)
            for i in range(0, n, 4096):
                idx = perm[i:i+4096]
                opt.zero_grad()
                pred = model(Xt[idx]).squeeze(-1)
                loss = torch.nn.functional.huber_loss(pred, yt[idx], delta=0.1)
                loss.backward(); opt.step()
        def predict(rows):
            out = {}
            with torch.no_grad():
                for r in rows:
                    X = (r["feats"][fk].astype(np.float32) - mu) / sd
                    p = model(torch.from_numpy(X)).squeeze(-1).numpy()
                    out[r["filename"]] = {"terminal": float(p[-1]), "pred": p, "row": r}
            return out
        res = {}
        base_ev = predict(base_te)
        base_term = [v["terminal"] for v in base_ev.values()]
        thr = float(np.quantile(base_term, 0.05)) if base_term else None
        for c in cells:
            _, te = split(data[c])
            if not te: continue
            ev = predict(te)
            maes = []
            for v in ev.values():
                m = v["row"]["active"]
                maes.append(float(np.mean(np.abs(v["pred"][m] - v["row"]["p"][m]))))
            entry = {"mae": float(np.mean(maes)) if maes else None}
            if m1a.KIND.get(c) in ("suffix", "mismatch"):
                neg = [v["terminal"] for v in ev.values()]
                entry["terminal_auc_vs_base"] = m1a.auc(base_term, neg)
                entry["false_complete_at_base95"] = float(np.mean([t >= thr for t in neg])) if thr is not None else None
            res[c] = entry
        results["feats"][fk] = res
        print("MLP", fk, {c: (round(res[c]["mae"],3) if res[c]["mae"] is not None else None) for c in cells})
    json.dump(results, open(out_path, "w"), indent=1)
    print("wrote", out_path)

if __name__ == "__main__":
    main()
