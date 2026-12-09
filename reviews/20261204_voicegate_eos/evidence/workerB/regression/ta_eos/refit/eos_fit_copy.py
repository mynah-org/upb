"""Track A1 step 2: refit of the EOS head on the dumped trajectories (fit split), with the 21-language D1 tool unchanged
(logistic regression towards the existing head, item-balanced, bias set so that the production rule fires early on at most
2 % of the fit items), then OFFLINE replay on the eval split: first step whose logit exceeds the threshold, old head vs new.
Offline replay is not a free-running result (after an earlier stop the trajectory would differ). CPU.
usage: eos_fit.py DUMP_RUN_DIR/eos OUT_DIR [L2]"""
import json, sys, subprocess, collections, statistics, glob
from pathlib import Path
import numpy as np, torch, safetensors.torch
E = Path.home() / "upb-remote-evacuation-20261129"; src, out = Path(sys.argv[1]), Path(sys.argv[2]); l2 = sys.argv[3] if len(sys.argv) > 3 else "1e-3"; out.mkdir(parents=True, exist_ok=True)
TOOL = sorted(glob.glob(str(Path.home() / "frankenstein-lab/code-*/labs/phoneme_tts/eos_head_refit.py")))[-1]
R = [json.loads(l) for f in sorted(src.glob("index_*.jsonl")) for l in open(f)]
st = safetensors.torch.load_file(str(E / "upb-remote/hf_v3/model.safetensors")); kw = [k for k in st if k.endswith("out_eos.weight")][0]
torch.save({"weight": st[kw].float().reshape(-1), "bias": st[kw.replace("weight", "bias")].float().reshape(1)}, out / "head_orig.pt")
tags = sorted({f"{r['regime']}_{r['system']}" for r in R}); fits = []
for tag in tags:
    items = {f"{r['language']}|{r['id']}|v": {k: r[k] for k in ("ok", "why", "end_min", "end_max", "text", "energy_end", "ctc_end", "cer") if k in r} for r in R if f"{r['regime']}_{r['system']}" == tag and r["split"] == "fit"}
    json.dump({"items": items}, open(out / f"labels_fit_{tag}.json", "w"), ensure_ascii=False); fits += ["--fit", f"{src / 'dump' / tag}:{out / f'labels_fit_{tag}.json'}"]
cmd = [sys.executable, TOOL, "fit", *fits, "--head", str(out / "head_orig.pt"), "--out", str(out / "head_refit.pt"), "--branch", "cfg", "--cfg", "1", "--l2", l2]
print(subprocess.run(cmd, capture_output=True, text=True).stdout[-600:], flush=True)
H = {"orig": torch.load(out / "head_orig.pt"), "refit": torch.load(out / "head_refit.pt", weights_only=False)}
FPS, THR = 12.5, -1.0; rep = {}
for split in ("fit", "eval"):
    c = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in R:
        if r["split"] != split or not r["ok"]: continue
        z = np.load(src / "dump" / f"{r['regime']}_{r['system']}" / r["language"] / f"{r['id']}.v.npz")["zc"]
        for hn, h in H.items():
            lg = z @ h["weight"].numpy() + float(h["bias"].reshape(-1)[0]); t = next((k for k, v in enumerate(lg) if v > THR), None)
            for key in ((r["kind"], "all", "all"), (r["kind"], r["regime"], r["system"]), ("ALL", r["regime"], "all"), ("ALL", "all", r["system"]), ("ALL", "all", "all")):
                c[key][hn].append(None if t is None else t / FPS - r["end_min"])
    for key, d in sorted(c.items()):
        row = {}
        for hn, v in d.items():
            x = [a for a in v if a is not None]
            row[hn] = {"n": len(v), "early": round(sum(a < -0.1 for a in x) / len(v), 3), "late_gt_0.6s": round((sum(a > 0.6 for a in x) + len(v) - len(x)) / len(v), 3), "never": len(v) - len(x), "median_delay_s": round(statistics.median(x), 2) if x else None}
        rep[f"{split}|" + "|".join(key)] = row
        if key[1] == "all" or key[0] == "ALL": print(split, "|".join(key).ljust(34), " ".join(f"{hn}: n {a['n']} early {a['early']:.2f} late {a['late_gt_0.6s']:.2f} med {a['median_delay_s']}" for hn, a in row.items()), flush=True)
json.dump({"labelled": collections.Counter(f"{r['split']}|{r['kind']}|{'ok' if r['ok'] else r.get('why')}" for r in R), "replay": rep, "l2": l2, "tool": TOOL}, open(out / "replay.json", "w"), indent=1)
w0, w1 = H["orig"]["weight"], H["refit"]["weight"]; print("cos(orig, refit) %.4f  bias %.3f -> %.3f" % (float(torch.nn.functional.cosine_similarity(w0[None], w1[None])[0]), float(H["orig"]["bias"]), float(H["refit"]["bias"].reshape(-1)[0]))); print("DONE")
