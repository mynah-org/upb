"""Kabyle h / ħ: how the tokenizer cuts h and ħ, and how the K1 adapter's TEXT TABLE moved the rows involved (CPU, read-only).
Question it answers before choosing the contrastive term: is the h -> ħ drift visible in the shared table rows (then a
table-row anchor / margin is a sensible lever) or not (then the drift lives in the contextual LoRA path)?
usage: table_drift.py OUT.json"""
import collections, glob, json, sys
from pathlib import Path
import safetensors.torch as st
import torch
from tokenizers import Tokenizer

S = Path.home() / "fable-upb-staging"; E = Path.home() / "upb-remote-evacuation-20261129"
M = E / "upb-remote/hf_v3"; RUNS = E / "worker-runtime/dgx2/runs"
tok = Tokenizer.from_file(str(M / "tokenizer.json"))
plan = json.load(open(S / "run/kab1c/plan.json"))
kab = [x for k in ("train_target", "train_twin") for x in plan["roles"][k]]
rep = plan["roles"]["train_replay"]

def pieces(text):
    e = tok.encode(text); return list(zip(e.ids, e.tokens))

cnt = {"kab": collections.Counter(), "replay": collections.Counter()}
for name, rows in (("kab", kab), ("replay", rep)):
    for r in rows:
        for i, p in pieces(r["text"]):
            if "ħ" in p or ("h" in p and "ħ" not in p):
                cnt[name][(i, p)] += 1
out = {"single": {c: pieces(c) for c in ("h", "ħ", "ah", "aħ", "ha", "ħa", "ahat", "yelhan", "θħuna")},
       "kab_pieces_with_h_or_ħ": [[i, p, n] for (i, p), n in cnt["kab"].most_common(40)],
       "replay_pieces_with_h": [[i, p, n] for (i, p), n in cnt["replay"].most_common(25)]}
base = st.load_file(str(M / "model.safetensors"))
T0 = base["flow_lm.conditioner.embed.weight"].float()
def row_report(D, ids):
    rep = {}
    for i in ids:
        d = D[i]; rep[str(i)] = {"base_norm": round(float(T0[i].norm()), 4), "delta_norm": round(float(d.norm()), 4),
                                 "rel": round(float(d.norm() / T0[i].norm()), 4)}
    return rep
kab_ids = [i for (i, p), n in cnt["kab"].most_common(40)]
tab = {}
for run in ("K1-kab1b-lora", "K1-kab1b-table_only", "K1-kab1b-replay_only"):
    d = sorted(glob.glob(str(RUNS / f"{run}-2*")))
    if not d: continue
    f = Path(d[-1]) / "train/delta_004000.safetensors"
    if not f.exists(): continue
    D = st.load_file(str(f))["conditioner.embed.weight"].float()
    allrel = (D.norm(dim=1) / T0.norm(dim=1).clamp_min(1e-6))
    h_ids = [i for (i, p) in cnt["kab"] if "h" in p and "ħ" not in p]; x_ids = [i for (i, p) in cnt["kab"] if "ħ" in p]
    # cosine between the mean h-piece row and the mean ħ-piece row, before and after (h-only pieces vs ħ pieces)
    def mean_row(T, ids): return T[ids].mean(0)
    T1 = T0 + D
    cos = lambda a, b: round(float(torch.nn.functional.cosine_similarity(a, b, dim=0)), 4)
    # direction check: does Δ(h rows) point towards the ħ rows? projection of Δh on (ħ - h) unit direction
    proj = {}
    for i in h_ids[:15]:
        best = max(x_ids, key=lambda j: cnt["kab"][(j, tok.id_to_token(j))])
        u = (T0[best] - T0[i]); u = u / u.norm()
        proj[f"{i}:{tok.id_to_token(i)}"] = {"delta_dot_dir_to_" + tok.id_to_token(best): round(float(D[i] @ u), 4), "delta_norm": round(float(D[i].norm()), 4),
                                              "cos_before": cos(T0[i], T0[best]), "cos_after": cos(T1[i], T1[best])}
    tab[run] = {"rows_changed": int((D.abs().sum(1) > 0).sum()), "median_rel_change_changed_rows": round(float(allrel[D.abs().sum(1) > 0].median()), 4),
                "h_pieces": row_report(D, h_ids[:15]), "ħ_pieces": row_report(D, x_ids[:10]),
                "cos_mean_h_vs_mean_ħ": [cos(mean_row(T0, h_ids), mean_row(T0, x_ids)), cos(mean_row(T1, h_ids), mean_row(T1, x_ids))],
                "h_delta_towards_ħ": proj}
out["table_delta_4000"] = tab
json.dump(out, open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1)[:6000])
