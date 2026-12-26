"""Synthetic leave-one-combination-out (LOCO) test: additive vs low-rank bilinear composer.

Mac-only, CPU, deterministic. Mirrors the hybrid_v3 front-end structure in miniature
(upbn/encoder.py:444-452): a host/core term plus a per-modifier term, where the
alternative adds a *zero-initialised* low-rank bilinear host x modifier residual

    inter(host, mod) = U @ ((V @ core(host)) * E[mod])      V: d->r, E: n_mod x r, U: r->d

exactly as inter_out is zero-initialised in the real encoder (encoder.py:196),
so at initialisation both models are the same gated-additive map.

The additive control is given a matched-parameter *additive* extra pathway
    extra(host, mod) = Ua @ (Ha[host] + Ea[mod])
which stays additive (no host x modifier product) but spends the same number of
parameters the bilinear term spends. Extra params per rank: bilinear r*(2d+n_mod),
additive-extra r*(d+n_host+n_mod). With d=32, n_host=20, n_mod=6, r_b=8, r_a=10:
bilinear total 1392, additive total 1412 (additive has 20 *more* params, 1.4%).

Ground-truth regimes (true host/modifier vectors drawn per replicate):
  A  additive exact:        y = h + m
  B  bilinear interaction:  y = h + m + U_t((V_t h) * E_t[mod])   (bilinear family)
  C  generic nonlinear:     y = h + m + tanh(h W_t) @ S_t[mod]    (NOT bilinear family)
Interaction terms in B/C are rescaled to mean norm 1.2 (host norm 3.0, modifier norm 2.0).

Split: for each modifier, 3 hosts are held out (18 of 120 combos); every held host and
every modifier is seen in training with other partners (compositional split).
Train targets carry N(0, 0.02) observation noise; test targets are clean.

Run:  python3 reviews/20261228_archwindow/composer_prototype.py
Writes composer_prototype_results.json next to this script.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

torch.set_num_threads(1)

D, N_HOST, N_MOD = 32, 20, 6
R_BILINEAR, R_ADDITIVE = 8, 10
STEPS, LR = 4000, 0.02
NOISE = 0.02
REPS = 5
HELD_OFFSETS = (0, 7, 13)


def held_out_pairs() -> set[tuple[int, int]]:
    pairs = set()
    for m in range(N_MOD):
        for off in HELD_OFFSETS:
            pairs.add(((m * 3 + off) % N_HOST, m))
    return pairs


class Additive(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.host = torch.nn.Embedding(N_HOST, D)
        self.mod = torch.nn.Embedding(N_MOD, D)
        self.host_x = torch.nn.Embedding(N_HOST, R_ADDITIVE)
        self.mod_x = torch.nn.Embedding(N_MOD, R_ADDITIVE)
        self.out_x = torch.nn.Linear(R_ADDITIVE, D, bias=False)
        torch.nn.init.normal_(self.host.weight, std=0.5)
        torch.nn.init.normal_(self.mod.weight, std=0.5)
        torch.nn.init.normal_(self.host_x.weight, std=0.3)
        torch.nn.init.normal_(self.mod_x.weight, std=0.3)
        torch.nn.init.zeros_(self.out_x.weight)  # starts exactly additive

    def forward(self, h, m):
        return self.host(h) + self.mod(m) + self.out_x(self.host_x(h) + self.mod_x(m))


class Bilinear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.host = torch.nn.Embedding(N_HOST, D)
        self.mod = torch.nn.Embedding(N_MOD, D)
        self.v = torch.nn.Linear(D, R_BILINEAR, bias=False)
        self.e = torch.nn.Embedding(N_MOD, R_BILINEAR)
        self.u = torch.nn.Linear(R_BILINEAR, D, bias=False)
        torch.nn.init.normal_(self.host.weight, std=0.5)
        torch.nn.init.normal_(self.mod.weight, std=0.5)
        torch.nn.init.normal_(self.v.weight, std=0.3)
        torch.nn.init.normal_(self.e.weight, std=0.5)
        torch.nn.init.zeros_(self.u.weight)  # starts exactly additive, like inter_out

    def forward(self, h, m):
        core = self.host(h)
        return core + self.mod(m) + self.u(self.v(core) * self.e(m))


def make_truth(regime: str, seed: int):
    g = torch.Generator().manual_seed(1000 + seed)
    hosts = torch.randn(N_HOST, D, generator=g)
    hosts = hosts / hosts.norm(dim=1, keepdim=True) * 3.0
    mods = torch.randn(N_MOD, D, generator=g)
    mods = mods / mods.norm(dim=1, keepdim=True) * 2.0
    inter = torch.zeros(N_HOST, N_MOD, D)
    if regime == "B_bilinear":
        vt = torch.randn(D, R_BILINEAR, generator=g) * 0.5
        et = torch.randn(N_MOD, R_BILINEAR, generator=g)
        ut = torch.randn(R_BILINEAR, D, generator=g) * 0.5
        proj = hosts @ vt  # 20 x r
        for m in range(N_MOD):
            inter[:, m] = (proj * et[m]) @ ut
    elif regime == "C_generic_nonlinear":
        wt = torch.randn(D, 12, generator=g) * 0.4
        st = torch.randn(N_MOD, 12, D, generator=g) * 0.3
        act = torch.tanh(hosts @ wt)  # 20 x 12
        for m in range(N_MOD):
            inter[:, m] = act @ st[m]
    if regime != "A_additive":
        mean_norm = inter.norm(dim=-1).mean()
        inter = inter * (1.2 / mean_norm)
    y = hosts[:, None, :] + mods[None, :, :] + inter
    return y, float(inter.norm(dim=-1).mean())


def train_eval(model, y_true, train_idx, test_idx, seed):
    torch.manual_seed(seed)
    # paired init: Additive and Bilinear draw host/mod first from the same seed state
    model = model()
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    th = torch.tensor([p[0] for p in train_idx])
    tm = torch.tensor([p[1] for p in train_idx])
    g_noise = torch.Generator().manual_seed(7000 + seed)
    ytr = y_true[th, tm] + NOISE * torch.randn(len(train_idx), D, generator=g_noise)
    for _ in range(STEPS):
        opt.zero_grad()
        loss = F.mse_loss(model(th, tm), ytr)
        loss.backward()
        opt.step()
    with torch.no_grad():
        eh = torch.tensor([p[0] for p in test_idx]); em = torch.tensor([p[1] for p in test_idx])
        pred = model(eh, em); true = y_true[eh, em]
        rel = ((pred - true) ** 2).sum(-1) / (true ** 2).sum(-1)
        cos = F.cosine_similarity(pred, true, dim=-1)
        pred_tr = model(th, tm); true_tr = y_true[th, tm]
        rel_tr = ((pred_tr - true_tr) ** 2).sum(-1) / (true_tr ** 2).sum(-1)
    return float(rel.mean()), float(cos.mean()), float(rel_tr.mean())


def main():
    t0 = time.time()
    held = held_out_pairs()
    all_pairs = [(h, m) for h in range(N_HOST) for m in range(N_MOD)]
    train_idx = [p for p in all_pairs if p not in held]
    test_idx = sorted(held)
    assert len(train_idx) == 102 and len(test_idx) == 18
    n_add = sum(p.numel() for p in Additive().parameters())
    n_bil = sum(p.numel() for p in Bilinear().parameters())
    print(f"params: additive={n_add}  bilinear={n_bil}  (additive has {n_add-n_bil} more)")
    print(f"split: train={len(train_idx)} heldout={len(test_idx)}  steps={STEPS} lr={LR} noise={NOISE}")

    results = {"params": {"additive": n_add, "bilinear": n_bil}, "regimes": {}}
    for regime in ("A_additive", "B_bilinear", "C_generic_nonlinear"):
        rows = {"additive": [], "bilinear": []}
        for rep in range(REPS):
            y, inter_norm = make_truth(regime, rep)
            for name, cls in (("additive", Additive), ("bilinear", Bilinear)):
                rel, cos, rel_tr = train_eval(cls, y, train_idx, test_idx, seed=100 + rep)
                rows[name].append({"rep": rep, "held_rel_mse": rel, "held_cos": cos,
                                   "train_rel_mse": rel_tr, "inter_norm": inter_norm})
        results["regimes"][regime] = rows
        print(f"\n== {regime} (mean inter norm={rows['additive'][0]['inter_norm']:.2f}) ==")
        for name in ("additive", "bilinear"):
            r = rows[name]
            hm = torch.tensor([x["held_rel_mse"] for x in r])
            hc = torch.tensor([x["held_cos"] for x in r])
            tm_ = torch.tensor([x["train_rel_mse"] for x in r])
            print(f"  {name:9s} heldout relMSE {hm.mean():.4f} +- {hm.std():.4f} | cos {hc.mean():.4f} | train relMSE {tm_.mean():.4f}")
            print(f"            per-rep held relMSE: {[round(float(v),4) for v in hm]}")

    out = Path(__file__).with_name("composer_prototype_results.json")
    out.write_text(json.dumps(results, indent=1))
    print(f"\n[{time.time()-t0:.1f}s] wrote {out}")


if __name__ == "__main__":
    main()
