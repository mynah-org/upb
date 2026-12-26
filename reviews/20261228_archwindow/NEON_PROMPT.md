You are an independent ML/scientific co-reviewer (Neon High). Read-only review. Do NOT edit files, run commands, access credentials, or grant GO. First line of your reply MUST confirm: the END OF INPUT marker at the end of this bundle, and the number of embedded files. Classify measured facts vs hypotheses. End with a clear verdict per item.

CONTEXT: UPB builds one shared universal phonetic backbone (Pocket-TTS-derived flow-matching TTS) whose phonetic encoder composes a host/core term with modifier features (FILE 2 shows the real code: gated additive + zero-init interaction MLP). This Mac-only window produced four architecture studies. Your job: judge which proposals are genuinely NEW hypotheses vs re-runs of falsified historical forms, and attack their identifiability.

FILE 1 (composer prototype, CPU synthetic, coordinator-rerun verbatim): low-rank bilinear host x modifier composer vs matched-parameter additive control, leave-one-combination-out. Results: regime A (additive truth) additive relMSE 0.0003 vs bilinear 0.0212; regime B (bilinear truth) bilinear 0.0007 vs additive 0.1616; regime C (generic nonlinear truth) additive 0.1378 vs bilinear 0.2034 (bilinear overfits train). Full script + results JSON embedded.

Q1 Composer: does this evidence license a LAN bilinear-composer experiment, or is regime-C (generic interaction, where bilinear loses) the realistic prior for phonetics? What real-data measurement distinguishes bilinear-family interaction from generic before spending GPU-h? Is zero-init transplant at fork sound?

Q2 Plasticity (FILE 3): escalation L1 front-only -> L2 shared composer -> L3 selective layers -> L4 joint, with graft-vs-freeze separation. Are the escalation criteria (CI-ruled saturation) falsifiable as written? Is the smallest LAN experiment (L3 vs L4 Georgian ejectives on KAEJ2AR2 anchor, ~1-2 GPU-h precedent-estimated) actually discriminating given panel n=14-16? What confounders remain?

Q3 Articulatory recognizer (FILE 4): factorized trait heads extending existing ka/STIT probes, validity mask + abstention. Is the trait factorization identifiable from the pinned frontend + codec latents at their tiers? Where does the design still depend on a closed IPA vocabulary (trait table from phonetics_v2)? Cheapest LAN falsifier?

Q4 Joint supervision (FILE 5): flow-matching primary + aux progress/boundary heads from words[] at 12.5fps, gradient-conflict ladder, frozen-head screen first. Is the frozen-backbone-first staging sufficient to attribute effects? Biggest leakage/shortcut remaining (internal plan vs realized acoustics)? Is matched-compute control adequate given eval ~ training cost?

For each: verdict (PROCEED / REVISE / DROP), the single most decisive experiment, and what result would make you drop the proposal. Flag any claim in the docs that contradicts the embedded code/results.

===== FILE 1: composer_prototype.py + results =====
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


--- composer_prototype_results.json ---
{
 "params": {
  "additive": 1412,
  "bilinear": 1392
 },
 "regimes": {
  "A_additive": {
   "additive": [
    {
     "rep": 0,
     "held_rel_mse": 0.00034814138780348003,
     "held_cos": 0.9998291730880737,
     "train_rel_mse": 0.0002611449745018035,
     "inter_norm": 0.0
    },
    {
     "rep": 1,
     "held_rel_mse": 0.00034916825825348496,
     "held_cos": 0.9998286366462708,
     "train_rel_mse": 0.00025658291997388005,
     "inter_norm": 0.0
    },
    {
     "rep": 2,
     "held_rel_mse": 0.0003866472980007529,
     "held_cos": 0.999811589717865,
     "train_rel_mse": 0.0003197067999280989,
     "inter_norm": 0.0
    },
    {
     "rep": 3,
     "held_rel_mse": 0.0002924109867308289,
     "held_cos": 0.9998589754104614,
     "train_rel_mse": 0.0002667082007974386,
     "inter_norm": 0.0
    },
    {
     "rep": 4,
     "held_rel_mse": 0.00029190280474722385,
     "held_cos": 0.999858021736145,
     "train_rel_mse": 0.00024214123550336808,
     "inter_norm": 0.0
    }
   ],
   "bilinear": [
    {
     "rep": 0,
     "held_rel_mse": 0.0048072729259729385,
     "held_cos": 0.99788498878479,
     "train_rel_mse": 0.00033473584335297346,
     "inter_norm": 0.0
    },
    {
     "rep": 1,
     "held_rel_mse": 0.04363931342959404,
     "held_cos": 0.9787520170211792,
     "train_rel_mse": 0.0003952437546104193,
     "inter_norm": 0.0
    },
    {
     "rep": 2,
     "held_rel_mse": 0.008984062820672989,
     "held_cos": 0.9962033033370972,
     "train_rel_mse": 0.0002977187978103757,
     "inter_norm": 0.0
    },
    {
     "rep": 3,
     "held_rel_mse": 0.01575469970703125,
     "held_cos": 0.9928103685379028,
     "train_rel_mse": 0.00032144866418093443,
     "inter_norm": 0.0
    },
    {
     "rep": 4,
     "held_rel_mse": 0.03282977268099785,
     "held_cos": 0.9836089015007019,
     "train_rel_mse": 0.0002955832751467824,
     "inter_norm": 0.0
    }
   ]
  },
  "B_bilinear": {
   "additive": [
    {
     "rep": 0,
     "held_rel_mse": 0.1781589686870575,
     "held_cos": 0.9085916876792908,
     "train_rel_mse": 0.09269768744707108,
     "inter_norm": 1.2000000476837158
    },
    {
     "rep": 1,
     "held_rel_mse": 0.15765340626239777,
     "held_cos": 0.9168987274169922,
     "train_rel_mse": 0.08374856412410736,
     "inter_norm": 1.2000001668930054
    },
    {
     "rep": 2,
     "held_rel_mse": 0.12962478399276733,
     "held_cos": 0.9356598258018494,
     "train_rel_mse": 0.08436500281095505,
     "inter_norm": 1.2000000476837158
    },
    {
     "rep": 3,
     "held_rel_mse": 0.1866559237241745,
     "held_cos": 0.9022331237792969,
     "train_rel_mse": 0.09307341277599335,
     "inter_norm": 1.2000000476837158
    },
    {
     "rep": 4,
     "held_rel_mse": 0.1560046225786209,
     "held_cos": 0.9192965030670166,
     "train_rel_mse": 0.08687570691108704,
     "inter_norm": 1.2000000476837158
    }
   ],
   "bilinear": [
    {
     "rep": 0,
     "held_rel_mse": 0.0007426195661537349,
     "held_cos": 0.9996367692947388,
     "train_rel_mse": 0.0003588560502976179,
     "inter_norm": 1.2000000476837158
    },
    {
     "rep": 1,
     "held_rel_mse": 0.0006490380619652569,
     "held_cos": 0.9996938705444336,
     "train_rel_mse": 0.0003566988743841648,
     "inter_norm": 1.2000001668930054
    },
    {
     "rep": 2,
     "held_rel_mse": 0.0006109309033490717,
     "held_cos": 0.9997096657752991,
     "train_rel_mse": 0.00034400803269818425,
     "inter_norm": 1.2000000476837158
    },
    {
     "rep": 3,
     "held_rel_mse": 0.0006946001667529345,
     "held_cos": 0.9996744990348816,
     "train_rel_mse": 0.0003738418745342642,
     "inter_norm": 1.2000000476837158
    },
    {
     "rep": 4,
     "held_rel_mse": 0.0008369358838535845,
     "held_cos": 0.999596893787384,
     "train_rel_mse": 0.0003390416968613863,
     "inter_norm": 1.2000000476837158
    }
   ]
  },
  "C_generic_nonlinear": {
   "additive": [
    {
     "rep": 0,
     "held_rel_mse": 0.14610913395881653,
     "held_cos": 0.92743980884552,
     "train_rel_mse": 0.08371549844741821,
     "inter_norm": 1.2000000476837158
    },
    {
     "rep": 1,
     "held_rel_mse": 0.12849117815494537,
     "held_cos": 0.9365890026092529,
     "train_rel_mse": 0.07558345049619675,
     "inter_norm": 1.2000000476837158
    },
    {
     "rep": 2,
     "held_rel_mse": 0.1374880075454712,
     "held_cos": 0.9312534332275391,
     "train_rel_mse": 0.08191070705652237,
     "inter_norm": 1.2000001668930054
    },
    {
     "rep": 3,
     "held_rel_mse": 0.12807409465312958,
     "held_cos": 0.9371511936187744,
     "train_rel_mse": 0.07995814830064774,
     "inter_norm": 1.2000001668930054
    },
    {
     "rep": 4,
     "held_rel_mse": 0.14908279478549957,
     "held_cos": 0.9256638288497925,
     "train_rel_mse": 0.07749321311712265,
     "inter_norm": 1.2000000476837158
    }
   ],
   "bilinear": [
    {
     "rep": 0,
     "held_rel_mse": 0.2935405373573303,
     "held_cos": 0.902624785900116,
     "train_rel_mse": 0.03796319290995598,
     "inter_norm": 1.2000000476837158
    },
    {
     "rep": 1,
     "held_rel_mse": 0.16234010457992554,
     "held_cos": 0.9234612584114075,
     "train_rel_mse": 0.033519867807626724,
     "inter_norm": 1.2000000476837158
    },
    {
     "rep": 2,
     "held_rel_mse": 0.1495630443096161,
     "held_cos": 0.9282023906707764,
     "train_rel_mse": 0.04089639335870743,
     "inter_norm": 1.2000001668930054
    },
    {
     "rep": 3,
     "held_rel_mse": 0.1586301177740097,
     "held_cos": 0.9282765984535217,
     "train_rel_mse": 0.037113726139068604,
     "inter_norm": 1.2000001668930054
    },
    {
     "rep": 4,
     "held_rel_mse": 0.2528949975967407,
     "held_cos": 0.90718674659729,
     "train_rel_mse": 0.03487071394920349,
     "inter_norm": 1.2000000476837158
    }
   ]
  }
 }
}

===== FILE 2: upbn/encoder.py excerpts (inter init + front()) =====
            self.mod_gate = nn.Linear(d, self.n_mod)
            nn.init.zeros_(self.mod_gate.weight)
            nn.init.constant_(self.mod_gate.bias, 2.0)
            self.mod_scale = nn.Parameter(torch.tensor(1.0))
            self.inter_in = nn.Linear(self.feature_dim, cfg.interaction_rank)
            self.inter_out = nn.Linear(cfg.interaction_rank, d, bias=False)
            nn.init.zeros_(self.inter_out.weight)                                  # starts strictly additive
        self.front_norm = nn.LayerNorm(d, eps=1e-5)
        self.lang_film = LowRankLanguageFiLM(len(cfg.languages), d, cfg.lang_rank, cfg.lang_dropout)
        self.ctx_blocks = nn.ModuleList([ContextBlock(d, 3), ContextBlock(d, 5)])
        self.out_norm = nn.LayerNorm(d, eps=1e-5)
[...]
            if self.training and self.cfg.unk_dropout > 0:
                drop = (torch.rand(ids.shape, device=ids.device) < self.cfg.unk_dropout) & (ids != PAD)
                ids = torch.where(drop, torch.full_like(ids, UNK), ids)
            return self.atomic(ids) + self.prosody(x)
        if self.arm == "flat_v2":
            return self.feat_mlp(x)
        a, b = v3.LANES["modifier"]
        core = self.additive(torch.cat([x[..., :a], x[..., b:]], dim=-1))
        gate = torch.sigmoid(self.mod_gate(core)) * x[..., a:b]
        h = core + self.mod_scale * (gate @ self.modifier)
        inter = self.inter_out(F.gelu(self.inter_in(x), approximate="tanh"))
        if self.training and self.cfg.interaction_dropout > 0:
            keep = (torch.rand(inter.shape[:2], device=inter.device) >= self.cfg.interaction_dropout).to(inter.dtype)
            inter = inter * keep[..., None]
        return h + inter

    def forward(self, pack: dict) -> torch.Tensor:
        m = pack["seg_mask"].unsqueeze(-1).to(pack["features"].dtype)
        h = self.front_norm(self.front(pack)) * m
        h = self.lang_film(h, pack["lang_ids"]) * m
        for blk in self.ctx_blocks:

===== FILE 3: PLASTICITY_DESIGN.md (full) =====
# Adaptive plasticity for phonetic acquisition — design study (2026-12-28)

Status: DESIGN ONLY (Mac window). Zero SSH/DGX/GPU/network used. Every
historical number is quoted from a local record (path cited); no number
is invented here. Companion studies in this directory: the A-study
composer prototype (`composer_prototype.py` + results JSON, read here).
Binding context: `reviews/20261227_macwindow/CURRICULUM_DESIGN.md`
(§2.2 loop, §2.3/§7 stops), `experiments/prosody/replay_allocator.py`
(`upb-replay-allocation/1` report fields), `upbn/grad_conflict.py`,
`upbn/grad_probe3.py`, `upbn/acquire3.py` scopes.

**Question.** For a new phonetic capability, how little of the shared
backbone must change — and what measured evidence licenses changing
more? Per-language adapters are excluded by construction (owner
objective, `PLAN.md` §8.1: L-adapter is a baseline, never the result;
`docs/SUPERVISED_TRACK.md`: "no per-language models, no mandatory
inference adapters"). Every level below is a *shared-backbone training
scope* whose result merges into the one promoted checkpoint.

**The distinction this document enforces.** Historical "freeze"
evidence mixes two different interventions that license different
claims:

- **Post-training GRAFT** — train everything, then swap a module from
  another checkpoint and measure. Licenses *locus* claims ("the
  damaged/acquired function lives in module X at serving time"). It
  says nothing about whether training with X frozen would acquire the
  capability or avoid the damage, because co-adapted modules were
  trained together and a graft breaks their seam.
- **Training-time FREEZE (scope)** — never update the frozen set during
  acquisition. Licenses *acquisition-under-constraint* claims. It is
  the only form that can justify a plasticity level.

§1 keeps them in separate tables. No graft result is used below as
evidence that the corresponding freeze works.

## 1. Historical evidence (actual bodies read)

### 1.1 Post-training grafts (swap after training; locus evidence only)

| experiment | what was swapped | measured outcome | scope limits |
|---|---|---|---|
| E1 head graft (2026-12-16, `FINDINGS.md` Lead A) | EOS head / encoder, both directions, parent↔child | inert for caps in both directions (polarity follows base; S1 seam ≈0) → head-weight form of the caps locus falsified | caps on that parent/child pair; seam measured clean |
| BB1/BB2 backbone grafts (E1 receipt §6) | whole transformer backbone parent↔child | BB1 rescue 10→1 caps; BB2 transfer 2→12 caps; PER clean both ways; BB0 seam ΔPER +0.0033 ns, caps 2 vs 5 | clean double dissociation for *that* pair; graft, not freeze |
| @4000 module grafts (receipt §19) | W2 encoder / flow_net / transformer into B3@4000 | transformer rescues macro to W2 level (−0.0028 ns; −0.0278 vs B3@4000, CI<0); encoder does NOT rescue (seam +0.017 at CTRL@2k); flow_net does NOT rescue | PV4000 interior failure; encoder/seam confound quantified |
| Layer-subset grafts I2 | W2 L0–17 vs L18–23 into B3@500 | early-band(L0–17) rescues caps 2/4 at FR +0.20; late-band neither (caps 10/15, seam +0.0229) | reads as co-location: drift and acquisition both in early/mid backbone |
| BB-INTERP (post-hoc interpolation) | backbone-only parent↔child α∈{.25,.5,.75,1}, 2 seeds | no Pareto knee; FR Δ +0.053…+0.230 at every α, caps fail at α=.25 s23; α=1 FR ≈ zero-shot | isotropic shrinkage refuted as rescue; training-time LR attenuation was strictly better (still failed, §1.2) |
| D1 EOS-head refit / head swap (`experiments/prosody/eos_repair.py`; §43) | ONLY linear `out_eos` (1,025 par) refit on checkpoint's own free-running states; derived ckpt, equality proof | B3@500 caps 10→0 (FR +0.0035 multi-regime); PTACQ 12→0 in-regime, unseen-language FR breaks +0.13; T3C2 5→0; HARMS healthy DEACQ (+0.04 PER) | diagnose-first + regime-coverage gates mandatory; refitted ckpt never a training parent; pooled single-head refit on SEQDIST-lineage FAILED validate (regime trade-off) |

Licenses: caps/macro loci are backbone-resident (early/mid layers);
EOS-head weights alone are not the locus, but a head refit can still
*compensate* symptoms in-regime. Does NOT license: "freeze the
backbone and train only the head/encoder to acquire X" — grafts never
trained under that constraint, and I2 shows the frozen-out region is
exactly where acquired function also lives.

### 1.2 Training-time freeze / scope (the plasticity evidence proper)

Trainer scopes (`upbn/acquire.py`, carried into `acquire3.py`):
`encoder` (backbone frozen; ACCESS test) · `selective` (encoder +
listed transformer layers + EOS head; default `0-3,8-15` = 12/24
layers) · `joint` (encoder + whole backbone, bypassed
`conditioner.embed` excluded). `acquire3` adds `--selective-modules` /
`--freeze-modules` over {flow_net, input_linear, out_norm, out_eos,
speaker_proj, bos} (`MODULES`), so heads/projections can be isolated
in either scope. Every run records `trainable_backbone_parameters`,
`trainable_by_group`, `trainable_encoder_parameters` — the auditable
scope receipt.

| experiment | frozen / trained | measured outcome | what it licenses / does not |
|---|---|---|---|
| Head-only & body-only scopes (rev2 line; `FINDINGS.md` negatives; `docs/IDEA_INVENTORY.md`) | one side only vs joint, for q | worse than joint FOR q | licenses: q acquisition needs encoder+backbone co-adaptation in that form. Does NOT measure emphatics on corrected trainer (earlier rev2 body-only hybrid arm acquired them); exact rev2 param lists not re-verified here (§7) |
| Encoder-only phase (FR-WARM-CPE §29, 2 seeds) | Phase1 150 steps `--scope encoder` (only `cpe.*`; backbone = parent exactly), Phase2 350 joint | ckpt150 caps at W2 level (2 vs 2, macro ns) but FR PER 0.332 (acquires little); ckpt500 caps 5/2 (vs B3 10/13), FR +0.024/+0.020 vs B3@500 FAIL both seeds; warmstart not adopted | licenses: encoder-only at 150 steps is *safe but weak* for FR; dose-limited, so NOT a falsifier of encoder-only at full dose. Step-0-shock contributed (falsifier ≥8 not met) |
| SEQENC encoder freeze (§40–41) | DE→ES sequential step, `--lr-encoder 0`, all else matched SEQ | DE retention +0.0372→+0.0324 (gate ≤+0.0185 FAIL) despite encoder grad cosine −0.167 (only substantial conflict; backbone ≈0) | falsifies "freeze the conflicting group ⇒ retention rescued" for this step. A fork cosine does not select a freeze that works |
| Backbone-LR attenuation LRBB03 (§30) | joint at `--lr-backbone 3e-6` (0.3×), 2 seeds, 2000 steps | PV500 caps 5/7 vs gate ≤4 (B3 10/13); PV2000 caps 6/7 delayed-not-cured; FR500 +0.0299 CI>0 vs gate ≤+0.01 | falsified as rescue: magnitude reduction trades acquisition for partial cap relief; scalar LR line stopped. (Dose cousin of freeze, not a freeze) |
| `train_access.py` holdout | FRESH encoder on FROZEN backbone; held-out phone removed | if fresh encoder calls the phone via features ⇒ backbone already realises it (ACCESS test design) | measurement instrument for L1/L2 prerequisites; not itself an acquisition recipe |

### 1.3 LoRA / adapter line (Mixed23 era; baseline, excluded as result)

`train_r1.py` (2026-12-01…04, `docs/ACQUISITION_PLAYBOOK.md`): frozen
Mixed23 backbone + LoRA factors + text table; `out_eos` frozen (in no
saved delta). Arms `table_only` / `lora` (=adapter+table) /
`replay_only`, same data/seed/steps — the ancestor of the L1-vs-L4
ladder, with three permanent lessons:

- **ACCESS vs ACQUISITION is per-phone, measured:** Tamil stops ɖ/ʈ
  table-only ≈ adapter ≈ real (access); ɻ table .58/.33 vs adapter
  .97/.50 vs real .95/1.00 (acquisition); Kabyle table-only barely
  moves (ħ\|h .44, q .15) vs K1 lora4000 (ħ\|h .98, q .72, zˤ .95).
  `docs/ACQUISITION_PLAYBOOK.md` §§2, 6.3.
- **Frozen EOS head ≠ untouched EOS:** adapter moves the states the
  head reads (logit spike +13 at frames 1–2) → 1–3-frame empty outputs
  on SHORT items only (lora4000 6/46 ≤16 phones, 0/366 above; base
  never). Any frozen-backbone level owes the short-utterance EOS check
  (`--eos-short-phones 16`) before its gate. §6.4.
- **Replay contract dominates scope:** defective replay (prompt =
  target) cost adapter +0.068 / replay-only +0.225 paired PER; corrected
  replay −0.021 [−.037,−.006] / +0.007. Scope comparisons made on a
  broken replay pool measured the pool, not the scope. §6.1/§3b.

Costs (loop s, §6.5): Tamil most gain @500 steps ≈5 GPU-min, ɻ rising
to 4000; Kabyle lora4000 = 1,746 s loop / 2,018 s wall; table-only
4000 = 1,367 s — scope is not the main cost driver; evaluation ≈
training cost. PLAN §8.1's F-adapter (shared low-rank components
indexed by phonetic feature values on a frozen/near-frozen backbone,
run-once test ≈4–6 GPU-h, never yet run as specified) is the historical
ancestor of L2 below; L2 differs by *merging into the shared checkpoint
under the ordinary objective*, not by becoming an inference-time
module. The upb-23 encoder-only-over-frozen-backbone line (PLAN A6)
licenses encoder-only feasibility where the backbone already covers
the languages (23 training languages = supervised ceiling, not
transfer); it licenses nothing about acquiring a backbone-absent
gesture.

### 1.4 Functional distillation / anchors (frozen parent *function*, backbone still trains)

Not a freeze: the backbone updates, but replay-row loss additionally
matches the frozen parent's function (`upbn/acquire3.py` r7/r8 anchors,
all off by default, one-flag-at-a-time):

- **Velocity distillation** (`--anchor-vel-weight`, r8): λ=1 cuts DE
  retention loss −0.0226 [CI<0] vs matched SEQREP (s11), −0.0184 (s23
  clean control), at ~0.9% loss share; with DE-inclusive corrected
  replay λ=1 gives Δ≈0 vs parent (s11 −0.0005, s23 −0.0012; plain
  corrected replay +0.0038, anchor residual inconclusive). λ=2 STALLS
  (+0.0007 ns), unconditional-branch (null 0.5) STALLS, clean
  `anchor_z` add-on STALLS (`FINDINGS.md` Night-6; `docs/SUPERVISED_TRACK.md`
  SEQDIST2 readout). Licenses: partial, dose-capped retention help
  under joint training. Selective (per-regime/subgroup) distillation
  is the recorded next design, not yet a measured form.
- **EOS-logit anchor** (§28, `--anchor-eos-weight 0.03`): PV500 caps
  1 vs 10 (p=0.0156) s11, dose-response λ .0012→10 caps, .01→4, .03→1;
  **seed-23 replication FAILED** (13 vs 1, p=0.000977) — seed-specific,
  no operating-point claim.
- **Pocket Duplex distillation verdicts (candidate evidence only,
  own-repo scope):** encoder-function trajectory distill beats
  supervised-only (−.050 probe PER) but fails 40%-closure NO-GO
  (W245); posterior-KL pairing closed (W231/W239). Neither licenses a
  UPB backbone claim; both warn that "distillation helps" is
  pairing-specific.

### 1.5 Replay-only controls — and why S72-07 is NOT freeze evidence

`--donor-share 0` (FS0-analog) at matched steps/batch/parent/scope is
the control that separates donor-caused change from continuation
drift; batch must be matched (share-0 otherwise sees 2× replay rows,
`upbn/acquire.py` header). Tamil/Kabyle replay-only ≈ base; ka FS0
stays near parent while donor arms move (delta points +.44/+.43).

**S72-07** (`PLAN.md` §13.31–13.32): ka screen D1000 acquired labial/
velar ejectives (.062→.625, .143→.500) under **joint** training while
Arabic degraded dose-dependently (paired median ΔPER +.022/+.042/+.062
@250/500/1000, FS0 0.000). Cause (PREREG_V3): the v2-frozen replay pool
(3,021 rows) contained **zero Arabic rows** — AR retention ran
unprotected under full plasticity. Adding 360 AR rows (~639 expected
draws/1000 steps) restored AR (median 0.0000, aggregate −0.0053) but
ka point gates failed (vel EJ .357<.40; lab ASP-FA .115>.10; S72-10
Pareto; effect sizes INCONCLUSIVE at n=14–16, −2/+1 tokens).
Distinction: S72-07 measures *replay omission under L4*. It falsifies
"replay pool validity (exposure_contract) implies protection" and
prices the AR minimum (~639 draws protective, 0 draws ⇒ +.062). It
says nothing about any frozen scope — no frozen arm was run — and must
never be cited for or against L1–L3. Every level below still owes
replay minima + a matched FS0-analog, because encoder-only training
also moves conditioning (§1.3 EOS trap).

### 1.6 Interference events + gradient diagnostics (fork geometry)

- **SEQ cumulative interference (§34):** DE→ES second step degrades DE
  Δ+0.037 CI>0 (PER .079→.121) while acquiring ES normally; diffuse
  (non-ç/x subs 59%, deletions 23%, ç retained .965). Screened remedies
  failed at s11 (encoder freeze Δ+0.032; EOS anchor Δ+0.036; capability
  replay Δ+0.037 — the last later INVALID as a capability verdict by
  SEQ46-01: the DE slice was silently excluded by the trainer's default
  `--replay-languages`; matched PV-only comparisons among those arms
  remain valid). Three-step DE→ES→PT with velocity λ=1 retains DE/ES
  both seeds but PV caps do not seed-replicate (step-3 valid-only
  s23 5, s11 12) → no promotable parent under §37 as written.
- **`grad_probe3.py` (Q5, TRIM25P fork, AR donor vs PT/PV replay):**
  decision pre-fixed — INTERFERENCE (≥3 layer groups mean cos(AR,PT)
  <−0.05 beyond same-task noise) / ALLOCATION (cosines in noise band
  but AR energy share >0.8 in ≥half groups) / NO_CONFLICT. Outcome:
  **ALLOCATION** — donor energy ~25× PT replay, gradients orthogonal:
  swamping+drift, not interference (`FINDINGS.md` §60). Estimand limit
  (in-code, review B2): eval-mode dropout-0 fork geometry, NOT the
  training-time distribution (recipe dropout 0.2). Follow-up tested
  remedy failed its form: PT replay boost ×3 (B2) did not rescue PT
  (boost-invariant) — an ALLOCATION reading licenses *trying* replay
  rebalancing, not assuming it works.
- **`grad_conflict.py` (2026-12-09):** donor-vs-replay mean cosines
  against same-task noise refs (`cos_dd/cos_rr`), `donor_share`,
  `donor_snr`. Pre-fixed decisions: SCOPE_DIFFERS (data top-K layers by
  donor_share differ from prior `0-3,8-15` in ≥3 → run data-scope arm
  A6) / CONFLICT (≥3 layers cos_dr<−0.10 beyond 2× noise → projection
  arm justified; absent that, projection idle per the 2026-12-05 smoke).
  No outcome for this tool is recorded in `FINDINGS.md` — treat as
  built-and-unit-tested, run outcome NOT verified here (§7).
- **Phase-A SEQ gradients:** backbone cosines ≈0 all bands, encoder
  −0.167 — yet freezing that encoder (§1.2) did not rescue. Fork
  cosines rank hypotheses; they do not pick winning freezes.

### 1.7 License summary (what may be claimed from history)

Licensed: ACCESS exists per-phone (table/encoder-only can suffice);
new gestures need backbone participation (Kabyle qq/ħ table-flat,
head/body-only worse for q); caps/macro damage is backbone-resident
and co-located with acquisition (grafts I2); velocity anchoring at
λ=1 partially protects under joint training; replay minima are
necessary at least under joint training (S72-07/10). NOT licensed:
any specific frozen scope acquiring a new-axis capability at joint
quality; "freeze the conflicting group"; scalar-LR or interpolation
rescues; D1 head swaps as training parents. L1–L3 below are therefore
*hypotheses with priced falsifiers*, not established recipes — except
L1-for-ACCESS, which is measured.

## 2. Escalation progression (shared backbone only; no new modules at serving)

Parameter names follow `upbn/encoder.py` `UPBEncoder.front()` —
`core = additive(x_core)`; `gate = sigmoid(mod_gate(core))·x_mod`;
`h = core + mod_scale·(gate @ modifier)`; `inter = inter_out(gelu(inter_in(x)))`
(zero-init `inter_out`, 30% token dropout) — then shared tail
`front_norm → lang_film(rank16) → ctx_blocks(3,5) → out_norm →
out_proj → norm·gain`. Backbone = Pocket FlowLM, 24 transformer
layers + `flow_net/input_linear/out_norm/out_eos(1,025)/speaker_proj/bos`;
`conditioner.embed` is bypassed and frozen in every scope. Schema v3:
129 features, modifier lane = 33 names (`schema_v3.LANES`). Exact
counts are printed per run (`trainable_by_group`); this design does
not estimate them.

| level | parameters trained (everything else frozen at parent) | expected interference profile | serving cost | checkpoint compatibility | prerequisite evidence |
|---|---|---|---|---|---|
| **L1 embedding/modifier-only** | encoder FRONT only: `additive.weight`, `modifier`, `mod_gate`, `mod_scale` (+ `atomic` rows/prosody on atomic arm) + NEW language FiLM row `lang_film.w[new]` only (append-only, old rows bit-identical — `add_language`). `inter_*`, `lang_film` bases, ctx blocks, `out_proj`, ALL backbone incl `out_eos` frozen. Needs a new sub-scope allowlist inside `acquire3` (today `--scope encoder` trains all `cpe.*` — broader than L1) | lowest direct drift; residual risk = conditioning shift read by frozen backbone/EOS (short-item empties precedent). Old-language ΔPER should be ~0 if ACCESS holds | zero: same shapes, merged weights | fully loadable; result is a normal checkpoint, promotable as next parent | ACCESS test passes: table/encoder-only probe ≈ real-speech rate (Tamil stops form). `train_access` holdout or L1 screen with FS0-analog |
| **L2 shared composer** | L1 + interaction pathway: existing `inter_in/inter_out` trained (today zero-init ⇒ L1≡strictly additive). **If A-study lands bilinear:** replace/augment with `U((V·core)·E[mod])` zero-init-U composer (prototype in this dir). Tail + backbone frozen as L1 | low-medium: shared interaction moves conditioning for every language using those features — shared benefit (held-host transfer) and shared risk in one mechanism. Backbone/EOS still read moved states | zero if existing `inter`; bilinear adds params but still ONE shared encoder, no per-language serving branch | existing-inter form loadable everywhere. Bilinear form = new encoder config ⇒ new runway: parents must carry it, or transplant at fork with U=0 (function-identical graft-at-init) + receipt | A-study discriminating result (below) AND real held-out-combo identity readout (marked AND base kept, twin FA), not marking alone |
| **L3 selective module/layer** | `--scope selective` (existing): encoder (L1 or L2 subset, preregistered) + listed transformer layers + listed modules (default `out_eos`). Layer list preregistered from `grad_conflict` donor_share top-K and/or graft locus (early/mid), NOT default `0-3,8-15` by inertia. Joint+`--freeze-modules` is the same level by complement | targeted: damage and acquisition co-located in early/mid backbone (I2), so L3 can fail either way — measure, don't assume safety. Trained `out_eos` removes frozen-head trap but can itself drift stopping | zero | fully loadable; normal checkpoint/promotion path | fork diagnostics (`grad_conflict` SCOPE_*, `grad_probe3` verdict) + L1/L2 saturation evidence (§3) |
| **L4 full backbone** | `--scope joint` (existing): encoder + all backbone (excl. bypassed embed). Optional orthogonal anchors (`--anchor-vel-weight 1.0`) preregistered separately — anchor is not a scope | highest: EOS caps locus, PV4000 macro failure invariant across replay/LR/dose at tested recipe, SEQ cumulative drift. All historical wins are L4 (Kabyle emphatics 3–4k steps, Arabic q →.556 @3000 D3a, ka D1000, DE/ES/PT steps) | zero extra at serving; highest optimizer/EMA/training footprint (loop time still batch-dominated, §1.3) | fully loadable; incumbent default | L1–L3 demonstrably saturate (§3) OR capability class already measured L4-only (new gesture, table-flat precedent) with replay minima feasible |

Orthogonal axes, NOT levels: replay pool/minima (all levels),
velocity/EOS anchors (all levels, priced separately), dose/steps,
FS0-analog control (every arm, every level). Conflating "more replay"
or "more anchor" with "more plasticity" was the S72-10 Pareto trap.

**A-study condition for L2.** Synthetic LOCO prototype (this dir,
matched-param additive 1,412 vs bilinear 1,392, held-out host×modifier
combos, 5 reps): bilinear wins decisively ONLY when truth is bilinear
(held relMSE .0007 vs .1616); when truth is additive it invents
spurious interaction (.0212 vs .0003) and when truth is generic
nonlinear it generalises worse than additive despite better train fit
(.2034 vs .1378). Reading: the bilinear composer is licensed only if
real phonetic interaction is bilinear-family — an empirical question
the LAN L1-vs-L2 pair (§5 follow-on) must answer on identity readouts.
If it is not, L2 = trained existing `inter` MLP (generic interaction,
already in every hybrid checkpoint) and the bilinear form is dropped.

**Runway note.** L1/L3/L4 and L2-with-existing-inter need no new
runway: `acquire3` already forks, resumes (scope fields are
resume-locked), and promotes. Only L1's sub-encoder allowlist and
L2-bilinear's config are new code — both small, both must land with
tests + independent review before authoritative runs (binding review
policy), and both preserve strict-load of existing parents except
bilinear (U=0 transplant, equality proof at fork).

## 3. Escalation criteria + integrated loop (existing schemas only)

No new framework. Plasticity level is one preregistered field in the
existing curriculumCandidate → training → measurement chain
(`CURRICULUM_DESIGN.md` §2.2 steps 1–7). At each joint the named
existing tool/schema is the only mechanism:

```
candidate (T1–T7 + gates G-measurer/floor/data/parent/replay, CURRICULUM §1)
  → SELECT level L_k ∈ {L1,L2,L3,L4}  [this doc §§2,4; preregistered, §2.2.4]
  → replay allocation [replay_allocator: upb-replay-allocation/1;
      feasible/deficits/sum_min_draws_exceeds_budget;
      constraints_not_enforced=[duration_quantiles, eos_bearing_rows]]
  → validity + exposure audit [exposure_contract; exposure_replay EXPECTED/BOUND]
  → fork diagnostics [grad_conflict upb-native-grad-conflict/1;
      grad_probe3 results.json]  (CPU-sequence before GPU queueing)
  → matched training [acquire3 --scope/--selective-*/--freeze-modules
      + FS0-analog same scope/dose/seed/parent; saves at preregistered doses]
  → measurement [capability_atlas upb-capability-atlas-row/1;
      verdicts/retention_curves; acquisition_cost upb-acquisition-cost/1]
  → transfer re-read [transfer_matrix upb-transfer-matrix-row/1 +
      anchors upb-transfer-anchor-scores/2]  → atlas update → loop
```

**Allocator minima are level-independent.** `V.json` entries
`{vuln, min_draws, min_hits?, source}` (provenance mandatory, fail
closed) with `m_c = m_base·v_c/v_ref` (AR anchor ~639 draws/1000 steps
protective, 0 ⇒ +.062; midpoint still hypothesis until frontier reads
out). Report fields that gate escalation: `feasible=false` + `deficits`
⇒ G-replay fallback to next Pareto candidate (CURRICULUM §7.5), never
silent dilution; `sum_min_draws_exceeds_budget` is a warning only
(overlap can still satisfy exactly); `constraints_not_enforced` ⇒
feasibility is necessary-not-sufficient until LAN implements
EOS-bearing/duration minima (§7.9). Frozen scopes do not waive
minima (§1.5).

**Escalate L_k → L_{k+1} only when ALL hold (preregistered form):**

1. **Saturation at L_k (donor host):** across dose saves (ka form
   100/250/500/1000; q form 500/1000/2000), AUC/recall plateau by
   CURRICULUM §7.6: STOP-flat only if upper cluster-bootstrap CI bound
   of ΔAUC <0.10 at both successive checks (the ≤.05 point rule cannot
   be resolved at n=14–16), recall still below the arm's PASS point,
   and no STOP-advance (pass@500 ⇒ generate 1000, no extension) fired.
   EXTEND (one labelled extension) is the only exception, and stopping
   is evaluated at EVERY dose: STOP-harm (retention/EOS breach ⇒ no
   extension, no seed-2, fix replay/anchor — do not escalate scope
   into harm) and STOP-FA (FA rising with AUC flat, incl. twin-FA
   above gate at first dose and not falling ⇒ FAIL form, close).
2. **Retention accounted:** paired ΔPER vs parent AND vs FS0-analog at
   the same level (donor-caused vs drift decomposition, S72-07 form);
   EOS caps/premature/late as co-primary every arm. If L_k is clean
   but flat, escalation is a capacity question (→ next level). If L_k
   already harms, escalation is not the remedy.
3. **Fork diagnostics read (labelled estimand):** `grad_probe3`
   INTERFERENCE ⇒ conflict is in backbone gradients: L3 layer choice
   follows conflict layers, projection/selective-distillation branch
   becomes discussable; ALLOCATION ⇒ fix replay share/context first
   (with B2 lesson: rebalancing is a tested hypothesis, not a cure);
   NO_CONFLICT ⇒ drift reading, scope escalation still needs (1).
   `grad_conflict` SCOPE_DIFFERS ⇒ L3 uses data-scope layers (top-K
   donor_share), SCOPE_CONFIRMED ⇒ prior layers stand. CONFLICT
   (≥3 layers beyond 2× noise) is required before any projection arm.
4. **Transfer distinguishes failure kind:** donor-host pass + held-host
   fail (`transfer_matrix` forward rows, axes never pooled, parent row
   required else `DESCRIPTIVE_NO_PARENT`) = composer failure → L2
   question; donor-host fail = capacity failure → L3/L4 question.
   MAP-only marking without base identity never counts (NDR-02;
   atlas refuses marking-only as `target_hit`).
5. **Marginal cost:** `acquisition_cost` vectors (`first_candidate`
   vs `first_promotion_pass` distinct; `cumulative_gpu_seconds`,
   `eval_gpu_s`, `unique_donor_minutes`, `donor_passes`) show L_k
   cost-to-criterion exceeds the next level's precedent class
   (SELECTION dose precedent: in-hull access ~100 steps; DE contrast
   @500; PT floor @250; Kabyle emphatics 3–4k; Arabic q 3k; new-axis
   500–3000 — labelled estimates, never bare GPU-h scalars).

De-escalation/retention of level: a capability acquired at L_k stays
at L_k for subsequent hosts of the same class until its own saturation
evidence says otherwise (per-cell closure, CURRICULUM §7.8; retirement
of replay minima needs adjacent-challenge survival, §7.7).

## 4. Falsifiers per level; already-falsified forms (do not re-propose)

- **L1 dead for a capability class** when, at matched dose/replay/
  parent/seed: donor-host AUC/recall plateaus (criterion 1) below PASS
  while L2 (same frozen backbone) passes — capacity is downstream of
  the embedding. Already triggered in precedent form: Kabyle table-only
  flat (ħ\|h .44, q .15 vs lora .98/.72); ɻ access ceiling .58 vs
  adapter .97. L1 survives only for ACCESS-class phones (Tamil stops).
- **L2 dead** when seen combos pass but held-out host×modifier identity
  (marked AND base, twin FA controlled) fails at matched dose while
  L3/L4 passes, or wrong-modifier/distant-span falsifiers fire
  (COMPOSITIONAL §4.3 form). Bilinear-L2 specifically dead if real
  held-out identity ≤ matched-param additive/existing-inter (A-study
  regimes A/C pattern). Marking-only success (hybrid zˤ 0.73 marking
  with decoded-z joint far lower) does not save L2.
- **L3 dead (as default)** when selective scope harms retention in its
  trained layers as much as L4 at equal acquisition (co-location
  prediction), or when default layers fail but `grad_conflict`
  data-scope layers pass (falsifies the layer list, sends back to
  diagnostics — not a retry with more steps). "Freeze the
  highest-conflict group" is already falsified (SEQENC).
- **L4-as-default dead** when a lower level matches its acquisition
  within the preregistered margin at lower retention cost (→ lower
  level adopted for the class) — L4 remains licensed per-capability
  on saturation evidence. Plain L4 without replay minima is already
  falsified (S72-07); plain L4 without anchor consideration is
  dominated-form *candidate* (velocity λ=1 Δ≈0 with corrected replay,
  residual inconclusive — preregister anchor as separate variable).
- **Forms already falsified — excluded from all levels:** per-language
  LoRA/adapters as the research result (objective exclusion; baseline
  use only); isotropic interpolation/shrinkage rescue (BB-INTERP);
  scalar backbone-LR attenuation rescue (LRBB03); encoder-freeze-as-
  SEQ-rescue (SEQENC); symmetric utterance-level twin hinge (q
  −0.33); frozen-EOS-head safety assumption (§1.3 empties; S72-09
  threshold-delay gain 0/30 both panels); posterior-KL distill pairing
  (Duplex-scoped). EOS-head *refit* (D1) remains a diagnose-first
  repair tool, never a plasticity level and never a training parent.

## 5. Smallest informative LAN experiment (one capability × two adjacent levels)

**Capability:** Georgian ejective stops (labial/velar EJ recall +
twin ASP-FA), parent/replay/panel of the executed ka screen
(`reviews/20261225_phonetic/`, S72-06/07/10; probes frozen before
readout). **Levels:** L3-selective vs L4-joint (adjacent). **Anchor
already measured:** L4+AR-replay KAEJ2AR2 @D1000 (AR restored median
0.0000; ka vel .357<.40, lab ASP-FA .115>.10 — Pareto fail points,
n=14–16). The open question with direct escalation consequence: does
selective scope buy the same ka acquisition with less AR/retention
damage at identical replay, or does acquisition saturate first?

- **New training (the only new donor run):** L3 arm — exact KAEJ2AR2
  recipe/parent/seed 23/donor-share .25/pool (AR-inclusive, allocator-
  feasible receipt attached), `--scope selective` with layers =
  `grad_conflict` data-scope top-K preregistered at the fork (fallback
  prior `0-3,8-15` only if SCOPE_CONFIRMED; `out_eos` in modules),
  saves 100/250/500/1000. Plus its matched FS0-analog (share 0, same
  scope/steps) as drift guard.
- **Controls reused:** existing L4+ARpool readout + FS0AR (same pool/
  parent) — valid only if pool hash/parent SHA match the new arm's
  receipt; otherwise both regenerate (stated at preregistration).
- **Decision readout (paired, per dose):** primary Δrecall(L3−L4) lab/
  vel EJ @1000 with speaker-cluster CI (Manski bounds beside every
  rate; panel n=14–16 cannot resolve <.10 — if CI straddles the
  preregistered non-inferiority margin, verdict is INCONCLUSIVE and
  the pre-registered next step is panel enlargement + rescore of
  existing checkpoints per REPLAY_DESIGN §7 HOLD, not more training);
  co-primary AR paired ΔPER each arm vs parent/FS0 + EOS caps.
  Escalate-to-L4 licensed iff L3 hits STOP-flat (CI rule §3.1) below
  H1 gates while L4 passes them; adopt L3 for ejective-class iff
  non-inferior recall AND strictly-no-worse AR/EOS. STOP-harm/
  STOP-FA apply at every save in both arms.
- **Cost (precedent-based estimate, labelled):** ka precedent ≈0.25
  GPU-h realised loop per 1000-step arm, charged ~1.3 h train + 0.3 h
  gen ≈2–3 h (SELECTION §1; CURRICULUM §3.1, D3a-calibrated).
  Two new trainings + generations ≈ **1–2 GPU-h realised loop
  (~3–6 h charged)**; fork `grad_conflict` probe is diagnostic-minutes
  scale (no local precedent — NOT verified, §7). Stage-0 CPU first:
  allocator receipt on the real pool + panel/Manski rescore (0 GPU-h).

Follow-on pair (queued only if §5 licenses the method): L1 vs L2 on
held-out emphatic composition (hybrid parent, zˤ/sˤ held out,
identity readout) — the A-study discriminator. Same matched form;
bilinear-L2 enters only with U=0 transplant receipt + reviewed code.

## 6. Per-proposal table

| proposal | hypothesis | prior evidence FOR | prior evidence AGAINST | falsifier | baseline | cost | risk | minimal change | discriminating experiment |
|---|---|---|---|---|---|---|---|---|---|
| L1 front-only | backbone already realises ACCESS phones once conditioning asks correctly | Tamil stops table≈adapter≈real; hybrid held-out zˤ marking .73; encoder-only phase caps-clean | Kabyle table-flat; ɻ .58 vs .97; head/body-only worse for q | plateau below PASS while L2 passes @matched dose | parent zero-shot + FS0-analog @L1 | ~100-step class (access precedent); eval-dominated | frozen-EOS empties on short items | `acquire3` encoder allowlist (front + new FiLM row) + tests/review | L1 vs L2 held-out-combo identity (§5 follow-on) |
| L2 composer | interaction, not embedding, is the missing shared function | hybrid>flat held-out marking (+.53…+.69); bilinear wins synthetic regime B decisively | sˤ hybrid≈flat identity-adjacent; bilinear loses regimes A/C; marking≠identity | held-out identity fails while seen passes; or ≤ additive control | L1 (strictly additive, inter frozen at 0) | L1 + inter training; ~same steps | shared-feature conditioning shift; bilinear runway cost | train `inter_*` (0 code) or bilinear transplant U=0 (+review) | L1 vs L2 pair above; twin/wrong-mod falsifiers |
| L3 selective | acquisition lives in identifiable layers/modules; freezing rest spares retention | graft locus early/mid; double-dissociation backbone locus; scope machinery exists+resume-locked | I2 co-location (damage+acquisition same band); SEQENC freeze-choice failure | harm = L4 at equal gain; or default layers fail, data layers pass | L4 @identical pool/dose (KAEJ2AR2 anchor) | ka-class ~1.3 h train charged/arm (precedent est.) | trained `out_eos` drift; layer-pick overfit to fork geometry | preregistered layer list from `grad_conflict`; no new code | §5 L3-vs-L4 ka pair |
| L4 joint (+anchor var.) | some gestures need whole-backbone co-adaptation | all measured wins (q@3000 .556, ka D1000, emphatics 3–4k); λvel=1 Δ≈0 w/ corrected replay | PV4000 invariance; caps seed-variance; SEQ cumulative; S72-10 Pareto | lower level non-inferior @lower harm (per class) | FS0-analog @joint; anchors preregistered separately | highest footprint; steps 500–3000 class | interference/EOS as measured; seed-specific rescues | none (incumbent); `--anchor-vel-weight` exists | §5 control arm; anchor on/off single-flag |

## 7. NOT verified (explicit)

1. `grad_conflict.py` run outcomes (SCOPE_*/CONFLICT) on any parent —
   tool + decision rule read in full; no recorded verdict found locally.
2. A-study bilinear on REAL speech — synthetic LOCO only (results in
   this dir); regimes A/C explicitly warn against assuming transfer.
3. Exact rev2 head-only/body-only parameter lists behind the q negative.
4. L1 sub-scope and bilinear composer code — do not exist yet; counts,
   resume behaviour, and review status are LAN work, not claims here.
5. Allocator EOS/duration minima — report explicitly lists them as
   `constraints_not_enforced`; LAN must implement before authoritative use.
6. §5 cost figures — precedent-based estimates (ka/D3a-calibrated),
   not measured for the L3 arm; `grad_conflict` GPU-minutes unpriced.
7. Pocket Duplex distillation verdicts — own-repo scope; cited only as
   pairing-specificity warnings, never as UPB evidence.
8. SEQENC/SEQANCHOR capability-replay leg — SEQ46-01 invalidates that
   leg's verdict (DE slice excluded); only PV-only matched readings stand.
9. Panel power: ka n=14–16 effect sizes inconclusive (S72-10 honesty);
   §5 may return INCONCLUSIVE by design — that outcome is priced, not a failure.

Path: reviews/20261228_archwindow/PLASTICITY_DESIGN.md
Summary: (1) Grafts prove locus (backbone, early/mid), freezes prove little yet — never conflate them. (2) L1 front-only is measured for ACCESS only; L2 composer hinges on the A-study's conditional bilinear result; L3 selective and L4 joint exist today. (3) Escalation requires CI-ruled saturation + retention/transfer/cost evidence inside the existing curriculum→allocator→atlas loop, replay minima at every level. (4) S72-07 is replay omission under L4, not freeze evidence. (5) Smallest LAN test: L3-vs-L4 on Georgian ejectives reusing the KAEJ2AR2 anchor (~1–2 GPU-h realised, precedent-estimated).





===== FILE 4: ARTICULATORY_RECOGNIZER.md (full) =====
# Open-inventory articulatory recognizer — feasibility study (Task C, 2026-12-28)

Mac-only study. Zero SSH, zero DGX, zero GPU-h, no downloads except one light
web fetch (HUGGING FACE model card, §7). Evidence classes: MEASURED (recorded
receipts quoted), INVENTORY (code read locally), HYPOTHESIS (design).
Nothing here was run on speech; the only execution is the synthetic-fixture
prototype in §6 (declared non-evidence for speech).

## Verdict

Feasible as an **extension of the existing probe machinery**, not as a new
recognizer. Every ingredient already exists and is partly calibrated:
the trait table (`upbn/phonetics_v2.py`, 87-D explicit traits), the pinned
XLS-R frontend + collapsed-ID CTC localization + span-pooled hidden states
(ka/kab probes), closed-form ridge/LDA heads, STIT calibration cells
(`stit.phonetics.calibrate`, `stit.contrast.validate`, `stit.recognition`),
and the codec round-trip tier. What is missing is (a) a generalized token
extractor that emits trait labels for *any* segment instead of one contrast,
(b) one new trait bit (gemination), (c) validity-mask + abstention logic, and
(d) per-trait calibration receipts on LAN artifacts. A shared multi-label
head buys host-held-out transfer tests and one calibration surface; it does
not buy a new capability claim. Prefer extending probes; state plainly:
**no new backbone, no fine-tuned recognizer is justified by current evidence**
(§4, proposals P1–P5).

## Corrections to the task premises (verified in source)

1. **ka probes are not in `experiments/r9/next/ka_*.py`** (no such files;
   `ls experiments/r9/next/` shows none). They live in
   `reviews/20261225_phonetic/ka_*.py` (21 files) plus the production
   Kabyle lineage in `runtime/probe/kab_probe.py`. All §1 cites use the real paths.
2. **There is no nasalization-probe design "§69d" in EOS_TAXONOMY.**
   `reviews/20261226_macwindow/EOS_TAXONOMY.md` §4.3 (line 482) is "Traps both
   candidates must survive" for EOS heads; grep for `69d`/nasal in that file
   returns nothing. §69d exists only as an *unexecuted option* recorded at the
   end of `reviews/20261223_a2acoustic/ACOUSTIC_LEG_RECEIPT.md:93-94`:
   "A future §69d measurer iteration (peak-window features around the CTC
   peak instead of viterbi spans) is recorded as an option, not executed."
   The §69/69b/69c/D1 nasal story is in `docs/SUPERVISED_TRACK.md` §§69–70
   and `reviews/20261223_night/D1_RECEIPT.md` (§1.4 below).
3. **`phonetics_v2` is 87-D, not 69-D.** The docstring says "69-D"
   (`upbn/phonetics_v2.py:1`) but `FEATURE_DIM == 87` at runtime (verified by
   execution): `_MOD_FLAGS` is built from the sorted union of spacing +
   combining modifier names (`:154`), so the dimension grew with the tables.
   Traits are **explicit**, not implicit in symbols (§2.1) — with one real
   gap: gemination (§2.2).
4. **Local STIT ≠ UPB pin, but the modules read here are identical.**
   UPB pin: `8b9631f3df872982909d914f60b2b949442844ff` (`docs/PINS.md:14`).
   Local checkout `~/source/personal/mynah-stit` HEAD `43b1e8c0…` differs by
   exactly one experimental addition (`18cb172 Add experimental multi-leg CTC
   completeness scorer`: `src/stit/ctc_completeness.py` + 6 lines in
   `capabilities.py`; `git diff --stat` verified). `recognition.py`,
   `phonetics.py`, `acoustic.py`, `prompt_quality.py`, `contrast.py`,
   `dsp_features.py`, `latents.py` are byte-identical between pin and local
   HEAD. Pin not changed (not this task's call).

---

## 1. Inventory — what exists

### 1.1 Georgian (ka) domain probes — `reviews/20261225_phonetic/`

Common pipeline (all files below): pinned recognizer
`facebook/wav2vec2-xlsr-53-espeak-cv-ft` @ `2c733782da5604684829819a5eb744c193fe9398`
recipited in `floor_v1.json` (pin short form `2c73378`, `docs/PINS.md:21`),
used **only for span localization** with collapsed IDs (ejectives→plain
twins); the measurer is a linear probe on SSL hidden states. Honest name per
Neon2 Q5 (`MEASURER_NOTE.md:3-6`): "CTC-localized SSL probe", not
recognizer-independent.

| file | inputs → outputs | calibration status | known limits (quoted) |
|---|---|---|---|
| `ka_gate.py` | FLEURS ka_ge TSVs → census + hash-pinned donor slice JSON. Deterministic Mkhedruli letter→IPA route (`LETTER2IPA`, `:23-29`), **not** claimed MIT-frontend output | Census MEASURED: 16,519 ejective tokens / 2,879 rows (tʼ 5753, kʼ 2842, pʼ 2652, tsʼ 2645, qʼ 2253, tʃʼ 374); donor slice 1,500 rows | Limitations recorded in-file (`:138-145`): "FLEURS ka_ge exposes no speaker id: donor/eval split is by id-hash holdout + gender counts, NOT speaker-disjoint"; IPA is a letter route, receipt owed before training |
| `ka_floor.py` | receipt `eval` rows (100, ejective-bearing) → strict PER, collapse-PER, representability | **PER leg void**: `representable_ejectives` all `false` (vocab has no ʼ tokens); strict measurable 0/100 rows, `per: null`; collapse-PER 0.583 (6273 err/10764 ref), labelled "NOT the prereg floor" (`floor_v1.json`) | Prereg §9.1 STOP (>0.40) recorded, no gate weakened. Collapse-PER is diagnostic only |
| `ka_probe_extract.py` | ka audio + hull manifest (it/es/cs plain stops) → token JSONL: span frames/samples, hidden-state means layers 8/12/16/20 over span±1 (`:125`, `:183-186`), 6 acoustic features, context class | Extraction machinery; targets pʼ tʼ kʼ / pʰ tʰ kʰ / b d ɡ at 3 places (`EJ/ASP/VOI/PLACE`, `:43-47`) | Spans median 20 ms = **1 frame** (`MEASURER_NOTE.md:30-34`): acoustic battery on 1-frame spans "uninformative (AUC ~0.51–0.72)"; h16 window (±1 frame = 60 ms) "remains local but coarse" |
| `ka_probe_validate.py` | tokens → binary EJ-vs-ASP, EJ-vs-VOI cells; hull FA; place identity; cross-place (train lab+cor → test vel). Ridge (lam=10), train-Youden threshold, utterance-cluster bootstrap | **Binary form falsified by its own control**: "aspiration shortcut CONFIRMED (hull FA 0.86–0.93, cross-place AUC 0.065 inverted)" (`MEASURER_NOTE.md:10-12`) | Lesson carried into §3: a binary marked-vs-one-twin head learns the *absence of the twin's mark*, not the trait |
| `ka_probe_multiclass.py` | tokens → per-place EJ-vs-{ASP, VOI, HULL same-place}, dev-calibrated threshold (FA_ASP≤.05), sentence-disjoint tri-split | Real-test AUC lab .988 / cor .924 / vel .997; BA .955/.851/.971 (`probe_multiclass_v3.json`; h16) | Sentence-disjoint only (filename hash); speaker-generalization UNVERIFIED (`MEASURER_NOTE.md:41-46`) |
| `ka_probe_codec.py` | real tokens + Mimi round-trip tokens (`rt_audio_capture.py`: encode→decode on worker) → per-place probes trained REAL, tested RT; gates: RT AUC-lo ≥0.80, BA ≥0.75, FA_ASP ≤0.15 (`:9-10`) | **Coronal FAILS codec tier**: lab AUC .889 lo .831 BA .834 FA_ASP .107; vel AUC .981 lo .965 BA .933; **cor AUC .818 lo .754 BA .699** (`probe_codec_v1.json` h16 cor `auc_lo95_boot 0.754337…`; `MEASURER_NOTE.md:17-21`). Pooled real+RT training: lab FA_ASP .107→.036, cor unchanged (`probe_fixes_v1.json`) | Codec tier is binding: real-tier passes do not promote. RT hull FA at frozen thresholds still owed then |
| `ka_probe_domain.py` | RT tokens + TTS-domain tokens (PT/DE generations) → domain-adapted probe | Real-trained probes fail on generated audio: "TTS FA lab .40 / cor .18 / vel .79" (docstring `:3-5`) | Acquisition readout happens on generated audio, so the measurer must be re-calibrated per domain tier; real calibration alone does not transfer (cf. M3 REAL→GEN collapse, §3) |

Claim ceiling at receipt time (`MEASURER_NOTE.md:38-46`, still the honest
ceiling until the three owed items land): "Marking-level separation of
ejectives from same-corpus twins (sentence-disjoint) is supported for
lab/vel; coronal is borderline at codec tier. Cross-corpus hull validity
and speaker-generalization are UNVERIFIED." Place identity among ejectives
99.4% (h16): "place is separable; laryngeal mark is the hard axis" (`:35-36`).

### 1.2 Tamil / Amharic floor failures (recognizer PER legs)

Floors fail closed (quoted, `reviews/20261225_phonetic/SELECTION.md:22-23`):

> "Floors fail closed: >0.30 UNCALIBRATED, >0.40 INVALID. Tamil (.479) and
> Amharic (.483) are stated, not bypassed"

- Tamil: "Tamil recogniser floor .479 > .40 INVALID_EVALUATOR, 0 retroflex
  phones emitted" (`SELECTION.md:160`); status TRAINING OFF, probe-only
  (`:36`). The Tamil retroflex *probes* are VALIDATED (ʈ|t, ɖ|d, ɻ|r, ɭ|l
  cells, AUC .938–.999, `docs/STIT_CAPABILITY_MATRIX.md` §1) — the standing
  precedent that **marking-probe validity does not rescue a dead PER floor
  and does not license training gates**.
- Amharic: "Blocker: ZS1 floor .483 > .40 INVALID; recogniser cannot gate
  PER" (`SELECTION.md:154`); ejective data best available (51.5 h, 493
  verified speaker-disjoint speakers) but DEFERRED until recognizer fixed
  (`:35`). For a trait head this is the best *calibration* pool (true
  speaker-disjoint splits exist), blocked only on the PER leg it doesn't need.

### 1.3 Kabyle probes — `runtime/probe/kab_probe.py` (production lineage)

Inputs: train/eval JSONL with audio + IPA + `ipa_flags`. Outputs:
`calibration.json`, per-pair `probe_<m>_<p>_L12.npz`, held-out token JSONL in
`contrast-validate` format, `recogniser_cells.json` (descriptive, UNSUPPORTED).
Method: wav2vec2-xlsr-53-espeak-cv-ft hidden **layer 12 fixed in advance**,
centre ±1 frame (60 ms), LDA (lam 1.0) on training speakers only; timing by
CTC Viterbi of expected phones with emphatics aligned as plain twins, or
label-independent NEUTRAL groups (`ħ χ ʕ ʁ → h`, `q → k`, `:55`) so token
position cannot depend on the label. Pairs: ħ|h, ħ|χ, ʕ|ħ, ʕ|ʁ, tˤ|t, ðˤ|ð,
sˤ|s, zˤ|z, q|k (`:47-48`). Validated cells (held-out speakers, AUC .928–1.0;
tˤ|t REJECTED) are tabulated in `docs/STIT_CAPABILITY_MATRIX.md` §1.
Limits that matter for a trait head: (a) eligibility is flag-gated —
rule-derived twins (`spirant_rule` t/k/ð) are marked, not silently trusted
(`:15-17`, `:133-143`); this is the existing G2P label-noise hygiene to reuse;
(b) pooled cells can be position-confounded (ʕ|ʁ pooled REJECTED, per-context
validated) — calibration must be per-context, never pooled-blind.

### 1.4 PT nasalization §69 family (the "§69d" reference, corrected)

- §69 (lv60 CTC contrastive) and §69b (L12 segment-mean LDA, held-out AUC
  **0.529**, gate ≥0.80 FAILED) both read INCONCLUSIVE-measurer
  (`reviews/20261223_a2acoustic/ACOUSTIC_LEG_RECEIPT.md:17-48`).
- §69c sweep {L6…L20}×{mean, centre3}: no front-end locked (AUC max .579) —
  **but** corrigendum S69-04 traces both failures to a consumer-side Viterbi
  state-encoding bug (`s == 2j+1` vs STIT phone-index convention); verdicts
  stand as no-claims, reasons superseded (`ACOUSTIC_LEG_RECEIPT.md:3-8`).
- D1 rerun with the fix (`reviews/20261223_night/D1_RECEIPT.md`): every layer
  AUC .926–.960 speaker-disjoint; locked front-end = **layer 6, mean** (lowest
  passing); buggy-replica output dict-equal to the original (attribution
  exact). **But** steered-cell scoring still INCONCLUSIVE-measurer-calibration:
  G_ac=+5.13, sign 6/8, `anchor_in_real_iqr = False` — synthetic anchors sit
  outside the held-out real score distribution. Per-pair coverage thin: only
  ɐ clears n≥30 held (171). 1-frame spans remain (peakiness is real).
- §69d (peak-window features around the CTC peak) = recorded option only
  (§0 correction 2). It is the natural registered alternative front-end for
  traits whose cue is wider than 1 frame (nasalization, gemination), not a
  validated design.

Lesson for §2: layer choice is trait-dependent (nasal locks at L6, ka
ejective at h16, kabyle prespecified L12) → the head needs per-trait layer
selection on dev real speech, lowest-passing-layer rule, pre-registered.

### 1.5 STIT instruments (local checkout read; pin-identical per §0.4)

| module | inputs → outputs | calibration status / limits |
|---|---|---|
| `stit.recognition` (`recognition.py`, schema `stit.recognition/0`, EXPERIMENTAL) | Runner-written JSON per file (phones, times, confidence, recogniser identity) → `phone_content` v2 measures (content_dist/missing, first_phone_bad, extra_material, per, gross_content, last_phone_missing, prompt_leak) + `@chance` controls | STIT never runs a recogniser (`:3`). Believed only where calibrated on REAL speech of that language (`:22-24`); phones the inventory cannot emit are UNSUPPORTED via `unemittable()` (`:311-322`), never evidence of absence. `calibrate()` (`:380`) = clean_fp + chance-gap cells per language |
| `stit.phonetics` (`phonetics.py`) | Expected IPA + recognised IPA → per-feature recall/FA/J cells; `calibrate()` USABLE iff recall ≥0.7 and J ≥0.5 on ≥30 marked real tokens (`:175-207`) | FEATURES covers 11 predicates only: length, aspiration, ejective, implosive, click, retroflex, nasal_vowel, raised_r, front_rounded, open_mid, affricate (`:39-51`). **No voicing, place, manner, or gemination predicate** (geminate `tt` is collapsed to `tː` in `segment()`, `:96-97`). Aspiration measured UNRELIABLE (0/45 hi, 0/46 zu kept) per capability matrix §2 |
| `stit.acoustic` (`acoustic.py`) | Waveform → clip-level energy measures (active_s_est, SNR_est, clip_frac, lead/trail…) | EXPERIMENTAL; energy estimates, explicitly not VAD/listening (`:18-21`). No segmental trait content — QC/screening tier only |
| `stit.prompt_quality` | Waveform window (default first 5 s) → level/activity measures; `screen()` reference-relative INVESTIGATE notes | "No threshold, no verdict" by design (`:22-26`); licence field in extractor: MIT (STIT code), weights none (`prompt_quality.py:94-95`). QC tier for calibration pools, not a trait instrument |
| `stit.contrast` (`contrast.py`) | Cue tokens `{cls, value, word, corpus, context}` → validation cells: real_speech AUC-lo (word bootstrap), wrong_label permutation null (pooled cell rejected if null mean >.5), unseen_word, unseen_corpus; then paired compare | This is the reusable validation harness any trait cue must pass; per-context cells mandatory (pooled confound rejection built in) |
| `stit.dsp_features` | Waveform → frame tracks: RMS/band levels, LPC formants with per-frame reliability | Single-ceiling LPC v1; formants are estimates. Candidate cue source for vowel height/backness and tone-adjacent measures where SSL spans are 1-frame |
| `stit.latents` | safetensors header only → integrity facts (shape, frame count vs duration×rate) | Integrity, no readout. Not a recognizer input |
| `examples/runners/hidden_state_probe_runner.py` + `case:tamil-retroflex-probe` | Manifest + probe weights → contrast tokens / calibration cells | EXPERIMENTAL runner in STIT; the Tamil retroflex cells are the IN_STIT precedent for exactly the probe→cell path a trait head would reuse |

### 1.6 Mimi codec latents in UPB

- Trainer side: `make_model` builds model+Mimi from the pocket tree
  (`upbn/train.py:320`); Mimi is frozen (`:498-499`); training targets are
  cached latents via `cache_audio_rows(mimi=mimi, …)` (`:466`) imported from
  `train_cpe_distill` (pocket tree — **not present in this Mac checkout**,
  NOT verified locally beyond the import sites in `upbn/train.py`,
  `acquire3.py:491,596`, etc.). Codec runs at 12.5 fps (80 ms/frame) per
  records (`COMPOSITIONAL_DESIGN.md` §5; `ATLAS.md`).
- Recognizer side: **no UPB code probes Mimi latents for segment traits.**
  The only recognizer-side codec use is round-trip *audio* (Mimi
  encode→decode→wav) re-scored by the XLS-R probes (`rt_audio_capture.py`,
  ka codec tier §1.1). EOS screens tap generated-side Z/L12/L20 latents
  (`experiments/r9/next/residual_head_screen.py`) — model-internal
  trajectories, not an acoustic recognizer for arbitrary audio.
- Implication: a Mimi-latent trait head would be new extraction code
  (mimi.encode on real/RT/generated audio @12.5 fps). At 80 ms/frame a stop
  burst+ejective release occupies 1–2 frames; the ka coronal codec-tier
  failure (lo .754 through *decode+re-encode at XLS-R*) predicts the fast
  laryngeal cues are the first thing a 12.5 fps representation loses. Mimi
  latents are a second view at best (§4, P2), never the primary front-end.

### 1.7 Existing single-trait coverage (summary of §1.1–1.5 + capability matrix)

| trait (phonetics_v2 name) | existing instrument | status |
|---|---|---|
| ejective (`ejective`) | ka per-place probes (3 places, stops) | real tier PASS lab/vel, cor borderline; codec tier cor FAIL (lo .754) |
| aspirated (`aspirated`) | recognizer feature (STIT) | UNAVAILABLE: recogniser never emits ʰ on real speech; VOT extractor design-only (matrix §2) |
| pharyngealized (`pharyngealized`, ˤ) | kab probes sˤ| s, zˤ|z, ðˤ|ð (+tˤ REJECTED) | VALIDATED per context (AUC .928–.976) |
| place uvular vs velar (`place_uvular/velar`) | kab q|k probe; ka place-identity 99.4% (EJ only) | probe VALIDATED (q|k); general place readout = identity-among-EJ only |
| retroflex (`place_retroflex`) | Tamil probes ʈ|t ɖ|d ɳ|n(REJECTED) ɻ|r ɭ|l | VALIDATED per context; PER floor .479 INVALID blocks training gates, not probes |
| nasalized (`nasalized`) | PT §69c/D1 LDA (L6 locked); FR recognizer cells .90/.01 doc-only | real AUC .926–.960 (ɐ pair only gated); anchor-IQR gate FAIL → INCONCLUSIVE-measurer-calibration |
| voiced (`voiced`) | Beja stop-voicing DSP evaluators (AUC .875/.948 real, 2 speakers); frame localizer | PARTIAL (matrix §2); strongest feature not stop-specific (C18) |
| long / half_long (`long`) | Czech recognizer length .73/.01; Beja CTC margin AUC .718 (below .75 bar) | PARTIAL per language; UNRELIABLE in it/lg/yo/hi/ha/et/nl/de/en |
| geminate (`geminate` — absent, §2.2) | Stage-V gap cue rejected (label-induced .57 class-blind); B08 all spans 1-frame | UNAVAILABLE as localizer; Kabyle labelled geminates = cheapest calibration set (matrix §2) |
| tone (`tone_start/end`) | Yoruba F0 H|L AUC .78, M|L .59 | PARTIAL group-level; M|L not usable |
| labialized (`labialized`) | Shona centroid cue AUC .815 pooled | EXISTS_UNCALIBRATED (no held-out speaker control) |
| manner (stop/fricative/affricate/…) | recognizer symbols + affricate feature | PARTIAL; no dedicated calibrated manner probes |

---

## 2. Design — factorized articulatory head (extend probes, no new recognizer)

### 2.1 Trait table: already explicit (one addition owed)

`upbn/phonetics_v2.py` provides the supervision table verbatim:
`BASES` (105 base symbols, `:94-152`) each mapped to place (11 values,
multi-label capable: `place.split("+")`, `:87`), manner (10 values, `:78-81`),
voice (0/1); vowels to height (7), backness (3), round. Modifiers:
`SPACING_MODIFIERS` (`:27-41`: long, half_long, aspirated, breathy,
labialized, palatalized, velarized, pharyngealized ×2 forms, rhotic,
prenasalized, ejective, lateral_release) and `COMBINING` (`:43-72`:
nasalized, syllabic, devoiced, voiced_diacritic, tone_high/low/mid/
falling/rising, …). Tone levels Chao 1–5 → `tone_start_k/tone_end_k`
(`:395-397`). `segment_feature_vector(seg, version=2)` (`:321-398`) is the
exact function the trainer consumes (`upbn/encoder.py:407`), so recognizer
supervision and generator conditioning share one trait semantics — no
second phonetic theory to reconcile. `unknown_symbol` bit exists (`:338-339`):
unmapped G2P output is representable in-labels and must be excluded/abstained,
never coerced.

**Cost of the explicit table: ~zero for 25 of 26 traits** (enumeration +
tests). The one gap:

### 2.2 Gemination is not in the table

Verified by execution: `segment_feature_vector('tt', version=2)` sets
neither `long` nor any quantity bit (two bases, no ː mark); `'tː'` sets
`long`. STIT's `phonetics.segment()` instead collapses `tt → tː` (`:96-97`),
so the two codebases *disagree* on geminate notation. Fix costed: one
derived bit `geminate` = doubled identical base in the segment string
(utterance-level, before segmentation), exactly as the §6 prototype wrapper
does, plus an inventory audit of which pools write geminates doubled
(it) vs ː-marked vs rearticulated. Until that audit receipts, geminate
labels are NOT_MEASURED — do not silently read `long` as geminate.

### 2.3 Architecture (all components reused; new code is glue)

```
audio (real | RT | generated)
  └─ pinned XLS-R-53-espeak-cv-ft @2c73378 (frozen, worker-resident)
       ├─ CTC logits ── collapsed/NEUTRAL ids ── Viterbi (stit.ctc_tail,
       │                phone-index convention post-S69-04) ── spans
       └─ hidden states per layer ── span±1 mean pool (60 ms)
            [registered alternative: §69d peak-window ±2..3 frames]
  └─ DSP tracks (stit.dsp_features): duration, F0, formants, VOT-ish cues
       └─ per-trait ridge/LDA heads (closed form; ka lam=10 / kab LDA)
            └─ per-trait dev thresholds (real speech only)
                 └─ validity-mask projection + abstention (§2.5)
                      └─ trait tokens → STIT contrast/calibration cells
```

- **Front-end**: pinned snapshot only. Layer selected per trait on dev real
  speech (lowest passing layer rule, §69c precedent; ka h16 and PT L6 differ,
  so a single locked layer for all traits is a known-wrong simplification).
  Layers {6,8,12,16,20} sweep is the ka/§69c candidate set; selection blind
  to generated cells.
- **Localization**: collapsed/NEUTRAL ID alignment (ka `COLLAPSE`, kab
  `NEUTRAL`) — the recognizer decides *where*, never the class. Label-dependent
  alignment is forbidden (it leaks the answer into the span).
- **Heads**: one ridge per trait bit (multi-label; place/manner are
  multi-label in the table, e.g. ɕ postalveolar+palatal, w bilabial+velar).
  Multi-class softmax over segments is rejected: it cannot emit unattested
  combinations, which is the entire point of an open-inventory head.
- **Second view (optional, P2)**: Mimi-encoded latents @12.5 fps as an
  auxiliary feature block, admitted only if it lifts a *failed* trait's
  codec-tier cell without breaking its real tier. Default off.

### 2.4 Identifiability — traits are not independent, and not all are span-readable

| trait group | dependence / confound | readable from 1-frame span±1? |
|---|---|---|
| ejective vs aspirated vs voiced (laryngeal trio) | Mutually exclusive on a stop; ejective ≈ −aspirated acoustically (closed glottis). Binary heads shortcut (measured). Aspirated needs post-burst interval (VOT, 30–80 ms) wider than the span | Partially: ejective YES at lab/vel (ka), cor FAILS codec tier; aspiration NO reliable span feature today (VOT extractor unbuilt, matrix §2) → needs peak-window/post-burst features |
| place (11) | Colours neighbouring vowels (kab W1 window exists for this); dual-place bases break single-label softmax | Yes among stops (ka EJ place 99.4%); fricative place (ʃ~s~ʂ) untested as readout |
| manner (10) | Affricate = stop+fricative sequence (tie-bar parse collapses to affricate in table, `:358-360`); untied `tʼs` unions manners | Stop/fricative/nasal likely; affricate-vs-sequence is a segmentation question, not a head question |
| pharyngealized (ˤ) | Secondary articulation spread to adjacent vowels; pooled cells position-confounded (ʕ|ʁ) | Yes per-context (kab); needs neighbour-window features (W1) — span-only head will under-read |
| nasalized (vowel) | Confounded with vowel quality (ɐ centralization) and nasal-coda coarticulation (Neon §69 critique); ũ vocab collision (lv60 ids 191/374) | L6 peak frame AUC .93–.96 on ɐ pair only; cross-vowel generalization UNPROVEN (§70 blocked) |
| voiced | Closure voicing + burst; energy feature not stop-specific (C18) | DSP evaluators PARTIAL; SSL head untested as calibrated readout |
| long / geminate | Duration of closure/vowel — CTC spans are 1-frame peaks, so span-mean features *cannot* carry duration by construction | **No** — needs duration cue (alignment-free or peak-window width); B08 precedent: all Italian spans 1 frame |
| tone (start/end) | F0 trajectory over the vowel, speaker-normalized | **No** (peak frame ≠ contour); F0 DSP tier (yo H|L .78 precedent) |
| vowel height/back/round | Formant structure; height_ge_* is ordinal in table | DSP LPC formants candidate; SSL untested |
| sibilant, rhotic, lateral_release, breathy, creaky, prenasalized, labial-/palatal-/velar-ized | Secondary articulations; each needs its own minimal-pair calibration pool | Unknown per trait — this is what the calibration receipts (§5) are for |

Output-space constraint follows: predict trait *groups* with shared
threshold/abstention logic (laryngeal trio as one 3-way decision over
{plain, aspirated, ejective, voiced} per place is the ka multiclass form,
generalized), not 26 independent coin flips.

### 2.5 Validity mask + abstention

- **Mask source**: attested trait vectors from approved pool inventories
  (segment strings actually present in receipted pools), per language +
  a universal phonetic-validity layer generated from `BASES` × modifier
  combinatorics with hard constraints (ejective⇒voiceless obstruent;
  aspirated⇒obstruent; nasalized-vowel⇒vowel; place exactly ≥1 for
  consonants…). Two masks, two reports — a projection onto the *language*
  mask that changes a trait is a finding, not a correction.
- **Projection is graded, not exact**: nearest valid vector under
  per-trait-weighted Hamming; distance > τ_group, or any trait score inside
  its margin band, → abstain that trait (not the whole segment unless place
  abstains). The §6 prototype demonstrates why: independent per-trait
  thresholds put 100% of synthetic predictions off exact-mask (mean Hamming
  5.55/26) — exact-match enforcement would abstain everything. (Synthetic
  demonstration of the logic flaw, not a speech measurement.)
- **Abstention reporting**: coverage per trait + Manski bounds (abstained
  counted as both marked and plain) on every rate, `iv_table.py` precedent.
  A rate without its abstention bound is not quotable.

### 2.6 Label noise from G2P/frontends

Labels come from frontend IPA, which is "what the system was told", not
ground truth (`stit.recognition:18-21`). Mitigations already in-tree, all
mandatory: (a) `unknown_symbol` segments excluded from training, counted
(`phonetics_v2:338`); (b) frontend flags gate eligibility, rule-derived
twins marked (`kab_probe.eligible`, §1.3); (c) letter-route ka labels are a
recorded non-MIT route — usable for probe calibration receipts, flagged as
provenance debt, never silently upgraded (AGENTS IPA-provenance rule);
(d) per-language label-tokenization audit before calibration (ũ-type
collisions, lv60 191/374 precedent from D1); (e) STIT `wrong_label`
permutation null per cell — a cell whose null mean >0.5 is confounded and
stays rejected regardless of AUC.

---

## 3. Reuse-vs-new analysis

| capability | reuse (exists) | new work owed | verdict |
|---|---|---|---|
| Token extraction (span + hidden states) | `ka_probe_extract.py` (generalizable: replace EJ/ASP/VOI target list with phonetics_v2 trait filter), `kab_probe.py`, STIT `hidden_state_probe_runner.py` | Generalize target selection to "any segment with ≥N tokens of traits T"; emit trait-vector label per token | **REUSE + generalize** (P1) |
| Head fitting | ridge lam=10 (ka), LDA lam=1.0 (kab/§69b), Youden thresholds, cluster bootstrap — all in-tree | Multi-label loop over trait bits; per-trait layer selection | **REUSE** |
| Calibration/validation cells | `stit.contrast.validate` (real_speech lo, wrong_label null, unseen_word/corpus), `stit.phonetics.calibrate` (recall/J bars), `stit.calibration` registry format, `stit.recognition.calibrate` | Per-(trait × language × context) cell receipts on real pools | **REUSE** |
| Codec tier | `rt_audio_capture.py` + `ka_probe_codec.py` pattern (train real → test RT, frozen thresholds) | Run per trait; Mimi-latent variant only as P2 experiment | **REUSE** |
| Hull/TTS false-alarm tiers | `ka_probe_domain.py`, `tts_fa.py` patterns; hull plain-stop token sets | Per-trait negative sets (same-place plain, other-language plain, generated plain) | **REUSE** |
| Trait table | `phonetics_v2.segment_feature_vector(v2)` (87-D) | `geminate` bit + inventory audit (§2.2); ũ-style collision audit per pool | **REUSE + 1 bit** |
| Validity mask / abstention | `iv_table.py` bounds logic; STIT ABSTAINED status plumbing | Mask builder + graded projection (new, ~100 lines, prototype in §6) | **NEW (small)** |
| Speaker-disjoint splits | kab speaker-grouped folds; §69c md5(speaker)-split; Amharic 493 verified speakers (pool metadata) | ka FLEURS: SV pseudo-speaker audit owed (MEASURER_NOTE items 1–3); until then ceiling stays sentence-disjoint | **REUSE + audit owed** |
| Duration/tone/formant cues for geminate/tone/vowels | `stit.dsp_features` (LPC), yo F0 precedent, Beja duration evaluators | Per-trait DSP cue definitions + STIT contrast validation | **NEW cues, validated via REUSE harness (P4)** |
| Fine-tuned multi-task recognizer | — | Full training + licence/data audit; breaks every frozen-probe calibration precedent; domain-collapse precedents (M3 REAL→GEN below chance) | **REJECT now (P3)** |

What a shared trait head adds over per-contrast probes: (1) one extraction
pass serves all traits (probes re-extract per contrast today); (2)
host-held-out cells become routine (train trait on places/langs A, test on
B) — the compositionality falsifier the per-contrast probes approximate
ad hoc (ka cross-place); (3) cross-trait consistency becomes measurable
(mask violations = measurer or generation defects, distinguishable);
(4) calibration debt is visible in one registry instead of per-probe JSONs.
What it does **not** add: segment identity claims. Every receipt above is
marking-level ("modifier detection, not consonant identity", `iv_table`
docstring; ledger NDR-02). Identity requires the joint leg (recognizer
PER or identity rule) which is exactly what is INVALID for ta/am/ka today.

---

## 4. Per-proposal table (Task-B style)

| # | proposal | builds on | new code / data | first falsifier (pre-registered cell) | verdict |
|---|---|---|---|---|---|
| P1 | Generalized trait-token extractor + multi-label ridge head on pinned XLS-R, per-trait layer selection, STIT cells | ka/kab extractors+heads, phonetics_v2, stit.contrast/calibration | Trait-filter generalization; mask/abstention (§2.5); geminate bit | Host-held-out coronal ejective codec tier (lo ≥.80, BA ≥.75) — the standing ka failure; if P1 cannot pass where the binary probe failed, stop | **GO to preregistration** (LAN CPU extraction; §5 artifacts) |
| P2 | Mimi-latent (@12.5 fps) trait head as second view | Trainer Mimi (frozen); RT capture pattern | mimi.encode extraction path (new); alignment of 80 ms frames to segments | Any fast laryngeal trait (ejective coronal) codec tier vs P1 — predicts fail at 1–2 frames/segment | **HOLD** — experiment only behind P1 failure, never primary |
| P3 | Fine-tune XLS-R CTC with trait-auxiliary loss (new recognizer) | Pinned snapshot weights | Training pipeline, data/licence audit (companion components), re-calibration of everything | Domain tier: real-calibrated head must survive RT + generated tiers (M3 collapse precedent) | **REJECT now** — unjustified cost/risk at current evidence; revisit only if P1+P4 plateau |
| P4 | DSP cue battery for span-blind traits (VOT aspiration post-burst, F0 tone, closure duration geminate, LPC vowel quality) | `stit.dsp_features`, `stit.contrast.validate`, Beja/yo precedents | Cue definitions per trait; peak-window (§69d) variants registered as alternatives | Each cue: real_speech AUC-lo + wrong_label null per context (STIT harness, unchanged gates) | **GO in parallel with P1** for aspiration/geminate/tone only |
| P5 | Blind human A/B listening as dispute backstop | §69c candidate-of-record; listening-pack rules (AGENTS) | Owner labelling sessions (pending, not queued) | n/a — gold standard, not a gate | **HOLD pending owner** — already the recorded path for §69 disputes |

Explicit preference: **extend probes (P1+P4). No new big recognizer (P3).**

---

## 5. Controls design (binding for any P1/P4 preregistration)

1. **Speaker-disjoint, truly.** Splits by real speaker id where the pool has
   one (Amharic snapwre 493 verified; Tamil CV17; Kabyle CV17). FLEURS ka
   has no speaker id: ceiling stays **sentence-disjoint PROVISIONAL** until
   the owed SV pseudo-speaker audit (`MEASURER_NOTE.md` items 1–3) upgrades
   it. Never report a ka cell with a speaker-disjoint claim today.
2. **Language-held-out.** Calibrate trait cells in language A pools; test
   transfer in B with B-real calibration first (§70 amendment: never
   calibrate the measurer in B on the model's own B generations — circular).
   A trait cell is quoted per (trait × language); no pooling across languages
   without a per-language cell beside it.
3. **Host-held-out (trait seen, host unseen).** Train ejective head on
   lab+vel hosts, test on coronal (ka `cross_place` cell generalized);
   train pharyngealization on sibilants, test on stops; nasalized on ɐ,
   test on other vowels (the unproven §69→§70 step). Report AUC + FA with
   abstention bounds. The binary ka cross-place AUC 0.065 (inverted) is the
   standing falsifier: a trait head that shortcuts will invert here.
4. **Codec round-trip tier beside every real tier.** Train/threshold on
   REAL dev, freeze, test on Mimi RT. Gates proposed (ka codec tier,
   unchanged): AUC-lo(bootstrap) ≥0.80, BA ≥0.75, twin FA ≤0.15. Coronal
   ejective lo .754 is the current failure this tier exists to catch; a
   real-tier pass promotes nothing.
5. **Domain tiers for generated audio.** Before scoring any candidate,
   measure the head's FA on generated *plain* twins (TTS-domain baseline,
   `ka_probe_domain` pattern: real-trained FA lab .40/cor .18/vel .79 —
   that probe was correctly not used as a gate). Generated-domain cells are
   descriptive until a domain-adapted head passes RT+hull tiers.
6. **Shortcut controls (mandatory negative sets, same-place):**
   aspirated twins for ejective, voiced twins, other-language plain stops
   (hull), **all contexts** not only primary — ka hull FA all-contexts
   0.41–0.47 vs primary-context 0.125–0.182 (n=26) is the lesson: primary-only
   FA is underpowered and optimistic. Plus STIT wrong-label permutation null
   and unseen-word cells per trait.
7. **Abstention with coverage.** Margin bands per trait (dev-set), mask
   distance per §2.5, coverage printed beside every recall/FA, Manski bounds
   on rates. Abstained tokens stay in denominators (STIT ABSTAINED plumbing).
8. **Calibration on human real speech only — never on judged outputs.**
   Thresholds, layer selection, and cell verdicts derive from real pools.
   Generated/RT/judged audio is test-only. Any threshold tuned on generated
   audio voids the cell (circularity; §70 amendment precedent).
9. **Per-context cells, never pooled-blind** (ʕ|ʁ pooled REJECTED / per-context
   validated; STIT contrast null-mean rule enforces this mechanically).

### LAN artifacts P1 needs (exact; none present on this Mac)

| artifact | exists where | gap to close on LAN |
|---|---|---|
| Pinned recognizer snapshot `2c73378…` + vocab | worker 1 (PINS:21) | none — fingerprint-verify on use |
| ka token extraction (h8/12/16/20, span±1) | worker receipts (`probe_multiclass_v3.json` etc. mirrored in `reviews/20261225_phonetic/`) | token JSONL itself is worker-side; re-extraction or retrieval receipted by hash |
| Generalized trait extractor (P1 code) | prototype logic in §6 only | implement from `ka_probe_extract.py` generalization; CPU/GPU extraction pass per pool (ka extractor docstring: "GPU intended (cuda if available else cpu)") — cost metered on LAN, not estimated here |
| RT audio + RT tokens (ka) | `rt_audio_capture.py` pattern ran on worker (probe_codec receipts) | per-trait RT cells beyond ejectives |
| Amharic real pool (speaker ids, 51.5 h) | snapwre on worker (SELECTION §3.1) | route draft receipt (`reviews/20261226_macwindow/AMHARIC_ROUTE_DRAFT.md`) + census gate before freeze |
| Tamil CV17 retroflex tokens | worker B registries (matrix §1) | reuse as-is for retroflex-place cells |
| Hull plain-stop token sets (it/es/cs + generated PT/DE) | `ka_probe_extract` hull branch; `tts_fa.py` | RT-hull singleton stops (capture queued at receipt time) |

---

## 6. Prototype (CPU, local synthetic fixture — machinery demo, not speech evidence)

`reviews/20261228_archwindow/trait_head_prototype.py` (numpy only, seeded,
no downloads; `--selftest` asserts). Trait labels are read from the real
`phonetics_v2.segment_feature_vector(version=2)` plus the derived
`geminate` bit (§2.2). Acoustic features are synthetic: trait-prototype
directions + speaker offsets + a designed aspiration confound (ejective
direction carries −0.7·aspirated component, §2.4) + noise. Observed run
(2026-12-28, this Mac):

- Self-test PASS (5 groups): trait-table reads (pʼ, tˤ, ɐ̃, t͡sʼ);
  geminate gap in phonetics_v2 confirmed (`tt` → long=0) and wrapper bit=1;
  mask rejects ej+asp+voiced impossible vector, projection lands valid;
  speaker splits disjoint; predictions finite.
- Multi-label ridge, speaker-disjoint test: per-trait AUC .75–.91 across
  19 reported traits (synthetic by construction — proves wiring, not signal).
- Host-held-out ejective (train lab+vel → test coronal twins): AUC .911.
- **Shortcut control replicates the ka mechanism qualitatively**: binary
  EJ-vs-ASP head hull-plain FA **0.444** vs EJ-vs-{ASP,VOI,HULL} negatives
  FA **0.069** (n=72). Same direction as ka (0.86–0.93 → ≤0.10 gate) under a
  designed confound — the control, not the number, is the deliverable.
- Mask: exact-match off-mask rate 1.000, mean Hamming 5.55/26 → graded
  projection required (§2.5); margin abstention trades hull-FA .028→0.0 as
  coverage falls 1.000→0.420.

No real-speech claim is made from this run. It demonstrates that the
P1 code path (trait labels → heads → splits → shortcut control → mask →
abstention) executes on CPU in seconds with local fixtures only.

---

## 7. Licence / compatibility notes (no adoption recommendation)

- **Pinned recognizer** `facebook/wav2vec2-xlsr-53-espeak-cv-ft` @ `2c73378`
  (`docs/PINS.md:21` records name+revision only — **no licence recorded in
  UPB pin records**). Light web fetch 2026-12-28: the HF model card tags
  `License: apache-2.0`. That is the card's claim only; per AGENTS policy the
  component audit (base XLSR-53 weights licence, Common Voice fine-tune data
  terms, espeak table licence) is **NOT verified** here and remains owed
  before any adoption decision beyond the existing pinned use.
- **lv60 snapshot** `ae45363b…` (PT §69/D2 lineage) is a different snapshot
  of the same family; do not conflate its calibration receipts with the
  `2c73378` pin.
- **Mimi / pocket-tts weights**: no licence record found in `docs/PINS.md`
  or `docs/MODEL_REGISTRY.md` during this study — **NOT verified**. P2 is
  gated on that audit regardless of its technical falsifier.
- **STIT code**: extractor licence field states "MIT (STIT, numpy), weights:
  none" (`prompt_quality.py:94-95`) for DSP extractors; other modules carry
  no weights. Reuse of STIT machinery (P1) needs no new weights licence.

## NOT verified

- Any trait readout on real speech (prototype is synthetic-fixture only, §6).
- ka speaker-generalization (FLEURS no speaker_id; SV audit owed) and RT-hull FA.
- Cross-vowel nasalization transfer (§70 unstarted, measurer uncalibrated at anchor tier).
- Geminate trait labels (notation audit owed, §2.2); tone/geminate/vowel-quality runtime readouts.
- Mimi-latent trait readability (P2 falsifier unrun; licence unrecorded).
- Layer rankings beyond the recorded ka h16 / PT L6 / kab prespecified L12 cells.
- `train_cpe_distill.cache_audio_rows` internals (worker/pocket tree, absent on this Mac).
- Worker-side existence/hash of every LAN artifact in §5 (read-only Mac study; no SSH by design).
- HF licence beyond the card tag (§7); base-weights and training-data terms unaudited.
- STIT pin bump (local HEAD +1 experimental file vs pin; judged out of scope, owner call).
- Worker-side STIT/recognizer fingerprints and deployed hashes (zero SSH by design; `docs/PINS.md` quoted, not re-verified on workers).
- `ka_probe_domain` real-trained TTS-FA figures (lab .40/cor .18/vel .79) — quoted from the script docstring, not re-derived from its JSON receipts in this study.
- HF model-card content beyond the `License: apache-2.0` tag (fetch truncated; base XLSR-53 weights and Common Voice ft data terms unaudited, §7).
- STIT test suites (read-only source inspection only; no STIT code executed, no Mac test run) and the full D1b/LOVPO receipts beyond their headers.
- Sibling artifacts in this directory (`JOINT_SUPERVISION_DESIGN.md`, `composer_prototype.py`) — parallel tasks, not reviewed here.

---

*Path: `reviews/20261228_archwindow/ARTICULATORY_RECOGNIZER.md` (+ `trait_head_prototype.py`).*
*Five-line summary: (1) The trait table, pinned XLS-R frontend, probes and STIT calibration already exist; ka coronal codec lo .754 and ta/am floors .479/.483 bound what may be claimed. (2) Design = generalized trait-token extractor + per-trait ridge heads + graded validity mask/abstention, labels from phonetics_v2 (87-D, one geminate bit owed). (3) Prefer extending probes (P1+P4); reject a new fine-tuned recognizer now (P3); Mimi-latent head on hold behind its 12.5 fps falsifier (P2). (4) Controls: speaker/lang/host-held-out cells, codec tier, generated-domain baselines, calibration on human real speech only. (5) CPU prototype on a synthetic fixture passes its self-test and replicates the aspiration-shortcut control qualitatively (hull FA .444→.069); real-speech evidence needs the LAN artifacts in §5.*




===== FILE 5: JOINT_SUPERVISION_DESIGN.md (full) =====
# Joint phonetic + temporal supervision — design study (2026-12-28, Mac-only)

Status: **design only.** No training, generation, SSH, or worker access.
`experiments/r9/next/residual_head_screen.py` is read, not modified or
duplicated. This note proposes how auxiliary temporal supervision could
attach to the existing Track S trainer; it ratifies no gate and authorizes
no GPU spend. Cumulative budget context at last record: 224.022/380 GPU-h
used, 155.97 remaining (`PLAN.md` §13.31); a joint-supervision arm is
Track S primary-line work and needs its own pre-registration, independent
review (`docs/REVIEW_POLICY.md`), and owner GO before any LAN run.

Sources read in full for this design:
`experiments/r9/next/residual_head_screen.py` (header + gates),
`reviews/20261227_macwindow/RESIDUAL_HEAD_NOTES.md`,
`reviews/20261227_macwindow/NEON_RECONCILIATION.md` §Q3,
`reviews/20261226_macwindow/EOS_TAXONOMY.md`,
`upbn/objective3.py`, `upbn/grad_conflict.py`, `upbn/acquire3.py`,
`reviews/20261224_mac2/INDUCTION_PREREG.md` + `neon_ind/ANSWER_RAW.txt` +
`fps_accounting.py`, `reviews/20261223_mac_research/DATASET_TIMING_AUDIT.md`
+ `DATASET_CONTRACT_DESIGN.md`, `reviews/20261224_mac2/timing_artifacts/REPORT.md`,
`PLAN.md` §13.27–13.30. Pocket Duplex results below are cited from UPB's own
audit (`reviews/20261224_mac2/duplex/REPORT.md`, summarized in the Neon IND
answer); the duplex repository itself was not re-read this window.

## 0. Binding separation: training signal vs serving controller

Two different claims must never share a gate:

1. **Supervision as a training signal (this design).** Auxiliary heads
   exist to shape the shared backbone during acquisition. The strongest
   deployable form drops the heads at export, so inference is unchanged
   (INDUCTION_PREREG variant (a) Arm 1; Neon IND §3). A training-signal
   claim is decided by matched free-running LAN measurements
   (acquisition, retention, EOS battery v2), never by TF fit.
2. **Head as a serving controller (residual screen's path).** Whether a
   remaining-content readout on frozen free-running states may gate,
   suppress, or force stopping is decided *only* by the residual screen's
   pre-registered gates G1/G2a/G2b (`EOS_TAXONOMY.md` §4.1 as amended §4.3;
   `residual_head_screen.py`: G1 matched AUC ≥ 0.80, lo95 ≥ 0.75, and
   ≥ best baseline + 0.15 including the Z ceiling; G2a/G2b transfer ≥ 0.75)
   plus, for any controller use, the battery-v2 content leg. A positive
   joint-training result does **not** promote a head to controller, and a
   residual-screen pass does **not** by itself justify joint training.
   This design must not bypass g1/g2: Stage 0 below reuses them verbatim.

Current objective (unchanged by this design): `native_loss3`
(`upbn/objective3.py`) returns `total = flow + eos_weight * eos` with the
fixed log-variance (`REFERENCE_LOGVAR = 0.0`), optional anchor terms on
replay rows (z / EOS / velocity / velocity-null), and separate passes for
the twin contrast hinge (`contrast_terms3`) and retention terms. The
trainer (`upbn/acquire3.py`) calls `native_loss3` once per main batch
(line 835), then optionally the contrast and retain passes, then
`loss.backward()`. Any aux term attaches the same way the anchor terms
already do: inside `native_loss3`, masked to selected rows, weighted,
reported separately in the metrics dict, off by default and
bit-identical when off. No new trainer loop is needed.

## 1. Multi-task design

### 1.1 Primary task — unchanged

Flow-matching (+ native EOS BCE at `eos_weight=0.1`, twin hinge and
anchors exactly as configured for the matched control) is the primary
task. `docs/SUPERVISED_TRACK.md` discipline (`AGENTS.md` Track S) applies:
no loss, module, or adapter is added to the supervised line unless a
matched comparison against the plain baseline shows it is needed. The
auxiliary terms below are therefore *candidates under test*, each behind
its own flag, default off.

### 1.2 Auxiliary heads and taps

Heads are small causal readouts (linear/ridge-equivalent or 1-hidden-layer
MLP, mirroring the residual screen's fixed recipes so Stage 0 and Stage 1
heads are comparable). Candidate taps, in the residual screen's vocabulary
(`TAP_KEYS` / `PLAN_TAPS` in `residual_head_screen.py`):

| Tap | What it is | Trainer availability | Role in this design |
|---|---|---|---|
| `EOS` (`z_pre_eos`) | Exact EOS-head input, final backbone output `z` | Available now: `_backbone_z` output in `native_loss3` | Primary aux tap (cheapest; same tensor the EOS loss reads) |
| `L12`, `L20` | Intermediate transformer-layer outputs (capture taps) | **Not exposed by the trainer today** — `native_loss3` computes only the final `z` via `_backbone_z`; capturing L12/L20 needs a forward-hook change + review | Secondary taps; enter only if Stage 0 localizes signal there (residual screen already compares them) |
| `Z` | Generated/teacher codec latents | Input side (`normalized`), not a backbone state | **Ceiling/baseline only** (acoustic realization), never a plan head |

Attach point: a single aux module per tap, reading the tapped tensor
before `out_eos`/`flow_net` consume it. Detached vs attached is the
gradient-management variable (§2), not an architecture change.

### 1.3 Target definitions (from `words[]`, at 12.5 fps)

Codec frames are 80 ms (`fps_accounting.py`: `FPS = 12.5`). `words[]`
spans are seconds from 20 ms aligner frames. Conversion to frame labels
is a consumer operation (`frame = round(t * 12.5)`), per the timing
contract.

**Recommended target (adopted from INDUCTION_PREREG): syllable-nucleus-
weighted word-interval progress.** Anchor on real `words[k] = [start_k,
end_k]`; weight word *k* by `max(1, nuclei(k))` (deterministic IPA vowel
count, STIT `vowel_indices`); interpolate linearly inside the span;
hold **flat** in inter-word gaps (real pauses are preserved, not
smoothed over). Auxiliary discrete targets derived from the same spans:

- `remaining_words(t) ∈ {0,1,2,3+}` and its binarization 0-left vs ≥2-left
  (the residual screen's primary contrast form, at word granularity);
- boundary events `START`/`END` at span edges and `GAP` on inter-word
  gaps ≥200 ms (15.6% of gaps in the local subset; §1.4);
- `complete(t) = 1{remaining == 0}`.

**Never interpolate phone timings inside a word.** There is no
phone-level ground truth in the pools; uniform in-word allocation is
tagged `derived:uniform-in-word`, weak-loss only, never a gate
(`DATASET_CONTRACT_DESIGN.md` rule 3). Phone-fractional targets are not
identifiable at 80 ms (§1.4) and are excluded from this design.

### 1.4 Quantization accounting (measured, local subset)

From `fps_accounting.py` rerun on the 9,925-row local pilot subset
(AF/HI; *not* anchor pools — see §4), as reconciled in `PLAN.md` §13.28
and Neon IND §4:

- Boundary quantization to the 80 ms grid: **median 20 ms, p90 40 ms**
  (the physical grid limit).
- Phoneme-CTC infeasible (`len(phones) + repeat_blanks > duration × 12.5`):
  **6.22% overall (617/9925)**, worst language 19% in the original
  accounting and **36–39% in `et.cv`/`nl.fleurs` subsets** on rerun.
  Syllable nuclei: `nuclei > frames = 0/9925` (corrected accounting;
  single-token nucleus CTC infeasible 1.39%).
- Inter-word gaps ≥200 ms: **15.6%** of gaps.

Consequences for word targets at 80 ms/frame:

- A typical content word (several syllables, ~250–400 ms) spans ~3–5
  frames; ±40 ms boundary error is ~10–16% of its duration — usable with
  a ±1-frame tolerance band.
- A short function word (~60–140 ms, the class the timing-audit
  corrigendum flags: 3–7 aligner frames at 20 ms, boundary jitter
  1–3 frames = 30–100% of word duration) spans **1–2 codec frames**;
  ±40 ms quantization is 30–100% of the word. Words <80 ms have no
  guaranteed frame (**unrepresentable** as intervals); words <160 ms
  have <2 frames. These are down-weighted (INDUCTION_PREREG: "down-weight
  words <80 ms") or excluded from boundary-event supervision, but the
  *rows* are kept (§4.3).
- Exact word-duration distribution at 80 ms frames for the anchor pools
  is **not** in the records read (only the pilot-subset feasibility
  numbers above); deriving it is a Stage-0 LAN measurement (§4.4).

Loss form for progress: Huber with a ±1-frame (80 ms) boundary ignore
zone; boundary events: BCE with the same ignore zone. Rate-warp and
pause augmentation targets (INDUCTION_PREREG variant (a)) apply during
training so the clock shortcut is not the low-loss solution: uniform and
piecewise warps with warped targets, `PAUSE_INSERT` (+0.4–2.0 s natural
room-tone, never digital zeros — Duplex W179 energy floor) with flat
targets, and zero-splice text-side negatives (`TEXT_SUFFIX_SWAP`,
`TEXT_MISMATCH`, `TEXT_EXTEND`) for the on-track channel.

### 1.5 Two label sources — never conflated

| | Internal-plan supervision | Acoustic-realization supervision |
|---|---|---|
| Question | "How much of the *target text* should have been spoken by frame *t*?" | "What was *actually pronounced* by frame *t*?" |
| Label source (training) | `words[]` spans of the **reference recording** aligned to the target IPA (teacher-forced history = reference latents) | Recognizer alignment of audio (`end_frame_by_phone`, §4.1 oracle form) — available for reference audio and for generated audio |
| Tap expectation | Backbone states with text prefix (`L12/L20/EOS` taps) | `Z` latents (target-blind ceiling) |
| Failure it detects | Cursor/plan drift: head advances while text remains | Realization drift: audio pauses, babbles, or omits while plan claims progress |
| Conflation hazard | Training a plan head on realization labels teaches it to read acoustics (the Z-ceiling shortcut the residual screen's G1 margin exists to block) | Training a realization head on plan labels rewards hallucinated progress (variant-(a) faithful-wrong-plan generations score ~0.50 by construction) |

Design rule: every aux term carries a `label_source ∈ {plan_words,
realization_align}` field in its config and telemetry. The two sources
are trained and evaluated in separate arms/tables and never pooled
(INDUCTION_PREREG's H vs Z vs H+Z source comparison is the template:
H-only success = plan information; Z-only success = realization
information; neither is an independent verifier — that role remains
M3's target-blind DP on Mimi latents).

## 2. Gradient-conflict management

### 2.1 Measurement (reusing `grad_conflict.py` semantics)

`upbn/grad_conflict.py` measures, per parameter group (transformer
layer / flow_net / out_eos / encoder), over repeated batch draws:
`cos_dr` (cosine between mean donor and mean replay gradients),
`cos_dd`/`cos_rr` (same-task batch cosines as the noise reference),
`donor_snr`, and a pre-registered decision rule (`decide()`): **CONFLICT**
iff ≥3 layers have `cos_dr < −0.10` with magnitude above twice the
same-task noise; otherwise NO_CONFLICT and projection is idle. Its
standing lesson: independent mini-batch gradients are nearly orthogonal
in large layers, so a cross-task cosine is read against the same-task
noise floor, never alone.

Adaptation for joint supervision (diagnostic script change + review;
the existing `decide()` rule is reused, not reinvented):

- Tasks: **primary** = `flow + eos_weight·eos` (the `native_loss3`
  terms, anchor/twin terms excluded or held at the control's config)
  vs **aux** = each aux term separately. Same batches, same dropout
  draws, same interpolant draws for both gradients (the
  `contrast_terms3` shared-draw discipline).
- Per-group `cos_fa` (flow-vs-aux mean gradient), `cos_ff`/`cos_aa`
  same-task references, over ≥24 draws, at **init** (parent fork) and
  **mid-training** (a saved checkpoint at ~50% of steps). Report per
  layer band (L0–5, L6–11, L12–17, L18–23), encoder, `out_eos`,
  `flow_net`.
- Also report gradient-norm ratio `‖g_aux‖/‖g_flow‖` per group: the
  cap variable in §2.2.

### 2.2 Mitigation ladder (in order; stop at the first that suffices)

1. **Detach taps (readout-only baseline).** Aux heads train on
   `tap.detach()`; backbone gradients are exactly the control's. This
   is the Stage-0/Stage-1 control arm and the null hypothesis for every
   conflict claim. Cost: zero risk, zero representation effect — it
   *cannot* improve acquisition, only measure learnability.
2. **Low-weight aux with a norm cap.** Attached taps with weight λ set
   so `‖λ·g_aux‖ ≤ 5–10% ‖g_flow‖` on shared parameters (INDUCTION_PREREG
   variant (b) cap), enforced by per-step gradient-norm monitoring
   (telemetry already exists: `grad_report`/`ClipStats` in
   `objective3.py`/`acquire3.py`) and, if needed, loss rescaling.
   The 5–10% band is a starting operating point from the induction
   preregistration, not a measured optimum; the LAN screen must record
   the realized ratio distribution.
3. **PCGrad-style projection — only if measured CONFLICT.** If the §2.1
   rule fires (≥3 groups, `cos_fa < −0.10` beyond 2× same-task noise),
   project the aux gradient off the conflicting primary direction on
   shared parameters only. If NO_CONFLICT, projection would be idle —
   exactly the conclusion `grad_conflict.py`'s rule encodes — and must
   not be shipped as decoration.

### 2.3 Falsifier (aux supervision harms primary acquisition)

Matched-compute control: same parent, recipe, seed(s), panel, steps,
and wall-step budget, differing only in the aux flag/weight (Track S
matched-comparison rule). The aux-harms-primary claim is decided by:
paired Δ on donor acquisition (recall **and** twin false alarm, §3)
and replay retention (ΔPER) with CIs excluding 0 in the harmful
direction, at equal steps. A TF-loss-only regression does not decide
it (free-run is the arbiter, EOS_TAXONOMY §3.0); a single-seed result
does not decide it (§28 seed-fragility precedent).

## 3. Expected effects per outcome

"Supervision as training signal" = aux loss shapes the backbone
(attached taps, §2.2 rungs 2–3). "Head as serving controller" = a head
gates stopping at inference — out of scope here except through the
residual screen (§0). Rows below are about the training-signal claim.

| Outcome | Mechanism claim | Prior evidence for / against | LAN decider |
|---|---|---|---|
| Acquisition (donor contrast realization) | Progress supervision regularizes the shared representation toward content tracking, easing donor phonetic learning | **For:** TF EOS already tracks content (rate/truncation, §66/D4 pattern) — a cursor-like computation exists under TF to be regularized. **Against:** M1 I-a falsified on frozen D3A3000 (terminal AUC 0.29–0.52, all taps); no measured acquisition benefit anywhere yet | Matched 500-step arms: donor recall + twin FA (paired, speaker-disjoint), §5 Stage 1 |
| Contrast realization (identity vs modifiers) | Nucleus-weighted targets are coarse (syllabic), so they should not coarsen phonetic identity — granularity separation (INDUCTION_PREREG) | **For:** timing granularity ≠ phonetic granularity by construction. **Against:** unmeasured; aux gradients could still compete for capacity (§2) | Same matched arms: per-contrast recall/FA vs control; flat-or-better required |
| Omissions (internal deletions) | A realized-progress signal penalizes skipping content mid-utterance | **Against (strong):** internal-omission instrument is near chance today (`internal_del_llr` AUC 0.550/0.582; word-span re-screen also near chance, §13.29) — the effect, if any, is currently **unmeasurable** as a gate. **For:** none measured | INCONCLUSIVE until a calibrated deletion measurer exists; report recognizer deletion patterns descriptively only |
| Prosody (rate/pause naturalness) | Pause-flat targets teach "pause ≠ progress," preserving natural pauses; warp-equivariant targets preserve rate variance | **Risk (for harm):** a progress loss is trivially minimized by isochronous tempo — robotic prosody is the named failure (Neon IND §6.1). **For (benefit):** none measured | Speaking-rate variance + pause distribution vs control on free-run panel; blind listening |
| Completeness / EOS | Coupling progress into the backbone (or EOS) reduces late/cap and any true truncation | **Against premise:** on PT+AR premature-band items, content coverage is already 1.0 (oracle 0/18, 0/30 gaining >5% when silenced) — there is **no truncation headroom**; remaining defects are late/silent-tail, cap, babble. **For:** TF head suppresses when content missing (TRUNC_ONLY) and fires at warp completion — coupling could reduce late/cap | Battery-v2 content leg (coverage + suppression gain), caps8 pooled, silent-tail rate; paired vs control |
| Retention (replay languages) | Aux terms on replay rows could anchor temporal behavior; on donor rows they compete for capacity | **For:** anchor machinery exists and is row-masked (§3.1 EOS_TAXONOMY). **Against:** §28 anchor efficacy is seed-fragile (seed-23 replication failed); AR lesson — a language absent from replay gets no protection from any term | RET panel ΔPER per language (both seeds 11/23), replay census pre-checked (§4.4) |

NeuTTS note (ideas only, not adopted): interleaved `START/END/GAP`
event tokens and pre-committed duration (`DUR`) tokens are the NeuTTS-style
alternative. Both were assessed and **deferred** in the UPB record
(Neon prog/IND): interleaving forces KV-cache self-conditioning and
sequence growth on a pretrained backbone (exposure-bias risk), and
pre-committed `DUR` is open-loop (crams/pads acoustics when generation
drifts). The parallel-head design above keeps sequence geometry and
cache untouched. Revisit only if parallel aux supervision fails *and*
free-running evidence implicates symbolic pacing specifically.

Pocket Duplex transfer (from UPB's audit, scoped): generative-state
progress beats a clock **only under rate variation** (W247 LOTO R² 0.786
vs clock 0.251; W295 0.894 vs 0.838), while the clock beats the state
under uniform rate (W214b) — hence the mandatory warp/pause
deconfounding in §1.4. External zero-shot verifiers fail 1-word
truncation (W237/W238/W241 AUROC 0.52–0.55); monotone hazard heads lose
to single-head baselines at panel scale (W181/W184); pause-boundary
probes add nothing beyond the EOS logit (W190). None of these transfer
as positive evidence for joint training; they transfer as *shortcut
warnings*.

## 4. Data readiness

### 4.1 `words[]` coverage — what the records actually say

- **Local pilot subset (measured):** 9,925 rows (`words_mls23.jsonl`,
  AF/HI pilot), structurally clean; feasibility numbers in §1.4. This is
  **not** an anchor pool.
- **Valid split (measured):** `data_N` valid split, 2,866 rows, 2,866/2,866
  with `words` (56,113 word entries); timings identical across label
  variants (relabelling never moved a boundary).
- **PT gold panel (measured, poor):** `words[]` covers only **3/196 rows**
  of the PT gold panel — PT supervision from `words[]` is effectively
  absent until re-aligned.
- **Anchor pools (measured on DGX, 2026-12-24/25):** "words[] anchor
  join 100% identity (7 langs), de/es/pt offset-0 consistent, en offset
  anomaly recorded" (`PLAN.md` §13.29; `STATE.md`: "words[] anchor join
  100% (7 lingue), anomalia offset EN registrata"). Identity join is
  100%; this is a *join* result, not a boundary-accuracy result.
- **Donor panels:** `panel_kab_gem.jsonl` carries `words: None` on all
  412 rows — Kabyle donor rows have no timings in that panel.
- **Exact per-pool training coverage** (fraction of current
  `replay_pvdeespt`/donor rows with a joined `words[]` mate, by language)
  is **not quoted in the records read**; the DGX-side checklist
  (`timing_artifacts/REPORT.md` §6) is the measurement instrument.

### 4.2 EN offset anomaly — status

`PLAN.md` §13.29 records the anomaly (EN offset inconsistent while
de/es/pt are offset-0). `PLAN.md` §13.30 closes it: "**words[] EN
anomaly closed as QA-script clipping bug (offset v3: en 217/327
valid)**." Disposition: the anomaly was in the QA script's clipping,
not in the joined data; under offset v3, 217/327 EN rows validate.
The specific −2.67 s figure in the tasking was **not located** in the
records read this window (PLAN/STATE/reviews text searched) — treat
"−2.67 s" as unverified here and rely on the offset-v3 disposition
(217/327 valid) quoted above. Before any EN supervision use, the LAN
QA rerun (§4.4) must reproduce the v3 count and explain the remaining
110/327 invalid rows by name.

### 4.3 Confidence filtering and partial supervision

- Aligner confidence is recorded when the aligner reports it, else
  absent — never fabricated (`DATASET_CONTRACT_DESIGN.md` rule 6).
  Historical local rows carry **no aligner field** and no per-word
  confidence; confidence filtering is therefore unavailable for the
  pilot subsets and must not be invented post-hoc.
- Filtering that *is* specified: reject rows whose `words[]`
  onset/offset disagrees with `stit.speech_bounds` by >250 ms;
  ~30-item cross-language spot-check; non-monotonic/overlapping spans
  → `timing_invalid` (retained, excluded from supervision, counted).
- **Do not filter by phoneme-CTC infeasibility** (§1.4): the 6.22%
  (up to 36–39% per subset) infeasible rows are the fastest, most
  reduced speech; filtering truncates the rate tail and distorts
  language balance (Neon IND §4). Nucleus-weighted targets need no
  such filter.
- Partial supervision: rows without joined `words[]` contribute flow/EOS
  loss only (aux term masked off), with the masked fraction reported
  per language. A language with <50% aux-covered rows should be
  declared aux-unprotected for that arm (mirrors the replay-census
  fail-closed rule, EOS_TAXONOMY §3.1 rule 1) rather than silently
  pooled.

### 4.4 What must be verified on LAN before training

1. **Re-join determinism — the "11/12" disposition.** The timing-rejoin
   harness began as a 5-case suite (green). An extended 12-case probe
   found **4 fail-open defect classes (5 wrong behaviours)**: duplicate
   sources disagreeing on `words[]` joined silently (→ `ambiguous`);
   matched source with absent `words[]` joined as empty (→
   `no_timings`); missing duration-map row skipped the duration check
   (→ `timing_invalid:duration_unknown`); both rows missing
   `audio_sha256` joined via the `None` key (→ `no_source`). All are
   fixed in `timing_rejoin.py` and pinned by
   `tests/test_timing_rejoin.py` (`DATASET_CONTRACT_DESIGN.md`,
   "Harness verification"). So "11/12" does not survive decomposition:
   there is no single residual 12th case — the extended surface had
   four defect classes, all closed synthetically. What remains
   unverified is the harness on **real pool manifests** (the P0
   companion coverage measurement), plus EN offset-v3 reproduction
   (§4.2).
2. Per-pool `words[]` coverage by language (join counts per status:
   joined / no_source / ambiguous / mismatch / no_timings /
   timing_invalid), for the exact manifests the arm will run.
3. Word-duration distribution at 80 ms frames per pool (frames-per-word
   histogram; % words <1 frame, <2 frames) to set down-weighting.
4. `words[]` vs `speech_bounds` agreement (>250 ms mismatch rate) and
   the ~30-item spot-check, including PT nasals (Omni-vs-bounds
   agreement on real PT is explicitly NOT-verified in the audit).
5. Replay census receipt for the arm (EOS_TAXONOMY §3.1 rule 1):
   per-language replay rows/seconds; any zero-row parent language is
   declared unprotected before training.

## 5. Minimal LAN experiment

### Stage 0 — frozen-backbone head-only learnability screen (first; CPU-cheap)

Reuse `residual_head_screen.py` **unmodified** as the screen instrument
(it already implements elapsed-matched AUC, clock/VAD/Z baselines,
speaker+text-disjoint split, G1/G2a/G2b gates). This design adds no new
screen code. Preconditions from Neon §Q3 before any authoritative G1
claim: `dur_prior`+prompt-rate baseline, nested arm selection or
max-stat correction, truncation-silence counterfactual,
`--n-bootstrap ≥1000`. Run order per `RESIDUAL_HEAD_NOTES.md` §5:
taps census (PT + AR H-tap presence) → G1 on PT free-run captures →
G2a/G2b transfers when panels exist. Cost anchored in EOS_TAXONOMY
§4.1: **0 GPU-h on existing PT captures; ≤1.0 GPU-h total** if AR
capture/transfer generation is needed. INDUCTION_PREREG's frozen
deconfounded head (variant (a), warp/pause/text-side cells) is the
complementary Stage-0b if the residual screen's naturalistic cells are
positive but clock-collinearity remains a live reading (~0.5–1.5 GPU-h).

Decision: Stage 1 fires **only if** Stage 0 is positive at the
pre-registered gates (G1 pass, or deconfounded-(a) pass with free-run
decoupling shown). A Stage-0 negative closes the readout route for
this backbone and Stage 1 does not fire (the signal to induce is then
unproven to be extractable even with training-side help at the tested
taps — a joint arm would be flying blind).

### Stage 1 — small joint-training arm vs matched FM-only control (only if Stage 0 positive)

- **Arms (matched compute):** control = current recipe unchanged;
  treatment = control + one aux term (progress@EOS-tap, plan-labeled,
  nucleus-weighted) at the §2.2 rung-2 cap (5–10% grad norm), attached.
  One variable differs. Detached-tap arm optional as the readout-only
  baseline if budget allows.
- **Scale:** 500-step screen arms (the §28/SEQDIST screening dose),
  seeds 11 and 23 (both-seeds rule, EOS_TAXONOMY §3.1 rule 5).
  Gradient-conflict measurement (§2.1) at init and step ~250 before
  interpreting any outcome.
- **Readouts (pre-registered):** donor acquisition recall + twin FA;
  RET ΔPER per language; battery-v2 content leg at P1 (coverage,
  suppression gain, caps8, silent tail); speaking-rate variance;
  EOS traces. TF losses reported, never decisive.
- **Cost:** a 500-step screen + P1 battery is anchored at ~3.7–5.9 GPU-h
  per acquisition in battery-v2 accounting (PROTOCOL §8 base ≈3.5–5.5
  with cached P0; +0.2–0.4 for the oracle leg). Two arms × two seeds
  plus shared P0 ⇒ **~8–15 GPU-h** for the screen (±50% until actuals
  are recorded). Variant (b) minimal adaptation was costed at 4–8 GPU-h
  and full Track S continuation (c) at 15–25 GPU-h in INDUCTION_PREREG;
  those remain gated fallbacks, not this proposal.
- **Falsifiers:** treatment ≤ control on acquisition (CI includes 0 or
  harmful) ⇒ aux-harms/idle at tested weight — stop, do not escalate
  weight post-hoc. Treatment improves TF fit only ⇒ closed-loop
  absence (the §66 pattern) — no serving claim. Any retention
  regression ⇒ arm fails regardless of target gain.

## 6. Per-proposal summary

| # | Proposal | Stage | Cost (GPU-h) | Deciding gate |
|---|---|---|---|---|
| P1 | Residual screen on existing captures (unmodified script) | 0 | 0–1.0 | G1/G2a/G2b as pre-registered |
| P2 | Deconfounded frozen head (warp/pause/text-side), if P1 positive-but-collinear | 0b | 0.5–1.5 | INDUCTION_PREREG invariance gates |
| P3 | Gradient-conflict diagnostic (FM vs aux, init + mid) | 0/1 bridge | ~0.2 (diagnostic draws) | `decide()` CONFLICT rule (§2.1) |
| P4 | Joint arm: plan-labeled nucleus-progress aux @EOS tap, capped, vs matched control, 500 steps × 2 seeds | 1 | 8–15 | Acquisition + retention + battery-v2 (§5) |
| P5 | Minimal adaptation / Track S continuation | deferred | 4–8 / 15–25 | Only on P4 positive + owner GO |

## 7. NOT verified

- No result on real FREECAP/AR/TF captures for the residual screen
  (Mac-only synthetic only; `RESIDUAL_HEAD_NOTES.md` §6) — Stage 0 has
  not run.
- L12/L20 tap exposure in the trainer (capture hooks do not exist in
  `native_loss3` today); AR H-tap presence in captures.
- The "−2.67 s" EN figure: not located in records read; disposition
  relied on is PLAN §13.30 (QA clipping bug; offset v3 en 217/327 valid).
- `words[]` boundary accuracy vs an independent reference on anchor
  pools (incl. PT nasals); per-pool coverage counts; word-duration
  distribution at 80 ms frames.
- Whether aux supervision helps or harms acquisition, prosody, or
  retention — no joint arm has run; §3 rows are mechanism claims with
  prior evidence, not results.
- The 5–10% gradient cap operating point (adopted from
  INDUCTION_PREREG, unmeasured); PCGrad necessity (requires the §2.1
  measurement).
- Pocket Duplex repository read directly this window (cited via UPB's
  audit only); NeuTTS internals beyond the assessments already in the
  UPB record.
- Gate thresholds (residual G1/G2, battery-v2 ‡ proposals) remain
  ‡-proposed until owner GO + independent review.


END OF INPUT