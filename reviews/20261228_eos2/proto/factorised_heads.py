"""P1 -- factorised linguistic-completion x acoustic-ending heads (CPU).

P1 (PLAN section 13.41): replace the single EOS logit with the product
of the two factors the TF mechanism already exhibits (evidence map
rows 18-19; EOS_CANDIDATE_MECHANISMS.md candidate D):

    P(END_t) = P(C_t) * P(A_t | C_t = 1)

Targets (per frame, from synthetic ground truth; LAN analogues in
parentheses -- STIT speech_bounds-derived, no words[] needed):

- C_t in {0,1}: linguistic completion -- all target units acoustically
  evidenced by frame t. Internal pause: C=0. Omission (tail silence
  with the final unit never realised): C=0. (LAN: remaining==0 from
  alignment coverage on generated trajectories.)
- A_t in {0,1}: acoustic ending evidence -- silence_age >= TAIL_K.
  Long internal pauses also satisfy this: A alone must never stop.
  (LAN: frames-since-speech-end >= bound.)
- END_t = C_t AND A_t.

Models compared on identical synthetic data (same trunk size/footprint):

1. JointSoftmaxHead (joint): one logit from the trunk;
   p_end = sigmoid(logit_end). Loss: BCEWithLogits(logit_end, END).
2. IndependentHeads: pC = sigmoid(head_C(h)), pA = sigmoid(head_A(h)),
   p_end = pC * pA (independence product).
   Loss: BCE(C) + BCE(A) + BCE(pC*pA, END), each BCE mean-reduced.
3. ConditionalHeads (factorised): pC as above;
   p(A|C) = sigmoid(head_A|C([h, sg(logit_C)])) -- logit_C is
   STOP-GRADIENT into the A|C head so the factorisation stays
   identifiable (A-head cannot drag the C head around).
   p_end = pC * p(A|C).
   Loss: BCE(C) + masked_BCE(A|C, A; mask=C==1) + BCE(p_end, END).
   The masked term is the exact conditional likelihood factor: the
   A|C head is aux-supervised only where C=1 holds. Its only other
   gradient is through BCE(p_end, END), scaled by pC (vanishes as
   pC -> 0, documented in README).

Gradient paths (default, trunk attached):
- Joint: all losses -> logit_end -> trunk -> input projection.
- Independent: BCE(C)+BCE(p_end) -> head_C and trunk;
  BCE(A)+BCE(p_end) -> head_A and trunk.
- Conditional: BCE(C)+BCE(p_end) -> head_C and trunk;
  masked BCE(A|C)+BCE(p_end) -> head_A|C and trunk (NOT head_C:
  sg(logit_C) blocks that path).
- detach_trunk=True (P2 stop-gradient twin switch): trunk input is
  detached, so NO loss reaches trunk params; heads still train.
  This is the twin control, not the default.

At LAN the trunk stands for the upper backbone (scoped layers +
flow co-training + grad-norm cap 5-10% per candidate D); here the
trunk is a learned Linear->tanh projection so gradient routing is
real and testable, and flow-loss/anchor terms do not exist yet.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import synthetic as syn

torch.set_num_threads(2)


@dataclass
class HeadConfig:
    hidden: int = 16
    lr: float = 0.05
    epochs: int = 250
    seed: int = 0
    detach_trunk: bool = False
    w_c: float = 1.0
    w_a: float = 1.0
    w_end: float = 1.0


class _Trunk(nn.Module):
    def __init__(self, in_dim, hidden):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden)
        self.out_dim = hidden

    def forward(self, x):
        return torch.tanh(self.proj(x))


def _param_count(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


class JointModel(nn.Module):
    """Single-logit joint EOS head (the thing P1 replaces)."""
    name = "joint"

    def __init__(self, in_dim=syn.FEAT_DIM, hidden=16, detach_trunk=False):
        super().__init__()
        self.trunk = _Trunk(in_dim, hidden)
        self.head_end = nn.Linear(hidden, 1)
        self.detach_trunk = detach_trunk

    def forward(self, x):
        h = self.trunk(x)
        if self.detach_trunk:
            h = h.detach()
        logit_end = self.head_end(h).squeeze(-1)
        return {"logit_C": None, "logit_A": None, "logit_AgivenC": None,
                "logit_end": logit_end, "p_end": torch.sigmoid(logit_end),
                "pC": None, "pA": None, "pAgivenC": None}

    def param_count(self):
        return _param_count(self)


class IndependentModel(nn.Module):
    """Two independent heads; p_end = pC * pA (independence product)."""
    name = "independent"

    def __init__(self, in_dim=syn.FEAT_DIM, hidden=16, detach_trunk=False):
        super().__init__()
        self.trunk = _Trunk(in_dim, hidden)
        self.head_C = nn.Linear(hidden, 1)
        self.head_A = nn.Linear(hidden, 1)
        self.detach_trunk = detach_trunk

    def forward(self, x):
        h = self.trunk(x)
        if self.detach_trunk:
            h = h.detach()
        logit_C = self.head_C(h).squeeze(-1)
        logit_A = self.head_A(h).squeeze(-1)
        pC, pA = torch.sigmoid(logit_C), torch.sigmoid(logit_A)
        return {"logit_C": logit_C, "logit_A": logit_A, "logit_AgivenC": None,
                "logit_end": None, "p_end": pC * pA,
                "pC": pC, "pA": pA, "pAgivenC": None}

    def param_count(self):
        return _param_count(self)


class ConditionalModel(nn.Module):
    """Factorised: p_end = P(C) * P(A|C), sg(logit_C) into the A|C head."""
    name = "conditional"

    def __init__(self, in_dim=syn.FEAT_DIM, hidden=16, detach_trunk=False):
        super().__init__()
        self.trunk = _Trunk(in_dim, hidden)
        self.head_C = nn.Linear(hidden, 1)
        self.head_AgivenC = nn.Linear(hidden + 1, 1)  # [h, sg(logit_C)]
        self.detach_trunk = detach_trunk

    def forward(self, x):
        h = self.trunk(x)
        if self.detach_trunk:
            h = h.detach()
        logit_C = self.head_C(h).squeeze(-1)
        a_in = torch.cat([h, logit_C.detach().unsqueeze(-1)], dim=-1)
        logit_AgC = self.head_AgivenC(a_in).squeeze(-1)
        pC, pAgC = torch.sigmoid(logit_C), torch.sigmoid(logit_AgC)
        return {"logit_C": logit_C, "logit_A": None, "logit_AgivenC": logit_AgC,
                "logit_end": None, "p_end": pC * pAgC,
                "pC": pC, "pA": None, "pAgivenC": pAgC}

    def param_count(self):
        return _param_count(self)


MODELS = {"joint": JointModel, "independent": IndependentModel,
          "conditional": ConditionalModel}


def losses(model, x, C, A, END, cfg: HeadConfig):
    """Exact loss components (mean-reduced). Returns dict of tensors;
    `total` is the optimisation objective. Missing components for a
    model family are omitted, never zero-filled silently."""
    out = model(x)
    comp = {}
    if model.name == "joint":
        comp["end"] = F.binary_cross_entropy_with_logits(out["logit_end"], END)
        comp["total"] = cfg.w_end * comp["end"]
    elif model.name == "independent":
        comp["C"] = F.binary_cross_entropy_with_logits(out["logit_C"], C)
        comp["A"] = F.binary_cross_entropy_with_logits(out["logit_A"], A)
        comp["end"] = F.binary_cross_entropy(out["p_end"].clamp(1e-7, 1 - 1e-7), END)
        comp["total"] = cfg.w_c * comp["C"] + cfg.w_a * comp["A"] + cfg.w_end * comp["end"]
    elif model.name == "conditional":
        comp["C"] = F.binary_cross_entropy_with_logits(out["logit_C"], C)
        mask = C.bool()
        if mask.any():
            comp["AgivenC"] = F.binary_cross_entropy_with_logits(
                out["logit_AgivenC"][mask], A[mask])
        else:
            # No C=1 frames: conditional term is exactly 0 with a grad
            # path to the A|C head of zero (sum of empty selection).
            comp["AgivenC"] = out["logit_AgivenC"].sum() * 0.0
        comp["end"] = F.binary_cross_entropy(out["p_end"].clamp(1e-7, 1 - 1e-7), END)
        comp["total"] = cfg.w_c * comp["C"] + cfg.w_a * comp["AgivenC"] + cfg.w_end * comp["end"]
    else:
        raise ValueError(f"unknown model {model.name}")
    return comp, out


# ------------------------------------------------------------------- data

@dataclass
class HeadData:
    X: torch.Tensor
    C: torch.Tensor
    A: torch.Tensor
    END: torch.Tensor
    scenario: np.ndarray  # per-frame scenario name (for split/eval)


TRAIN_MIX = ["clean", "clean", "internal_pause", "omission",
             "wrong_suffix", "repetition_loop", "rate_fast", "rate_slow"]


def make_dataset(seed: int, n_utt: int, mix=TRAIN_MIX) -> HeadData:
    """Utterance-disjoint by construction: caller uses distinct seeds
    for train vs test. Random targets/rates via scenario builders."""
    rng = np.random.default_rng(seed)
    Xs, Cs, As, Es, sc = [], [], [], [], []
    for i in range(n_utt):
        name = mix[i % len(mix)]
        target = syn.make_random_target(rng)
        s = syn.SCENARIO_BUILDERS[name](target=target, seed=int(rng.integers(1 << 30)))
        Xs.append(s.feats)
        Cs.append(s.C.astype(np.float32))
        As.append(s.A.astype(np.float32))
        Es.append(s.END.astype(np.float32))
        sc += [name] * len(s.C)
    return HeadData(
        X=torch.tensor(np.concatenate(Xs), dtype=torch.float32),
        C=torch.tensor(np.concatenate(Cs), dtype=torch.float32),
        A=torch.tensor(np.concatenate(As), dtype=torch.float32),
        END=torch.tensor(np.concatenate(Es), dtype=torch.float32),
        scenario=np.array(sc))


def train_model(model: nn.Module, data: HeadData, cfg: HeadConfig) -> list[float]:
    torch.manual_seed(cfg.seed)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    hist = []
    for _ in range(cfg.epochs):
        opt.zero_grad()
        comp, _ = losses(model, data.X, data.C, data.A, data.END, cfg)
        comp["total"].backward()
        opt.step()
        hist.append(float(comp["total"].detach()))
    return hist


def _auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney AUC, no sklearn dependency."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg) + 0.5 * np.sum(p == neg))
    return wins / (len(pos) * len(neg))


@dataclass
class EvalResult:
    auc_end: float
    hard_negative_fire_rate: float  # p_end>0.5 on omission/wrong_suffix/pause frames with A=1,END=0
    pause_fire_rate: float          # p_end>0.5 during internal_pause before completion
    frac_end_detected: float        # utterances (frame groups) -- see run_comparison


def evaluate(model, data: HeadData, tau: float = 0.5) -> EvalResult:
    model.eval()
    with torch.no_grad():
        out = model(data.X)
    p = out["p_end"].cpu().numpy()
    end = data.END.cpu().numpy().astype(int)
    a = data.A.cpu().numpy().astype(bool)
    sc = data.scenario
    hard = np.isin(sc, ["omission", "wrong_suffix", "internal_pause"]) & a & (end == 0)
    pause = (sc == "internal_pause") & (end == 0)
    return EvalResult(
        auc_end=_auc(p, end),
        hard_negative_fire_rate=float(np.mean(p[hard] > tau)) if hard.any() else float("nan"),
        pause_fire_rate=float(np.mean(p[pause] > tau)) if pause.any() else float("nan"),
        frac_end_detected=float("nan"))


COMPOSITIONAL_HOLDOUT_MIX = ["clean", "clean", "rate_fast", "rate_slow"]


def run_comparison(seed: int = 0, epochs: int = 250,
                     n_train: int = 96, n_test: int = 64,
                     train_mix=None) -> dict:
    """Train all three families on identical data; return per-model
    param counts, final losses, and test metrics.

    Two regimes matter (both exercised in tests):
    - default TRAIN_MIX (hard negatives present in training): all
      three saturate (AUC ~1.0, hard-negative fire ~0.05) -- the
      comparison is uninformative there.
    - COMPOSITIONAL_HOLDOUT_MIX (no omission/wrong-suffix/pause in
      training; C x A combinations unseen): factorised models compose
      (hard-negative fire 0.34-0.63) where the joint head fires on
      almost every hard negative (0.93-0.98). LAN P1 must therefore
      hold out combination cells, or it will measure saturation."""
    cfg = HeadConfig(seed=seed, epochs=epochs)
    train = make_dataset(seed=1000 + seed, n_utt=n_train,
                         mix=train_mix or TRAIN_MIX)
    test = make_dataset(seed=2000 + seed, n_utt=n_test)
    results = {}
    for name, cls in MODELS.items():
        torch.manual_seed(seed)
        model = cls(hidden=cfg.hidden)
        hist = train_model(model, train, cfg)
        ev = evaluate(model, test)
        results[name] = {"params": model.param_count(),
                         "final_train_loss": hist[-1],
                         "auc_end": ev.auc_end,
                         "hard_negative_fire_rate": ev.hard_negative_fire_rate,
                         "pause_fire_rate": ev.pause_fire_rate,
                         "model": model}
    return results


def _print_table(title, res):
    print(f"== {title}")
    print(f"{'model':14s} {'params':>7s} {'loss':>8s} {'AUC(END)':>9s} "
          f"{'hardNegFire':>12s} {'pauseFire':>10s}")
    for k, v in res.items():
        print(f"{k:14s} {v['params']:7d} {v['final_train_loss']:8.4f} "
              f"{v['auc_end']:9.3f} {v['hard_negative_fire_rate']:12.3f} "
              f"{v['pause_fire_rate']:10.3f}")


if __name__ == "__main__":
    _print_table("default mix (hard negatives in train): saturation regime",
                 run_comparison())
    _print_table("compositional holdout (hard combos unseen in train)",
                 run_comparison(train_mix=COMPOSITIONAL_HOLDOUT_MIX))
