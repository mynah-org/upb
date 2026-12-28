"""Log-space factorised C x A|C end loss + label-matched joint-aux control.

Pure numpy (torch 2.7.1 is present on the dev Mac but is deliberately
unused: finite-difference checks on a tiny numpy model prove the
gradient property without an autograd graph).

Factorised form (Neon round-2 correction):
    log p_end = log pC + log p(A|C)
              = logsigmoid(logit_C) + logsigmoid(logit_AgivenC)
    loss = w_c * BCE(logit_C, C)                    [all frames]
         + w_a * BCE(logit_AgivenC, A)              [C==1 frames only]
There is NO BCE(p_end, END) term. The prototype's BCE(p_end, END)
leaked gradients into the A|C head on C=0 frames (proportional to
pC); here d loss / d logit_AgivenC[t] is exactly 0 when C[t]==0,
by construction of the masked term and the absence of any end term.
If no C==1 frame exists the conditional term is exactly 0.0.

Joint-aux control (label-matched): a single joint END head trained
with the SAME dense C/A auxiliary labels on auxiliary heads:
    loss = w_end * BCE(logit_end, C&A) + w_c * BCE(logit_C_aux, C)
                                    + w_a * BCE(logit_A_aux, A)
Factorisation vs supervision-density are separable only by comparing
this control against the factorised form at matched w_c/w_a.
Matching note (Neon round-3): the factorised A term averages over
C==1 frames only, so the matched joint control masks its A-aux term
to C==1 frames too (a_aux_mask="c1", the default). a_aux_mask="all"
keeps the older unconditional P(A) aux for explicit comparison.
The extra w_end END term still changes total gradient norm into a
shared trunk relative to the factorised form -- matched w_c/w_a
separates supervision density, not total gradient scale; LAN arms
must state which they match.

LAN/autograd note: if in a torch port the A|C head consumes logit_C
as an input feature it must be stop-gradient (detached), exactly as
in the prototype; in this numpy loss the A-parameters never enter
the C term and the C-parameters never enter the conditional term.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "FactorisedLoss", "JointAuxLoss",
    "sigmoid", "log_sigmoid", "bce_with_logits",
    "factorised_end_logprob", "factorised_loss",
    "joint_aux_loss", "joint_end_only_loss",
]


def sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def log_sigmoid(x):
    """Stable log(sigmoid(x)) = -softplus(-x). Finite for |x|<=~745."""
    x = np.asarray(x, dtype=np.float64)
    return -np.logaddexp(0.0, -x)


def bce_with_logits(logits, targets):
    """Per-element BCE, numerically stable form. Returns array."""
    x = np.asarray(logits, dtype=np.float64)
    z = np.asarray(targets, dtype=np.float64)
    if x.shape != z.shape:
        raise ValueError(f"logits/targets shape mismatch {x.shape} vs {z.shape}")
    return np.maximum(x, 0.0) - x * z + np.log1p(np.exp(-np.abs(x)))


def _check_logits(name, x) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite")
    return a


def _check_labels(name, y, shape) -> np.ndarray:
    a = np.asarray(y, dtype=np.float64)
    if a.shape != shape:
        raise ValueError(f"{name} shape {a.shape} != logits shape {shape}")
    if not np.all(np.isin(a, [0.0, 1.0])):
        raise ValueError(f"{name} must be binary in {{0,1}}")
    return a


def _check_weight(name, w) -> float:
    w = float(w)
    if not np.isfinite(w) or w < 0:
        raise ValueError(f"{name} must be finite and >= 0")
    return w


def factorised_end_logprob(logit_c, logit_agc) -> np.ndarray:
    """log p_end = logsigmoid(logit_C) + logsigmoid(logit_A|C) <= 0."""
    lc = _check_logits("logit_c", logit_c)
    la = _check_logits("logit_agc", logit_agc)
    if lc.shape != la.shape:
        raise ValueError(f"logit shapes differ {lc.shape} vs {la.shape}")
    return log_sigmoid(lc) + log_sigmoid(la)


@dataclass(frozen=True)
class FactorisedLoss:
    total: float
    loss_c: float
    loss_a_given_c: float   # masked mean over C==1; exactly 0.0 if none
    n_frames: int
    n_c1: int
    log_p_end: np.ndarray


def factorised_loss(logit_c, logit_agc, C, A, *, w_c=1.0, w_a=1.0) -> FactorisedLoss:
    """w_c*BCE(C) [all frames] + w_a*BCE(A|C) [C==1 frames only].

    No END term of any kind: nothing in this objective touches the
    A|C logits on C=0 frames.
    """
    w_c = _check_weight("w_c", w_c)
    w_a = _check_weight("w_a", w_a)
    lc = _check_logits("logit_c", logit_c)
    la = _check_logits("logit_agc", logit_agc)
    if lc.shape != la.shape:
        raise ValueError(f"logit shapes differ {lc.shape} vs {la.shape}")
    c = _check_labels("C", C, lc.shape)
    a = _check_labels("A", A, lc.shape)
    loss_c = float(np.mean(bce_with_logits(lc, c)))
    mask = c == 1.0
    n_c1 = int(mask.sum())
    if n_c1 > 0:
        loss_agc = float(np.mean(bce_with_logits(la[mask], a[mask])))
    else:
        loss_agc = 0.0
    return FactorisedLoss(total=w_c * loss_c + w_a * loss_agc,
                          loss_c=loss_c, loss_a_given_c=loss_agc,
                          n_frames=int(lc.size), n_c1=n_c1,
                          log_p_end=factorised_end_logprob(lc, la))


@dataclass(frozen=True)
class JointAuxLoss:
    total: float
    loss_end: float
    loss_c_aux: float
    loss_a_aux: float
    n_frames: int
    n_a_frames: int  # frames the A-aux term averaged over


def joint_aux_loss(logit_end, logit_c_aux, logit_a_aux, C, A, *,
                   w_end=1.0, w_c=1.0, w_a=1.0,
                   a_aux_mask: str = "c1") -> JointAuxLoss:
    """Label-matched joint control: joint END head (END := C&A,
    computed here so the labels cannot drift apart) plus auxiliary
    C and A heads supervised on the same dense labels the factorised
    form receives. Set w_c/w_a equal to the factorised arm's weights
    for a matched comparison. a_aux_mask="c1" (default) averages the
    A-aux term over C==1 frames only, matching factorised_loss;
    "all" averages unconditional P(A) over every frame."""
    w_end = _check_weight("w_end", w_end)
    w_c = _check_weight("w_c", w_c)
    w_a = _check_weight("w_a", w_a)
    le = _check_logits("logit_end", logit_end)
    lc = _check_logits("logit_c_aux", logit_c_aux)
    la = _check_logits("logit_a_aux", logit_a_aux)
    if not (le.shape == lc.shape == la.shape):
        raise ValueError("all logit arrays must share one shape")
    c = _check_labels("C", C, le.shape)
    a = _check_labels("A", A, le.shape)
    end = c * a
    if a_aux_mask not in ("c1", "all"):
        raise ValueError(f"a_aux_mask must be 'c1' or 'all', got {a_aux_mask!r}")
    loss_end = float(np.mean(bce_with_logits(le, end)))
    loss_c = float(np.mean(bce_with_logits(lc, c)))
    if a_aux_mask == "c1":
        mask = c == 1.0
        n_a = int(mask.sum())
        loss_a = float(np.mean(bce_with_logits(la[mask], a[mask]))) if n_a else 0.0
    else:
        n_a = int(le.size)
        loss_a = float(np.mean(bce_with_logits(la, a)))
    return JointAuxLoss(total=w_end * loss_end + w_c * loss_c + w_a * loss_a,
                        loss_end=loss_end, loss_c_aux=loss_c,
                        loss_a_aux=loss_a, n_frames=int(le.size),
                        n_a_frames=n_a)


def joint_end_only_loss(logit_end, C, A, *, w_end=1.0) -> float:
    """The original END-only joint supervision (prototype arm), kept
    only so tests can show what the aux terms add. END := C&A."""
    w_end = _check_weight("w_end", w_end)
    le = _check_logits("logit_end", logit_end)
    c = _check_labels("C", C, le.shape)
    a = _check_labels("A", A, le.shape)
    return w_end * float(np.mean(bce_with_logits(le, c * a)))
