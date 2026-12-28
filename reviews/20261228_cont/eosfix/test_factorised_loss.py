"""Run: python3 -m pytest -q reviews/20261228_cont/eosfix/test_factorised_loss.py

Gradient-free (finite-difference) proof on a tiny numpy model that
C=0 frames give exactly zero gradient to A-parameters, plus a
test-local replica of the prototype's leaky BCE(p_end,END) form
showing the same check WOULD catch the leak.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import factorised_loss as fl

EPS = 1e-6


def central_diff(f, x0):
    return (f(x0 + EPS) - f(x0 - EPS)) / (2 * EPS)


class TinyHeads:
    """logit_C = X@wC+bC ; logit_A|C = X@wA+bA (numpy, finite-diff only)."""
    def __init__(self, d=3):
        rng = np.random.default_rng(3)
        self.wC, self.bC = rng.normal(size=d), 0.2
        self.wA, self.bA = rng.normal(size=d), -0.1

    def logits(self, X):
        return X @ self.wC + self.bC, X @ self.wA + self.bA


def dataset(n=12, d=3, all_c0=False):
    rng = np.random.default_rng(7)
    X = rng.normal(size=(n, d))
    C = np.zeros(n) if all_c0 else (np.arange(n) % 3 != 0).astype(float)
    A = (rng.random(n) < 0.5).astype(float)
    return X, C, A


def test_finite_and_monotone():
    for lc, la in [(-100., -100.), (100., 100.), (0., 0.), (-100., 100.)]:
        r = fl.factorised_loss([lc], [la], [1.], [1.])
        assert np.isfinite(r.total) and np.all(np.isfinite(r.log_p_end))
    # C=1,A=1 frame: raising either logit strictly lowers the loss
    losses = [fl.factorised_loss([x], [x], [1.], [1.]).total
              for x in (-2., 0., 2.)]
    assert losses[0] > losses[1] > losses[2]
    lp = [float(fl.factorised_end_logprob([x], [0.])[0]) for x in (-2., 0., 2.)]
    assert lp[0] < lp[1] < lp[2] < 0
    p_end = np.exp(fl.factorised_end_logprob([5., -5.], [5., 5.]))
    assert np.all((p_end >= 0) & (p_end <= 1))


def test_c0_frames_zero_gradient_to_agc_logits_finite_diff():
    X, C, A = dataset()
    m = TinyHeads()
    lc, la = m.logits(X)
    base = lambda v: fl.factorised_loss(lc, v, C, A).total
    grad = np.zeros(len(la))
    for t in range(len(la)):
        def f(delta, t=t):
            v = la.copy(); v[t] += delta; return base(v)
        grad[t] = (f(EPS) - f(-EPS)) / (2 * EPS)
    n_c1 = int(C.sum())
    for t in range(len(la)):
        if C[t] == 0:
            assert grad[t] == pytest.approx(0.0, abs=1e-9)
        else:
            analytic = (float(fl.sigmoid(np.array([la[t]]))[0]) - A[t]) / n_c1
            assert grad[t] == pytest.approx(analytic, abs=1e-5)


def test_c0_frames_zero_gradient_to_a_params_finite_diff():
    X, C, A = dataset(all_c0=True)
    m = TinyHeads()

    def total_with_wA(wA):
        lc, _ = m.logits(X)
        return fl.factorised_loss(lc, X @ wA + m.bA, C, A).total

    r = fl.factorised_loss(*m.logits(X), C, A)
    assert r.n_c1 == 0 and r.loss_a_given_c == 0.0
    for i in range(3):
        g = central_diff(lambda delta, i=i: total_with_wA(
            m.wA + np.eye(3)[i] * delta), 0.0)
        assert g == pytest.approx(0.0, abs=1e-9)
    g_b = central_diff(lambda delta: fl.factorised_loss(
        m.logits(X)[0], X @ m.wA + m.bA + delta, C, A).total, 0.0)
    assert g_b == pytest.approx(0.0, abs=1e-9)


def test_leaky_prototype_form_would_be_caught():
    # Replica of the defective form: factorised terms + BCE(p_end, END).
    _, C, A = dataset()
    lc = np.full(len(C), 0.5)          # pC > 0 on C=0 frames
    la = np.full(len(C), 0.3)
    END = C * A

    def leaky(v):
        p = np.clip(fl.sigmoid(lc) * fl.sigmoid(v), 1e-7, 1 - 1e-7)
        bce_p = -np.mean(END * np.log(p) + (1 - END) * np.log(1 - p))
        return fl.factorised_loss(lc, v, C, A).total + bce_p

    def clean(v):
        return fl.factorised_loss(lc, v, C, A).total

    t0 = int(np.where(C == 0)[0][0])
    g_leaky = central_diff(lambda d: leaky(np.where(np.arange(len(la)) == t0,
                                     la[t0] + d, la)), 0.0)
    g_clean = central_diff(lambda d: clean(np.where(np.arange(len(la)) == t0,
                                     la[t0] + d, la)), 0.0)
    assert abs(g_leaky) > 1e-3   # leak is real and detectable
    assert g_clean == pytest.approx(0.0, abs=1e-9)


def test_joint_aux_control_is_label_matched():
    rng = np.random.default_rng(1)
    le, lc, la = rng.normal(size=9), rng.normal(size=9), rng.normal(size=9)
    C = np.array([1, 1, 0, 1, 0, 0, 1, 0, 1.])
    A = np.array([1, 0, 1, 0, 1, 0, 0, 1, 1.])
    r = fl.joint_aux_loss(le, lc, la, C, A, w_end=1.0, w_c=1.0, w_a=1.0)
    assert r.loss_end == pytest.approx(float(np.mean(
        fl.bce_with_logits(le, C * A))))
    assert r.loss_c_aux == pytest.approx(float(np.mean(
        fl.bce_with_logits(lc, C))))
    # Neon round-3 matched masking: default A-aux averages over C==1
    # frames only (indices 0,1,3,6,8), like factorised_loss.
    mask = C == 1
    assert r.n_a_frames == int(mask.sum())
    assert r.loss_a_aux == pytest.approx(float(np.mean(
        fl.bce_with_logits(la[mask], A[mask]))))
    r_all = fl.joint_aux_loss(le, lc, la, C, A, a_aux_mask="all")
    assert r_all.n_a_frames == len(A)
    assert r_all.loss_a_aux == pytest.approx(float(np.mean(
        fl.bce_with_logits(la, A))))
    assert r.total == pytest.approx(r.loss_end + r.loss_c_aux + r.loss_a_aux)
    # END-only baseline differs from the aux-supervised control path:
    assert fl.joint_end_only_loss(le, C, A) == pytest.approx(r.loss_end)


def test_validation():
    with pytest.raises(ValueError):
        fl.factorised_loss([0.], [0.], [2.], [0.])  # non-binary C
    with pytest.raises(ValueError):
        fl.factorised_loss([0., 0.], [0.], [0., 0.], [0., 0.])  # shape
    with pytest.raises(ValueError):
        fl.factorised_loss([0.], [0.], [0.], [0.], w_c=-1.0)
