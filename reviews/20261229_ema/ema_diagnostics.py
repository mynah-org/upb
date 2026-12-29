"""Exact EMA weighting kernels for the UPB trainer (pure stdlib, no torch).

Mirrors ``upbn/train.py``:

* ``ema_decay_at(step, decay) = min(decay, (1 + step) / (10 + step))`` (train.py:176)
* ``EMA.update`` does ``shadow.mul_(d).add_(p, alpha=1 - d)`` per parameter
  (train.py:325-328), called once per optimizer step *after* ``opt.step()``.
* Call-site convention (train.py:618-619, 644-646): the loop does
  ``step += 1`` *before* ``ema.update(step)``. A fresh fork therefore applies
  decays at steps ``1, 2, ..., N`` for its ``N`` training steps — the update
  uses the **post-increment** step. A resumed run with restored step ``S0``
  applies steps ``S0+1, ..., S0+N``. This module defaults to exactly that
  (``first_step_index=1``); pass ``first_step_index=0`` to model a hypothetical
  pre-increment variant instead.
* Shadow initialisation: a fresh ``EMA`` clones the live (parent raw) weights
  (train.py:322). On a fresh fork from a parent checkpoint that carries an EMA
  shadow, train.py:540-541 overwrites the shadow with the *parent shadow*
  (``init="parent_shadow"``) while the step counter stays at 0, so the ramp
  restarts. On a true resume (train.py:530-539) both the step counter and the
  shadow are restored. The kernel numbers are identical for the two inits —
  only *which vector* the parent weight multiplies changes — but the init is
  carried through every receipt so the distinction is never silent.

Recurrence and exact kernel. With decays ``d_1..d_N`` applied in order,

    s_k = d_k * s_{k-1} + (1 - d_k) * p_k,        s_0 = initial shadow.

Unrolling gives ``s_N = W0 * s_0 + sum_j w_j * p_j`` with

    W0  = prod_{k=1..N} d_k
    w_j = (1 - d_j) * prod_{k=j+1..N} d_k          (w_N = 1 - d_N)

The weights telescope to exactly 1. ``w_j`` is also the sensitivity
``||d s_N / d p_j||`` per scalar parameter.

Closed form for the ramp. While every applied step ``s`` is at or below the
crossover step ``s* = (10*C - 1) / (1 - C)`` (8990 for the cap ``C = 0.999``),
the decay is the uncapped ramp ``(s+1)/(s+10)`` and the product telescopes
over 9 factors:

    prod_{s=A..B} (s+1)/(s+10) = [(A+1)...(A+9)] / [(B+2)...(B+10)].

Above ``s*`` each further factor contributes the cap ``C``. See
``parent_contribution_closed_form``.

Age convention: at delivery (after step ``N``) the raw parameter of training
step ``j`` (1-based within the fork) has age ``N - j`` steps (most recent
step: age 0); the initial shadow has age ``N``. ``mean_age`` over all
components uses age ``N`` for the parent term; ``mean_age(...,
include_parent=False)`` conditions on the non-parent mass.
"""
from __future__ import annotations

import math
from typing import Callable, Union

__all__ = [
    "AGE_BUCKETS",
    "decays_for",
    "kernel_weights",
    "parent_contribution",
    "parent_contribution_closed_form",
    "effective_sample_size",
    "mean_age",
    "sensitivity_profile",
    "effective_window",
    "mass_by_age_bucket",
    "summarize",
]

DecayRule = Union[str, Callable[[int], float]]

# (label, min_age, max_age_inclusive or None) for raw-parameter ages.
AGE_BUCKETS = (
    ("0-10", 0, 10),
    ("11-50", 11, 50),
    ("51-100", 51, 100),
    ("101-500", 101, 500),
    (">500", 501, None),
)

_VALID_INITS = ("parent_raw", "parent_shadow")


def _norm_rule(decay_rule: DecayRule) -> str:
    if callable(decay_rule):
        return "callable"
    r = str(decay_rule).strip().lower().replace("-", "_")
    if r in ("upb_ramped", "ramped", "upb", "train_py"):
        return "upb_ramped"
    if r in ("fixed", "fixed_0.999", "constant", "upstream"):
        return "fixed"
    raise ValueError(
        f"unknown decay_rule {decay_rule!r}; expected 'upb_ramped', 'fixed', "
        "or a callable step -> decay")


def _decay_at(step: int, decay_rule: DecayRule, decay_cap: float) -> float:
    if callable(decay_rule):
        d = float(decay_rule(step))
    elif _norm_rule(decay_rule) == "fixed":
        d = float(decay_cap)
    else:  # upb_ramped — train.py ema_decay_at
        d = min(float(decay_cap), (1.0 + step) / (10.0 + step))
    if not (0.0 <= d < 1.0):
        raise ValueError(f"decay at step {step} must be in [0, 1), got {d}")
    return d


def decays_for(n_steps: int, decay_rule: DecayRule = "upb_ramped", *,
               step0: int = 0, decay_cap: float = 0.999,
               first_step_index: int = 1) -> list[int]:
    """Decay applied at each of the ``n_steps`` updates, in application order.

    Update ``i`` (0-based) uses step ``step0 + first_step_index + i``. With the
    train.py post-increment convention (the default) a fresh fork has
    ``step0=0, first_step_index=1`` -> steps 1..N; a resume from step 3000 has
    steps 3001..3000+N.
    """
    if n_steps < 0:
        raise ValueError(f"n_steps must be >= 0, got {n_steps}")
    return [_decay_at(step0 + first_step_index + i, decay_rule, decay_cap)
            for i in range(int(n_steps))]


def kernel_weights(n_steps: int, decay_rule: DecayRule = "upb_ramped",
                   init: str = "parent_raw", *, step0: int = 0,
                   decay_cap: float = 0.999,
                   first_step_index: int = 1) -> dict:
    """Exact EMA kernel for a fork of ``n_steps`` optimizer steps.

    Returns a dict with ``parent`` (weight on the initial shadow), ``steps``
    (weights on each raw parameter, chronological: ``steps[j-1]`` multiplies
    the raw parameters produced by training step ``j``), the applied
    ``decays``, and the scenario labels. ``init`` (``"parent_raw"`` or
    ``"parent_shadow"``) selects which vector the parent weight multiplies;
    the numbers are the same for both inits.
    """
    if init not in _VALID_INITS:
        raise ValueError(f"init must be one of {_VALID_INITS}, got {init!r}")
    decays = decays_for(n_steps, decay_rule, step0=step0, decay_cap=decay_cap,
                        first_step_index=first_step_index)
    weights = [0.0] * len(decays)
    suffix = 1.0  # prod_{k>j} d_k, built right to left
    for j in range(len(decays) - 1, -1, -1):
        weights[j] = (1.0 - decays[j]) * suffix
        suffix *= decays[j]
    return {
        "init": init,
        "decay_rule": _norm_rule(decay_rule),
        "decay_cap": float(decay_cap),
        "step0": int(step0),
        "first_step_index": int(first_step_index),
        "n_steps": int(n_steps),
        "parent": suffix,
        "steps": weights,
        "decays": decays,
    }


def parent_contribution(n_steps: int, decay_rule: DecayRule = "upb_ramped",
                        init: str = "parent_raw", *, step0: int = 0,
                        decay_cap: float = 0.999,
                        first_step_index: int = 1) -> float:
    """Weight ``W0`` on the initial shadow after ``n_steps`` updates."""
    return kernel_weights(n_steps, decay_rule, init, step0=step0,
                          decay_cap=decay_cap,
                          first_step_index=first_step_index)["parent"]


def parent_contribution_closed_form(n_steps: int, decay_cap: float = 0.999,
                                    *, step0: int = 0,
                                    first_step_index: int = 1) -> float:
    """``W0`` for the UPB ramped rule via the 9-factor telescoping product.

    Steps at or below the crossover ``s* = (10C-1)/(1-C)`` contribute ramp
    factors (telescoped exactly with integer arithmetic); steps above ``s*``
    contribute the cap. Agrees with the direct product to float rounding.
    """
    if n_steps < 0:
        raise ValueError(f"n_steps must be >= 0, got {n_steps}")
    if n_steps == 0:
        return 1.0
    a = step0 + first_step_index
    b = step0 + first_step_index + n_steps - 1
    c = float(decay_cap)
    s_star = (10.0 * c - 1.0) / (1.0 - c) if c < 1.0 else math.inf
    ramp_hi = min(b, int(math.floor(s_star)))
    value = 1.0
    if ramp_hi >= a:
        num = math.prod(range(a + 1, a + 10))        # (A+1)...(A+9)
        den = math.prod(range(ramp_hi + 2, ramp_hi + 11))  # (B+2)...(B+10)
        value *= num / den
    if b > ramp_hi:
        value *= c ** (b - max(ramp_hi, a - 1))
    return value


def effective_sample_size(n_steps: int, decay_rule: DecayRule = "upb_ramped",
                          init: str = "parent_raw", *, step0: int = 0,
                          decay_cap: float = 0.999,
                          first_step_index: int = 1) -> float:
    """``1 / sum(w^2)`` over ALL components including the parent term."""
    kw = kernel_weights(n_steps, decay_rule, init, step0=step0,
                        decay_cap=decay_cap, first_step_index=first_step_index)
    ss = kw["parent"] ** 2 + sum(w * w for w in kw["steps"])
    return 1.0 / ss if ss > 0 else 0.0


def _mean_age_from_kernel(kw: dict, include_parent: bool) -> float:
    n = kw["n_steps"]
    total = 0.0
    mass = 0.0
    for j, w in enumerate(kw["steps"], start=1):
        total += w * (n - j)
        mass += w
    if include_parent:
        total += kw["parent"] * n
        mass += kw["parent"]
    return total / mass if mass > 0 else 0.0


def mean_age(n_steps: int, decay_rule: DecayRule = "upb_ramped",
             init: str = "parent_raw", *, step0: int = 0,
             decay_cap: float = 0.999, first_step_index: int = 1,
             include_parent: bool = True) -> float:
    """Mean age (steps) of the delivered average.

    With ``include_parent=True`` the parent/shadow term counts at age
    ``n_steps``. With ``False`` the result conditions on the non-parent mass
    (returns 0.0 when there is no non-parent mass, i.e. ``n_steps == 0``).
    """
    kw = kernel_weights(n_steps, decay_rule, init, step0=step0,
                        decay_cap=decay_cap, first_step_index=first_step_index)
    return _mean_age_from_kernel(kw, include_parent)


def sensitivity_profile(n_steps: int, decay_rule: DecayRule = "upb_ramped",
                        init: str = "parent_raw", *, step0: int = 0,
                        decay_cap: float = 0.999,
                        first_step_index: int = 1) -> list[float]:
    """``||dEMA/d(raw_t)||`` per training step, chronological (step 1 first).

    Entry ``j-1`` is ``w_j = (1 - d_j) * prod_{k>j} d_k`` — the scalar factor
    by which a perturbation of step ``j``'s raw parameters reaches the
    delivered EMA.
    """
    return kernel_weights(n_steps, decay_rule, init, step0=step0,
                          decay_cap=decay_cap,
                          first_step_index=first_step_index)["steps"]


def effective_window(n_steps: int, decay_rule: DecayRule = "upb_ramped",
                     init: str = "parent_raw", *, step0: int = 0,
                     decay_cap: float = 0.999, first_step_index: int = 1,
                     mass: float = 0.90) -> Union[int, None]:
    """Smallest trailing window (most recent K raw steps) holding >= ``mass``.

    Returns ``None`` when the total non-parent mass is below ``mass`` (the
    parent term alone exceeds ``1 - mass``), so no raw-only window suffices.
    """
    kw = kernel_weights(n_steps, decay_rule, init, step0=step0,
                        decay_cap=decay_cap, first_step_index=first_step_index)
    acc = 0.0
    for k, w in enumerate(reversed(kw["steps"]), start=1):
        acc += w
        if acc >= mass:
            return k
    return None


def _buckets_from_kernel(kw: dict) -> dict:
    n = kw["n_steps"]
    out = {"parent": kw["parent"]}
    for label, lo, hi in AGE_BUCKETS:
        out[label] = 0.0
    for j, w in enumerate(kw["steps"], start=1):
        age = n - j
        for label, lo, hi in AGE_BUCKETS:
            if age >= lo and (hi is None or age <= hi):
                out[label] += w
                break
    return out


def mass_by_age_bucket(n_steps: int, decay_rule: DecayRule = "upb_ramped",
                       init: str = "parent_raw", *, step0: int = 0,
                       decay_cap: float = 0.999,
                       first_step_index: int = 1) -> dict:
    """Kernel mass by age bucket: ``parent`` plus raw-age buckets
    ``0-10, 11-50, 51-100, 101-500, >500`` (age in steps at delivery)."""
    kw = kernel_weights(n_steps, decay_rule, init, step0=step0,
                        decay_cap=decay_cap, first_step_index=first_step_index)
    return _buckets_from_kernel(kw)


def _scenario_row(kw: dict) -> dict:
    ss = kw["parent"] ** 2 + sum(w * w for w in kw["steps"])
    return {
        "init": kw["init"],
        "decay_rule": kw["decay_rule"],
        "step0": kw["step0"],
        "parent_contribution": kw["parent"],
        "effective_sample_size": (1.0 / ss if ss > 0 else 0.0),
        "mean_age_all": _mean_age_from_kernel(kw, True),
        "mean_age_nonparent": _mean_age_from_kernel(kw, False),
        "window90_steps": effective_window(kw["n_steps"], kw["decay_rule"],
                                           kw["init"], step0=kw["step0"],
                                           decay_cap=kw["decay_cap"],
                                           first_step_index=kw["first_step_index"]),
        "buckets": _buckets_from_kernel(kw),
    }


def summarize(n_values=(100, 250, 500, 1000, 2000, 4000),
              decay_cap: float = 0.999) -> dict:
    """Receipt dict for the four canonical fork scenarios at each ``N``.

    (a) UPB ramped fresh fork (shadow = parent raw, step reset to 0);
    (b) fixed-decay fresh fork (upstream-style constant cap);
    (c) UPB ramped with parent-shadow restore + step reset (train.py:540
        fresh-fork path) — kernel identical to (a), only the vector the
        parent weight multiplies differs (parent shadow vs parent raw);
    (d) true resume continuation, ramped, step offset 3000 (step counter and
        shadow both restored, train.py:530-539).
    """
    scenarios = {
        "a_upb_ramped_fresh_parent_raw": dict(decay_rule="upb_ramped",
                                              init="parent_raw", step0=0),
        "b_fixed_fresh": dict(decay_rule="fixed", init="parent_raw", step0=0),
        "c_upb_ramped_shadow_restore_step_reset": dict(
            decay_rule="upb_ramped", init="parent_shadow", step0=0),
        "d_upb_ramped_true_resume_step0_3000": dict(
            decay_rule="upb_ramped", init="parent_shadow", step0=3000),
    }
    out = {
        "schema": "upb-ema-kernel-diagnostics/1",
        "convention": {
            "source": "upbn/train.py ema_decay_at (line 176), EMA.update "
                      "(lines 325-328), call site step+=1 before ema.update "
                      "(lines 618-619, 644-646)",
            "first_step_index": 1,
            "note": "post-increment step: fresh fork applies decays at steps "
                    "1..N; resume from S0 applies S0+1..S0+N",
            "decay_cap": float(decay_cap),
            "ramp_crossover_step": (10.0 * decay_cap - 1.0) / (1.0 - decay_cap),
            "age_convention": "raw step j (1-based in fork) has age N-j at "
                              "delivery; initial shadow has age N",
        },
        "scenarios": {},
    }
    for name, kw_args in scenarios.items():
        rows = {}
        for n in n_values:
            kw = kernel_weights(int(n), kw_args["decay_rule"], kw_args["init"],
                                step0=kw_args["step0"], decay_cap=decay_cap)
            rows[str(int(n))] = _scenario_row(kw)
        out["scenarios"][name] = rows
    return out
