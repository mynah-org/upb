# EMA weighting kernels — exact derivation and diagnostics

Module: `reviews/20261229_ema/ema_diagnostics.py` (pure stdlib).
Tests: `tests/test_ema_diagnostics.py` (`python3 -m pytest -q tests/test_ema_diagnostics.py`).
This note derives the kernel delivered by the UPB trainer's EMA, tabulates it
for the four canonical fork scenarios, and states what "EMA delivery" actually
averages at the 100–2000-step continuation scales UPB uses.

## 1. Convention verified against `upbn/train.py`

- Decay rule (train.py:176): `ema_decay_at(step, decay) = min(decay, (1+step)/(10+step))`.
- Update (train.py:325–328): `shadow.mul_(d).add_(p, alpha=1-d)`, once per optimizer step.
- Call site (train.py:618–619, 644–646): the loop body does `step += 1` **before**
  `ema.update(step)`. The update therefore uses the **post-increment** step:
  a fresh fork applies decays at steps `1..N`; a run resumed with restored
  step `S0` applies `S0+1 .. S0+N`. The module encodes this as
  `first_step_index=1` (a parameter, so the alternative pre-increment
  convention can be costed — see the mutation test).
- Shadow initialisation:
  - fresh `EMA(...)` clones the live weights, i.e. the parent **raw** weights
    (train.py:322);
  - fresh fork from a parent checkpoint carrying an EMA shadow: train.py:540–541
    overwrites the shadow with the **parent shadow**, step stays 0 (ramp restarts);
  - true resume: train.py:530–539 restores step counter **and** shadow.
  The kernel numbers are identical for `parent_raw` vs `parent_shadow` inits;
  only the vector the parent weight multiplies changes. Both inits are carried
  through every receipt so the distinction is never silent.

## 2. Derivation

With decays `d_1..d_N` applied in order to raw iterates `p_1..p_N` and initial
shadow `s_0`, the recurrence `s_k = d_k s_{k-1} + (1-d_k) p_k` unrolls to

```
s_N = W0 * s_0 + sum_j w_j p_j,
W0  = prod_{k=1..N} d_k,
w_j = (1 - d_j) * prod_{k=j+1..N} d_k        (w_N = 1 - d_N).
```

The weights telescope to exactly 1. `w_j` is also the sensitivity
`||d s_N / d p_j||` per scalar parameter. Age of `p_j` at delivery is `N-j`
steps (most recent = 0); the initial shadow has age `N`.

**Closed form (ramp regime).** The cap `C = 0.999` binds only once
`(1+s)/(10+s) >= C`, i.e. at step `s* = (10C-1)/(1-C) = 8990`. Below `s*` the
decay is the pure ramp and the parent product telescopes over exactly 9
factors:

```
prod_{s=A..B} (s+1)/(s+10) = [(A+1)...(A+9)] / [(B+2)...(B+10)]   (~ N^-9),
```

with a factor `C` per step above `s*`. Consequences while in the ramp regime:

- parent weight decays **polynomially** (`~ N^-9`), not exponentially;
- mean age is `N/10 + 0.1` steps (measured identity, pinned by tests at
  `N = 100..4000`; asymptotically age/`N` has density `9(1-x)^8`, mean `1/10`);
- `ESS/N -> 17/81 ≈ 0.210` and the 90%-mass trailing window is `≈ 0.226 N`
  (`1 - 0.1^(1/9)`), both confirmed numerically below.

For the fixed upstream-style rule `d_k = 0.999`, `W0 = 0.999^N` exactly and
ESS saturates near `(1+C)/(1-C) ≈ 1999` for large `N` (1198.7 at N=4000 and
still rising, since the parent term still holds 1.8% there).

## 3. Scenario table

(a) UPB ramped fresh fork, shadow = parent raw. (b) Fixed 0.999 fresh fork.
(c) UPB ramped, parent-shadow restore + step reset (train.py:540 path) —
kernel identical to (a); the parent weight multiplies the parent *shadow*
instead of the parent raw weights. (d) True resume, ramped, step offset 3000.

| N | (a/c) parent W0 | ESS | mean age (all) | mean age (non-parent) | win90 |
|---|---|---|---|---|---|
| 100 | 2.154e-12 | 22.2 | 10.1 | 10.1 | 24 |
| 250 | 7.688e-16 | 53.7 | 25.1 | 25.1 | 58 |
| 500 | 1.669e-18 | 106.2 | 50.1 | 50.1 | 115 |
| 1000 | 3.439e-21 | 211.1 | 100.1 | 100.1 | 228 |
| 2000 | 6.899e-24 | 421.0 | 200.1 | 200.1 | 453 |
| 4000 | 1.366e-26 | 840.8 | 400.1 | 400.1 | 905 |

| N | (b) parent W0 = 0.999^N | ESS | mean age (all) | mean age (non-parent) | win90 |
|---|---|---|---|---|---|
| 100 | 0.904792 | 1.22 | 95.1 | 48.7 | — (parent > 10%) |
| 250 | 0.778703 | 1.65 | 221.1 | 119.3 | — |
| 500 | 0.606379 | 2.72 | 393.2 | 228.7 | — |
| 1000 | 0.367695 | 7.37 | 631.7 | 417.5 | — |
| 2000 | 0.135200 | 53.28 | 863.9 | 686.3 | — |
| 4000 | 0.018279 | 1198.7 | 980.7 | 924.5 | 2302 |

| N | (d) parent W0 (step0=3000) | ESS | mean age (all) | mean age (non-parent) | win90 |
|---|---|---|---|---|---|
| 100 | 0.744882 | 1.80 | 86.6 | 47.3 | — |
| 250 | 0.487238 | 4.19 | 178.9 | 111.3 | — |
| 500 | 0.250376 | 15.64 | 275.0 | 199.8 | — |
| 1000 | 0.075423 | 145.6 | 377.5 | 326.7 | 905 |
| 2000 | 0.010150 | 948.2 | 497.1 | 481.6 | 1131 |
| 4000 | 0.000493 | 1469.9 | 700.0 | 698.3 | 1582 |

## 4. Kernel mass by age bucket at N = 500 (text plot, 60 chars = 1.0 mass)

```
(a/c) UPB ramped fresh fork, shadow restored or raw — identical kernel
  parent    0.000000 |
  age 0-10  0.179479 | ###########
  age 11-50 0.436163 | ##########################
  age 51-100 0.249551 | ###############
  age 101-500 0.134807 | ########
  age >500  0.000000 |

(b) Fixed decay 0.999 fresh fork
  parent    0.606379 | ####################################
  age 0-10  0.010945 | #
  age 11-50 0.038800 | ##
  age 51-100 0.046367 | ###
  age 101-500 0.297508 | ##################
  age >500  0.000000 |

(d) UPB ramped true resume, step offset 3000
  parent    0.250376 | ###############
  age 0-10  0.027886 | ##
  age 11-50 0.095668 | ######
  age 51-100 0.107764 | ######
  age 101-500 0.518306 | ###############################
  age >500  0.000000 |
```

Sensitivity of the last raw step (`w_N = 1 - d_N`) at N=500: ramped fresh
0.01765, fixed 0.001, resumed-from-3000 0.00256. The earliest raw steps of a
ramped fresh fork carry almost no weight (`w_1 ≈ 7.5e-18` at N=500): the
small early decays `(1-d_j)` are multiplied by the product of all later
decays, which the telescoping product crushes.

## 5. Audit claim check (PREPROCESS_AUDIT P9)

Claim: ramped fresh-fork parent contribution at N=500 is ≈ 1.7e-18.
Re-derived here two independent ways (direct product; 9-factor closed form
`[(2..10)] / [(502..510)]`): **1.6690112698344028e-18**. **Agreed.**
For contrast the fixed-0.999 parent at N=500 is `0.999^500 = 0.606379` — a
factor ~3.6e17 larger. Using the wrong rule where the ramp is claimed is
exactly the mutation the test suite guards (`test_mutation_constant_decay_where_ramped_claimed_differs_materially`).

## 6. Interpretation — what "EMA delivery" averages at 500-step scale

For a fresh UPB fork at the standard acquisition length (~500 steps), the
delivered EMA is **not parent-anchored at all**. The parent (raw or restored
shadow — scenario (c) changes nothing numerically) contributes 1.7e-18: the
delivered average is a property of this fork's own trajectory alone, with

- 61.6% of mass on the most recent 50 steps, 86.5% within the last 100 steps;
- mean parameter age 50.1 steps, effective sample size ≈ 106 steps;
- the final raw iterate entering with weight 0.0176 (17.6× its fixed-decay weight).

So at 500-step scale "EMA delivery" ≈ a trailing ~100-step average of the
fork's own iterates, dominated by the last ~50. Two consequences worth
stating plainly:

1. **Warmup/transient iterates are erased, not averaged in.** The first steps
   of the fork (including any LR warmup behaviour) have essentially zero
   weight in the delivered EMA. If a fork's early phase matters, it matters
   only through its effect on later raw iterates.
2. **Fresh fork ≠ resume, qualitatively.** A true resume from step 3000 keeps
   25% of the restored shadow after 500 further steps (mean age 275), because
   the ramp there is already 0.997. A fresh fork *from the same checkpoint*
   (scenario (c), the train.py:540 shadow-restore path with step reset) keeps
   2.2e-12 of that same shadow after just 100 steps. Any pipeline that forks
   with `--init-from` semantics but expects resume-like EMA continuity is
   misreading the kernel by ~17 orders of magnitude at N=500.

Conversely, upstream fixed-decay intuition ("EMA at 500 steps is still 60%
parent, ESS ≈ 3") does not transfer to UPB's ramped rule at any fork length
tested (already by N=100 the ramped parent is 2e-12 while fixed is 0.905).

## 7. Module API (`ema_diagnostics.py`)

- `kernel_weights(n_steps, decay_rule="upb_ramped"|"fixed"|callable, init="parent_raw"|"parent_shadow", *, step0=0, decay_cap=0.999, first_step_index=1)` → dict with `parent`, chronological `steps`, applied `decays`, labels.
- `parent_contribution(...)`, `parent_contribution_closed_form(n, decay_cap=0.999, *, step0, first_step_index)` (9-factor telescope + cap tail; agrees with the direct product past the 8990 crossover, tested at N=9500).
- `effective_sample_size(...)` — `1/sum(w^2)` over **all** components incl. parent.
- `mean_age(..., include_parent=True)` — parent counts at age `N`; `False` conditions on non-parent mass.
- `sensitivity_profile(...)` — chronological `w_j = ||dEMA/d(raw_j)||`.
- `effective_window(..., mass=0.90)` — smallest trailing raw window holding `mass`; `None` when parent mass alone exceeds `1-mass`.
- `mass_by_age_bucket(...)` — `parent, 0-10, 11-50, 51-100, 101-500, >500`.
- `summarize()` — JSON-serialisable receipt (`upb-ema-kernel-diagnostics/1`) with scenarios (a)–(d) at N ∈ {100, 250, 500, 1000, 2000, 4000}.

## 8. Verification

`python3 -m pytest -q tests/test_ema_diagnostics.py` → **51 passed**,
including: weights sum to 1 (tight tol, incl. N=0/1 boundaries); booked
values 1.669e-18 (ramped, N=500) and 0.606379 (fixed, N=500) reproduced with
`abs=0.0` tolerances so they are not vacuous; closed form vs direct product
to N=9500 and step offsets 3000/8990/12000; monotonicity of parent/ESS/age;
resume direction (`fresh << resumed << fixed` parent at N=500); mutations —
constant-decay-where-ramped-claimed (factor >1e17), pre-increment index
(~10× shift), steps-only ESS (drops the parent term, >100× error at fixed
N=500). NOT verified: GPU/torch execution of `EMA.update` itself (the kernel
is derived from the recurrence algebraically; no checkpoint was loaded), and
any claim about which tensor the inference export delivers — the shadow
saved at train.py:576 is the object this kernel describes.
