# Helium XHigh EMA challenge — coordinator reconciliation

Date: 2026-12-29. Reviewer output: `helium/HELIUM_ANSWER.txt`
(25,639 bytes, marker confirmed; §4 of the bundle was truncated
in-line and Helium read the remainder from the checkout — provenance
disclosed by the reviewer and accepted). Subagent evidence:
`EMA_HISTORY.md`, `EMA_KERNELS.md` + `ema_diagnostics.py` (51 tests,
coordinator-rerun and numerically spot-checked), `RAW_EMA_EVIDENCE.md`
+ `analysis_c.py` (coordinator-rerun, numbers reproduced exactly).

## Verified facts (coordinator-checked)

- **Kernel.** Ramped fresh fork at 500 steps: parent contribution
  1.669e-18 (direct product + closed form + independent coordinator
  derivation agree), ESS 106.2, mean age ~50 steps, 90% mass in last
  ~115 steps. Fixed 0.999: parent 0.6064. True resume from step 3000:
  parent 0.2504. Shadow-restore+step-reset kernel identical to fresh
  (only the vector multiplied differs). Convention verified in source:
  `step += 1` precedes `ema.update(step)` (`upbn/train.py:619,646`).
- **History.** The `(1+s)/(10+s)` ramp was born with EMA itself in
  `0e369e68` (2026-12-09) and never changed since; no Mixed-era
  predecessor had EMA (delivery was raw by construction). Upstream:
  constant 0.999, clone-of-live init, EMA exported to
  `model.safetensors` (foundation run config UNVERIFIABLE-Mac).
- **Delivery-only.** In `acquire3` the shadow never feeds training
  (loss reads live params; `evaluate()` does not swap in acquire3 —
  train.py's evaluate does swap). EMA affects training only via the
  next fork's `--parent-weights` choice (default `ema` in acquire3;
  `acquire.py` defaulted `raw`, flipped in rev3). C2 progress heads
  live outside EMA (saved raw-only; no EMA arm exists for them).
- **Fork asymmetry.** `acquire3` fresh forks clone shadow from loaded
  live weights and restart the ramp; only `--resume` carries
  step+shadow+optimizer+RNG. `train.py --init-from` instead keeps
  parent-raw live + restores parent-EMA shadow (`:540-541`). The two
  trainers' fork semantics differ — recorded, not yet unified.
- **Paired evidence.** Exactly one clean RAW-vs-EMA pair exists
  (D3A3000@3000, n=188): trail>2s −6.38pp CI excludes 0 but
  seed-11-only; caps CI includes 0. No paired RAW/EMA retention or
  phonetic readout exists anywhere. Seed noise floors are large
  (caps flip 8–12/94 filenames across gen seeds; train-seed direction
  flips documented). The §14.1 phonetic RAW/EMA pairs are transcribed
  counts only (per-row tables worker-local).

## Hypothesis verdicts (Helium, adopted after verification)

- **H-a (EMA explains early-acquisition trough): UNTESTABLE as stated,
  implausible as lag driver.** French RAW≈EMA at the trough points;
  ramp mean-age is 10–25 steps at N=100–250, so it tracks raw closely.
  Falsifier/measurand: read saved RAW checkpoints (French/PV grids)
  before designing any arm.
- **H-b (EMA explains late degradation): IMPLAUSIBLE.** In long single
  runs RAW@4k is *worse* than EMA@4k in every transcribed cell — EMA
  mitigates. Across forks the ramp reset means zero cross-generation
  ghosting; only an indirect parent-init effect remains (unmeasured).
- **H-c (EMA contributes to EOS instability): PLAUSIBLE as secondary
  variance/smoothing modifier; implausible as primary cause** of
  chronic 5–20 s trails (window ~57 steps at 500-step forks can pass
  raw variance through; it cannot manufacture silence basins).
- **H-d (different delivery improves acquisition+retention+EOS
  simultaneously): IMPLAUSIBLE for parent-interpolation policies**
  (const-0.999/carried/BLEND trade retention against dilution —
  retention@500: ramped 1.7e-18, const-0.999 0.606, const-0.99 6.6e-3,
  carried-from-3000 0.250/fork); **untestable** for late-trajectory
  averaging without parent pull-back until tested on a calibrated
  phonetic fork with exact per-step multi-decay shadows.

## Design consequences (LAN_PLAN)

E2-on-L2 is downgraded: L2 (single-seed Arabic continuation, anchors
on, no calibrated cell) cannot measure retention — it would confound
EMA retention with anchor retention and read only STIT trails.
Adopted order: **E0** inventory fused into H3 preflight P1 (incl.
whether saved RAW checkpoint sequences exist per arm) → **E1** RAW
probe fused into H3 Stage 1 (already planned) → **E-hist** gen-only
reads of existing French/PV/N2 RAW checkpoints (0 training GPU-h;
decides H-a/H-b shares) → **E2-lite** opportunistic reconstruction
from L2's planned 100/250/500 saves *only* as a delivery-variance
probe → **E3 (deferred, r12)** one calibrated phonetic fork tracking
exact per-step shadows (ramped/ramp-free decays) in a single run.
No trainer EMA policy changes in this window (per brief).

## NOT verified

Foundation-run EMA config; D3A3000 chain topology; worker entry
overrides of `--ema-decay`; checkpoint payloads/space on workers;
weight-space basin connectivity for reconstructed deliveries;
phonetic dilution fractions (band only, frozen at preregistration).
