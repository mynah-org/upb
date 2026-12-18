# Neon #10 reconciliation (2026-12-18)

Bundle: `PROMPT_NEON10_20261218.md` (108,282 bytes, 5 files, marker
confirmed). Raw: `NEON_RAW10_20261218.txt`. Scope: scalable replay
design (Q1/Q2), D1-on-SEQDIST failure (Q3), caps mechanism (Q4),
evidence/gate flaws (Q5).

## Adopted

- **Q1: zero-code 25% compact screens first.** SEQPROP25-S11 queued
  (647-row proportional pool; it=94 vs design 93 documented deviation).
  Branch: PASS → 10% + coverage-25%; FAIL → coverage-25%. No λ
  variation, no (e)/(f) infrastructure unless both fail.
- **Q2: fixed-size curated pool (M≤3000); dilution is the limit.**
  Cumulative anti-ratchet gates adopted (§53): every step-k readout
  also reports Δ vs frozen anchors, not only vs immediate parent.
- **Q3: D1 hard FAIL is real** (unbalanced long-tail framing / linear
  head limits), multi-regime conflict = speculation, pv29-only =
  statistical mirage. Actions: eos_repair pooling audit (triage
  subagent + #6c confirm review found the pooled-exclusion mechanism
  FACT: FAIL/SKIPPED regimes dropped from pooled_raw — fix pass #2
  queued); do NOT deprecate multi-regime fitting; tail-balanced
  diagnostic in triage bundle. Tool stays Experimental.
- **Q4: two-component caps mechanism** (latent separable EOS-margin
  erosion + eroded-parent lock-in at step 3). Discriminator = 0-GPU-h
  triage bundle (Type-A/B split, eos_margin trajectories, manifest
  trail audit) — running. SEQTRIM (prevention-side) queued in parallel.
- **Q5 corrections accepted:**
  1. 71% attribution corrected to the 2×2: plain DE replay alone
     88.5% of SEQREP→SEQQDEREPLAY gain, PV-only anchors alone 60.2%,
     combined 100% (sub-additive). Recorded in §53; FINDINGS wording
     "~71%" superseded by this reconciliation.
  2. Cumulative gates added (§53).
  3. eos_repair pooled n=26 anomaly: mechanism confirmed by #6c
     confirm review (pooled excludes FAIL/SKIPPED); fix pass #2 item 3.
  4. ç recall on existing SEQREPLAYC/SEQSTEP3 wavs added to triage
     (0 GPU-h); EXP pair s23 queued for FA.
  5. s11 step-3 PV macro failure + DE caps significance noted (already
     in step3s11 REPORT; §51 gates use them).
  6. Caps ≤3 gate NOT weakened; continuous margin metrics paired.

## Not adopted / deferred
- pv29-only D1 fit variant: Neon calls it a statistical mirage; not queued.
- Step-4 dilution stress: deferred until PROP25/coverage screens read out.

Neon verdicts are scientific input, not approval or GO. NOT verified by
Neon: anything outside the five bundled files (incl. SEQSTEP3L2 full
receipts, TRIM §44 source, eos_repair source internals).
