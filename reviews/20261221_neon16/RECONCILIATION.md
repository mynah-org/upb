# Neon #16 reconciliation (2026-12-21)

Bundle 37,199 bytes, 9 FILE sections + prompt; escalated read-only
invocation succeeded first try (`ANSWER_stderr.txt` empty), marker +
section count confirmed. Answer: `ANSWER_raw.txt`.

## Bundle-level catches (all CONFIRMED in our text, fixed)

1. DOSE design save-every omitted 2500 while requesting 2500 probes
   → fixed (D3a builder list includes 2500; design doc amended).
2. Speaker target ≥56 impossible (55 total) → ≤55, eval-disjoint
   required (D3b builder receipt must assert zero eval overlap).
3. Neon correctly noted LR schedule unknown from bundle: measured
   B3b config = warmup 100 + CONSTANT LR (`lr_min_ratio=1.0`,
   backbone 1e-5 / encoder 2e-4, ema 0.999). D3a therefore keeps the
   exact recipe form (Neon assumed cosine decay; measured form has
   none — D3a@2000 intermediate IS LR-matched to B3b@2000, stronger
   than Neon's caveat assumed).

## Q1 dose — ADOPTED (matched pair)

Cosine-to-3000-from-scratch replaced by exact-recipe 3000 (constant
LR per measured config), seed 23, matched pair: D3a dose-only
(QUEUED on dgx 2026-12-20T23:34Z, 29 entries incl. R1 EOS dumps +
D3a EOS dumps at 1000/2000/3000) and D3b context-expanded (manifest
builder owed; queues on dgx2 when ready). Warm-restart rejected
(agreed). Falsifiers adopted (plateau ≤+.02 recall & AUC ≤.87;
inverted-U; FA-tracking; collateral PT/EOS regression).

## Q2 EOS — ADOPTED sequence

§61.3 closure confirmed. CPU duration audit DONE same night
(`reviews/20261220_eos_cpu/DURATION_AUDIT.md`): AR donor median
3.71s vs PT replay 14.05s at similar phone rate — duration-prior
shift hypothesis strengthened (HYPOTHESIS). R1@2000 EOS dumps
QUEUED (dgx, first entries). Rollout-state head refit sequenced
after 2-seed EOS + audit (not yet triggered). D3a EOS trajectory
1000/2000/3000 queued per Neon Q2c.

## Q3 Track C — ADOPTED

FT3 read first (this session): mismatched Δ uniformly −12…−39 both
directions vs mixed matched Δ — off-manifold collapse pattern,
specificity neither confirmed nor falsified (FT3_RECEIPT probe
section). v2 successor confirmed with Neon risks adopted into
design (rollout-derived alignment, prefix-divergence preflight,
halo sensitivity h∈{0,1,2}, intelligibility readout so garbled
abolition cannot pass, patched-audio readout alignment).

## Q4 promotion — ADOPTED

Power math accepted: n=54 two-seed clearance needs recall ~.43-.44;
enlarged q panel (n≥150) is a preregistered gate-form change to be
built BEFORE any §62 evaluation (thresholds unchanged, legacy
panel retained). PT EOS power (n=23) and acoustic q-vs-k check
adopted as §62 gate strengthenings. Promotion remains HALTED.

## Q5 replay — ADOPTED

Context expansion endorsed (matched seconds, ≤55 speakers,
eval-disjoint, provenance receipt); consolidation@1000 and
per-contrast targeting rejected (agreed, evidence-based). D3a-vs-D3b
matched-step comparisons are the discriminator; grad_probe3 at
B3b@2000 (~0.2 GPU-h) queued as later diagnostic if D3a/D3b diverge.

## NOT verified by Neon #16

Bundle-only; no recomputation. FT3 probe deltas were PENDING in
bundle (patch-level only) — FT3 readout landed same night and is
reconciled in FT3_RECEIPT.md by the coordinator. LR-form correction
above is coordinator-measured (B3b config + train.py lr_factor),
superseding Neon's cosine assumption.
