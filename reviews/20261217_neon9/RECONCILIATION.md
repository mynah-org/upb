# Neon #9 reconciliation (2026-12-17 night session)

Bundle: `PROMPT_NEON9_20261217.md` (94,061 bytes, 4 files, marker confirmed
in answer line 1). Raw: `NEON_RAW9_20261217.txt`. Scope: SEQDIST s11/s23
readouts + selective-distillation DESIGN + SUPERVISED_TRACK §§37–45.

## Verdicts and dispositions

- **Q1 dose-response — PARTIALLY SOUND; λ=1 operating point accepted,
  mechanistic "hard floor" rejected as overstated.** Coordinator agrees:
  DESIGN §1 branches were already operational (stall → no λ=4); the
  n=100 power floor (Neon Q5.2) is now recorded as the reason.
- **Q2 ranking — SOUND with Rule-0 omission added.** Accepted ranking:
  null-branch > final-z > per-language reweighted anchoring (b) >
  two-phase (e) > hidden-state (d2) > ARCH-03. NEW Rule-0 in-pool DE
  replay-support diagnostic (~0.3 GPU-h, zero code) becomes the default
  next screen if NULL and Z both stall; if both show partial gain,
  zero-code `NULL+Z` combined or `null_prob=1.0` precedes any code change.
- **Q3 third acquisition — HOLD now accepted; conditional diagnostic probe
  accepted for the plateau branch only.** No DE→ES→PT queued tonight.
  A quarantined non-promotable probe is pre-registered as an option in
  §46 (drafted from this review) and fires only on the plateau branch
  after Rule-0.
- **Q4 PV caps — two-tier role ACCEPTED and adopted:** screens keep
  caps-as-veto-on-escalation; any promotable cumulative parent must itself
  satisfy PV caps ≤3 valid-only (training-time prevention only; D1/EOSPIPE
  derived checkpoints are never training parents, §43). This tightens the
  §45 third-acquisition condition accordingly.
- **Q5 evidence flaws — all three material items accepted:**
  1. DEACQ parent itself fails ç|x FA (5/70); §37 ç gate will not be
     branched on one-token flips; exporter/calibration independent review
     owed before any promotion relies on ç|x.
  2. n=100 CI half-width ±0.009 ⇒ reliable §37 pass needs true Δ ≤ +0.008;
     single-seed −0.005 gains are under-powered (recorded, gates unchanged).
  3. No s23 matched control: the s23 replication covers vs-parent residual
     only; distillation gain at s23 remains UNVERIFIED.
  4. cfg=2 VERIFIED by coordinator 2026-12-17: recognition
     `effective_config.cfg = [2.0]`, condition `upb_true_cfg2|de` (dgx,
     SEQDIST-S11DE-EMA preserve). Closed.
  5. gen_fr500e expect-path template bug: fixed in SEQDISTZ-R1 entries
     (gen_de500/gen_es500); pre-existing queue entries keep the manual
     `preserve_score.sh` recovery path (documented, unchanged).

## Branch rules adopted for NULL/Z readouts (from Neon Q2/Q3)

- Either passes §37 outright → s23 confirmation of that arm (after fixing
  template expect paths; s23 matched-control gap noted).
- Partial independent gains, ES headroom → zero-code NULL+Z combined.
- DE gain but ES rigidity → two-phase (e) design fires.
- Both stall → Rule-0 in-pool diagnostic (~0.3 GPU-h) decides broadened
  DE replay manifest (zero code) vs per-language anchor screen (code).
- Plateau at ~+0.014 after Rule-0 → optional quarantined DE→ES→PT
  diagnostic compounding probe (never promoted; caps primary readout).

Neon verdicts are scientific input, not approval or GO. NOT verified by
Neon: any number outside the four bundled files; worker-side artifacts.
