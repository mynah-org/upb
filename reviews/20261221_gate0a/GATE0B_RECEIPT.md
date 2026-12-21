# Track C Gate-0b receipt — TRIM25P pool rerun (2026-12-21, diagnostic-only)

Design: `DESIGN_GATE0B.md` (= Gate-0a cells/rules, TRIM25P-S23@500 pool).
Raw: `gate0b_readout.json`. Integrity: 13/13 artifact-COMPLETE; 15/15
capture NPZs; every cell applied 15/15 items; cap-frame (240) items
<=1/cell excluded from deltas and counted.

## Machinery (reproduced panel-wide)

- Alpha=0 at L12: paired frozen-leg delta exactly 0.00 (n=19).
- L23 at alpha 0.5/1.0: delta exactly 0.00 (n=19) -- structural null.
- Posterior f5 sentinel (-1e9) recurs on specific tokens incl. alpha=0;
  posterior leg read by median only and is ~0 in all cells (insensitive).

## Phonetic readout (paired delta vs own clean condition)

Clean mod-host frozen gap over 15 pairs: median +3.43, 14/15 positive
(healthy instrument vs Gate-0a's saturated PTACQ baseline).

Frozen leg, creation (median / mean):
- L0: a0.5 +0.15/+0.43, a1.0 +0.19/+1.93 (mean outlier-driven)
- L6: a0.5 +0.03/+0.55, a1.0 -0.43/-0.72
- L12: a0.0 0.00/0.00, a0.5 +0.09/+0.07, a1.0 +1.15/+1.14
- L18: a0.5 +0.06/-0.51, a1.0 +0.10/+0.16
- L23: 0.00/0.00 at both doses
Primary leg at L12: a0.5 median -0.85 -> a1.0 median +1.33.
Abolition L12 a1.0 (diagnostic only): median +0.08 ~ 0, as expected
under the structural KV-bypass of the reverse direction.

## Verdict: localization rule MET at L12 (diagnostic scope)

Pre-registered rule: alpha=1 effect at a mid layer exceeding L0 and L23
controls, monotone in dose. At L12 (frozen leg): 0.00 (a0) < +0.09
(a0.5) < +1.15 (a1.0), vs L0 median +0.19 and L23 0.00. Median effect
~1/3 of the median clean host->mod gap (+3.43). L6/L18 show no
comparable pattern; the L0 mean is outlier-driven (median ~0).

Scope limits: one checkpoint (TRIM25P-S23@500), 15 pairs, saturated
host baseline (continuous deltas only, no binary flips), and the
distant-suffix / wrong-modifier falsifiers are NOT yet run (spec-mode
extensions owed). Status: PROVISIONAL positive for anchored-prefill
A1 mediation at L12; no causal claim published from Gate-0b alone.
Next per Neon #18 branch rule: A1 passes -> A3 design (leave-one-pair-
out with wrong-modifier contrasts) after the two falsifier extensions.

## Falsifier addendum (2026-12-21T22:20Z): distant-suffix + wrong-modifier

Cells (same capture/pool/readout; `gate0b_falsifier_readout.json`,
420 cell items). Frozen-leg paired medians vs clean host:

- A1 L12 a1.0 (positive control, reproduced): +1.15 (mean +1.14, n=22)
- DIST L12 a1.0 (span >=4 symbols downstream): +0.04 (mean -0.30)
- DIST L6 a1.0: +0.12 (mean -0.04, 1 cap item excluded)
- WRONGMOD L12 a1.0 (length-marked wrong donor, same site/span): -0.36
  (mean -0.77)
- WRONGMOD L12 a0.5: -0.46 (mean +0.05)

Both falsifiers pass: the L12 effect is span-localized (off-target
span null) and donor-identity-specific (wrong-modifier donor null),
under the same application/integrity records (15/15 applied per cell,
wrong_modifier recorded). Verdict upgrade: diagnostic positive at L12
on TRIM25P-S23@500 (15 pairs, continuous probe deltas, saturated host
baseline -- no binary endpoint). Still PROVISIONAL as a mechanism
claim: single checkpoint/pool; independent replication owed. Next per
Neon #18 branch rule: A3 design (leave-one-pair-out composition with
wrong-modifier contrasts), not run tonight.
