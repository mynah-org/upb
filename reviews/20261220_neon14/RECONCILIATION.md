# Neon #14 reconciliation (2026-12-20)

Prompt: `PROMPT.md` (bundle 46,314 bytes, 4 inlined files; sanitized).
Answer: `ANSWER_raw.txt` (22,240 bytes; marker + file count confirmed).
First invocation failed in-sandbox (localhost bind denied,
`ANSWER_stderr.txt`); retry escalated with the same read-only prompt
succeeded (`ANSWER_stderr2.txt` empty). Neon verdicts are scientific
input, not approvals; §59 below is coordinator-preregistered within the
owner's 380 GPU-h diagnostic autonomy, promotion remains halted.

## Preliminary code defects (on corrected_readout.py / probe_delta_cluster.py)

- **Asymmetric winsor percentiles (`ceil(p*n)-1`): CONFIRMED by reading.**
  At n=100 the lower tail clamps 4 items, upper 5. Action: pin symmetric
  Type-7 linear interpolation (idx = p*(n-1)) per Q4(iii), recompute all
  arms; thin margins (step-4 PT winsor CI-up +0.0165, A1 PT +0.0179) are
  re-checked under the pinned convention before any citation.
- **Unpaired PV seed aggregation: CONFIRMED.** Action: fail-closed
  seed-set identity + valid_languages equality asserts, unit E/R means
  over matched seed sets (Q4(iv)).
- **Residual AR gate label / empty-set crash: CONFIRMED** (REVIEW F4/F5
  already recorded). Action: compute the actual §58 AR criterion in code;
  empty common set fails closed with a FAILED record, not a traceback.
- **probe_delta_cluster docstring vs asserts: CONFIRMED** (counts, does
  not assert). Action: assert parity + speaker match, fail closed.
  No impact on recorded A1/A2 numbers (parity true, mismatches 0).

## Q1 q dose-response — ADOPTED with sequencing

Factorial completion B1 (1000-step enriched, ~1.0 GPU-h) first, after
0-GPU-h token/exposure audit; 2000-step natural conditional on stall.
Rejected: intensified enrichment at 500 steps (worst PT/FA risk profile,
agree); stopping now (premature on first positive slope — agree).
Neon licensing thresholds adopted (recall ≥0.40 + AUC ≥0.75 breakthrough;
FA>0.20 with flat AUC = bias drift; recall <0.33 + AUC ≤0.72 stall).

## Q2 PT protection — ADOPTED

B2 = 500-step enriched + PT replay-share boost (inside the 0.75 replay
budget), matched control vs A2. Ranked above LR reduction and two-stage
rebalance (kept as cheap secondary probe, not in §59 envelope). Gate
renegotiation REJECTED (joining Neon). Preregister: identical dual-bulk
vs parent AND frozen ANCHOR_PT (parent file = TRIM25P-S23 PT panel, same
baseline doc), conjunctive no-waiver reporting, DE/ES/PV co-gates,
PT Ins/Del/Sub + EOS-bounds breakdown mandatory.

## Q3 caps/EOS — ADOPTED

Open mechanism problem masked by low-power 3-gen-seed gating (Fisher
indistinguishable 2/6/7 per 180). Stage-1 inference-only (~0.5 GPU-h):
continuous EOS diagnose on parent/A1/A2 + 5 extra PV gen-seeds on A1/A2
(8 gen-seeds each). Recipe-level caps claims require ≥2 train seeds —
recorded as a §60 precondition, not run in §59.

## Q4 gate-form declarations — ADOPTED (prospective; §58 history stands)

(i) FA: point ≤0.15 AND cluster CI-up ≤0.25 (+ AUC ≥0.75). At n=55 the
CI-up ≤0.15 form would silently require FA ≤3/55 — rejected as unstated
strictening. (ii) ʕ retained: paired non-inferiority vs parent
(Δ ≥ −0.03, cluster CI-lo ≥ −0.08) + floor recall ≥0.85, AUC ≥0.90,
FA point ≤0.15/CI-up ≤0.25; §58 literal ≥0.90 fail stays on record.
(iii) Percentile pinned Type-7 linear. (iv) PV strict seed-matched
fail-closed contract with unit E/R means.

## Q5 envelope — ADOPTED

§59 DIAGNOSTIC_ONLY, hard cap 5.0 GPU-h (expected 3.0–4.5): Stage-0 CPU
audits + code fixes (0 GPU-h); Stage-1 caps/EOS inference (~0.5);
Stage-2 B1+B2 (~1.5) with B3 conditional (~1.0–2.0). Promotion HALTED
per §58 stopping rule; §60 promotion-candidate design licensed only if
all Neon Q5 conditions hold jointly. Branching rules adopted verbatim
into the §59 preregistration.

## NOT verified by Neon #14

Neon read only the inlined bundle; it did not access workers, token
files beyond the inlined scripts' claims, or recompute any number.
Its Fisher/power figures are HYPOTHESIS-class arithmetic on recorded
counts. Code patches implementing Q4 are coordinator-new and remain
PROVISIONAL until independently reviewed.
