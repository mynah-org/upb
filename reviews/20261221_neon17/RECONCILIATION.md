# Neon #17 reconciliation (2026-12-21T00:20Z)

Bundle: `PROMPT_INLINE.md` (0 source files inlined, 4 sections; marker
confirmed in answer line 1). Answer: `ANSWER_raw.txt`. Both questions
ADOPT-WITH-CHANGES.

## Q1 — Track C v2 site: Route A adopted (Stage 1), B rejected as primary, C conditional

Accepted:
- Route A (prefix token-position span) as Stage 1: matches verified
  capture geometry; same-pair donor/host are length- and
  position-matched by construction outside the differing segment.
- Route B (forced-alignment windows) rejected as a primary causal
  site (aligner circularity on failed utterances + variable-length
  windows recreate the FT3 off-manifold confound); retained only as a
  passive acoustic diagnostic.
- Route C (regenerated captures with per-step logging) deferred to
  conditional Stage 2, triggered only by a prefix-to-AR mediation gap.
- Mandatory pre-check: strict 1-to-1 token alignment per minimal pair
  (equal token length, index invariance outside the span, verified
  vs `tokens_hash`); non-conforming pairs excluded/strata-labelled.
- Six falsifiers adopted verbatim into the v2 design addendum:
  same-identity sham, off-target position control, wrong-identity at
  same site, bidirectional symmetry, layer-0 anchor + depth profile,
  on-manifold audio integrity monitor.
- Route-A rejection criteria adopted: effect only at L<=2 (input
  substitution), sham collapse (entanglement), tokenization
  non-alignment fraction large.

Open (Neon unverified #3, accepted as owed): whether the AR decoder
prefills prompt+text once (no discrete per-step consumed token).
Quick grep did not resolve it; verification against the pocket-tts
fork source on a worker is owed before implementation. This does not
block the design revision.

## Q2 — Section 62 enlarged q panel: adopted with binding pool constraint

CPU checks Neon required before freezing (done 2026-12-21):
- Empirical stats from section 60 artifacts (`r1_tokens.jsonl` vs
  `arfs0_tokens.jsonl`, q|k marked): parent recall p0 = 0.056 (3/54);
  paired SD(d) = 0.505; speaker ICC rho = 0.082 (one-way random
  effects on d, 46 common pairs by (item,position) matching — frozen
  readout pairing is file-order, n_common = 54); DEFF = 1.11 at
  n=54. Low rho, but estimated on few clusters: treat as optimistic.
- Pool ceiling (MEASURED on dgx): heldout written pool =
  193 rows / 34 speakers; rows containing q = 95 / 28 speakers
  (max 15 rows from one speaker). **n>=150 and G>=40 are unreachable
  from this pool.** Current panel already uses 54 items / 24 speakers.
- Parity note (Neon unverified #2): R1 endpoint 0.352 (original run)
  vs R1B retrain @2000 0.333 — same-seed retrain variance, already
  quantified in section 60; not a recipe/checkpoint discrepancy.

Consequence: section 62 amended (SUPERVISED_TRACK §62 addendum):
panel source expands to the full CV17 Arabic test split under the
same written-IPA route as the heldout pool, targeting n>=150,
G>=40, per-speaker cap <=6, seeded-hash-shuffle builder ordering
(documented at build). Adopted from Neon: full-panel AND
disjoint-extension estimands side by side (extension is the unpeeked
confirmatory estimand); Holm-Bonferroni 97.5% CIs across the two
primary comparisons (no fixed-sequence gatekeeper); arm-selection
tie-break prefers simpler D3a unless D3b beats it on its criterion
without regressions; second-seed confirmation if the winner clears
only via the delta leg below recall 0.40; non-degenerate FA bound at
FA=0 (speaker-level exact bound via n_eff); MDE predeclared
(~12-14pp at n=150 → arm-vs-arm CI spanning zero = INCONCLUSIVE,
never equivalence); sizing target n_eff>=110.

Interim fallback if pool expansion slips: heldout-only panel
(<=95 items, G=28, cap 6) is labelled UNDER-POWERED in advance, and
the recall>=0.40 point leg (not CI-lo) is the operative path.

## Verdicts applied

Both ADOPT-WITH-CHANGES accepted in full. Section 62 text amended;
Track C v2 design addendum written. No GPU entries stem from this
consultation. D3a/D3b trains unaffected.
