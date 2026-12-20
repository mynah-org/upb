# Neon #18 reconciliation (2026-12-21T00:10Z)

Bundle: `PROMPT_INLINE.md` (marker confirmed, 3 sections, 0 files).
Answer: `ANSWER_raw.txt` (20.9 KB). Both questions answered with a
locked branch rule.

## Adopted (all of it)

- **A1 suffix-anchored transplant = primary sufficiency/mediation
  test** (k=1 primary, k=2 secondary, mid-to-late prefill layers,
  residual-stream patching specified at implementation). Explicitly
  NOT a segment-necessity test: reverse A1 is bypassed by intact
  [d1,d2] in the mod KV cache (Neon D4).
- **A2 segment-final = conditional secondary probe** (mid/late
  layers only, hard base-segment preservation gate).
- **A3 steering deferred** until A1 (or A2) passes pair-level gates;
  then strict LOO with Δ_wrong / zero-shift contrasts.
- **COMPLEX_DIFF (7/35) excluded from primary stratum**
  PRIMARY_PURE_INS2 (28/35); conservative missing-sample bounds on
  the full 35 reported; optional exploratory readout labelled
  non-authoritative.
- **Adapted falsifiers** (from Neon table): prefix off-target
  controls FORBIDDEN (bit-identical no-op under causal masking);
  off-target = distant suffix with same +2 shift; wrong-identity =
  synthetic same-host mod_wrong 2-token insertion; Layer-0 A1
  inverted to a negative zero-signal falsifier; bidirectional
  downgraded to diagnostic readout; local integrity gates added
  (base-segment identity + immediate-suffix intelligibility).
- **Branch rule locked**: A1 passes → A3. A1+A2 both fail → pivot to
  equal-length mod_A<->mod_B patching + AR KV masking of [d1,d2]
  (no A3, no new corpus first).

## Neon H1 polarity check (done here)

Inserted tokens decode as `<0xCC><0x83>` = UTF-8 bytes of U+0303
(combining tilde), always FOLLOWING the base segment token in the
5/5 sampled PTACQ pairs (byte-fallback pieces; order is structural
for combining diacritics). H1 accepted as verified for insertion
pairs; implementation precheck asserts it per pair (fail-closed).

## Not adopted / deferred

- A4 new substitution corpus: deferred (harvest existing pools
  first only if A1-A3 fail). Naive embedding averaging and DAS at
  N~14/panel: rejected per Neon Q4 (overfit/off-manifold).

Status: design protocol updated in TRACKC_V2_DESIGN.md addendum 2.
Implementation still needs: independent review (OpenCode wrapper) +
worker smoke before any GPU entry. No Track C GPU entry queued yet.
