# Track C v2 design — shared-prefix + span-only patching (2026-12-20)

Status: DESIGN (no implementation yet). Follows Neon #15 Q1 rank-1
recommendation and the falsifier-1 lesson: whole-trajectory
mismatched patching confounds donor identity with utterance
content/length (off-manifold collapse, frames-cap breaches).
Preregistration + implementation + independent review precede any
GPU entry. Diagnostic-only.

## Mechanism question (unchanged)

Is the nasal feature causally specific — does transplanting ONLY the
nasal-span activations (same utterance, same prefix trajectory)
move realization bidirectionally, while transplanting a matched
non-nasal span (off-window control) or an α=0 blend does not?

## Intervention definition

- Pair: host `__base` / mod `__replace_nasal` rows of one item
  (same speaker, same audio, IPA differs only at the nasalized
  segment — panel construction already guarantees minimal pair).
- Shared prefix: frames [0, onset) unpatched, where onset = first
  AR step whose token differs between host/mod tokenizations
  (segment-level diff of the two IPAs via the pair builder's
  marked-token positions; the probe readout's target_js are the
  same positions in token space).
- Span: frames [onset − halo, end_of_nasal_span + halo] patched,
  halo = 1 frame (Neon #15), span end from the mod token's
  segment boundary mapped to AR steps through the capture's
  per-step token alignment (captures store per-AR-step rows; the
  token→step map comes from token lengths in the featurized pack,
  recorded at capture time — verify at implementation).
- Suffix: frames after span end unpatched (generation continues
  freely; EOS behaviour downstream is an outcome, not clamped).
- Donor: the SAME pair's mod (creation) / host (abolition)
  capture — donor identity is then exact by construction; the
  falsifiers below vary span/donor mismatch explicitly.

## Built-in falsifiers (same entries family, pre-registered)

1. Off-window control: patch an equal-length oral span elsewhere
   in the same utterance with the same donor condition.
2. Mismatched-span donor: patch the nasal span with donor frames
   from a DIFFERENT pair's same-condition capture (span-aligned
   by relative position, length-clamped to span; donor exhaustion
   = recorded refusal).
3. α=0 identity: must reproduce clean generation bit-exactly
   (frames + wav hash vs clean host/mod runs).
4. Length-stratified readout: report aligned (host/mod live-step
   counts equal) vs unaligned separately; the span design admits
   unaligned pairs that §57 excluded — selection-bias stratum
   pre-registered, not post-hoc.

## Readout

Same frozen legs as §57 (probe_frozen/primary continuous deltas
vs own clean + posterior f5), integrity = patch_run
frames/applied steps + exporter status. Oral-context panel
expansion (285/288 tokens nasal-context today) is a corpus task
tracked separately; v2 runs on the existing aligned pool first
plus newly admitted unaligned pairs under stratum 4.

## Implementation surface (when approved)

`activation_patching.py` extension: spec `span` mode computing
frame windows from pair token diffs at preflight (fail-closed:
no unique diff segment → refuse item, recorded). Reuses
`donor_pairing` provenance. New pure tests: window computation
on synthetic tokenizations, halo clamp at boundaries, α=0
identity shape, falsifier tagging in records. Independent review
(OPenCode wrapper) + worker smoke gating as §61.1.

NOT verified: token→AR-step map availability in existing
captures (implementation must confirm; if absent, captures must
be regenerated with alignment metadata — costed then).

## Addendum 2026-12-21 (Neon #17 + ALIGNMENT_VERIFICATION.md)

Alignment verified ABSENT in existing captures (segments = int
count; activations are per-position forward-pass rows, not AR
steps). Neon #17 verdict ADOPT-WITH-CHANGES:

- **Route A adopted as Stage 1:** prefix token-position span
  (exact minimal-pair positions; same-pair donor/host matched in
  length and index outside the span). Mandatory pre-check:
  strict 1-to-1 token alignment per pair (equal length, index
  invariance outside span vs `tokens_hash`); failures
  excluded/strata-labelled.
- **Route B rejected as primary site** (aligner circularity +
  variable-length windows); forced alignment only as passive
  acoustic diagnostic.
- **Route C conditional Stage 2** (regenerated captures) only on a
  prefix-to-AR mediation gap. Owed before implementation: verify
  against model source whether decoding prefills prompt+text once
  (no discrete per-step consumed token).
- **Six falsifiers (mandatory per run):** same-identity sham;
  off-target position control (adjacent + distant); wrong-identity
  donor at same site; bidirectional symmetry; layer-0 anchor +
  depth profile; on-manifold audio integrity monitor (ASR/EOS/
  duration on patched audio).
- **Route-A rejection criteria:** effect only at L<=2 (input
  substitution, not learned mediation); sham collapse
  (entanglement → subspace methods needed); large tokenization
  non-alignment fraction.

## Addendum 2 (2026-12-21, Neon #18 + prefill/precheck receipts)

Prefill verified (`ARCHITECTURE_PREFILL_VERIFICATION.md`): one
prefill into KV cache, AR steps attend to cache. Token precheck
(`PRECHECK_ROUTE_A.md`): 28/35 pairs are pure 2-token insertions
(combining-diacritic byte pieces after the base segment; polarity
H1 verified), 7/35 COMPLEX_DIFF, 0/35 equal-length substitutions.
Strict route A therefore does not exist on current panels; the
Stage-1 protocol is Neon #18's anchored-span design:

- **Stratum:** PRIMARY_PURE_INS2 (28 pairs) primary; COMPLEX_DIFF
  (7) excluded with missing-sample bounds on the full panel.
  Per-pair assert: insertion follows base segment token.
- **A1 primary (sufficiency/mediation, NOT necessity):** donor
  suffix-anchored transplant, k=1 primary / k=2 secondary,
  mid-to-late prefill layers, residual-stream patching.
  Reverse direction is a diagnostic readout only ([d1,d2] KV
  bypass is structural).
- **A2 secondary:** segment-final transplant, mid/late layers,
  hard base-segment-identity gate.
- **A3 deferred** until A1/A2 passes; then strict leave-one-pair-out
  with Δ_wrong and zero-shift contrasts.
- **Adapted falsifiers:** self-patch plumbing identity; distant-
  suffix +2-shift off-target (prefix controls forbidden);
  synthetic same-host mod_wrong donor; Layer-0 A1 as negative
  zero-signal falsifier; local integrity gates (base segment +
  suffix intelligibility) on top of STIT audio gates.
- **Branch rule (locked):** A1 passes → A3. A1+A2 fail → pivot to
  equal-length mod_A<->mod_B patching + AR KV masking of [d1,d2].
  No new corpus and no A3 before that branch decision.

Implementation surface: `activation_patching.py` prefill-hook mode.
Independent review + worker smoke gate any GPU entry (as §61.1).
