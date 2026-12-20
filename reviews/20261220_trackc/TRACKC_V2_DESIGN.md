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
