# Route-A precheck results (2026-12-20T23:52Z)

Tool: `precheck_route_a.py` (this dir), model SentencePiece tokenizer
(`english24l/tokenizer.json`, HF tokenizers lib, dgx2 CPU).
Panels: PTACQ capture panel (15 nasal pairs) and D3-CAPTURE-K0L-ALL
panel (20 pairs).

## Measured results

- PTACQ: **15/15 INSERTION_2TOK** — mod = host with exactly 2 extra
  SP tokens inserted at a unique point (common prefix + common
  suffix = full host length; mid_host = 0, mid_mod = 2 for every pair).
- K0L-ALL: 13 INSERTION_2TOK, 7 COMPLEX_DIFF (unequal length, both
  middles non-empty: SP re-segmentation around the diacritic).
- Strict equal-length substitution pairs: **0/35** across both panels.

## Consequence (causal masking)

The transformer is causal: positions before the insertion point have
bit-identical host/mod activations at every layer. The only differing
positions are the 2 inserted tokens and the (index-shifted) suffix.
Equal-length span transplant at identical indices — Neon #17 route A
as first framed — therefore does not exist for these panels. The
available exact structure is the unique insertion point (28/35);
COMPLEX_DIFF pairs (7/35) need a token-alignment procedure or
exclusion (pre-registered stratum either way).

## Candidate anchored-span definitions (design question for Neon #18)

A1. **Suffix-anchored transplant:** copy donor activations at the
    first k suffix tokens (mod positions lo+2..lo+1+k) into host
    positions lo..lo+k-1 (both = "first tokens after the segment").
    Equal-length, linguistically anchored; tests whether downstream
    states carry the feature.
A2. **Segment-final transplant:** host segment-final token position
    (lo-1) patched with donor segment-final inserted token (lo+1);
    position-mismatched but segment-anchored.
A3. **Steering direction:** mean (mod - host) activation difference
    at anchored suffix positions, added to host — subspace variant,
    anticipates Neon rejection criterion 3 (sham collapse).
A4. Exclude insertion-type pairs; restrict route A to substitution
    pairs from a new panel (corpus task; none exist in current pools).

Falsifiers from Neon #17 (sham, off-target, wrong-identity, bidirectional,
layer-0 anchor, audio integrity) apply unchanged to whichever anchor
definition is chosen. COMPLEX_DIFF pairs excluded from Stage 1
(stratum reported).

Status: MEASURED (token structure). Design choice owed to Neon #18
before any implementation; §57 claims stay PROVISIONAL.
