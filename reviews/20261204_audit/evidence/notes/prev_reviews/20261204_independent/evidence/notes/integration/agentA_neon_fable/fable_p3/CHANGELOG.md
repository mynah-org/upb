# Changelog

## 2026-11-30, second delivery

Fixes to P1/P2/P3 shared code (found by the integrator or on re-reading). Contracts built before this
change stay internally consistent, but see item 1.

1. `upb_iface/vocab.py` — **silent row aliasing, fixed.** When the tokenizer normaliser prepends the
   word-start marker, the normalised form of a segment was `▁seg`. For a word-internal segment with no
   internal piece, the lookup then matched the word-initial piece and recorded it as a native internal row.
   Effect on contracts built with the old code: such segments share one row between word-initial and
   word-internal positions instead of getting a created row. Rebuild the contract for new runs (its digest
   changes). Running arms that share one old contract remain comparable with each other.
   Pinned by `test_marker_normaliser_does_not_alias_internal_rows`.
2. `bin/preflight_interface.py` — the normaliser audit reported marker insertion as a rewrite of IPA
   characters and blocked. It now strips the marker and compares in NFC.
3. `tests/test_torch_contracts.py` — the stand-in flow objective subtracted the callable instead of calling
   it. It now follows `FlowType.loss(v_t, x_0, x_1)` with `v_t(s, t, x)`. Still not executed by the author.

New packages: `p4_acquisition/`, `p5_composition/`, `p8_measurement/`, `p7_alternatives/` (see `README.md`).
