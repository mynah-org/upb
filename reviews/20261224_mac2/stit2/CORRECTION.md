# Correction — coverage_scores.py prototype v1 (2026-12-24)

The first UPB-side prototype (`coverage_scores.py`) is SUPERSEDED, two
independent reasons, both caught before any real-audio use:

1. **Neon STIT review (neon_stit/ANSWER_RAW.txt)**: `token_occupancy`
   (with following-blank state) has a >=1.0 floor per token and absorbs
   pauses/trailing silence (masking omissions/drops); `terminal_mass`
   inverts under trailing silence; `tail_residual` via Viterbi t_end
   jumps onto suffix repeats; the synthetic generator was unrealistically
   flat; and `prefix_posterior_last` in the test suite is a tautology
   (full-sequence gamma end-mass sums to 1 identically) — the claimed
   "blindness reproduction" test never measured p_complete. The
   forward-backward itself was verified exact (brute-force diff 0.0),
   but the measures built on it are not the right primitives.
2. **Discovery on re-reading the pin**: `stit.ctc_tail` (pin 8b9631f)
   already ships exact `forward_backward`, `deletion_scores`,
   `wildcard_scores`, `edit_scan` — the correct edit-LLR primitives.

Replacement: STIT branch `exp/ctc-completeness` (commit 18cb172),
module `stit.ctc_completeness` — tail_margin / internal deletion LLR /
penalized free-tail + insertion LLRs, conjunctive verdict, synthetic
falsifiers (incl. two real bugs caught by tests: total-end-state-mass
decomposition double-counts paths; fixed with first-entry mass and
verified against the Bk decomposition identity). UPB prototype kept
for the record; do not use its occupancy/terminal measures.
