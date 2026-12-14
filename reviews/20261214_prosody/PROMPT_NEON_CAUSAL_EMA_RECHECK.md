# Neon High recheck: corrected EMA causal suite

Re-read the actual current files, not the previous answer:

- `reviews/20261214_prosody/CAUSAL_EMA_SUITE_PREREGISTRATION.md`
- `experiments/prosody/build_causal_variants.py`
- `experiments/prosody/run_causal_readout.py`
- `tests/test_prosody_causal_variants.py`

The first review found blockers in the circular shift, pooled decision rules,
unknown-boundary mutation coverage, absolute paths and missing controls. Those
were corrected. Review the current implementation and preregistration as an
independent scientific and implementation reviewer. Check especially:

1. internal-only shifted positions and final-boundary holding;
2. sidecar metadata and evaluator-schema safety;
3. null-known-true versus unknown-boundary controls and sentinel exclusion;
4. paired/readout correctness, sample-identity controls, active-span pause
   localization and denominator handling;
5. whether any remaining bug or scientific confound must block queueing.

Do not edit files or run GPU jobs. If a remaining defect is material, state it
with a minimal correction. Otherwise state the exact bounded work that may be
queued and its evidence ceiling. End with `NEON_CAUSAL_EMA_RECHECK_END`.
