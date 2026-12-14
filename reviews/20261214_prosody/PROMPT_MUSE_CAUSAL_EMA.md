# Muse implementation review: EMA causal prosody suite

Read the actual source and tests, not a summary:

- `experiments/prosody/build_causal_variants.py`
- `tests/test_prosody_causal_variants.py`
- `reviews/20261214_prosody/CAUSAL_EMA_SUITE_PREREGISTRATION.md`

Review read-only for bugs, data mutation, determinism, fail-closed behavior,
row-order and metadata invariants, the typed sentinel, and edge cases in the
shifted-position/type-swap/unknown-boundary transformations. Do not edit files,
run jobs, or decide scientific promotion. End with the marker
`MUSE_CAUSAL_EMA_REVIEW_END`.
