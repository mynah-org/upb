# Neon High final review — M2b evaluator

Date: 2026-12-14. Reviewer: local `agy`, `--effort high`.

The final review read the actual M2b source and tests after the three repair
rounds. Verdict: **READY** for the registered M2b analysis.

The review confirmed that the final revision:

- treats zero-speech and all-silent observations as unknown rather than as
  measured alignment success;
- requires strict boolean validity maps, rejects duplicate canonical item
  keys, and fails closed on malformed or empty phone observations;
- validates the registered systems, languages, frames and paired metadata;
- uses the repaired weighted alignment/backtrace and does not allow a free
  leading insertion or arbitrary tie to rewrite the final-phone decision;
- reports conservative unknown bounds and separates attempted-population
  bounds from conditional-on-cap descriptions;
- preserves the energy-primary contract and the old M2 artifacts.

Non-blocking limits recorded by Neon: conditional-on-cap rows are not paired
item-level model contrasts; zero-cap candidate rows are INCONCLUSIVE; the
energy tail is intentionally not VAD; the babble margin has a measure-zero
floating boundary; and the upstream `hit_cap` flag is trusted as an input.

The implementation and the result are therefore usable for this M2b panel.
The scientific interpretation remains bounded by the contract in
`reviews/20261214_measures/M2b.md`.

