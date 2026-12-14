# Neon High — final review of G1 MIT IPA comparison

Read the actual current source, not a summary:

- `experiments/prosody/compare_g1_ipa_frontends.py`
- `docs/IPA_FRONTEND.md`
- `docs/reproducibility.md`
- `reviews/20261214_prosody/G1_IPA_PROVENANCE.md`
- `reviews/20261214_prosody/G1_MIT_IPA_COMPARISON.md`

Context:

- The immutable G1 pool is 11,412 rows and was not modified.
- G1-original is historically joined to `pilot_xhsn/data_N/train_ipa.jsonl`.
- The comparison is CPU-only and uses a separate worker sidecar.
- The initial Neon review identified defects in a previous version: a shadow
  fallback audit, codepoint cleanup, NFC metric distortion, missing word-boundary
  validation, incorrect stress control, metadata hash bugs and an overstrong
  claim that relabel differences were non-prosodic.
- The current source was changed to address those points. It traces the actual
  longest-match rule semantics and checks the trace against engine output; uses
  the deployed worker `upbn/schema_v3.py` NFD parser; retains unknown output;
  compares keep-stress=true and false; validates prompt/target word counts; sets
  parent and target hashes; and classifies nonzero unsafe events only.
- Two fresh worker builds are byte-identical. Final refreshed route counts are:
  `CANDIDATE_RULE_EXECUTION_CLEAN=3464`, `TRANSFORM_NON_IDENTITY=9`,
  `UNSAFE_TRANSFORM=612`, `WORD_ALIGNMENT_MISMATCH=2`,
  `NO_MIT_TABLE=7325`. Source misses and conflicting duplicates are zero;
  source `transcript` IPA matches historical `ipa_full` for 11,412/11,412 rows.
- STIT receipts v45a/v46a are byte-identical and pass `receipt.check` and
  `same_build`; no training or GPU work was performed.
- The second correction also added the historical-drop-stress control, lane-native
  core/modifier/stress/tone signatures with word-local positions, symmetric
  canonical g handling, nonempty word checks, consistent per-row route fields,
  normalized orthography hashes, script self-hash, a nonzero trace gate, and
  three pure regression tests in `tests/test_compare_g1_ipa_frontends.py`.
- The current revision additionally separates selected-route cleanup from the
  drop-stress control, checks both clean traces against pinned `ipa_words.clean`,
  separates segment-grid and bearer-grid diagnostics from sparse active
  quantity/stress/tone signatures on vowel or syllabic-bearer ordinals, treats
  punctuation passthrough, apostrophe stripping, lossy input-hyphen removal and
  unsafe control events as fail-closed, gates historical prompt+target unknown
  symbols, extracts route classification as a tested pure function, checks source
  word-record counts, source IPA equality, nonempty alignment, and uses an
  explicit table allowlist with `table_lineage_verified=false`; its clean status
  is candidate-only rather than MIT-verified.

Review questions:

1. Does the current implementation actually resolve the prior defects, or are
   there remaining correctness bugs that make the CPU comparison provisional or
   misleading?
2. Is the NFD/schema-native metric and signature design adequate for separating
   phoneme, stress, tone and diacritic differences without claiming prosodic
   causality? Identify concrete counterexamples if not.
3. Are the route statuses and unsafe classification fail-closed, including zero
   counters, punctuation cleanup, schema unknowns, word alignment and the
   `keep_stress` control?
4. Is the historical genealogy wording correct, especially that Yoruba already
   used a historical rules route and the arm receipt is not per-row proof?
5. Are the licence statements appropriately component-separated and
   non-overclaiming?
6. State the minimum remaining CPU-only correction, if any, and the minimum
   discriminating scientific experiment. Explicitly decide whether a training GO
   is justified now: it must be NO-GO if route coverage or scientific
   confounding remains unresolved.

Return a concise independent verdict with severity-ranked findings and a clear
distinction between verified, provisional and inconclusive claims.
