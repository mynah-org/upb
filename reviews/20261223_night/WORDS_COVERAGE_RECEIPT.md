# words[] coverage measurement — PT replay pool (2026-12-23 night, dgx1)

Question: can word timings be recovered post-hoc for the current PT
replay pool by the deterministic re-join contract
(`DATASET_CONTRACT_DESIGN.md`), or must capture move to build time?

Method: `words_coverage.py` (this dir) on worker via cpu.sh.
Pool: `replay_pvdeespt_trim.jsonl` PT rows (196). Source:
`recipe_eu/data/pt/train_ipa.jsonl` (933 rows, words[] present).

## Results

Variant A (contract-faithful: basename candidate + audio_sha256 verify
+ IPA equality + words[] validity):

- sha-verified candidates: **74/196** (audio bytes identical to source
  for those rows — they are untrimmed copies; the other 122 pool rows
  are segment files with no same-basename source candidate).
- of the 74: raw IPA string equality 0/74; canonical IPA equality
  (stress marks stripped, `expected_phones` segmentation): **3/74**.
  The pool IPA and the source words[] IPA diverge substantively
  (71/74 differ after canonicalisation) — different frontend/
  normalisation lineage between the replay pool build and recipe_eu
  `train_ipa`, not a formatting artefact.

Variant B (diagnostic: recording-id prefix + canonical IPA subsequence
in source): **3/196** (the same 3 rows). The remaining pool segments
derive from recordings/conventions not recoverable from this source
manifest by identity+IPA matching.

## Verdict

Post-hoc deterministic re-join on the current trimmed replay pool
recovers **3/196 rows (1.5%)** cleanly. It is not a viable supervision
source for existing pools. For future pools, words[] must be captured
**at build time** (pre-trim, same frontend as the pool IPA), recording
source manifest sha256 + trim offsets in the builder receipt — the
contract design already requires this (`timing_rejoin` + provenance
fields); tonight's measurement shows why the post-hoc shortcut does
not substitute. No historical dataset was modified (read-only joins).

Implication for §7 training experiments: word-timing supervision
tonight is limited to (a) the 3 recovered rows (useless alone),
(b) freshly built small pools with build-time capture (new builder
work + owner-visible scope), or (c) bounds-derived pause supervision
already in pools. Do not invent phone timings from these words[].
