# C2 progress-label builder smoke (2026-12-29)

Builder: `build_progress_labels.py` (this directory) + pure core
`upbn/progress_labels.py` (deployed to dgx1 staging, hash recorded in
the run log). Pipeline per row: STIT `phonetics.segment` per word →
`ctc_tail.map_phones` (unmapped phone ⇒ row rejected) →
`ctc_tail.viterbi_states` over the full mapped target (None ⇒
rejected) → token states mapped to phone indices via `owner[]` →
remaining-phone / remaining-word fractions per latent frame
(ratio 4 CTC frames per latent frame; incomplete or non-monotone
alignments rejected, never renormalized).

Smoke panel: torture references (308 rows, dgx1 CPU via cpu.sh).
Result: **262/308 aligned (85.1%)**, 46 rejected fail-closed.
Coverage by language: cs 23/23, en 30/30, hi 30/30, it 28/28,
rw 10/10, sw 21/21, yo 30/30, es 30/30, de 28/28, ar 19/32,
pt 7/16, xh 6/30. Rejections are dominated by inventory gaps
(xh clicks ʘ/ǀ/ǃ and ɡʙ-type units absent from the XLSR-espeak
vocab; pt nasal/weak vowels unmapped under default rules) —
expected recogniser limits, not builder defects. Median aligned
row: 80 latent frames.

Consequence for `SHOOTOUT_PREREG.md`: the ≥99%-aligned QA gate is
NOT met at panel level under default mapping rules. Amended
contract: the progress loss trains on the aligned subset only
(mask excludes unaligned rows from progress loss, never from
flow/EOS), coverage is reported per language in the pool receipt,
and equiv-rule additions for pt/xh are an explicit pre-training
decision — not silent mapping repairs. Languages without recogniser
coverage simply contribute no progress supervision in v1.

Status: builder end-to-end verified on real audio; label semantics
unit-tested (8 pure tests). Still owed before any training:
heads/loss implementation in the trainer, independent review of
builder+heads+tests, D1-clean pool build with coverage receipt.
