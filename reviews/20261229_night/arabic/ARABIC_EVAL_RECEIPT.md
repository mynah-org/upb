# Arabic emphatic evaluator — availability audit (2026-12-29)

Question (brief §7): a calibrated evaluator for emphatic consonants and
emphasis spread, or an explicitly retained human gate. Never treat a
recogniser that cannot emit emphatic units as evidence of correct
realisation (S74-23 already established the XLSR/zipa floors are
unevaluable for emphatics).

## Verified locally (dgx1 caches, 2026-12-29)

- Worker HF caches contain only `facebook/wav2vec2-xlsr-53-espeak-cv-ft`
  (IPA-ish espeak vocab, no ˤ units — the floor used in S74-23) and
  `facebook/wav2vec2-xls-r-300m` (no IPA head). No zipa model cached.
- HF Hub is reachable from dgx1 (API search executed). ZIPA checkpoints
  exist under `anyspeech/zipa-cr-{s,l}`, `anyspeech/zipa-t-{s,l}`,
  `anyspeech/zipa-large-crctc-*` etc. — but the flagship repo
  (`anyspeech/zipa-cr-l`) contains ONLY training checkpoints
  (`checkpoint-*.pt`, dozens of ~300k-step snapshots): no vocab file,
  no tokenizer, no inference code (full file listing verified).
  Adopting it means extracting the unit vocabulary from checkpoint
  state, implementing Zipformer-CTC inference, and calibrating —
  a research task, not a drop-in evaluator, and emphatic-unit
  coverage in its vocabulary is unverified.

## Verdict

**Human listening remains the emphatic/emphasis-spread gate** (owner
ARZH powered pack), with XLSR-floor measurable classes (pharyngeal
ħ/ʕ, uvular q, long-vowel ː presence — representable per S74-23) as
the calibrated acoustic adjunct. No emphatic claim may be drawn from
XLSR/zipa-floor numbers. If the owner wants an automatic emphatic
evaluator, the named next step is a bounded zipa-cr checkpoint
vocab-extraction spike (does its output unit set contain ˤ-bearing
units at all?) before any inference investment.
