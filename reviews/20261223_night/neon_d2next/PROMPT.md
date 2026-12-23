# Neon High review request — UPB D2 completeness-verifier lock: next instrument step

You are an independent scientific co-investigator. Read-only review: do not
ask to edit files, run commands, or grant approvals. Confirm at the end with
the marker `END OF INPUT` echoed and the number of sections you read.

## Context (measured facts)

UPB is a multilingual TTS research programme (Pocket-TTS-derived backbone,
IPA phoneme conditioning, Mimi codec latents at 12.5 fps). A release blocker
is pathological EOS behaviour: generation sometimes stops early, repeats, or
babbles past content completion. We are building a *completeness verifier*:
given a generated (or real) waveform and the target IPA phone sequence,
estimate P(content fully realised), to (a) autopsy EOS failures and
(b) later support a progress/EOS mechanism.

Instrument: STIT `ctc_tail.verify` over a wav2vec2-lv60 CTC recognizer
(phone posteriors, Viterbi tail fit). Battery pool: 196 real PT utterances
(targets from upstream G2P IPA). Defects are spliced from the *same* real
audio: TRUNC_ONLY_30 (last 30 frames removed), DROP_LAST1 (final phone
excised), DROP_LAST2, WRONG_FINAL (final phone replaced). Controls:
LAST1/LAST2 (only last 1-2 phones retained). Lock rule (pre-registered,
unchanged across versions): exists tau with recall >= 0.90 AND pooled
false-complete <= 0.10, at tau in a 912-point grid; abstentions count as
not-complete with attempted denominators.

## Results (battery v3, tonight)

- Coverage: 185/196 measured (11 abstain_mapping). A declared equivalence
  rewrite {U+028A U+0303 -> U+028A} fixed the earlier 138/196 abstentions.
- Lock: LOCK_FAILED, no feasible tau (0/912).
- At descriptive best-Youden tau = 0.0911: recall 0.735, pooled
  false-complete 0.190.
- Per-defect complete-rate at that tau: TRUNC_ONLY_30 0.000,
  WRONG_FINAL 0.056, DROP_LAST2 0.143, DROP_LAST1 0.561
  (median p_complete for DROP_LAST1 = 0.333).
- Controls LAST1/LAST2 complete rates: 0.776 / 0.806.
- p_complete is near-binary (TRUNC median ~1e-194; REAL median 0.905).
- Interpretation: gross truncation and wrong-final-phone are detected
  well; a single missing final phone is mostly invisible; and real PT
  speech itself caps at ~0.73-0.81 complete-rate (lv60 domain mismatch).

Earlier context you may use: a consumer bug (extended-state vs phone-index
Viterbi spans) contaminated previous measurer readings; the fixed battery
above is the first trustworthy calibration. Track C acoustic leg verdict:
INCONCLUSIVE-measurer-calibration (separate issue).

## Constraints

- Calibration items must be independent of any items the verifier will
  later judge (no calibrating on evaluation outputs).
- Gates may not be lowered to pass. INCONCLUSIVE (instrument inadequate)
  must stay distinct from falsification of the underlying EOS hypothesis.
- One GPU worker available tonight (DGX-class); CPU feasible too.
- PT pool: ~3021 training-pool rows with text+IPA (replay pool). Gold
  panel word-timing re-join coverage is only 3/196 (upstream words[]
  only recently propagated), so word-level supervision is scarce, but
  utterance transcripts for the pool need checking.
- Final instrument ideally: small, causal/streaming-compatible,
  multilingual-extensible, CPU-servable. No heavy ASR at serving time
  as the end state (a heavy teacher offline is acceptable).

## Questions

1. Rank the next instrument step among (or beyond):
   A. PT-native pure-CTC recognizer: fine-tune lv60 CTC head (or train
      small CTC on frozen features) on PT pool transcripts, speaker-
      disjoint calibration holdout, same verify machinery and lock rule.
   B. Wildcard-tail / partial-order scoring variants on lv60 posteriors.
   C. Duration-augmented completeness: combine tail posterior evidence
      with an expected-remaining-duration model (phones x typical
      durations vs observed frames).
   D. Drop-in alternative pretrained PT CTC recognizer (e.g. XLSR/MMS
      family) inside the same verify machinery.
   E. Accept the ceiling: use p_complete descriptively (unlocked
      diagnostic) for the Part A EOS autopsy now; defer a locked
      instrument.
   F. Something else you judge better.
2. For the top choice: minimal discriminating experiment tonight/tomorrow,
   data needed, speaker/item disjointness design, expected cost, and the
   specific failure that would make you abandon it.
3. Is DROP_LAST1 at recall 0.90 / false-complete 0.10 even identifiable
   at 12.5 fps codec / lv60 frame rates for short final phones? If the
   lock rule itself is unachievable for DROP_LAST1, say so plainly and
   propose what decision-relevant quantity should replace it — without
   lowering gates retroactively.
4. Any confounders in the battery design (splice artefacts of DROP_*
   defects vs natural omissions in generated audio) that limit transfer
   of a lock from spliced real speech to generated-audio judgements?
5. Verdict: proceed / proceed-with-changes / stop. List your top-3 risks.

END OF INPUT
