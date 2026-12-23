# Dataset and timing supervision audit (2026-12-23, Mac-only)

Question: what temporal supervision (word/phone boundaries, pauses,
speech bounds) exists in UPB's registered datasets, what did the builders
propagate, and what can be reused for explicit-progress supervision
without new manual annotation?

## What exists upstream (verified from local code/docs)

- `omni_align.py` (labs/phoneme_tts, in the mynah-s2s tree): word
  timestamps by CTC forced alignment with Omni CTC v2 (20 ms frames,
  Viterbi `ctc_align` pure-numpy implementation), output `words[]`:
  {word, start, end} seconds per IPA word. Row format VERIFIED
  2026-12-14 on `data_a70` and `data_N` (`docs/history/memory/
  03_DATA_LINEAGE.md`): one IPA word per aligned word; punctuation-only
  orthography tokens have no IPA word (78 G1-pool rows show the
  difference).
- Pipeline: prepare_{mls,fleurs,cv} -> omni_align (train_aligned) ->
  ipa_words (+ rule_g2p) -> train_ipa[_stress] (words[] carried) ->
  trainer precompute (Mimi latents 12.5 fps) -> combine_manifests.
- Historical use of words[]: (a) legacy trainer cuts the voice prompt at
  a word boundary; (b) sec.35 T3-FRAG donor built by suffix cuts
  (3-6 s) "by words[] times" with speech_bounds trough cuts
  (SUPERVISED_TRACK sec.35). So word timings were real, used, and then
  not carried into the current pool schema.

## What current builders propagate (verified from local code)

- `upbn/acquire3.py`: no `words` field handling in pool construction
  (only IPA-split word sets for dev-split accounting). Pool rows carry
  audio path + IPA + durations/bounds derivatives (speech_bounds trim
  manifests from sec.67), not word/phone timings.
- Consequence: explicit-progress supervision at WORD level is
  recoverable by deterministic re-join (audio path + transcript hash)
  against the historical train_ipa manifests for the same recordings —
  no new annotation, no new alignment model. Coverage must be measured
  per pool (which fraction of current pool rows have a words[] mate);
  that measurement needs the DGX pools (tonight).

## Supervision options and their honest error models

1. **Word-level progress (words[] as-is).** Supervise a progress head /
   verifier at word granularity: fractional progress = (words completed
   + within-word fraction) — within-word fraction needs an intra-word
   model (uniform over frames is a prior with ±1 word/phone error).
   Omni CTC word boundaries themselves carry CTC peak-placement error
   (same family as the sec.69 span collapse, but at word level the
   spans are long enough that boundary jitter ~1-3 frames is a small
   fraction). Cheap, multilingual (Omni covers the pool languages),
   already computed historically for MLS/FLEURS/CV-derived pools.
2. **Phone-level via within-word allocation.** IPA phone count per word
   known; allocate word span proportionally (uniform or energy-guided
   by STIT frame levels). Error: coarticulation + non-uniform phone
   durations; usable as weak supervision (auxiliary loss), not as a
   gate measurer.
3. **Phone-level via phoneme recognizer alignment (lv60).** Exactly the
   machinery that failed calibration in sec.69/69c at span level
   (1-frame spans). NOT recommended as supervision source without the
   measurer recovery (see MEASURER_RECOVERY.md).
4. **Speech bounds + pause structure (STIT, already in pools).** Lead/
   trail/internal pauses at frame level from energy — calibrated
   enough for trim (sec.67 H1 used it; screen INCONCLUSIVE for training
   effect, but bounds themselves are reproducible). Gives silence/
   pause supervision, not content progress.
5. **Distillation/pseudo-labels.** Train-side: use words[] boundaries
   + bounds to derive per-frame fractional-progress targets offline
   (no inference-time aligner). Confidence filtering: drop rows whose
   words[] coverage of audio duration is low or whose bounds disagree
   with words[] span (cross-check two independent estimators).

## Inference-time vs training-time availability (keep separate)

- Training-time only: words[], bounds, IPA — all available offline.
- Inference-time: target IPA sequence (known), voice prompt, generated
  latents/activations. Any progress verifier must run on these.
  Word timings at inference would be OUTPUTS of the verifier, not
  inputs.

## Multilingual cost estimate

Re-join cost: hash joins over existing manifests (CPU minutes).
Where words[] missing (newer pools: PT/AR donor builds?): rerun
omni_align offline per pool (GPU minutes per pool on DGX; Omni CTC v2
weights already in the phoneme_tts lab tree per omni_align usage).
No manual annotation. Licence: alignments are derived labels from
public corpora under their licences; redistribution follows the pool
receipts (no new rights assumed).

## NOT verified (needs DGX tonight)

- Exact words[] coverage of the current G1-native pools
  (replay_pvdeespt_trim, donor pools) by re-join measurement.
- Whether train_ipa manifests for PT/AR donors exist with words[].
- Omni boundary error magnitude on PT nasal vowels specifically
  (same blind-spot risk as lv60: measure word-boundary agreement
  Omni-vs-STT-bounds on real PT before trusting).

## Corrigendum (2026-12-23, Neon #3)

Option 1 jitter claim corrected: 1-3 frames boundary error is NOT small
for short function words (3-7 frames at 20 ms in PT/EN/FR/ES = 30-100%
of word duration). Word-level supervision must weight by word duration
or restrict gates to longer words. Omni PT nasal accuracy remains
NOT-VERIFIED (measure before trusting, P0-1 companion check).
