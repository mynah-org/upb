# Prosody, duration and stopping

Status: new UPB research line, opened 2026-12-14. This line is separate from Track C segmental compositionality and
does not alter the G1 checkpoint. It can share the M2b stopping and completion evidence, but it has its own questions,
controls and promotion criteria.

## The three evidence levels

1. **Exploration**: existing G1 audio, STIT energy estimates, a small listening pack and hypotheses. Useful for finding
   mechanisms; not a model-quality claim and not a release gate by itself.
2. **Confirmation**: preregistered matched inference panels, calibrated completion and pause measures, negative
   controls, and blinded human or validated recogniser judgments. This is required before changing a training recipe.
3. **Publishable**: an independent review, reproducible receipts, held-out speakers/languages and a release-quality
   stopping/prosody contract. This is required for a public claim about prosody or reliable completeness.

An energy boundary is never called VAD ground truth. An uncalibrated ASR or phone recogniser is not a transcript oracle.

## Current observations

- The owner's informal listening of the 2026-12-13 G1 pack (n=1) found generally good intelligibility and phonetic
  realisation, but faster speech than the references, insufficient internal pauses and reduced emphasis. This is a
  human observation, not a scored naturalness or prosody result.
- Punctuation-split creates artificial multi-second pauses and is excluded from the public demo. It remains only in the
  worker-local diagnostic pack; it is not a model capability.
- G1's training contract has no IPA punctuation in the 11,412-row pool. The default input is IPA, so punctuation,
  clause boundaries and phrase-final timing are not currently represented as a learned target.
- The stopping panel reports 10/188 cap hits for EMA on the parent-language panel, seed-tied stop frames, and five
  likely short normal stops. These are generation observations; the energy-based tail and premature-end labels are not
  calibrated completeness ground truth. The 20-row completion calibration accepts some wrong-final and babble-tail
  controls, so it cannot yet gate G1.
- The release pack's STIT scan separates total duration, estimated effective speech duration, internal pauses and
  estimated final silence. The fields are explicitly `_est`; ASR, recognised IPA, WER, CER and phonetic error are not
  promoted from this pack.

## G1 recipe reconstruction

The worker-side G1 receipt/audit identifies the anchor as W2-HYBRID `hybrid_v3`,
initialised from the original Pocket TTS English 24-layer foundation. It reports
11,412 rows, 22.2547203 target-audio hours, 8,000 steps, batch 8, 64,000 row
exposures and 1.9014766 hours of trainer wall-clock GPU time. The last number is
trainer time only; setup, evaluation and readout are not included. The receipt
reports 707,650 segments, no punctuation rows, 9,325 stress rows and 1,441 tone
rows. It also reports 11,012/11,412 rows with `self_prompt=true` (96.5%).

The representation is therefore asymmetric: IPA segment identity, word-initial /
word-final flags, stress, tone and quantity reach the encoder, but orthographic
punctuation and clause boundaries do not occur in the G1 pool. Internal silence
can be present only implicitly in the audio latent target. The trainer has no
explicit pause, duration, F0, stress-realisation or speech-rate objective; its
EOS term labels terminal frames rather than the remaining duration. The
segmenter can retain punctuation in principle, but the current schema reduces
all punctuation types to one `is_punctuation` bit, and trailing punctuation can
take the `word_final` flag from the final phone. These are implementation facts,
not evidence that any new recipe will improve audio.

The current G1 continuation split is disjoint by file, but its high self-prompt
share remains a prompt-rate and preceding-context confound. `UPB_TRIM_SILENCE`
is target-edge-only and defaults off, yet is an environment setting rather than
a persisted receipt field; future experiments must record it explicitly.

## Competing hypotheses

These are hypotheses, not findings:

- **H1 — missing boundary representation:** removing punctuation and prosodic boundaries from the text contract removes
  the information needed for phrase-final lengthening, resets and pauses.
- **H2 — continuation/prompt bias:** `self_prompt` continuation training and a prompt with a different speaking rate
  bias the backbone toward a fast, flat continuation rather than an utterance-initial prosodic plan.
- **H3 — target preprocessing:** trimming or mid-sentence target cuts remove natural internal pauses or weaken final
  duration supervision.
- **H4 — decoder/EMA variance compression:** guidance and EMA may improve segment clarity while shrinking duration,
  pitch and energy variation toward a faster mode.
- **H5 — weak text-to-EOS coupling:** seed-tied stop frames indicate that stopping is partly a generation prior rather
  than a stable function of the input length, increasing both rushed speech and cap/early-stop risk.

## Cheap discriminating work before training

1. Audit the existing training receipts for punctuation, internal silence and target cuts; compare the 21 complete
   reference rows against G1 default renders using the same definitions of total duration, estimated active span,
   internal pauses and final silence. Use a human audit for the small set of possible early cuts.
2. At fixed IPA and seed, swap slower/faster **consented** prompts and compare native-language references with the two
   CC0 cross-lingual prompts. A duration shift that follows the prompt supports H2; a stable fast mode supports H1/H3/H4/H5.
3. On a small balanced panel, render the same G1 export at guidance 1.0, 1.5 and 2.0 and compare EMA with the already
   available raw weights. This is exploratory listening only; no threshold is re-tuned after seeing the table.
4. Build a length-stratified completion fixture (short, medium, long, near-cap) with human labels and deliberate cut,
   wrong-final and babble-tail negatives. Use it to calibrate a reusable STIT completion contract before any G2 gate.

## Guidance readout before training

The independent review records a strong exploratory CFG effect on the stored
post-split panel: `cfg=2` shortens the paired speech span and removes internal
pauses relative to `cfg=1`, while also reducing cap hits. This is not yet a
complete-sentence or calibrated result, so no alternate G1 default is promoted.
Neon High's read-only co-investigator review is in
`reviews/20261214_prosody/NEON_GUIDANCE_REVIEW.md` and recommends, in order,
codec/EOS CPU controls, a matched CFG/temperature surface, the English
foundation control and a measured prompt-rate cross. Text-only and dynamic
guidance are not currently implemented and require an independent code review
plus cache-fingerprint changes before any generation. All probe readouts must
use the same rows, prompts and seeds, paired common samples, `missing=attempted`,
cap/missing bounds and validated recogniser cells; `cfg=1` is not a release
recommendation.

## Training direction held for owner GO

The current candidate is a plain Track S data-contract intervention, not a new inference workaround:

- preserve punctuation/boundary information and stress/tone marks in a versioned, receipt-backed input contract;
- preserve natural internal pauses and audit/disable unintended target trimming;
- add complete multi-clause targets and, where available, same-speaker cross-utterance prompts rather than only the
  deterministic first-half continuation;
- compare against the plain G1-style objective with the same parent, recipe, seeds and budget before adding a loss,
  module or adapter;
- require calibrated long-sentence completeness, pause/duration measures, human tempo/prosody judgments, the ordinary
  calibrated phonetic panel and Track C re-tests.

The concrete first proposal is in `reviews/20261214_prosody/PROPOSAL.md`: a
no-training Stage 0 followed, after receipt and implementation review, by two
fresh matched anchors from the original foundation (plain A0 versus typed
boundary A1). The estimated cost is 3.80 trainer GPU-hours plus 0.40 readout,
with a requested ceiling of 4.4 GPU-hours including the small Stage-0 inference
allowance. A G1 continuation is deferred until this comparison is interpretable
and would require its own matched no-boundary control.

No training, fine-tuning, checkpoint modification or budget increase is authorised by this document.

## Independent review

Neon High and Muse/Ember reviewed the source reconstruction independently. Their
sanitised reports and reconciliation are in
`reviews/20261214_prosody/NEON.md`, `MUSE.md` and `RECONCILIATION.md`. They agree
that the immediate discriminating tests are prompt-rate swaps, raw-vs-EMA and
guidance probes, and a human-labelled length-stratified completion fixture; they
do not promote H1–H5 to model findings.
