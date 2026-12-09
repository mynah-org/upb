# PREREG: Arabic realisation / label accuracy and U6 (Kabyle probe generalisation). Written 2026-12-04 BEFORE any scoring.

## Instrument (unchanged, not refitted)
- Kabyle layer-12 hidden-state probes `regression/kab_acq/probe_L12_neutral/probe_*_L12.npz`, configuration of record
  `kab_calibration_summary.json` (label-independent "neutral" timing, W0 = consonant centre +-1 frame, judged marked = LDA
  score > 0). Recogniser wav2vec2-xlsr-53-espeak-cv-ft. Scoring logic = `kab_probe_score.py` (same functions imported);
  `ar_probe_score.py` only adds speaker / source grouping and the descriptive recogniser argmax token per scored token.
- No probe is refitted on Arabic. No threshold is tuned.

## Data
- Held-out real speech only: CV17-ar TEST speakers (speaker-disjoint from every candidate training row; verified in the
  audit), up to 1500 utterances chosen by seeded shuffle among rows that contain >= 1 probed target; FLEURS ar_eg dev
  (Egyptian-locale readers of MSA text; speaker ids NOT available) up to 400 utterances; same selection rule.
- Tokens: only phones whose ar_g2p flag is "" (consonants written by the script). Marked members: q (ق), ħ (ح), ʕ (ع),
  sˤ (ص), ðˤ (ظ); plain twins: k (ك), h (ه), χ (خ), ʁ (غ), s (س), ð (ذ). Same speakers supply both members.
- Not scoreable: tˤ (ط; Kabyle tˤ|t probe calibrated UNUSABLE) -> INCONCLUSIVE; dˤ (ض; no probe, Kabyle has no dˤ)
  -> UNSUPPORTED; zˤ|z has no Arabic marked member (MSA has no zˤ) -> not applicable, but z tokens give a FA check.

## Cells and reading rule (per pair x source)
- Only position cells VALIDATED in the Kabyle calibration count (pooled "*" if validated, else the validated positions
  pooled: ʕ|ʁ initial+medial, ðˤ|ð medial+final). Everything else is reported INCONCLUSIVE.
- hit = rate judged marked on marked-member tokens; FA = rate judged marked on plain-member tokens.
- USABLE cell (probe generalises to these native non-Kabyle voices AND the label matches the realisation):
  hit >= .80 and FA <= .15, each on >= 20 tokens from >= 5 speakers (FLEURS: speakers unknown -> at best
  "USABLE, speakers NOT VERIFIED").
- hit < .80 with FA <= .15: ambiguous between (a) another realisation of the letter (e.g. ق as ʔ or ɡ) and (b) probe
  non-generalisation. Read the descriptive recogniser argmax tokens on the same tokens: if >= 50 % of the marked
  tokens are recognised as a non-target class consistent with a documented dialect realisation (ق -> ʔ / ɡ / k,
  ض/ظ -> z / d) the cell is LABEL MISMATCH (labels not usable for that source without a dialect rule); otherwise
  INCONCLUSIVE (probe does not generalise, U6 negative for that pair).
- FA > .15: the probe does not separate this contrast on these voices -> host-voice cells for that pair UNSUPPORTED.
- 95 % intervals by utterance bootstrap (1000) and, for CV, by speaker bootstrap; the point estimate decides, the
  interval is reported.
- Caveat stated in advance: the recogniser was fine-tuned on Common Voice data (multilingual); Arabic CV clips may
  have been in its training data. This can only inflate alignment quality, not the probe (fitted on Kabyle).
2026-12-04T11:46:44+01:00
