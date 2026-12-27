# Owner listening feedback — 2026-12-27 (qualitative, preliminary)

Provenance: owner personal listening of `~/Downloads/UPB_listening_latest/`
(gallery on the development Mac), recorded 2026-12-27. These are
preliminary qualitative observations — NOT MOS, NOT blind annotations,
NOT scientific verdicts. No historical verdict is changed by this note.

Gallery identity (from its `manifest.json`): checkpoint
`SEQSTEP5D3BAR-S23R1/train/checkpoint_003000.pt` (D3b@3000),
sha256 `ee831b2b9434078de1de587ae74e11d959a6a435c8120b9cd12cef1d8e069ed1`;
generation seed 11, cfg 2.0, temperature 0.3, voice_sec 5.0.
78 rows; languages present: ar, cs, de, en, es, fr, hi, it, pt.

## Arabic (owner observation)

- Some sentences/words are pronounced quite well; in other cases the
  perceived pronunciation or accentuation differs from the human
  recording. Arabic still needs qualitative improvement independently
  of positive single-contrast results (e.g. q|k gates do not imply
  good general Arabic pronunciation).
- Investigation axes (backlog, not blockers): segmental accuracy,
  vowel realization, lexical stress, emphatic context, phonetic
  duration, rhythm, G2P correctness.
- Sample IDs in the gallery (all seed 11): `ar__common_voice_ar_25190608`
  (+altA/altB variants), `ar__common_voice_ar_19532641`,
  `ar__common_voice_ar_24052986` (+altA/altB), `ar__common_voice_ar_28272318`,
  prosody: `ar__common_voice_ar_32907365`, `ar__common_voice_ar_24039826`.

## Italian — prosody section (owner observation)

- In gallery section 5 (prosody, pauses and completion) some UPB
  generations sounded slightly angrier/tenser/more aggressive than the
  human reference, while timbre could be relatively similar: expressive
  style not always preserved.
- Investigation axes: speaker identity vs expressive style separation,
  pitch contour, energy, articulation intensity, speaking rate, rhythm,
  pause placement; verify the actual voice-prompt segment used vs the
  one reproduced in the gallery.
- Italian prosody rows (the only two `category=prosody` it rows):
  - `it__it__13092_11418_000025` — prompt source file
    `13092_11418_000027.flac` (different utterance, same session prefix;
    manifest `prompt_speaker` is null, `prompt_text` null — prompt
    transcript/speaker identity not recorded in the manifest).
  - `it__it__5014_4125_000190` — prompt source file
    `5014_4125_000072.flac` (same caveat).
  Both prompts are loudness-normalised playback copies (+10.01 / +13.01 dB
  gains recorded in manifest; raw FLAC retained alongside).

## Light acoustic screen (this Mac, uncalibrated — hypothesis-generating only)

Script `acoustic_screen.py` + output `acoustic_screen.json` (numpy only;
duration/energy-envelope/pause/F0-median by autocorrelation; playback
copies are loudness-normalised so RMS levels are not comparable across
roles; durations, pause structure and F0 are unaffected by the gain).
Natural variation between two realizations of the same sentence is
expected — deviations below are observations, not errors:

- IT `13092_11418_000025`: generated speech 6.16 s vs reference 9.06 s
  (ratio 0.68 — markedly faster/compressed); internal pauses ≥120 ms:
  6 (max 0.40 s) vs reference 10 (max 0.56 s); F0 median gen 161 Hz ≈
  prompt/ref 160 Hz. Rate compression + pause shortening is a candidate
  contributor to a tenser impression (hypothesis, untested).
- IT `5014_4125_000190`: generated speech 8.20 s vs reference 8.34 s
  (0.98); pauses 3 (max 0.16 s) vs reference 4 (max 0.54 s); F0 median
  gen 202 Hz between reference 167 Hz and prompt 242 Hz — prompt
  utterance is a different sentence, so F0 level transfer cannot be
  judged from medians alone.
- AR rows: generated speech shorter than reference in 9/10 rows
  (ratios 0.39–0.82; one prosody row 1.16). Descriptive only.

## Gallery coverage note (next regeneration)

Swahili, Xhosa and Yoruba are absent from the current gallery menu
(verified in `manifest.json`: no sw/xh/yo rows) although they belong to
the original anchor set. Next regeneration must explicitly verify
their coverage (rows present, prompts licence-clean, QC PASS) or
record the exclusion reason per language.

## Proposed LAN protocol (small, availability-gated)

1. Re-measure with STIT instruments (`stit.audio`, `stit.acoustic`,
   prompt_quality) on raw (non-normalised) files: speech bounds,
   pause inventory, F0 contour correlation prompt↔gen, articulation
   rate (syllables/s on speech segments), energy dynamics.
2. Prompt-effect control: same target text with ≥2 different prompt
   utterances (same speaker) — separates prompt prosody transfer from
   text-driven prosody; include the manifest's actual prompt segment.
3. Blind owner re-listening only if a candidate change is proposed
   (owner ratings remain the owner's; no model substitutes).
4. Arabic battery: per-axis diagnostics above on the 10 gallery rows
   (segmental/vowel/stress/duration/G2P route correctness per row),
   reported per-axis, never pooled into one score.

## NOT verified

- Prompt speaker identity/transcript for the IT rows (null in manifest).
- Whether rate/pause deviations cause the perceived expressivity —
  hypothesis only, needs the LAN protocol above.
- STIT-calibrated measures (screen here is numpy-only, uncalibrated).
