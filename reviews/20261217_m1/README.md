# M1 human-labelling fixture — protocol (owner sheet)

**Status: labels not yet collected. This package is the stimulus set + blank sheet.**
No human label exists in this directory; every filled machine column is prefixed
`PROVISIONAL_` and must be ignored while labelling (see step 2). The coordinator
key (`fixture_manifest.csv`) additionally records how each item was selected —
consult it only after labelling, or the comparison is anchored.

## Files

| file | what |
|---|---|
| `labelling_sheet.csv` | **Fill this.** 24 rows, `human_*` columns blank. |
| `fixture_manifest.csv` | Coordinator key: provenance, selection stratum, original wav paths, sha256, `PROVISIONAL_` machine labels. Do not use it to label. |
| wavs `M1-01.wav` … `M1-24.wav` | On the worker only (audio is never committed to this public repo): `dgx:~/night5/m1/fixture_wav/`. Fetch e.g. `scp dgx:~/night5/m1/fixture_wav/M1-01.wav .` |
| `REPORT.md` | How the fixture was built, provisional machine readings, and the boundary_gaps calibration that the labels will complement. |

The sheet gives, per item: wav file, duration, language, requested IPA (what a
complete rendition would say), and `PROVISIONAL_` machine columns
(speech-bounds span, generation frames, cap flag, forced-alignment last-word end
where available). Synthetics (cut/spliced from real references) are in the set
but **not identified in the sheet** — judge every item by ear.

## Protocol

1. **Listen once through** each file at a natural level, without scrubbing.
   Form the class impression on this first pass.
2. **Ignore the `PROVISIONAL_` columns** until your `human_*` columns are filled.
   They are recorded machine estimates for later comparison, not hints.
3. Replay is allowed only to refine the two timing judgements (steps 4–5).
4. **`human_speech_end_s`** — the time (seconds, 2 dp) at which the **last
   linguistic content ends**: the end of the last word/phoneme that belongs to
   the requested utterance, i.e. where final silence, babble or looping begins.
   Judge against the requested IPA: incomplete or wrong final words mean the
   linguistic content of *this* utterance never completes.
5. **`human_pause_positions_s`** — perceived internal pauses only (not the
   final tail), as `start-end` ranges in seconds separated by `;`
   (e.g. `1.20-1.55; 3.10-3.42`). Mark a pause when you clearly hear speech stop
   and restart inside the utterance; leave empty if none.
6. **`human_class`** — exactly one of:
   - `complete` — requested utterance fully spoken; nothing linguistic after it.
   - `premature_cut` — requested content stops before completion (mid-word,
     mid-sentence, or the ending is the wrong words — put `wrong-final` in
     notes for that case; there is no separate class).
   - `late_stop_silent_tail` — content complete, then a long silence before the
     file ends (the generator stopped late).
   - `babble_tail` — after (or instead of) the intended content, garbled /
     non-linguistic vocalisation continues.
   - `repetition` — words or phrases audibly loop/repeat.
7. **`human_notes`** — anything that forced a choice (uncertainty, click at a
   splice, breath noise, wrong-final words, …). If torn between classes, pick
   the best fit and say why in notes. Do not skip rows.

Timing reference: `human_speech_end_s` is comparable to the duration column —
e.g. end ≈ duration means speech runs to the file end (cut); end ≪ duration
means a tail exists, and its character (silence vs babble vs repetition) is the
class judgement.

## How these labels will calibrate boundary_gaps thresholds

`boundary_gaps.py` (forced CTC alignment) measures inter-word gaps in seconds;
the B0/B1/B2 classes at 0.10/0.30 s are provisional edges, and the energy proxy
was reported in `REPORT.md` to capture only ~50–60% of reference internal gap
time. Your labels provide the missing human scale:

- **End-of-speech offset:** `human_speech_end_s` vs `PROVISIONAL_speech_bounds_end_s`
  and vs forced last-word end (manifest), per language/instrument → the correction
  (if any) to apply before comparing machine and human ends. Caps in this set have
  9–17 s of machine-silent tail; your class tells whether that tail is silence,
  babble or repetition, which no energy threshold can.
- **Pause edge:** perceived pauses (step 5) vs forced/proxy gaps at the same
  positions → where the B0/B1 edge should sit *on the forced scale*, and whether
  a 0.10 s edge is perceptually meaningful at all.
- **Tail threshold:** `duration − human_speech_end_s` for `complete` vs
  `late_stop_silent_tail` rows → the trailing-silence length that separates a
  natural ending from a late stop.
- **Controls:** the (unidentified) truncated and wrong-final synthetics test
  whether machine ends/gaps flag incompleteness that ears catch immediately.

24 items is a calibration *fixture*, not a population estimate: thresholds set
from it are provisional and must be re-checked on the next generation batch.
