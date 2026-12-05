# UPB report update brief — 5 December 2026

This is a publication-ready source brief for the next revision of the private UPB report. The 2 December PDF remains
the historical second edition; it is not overwritten here. Integrate this brief into the existing HTML source, render a
new PDF, and perform the PDF skill's visual QA only after the owner approves the revision.

## Executive-summary changes

- Keep the acquisition claim **NEGATIVE so far**: no experiment has yet shown a genuinely new sound transferred to
  unseen words and speakers.
- Add the piece-level intervention result as a separate **SUPPORTED learning-contribution** result, not as evidence of
  universal acquisition: A20P held `dh` on−off is CC +.1475 [.1112, .1859] over 274 complete items and MF +.1438
  [.1095, .1824]; the held `z` positive control is +.3071 [.2250, .3870]. The salvage-plus-ceiling artifact has
  3,488 merged records and verified 3/3 ceiling identity parity.
- State that the B10 policy run completed its GPU generation with 2,040/2,040 clips and 3/3 parity in both B11 and base
  policy paths. Its full detached readout is a preregistered `FAIL`, not a technical failure: selected `b11+raw/j2/f6`
  had confirm early-failure delta 0.0 [0.0, 0.0] over 42 items, legacy PER delta 0.0 [0.0, 0.0] over 15, and zero
  Tamil CC/MF contrast deltas on 27/36 marked items. Preserve the original relative-path run as `INCONCLUSIVE`.
- Keep G2P-CROSS explicitly diagnostic. The new-trained checkpoint is harmed for Swahili/Amharic under either label
  set while serving new labels is harmless (E4 approximately zero); this is not evidence that either frontend is
  acoustically correct.

## Evaluator and calibration note

The Tamil real-speech calibration is cell-specific and must be stated in the limitations/measurement section:

| contrast | validated cells | rejected cells |
|---|---|---|
| ɖ|d | pooled, medial | final not tested |
| ɻ|r | pooled, medial, final | initial not tested |
| ʈ|t | pooled, medial | final/initial not tested |
| ɭ|l | final | pooled, medial |
| ɳ|n | none | pooled, medial, final |

These are real-speech evaluator calibration results, not synthetic model results. Any later Tamil readout must use
only the validated cells and retain the untested/rejected cells as `NOT_MEASURED` or `INCONCLUSIVE`.

## Frontend and provenance addendum

- v2 G2P remains a development frontend; no released model uses it and no historical checkpoint's provenance changes.
- The independent implementation now has an opt-in Swahili penultimate-stress postprocessor that treats a syllabic
  nasal as a possible nucleus. The ordinary v2 training path remains stress-free unless `keep_stress` is requested.
- Amharic now has a conservative sixth-order postprocessor and one reviewed lexical exception. Internal `C` versus
  `Cɨ` cases not resolved by a lexical/context rule remain unresolved; the frontend does not claim general spelling-only
  disambiguation.
- The v2 test suite is 826 passed. STIT `phonemes` on the actual overnight NEW valid manifest is structurally usable
  but returns WARNING: 148 rows are non-NFC and two Hausa `j̰` labels use tokenizer byte fallback. This is an
  operational compatibility warning, not acoustic or linguistic validation.
- The recovered matched campaign is revision-specific: `zu`, `xh` and `lg` pass the CER non-inferiority gate;
  `sn`, `rw`, `ha`, `sw` and `am` are inconclusive; `yo` fails the preregistered duration gate. Current SW/AM
  postprocessors were added after that run and are not validated by it. See `G2P_COMPATIBILITY_MATRIX.md`.
- Historical labels, model checkpoints and external reference G2Ps remain historical measurement inputs. New rules are
  independently authored and versioned separately; no claim of copied-table independence or dataset relicensing is made.

## Required source/provenance edits before PDF rendering

1. Change the report date and revision number now that the full B10 readout is available, but retain the 2 December PDF
   as the historical second edition.
2. Add the A20P artifact IDs, preregistration reference and exact readout denominators to the results table.
3. Add a lineage table distinguishing historical Mixed23/UPB checkpoints, v2 candidate labels, and the independent G2P
   implementation.
4. Preserve all old verdicts; label newly rescored measurements as scorer-v2 re-readings.
5. Add the STIT version, command family and calibration limitations to the methods appendix.
6. Re-render all pages and inspect tables, IPA glyphs, headers, footers and page breaks before delivery. No public upload,
   checkpoint replacement or release is authorized by this brief.
