# Data properties and training outcomes (Track S; one row per trained subset, filled as readouts arrive)

Purpose: learn which properties of a selected dataset predict acquisition. Properties are computed by STIT
(`stit.select.describe`, commit recorded) BEFORE training; outcomes are copied from the readouts, never estimated.
A row without an outcome is a run that has not been read yet. Rules of each run: `docs/SUPERVISED_TRACK.md`.

| run | language | corpus (licence) | selection | unique hours | rows | readers | contexts ≥ 1 / ≥ 5 / ≥ 10 | phones ≥ 5 | median row (s) | steps × new rows per step | passes | error rate − real floor at 500 / 1,000 steps | parent languages degraded | generations at the cap (new language; parents) | STIT commit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `FS0` | fr | — (replay only) | — | 0 | 0 | 0 | — | — | — | 1,000 × 0 | 0 | pending | pending | pending | — |
| `FR1` | fr | Multilingual LibriSpeech (CC BY 4.0) | random, one draw per reader | 0.97 | 238 | 24 | 1,145 / 629 / 473 | 53 | 14.7 | 1,000 × 4 | 16.8 | pending | pending | pending | `5883062` |
| `FP1` | fr | same | phone + context coverage, rarity weights, same readers / cap / seconds | 0.97 | 235 | 24 | 1,433 / 659 / 481 | 64 | 14.8 | 1,000 × 4 | 17.0 | pending | pending | pending | `5883062` |
| `FR3` | fr | same | random (contains `R1`) | 2.92 | 722 | 72 | 1,437 / 849 / 685 | 62 | 14.4 | 1,000 × 4 | 5.5 | pending | pending | pending | `5883062` |
| `FR1b`, `FP1b` | fr | same | second training seed of `FR1`, `FP1` | as above | | | | | | | | pending | pending | pending | `5883062` |
| `K0` | kab | Common Voice Kabyle (CC0) | first 3,000 rows of the campaign's donor set | about 3 (not measured) | 3,000 | not recorded | not computed | — | — | 1,000 × 4 | 1.3 | pending (identity rules, not error rate) | pending | pending | — |
