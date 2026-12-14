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

## Reproducibility of the subsets (policy since 2026-12-12; `AGENTS.md` → `docs/reproducibility.md`)
**Historical limitation, stated and not repaired.** The French subsets of the first round (`R1`, `P1`, `R3`,
`P3`, `eval`, `dev`; built 2026-12-12 17:27 UTC, selector version 1) CANNOT be rebuilt: a rebuild on the same
source file (same hash), seed and hours with the builder as it is now gives other evaluation readers (2 of 100
evaluation rows shared) and other subsets. The builder was corrected between the build and the rebuild (code
review of 13 December: prompts, path filter, single-row readers), and neither its revision nor the exact command
line was recorded in `REPORT.json`. What IS preserved: the six manifests themselves with their SHA-256 in
`REPORT.json`, byte-identical on both workers (checked 2026-12-12), and the donor receipts of the arms trained on
them. Every result of the French round refers to THOSE files. A rebuilt subset is a different dataset: it is never
substituted for them, and a comparison that needs "the same hour" uses the preserved manifest.

### Permanent contract pointer

The complete Dataset Reproducibility Contract—receipt layers, required fields, incremental deltas, rights matrix,
historical exceptions, two-build equality and clean-room gates—is specified in `docs/reproducibility.md` and bound
by `AGENTS.md`. This file records only Track-S subset outcomes and any dataset-specific receipt or limitation; it
does not restate the contract. `G1-original`, `G1-recovered` and `G1-enhanced` remain separate identities.

**From the next build on** `experiments/s1/build_dose.py` writes `RECEIPT.json` (STIT `stit.receipt`, schema
`stit.dataset-receipt/1`): the builder and the toolkit by hash, the source by hash, the complete configuration, the
seed, the ordering rules, reader splits and exclusions, the selection objective, the exact command line, the hash
of every output, the licence record. `stit.receipt.check` re-hashes a build; two builds of one construction must
compare equal (`stit.receipt.same_build`; `tests/test_build_dose_rebuild.py`). A training run names the receipt of
its subset beside its donor receipt.
