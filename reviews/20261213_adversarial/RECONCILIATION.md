# Adversarial reviews of 12 December 2026: reconciliation with the code, the ledger and the running experiments

Two reviewers, in sequence. **Muse Ember 1.1 Free** reviewed UPB and mynah-s2s from a cold start (four passes; its
text is kept in the runtime repository's private working notes and is not copied here). **Neon** (independent,
adversarial, read-only, CPU probes) then audited Muse's review against the three repositories and added six
findings of its own: `NEON_ADVERSARIAL_REVIEW.md` (sanitised copy: local paths removed; the original's sha256
begins `189c0a75a82e84d0`). Revisions it audited: UPB `ac2effa` … `3b4a6ee`, mynah-s2s `3a49097`, STIT `66eb14b`
with the then-unmerged branches. Verification of the corrections below by the same reviewer:
`PROMPT_VERIFY_FIXES.md` → `NEON_VERIFY_FIXES.md` (requested; dispositions follow its answer).

Status words: FIXED (on `main`, tests fail before / pass after), BRANCH (fixed on a branch that nothing runs yet),
OPEN, KNOWN (already in the ledger or the readouts, nothing new to do), DESIGN (a stated trade-off), N/A.
Nothing below is VERIFIED on a worker unless said: the workers' live checkouts are not changed while chains run.

## UPB
| id | finding | status | where |
|---|---|---|---|
| U-01 | EMA restarts at a fork; raw readouts ≠ EMA export | KNOWN (D12-20); semantics to be DEFINED before any consolidated run | `docs/SUPERVISED_TRACK.md` section 14 (EMA) |
| U-02 | revision-5 twin term damages plain twins | KNOWN (D12-16) | `FINDINGS.md` |
| U-03 | stage 2 released through a gate written before rules 2 and 4 | KNOWN | readout 30.4 item 7: stage 2 is a retention diagnostic, not a recipe |
| U-04 | revision-6 anchors do not see the flow head or the stop head | KNOWN | `docs/OBJECTIVE_R6.md` |
| U-05 | twin anchor under the null language; student-biased frame selection | DESIGN | `docs/OBJECTIVE_R6.md` section 6 |
| U-06 | joint verdicts ignore twin false alarm and coverage | **FIXED** `34ff79d` (three mandatory gates; TWIN_DAMAGED, INCONCLUSIVE) | ledger D13-13 |
| U-07 | plan thresholds unvalidated | **FIXED** `34ff79d` | D13-13 (closes the open part of D13-01) |
| U-08 | resume does not verify the manifests | **BRANCH** `trainer-rev7` `25ccef3` (the tokenizer part: N/A for this encoder) | D13-14 |
| U-09 | stopping regresses; no refit run | KNOWN, restated | readout 31.4 item 3; `reviews/20261213_eos/` |
| U-10 | constant rate, encoder at 20× | KNOWN (D12-21) | — |
| U-11 | interaction dropout without rescale | DESIGN (measured about 1 %) | — |
| U-12 | shuffled control defective | KNOWN (NDR-01) | `FINDINGS.md` |
| U-13 | evaluator and scorer live on the workers; specifications on the workers | KNOWN (D12-08, D13-11); specifications FIXED `b8ecccc` | `reviews/20261212_nc1/specs/` |
| U-14 | plain-z twin panel underpowered (24 tokens) | KNOWN, and now gated: the verdict tool needs a twin gate, the 24-token bar stays low-power (stated) | D13-13 |
| U-15 | the twin term also brings targeted draws | KNOWN | readout 31.4 item 1 |
| U-16 | promotion gates let an uncalibrated language or a missing identity measure pass "stated on the card" | **OPEN** — to be rewritten before any promotion | D13-18; `docs/SUPERVISED_TRACK.md` section 14 |
| U-17 | twin pairs parsed loosely | **BRANCH** `25ccef3` | D13-14 |
| U-18 | an excluded segment with a length mark excludes nothing | **BRANCH** `25ccef3`: an item without the mark excludes every length (as every past holdout relied on), an item with it exactly the long segment | D13-14 |
| U-19 | three consonants in one segment drop the middle one | DESIGN (malformed segments only) | — |
| U-20, N-5 | NaN arguments switch a term off silently | **BRANCH** `25ccef3` (every float argument must be finite) | D13-14 |
| U-21 | pre-publication checker escapes | KNOWN; the tool stays uncommitted and advisory | `reviews/20261213_prepublish/` |
| U-22 | a directory already present is taken as verified | **FIXED** `0e01ed4` | D13-15 |
| U-23 | the default donor set is never verified; its record has no manifest hash | **FIXED** `a80ed93` (`standalone/receipts/kab_default.json`, hashes identical on both workers) | D13-16 |
| U-24 | the gate's source pin covers `upbn/` only (not the data-preparation code under the CPE root; sourceless bytecode) | **OPEN**: the pinned list defines a stage; it changes with the trainer-revision-7 stage, not before | D13-17, D13-03 |
| U-25 | abbreviations `--save`, `--resu` invisible to the launcher | **FIXED** `a80ed93` | D13-16 |
| U-26 | dose builder report incomplete, negative hours | FIXED earlier (`ac2effa`, `6df6d24`) | D13-06 |
| U-27 | keeper budget fingerprint | FIXED earlier (`9469913` …) | `reviews/20261213_keeper/` |
| U-28 | no matched comparison of the structured encoder with an atomic encoder and the legacy tokenizer | **OPEN, designed not launched** | `docs/SUPERVISED_TRACK.md` section 15 |
| N-1 | the modifier added before the front normalisation compresses the base | **HYPOTHESIS under test on trained checkpoints** (`experiments/r9/next/front_norm_probe.py`, CPU; the review measured an initialised encoder) | D13-19; readout section 33 when read |
| N-2 | stop loss: 50:1 to 186:1 class imbalance, prior shift with long rows; one summed telemetry value | **OPEN** (read by the reviewer in `objective3.py` / `train.py`; not re-derived here): separate positive / negative logging in trainer revision 7, no class weight without a calibrated experiment | D13-20 |
| N-3 | `main` imported a STIT module that existed on an unmerged branch | **FIXED**: STIT `main` = `fac6630` (published); UPB tests pass from fresh clones of both | D13-21 |
| N-4 | identity threshold takes the left end of a flat optimum | **OPEN** (STIT `stit.identity`; the UPB rule that produced the published counts is NOT changed: a change is a new version) | D13-22 |

## mynah-s2s (branch `fix/adversarial-review-2026-12`, not merged until its verification returns)
| id | finding | status |
|---|---|---|
| M-01, N-6 | manifest readers fail open; a JSON list crashes one of them; an empty language list allows every language | **BRANCH** `252410b`: present-but-unreadable is an error; an absent manifest and an absent language list keep their released meaning |
| M-01 (rest), M-02 | the freeze takes tables and stress as unchecked flags; the manifest is not a complete front-end contract (backend per language, espeak version, table and lexicon hashes) | **OPEN** — a contract change for FUTURE freezes; released manifests are not rewritten |
| M-03 | the recipe skips existing label files without keying them on tables, flags, espeak version | **OPEN** |
| M-04 | training labels of a v2 profile through the recipe differ from v2 serving on compound tokens | **OPEN** (future v2 trainings only; v1 models unaffected) |
| M-05 | v2 word splitting also applies to espeak languages, against the documentation | **OPEN** — decide: restrict it, or document and test it; no silent change |
| M-06 | opposite number policies; digits dropped by the v2 rule front end | **OPEN**, Medium: the engine's normaliser expands digits for 86 languages before the talker (reviewer's probe); direct callers and the lexicon builder are affected |
| M-07 | one G2P for the sample sentences of every language; minimum-error reference matching | **OPEN** |
| M-08 | the rewrites path of the comparison tool crashes | **BRANCH** `8eedf50` |
| M-09 | a word without a syllable keeps its stress marks | **BRANCH** `8eedf50` |
| M-10 | an unknown table version read as v1 by the word splitter | **BRANCH** `8eedf50` |
| M-11 | the v1 backends dictionary is returned by reference; counters without a lock | **OPEN** (Low) |
| M-12 | tool-LoRA: unseeded init, no evaluation before the merge, data version drift, held-out languages in the flows | **OPEN** |
| M-13 | evaluation methodology (test-set checkpoint selection, aligner = scorer, small n) | KNOWN in part; to be stated in the lab README |
| M-14 | an untracked collector script with a literal home path and unchecked transfers | not committed; must not be as it is |
| M-15 | CI does not run on changes under the phoneme lab | **BRANCH** `e991858` |

## Historical evidence (the reviewers' assessment, adopted)
No blanket rerun. Held-out marking results stand within their scope; the shuffled control stays invalid as a
single-factor control; revision 3-5 arms are limited but useful; the plain supervised arms stand for RAW weights
and support neither a promotion nor "exposure explains the gap"; the French round stands on its locked manifests.
The verdicts of cycle NC1 were computed by counts and READ beside the twin and coverage numbers: they are not
recomputed with the gated tool (no gates were pre-registered for them); from now on no automatic joint verdict is
used without its gates, and stage 2 of revision 6 and `K0Lb` are read by hand beside real speech (readout 31.4).

## After two verification rounds by the same reviewer (`NEON_VERIFY_FIXES.md`, `NEON_VERIFY_FIXES_2.md`)
The first verification refused three of five parts; each of its findings was reproduced and applied. One of them
was a regression of my own first correction: the talker reports an EMPTY list for a folder that declares no
languages, so the stricter check would have refused every legacy model folder (caught before it was merged).
| part | second verdict | state now |
|---|---|---|
| A — verdict tool | GO WITH CHANGES | changes applied (`1b8a39b`): PATCHED on `main`, not yet used on a real readout |
| B — transfer helper | GO WITH CHANGES | changes applied (`1b8a39b`): PATCHED on `main`, not deployed |
| C — launcher | GO WITH CHANGES | changes applied (`1b8a39b`); the default receipt's hashes equal the manifests on both workers (checked 2026-12-12): PATCHED on `main`, not deployed |
| E — runtime repository | GO WITH CHANGES | changes applied; merged and published: mynah-s2s `main` = `f50d10b` (M-01 in part, M-08, M-09, M-10, M-15, N-6) |
| D — trainer branch `trainer-rev7` | **NO-GO** | stays a branch that nothing runs |
**What D still needs before it can be a pinned trainer revision** (the reviewer's list, accepted): (1) quantity
marks handled after Unicode decomposition (a precomposed short vowel hides its breve) and the pure tests rewritten
against the REAL segmenter, not a stand-in; (2) exact-length matching on a canonical form, so that a length mark
before or after a tie bar or a secondary articulation is the same segment; (3) gemination written as a doubled
segment, within a word or across a boundary: either a corpus-level invariant that is checked, or matching on token
sequences; (4) an item must parse as a real segment (no punctuation, unknown symbol, dangling tie, lone mark,
stress); (5) the short-only form recorded as written, a non-object role record refused, tests for the pair parser;
(6) the torch tests and a 6-step smoke on a worker, the new module in the pinned source list — together with the
separate logging of the positive and negative stop loss and the pin of the data-preparation code.
Until then the exclusion of revision 6 is what runs: an unmarked item excludes every length, an item with a length
mark excludes nothing (ledger D13-14) — no holdout so far used a length-marked item.
