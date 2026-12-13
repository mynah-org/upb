# Independent reviews of the release candidate `v0.2.0-preview.1` (13 December) — reconciliation

Two reviewers, read-only, on commit `0789561`: **Neon** (the decision and its claims; `PROMPT_NEON.md`,
`NEON.md`; verdict **HOLD, short — no retraining, no waiting for G2**) and **Muse** (packaging, loader,
reproducibility; `PROMPT_MUSE.md`, `MUSE.md`; six must-fix items). One reconciliation pass; no second round.

## Neon — decision and claims
| finding | class | done |
|---|---|---|
| the foundation's gated terms were not read; no weights licence, no LICENSE file | CONFIRMED | terms read (CC BY 4.0 + a prohibited-use statement, carried in the card; `DATA_LICENCES.md`). **Weights licence and LICENSE file: the owner's decision, OPEN** — the staging says "not ready" without it |
| data "verified" although the row check was open for six languages; sample texts unidentified | CONFIRMED | row check done: 7,621 FLEURS rows are train-split files of their language at the recorded hub revision; 2,583 Common Voice and 1,208 MLS rows by file name; none unidentified (`data_rows_check.json`); the 11 sample texts identified (`sample_texts_check.json`) |
| no human has listened | CONFIRMED | **OPEN: the owner's listening** of the 22 samples is a condition of the upload (`DECISION.md`) |
| trailing non-speech quoted as 1.3 s from a conditioned subset; 43 normal stops left out; 5 premature-end flags uninspected; "the speech is complete" | CONFIRMED | recomputed over all 178 normal stops: mean 1.59 s, median 1.08 s, 26 % above 2 s; the 5 flags (3 sentences) have 0.8-1.9 s of audible speech in 2.5-10 s of audio: reported as probably incomplete, not listened to; the sentence is removed |
| "everything measured on the exact file through the same code" | CONFIRMED wrong | the card names, per table, the file and the code (exact files through the loader on 12 Dec; the training checkpoint through the research evaluator on 10 and 13 Dec) |
| the audit of 13 Dec was extended to runs of 10 and 12 Dec | CONFIRMED | `DECISION.md` scopes it: audited = the generations of 13 Dec; the matched panel of 12 Dec and the table of 10 Dec are NOT audited by that tool |
| "stops reliably on six languages"; trim recommended without validation | CONFIRMED | removed; stopping is listed as the measured weakness; the trim is "not validated" |
| "supported" / "certified" too strong | CONFIRMED | "evaluated preview languages (automatic phone recognition only)" in card, manifest and report |
| incomplete attribution | CONFIRMED | corpora, foundation, links, changes made, non-endorsement in the card |
| retention "not worse" unscoped; dangling "(below)"; two floor ranges; acquisition remark as a claim | CONFIRMED | scoped to automatic phone error with the table in the card; one range with its date; the remark moved to background |
| raw-against-EMA phone error not tabulated; the two other panels are Kabyle | CONFIRMED | stated as such in the manifest and the report; the tabulation waits for the running recognition (not a condition: the selection rests on stopping) |
| parity only on 12 Kabyle-panel items; speed figures ambiguous | PARTLY | stated as it is; the staging now regenerates a Czech sample through the shipped command line; figures qualified |
| process: audit step and exact-file evaluation mismatched; missing light gates | CONFIRMED | `docs/RELEASE_PROCESS.md` steps rewritten (below) |

## Muse — packaging, loader, reproducibility
| finding | class | done |
|---|---|---|
| unknown IPA symbols generated silently although the card said "reported" | CONFIRMED DEFECT | counted in the record, warned on the command line, refused with `--strict-ipa` (checked on the staged files) |
| empty text generated | CONFIRMED DEFECT | refused |
| a voice prompt shorter than 5 s accepted silently | CONFIRMED DEFECT | under 1 s, silent or non-finite: refused; shorter than 5 s: a warning |
| default device `cuda` fails on a CPU machine | CONFIRMED DEFECT | automatic |
| no identity check of release and foundation files | CONFIRMED GAP | the loader compares them with `RELEASE.json` (tests: `tests/test_upb_tts_trim.py`) |
| a capped or empty generation exits silently | CONFIRMED GAP | warnings in the record and on stderr; the exit code stays 0 (the audio is written) |
| staging could pass without requirements, samples, or with bytecode in the tree; tested the Python API, not the command line; hashes written before the test | CONFIRMED | fails closed; runs the shipped command line; no bytecode; `SHA256SUMS` written last; listed and present samples and voices must agree |
| card example incomplete; reproduction recipe missing; bfloat16 offered and "not offered" | CONFIRMED | example with imports; recipe (CPU, float32, seed 11, same versions and CPU type); bfloat16 "exists, changes the generation, not validated" |
| encoder package imported from the script's location, not from `--release` | NOTE | by design: the shipped layout holds both; stated in the card ("shipped here") |
| a fresh environment built from `requirements.txt`; pins for numpy, soundfile, pyyaml, safetensors | NOT DONE | the staging runs in the worker's environment with the upstream package from PyPI; stated in the card ("identical bytes only with the same versions") |
| regenerate more than one sample; GPU reproduction of the CPU samples | NOT DONE | one sample regenerated per staging; stated |

## What remains before an upload (all the owner's)
1. Listen to the 22 samples. 2. Choose the weights' licence (then `releases/v0.2.0-preview.1/LICENSE` is added
and the staging re-run). 3. Approve the exact files of that last staging run.
