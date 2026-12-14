# STIT, the three repositories, and where history physically lives

Ownership boundaries are in `docs/ECOSYSTEM.md` and `docs/boundaries.md`; installed revisions in `docs/PINS.md`.
This file records how STIT came to be, which branches and folders of the three repositories hold history, and
what exists only on the owner's development machine. Branch and worktree listings VERIFIED 2026-12-14; the
rest RECORDED.

## 1. STIT (Speech Training Integrity Toolkit): evolution

STIT is an independent, model-agnostic toolkit (CPU, numpy and soundfile at its core). It is not a UPB
evaluator; UPB is its most demanding user. Its history, from its own log:

| date | step | why |
|---|---|---|
| 25-26 Nov | first checks extracted from the phoneme line: manifest and audio integrity ("latents listed, audio missing" = FAIL), trailing and internal silence, alignment end bias, EOS-target trailing silence, distribution shift, phoneme coverage, baseline-against-candidate gates where NOT MEASURED blocks like FAIL | the invalid mixed run of 25 November and the stopping failures of 26 November |
| 26-27 Nov | effective-supervision and accounting commands, paired tests (McNemar, permutation wrong-label control), recogniser token matching, an EOS-recovery case study | the EOS root-cause work |
| 28 Nov | release 0.1.0 prepared (clean-install blockers fixed, CI); phonetic round-trip research merged as experimental modules | — |
| 3 Dec | consolidation of branches onto `integration/2026-12`; training-job preflight; refusal of conclusions from uncalibrated evaluators; regression gates and cases documented | owner: stop building one evaluator per project |
| 4 Dec | speech-boundary estimates independent of level, content-aware hybrid boundaries, EOS calibration and twin confusion in the adaptation gate; acquisition recipes documented; **revision `986d853` pinned** for the R9 campaign | the prompt contract defect; the STIT-first measurement policy |
| 5 Dec | evaluator provenance rules | — |
| 9 Dec | evaluator independence check, phonetic feature predicates, back-end roadmap; first calibrations of external phone recognisers, one reading WITHDRAWN (per-utterance inventory cells of one back end are not contrast evidence) | the single recogniser cannot measure clicks, aspiration, length, and was found circular for a training run that used the same checkpoint as SSL teacher |
| 10 Dec | loss-audit checks, three permanent cases | the trainer reviews |
| 12 Dec | budgeted coverage selection, selection profiles, the toolkit's general scope stated | dataset selection as weighted coverage |
| 13 Dec | paired population bounds on attempted units; dataset receipt work | three local commits on `feature/dataset-receipt`, not merged, not installed — the pending work listed in `STATE.md` |

Policies that bind UPB (owner, 1 and 4 December; text in `AGENTS.md`): inventory STIT before writing any
diagnostic; a newly found defect becomes a STIT case; an evaluator without a validated cell for the language and
contrast makes a gate INCONCLUSIVE; the STIT revision is pinned per worker and recorded per job; a metric change
is a new version and old verdicts stand; recogniser agreement is not correctness; keep an independent back end
for any training that uses an SSL model.

Candidate external components the owner asked to track (9 December; list, licences and coverage matrix in STIT's
`docs/research/phonetic-backends.md`, branch `research/phonetic-backends`): several universal phone recognisers,
two forced aligners, a phonetics toolkit, an acoustic feature extractor, an articulatory coder, an evaluation
suite, and the cached multilingual recogniser and SSL models. Code, weights and data licences are tracked
separately there.

## 2. Dependencies between the three repositories

```
mynah-s2s (runtime: serving, streaming, duplex; phoneme lab labs/phoneme_tts on its own branches)
   ├─ produced the data pipeline, G2P tables and Mixed manifests UPB's pools descend from   (file 03)
   └─ may serve a UPB model through an explicit, versioned interface only
STIT (analysis, calibration, integrity, receipts)
   └─ measures for UPB; UPB never copies its implementations
UPB (representation learning, training, checkpoints, releases, this history)
```

No implicit cross-repository execution: a worker runs pinned copies. UPB still contains, as EVIDENCE copies
under `reviews/**/evidence/`, scripts of the other two as they ran at the time (`THIRD_PARTY.md`).

## 3. Where history lives in each repository

**UPB (this repository)** — branches: `main`; `trainer-rev8a` (pushed, not deployed); `r6-objective`;
`trainer-rev7`; `archive/upb-dual-dgx-research-20261129`; local `measures-20261213`, `readouts-20261214` (each
with a worktree beside the checkout). Old records cite ORIGINAL commit ids: translate with
`docs/provenance/COMMIT_MAP_20261211.tsv`.

**Runtime repository (`mynah-s2s`)** — history relevant to UPB is on branches, not on `main`:

| branch | holds |
|---|---|
| `phon-v2` (`50dbbc6`) | the phoneme lab and `docs/phoneme-tts-training.md`, `phoneme-tts-eos.md`, `phoneme-aware-training-research.md` |
| `lang-emb-serving` | serving side of the language-embedding experiment (sidecar file, fail-closed loading) |
| `g2p-tables-relabel` | the owner's MIT rule tables with the fixes of 4 December |
| `phon-p4-measure`, `lab-lexdiag` | measurement and lexical-diagnostic lab work of late November |
| `docs/upb`, `docs/upb-standalone`, `docs/ecosystem`, `docs/stit-first`, `docs/tracks` | documentation branches written during the migration |
| untracked `research/upb/` | the frozen nested UPB checkout at original commit `4a88d03`: the unfiltered archive (with generated audio and small checkpoints that the public history does not carry). Do not commit there, do not delete it |

**STIT (`mynah-stit`)** — branches: `main` (published), `integration/2026-12` (the pinned line, worktree),
`feature/dataset-receipt` (worktree, pending), `research/phonetic-backends`, `research/phonetic-roundtrip`,
`research/versa-adapter`, `analysis/identity-accounting`, `release/v0.1.0`, `mvp`. Its own documents
(`docs/failure-modes.md`, `case-study-*.md`, `cases.md`, `regression.md`, `validation.md`) are the place for
measurement history.

## 4. What exists only on the owner's development machine

None of this is in any repository. It was mined for this folder; the originals stay where they are.

| what | content | extracted into |
|---|---|---|
| runtime repository's private work folder (`.work/`, never pushed) | plans and logs of the phoneme line (`PLAN-v3-2026-11-24.md`, 1,448 lines of stage-by-stage results), the 28 November handoff, the training audit against the previous models, G2P atlas, the capability audit and about a hundred dated review reports with their prompts (`.work/reviews/`), the takeover folder, the capability-pack workspace, a private runbook of machines and gates | files 02, 03, 05, 06 |
| a bundle of the unfiltered UPB history | `upb-unfiltered-20261211.bundle` beside the checkouts | `docs/reproducibility.md` |
| the coordinating agent's persistent notes | 51 short rule and pointer files (working rules, incidents, locations) | files 06, 08; the rules that apply to UPB are already in `AGENTS.md` |
| session archives of the agent tool | four files, 14 November - 14 December, about 500 MB of transcripts | the owner's messages were read by keyword for files 01, 05, 08; agents' intermediate outputs were not read in full |
| owner-facing artefacts | listening packs, two PDF reports (the research report of 9-11 December; the "Data Provenance, Model Lineage and Reproducibility" addendum of 4 December) | report sources: `reviews/20261211_morning/report/`, `reviews/20261205_report_update/` |

If the development machine were lost, what would be gone and is NOT reconstructible from the repositories:
the stage-by-stage evaluation tables of the Mixed21 arms beyond what the training record summarises, the review
reports of 26-28 November, and the unfiltered history bundle. The owner may want an off-machine copy of
`.work/reviews/`, `.work/PLAN-v3-2026-11-24.md` and the bundle; that is the owner's decision (private
material, some of it with dataset text).

## 5. Agents and reviewers (for reading old records)

Records name agents by product name. Roles, not identities, matter: a coordinating agent (changed on
30 November, 5 December, 9 December and 13 December), implementing agents, and independent reviewers called
through command-line tools with the prompt stored beside each report. Rules that survived every change
(`docs/agent-workflow.md`, `docs/REVIEW_POLICY.md`): a reviewer gets code and raw evidence, not summaries;
reviewer agreement is not validation — each accepted point is re-checked in code or numbers; reviews are stored
with their prompts; a reviewer never modifies a repository, launches a job or decides a promotion.
