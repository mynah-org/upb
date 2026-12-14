# UPB historical memory (index)

Written on 2026-12-14. Purpose: no important scientific or technical knowledge of the project should exist only
in an agent's session history or private notes. This folder holds what was NOT already in the standalone UPB
repository, and a map to what was.

It does not replace `STATE.md` (live state), `PLAN.md` (current plan and mission), `FINDINGS.md` (accepted
findings) or the records in `docs/history/` (kept as written). When this folder and a current document
disagree about the present, the current document wins; when they disagree about the past, check the evidence
named here.

## Evidence labels used in this folder

| label | meaning |
|---|---|
| **VERIFIED 2026-12-14** | checked on that day against files, hashes or directories (workers, repositories) |
| **RECORDED** | stated by a document, receipt or log that was read while writing; not re-executed |
| **RECALLED** | remembered from the campaign or from session summaries; NOT re-checked — treat as a lead |
| **HYPOTHESIS** | an explanation or idea never tested |
| **WITHDRAWN** | a result or conclusion that was later retracted; kept so nobody rediscovers it as new |

## Files

| file | read it when |
|---|---|
| `01_TIMELINE.md` | you need the order of events from the first phoneme experiment (20 November 2026) to the G1 handover (14 December), with the document that records each period |
| `02_PRE_UPB_PHONEME_LINE.md` | you meet EU14, AFR7, Mixed21, Mixed23, R2, R2h, B2, s9, a6, "frontend 2", the 4006-piece tokenizer, the language-embedding experiment B, F1, capability packs — the November line UPB grew out of |
| `03_DATA_LINEAGE.md` | you need a dataset: sources, licences, preparation pipeline, G2P tables, manifests, pools, where they are on the workers, hashes, and which manifest is the right one to join against |
| `04_MODELS_TRAINERS_REPRESENTATIONS.md` | you need to know which trainer, encoder or phonetic representation a result belongs to, and how the three UPB generations differ |
| `05_EXPERIMENTS_AND_IDEAS_NOT_IN_THE_REGISTRY.md` | you are about to propose an experiment or idea: what was tried before 29 November, what failed for a methodological reason, what was never run |
| `06_OPERATIONS_AND_TRAPS.md` | you operate the workers: directory generations, queue generations, environments, incidents and the rule each left behind |
| `07_STIT_AND_REPOSITORIES.md` | you wonder where a piece of history lives: STIT's evolution, branches and worktrees of the three repositories, private note folders, session archives |
| `08_OWNER_DECISIONS.md` | you need a decision and its reason, in date order |

## Where the rest already is (do not duplicate)

| question | document |
|---|---|
| mission, current programme, research synthesis | `PLAN.md` sections 0 and 13 |
| live state, handover checklist | `STATE.md` |
| accepted, limited and withdrawn findings | `FINDINGS.md`; older log `docs/history/FINDINGS_LOG.md` |
| model genealogy, classes, registry | `docs/GENEALOGY_AND_RELEASE_ROADMAP.md`, `docs/MODEL_REGISTRY.md`, `docs/RELEASE_REGISTRY.md` |
| experiments from 28 November on | `EXPERIMENTS.md`, `EXPERIMENTS.jsonl`, `docs/history/NEXT_LOG.md` (4,090 lines, dated sections), `docs/history/STATE_LOG.md` |
| ideas tested, rejected, never run (state of 4-11 December) | `docs/IDEA_INVENTORY.md` |
| procedures | `docs/ACQUISITION_PLAYBOOK.md`, `docs/EOS_PLAYBOOK.md`, `docs/DONOR_ATLAS.md`, `docs/STANDALONE.md` |
| traps | `docs/pitfalls.md` (this folder's file 06 adds the earlier ones) |
| the G1 training pool, row by row | `reviews/20261214_prosody/G1_EXACT_SOURCE_JOIN.md` |
| licences of the G1 data | `releases/v0.2.0-preview.1/DATA_LICENCES.md` |
| what was consolidated from the runtime repository on 13 December | `reviews/20261213_mynah_s2s_audit/REPORT.md` |
| original commit ids cited by old records | `docs/provenance/COMMIT_MAP_20261211.tsv` |

## Sources consulted to write this folder

- This repository: the documents above, `docs/history/`, `reviews/`.
- The runtime repository (`mynah-s2s`, sibling checkout): branch `phon-v2` at `50dbbc6`, file
  `docs/phoneme-tts-training.md` (1,776 lines: the permanent training record of the phoneme line — read it with
  `git show phon-v2:docs/phoneme-tts-training.md`); its private, untracked work folder `.work/` (plans, the
  28 November handoff and capability audit, review reports); the frozen nested UPB checkout `research/upb` at
  original commit `4a88d03`.
- The STIT repository (`mynah-stit`) and its two worktrees: history and documents.
- The coordinating agent's persistent notes (51 short files) and four session archives of the development
  machine (14 November - 14 December 2026). These are local to the owner's machine and are not part of any
  repository; file 07 says what they are and what was extracted.
- The two workers, read-only: directory listings and hashes (file 03).

Not consulted, stated: the archive repository `mynah-s2s-lab` (earlier research on other models); the session
archives before 14 November (other workstreams); the full text of the session archives (only the owner's
messages and the notes were mined, by keyword — a fact present only in an agent's intermediate output may
still be missing).
