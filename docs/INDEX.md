# Documentation index (read only what the task needs)

| file | read it when |
|---|---|
| `objectives.md` | you need the scientific objective, the hypotheses and what would decide each |
| `architecture.md` | you touch the encoder, the feature schema or the checkpoint format |
| `training.md` | you prepare or read a training / acquisition run |
| `evaluation.md` | you read or build a measurement (probes, gates, STIT, calibration) |
| `EVIDENCE_LEVELS.md` | you decide whether work is exploratory, confirmatory, or publishable/release-quality |
| `testing.md` | you run tests, validate code on real checkpoints or reproduce a readout |
| `dgx.md` | you touch the lab machines: queues, budget, recovery, storage |
| `reproducibility.md` | you need checkpoint genealogy, provenance, pinned revisions, what is not in git |
| `agent-workflow.md` | you start or end a session, call an independent reviewer, or change the ledger |
| `coordinator.md` | you work on running research without the development machine |
| `boundaries.md` | you wonder which repository owns a piece of code, or what UPB still takes from outside |
| `storage.md` | a disk is filling, or you are about to release work that writes checkpoints |
| `GENEALOGY_AND_RELEASE_ROADMAP.md` | which model is an anchor, a release or an experiment; what a release needs; what legacy weights may be retired |
| `MODEL_REGISTRY.md` | you need a checkpoint: which one, where it is, what class and status it has |
| `STANDALONE.md` | you are about to launch anything on a worker from this checkout |
| `SUPERVISED_TRACK.md` | you work on Track S: supervised expansion with replay, data budgets, replay bank, promotion gates (the line that produces usable models) |
| `NEXT_CYCLE.md` | you work on Track C: compositionality experiments (cycle NC1 and its rules) |
| `OBJECTIVE_R6.md` | you touch the twin / contrast objective (revision 6 proposal, review, staged pilot) |
| `pitfalls.md` | something behaves strangely: known traps, with the incident behind each |
| `ACQUISITION_PLAYBOOK.md`, `EOS_PLAYBOOK.md`, `DONOR_ATLAS.md` | procedure for an acquisition, a stopping problem, donor choice |
| `IDEA_INVENTORY.md` | which ideas were tested, rejected, invalidated or never run (with the reason) |
| `STIT_CAPABILITY_MATRIX.md` | which measurement exists for which contrast and how well it is calibrated |
| `PROSODY_AND_DURATION.md` | pauses, boundaries, duration, tempo, stress, completeness and EOS research line |
| `provenance/` | manifests of what stays outside git |
| `history/` | earlier long-form state, plans, findings log and handoffs (records; do not rewrite) |
| `history/memory/` | **historical memory**: what happened before this repository existed and what was only in private notes or session archives — timeline, the November phoneme line, data lineage, model and trainer generations, unregistered experiments and ideas, worker incidents, STIT and repository map, the owner's decisions (start at its `README.md`) |

Dated work lives under `reviews/<date>_<topic>/`: reviews with their prompts, readouts, plans. Latest:
`reviews/20261211_afternoon/` (`TONIGHT_PLAN.md`, `LEDGER_TRIAGE.md`, three review rounds),
`reviews/20261211_gap_cycle/` (`VALIDATION_RUNBOOK.md`, `NDR01_SHUFFLED_CONTROL.md`),
`reviews/20261211_morning/` (campaign report sources), `reviews/20261210_neon_r3_audit/` (ledger).
Historical records keep the paths of the checkout they were written in (`research/upb/...`, worker paths): read
them relative to this repository's root; they are not rewritten.

The cross-repository consolidation audit is `reviews/20261213_mynah_s2s_audit/REPORT.md`. It records the frozen
legacy UPB checkout, the adjacent runtime boundary, completed work recovered from local worktrees, and the
unfinished work orders that must not be mistaken for findings.

## Model family, releases and the three projects (2026-12-12)
- `MODEL_CAPABILITY.md` — what the current models can do as TTS models (kept apart from the composition research).
- `RELEASE_POLICY.md`, `RELEASE_REGISTRY.md` — artifact classes, versioning, gates; what is public and what is prepared.
- `ECOSYSTEM.md` — what UPB, STIT and mynah-s2s own and their interfaces.
- `NEXT_CYCLE.md` — the running cycle (NC1) with its rules.
