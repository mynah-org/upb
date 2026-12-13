# UPB consolidation audit of the adjacent `mynah-s2s` workspace

Audit date: 2026-12-13/14. This is a read-only audit of the adjacent runtime
workspace and of the frozen nested UPB checkout. The audit did not edit either
checkout, did not stop any process, did not run training or generation, and did
not upload or publish anything.

## Evidence cut and method

The audit was performed from the standalone UPB checkout. The final local
evidence cut was:

| source | revision / state | interpretation |
|---|---|---|
| standalone UPB | `main` at `1327d02` when this report was prepared | current source of truth; the 14 December readouts are included on `main` |
| adjacent `mynah-s2s` root | `f50d10b`; untracked `onboarding/`, `research/` and `scripts/runtime_collector.py` were preserved | runtime repository plus a local legacy archive/work area |
| nested `mynah-s2s/research/upb` | frozen nested repository at `4a88d03`, with extensive untracked legacy material | historical UPB checkout; not modified |
| standalone worktrees | `readouts-20261214` completed; `measures-20261213` completed but separate; `trainer-rev8a` incomplete | active or provisional work was not silently merged |

I read the repository instructions, current state/plan/findings, model
genealogy, ecosystem boundaries, dated reviews, the legacy UPB top-level
documents, the nested review tree, current `.work` work orders and their
reports, and the runtime-facing phoneme-TTS documentation. I also compared the
legacy review-file inventory with the standalone review inventory. The only
legacy-only files found by that comparison were ignored Python bytecode files.

## Repository boundary

The ownership boundary is clear and already documented in
`docs/ECOSYSTEM.md`:

| repository | belongs there | not consolidated into UPB |
|---|---|---|
| UPB | phonetic representation, acquisition and training, checkpoints, model genealogy, promotion and release evidence | — |
| STIT | reusable speech analysis, calibration, integrity, dataset receipts, identity/modifier and completion measurements | reusable evaluator implementations should move there rather than be copied into UPB |
| `mynah-s2s` | runtime integration, streaming, serving, performance, duplex S2S and web/UI work | runtime plans, serving code, runtime checkpoints and the phoneme-TTS lab line |

The `mynah-s2s` root `README.md`, `AGENTS.md`, `PLAN.md` and
`docs/related-projects.md` consistently describe this boundary. The
`labs/phoneme_tts/` line is a separate Pocket TTS phoneme-serving/training
line: EU14/African model recipes, G2P tables and runtime evaluation. It is
relevant as an interface and compatibility reference, but it is not the UPB
research programme. Its African v1/v2 tables are explicitly described as
historical/candidate runtime frontend material, not as a current UPB-native
checkpoint or a proof of phonetic composition.

The old executable Xhosa/Shona onboarding under `mynah-s2s/onboarding/` and
the old runtime research sources under `.work/research-src/` are likewise
historical/runtime material. They were not copied into UPB. Copying them would
blur the ownership boundary and create duplicate implementations or stale
research paths.

## What was already consolidated

The nested repository is explicitly marked as moved to the standalone UPB
repository by `research/upb/MOVED_TO_STANDALONE_REPOSITORY.md`. The audit
confirmed that its UPB knowledge is already represented as follows:

| legacy source family | current standalone location |
|---|---|
| acquisition, donor, EOS, idea and STIT playbooks | `docs/ACQUISITION_PLAYBOOK.md`, `docs/DONOR_ATLAS.md`, `docs/EOS_PLAYBOOK.md`, `docs/IDEA_INVENTORY.md`, `docs/STIT_CAPABILITY_MATRIX.md` |
| old plans, roadmaps, integration plans and handoffs | `docs/history/` as historical records; current decisions are in `PLAN.md` and `STATE.md` |
| old `FINDINGS.md`, `EXPERIMENTS.md`, `STATE.md`, `PLAN.md`, `NEXT.md` | current `FINDINGS.md`, `EXPERIMENTS.md`, `STATE.md`, `PLAN.md`; the legacy next log is preserved as `docs/history/NEXT_LOG.md` |
| all dated UPB reviews through 11 December | matching `reviews/<date>_<topic>/` directories in the standalone checkout |
| Neon’s 13 December research proposals and rounds | `reviews/20261213_research/NEON_PROPOSALS.md`, `NEON_ROUND2.md`–`NEON_ROUND5.md`, prompts and analysis scripts; synthesis in `PLAN.md` section 13 |
| Fable handover and cold-start material | `reviews/20261213_handover/`, `reviews/20261213_cold_start/`, `docs/history/CODEX_HANDOFF.md` and the current `STATE.md` handover |
| Astra 6.3 audit | `reviews/20261213_astra_63_upb_review/REPORT.md` and `RECONCILIATION.md` |
| Muse and Neon implementation reviews | `reviews/20261213_rev8a/` and the review-status/ledger records |

No second current copy of these documents was needed. Historical documents
remain historical; they were not reintroduced as active plans or findings.

## Results recovered from work that finished during the audit

### Readout work order — consolidated

The readout agent completed commit `3c5ce0a` on `readouts-20261214`. Its six
files were integrated into standalone `main` as the readout handover. They are
now the canonical records in `reviews/20261214_readouts/` and are reflected in
`STATE.md`.

The conservative scientific conclusions are:

- **C1-F:** NOT READABLE. PFZS1 kept plain `s` in 35/45, below the registered
  bar. The apparent flat-versus-hybrid comparison was rejected by the
  self-check because the `parent` row was the primary hybrid reference and the
  separate flat-parent baseline failed its source contract.
- **C1 extensions:** NOT READABLE. PFZS3/4 pass their individual fixed bars,
  but the four-seed block inherits the PFZS1 failure; PYZS2 also fails the cap
  bar (10/146). No flat or second-parent architectural replication claim is
  accepted.
- **R1:** FAIL on the Swahili improvement clause, while acquisition/twins and
  the other-language retention clauses pass. The result weakens the
  fixed-small-replay explanation but does not identify pool size independently
  of language shares or Kabyle-specific interference.
- **ZS1:** INCONCLUSIVE. All three generation entries failed the source
  contract before audio because the evaluator encoder source hash differed
  from training. There are no valid generated/real ZS1 rates.

These are not evidence for a new architecture, and they do not authorise a
training follow-up. The required calibrated identity re-score, repaired parent
baselines and valid ZS1 rerun remain open.

### Measures work order — recovered but not promoted

The implementing agent completed commits `1d84eb4` and `6c3e2af` on the local
`measures-20261213` branch. The branch contains code, aggregated reports and
large per-item tables. It was not merged because the tables are heavy and the
implementation/results still require the main repository’s review and
provenance policy. The canonical interpretation is already in
`reviews/20261214_measures/EVALUATION.md` and must take precedence over the
branch’s raw report:

- **M1:** q has a provisional codec ceiling at about 0.87 of the real-speech
  probe rate; zˤ has no detected ceiling; the sˤ probe is invalid on real
  speech. Overall authority is unsupported because required recogniser cells
  fail validity gates.
- **M2:** the original “alignment failure” branch is NOT ACCEPTED. It used the
  wrong panel and labelled long silent tails as babble because the rule had no
  timing margin. M2b must be specified and rerun before a stopping branch is
  selected.
- **M3:** the shared-symbol split is uninformative as designed and the second
  arm is truncated. It does not decide the Swahili cause.
- **M4:** no speaker-over-50% or panel-speaker overlap was found, but the
  complete corpus attribution is unsupported and clean zˤ/sˤ counts are below
  the 300-token flag.

The branch, work order, and canonical evaluation are all discoverable from
UPB alone; no raw worker table was duplicated into this audit.

## Current and unfinished work items

| work item | state at audit | canonical treatment |
|---|---|---|
| `.work/reviews/20261213_research_a..e` | Neon reviews completed successfully | all seven broad architectural ideas, language-selection criterion, recogniser-independent evaluation and staged experiments are already in `NEON_PROPOSALS.md`, rounds 2–5 and `PLAN.md` 13; they remain hypotheses/proposals, not results |
| `.work/reviews/20261213_codex_coldstart_final` | complete | its independent cold-start conclusions are represented in current `STATE.md`, `PLAN.md`, `FINDINGS.md` and the handover records |
| `.work/reviews/20261213_codex_measures` | complete; branch-only implementation | use `reviews/20261214_measures/EVALUATION.md`; no measure is promoted to VERIFIED by the branch alone |
| `.work/reviews/20261213_codex_readouts` | complete; process exited successfully | recovered and merged as `reviews/20261214_readouts/` |
| `.work/reviews/20261213_codex_samples` | still active when audited; report empty and completion status absent; worker-side sample generation was in progress | do not treat partial audio as a release result; recover its final report only after the work order writes a terminal status |
| `trainer-rev8a` worktree | incomplete; ledger changes and `reviews-inbox/` remain local | not merged or deployed; the independent reviews still require FIX FIRST / runtime validation |
| legacy nested `research/upb` worktree | frozen/untracked legacy archive | untouched; no active work was resumed from it |

The sample work had a local watcher and existing remote sessions associated
with it. They were not interrupted. The readout process had already exited
before integration. No audit command changed queue state, tmux state, worker
files or remote processes.

## Scientific understanding recovered in UPB

### Objective and architecture

UPB is not a multilingual fine-tune whose success is language count. Its goal
is one compact shared phonetic backbone that can acquire capabilities from real
speech, retain them, compose identities and modifiers including unseen
combinations, reuse them across languages and speakers, and do so without
per-language models or inference-time modules. Pocket TTS FlowLM is the current
experimental foundation, not the scientific boundary.

The current UPB-native parents start again from the English Pocket TTS
foundation. The model is a 24-layer flow-matching backbone operating on codec
latents at 12.5 frames/s. `UPBEncoder` maps IPA segments through the versioned
feature schema into a contextual vector; the current flat and hybrid arms share
the backbone but differ in the encoder front. The hybrid has additive core,
gated modifier and interaction paths. The current schema, context blocks,
language conditioning and L2-normalised output are properties of the present
experimental interface, not commitments that supersede the objective.

### Genealogy: historical Mixed versus current UPB-native work

- **Historical line:** EU14, AFR7 and Mixed21/Mixed23 are multilingual Pocket
  TTS generations with legacy text/G2P and language-specific or multilingual
  training recipes. Mixed23 remains valuable as a historical baseline and
  published legacy inference line, but it is not the current UPB-native parent.
- **Current line:** from 9 December, W2-HYBRID, W2-HYBRID-P2, W2-FLAT,
  W2-ATOMIC and relational parents start from the English foundation and use
  the UPB-native encoder. Current research checkpoints do not depend on
  Mixed23.
- **Release boundary:** a research checkpoint is not a runtime release. A
  published model needs an inference export, model card, reproducible input
  contract, evidence and owner approval; `mynah-s2s` must never load a raw UPB
  research checkpoint.

### Tracks and responsibilities

- **Track S:** supervised acquisition and consolidation: new languages/sounds
  from real speech, balanced replay, ordinary flow matching, measured budgets,
  one promoted checkpoint per generation, retention and release gates.
- **Track C:** compositionality and mechanisms: held-out composition,
  sequential acquisition and causal interventions. A zero-shot result is not a
  prerequisite for a supervised Track-S promotion, but Track C is re-tested on
  each promoted generation.
- **STIT:** reusable measurements, calibration and receipts. UPB pins the
  STIT commit it uses; reusable measurement code must not be duplicated in
  `mynah-s2s` or silently reimplemented in UPB.
- **mynah-s2s:** runtime/streaming/serving only, and receives a model only after
  UPB publishes a release tag.

### Findings, negatives and uncertainty

The current `FINDINGS.md` and `PLAN.md` correctly separate evidence classes.
The strongest supported picture is:

- seen acquisition of some Kabyle contrasts is measurable, but acquisition is
  not automatically composition and q acquisition/identity is not a clean
  canonical uvular result;
- the hybrid encoder produces a reproducible held-out emphatic **marking**
  signal under some conditions, and the pharyngeal feature is causally involved
  in that marking; this is not yet a verified held-out phone identity result;
- flat and hybrid encoders are nearly additive in input space, while identical
  inputs can yield large acoustic differences across seeds, implicating the
  backbone/readout and identifiability rather than a simple encoder lookup;
- the tested held-out q form is negative for the tested core-lane composition;
  this does not reject the general hypothesis outside that cell;
- stronger modifier dose can damage the held-out base consonant, so marking
  without base identity is not capability composition;
- cross-voice access remains INCONCLUSIVE because probe validity under voice
  shift and speaker similarity are not sufficiently bounded;
- stopping regresses in tested continuations and the first stop-forensics
  branch was rejected by self-check; no stopping repair is released;
- the historical shuffled control is defective for the broad claim, and old
  revision-2/revision-5 interpretations were withdrawn or narrowed where the
  source or twin accounting was defective;
- no checkpoint currently combines the desired acquired capabilities with
  verified retention, identity-preserving composition, stopping and
  cross-speaker validity.

### Current candidate anchors and next priorities

The genealogy keeps W2-HYBRID as the proposed research anchor, with W2-HYBRID-P2
as an independent alternative and W2-FLAT as the control. This is an anchor
proposal, not a release or a training authorisation.

The scientifically justified next priorities are:

1. repair the measurement contract first: calibrated identity rescoring,
   repaired parent baselines, valid ZS1 deployment, codec/fast-contrast
   calibration, and the corrected stopping measure;
2. run the pre-registered generation-only discrimination tests — the amended
   equal-angle geodesic/dose controls and a valid fast-feature transplant — to
   separate input salience, host invariance, backbone entanglement and nearest
   prototype behaviour;
3. only after those results, and only with owner GO, compare the proposed
   separately normalised feature-group interface (`I2'`) with the balanced
   effect-consistency control (`I9-bal`) and objective (`I9`) under matched
   controls.

The seven broad proposals from the first Neon review — factored tokens,
feature-wise guidance, prefix-value feature adapters, prompt/channel
decoupling, frame-level grounding, episodic holdout training, and monotonic
gestural phases — are preserved in the proposal dossier. They are not a new
parallel plan and none is admitted merely because it was proposed.

## Gaps, stale material and documentation risks

1. There is no separate authoritative `TODO.md` or active top-level `NEXT.md`
   in standalone UPB. This is intentional in the current structure: open work
   lives in `STATE.md`, `PLAN.md`, the track documents and dated work orders;
   `docs/history/NEXT_LOG.md` is historical. A fresh agent must not resurrect
   the legacy `NEXT.md` as a current queue.
2. `STATE.md` contains a current live table and explicit verification commands,
   but older checklist paragraphs remain useful historical context and can
   become stale. A new session must verify worker state before acting; it must
   not infer live queues, budgets or deployments from an old narrative.
3. `docs/ECOSYSTEM.md` and older historical files contain different historical
   STIT/deployment pins. `docs/PINS.md` and the dated evidence for a run are the
   authority; the differences must not be normalised by rewriting history.
4. The measures branch has useful raw reports that can mislead if read without
   `reviews/20261214_measures/EVALUATION.md`; the latter is the canonical
   self-check and disposition record.
5. The runtime onboarding and G2P material in `mynah-s2s` does not state the
   current UPB scientific agenda because it is not supposed to. The boundary
   docs do point back to UPB; no scientific migration from that runtime line is
   missing.
6. Heavy audio, weights, worker receipts and per-item tables remain external
   or branch/worker-local by policy. The report retains resolvable repository,
   branch, work-order and revision references instead of duplicating them.

## Fresh-session continuation test

A new Codex session rooted only in the standalone UPB repository can recover
the scientific context by reading, in order:

1. `AGENTS.md`, `STATE.md`, `PLAN.md` section 0 and section 13;
2. `docs/PINS.md`, `FINDINGS.md`, `docs/INDEX.md`,
   `docs/ECOSYSTEM.md` and `docs/IDEA_INVENTORY.md`;
3. `reviews/20261213_mynah_s2s_audit/REPORT.md` (this audit);
4. `reviews/20261214_measures/EVALUATION.md` and the completed readout
   dossier `reviews/20261214_readouts/`;
5. the active work orders under `reviews/20261213_handover/` before touching
   any worker or branch.

That is sufficient to continue source review, scientific interpretation and
pre-registration without Claude-session memory or the adjacent runtime
checkout. It is **not** sufficient to autonomously launch research: worker
state, deployed revisions, budgets, credentials, external receipts and owner
GO must still be checked in the live environment. This audit intentionally did
not perform those checks.

## Final disposition

- UPB is now the single source of truth for the UPB scientific record inspected
  here.
- No relevant legacy UPB document, dated review directory or completed
  scientific conclusion was found to be missing from standalone UPB.
- The completed readout results were recovered into `main`.
- The measures results remain explicitly provisional/partially supported, with
  their canonical evaluation in UPB and their heavy implementation on a
  separate local branch.
- The release-sample work was left running and remains pending final recovery.
- No file in `mynah-s2s`, no nested legacy file, no remote process and no
  worker queue was modified or interrupted.
- No training, deployment, upload, commit to a remote repository or release
  approval was performed by this audit.
