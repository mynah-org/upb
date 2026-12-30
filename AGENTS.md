# UPB — instructions for coding and research agents


> **Objective (owner, 13 December 2026; `PLAN.md` section 0 is binding on every agent):** one universal backbone with shared, controllable, compositional phonetic representations learned from few, phonetically representative languages. Implementation, recipe, representations and architecture may be questioned; the problem may not be replaced by an easier one (more languages, per-language fine-tuning, inventory coverage).
Read this file, then `STATE.md`. Open other documents only when the task needs them (`docs/INDEX.md`).

## Objective (do not reduce it)
One compact shared phonetic backbone that can ACQUIRE phonetic capabilities from real speech, RETAIN them, COMPOSE
phonetic identities and modifiers (including combinations never trained), and REUSE them across languages and
speakers, with no additional inference-time modules and no per-language models. Pocket TTS is the present
experimental foundation, not the boundary of UPB. Details: `docs/objectives.md`.

## Two primary tracks (owner's direction, 2026-12-12; judged apart, one does not wait for the other)
- **Track S — supervised model evolution** (`docs/SUPERVISED_TRACK.md`): new languages and sounds from real speech
  with balanced replay and the ordinary flow-matching objective, measured data budgets, promotion gates, one shared
  checkpoint promoted generation by generation (each with a resumable anchor, an inference export, a capability
  matrix). This is the line that produces usable models. Do not add a loss, a module or an adapter to it unless a
  matched comparison against the plain baseline shows it is needed.
- **Track C — compositionality and mechanisms** (`docs/NEXT_CYCLE.md`, `docs/OBJECTIVE_R6.md`): held-out
  composition, sequential acquisition, causal interventions. Zero-shot success is NOT a prerequisite for promoting
  a supervised improvement; Track C is re-tested on each promoted generation.
Both use both workers (flexible allocation, one GPU job per machine), one ledger, one budget, and the same
registries. Measurement tooling that is not specific to one experiment goes to STIT (a general, model-agnostic
speech analysis toolkit: `docs/ECOSYSTEM.md`), and UPB pins the STIT commit it uses.

## Independent verification (binding: `docs/REVIEW_POLICY.md`)
A new or materially changed component that can affect conclusions, model quality, data selection, validity or
execution safety is independently reviewed before its results are authoritative — whoever wrote it. Until then
results are PROVISIONAL (`docs/REVIEW_STATUS.md` lists each component). Tests passing is not correctness: show
regression tests failing on the defective code, state the retrospective impact of every defect found, and mark
affected results VALID / SUPERSEDED / INVALID / REQUIRES RE-EVALUATION.

## Neon High scientific review

The coordinator has the local `agy` Antigravity CLI with Neon at `--effort high`. Use Neon as the default independent
ML/scientific co-reviewer for every pre-registration, result reading before a branch is chosen, and substantive change
to the trainer, objective, model architecture, data-selection logic or evaluation contract. Invoke it with a sanitized
inline bundle (`agy -p "$(cat PROMPT_INLINE.md)" --effort high`), keeping the bundle below the documented size limit;
store the prompt, answer and reconciliation under `reviews/<date>_<topic>/`. Neon gives an independent diagnosis and
alternatives, not an approval, and its opinion never replaces evidence, gates or the owner's GO for training/deployment.

### Neon invocation runbook (binding operational memory)

- The verified model selector is `gemini-4-neon-high`; the verified read-only review command is
  `/Users/gabrielemastrapasqua/.local/bin/agy --model gemini-4-neon-high --effort high --mode plan --print-timeout 900s -p "$(cat /tmp/NEON_BUNDLE.md)"`.
- Headless Neon cannot browse the checkout reliably: inline every relevant source file and test with
  `reviews/20261211_afternoon/build_inline.py`. Keep the UTF-8 bundle below 150,000 bytes, sanitize home paths,
  addresses, credentials and unrelated material, put the most important files first, and end with the generated
  `END OF INPUT` marker. Ask Neon to confirm the marker and file count in its first line.
- The first invocation must be plain `--mode plan` and must not ask Neon to edit, execute commands, launch jobs,
  access credentials or grant GO. If the headless runner returns `command permission` with no answer, retry at most
  once with the same sanitized, explicitly read-only inline prompt and `--dangerously-skip-permissions`; this flag is
  only a runner workaround, never a permission to mutate the repository or workers. Do not repeat alternate CLI
  syntaxes or treat an empty output as a review.
- Accept a review only when the output is non-empty, contains the marker confirmation, identifies the actual files,
  classifies measured facts versus hypotheses, and ends with a clear verdict. Save the exact prompt, sanitized answer
  and a reconciliation classifying each material finding as confirmed, already known/fixed, rejected with evidence or
  unverified. A Neon verdict is scientific input, not an implementation test, release gate or owner authorization.
- For changed trainer/encoder/evaluator code, Neon must read the actual source and tests; passing tests alone is not
  a review. Re-run the affected pure and worker tests after every accepted blocking fix and record what remains
  unverified.

The development Mac also has the OpenCode implementation-review CLI at
`/Users/gabrielemastrapasqua/.opencode/bin/opencode` (fallback: invoke that absolute path when
`~/.opencode/bin` is absent from `PATH`; `opencode2` is a wrapper). The currently verified
binary is v2.5.1. Muse Ember 1.1 is the preferred implementation reviewer while the free model is actually
available, but no particular hosted model is a mandatory dependency. Use the read-only wrapper in
`docs/agent-workflow.md` with its configurable `REVIEW_MODEL` value and never copy provider credentials into this
repository. The verified free invocation is:
`PATH=/Users/gabrielemastrapasqua/.opencode/bin:$PATH REVIEW_MODEL='opencode/muse-ember-1.1-free#max' tools/review/opencode_review.sh WORKSPACE PROMPT.md OUT_PREFIX`.
On 2026-12-14 a direct `opencode run --standalone --model opencode/muse-ember-1.1-free#max --format json` smoke
returned `MUSE_OK` with reported cost `0`; availability is still not a scientific or release dependency. Every review
report records the actual `REVIEW_MODEL`. If this model disappears or becomes paid, list the currently available free
models, test one suitable implementation reviewer with the same read-only wrapper, record its availability/quality and
continue with that model or with Neon/Codex review; never activate a paid service and never block the workflow solely
because Muse is unavailable. The wrapper must be used on an exported copy, without `--auto`, and its hash/tool-use
check must pass before accepting the review.

The Mac currently also exposes the optional Fable/Claude reviewer at
`/Users/gabrielemastrapasqua/.local/bin/claude` (verified version `2.1.346`). Use it only as a read-only external
reviewer while available, preferably with `--permission-mode plan --permission-prompts none --restricted` and an
allowlist limited to `Read`, `Glob` and `Grep`; save a sanitized prompt, answer and reconciliation under
`reviews/<date>_<topic>/`. Fable's availability is not a release or experiment dependency, and it must not edit the
live checkout, access credentials, launch work or replace Neon High's independent review.

## IPA frontend provenance (binding)

G1-original is immutable and retains its historical frontend; its exact genealogy is recorded in
`reviews/20261214_prosody/G1_IPA_PROVENANCE.md`. Future authoritative data must use the candidate MIT frontend
where the table lineage, attribution and implementation have been reviewed. The declared historical eSpeak routes
for `cs/en/hi/it` may be retained only as explicit compatibility controls in the matched G1.1 three-route
intervention; they are not silent fallbacks and do not claim an all-MIT model. An execution-clean candidate row
is not authoritative while those checks are open; use `CANDIDATE_RULE_EXECUTION_CLEAN` (not a MIT-verified status)
or fail closed with an explicit route status. Never silently substitute eSpeak,
phonemizer, AfricaG2P or another implementation.

Every row must record the effective frontend identity, version/revision, implementation and table/rewrite hashes,
the actual route selected for that language/recording, raw and normalized orthography hashes, source and output IPA
hashes, and a fallback/cleanup status. An unavailable route, missing or mismatching source IPA, unexpected spelling
normalization, unmapped character or changed word alignment is a visible non-authoritative result, not a successful
fallback. Software, table, output-IPA, dataset, foundation, codec and model-weight licences are audited
as separate components; a GPL phonemizer does not automatically determine the licence of ordinary generated labels or
the trained model, and no such conclusion is inferred without component-level review.

## Dataset Reproducibility Contract (binding for every data or model evolution)

The binding specification is `docs/reproducibility.md`; the release procedure is `docs/RELEASE_PROCESS.md` and the
outcome/receipt implementation notes are `docs/DATA_OUTCOMES.md`. This contract applies before any substantive
pool, language, preprocessing/G2P, phonetic representation, prosodic annotation or evaluation population becomes
authoritative. It requires a versioned STIT-compatible dataset/sidecar receipt, deterministic two-build equality,
integrity checks and the appropriate clean-environment reconstruction. Unknown prosody is explicit, never a
negative; training rights are not assumed to include redistribution or speaker voice/prompt consent. Historical
unrebuildable subsets are preserved and labelled, never silently reconstructed. Keep `G1-original`, `G1-recovered`
and `G1-enhanced` separate; provenance recovery never edits the original pool.

## Dataset selection, licences and audio quality (binding)

- **Public, licence-clean sources first:** use publicly retrievable datasets whose licences are compatible with
  the intended commercial use of the resulting models. For every language, pool and training run, record in the
  dataset receipt: dataset name, original URL, revision/version, licence, split, selection rules and every
  transformation needed to reproduce the work. A source whose revision or licence cannot be stated is labelled
  with that exact gap — never silently upgraded.
- **Selection by phonetic capacity, not volume:** pools are chosen for phonetic features, contrasts, feature
  combinations, contexts and acoustic diversity (and measured retention/transfer), not by hours or language
  count. Short continuations (100–500 steps) and cumulative acquisition are preferred when the capability is
  already present; a "lightweight language profile" suffices for learned capabilities, backbone training is for
  genuinely missing ones.
- **Audio quality with existing tools:** before writing any new QC code, reuse STIT (pinned) and UPB instruments
  (`stit.audio` level/clip, `stit.acoustic`, `stit.prompt_quality`, `stit.speech_bounds`, `stit.eos_margin`,
  `stit.recognition`, `stit.asrtext`, `stit.scan`) for training pools, evaluation panels and listening packs:
  loudness/RMS, clipping, noise, silences, speech bounds, duration, EOS, ASR/IPA and completeness where each
  instrument is calibrated for that use — and say where it is not.
- **Listening packs:** demonstrative packs contain no near-inaudible references, unusable voice prompts or
  broken players, and no level normalisation that hides defects of the original audio. Problematic cases are
  preserved in separate diagnostic panels, clearly distinguished. Every pack row carries text, effective IPA
  and route, voice prompt, human reference, TTS audio and its measures/warnings; file integrity is verified
  before delivery. Corpus recordings are never redistributed as public voice prompts.

## Where things are
- **New work is launched from this checkout on a worker**: `docs/STANDALONE.md` (configuration, environment,
  launchers, queue, what was validated). Models and their status: `docs/MODEL_REGISTRY.md`; strategy and release
  gates: `docs/GENEALOGY_AND_RELEASE_ROADMAP.md`.
- `STATE.md` live state, blockers, next · `PLAN.md` priorities · `FINDINGS.md` established claims · `docs/INDEX.md` guide.
- `upbn/` encoder, schema, trainers (`acquire3.py` = current acquisition trainer).
- `tools/r9/` queue tools (`q*.py`), `acq/` readouts, `v3/` gate tools, `night/` entry generators, `next/` code
  awaiting validation on a worker (`next/validation/`).
- `tests/` pure and torch tests · `tools/nc1/` standalone-cycle entry tools. The scientific ledger records
  (`reviews/20261210_neon_r3_audit/`, local-only) are generated by its `build_ledger.py` using the public
  generic tooling `tools/r9/v3/audit_ledger.py`.
- `docs/history/` and the top-level `queues/`, `overnight/`, `working/`, `artifacts/`, `EVIDENCE.json`:
  historical records (never rewrite; NOT the live queues or the active ledger).

## Local-only research artifacts (binding, 2026-12-29)
`experiments/`, `reviews/`, `EXPERIMENTS.jsonl` and `EXPERIMENTS.md` are **strictly local-only** research
artifacts: gitignored, never tracked, never published to the public repository. Agents must keep maintaining
them locally (dated review dirs, receipts, experiment history), must never force-add or upload their contents,
and must never delete them through `git clean`, reset, deployment scripts or repository maintenance. Verified
local backups live outside the repo (Mac: `~/source/personal/upb-local-backup-20261229/`; DGX procedure:
`docs/LOCAL_ONLY_RESEARCH.md`). This includes the scientific ledger records themselves (generic ledger
*tooling* is public; the records are not) and all ongoing R&D implementations (M-R2/C3/R_cap+/G-50Hz/H3):
previously committed does not make them public-approved. Already-public operational infrastructure lives in
tracked paths (`tools/r9|nc1|prosody|s1/`); unpublished research prototypes stay local — never promote them
into tracked paths merely to keep CI green. Tests depending on local-only
artifacts are local research tests: executable locally, deliberately absent from the public CI list
(`.github/workflows/ci.yml` names them). Historical commits still contain formerly tracked copies; history
is not rewritten.

## Rules that decide whether work counts
1. Evidence classes: MEASURED, NEGATIVE (for the tested form only), INCONCLUSIVE, HYPOTHESIS. An implementation
   failure does not reject a hypothesis; inconclusive is not negative; an interval containing zero is not equivalence.
2. Every transferred or acquired contrast is reported with target recall AND twin false alarm, alignment coverage,
   paired common-sample results and missing-sample bounds. High recall alone is not capability; claim only what the
   probe is calibrated to measure (modifier detection is not segment identity).
3. A smaller donor-host gap caused by worse donor performance is not voice independence.
4. Comparisons need matched controls (same parent, recipe, seed, panel). Decision rules are written BEFORE results.
5. Gates fail closed. Never weaken a gate or an acceptance criterion to make something pass; keep the failed verdict
   and append the corrected one. A measurement without a validated cell for that language / contrast is INCONCLUSIVE.
6. Ledger statuses: PATCHED is not VERIFIED. VERIFIED needs evidence on the final revision; GPU-dependent findings
   need GPU evidence. CPU tests do not establish GPU correctness. Every regression from a patch is a new finding.
7. Substantive changes to trainer, objective, evaluation contract or recovery code get an independent review by
   another model, which must read the actual source and tests (not a summary). Agreement is not verification; if no
   second model is available the change stays HELD and unverified.
8. Mutation tests must break a real failure mode; a mutation that survives is a missing test.
9. Reuse existing measurement code (STIT first, then `tools/r9`, `scripts/`) before writing a new evaluator.
10. **Remote milestone integrity:** before queueing any remote pipeline, verify and record the SHA-256 of every
    executable script actually deployed on each worker against the locally tested and approved revision. The
    monitor follows the whole dependency chain (generation → scoring → readout → interpretation → report), not
    only the first GPU stage. If a recoverable operational failure occurs, preserve valid artifacts, repair the
    deployment or dependency, and retry only the failed stage within the authorised budget; do not silently leave a
    downstream stage idle. Reuse the existing keeper/queue monitors and record the failed attempt and recovery.
11. **Symmetric deployment across both workers (binding):** whatever is deployed on one DGX is deployed on the
    other with the same code, dependencies, configuration and STIT version, so either worker can execute any
    authorised task.
    Verification is effective, not nominal: SHA-256 of the deployed files plus a recorded environment fingerprint
    (interpreter and library versions, STIT revision, wrapper hashes) on each worker — a shared git commit alone
    proves nothing. Symmetric deployment means identical environments, **not** duplicated experiments: the two
    GPUs run different partitions of the work in parallel. Never update a deployed tree while a process from it
    is active on that worker; update only an idle worker, or deploy to a new staging path and switch only when
    no entry is RUNNING. Known asymmetries (a missing environment or staging tree on one worker) are recorded in
    `STATE.md` with the task that needs them, and closed before that task is assigned there.

## Autonomous windows (owner-delegated, scoped)

When the owner explicitly grants an autonomous research window ("you have autonomy
for the next N hours" or equivalent), that delegation is a standing instruction for
the window's duration: choose the next hypothesis (with Neon High consultation for
substantive decisions), pre-register, implement, review, execute via the queues,
analyse, and continue to the following motivated experiment without returning for a
per-experiment GO. A red gate blocks promotion of a candidate, never the research;
a falsified recipe informs the next hypothesis; an empty queue with justified work
pending is a defect, not a stopping condition. The delegation NEVER extends to:
changing the 380 GPU-h ceiling or any gate threshold, HF publication or any external
release, overwriting checkpoints, deleting ambiguous artifacts/evidence, or any
irreversible action. It expires at the end of the stated window (default assumption
if unstated: the next owner wake-up recap). Record the window, its decisions and its
budget consumption in STATE.md. This section is not a permanent blanket authorisation:
no explicit window, no delegation.

## Safety and authorisation (hard)
- This repository is PUBLIC. Reviewed routine commits and pushes to it are authorised; model or checkpoint
  releases, history rewrites, sensitive material and changes to other repositories need the owner's explicit GO.
  Never commit credentials, host addresses, weights, audio, datasets, client material, or client / company /
  private-person names (the owner's own git identity as commit author is fine).
- Never delete or rewrite evidence, provenance archives, original manifests or checkpoints; never overwrite a parent
  checkpoint. Under `runs/` nothing is removed: move aside. Derived checkpoints are new files with an equality proof.
- Datasets, audio, weights and every model run (GPU or CPU, even random weights) live on the DGX machines only; on
  a worker every CPU Python job goes through `$STAGE/cpu.sh` (unified memory: a large load can freeze the machine).
  The development machine holds code, notes and pure tests: never run bare `pytest` there, name the pure files.
- GPU work goes only through the queues, the budget guard and the ledger gate: one GPU job per machine, a GPU-hour
  ceiling set by the owner (`docs/dgx.md`; never edit it to raise it — the owner raised the authorised envelope
  on 2026-12-15 by +200 GPU-h to 380 cumulative, recorded in both workers' `budget_ceiling.json` guard files and
  in `STATE.md`; any further change needs the same explicit owner GO, recorded the same way, with prior
  accounting preserved). Never bypass a gate or run a workload only to occupy a
  GPU. A wrapper never run before is released ONE entry first; read its output files (exit code 0 is not a pass).
- Hugging Face write access: the write token for `gabrione/pocket-tts-upb` is stored only on the DGX workers at
  `~/.hf_token.rw` (identical path on both). Record the path and procedure, never the value: never print it,
  copy it into the repository, chat, logs or manifests. Inject it at runtime on the worker
  (`HF_TOKEN=$(cat ~/.hf_token.rw) hf …`) and verify the remote state after every upload.
- Never kill by pattern (exact PID only). **Adaptive waits (owner, 2026-12-16):** estimate remaining
  time from observed throughput, completed steps/checkpoints and durations of analogous past jobs;
  wait proportionally (≈30–60 s for a ~1 min job, 1–2 min for ~5 min, ~5 min for ~20 min, longer
  proportional intervals for long trainings, shortening as completion nears). Never busy-poll and
  never wake the model on a fixed short cadence: prefer the harness completion notification; a
  deterministic watcher may check state but must not re-invoke the model per check. During long
  trainings, do useful CPU analysis/tool/subagent/Neon work instead of chained sleeps.
- Do not modify files used by a running experiment (the workers' deployed trees are pinned by hash).
- Disk: keep at least 100 GB free on each worker.

## Session start
1. `git status`, `git log -5`. 2. Read `STATE.md`. 3. Read the ledger summary (`AUDIT_LEDGER.md`); in a write
   session rebuild it: `python3 reviews/20261210_neon_r3_audit/build_ledger.py` (must print "ledger consistent").
4. If the task touches the workers: `date -u` on the worker, queue state, budget, disk (`docs/dgx.md`) BEFORE acting.
5. Read only the `docs/` file for the task at hand.

## Parallel subagents (binding working policy, 2026-12-17)

The coordinator session keeps scientific synthesis, experiment decisions, GPU
queue governance and Neon coordination. Independent work runs in parallel
subagents whenever it genuinely is independent — do not serialise it behind
sleeps or training waits:

- Delegate in parallel: historical recovery, audits and upstream comparison;
  alternative scientific analyses and CPU diagnostics; bounded tool
  implementation + tests; result analysis, error decomposition and panel
  preparation; independent hypothesis/confounder review; Pocket Duplex
  evidence verification (below).
- Every subagent gets explicit file ownership (its own `reviews/<date>_<topic>/`
  dir and/or named new files), read-only scope elsewhere, and must state
  NOT-verified items. No concurrent edits to the same files; no subagent
  enqueues GPU jobs autonomously — the coordinator queues.
- Do not create artificial subagents merely to raise parallelism. One
  subagent per independently-scoped question; synthesis stays with the coordinator.
- During long trainings/generations/labelling, subagent CPU work (receipts,
  decompositions, audits) is the default filler, per the adaptive-wait rule.

## Pocket Duplex evidence interface (standing)

`~/source/personal/pocket-duplex` is an independent research program
(compact full-duplex S2S), with its own repo, queues and budget — never
merged into UPB's. Periodically (when its transfer reports update) review
`research/UPB_TRANSFER.md` and Wave receipts via a delegated subagent;
verify every claim against UPB's own code, checkpoints and history before
adopting anything; record confirmed/conflicting/unverifiable verdicts under
`reviews/<date>_duplex/`. Preliminary duplex results are hypotheses until
verified on UPB artifacts.

## Working
- **Listening galleries use the canonical generator (permanent rule, owner 2026-12-24):** every UPB
  listening gallery must be built with the repository's canonical generator
  (`tools/prosody/listening_gallery.py`) — shared template, manifest schema, QC gate and tests.
  Never create ad-hoc HTML builders per release or experiment; new functionality improves the canonical
  generator. The pipeline stages stay separable in that one tool — full build from a candidate pool,
  offline HTML-only rebuild from an existing pack (`--from-pack`, no model), verification/ZIP, and the
  coverage audit (`tools/prosody/gallery_coverage.py`); commands in `docs/RESEARCH_TOOLS.md` §27.
  Specialized scientific galleries and blind listening tests may use dedicated modes but must
  reuse the common components when compatible. Every gallery change is verified as a real user experience
  (rendered page inspected, players actually load/play), not only as manifest validity.
  **Approved UX baseline (owner, 2026-12-27, preview2):** the grouped layout — full-width page,
  compact single-UPB-node diagram (voice prompt conditions voice/prosody, never defines target
  text, never passes the IPA frontend), target/IPA/reference head strips, bordered per-voice and
  per-sentence cards with input/output pairing, neutral duration notes (shorter ≠ premature EOS),
  gains/paths/SHA/owner notes in Research/Advanced only — is the permanent structure for every
  checkpoint and language set. Languages, checkpoints and sample IDs are data (manifest/config),
  never renderer constants; preserve this structure in all future regenerations and never regress
  to a wall of ambiguous players.
- Tests: `python3 -m pytest -q tests/<file>` for pure files on the development machine; torch tests and anything
  touching checkpoints on a worker (`docs/testing.md`).
- **Documentation ships with the feature:** every significant new or changed functionality (tool, CLI, evaluator,
  launcher, scoring/queue contract) lands in the same commit as its documentation — what problem it solves, how
  it works, verified usage commands, input/output schemas, interpretation limits and confounders, tests, and at
  least one real example — in the repository's existing docs structure (`docs/RESEARCH_TOOLS.md` for UPB research
  tools, the STIT guide for STIT). Documentation is verified against the actual code (flags by `--help`/source,
  examples actually run); invented APIs or obsolete commands are defects. Label each feature stable /
  experimental / diagnostic-only honestly; a smoke-validated GPU path is not "validated" beyond the smoke. Simple
  fixes and internal refactors with no behaviour change need no new prose, but update affected docs in the same
  commit when behaviour, defaults or outputs change.
- New experiment: hypothesis, matched control, acceptance criterion with recall and false alarm, failure
  interpretation and GPU-hours written first (in the track's document, committed BEFORE the run). Campaign-lane
  entries were generated HELD; the standalone cycle runner (`tools/nc1/entries.py`) generates `PENDING`
  entries with dependencies — the validation is what the specification's first entries do (a 6-step smoke of each new
  recipe, then the gated training), so add a chain only when its specification was reviewed. Cloning or
  hand-building queue entries goes through `tools/nc1/clone_guard.py` (`verify_entry_before_queue`:
  checkpoint identity, env-vs-positional bundle rev conflict, training-vs-bundle encoder hash) — the
  2026-12-27 night defects (silent substitution failure, bundle mismatch, `{run_dir}`/escaping, score-entry
  filtering) are regression-tested in `tests/test_clone_guard.py`; never queue an entry whose substitutions
  were not asserted.
- New or changed finding: edit `build_ledger.py` (stable ids, never renumber), rebuild, commit code and ledger together.
- Independent review: `docs/agent-workflow.md` (how to call the other reviewer, bundle size limits, sanitising).

## Session end (write sessions; a read-only turn ends at step 5)
1. Update `STATE.md` (compact: what changed, what runs, blockers, next action); append detail to the dated notes under
   `reviews/<date>_.../`, not to `STATE.md`. 2. Update `FINDINGS.md` only for evidence-backed changes, with pointers.
3. Rebuild the ledger if findings changed. 4. Commit (English, imperative, body says what and why; the configured
   git identity; no agent or vendor attribution, no co-author lines). 5. Always: say plainly what was NOT verified.
6. **Never leave the workers without work that is ready** (rule of 13 December 2026: after a night's readouts both
   GPUs sat idle for the rest of the night with authorised work pending — nothing blocked it, it was deferred).
   Before ANY turn ends: check on both workers the queue (pending entries and how long they last), the queue
   worker's expiry (8 hours from its start), the budget, and that the readout which follows the chain runs ON A
   WORKER (a tmux chain or queue entries), not on the development machine. If a reviewed and pre-registered chain
   exists, it is queued; if the next chain still needs its review, that review is started while the current chain
   runs, not after it. "It is night" and "the owner may want to look first" are not reasons. A scientific,
   licence, integrity or budget gate is never bypassed to keep a GPU busy: an idle GPU with its exact blocker
   written in `STATE.md` is correct; an idle GPU without one is a defect of the session.

## Model family and neighbouring projects
Product readiness and composition research are judged apart: `docs/RELEASE_POLICY.md`, `docs/MODEL_CAPABILITY.md`,
`docs/RELEASE_REGISTRY.md`. What belongs in UPB, in STIT and in mynah-s2s: `docs/ECOSYSTEM.md`. No weights or cards
are published without the owner's approval of the exact files. The repository, not a conversation, is the memory:
leave `STATE.md` so that another agent can continue from it.

## Private R&D and public release policy (binding, 2026-12-29)

1. **Private R&D by default.** All ongoing research, experimental implementations, ablations, temporary
   training recipes, reviewer bundles, scientific ledgers and intermediate results stay local-only and
   gitignored (`experiments/`, `reviews/`, `EXPERIMENTS.*` — see the local-only section above). PLAN, STATE,
   experiment records and evidence keep being maintained locally, respecting the boundary. Compiling,
   passing tests or promising results never justify publishing experimental code. Never relocate private
   research into tracked directories to bypass this policy.
2. **Deployment sync.** Public Git is no longer the complete source of truth for active R&D. Deploy to
   authorized LAN devices with the existing deployment infrastructure or incremental rsync over SSH:
   transfer only the required code/configs/manifests, generate a SHA-256 manifest **before** transfer,
   verify destination hashes after, and record source revision + local bundle digest + trainer pin +
   dependency versions in the run receipt. Fail closed on missing files, stale manifests or hash
   mismatches. Never overwrite an active training environment; no rsync `--delete` by default. DGX1 is
   UPB-exclusive; DGX2 is Pocket Duplex-exclusive unless the owner authorizes otherwise. Procedure:
   `docs/LOCAL_ONLY_RESEARCH.md`.
3. **Reproducibility without public Git.** Every run's exact experimental code must survive in immutable
   private snapshots / content-addressed bundles (`PRIVATE_BUNDLE_MANIFEST.sha256` per bundle, local
   experiment receipts, checksums, incremental private backups). A public commit hash alone does not
   identify a run containing local-only code. Extend existing mechanisms; no new storage framework.
4. **Two validation suites.** Public CI = stable tracked code from a clean clone. Private R&D suite =
   experimental code, research fixtures, scientific regressions, local integration tests (named in
   `.github/workflows/ci.yml` as deliberately absent from the public list). Both must remain functional;
   public CI green does not imply private validation green.
5. **Promotion.** An experimental component may go public only when its claims are evidence-backed,
   implementation + regression tests pass, independent reviews are resolved, serving/training
   compatibility is established, documentation/reproducibility instructions are complete, **and the owner
   explicitly approves publication**. Promote only the finalized reusable implementation, its tests and
   approved docs — never the whole experimental history, discarded prototypes, raw dumps or reviewer
   discussions.
6. **Hygiene.** Keep the public repo to stable, reusable, intentionally released components. Never
   force-add ignored research files. Never rewrite public history without explicit owner authorization.
   Before every public push, verify the staged diff (including renames and generated docs) against this
   boundary.

## Local storage policy (binding, 2026-12-29)
- Never copy entire historical review trees into new reviewer bundles; inline only the relevant evidence
  (bundle size limits in the Neon runbook above already enforce this).
- Keep a single canonical copy of large immutable artifacts; verify duplicates by size **and** SHA-256
  before any deduplication, and record canonical locations in a cleanup receipt.
- Clean disposable generated artifacts (caches, duplicate exports, regenerable archives) only after
  verification, with a receipt (path, size, SHA-256, classification, recovery path).
- Preserve scientific evidence and reproducibility: unique dumps, raw audio and historical evidence are
  never deleted for age or size alone — propose removal/archival in a manifest and get owner approval.
  Prefer lossless compression; never lossy conversion.
- Internal research artifacts stay local-only and gitignored (see above). **Never run broad
  `git clean` (or any recursive delete) over `experiments/` or `reviews/`** — ignored files are the
  research record. Backups live outside the repo; verify their checksums before trusting them.

## Autonomous supervision (binding, 2026-12-30)
- A Muse monitor showing "watching" is NOT evidence of wake-up delivery. Watchers must be unbuffered
  end-to-end (remote `python3 -u` + flush, dedupe remote-side, NO downstream `awk`/pipe buffering;
  wake_delay small) and must emit initial status lines plus a periodic BEAT. Verify delivery by an
  explicit smoke (initial lines) and a stream_ended drill (kill the ssh client) before trusting a watch.
- Server-side autonomy is the floor, not the agent: keeper + FIFO queue + deterministic readout entries
  appended to the queue itself must progress the pipeline without any agent wake. A completed job must
  never leave the pipeline waiting on the agent; if the queue empties with justified reviewed work
  available, that is a session defect to fix immediately (pre-approved dependent entries in FIFO order).
- States must stay distinguishable in receipts: running-with-progress, completed, failed-with-reason,
  stalled, blocked-on-prerequisite, idle-with-admissible-work (defect), idle-awaiting-adjudication,
  idle-no-safe-work. Keeper "healthy" requires a readable queue (fail closed to attention otherwise).
