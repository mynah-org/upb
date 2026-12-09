# Independent co-research review — UPB, afternoon 2026-12-04

You have reviewed this campaign twice today. You are asked again to act as an **independent ML scientist and
co-researcher**, not as a validator of the campaign's readings. Your job:
- find overlooked opportunities, premature conclusions and alternative mechanisms;
- find experimental blind spots;
- find valuable ideas that are being lost as the research moves on;
- propose constructive, executable research.

The campaign's own interpretations are in its notes. Treat them as claims to check against the raw records and code,
not as facts.

## Rules

- Read-only everywhere except your working directory (`out/`). No network, no GPU, no model execution.
- `python3` with the standard library only, to tabulate the provided records. Recompute key numbers from per-item
  records where they exist.
- Cite a file for every claim. Label each claim:
  - **ESTABLISHED**: measured and robust;
  - **PLAUSIBLE**: an interpretation consistent with the evidence;
  - **SPECULATIVE**: a mechanism not yet tested;
  - **UNRESOLVED**: a genuinely open question.
- No person or company names.

## Material

Everything below is text, code and metadata. It contains no weights or audio.

- **`../evidence/workerA/`**: research worker A (paths mirror `regression/` on that machine).
  - `night/`: readouts, including H1, H1KV, H1KVX, U2, U3, VI_V0, K2C_*, KR4/KR5.
  - `reuse_h1/`, `reuse_h1kv/`: H1 / H1KV / H1KV-x code, preregistrations and items.
  - `reuse_u2/`: the U2 prompt decomposition.
  - `holdout_u3/`: the U3 held-out emphatic encoder, including its training data manifests.
  - `shared_symbol_u5/`
  - `voice_inv/`: the V0, VI-A and VI-B implementations, preregistrations and intermediate results. VI-A and VI-B are
    **still running**, so partial results only.
  - `ar_donor/`: the Arabic corpus audit and U6.
  - `kab_acq/`, `kab_realign/`, `ta_acq/`: acquisition and encoder realignment.
  - `eos_refit_mixed23/`, `dual_guidance/`, `enc_cond/`
  - `code/r1_acquisition/train_r1.py`: the acquisition trainer.
  - `code/upb_encoder/`: the encoder, distillation and serving bridge.
- **`../evidence/workerB/`**: research worker B.
  - `night/`: full adaptation-gate readouts (`adapt_gate_*.txt`).
  - `eos_repair/`: the Tamil EOS repair arms F / R / RF. Some are finished, some are running or pending; recover what
    exists.
  - `ta_eos/`: the Tamil EOS characterisation.
  - `gate_v2/`, `adapt_gate_v2.py`, `adapt_gate_v2_RULE.md`: the Gate v2 / v2.1 speech-boundary work and its failed
    validations.
  - `adapt_gate_work/`: per-item generation / recogniser records for the PX evaluations.
  - `u7_redundancy/`: the U7 donor-redundancy design, sampler, exposure accounting, sentinel readout (`out/U7S.*`) and
    preregistration.
  - `donor_atlas/`: the strategic donor atlas.
  - `cumulative3/`, `power_x/`, `kab_contrast/`, `kab_twin/`
  - `jobs/`: the frozen gates (`adapt_gate` v1, `preserve_gate`).
- **`../evidence/stit/`**: the integrity toolkit's speech-bounds and gate modules (local, unreleased).
- **`../evidence/notes/`**: campaign documents and earlier reviews.
  - Status and plans: IDEA_INVENTORY, UNIVERSAL_BACKBONE_ROADMAP, CURRENT_STATUS, INTEGRATION_PLAN, NEXT, HANDOFF,
    DONOR_ATLAS, PILOT_COVERAGE_VS_CONVENTIONAL, DIRECTION_20261203, EXPERIMENTS.
  - Older proposals from three earlier reviewer models: the session handoffs, REPORT_20261201 and `integration/*`.
  - `prev_reviews/`: your two earlier reviews today, plus the campaign's cross-reviews of them.
- **Earlier full snapshots**, read-only, if you need history:
  - `/Users/gabrielemastrapasqua/upb-codex-review/evidence/`
  - `../../20261204_voicegate_eos/evidence/`

## Questions

### 1. Composition: U3 and V0

Can the held-out-feature result become a stronger, generalisable phonetic control mechanism?

- Verify what the held-out encoder actually saw in training: equivalent representations, bundled segments, feature
  combinations, and any leak of the held-out phone.
- Separate causal control of the **evaluator response** from verified **acoustic realisation**.
- Analyse:
  - paired effects;
  - false alarms;
  - neighbouring phones;
  - speaker preservation;
  - representation artefacts.
- Is the toggle selective, or does it push towards a broad "marked" class?
- Investigate:
  - feature-strength interpolation;
  - non-linear composition;
  - contextual binding;
  - interactions among several features.
- Could any of these substantially improve on the partial recovery?
  - contrastive feature supervision;
  - compositional consistency;
  - hidden-state analogies;
  - local acoustic objectives.
- Which other features offer cheap replications?
- Do **not** treat the current ~30 % of ceiling as an architectural limit.

### 2. Voice conditioning and invariance: U2, H1KV-x, VI-A, VI-B

U2 supports "access does not require the prompt's original temporal phonetic sequence". It does not establish
speaker identity as the sole mechanism.

- Weigh these explanations against the evidence:
  - identity and timbre;
  - local articulatory or spectral statistics;
  - language-dependent acoustic priors;
  - codec-latent / voice-prefix geometry;
  - attention routing and KV states;
  - text–voice interaction;
  - acquisition-induced backbone change;
  - CFG branch interactions.
- Can VI-A distinguish these mechanisms, or does it only find intervention sites? Review:
  - positional alignment;
  - shared-noise controls;
  - both patch directions;
  - natural activation ranges;
  - distributed mechanisms;
  - off-distribution effects.
- Review the VI-B arms as designed.
- Propose materially different mechanisms if VI-A / VI-B come out weak, for example:
  - natural same-speaker prompts with and without target phones;
  - bilingual-speaker prompts;
  - Arabic donor voices before and after Arabic acquisition;
  - speaker-level latent aggregation or a compact voice resampler;
  - feature-specific latent directions;
  - text-conditioned access;
  - cross-prompt consistency;
  - distilling successful interventions into the encoder or backbone;
  - conditioning with no extra autoregressive serving cost.

### 3. U7 and strategic donor selection

- Review the sentinel NO_GO independently. Do not assume it is only low statistical power. Verify:
  - the preregistered criterion;
  - the sampling;
  - the realised exposure;
  - the paired statistical units;
  - the false-alarm estimates.
- The campaign is considering an amended sentinel evaluation with more plain items and the same thresholds:
  - Is that statistically sound after seeing the first result?
  - How must the two results be reported?
  - Could the sentinel gate discard an informative difference between arms?
- Does arm d isolate target-specific cross-language redundancy?
- Do speaker diversity, phonetic context, recording conditions and realisations stay confounded?
- Is arm b's gain on Arabic sentences ordinary in-domain acquisition or transferable competence?
- Overall objective: strategically choose ~10–20 donor languages to maximise **reusable acoustic and articulatory
  capability**, not language count.
  - Are the atlas and U7 sufficient to guide this?
  - What gives the most information per GPU-hour?

### 4. EOS, duration and measurement

Separate these five categories:
- genuine model regressions;
- evaluation or reference errors;
- useful partial improvements;
- deployment blockers;
- scientific acquisition results that remain valid despite unrelated blockers.

Then:
- Recover and interpret the complete EOS F-arm results, plus whatever exists for R / RF.
- KC-4000: assess independently whether the shorter total duration is mainly lost silence or truncated speech.
- The Silero VAD is not ground truth. Propose a small, blind, independent annotation benchmark built on existing audio,
  with calibration and held-out validation subsets. Prefer a practical CPU-only solution that could become a reusable
  toolkit capability over another uncalibrated detector.
- Could useful parts of F, R, RF, earlier head refits, prompt preparation and guidance improvements be combined or
  distilled without bringing back multilingual regressions?

### 5. Lost opportunities

Audit the idea inventory and the older reviewer proposals against the latest findings. Identify:
- ideas dismissed prematurely;
- negatives obtained under defective training or evaluation contracts;
- partial successes never followed up;
- implementations that failed without refuting their hypothesis;
- positives hidden by aggregates or by unrelated gate failures;
- interpretations that should change given U2, U3 and V0;
- new interactions between directions that were kept separate.

For each important hypothesis currently considered failed or parked, state whether the evidence rejects:
- the hypothesis itself;
- one implementation;
- one configuration;
- or only its current evaluation.

Rank opportunities by:
- scientific value;
- likelihood of progress;
- cost;
- relevance to the final architecture.

### 6. Two objectives

- **A. Alpha / beta stabilisation:** an integrated, measurable and listenable candidate built from the useful
  post-release improvements.
- **B. Universal acoustic backbone research:** acquire, address, compose and reuse acoustic capabilities independently
  of language and speaker.

Deployment gates stay strict. Can cumulative acquisition be studied **scientifically**, under a separately labelled
protocol, on checkpoints that carry a known and unrelated EOS / duration-gate limitation, without bypassing or
unlocking any production gate? If so, specify that protocol.

## Deliverables (in your working directory)

- `INDEPENDENT_REVIEW.md`: findings, alternative interpretations, missed opportunities and constructive proposals,
  each labelled ESTABLISHED / PLAUSIBLE / SPECULATIVE / UNRESOLVED.
- `MISSED_OPPORTUNITIES.tsv`, with columns: hypothesis, previous_evidence, current_status, why_overlooked,
  proposed_followup, est_cost.
- `EXPERIMENTS_NEXT.tsv`, with columns: rank, id, mechanism, design, controls, expected_information, dependencies,
  gpu_hours, decision_rule.
- `INTEGRATION_RECOMMENDATIONS.md`: a concrete path to an integrated UPB candidate (A) and to a longer-term universal
  backbone (B).
