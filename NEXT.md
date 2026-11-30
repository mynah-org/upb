# Next

## Verified operating state — 2026-11-30

The remote status check through SSH aliases `dgx` and `dgx2` succeeded.
`upb-queue-dgx1`, `upb-queue-dgx2` and the DGX1 collector are alive; both
queue workers report completed historical/inconclusive queues, and both GPUs
are at 0% utilization. No new job was launched and no worker was restarted.
The queues are therefore idle infrastructure, not an unclaimed experiment
slot. Preserve the workers and inspect their runtime ledgers before adding any
entry.

The next action is CPU-side R0 provenance/contract auditing. A GPU run is
allowed only after the verified model YAML/package versions, a source-tree
manifest for the non-Git runtime checkout, and the worker queue state are
recorded in the audit harness.

## Reconciled scientific sequence

1. Finish R0: record the captured Mixed23 YAML/tokenizer and prompt hashes,
   source-tree manifest, preprocessing, generic-vs-guided decoder behavior, CFG/noise/temperature,
   EOS/minimum/trailing-frame policy, and conditional/unconditional branch
   identities. Add executable EOS/mask/gradient-path contract tests.
2. Run the small matched corrected-inference matrix: immutable Mixed23, R2h
   where relevant, historical contrast-bench controls, representative failed
   probes, natural words/carriers, multiple voices and paired seeds. Keep
   old results with explicit confound classifications.
3. Reanalyze C24 per layer/head on development data first, then held-out
   natural carriers. Do not infer sparse alignment heads from the current
   all-head average; causal intervention is conditional on held-out alignment.
4. Recover Experiment B/B-prime and run the matched input-interface factorial
   with feature, language, residual-dropout and shuffled controls. Use the
   English 24-layer teacher as the initialization comparator.
5. Use C27–C30 as bounded mechanism evidence. If R0 and the evaluator gates
   pass, run the matched `/ɡ/` framewise arm, full preservation audit and
   held-out context/speaker/language controls. Do not call this end-to-end
   until the supplied phone sequence is removed.
6. Only after a teacher capability reaches the promotion levels, evaluate
   6/12-layer distillation, guidance baking, KV-cache consistency, mixed-
   language batching and actual serving overhead.

## Preserved historical handoff notes

The checklist below preserves the prior session's evidence and dependencies;
it is not a second execution order. The reconciled sequence above and
`PLAN.md` control new work.

1. C01–C30 evaluator gate completed on migrated Beja data plus recovered DoReCo
   phone spans: fixed-window
   speaker-disjoint AUC remained weak, local/global counterfactual responses
   were not separated even with 104 non-target pairs; C05 supplies only a
   synthetic duration-neutral positive control; C06's mini-lab decoded
   differences retain timeline-placement confounds; C07 supplies only mixed
   natural-speech representation evidence with mixed speaker-disjoint transfer;
   C08 rejects the current resampling edit as training supervision; within-
   utterance ratios were exploratory only; C09 does not rescue synthetic
   controlled supervision, and C10 finds no stable target-local waveform
   change in the decoded Phase 9 battery. C11 regenerates an immutable Mixed23
   endpoint battery, but every independent CTC target span is one frame and
   whole-output duration does not separate quantity. C12's isolated control
   separates a CTC token margin but not forced occupancy or decoded duration;
   it removes the preservation test and remains a ceiling diagnostic. C13
   validates the CTC margin on real/Mimi speech, but not generated local
   duration. C14's frame localizer is positive on real/codec calibration but
   produces multiple non-selective runs on generated speech. Do not promote
   the evaluator or model from these results. C15 supplies a generated-domain
   Mimi waveform positive control, not phonetic realization. C16 applies the
   temporal localizer to that control but does not cleanly distinguish target
   from matched control (43/64 vs 37/64 known-window hits); because the edit is
   arbitrary rather than a known vowel edit, this is an inconclusive evaluator
   control, not a phonetic result. C17 supplies a separate natural/codec
   calibrated /t/-/d/ voicing signal, but all generated target spans are one
   CTC frame and /d/ outputs are 40 ms shorter; keep it exploratory.
   C18 specificity controls show non-stop energy confounding and no reliable
   `/ɡ/-/k/` transfer; no reusable voicing claim follows.
   C19 keeps factorized place+voicing coding viable in pooled held-out natural
   features, but speaker-disjoint transfer is mixed and decoded composition is
   untested.
   C20 finds broad/nonlocal generated `/t/-/d/` counterfactual differences, so
   the C17 center-window score shift is not a promotion signal.
   C21's timestamp-free natural/codec localizer also fails generated-domain
   transfer and selects onset-like runs; do not tune on generated outputs.
   C22 separates vowel spectral quality but also fails pair-locality and
   neighboring-preservation checks; no generated phonetic capability is
   promoted.
   C23 finds broad matched hidden-state divergence, C24 finds low,
   early-peaking all-layer text-token attention without a compact target-local
   signal, C25 finds only marginally greater target-ablation concentration than
   context ablations with EOS changes, and C26's timestamp-free vowel localizer
   has weak presence calibration with zero median generated occupancy. The next
   architecture step must now build on C27/C28's bounded decoded place+voicing
   composition while replacing the supplied phone sequence, strengthening full
   neighboring preservation and testing Pocket-compatible inference. C29 shows
   that preservation is still incomplete; do not treat C28 as end-to-end
   language-to-audio evidence. C30 reduces leakage with a framewise `/d/`
   ablation but leaves `/ɡ/` and full preservation unresolved.
2. Use the recovered full-phone command and DoReCo provenance for future
   calibration; do not treat the 6,483 non-target spans as generated-speech
   evidence or as validated training supervision.
3. Preserve A03/A04 as negative controls: flow-only and EOS/context variants
   both alter free-running timing without stable local quantity control.
4. A06 also fails the same local-duration test after the 512-D `cond_embed`
   injection; the next DGX1 mechanism must model generated progress/EOS or use
   a stronger sequence-level objective, not another static plan residual.
5. A07 adds causal current-state plus memory and still fails duration
   stability; stop adding small controllers without a sequence-level
   alignment/EOS objective or independently measured local acoustic target.
6. Keep Spanish-r/quantity promotion closed: CTC exact-frame AUC 0.75 and
   Allosaurus duration AUC 0.523 are exploratory/negative diagnostics only;
   do not treat tool execution as calibration success; local-window AUC 0.639
   and 83.3% one-frame spans show insufficient localization/independence.
7. Replace the failed transcript-forced, natural/codec-only and simple
   text-attention and token-ablation localizers with blind/native comparison or validated
   generated-state alignment, then repeat C17 with explicit onset/closure,
   neighboring-content and EOS controls.
8. Select the next Worker B capability only with an independent real-speech
   evaluator or a compact blind/native comparison; do not optimize another
   latent proxy by default.
9. Run a separate unseen-speaker control if it can be matched without using
   known-speaker gains as evidence of phonetic acquisition.
10. Consolidate exact worker commands, manifests, GPU ledger and listening cases;
   preserve all attempted outputs and keep the campaign active.

11. Promote C27 only to a miniature-lab checkpoint: use its factorized
    place+voicing mechanism as the next controlled architecture candidate, but
   require a learned phone-sequence/progress/EOS mechanism, free-running
   language-to-audio inference, full neighboring-content preservation and an
   independent held-out language test before any UPB capability claim.

12. Handoff-only pending work: review C30, then optionally run the matched
    `/ɡ/` framewise ablation and preservation audit only after R0 and a new
    dependency-recorded queue entry. This was intentionally not launched.

13. Persistent execution remains active but idle: tmux `upb-queue-dgx1` and
    `upb-queue-dgx2` own the completed dependency-aware queues;
    `upb-runtime-collector` aggregates runtime ledgers. Do not manually
    advance entries or infer that idle GPUs authorize duplicate execution.

Handoff checkpoint: read `AGENTS.md`, `STATE.md`, `FINDINGS.md`,
`EXPERIMENTS.md` and `PLAN.md` before continuing. This handoff did not launch
new experiments. Legacy Vast source is now committed under
`scripts/vast_phase1_9/`; large Vast/DGX artifacts remain on the documented
evacuation trees.
