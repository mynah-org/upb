# Next

## Verified operating state — 2026-11-30

The remote status check through SSH aliases `dgx` and `dgx2` succeeded. The
existing tmux workers remain alive and own the queue. P0 is complete; A16 and
B18 have complete result files, while their generic worker status is
`INCONCLUSIVE` because exploratory entries lack pass-status declarations. The
failed retries are preserved with their exact causes. No direct process was
launched and no worker was restarted.

Next: separate CFG from EOS policy in the corrected guided sampler, using A16's
paired seeds/voices and the same carrier/OOD cases. A18 shows a large regime
duration difference (`-1.2 s` guided minus unguided median) and lower free CTC
target presence, so negative-CFG and Best-of-N must wait until this confound is
quantified. Do not treat queue completion, attention sharpness or generated
audio changes as a phonetic success.

## Reconciled scientific sequence

## Active execution correction — external packages

- C01 on DGX1 is the current capability-access oracle. Check gamma=0 parity,
  cap/EOS rates, random-direction and outer-carrier controls before reading any
  target cue. Do not launch Neon on-policy LoRA training from DSP scores alone;
  require independent recognition/listening confirmation.
- DGX2 is reserved for representation work. DeepSeek B1 is the cheapest
  independent re-key diagnostic and has a ready two-language DoReCo manifest
  with genuine speaker IDs and <=50-token segment sequences. Retry only after
  Agent B's device-safe patch passes CPU/real-model preflight. This is not a
  universal multilingual verdict.
- Compare DeepSeek A/B1/B2, Fable P1 and Neon Exp2 by control quality and
  checkpoint contracts. Prefer one verified migration trainer and one
  contextual/compositional mechanism; do not execute all matched matrices.
- FLEURS manifests remain excluded from speaker-generalization claims until
  source-level reader metadata is recovered. DoReCo is valid for bounded
  interface diagnostics but does not establish four-language transfer.

0. **P0 CPU pre-check:** complete; retain its byte-fallback and >50-token
   strata as constraints for the segmentation arm.
1. **A1–A4, Worker A:** consume A16's guided versus unguided × natural carrier
   versus isolated/OOD outputs, then run
   isolated/OOD input; historical positive/weak contrasts; relabelling;
   negative-phonetic-CFG and deterministic `z`-distance; best-of-N only with
   an independent selector. Use voices, seeds, transcript, acoustic,
   preservation, EOS, duration and listening readouts.
2. **B1–B2, Worker B:** consume B18's per-head artifact, then run exact
   tokenizer/segmentation audit and
   length-stratified inference-only arms. Bind simultaneous modifiers to a
   segment; test sequential modifiers separately. Extract per-head attention
   and mid-layer probes on Mixed23 and upstream English 24L.
3. **Gate:** no training until P0 and A/B artifacts exist. C24 remains a
   hypothesis; attention, negative CFG and best-of-N are not capability proof.
   Use real-speech class-blind measures, free recognition and listening; never
   CTC occupancy as duration; require held-out voices/contexts.
4. **Conditional training:** mixed-segmentation interface migration with
   correct EOS; matched atomic/factorized compact segments, shuffled and
   wrong-language controls, sequential/simultaneous holdouts, and optional
   dropout `E_lang`. Preserve C28–C30 as bounded design evidence.
5. **Conditional acquisition:** D1-style on-policy phonetic distillation if
   guided rollouts expose a selectable weak contrast. Defer SPARC, large
   auxiliary teachers, runtime dwell hooks and new controllers unless a
   preceding result justifies them. Target budget: 12–18 aggregate GPU-hours.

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

## Active continuation after integrity correction

The previous serial diagnostic gate is superseded. A23 is the behavioral-parity
generic serving control; A24 closes the guided CFG/EOS cell. In parallel, B19
tests the input unit and B20 trains the first matched atomic/factorized compact
interface. Attention-head discovery, negative CFG and a universal evaluator are
not prerequisites for this learning arm. After B20, load each residual through
the historical guided and generic paths and evaluate free-running realization,
neighbor preservation, held-out voices/contexts and serving overhead.

Current execution supersedes those queue labels: B30 is the corrected true
canonical-segment training run, and B31 completed its free-running evaluation.
A25's serialization-only failure is preserved and A26 recovered the manifest.
B31's large global duration expansion is a stability/preservation failure, not
phonetic evidence. The next implementation gate is the independent B32/A27
recognition checks plus preservation analysis;
teacher-forced loss or duration changes cannot promote the interface. If B31
is usable, the next training run must use the new contract tests and
independent prompt-row selection, then compare mixed segmentation, selective
lower-layer adaptation and held-out feature combinations.

Fable's B24/B25 review is integrated: the residual adapter family is retired
for the migration question. B37 was stopped before optimization for verified
same-text prompt leakage; B39 completed as the replacement diagnostic with an
explicit external prompt. The teacher keeps
original Unigram ids, the student receives stochastic mixed Unigram/canonical
segments, the expanded text LUT is trainable, and flow/EOS anchors accompany
backbone-z distillation. Fable P1's corrected DoReCo dry-run B41 passed; B42
and B43 completed as teacher-forced implementation diagnostics, B44 was
skipped at the priority boundary, and B45 exposed compact duration blow-up in
retention generation. DeepSeek, Neon and Fable packages are now READY and are
being integrated incrementally; their CPU tests and package contracts do not
constitute phonetic evidence. C01's first Neon run exposed a late
serialization defect and C02's first B1 run exposed a CUDA/CPU check defect;
both are preserved and require package-local fixes before retry.

## Resume audit after handoff commit `50fe4c9`

The persistent queues advanced independently: DGX1 completed the P4 replay
control and is training local contrast; DGX2 completed P1 compact training and
is running the queued matched free-running retention matrix. Preserve both
processes. When each becomes terminal, inspect `provenance.json`, `process.log`,
result/checkpoint hashes and all failure denominators, then append one concise
ledger record and classify implementation, infrastructure, measurement and
scientific outcomes separately. Do not add a new GPU arm until those terminal
artifacts are classified.
