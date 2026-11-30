# Universal Phonetic Backbone Campaign

Canonical local research repository: `research/upb`.
Canonical branch: `research/upb`; historical handoff branch
`upb-dual-dgx-research-20261129` remains as a compatibility reference.
The parent release repository is read-only in this environment and is not
modified. Any execution mirror is configured locally; this directory is the
authoritative source and registry.

Status: active portable campaign; C01–C30 are recorded as evaluator,
controlled-supervision and compositionality diagnostics. No promotion gate has
passed. Immutable Mixed23 parent: SHA `08d0698a...840d7e`; tokenizer SHA
`d2acc81a...1f7d66`.

Execution update: P0 is complete. Corrected guided/unguided generation A16 and
per-head attention B18 are complete at the artifact level; their queue
classifier status is `INCONCLUSIVE` because these diagnostic entries did not
declare pass statuses. A13–A15 and B12–B17 are preserved as pre-artifact
implementation failures, not scientific negatives. The next decision uses
A16/B18 plus independent acoustic and recognition audits before negative-CFG,
Best-of-N or training.

## Current compact discriminative block

This is the current execution order. It is deliberately short and diagnostic;
the old C01–C30 queue below remains historical evidence.

0. **P0 CPU pre-check.** Audit tokenizer coverage, byte fallback, standalone
   frequencies, multi-phone pieces and prefix lengths for current Unigram,
   gesture and compact-segment-plus-modifier schemes. Add executable EOS/mask
   and gradient-path contract tests. Do not launch a run until the remote
   queue ledgers are rechecked.
1. **A1–A4 on Worker A.** On the verified guided decoder (`cfg=2.0`,
   temperature `.3`, EOS `-1.0`, countdown `1`), compare guided vs unguided
   and natural carriers vs isolated/OOD strings using Czech length/`ř`,
   Italian gemination, Spanish tap/trill, selected African contrasts and
   stop voicing. Add cross-language relabelling (`pˈerːo`) and a disposable
   negative-phonetic-CFG/deterministic-`z`-distance probe. Run best-of-N only
   with a held-out, real-speech-calibrated selector. Read out transcript,
   target cue, neighbor preservation, EOS, duration and intelligibility.
2. **B1–B2 on Worker B.** Run length-stratified inference-only segmentation
   arms: existing pieces, forced gesture/character only where native rows
   exist, and compact segments with simultaneous modifiers bound and sequential
   modifiers separately ablated. In parallel, extract all 24×16 attention
   heads plus mid-layer representations on Mixed23 and the upstream English
   24-layer teacher, with teacher-forced and guided free-running controls.
3. **Decision gate.** Treat negative CFG, best-of-N and attention as
   accessibility/alignment hypotheses, never proof of a motor primitive. Use
   real-speech class-blind instruments, free recognition and listening; never
   CTC non-blank occupancy as duration. Require held-out voices/contexts and
   report `>50`-token failures separately.
4. **Conditional implementation.** If A/B identify an accessible interface,
   migrate with mixed segmentation and corrected EOS supervision. Compare
   atomic vs factorized compact segments at identical granularity, with
   shuffled-feature, wrong-language, seen/held-out-combination and optional
   `E_lang`-dropout controls. Keep simultaneous and sequential composition
   separate. Use C28–C30 as design evidence, not end-to-end evidence.
5. **Conditional acquisition.** If guided rollouts expose a weak but selectable
   contrast, run the small D1-style on-policy phonetic distillation with
   multilingual replay. Defer SPARC, large auxiliary models, runtime dwell
   hooks and new controllers unless these cheaper paths fail. Budget the block
   at roughly 12–18 aggregate GPU-hours, subject to measured throughput.

The compact block runs on both DGX workers concurrently after P0. It is not a
new open-ended evaluator campaign and does not authorize modification of
immutable releases.

## Reconciled campaign control plane — 2026-11-30

The three independent reviews converge on an integrity reset, not on discarding
the campaign. The reset is now the dependency root for every new scientific
claim:

1. **R0 — executable provenance and inference contract.** Pin the actual
   Mixed23 YAML/package revision, tokenizer, prompt hash and preprocessing,
   then run a small matched matrix through the historical guided decoder and
   the generic `TTSModel` path. Record CFG branches, temperature/noise,
   minimum/EOS/countdown policy, trailing frames, cache feedback and text
   normalization. The local source verifies that C11–C25 call generic
   `TTSModel.generate_audio` without explicit CFG. The remote model YAML is
   now captured: float32 24-layer model, temperature `.3`, capitalization
   disabled, no EOS override (therefore source default `-4.0`), and no CFG
   field. Add CPU contract tests
   for prompt/target separation, branch identity, EOS policy and mask parity
   before any adaptation run. Remote workers are currently alive and idle with
   completed queues; do not start a duplicate until the queue manifest and
   runtime ledger are rechecked.
2. **A — recovered capabilities and evaluator baseline.** Reproduce the
   validated guided contrast bench on natural words/carrier sentences, using
   R2/R2h/Mixed21 where appropriate and immutable Mixed23 controls. Include
   Czech `ř`/quantity, Italian quality/gemination/stress, Spanish tap/trill,
   Yoruba tone, Luganda quantity where measurable, and stop voicing. Use
   multiple voices and paired seeds. Keep historical positives (Stage U,
   D1, native listening, real/Mimi controls) and classify each old negative as
   valid, diagnostic-only, or requiring corrected reproduction.
3. **B — internal alignment and causality.** Re-run C24 under R0 on natural
   words/carriers, retaining per-layer/per-head voice-prefix, text,
   generated-history, absolute and text-normalized attention plus EOS bounds.
   Select heads only on development data; compare position, monotonic, duration,
   random-subset and all-head baselines on held-out speakers/contexts/languages.
   Only if alignment survives this test, try layer-specific logit bias,
   masking, activation patching and phone swaps with neighbor/voice/EOS gates.
4. **C — universal input interface.** Recover Experiment B/B-prime exactly,
   then compare in one matched factorial: current IPA pieces; language-tagged
   pieces; atomic segments; factorized articulatory/suprasegmental features;
   the same with language realization; and a small regularized atomic residual.
   Audit the feature inventory and G2P labels, use shuffled-feature and
   residual-dropout controls, and test distillation into the existing backbone
   before joint adaptation. Compare Mixed23 with the official English 24-layer
   teacher, not the default 6-layer student. Measure sequence length, prefill,
   KV memory and serving cost.
5. **D — grounding and acquisition.** Only after a representation probe shows
   need, calibrate multilingual SSL/phonetic-recognizer targets on real speech;
   SPARC is deferred unless its coverage is demonstrated for the target
   contrasts. Auxiliary heads must use shuffled-target controls and be judged
   by free-running phonetic realization, not auxiliary loss. Extend Stage U
   with capability exposure, contrast density, contextual diversity, speaker
   coverage and G2P audits; batch-one smoke runs cannot establish acquisition
   ceilings.
6. **E — causal alternatives and promotion.** Preserve C27–C30 as bounded
   miniature evidence. Complete matched framewise `/d/` and `/ɡ/` controls only
   after R0, then test full neighboring preservation, held-out contexts,
   speakers and a language. In parallel, use real/Mimi oracle splicing,
   teacher-forced swaps and duration-forced controls to separate codec,
   decoder and representation ceilings; use on-policy editors only when the
   oracle mechanism is positive. Promote only through Levels 1–7, ending in
   free-running transfer, compositional generalization and efficient acquisition.

This ordering is a single dependency graph: R0 gates A–E; A supplies calibrated
positive/negative controls; B can justify causal alignment interventions; C and
D test reusable representation and acquisition; E decides whether the result
is a backbone capability or only a diagnostic. C28–C30 are evidence in this
graph, not a completed UPB route.

## Workstreams

- Worker A: Pocket timeline conditioning, explicit occupancy/progress,
  local preservation/EOS controls. Results must remain under the worker-A
  directory.
- Worker B: factorized phonetic acquisition laboratory, positive control,
  then one held-out composition test. Results must remain under worker-B.
- Coordinator: shared evaluator contract, hashes, matched denominators, GPU
  ledger, cross-worker comparison and consolidation.

## Gates

1. Preflight GPU/storage/runtime and immutable hashes: PASS on both DGX.
2. No new run may modify `hf_v3`, tokenizer or release worktrees.
3. A waveform/latent change is exploratory until independently calibrated;
   promotion requires local contrast evidence plus neighboring-content, EOS and
   held-out checks.
4. Every run records seed, parent hash, data manifest/hash, trainable parameter
   count, effective steps, GPU time, peak VRAM, output denominator and failures.

## Historical queue and completed campaign

The entries below preserve the original queue and its interpretations. Their
`[next]` labels are historical and are superseded by the R0→A→B→C→D→E control
plane above; no new run is implied by this list.

- [done/exploratory] Worker A: contextual Pocket timeline intervention; altered
  trajectories but failed duration/preservation stability.
- [done/exploratory] Worker B: cross-speaker factorized mini-lab; weak
  generalization and no calibrated promotion.
- [done/exploratory] Worker B: same-speaker diagnostic; improved latent error,
  confirming speaker variation as a confound rather than phonetic success.
- [done/exploratory] Worker B: matched 2x2 atomic/factorized ×
  speaker-conditioned/unconditioned mini-lab; explicit speaker factor reduced
  held-out latent error, but decoded short/long controls had identical length
  and no phonetic promotion.
- [done/negative] Worker A: free-running evaluation of EOS-aware timeline arms.
- [done/inconclusive] Coordinator: decoded-audio audit, held-out base-vowel
  quantity composition, speaker-disjoint transfer and synthetic-intervention
  distribution checks are recorded as C06–C08; no promotion followed.
- [next] Worker B: select a new capability only after defining a real-speech
  evaluator and decoded control that preserve neighboring content; do not
  escalate latent loss alone.
- [done/diagnostic] Worker B: CTC posterior calibration on Spanish `r`/`ɾ`.
  Exact aligned-frame AUC was 0.75 (8 `r`, 46 `ɾ`), but local-window AUC
  dropped to 0.639 and 83.3% of spans were one frame; labels remain
  transcript-derived forced-alignment labels. This is not a promotion metric.
- [next] Worker B: choose a contrast with independently inspectable acoustic
  evidence or prepare blind native comparisons; do not escalate Spanish `r`
  on the current one-frame CTC proxy.
- [done/negative] A01 terminal-EOS and A02 EOS-preservation controls: neither
  achieved local quantity control; do not spend further steps on EOS loss alone.
- [done/inconclusive] A03 matched flow-only control: target teacher-forced
  losses decreased, but free-running durations remained unstable and global;
  EOS-aware terms were not the sole source of the drift.
- [done/inconclusive] A06 later flow-hidden injection after `cond_embed`:
  causal and lower-parameter than A03, but free-running duration ordering still
  failed. Do not promote hidden-space trajectory changes as phonetic control.
- [done/inconclusive] A07 causal current-state controller with elementary
  recurrent memory: JVP-compatible and timestamp-free at inference, but still
  unstable across seeds. GRUCell was rejected operationally because fused
  forward-mode AD is unsupported on GB10; the replacement recurrence is saved.
- [done/exploratory] B04 Spanish/Italian microcorpus baseline and blind
  material: 40/40 generations; current CTC calibration remains too weak for
  promotion.
- [done/inconclusive] B03 held-out `h`-context composition: contextual inputs
  improved global MSE but worsened the held-out target metric; no transfer
  claim.
- [next] B05 select a second capability only after defining a real-speech
  calibration/control, rather than optimizing another latent proxy.
- [done/inconclusive] B05 CTC-span Spanish `r` pilot: alignment enabled the
  run, but short-span target aggregation and calibration were insufficient for
  a repair claim.
- [done/diagnostic] B06 repaired empty-target aggregation and re-evaluated B05;
  the target flow loss is finite, while generated CTC remains forced-label
  evidence only.
- [next] B07 select a capability with an independent acoustic evaluator, or
  obtain blind native comparisons; do not keep escalating Spanish `r` on the
  current proxy.
- [done/diagnostic] B07 CTC posterior separation calibration: moderate exact
  separation but weak locality/independence; no Spanish-r promotion.
- [next] B08 select a capability with an independent acoustic evaluator, or
  obtain blind native comparisons; do not keep escalating Spanish `r` on the
  current proxy.
- [done/negative] B08 audit of the existing Italian quantity path: the six
  `kː`/`tː` CTC target spans were all one frame, so this microcorpus cannot
  supply independent duration supervision or promotion evidence.
- [done/negative] B09 Allosaurus IPA calibration on 169 annotated Beja targets:
  the recognizer executed, but its decoded vowel duration gave AUC 0.523
  (123 valid targets), so it is not a promotion evaluator.
- [next] Worker A: only after a usable positive control, compare an EOS/local
  preservation-conditioned timeline; do not repeat static residual or
  unregularized occupancy runs.
- [active] Coordinator: generated-speech evaluator, hashes, matched
  denominators, GPU ledger and consolidated blind material.

Queue manifests: `queues/dgx1.json` and `queues/dgx2.json`. Entries are
dependency-aware; a pending entry is not claimed as executed until its command,
artifacts and evaluation record exist in `EXPERIMENTS.jsonl`.

## Persistent execution infrastructure (active)

The canonical branch contains `scripts/queue_worker.py` and
`scripts/runtime_collector.py`. The persistent manifests configure 12 DGX1
entries and 11 DGX2 entries. Workers run independently in tmux, preserve
historical entries, progress pending entries after PASS/FAIL/INCONCLUSIVE
results, and write per-run provenance, logs, result hashes, resource snapshots,
timeouts and checkpoints. DGX1's collector best-effort merges both ledgers into
one shared JSONL snapshot. This infrastructure status is not an experiment
promotion claim.

## Original scientific objective

Determine whether a compact shared multilingual Pocket-TTS acoustic backbone
can acquire, expose and selectively repair reusable phonetic capabilities
through explicit phonetic identity, language realization and context, without
duplicating a full model per language. The desired UPB endpoint is one shared
backbone with cheap composable capability/language packs, controllable IPA
realization, minimal interference, incremental onboarding from 21 to N
languages, and streaming/mixed-language serving. WER/CER are supplementary;
phonetic claims require independent acoustic or blind/native evidence.

## Completed work consolidated for handoff

- Vast Phases 1–9 established the official Mixed23 loader/training lifecycle,
  direct IPA/tokenizer audits, selective lookup/residual/factorized steering,
  DoReCo supervision, Mimi codec oracles, local-loss tests, LoRA diagnostics,
  dynamic per-frame/oracle conditioning, explicit timeline conditioning and
  XLSR/Allosaurus calibration attempts. See `FINDINGS.md` and
  `EXPERIMENTS.md`; source is committed under `scripts/vast_phase1_9/`.
- Distributed matched controls A01–A12 and B01–B11 are preserved with queue and
  runtime provenance. The queue workers and collector are live but idle; no
  claim of completed phonetic promotion follows from their status.
- The strongest candidate is text-derived explicit timeline conditioning
  (Phase 8 atomic arm), but Phase 9 residual preservation was negative and the
  candidate remains exploratory.

## Prioritized open TODOs for the next session

- [x] Run the evaluator/counterfactual gate on the migrated Beja data. The
  fixed-window and counterfactual controls are inconclusive; C03's ratio
  signal is exploratory only.
- [x] Recover the full phone-span manifest and rerun the counterfactual gate with
   a real non-target-phone control and explicit failure denominator. C04 recovered
   7,980 spans with 104/104 non-target pairs, but local/global responses remained
   inseparable; this does not promote the evaluator.
- [x] Add a duration-neutral synthetic locality positive control. C05 separates
   target from non-target edits with exact total-duration preservation; natural
   and generated-speech calibration remain open.
- [x] Independently audit the historical mini-lab decoded controls. C06 records
   target-window differences and neighboring-context changes without promoting
   them as local quantity realization.
- [x] Run a held-out natural-speech composition probe across five base vowels.
   C07 keeps factorized quantity coding viable as a pooled hypothesis, but
   speaker-disjoint transfer is mixed and decoded/free-running compositionality
   remains unestablished.
- [x] Compare controlled interventions with natural acoustic distributions. C08
   rejects the current resampling edit as validated training supervision while
   retaining it as an evaluator sensitivity control.
- [x] Test a pitch-preserving duration-neutral intervention. C09 reduces
   non-duration artifacts but fails the local duration control; controlled
   supervision remains diagnostic only.
- [x] Independently audit the preserved Phase 9 decoded battery. C10 finds no
   stable target-local waveform change despite prior latent/trajectory effects.
- [x] Generate a fresh immutable-endpoint quantity battery with public voice
  controls. C11 reproduces 64 decoded pairs, but the independent CTC localizer
  collapses every target to one frame; no generated-speech promotion follows.
- [x] Run an isolated quantity ceiling control. C12 finds a CTC token margin
  without a corresponding forced-span or decoded-duration effect; this keeps
  localizer development viable but does not establish acoustic realization.
- [x] Calibrate the CTC quantity margin on real and Mimi-reconstructed Beja
  speech. C13 passes the classification control with speaker-disjoint AUCs,
  but generated local duration and preservation remain unverified.
- [x] Calibrate a temporal CTC-feature localizer on real/codec spans and apply
  it to generated files. C14 passes in-domain frame AUC but produces multiple,
  non-quantity-selective generated runs; the generated gate remains open.
- [x] Run a generated-domain Mimi intervention positive control. C15 shows
  exact 80-ms local edits with zero prefix error and measurable suffix effects;
  this validates waveform sensitivity but not phonetic realization.
- [x] Apply the calibrated temporal localizer to the generated-domain codec
  control. C16 does not cleanly distinguish the known target/control windows;
  the arbitrary duplication is not a phonetic label, so generated quantity
  localization remains unvalidated.
- [x] Calibrate and run an independent stop-voicing endpoint diagnostic. C17
  gives a promising /d/ versus /t/ score shift with near-preserved neighbors,
  but all generated target spans are one CTC frame and duration shifts remain;
  no local phonetic promotion follows.
- [x] Run stop-voicing specificity controls across non-stops and a held-out
  place contrast. C18 finds non-stop energy confounding and no reliable
  `/ɡ/-/k/` transfer; do not promote the C17 score as reusable voicing.
- [x] Run a matched factorized-versus-atomic stop composition probe. C19
  favors factorized place+voicing coding in pooled held-out natural features,
  but speaker-disjoint transfer is mixed and decoded composition remains open.
- [x] Audit matched generated `/t/-/d/` counterfactual locality without oracle
  timestamps. C20 finds broad/nonlocal differences, so the C17 center-window
  shift is not a promotion signal.
- [x] Train and apply a timestamp-free natural/codec stop localizer. C21 has
  strong in-domain AUC but selects generated onset-like regions rather than
  targets; do not tune it on generated outputs or promote this route.
- [x] Test an independent vowel spectral-quality capability. C22 separates
  `/i/` from `/a/` strongly but fails the timestamp-free locality and neighbor
  preservation audit; treat it as property measurement only.
- [x] Capture matched generated flow hidden trajectories and EOS decisions.
  C23 finds broad hidden divergence rather than a compact target-local state;
  use this to guide alignment design, not as phonetic evidence.
- [x] Audit generated-frame causal attention to the requested text token.
  C24 finds low, early-peaking all-layer attention with no compact target-local
  alignment; do not treat token attention as a phonetic localizer.
- [x] Run matched native leave-one-token-out causal ablations. C25 finds only
  marginally greater target-ablation concentration than context ablations, with
  broad peaks and EOS/frame-count changes; do not promote token influence as
  generated-state alignment.
- [x] Test a timestamp-free vowel frame localizer. C26 retains natural/codec
  vowel-quality classification but has weak vowel-presence localization and no
  median generated occupancy; do not promote it as a generated localizer.
- [x] Run a decoded miniature composition test with held-out `/d/` and `/ɡ/`.
  C27 is positive and reproducible across two seeds: factorized place+voicing
  produces target-local decoded counterfactual deltas while atomic controls do
  not. Keep it bounded to oracle timelines; free-running transfer and full
  neighboring preservation remain open.
- [x] Remove oracle timing from the miniature composition test. C28 uses a
  text-only duration predictor and retains the factorized decoded effect, but
  the phone sequence is still front-end supplied; Pocket end-to-end generation
  and language transfer remain open.
- [x] Audit waveform preservation for the no-oracle miniature counterfactual.
  C29 finds target-window effects larger than outside effects but substantial
  outside changes; full neighboring preservation remains an explicit gate.
- [x] Test a framewise factorized locality ablation on held-out `/d/`. C30
  reduces outside leakage while retaining the decoded effect, but leakage is
  nonzero and `/ɡ/` validation remains pending.
- [ ] Establish a robust generated-speech evaluator for at least one capability,
   preferably using speaker-disjoint real/codec calibration plus independent
   local acoustic measures. Keep the XLSR/Allosaurus limitations explicit.
- [ ] Reproduce the Phase 8 atomic timeline battery only after fixing evaluator
   localization and global duration/EOS confounds; include neighboring-phone,
   speaker, context, seed and completeness controls.
- [ ] Replace the failed transcript-forced, natural/codec-only and simple
   text-attention and token-ablation localizers with blind/native comparison or a validated
   generated-state alignment, then repeat C17 with explicit onset/closure and
   EOS controls before treating the voicing signal as learned local realization.
- [ ] If a positive free-running signal survives those controls, test a genuinely
   different preservation/objective mechanism or generated-state alignment;
   do not repeat static residual/gain sweeps or the rejected norm penalty.
- [ ] Integrate the C27/C28 factorized mechanism with a learned phone sequence,
   progress and EOS path, then test an excluded phone/context and donor-only
   cross-language transfer. A route change or latent MSE change is insufficient.
- [ ] If resuming, run the matched `/ɡ/` framewise ablation and a full
   neighboring-content audit before changing the miniature architecture.
- [ ] Decide whether the factorized representation is worth promotion only after
   an acoustic capability is verified. Preserve disabled-path parity and
   serving/streaming measurements.
- [ ] Keep the 21-to-N onboarding procedure scoped to frontend, reusable
   capability, language correction and genuinely missing-capability stages;
   do not claim inventory/tokenizer coverage as acoustic competence.
- [ ] Before each GPU run, add a hypothesis, matched controls, budget and exact
   artifact path to the registry. Update `STATE.md`, `NEXT.md` and this plan
   after completion or failure.

## Execution correction — 2026-11-30

Serving-regime recovery and interface learning are concurrent tracks. A23
supplies the exact historical generic control and A24 supplies the missing
guided CFG/EOS cell. B19/B20 proceed independently: B20 preserves the shared
backbone, compares zero-initialized atomic and factorized residual interfaces,
and uses a masked terminal frame for positive EOS supervision. Teacher-forced
loss is only a learning diagnostic; follow-up free-running, preservation,
held-out and cross-language tests remain mandatory.

The implementation correction is now explicit: B24/B26 used existing tokenizer
spans and remain smoke diagnostics. B30 is the first actual simultaneous
canonical-segment interface. Its contract fixes ASCII/IPA `g`, NFC, tone
identity and boundary leakage, and serializes the learned vocabularies. The
independent prompt-row correction is required for subsequent training; B30
predates that correction. B28's pre-update ID failure
and A25's post-generation serialization failure remain infrastructure records,
not scientific negatives.

## External executable packages — integrated execution policy

DeepSeek, Fable and Neon packages are now READY and have been independently
inspected. DeepSeek's shared vocabulary/data/check suite and B1 re-key ratio
are preferred for compact diagnostic controls; Fable P1 remains the stronger
serialized migration contract and real Pocket dry-run reference; Neon Exp1 is
the primary capability-access oracle, while Neon Exp2 is retained as the
contextual non-linear factorized competitor. Their CPU tests are
implementation evidence only.

Run two owned workstreams concurrently: DGX1 runs the corrected historical
guided capability oracle and only its justified on-policy follow-up; DGX2 runs
the cheapest valid representation diagnostic, then one selected migration or
contextual-composition arm. Every external package must record checkpoint,
tokenizer, Pocket checkout, decoder settings, manifest hashes, prompt
provenance and device/gradient checks. Classify package failures as
infrastructure or implementation before scientific interpretation.

The first DeepSeek B1 data track uses verified DoReCo `eng` and `bej` speakers,
speaker-disjoint train/test rows and <=50-token segment sequences. It is a
bounded two-language re-key diagnostic because the current laboratory corpus
does not provide four verified languages with independent speaker metadata.
FLEURS' first TSV field is excluded as speaker identity after conflicting
gender metadata was observed. No package may silently restore that metadata or
use same-text prompts.
