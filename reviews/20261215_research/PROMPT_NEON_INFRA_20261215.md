# Neon High consultation — scientific infrastructure for cheap incremental acquisition (2026-12-15)

Role: co-investigator, not approver. Identify missing instruments, attack the
formulations below, propose alternatives and a priority order. Classify every
claim as MEASURED (in the inlined code/receipts) or HYPOTHESIS. Do not edit
anything, launch nothing, grant no GO. End with a clear verdict section:
BUILD NOW (CPU, high value), BUILD LATER, DO NOT BUILD (duplication), and the
single most valuable missing instrument if it is not in the list.

Context (MEASURED, from today's receipts): UPB is one compact shared phonetic
backbone; cheap incremental acquisition = acquire a new phonetic capability
from a small donor pool in ~100-500 steps, retain the parent languages,
compose unseen host x modifier combinations, reuse across speakers/languages.
Established today: French donor acquisition reaches PER 0.104 at 500 steps
(parent 0.351) but degrades by 4000 (0.144) with retention FAIL at 4k;
replay-composition (balanced vs control) falsified as stabiliser (B1 D1);
split-loss shows 4k = donor memorisation (train flow down, dev up) while
parent teacher-forced loss improves — retention PER loss is free-running
drift; operating point t*=500 steps. Encoder retains the base after modifier
projection (Probe P2, W2+PXZS1-4): collapse is downstream. A cosine-schedule
arm (B2B) is training now; its D2 readout vs control is pending.

## Gap analysis vs actual code (verify against inlined files)

1. Capability Atlas per checkpoint. EXISTS scattered: phonetic_coverage.py
   (symbolic pool inventory/hosts/combos), dataset_profile.py (gap vs base,
   exposure EXPECTED from steps x batch x share), identity_calib.py
   (calibrated per-segment positive share on posteriors, speaker-split AUC
   gate), verdicts.py (joint marked+identity cycle verdicts with twin gates),
   retention_curves.py (PER-level paired retention, gates). MISSING: one
   per-checkpoint artifact joining, per segment / host / modifier / contrast /
   context: symbolic coverage (donor+parent pools), effective exposure,
   acquisition (recall with CI), twin false alarm (with CI), retention delta,
   and an evidence grade (calibrated cell / uncalibrated / missing).
   Formulation proposed: atlas JSONL rows keyed
   (checkpoint_sha, segment, host, modifier, language, context_class) with
   n_target_scored, n_twin_scored, recall, false_alarm, Wilson CIs,
   coverage_min gate -> grade MEASURED / INCONCLUSIVE / NO_EVIDENCE;
   symbolic/exposure columns joined by name, never converted into competence.
2. Phonetic Transfer Matrix. EXISTS implicitly: retention_curves arm x
   language PER; Kabyle q/k probe cells; FX French curves. MISSING: trait-
   level matrix checkpoint-stage x (trait, recipient language/host): forward
   transfer (capability present zero-shot on untrained host/language),
   backward transfer (retention delta), asymmetry donor->recipient, usable
   retrospectively to choose future anchors/donors. Formulation: rows from
   (1) pivoted; forward = recall on untrained host with twin FA <= gate and
   donor-host recall gap reported (a smaller gap via worse donor is NOT
   independence); anchor score = empirical mean forward transfer over held
   traits, reported with its n and never extrapolated beyond measured traits.
3. Acquisition Cost Profiler. EXISTS: retention_curves gates vs step;
   dataset_profile expected-exposure formula; queue entries carry gpu_h
   estimates and realised durations. MISSING: quality/retention/EOS vs
   unique audio minutes, effective exposure, steps, GPU-seconds, EUR-ish
   cost in one curve set, and FIRST checkpoint satisfying ALL gates
   simultaneously (acquisition CI clause + retention macro/per-lang clause +
   cap clause), not minimum PER. Formulation: input = series of checkpoint
   readouts + gates file (reused format) + cost table (steps, unique donor
   minutes, exposure rows, gpu_seconds from queue/train logs); output =
   per-checkpoint gate vector, first_pass_step, and marginal cost between
   adjacent checkpoints; missing cell = INCONCLUSIVE blocks first_pass.
4. Phonetic Challenge Generator. EXISTS: build_twin_panel.py (plain twins
   from REAL rows), holdouts, dataset_selection --holdout-combo, prompt
   variants. MISSING: general generator emitting labelled panels: minimal /
   near-minimal pairs (one-segment substitution in IPA), unseen host x
   modifier combos (excluded from a stated training manifest), phonotactic
   OOD strata (clusters/positions absent from base), direct-IPA rows,
   length strata, pause/stress-marked strata. Reliability label per row:
   REAL_ROW (audio+IPA from a corpus manifest; ground-truth adjacent) vs
   SYNTHETIC_IPA (constructed IPA string, diagnostic only, no audio claim).
   Formulation: generator takes manifest(s) + exclusions + strata caps,
   refuses overwrite, emits panel JSONL + manifest of rules/hashes.
5. Activation & Intervention Toolkit. EXISTS: intervene.py (declared
   encoder-feature interventions via build_encoder wrap, spec-validated,
   marker-guarded, torch tests), weight_delta.py (group deltas/cosines/
   merges), split_loss_eval.py, cfg_tomography.py, encoder_context_probe,
   Probe P2 (encoder output retains base). MISSING: activation capture +
   layerwise similarity between checkpoints/conditions (linear CKA,
   orthogonal Procrustes residual, token-mean cosine), and patching /
   norm-clamp expressed in the same declared-spec system, reversible,
   inference-only, never modifying checkpoints. Formulation (CPU first):
   pure core over saved activation .npz (linear CKA + Procrustes + per-layer
   cosine with CIs by token bootstrap); GPU capture/patching runner is a
   separate preregistered diagnostic (P2 follow-up already named), NOT
   queued by this consultation.
6. Training Exposure Auditor (realised, not expected). EXISTS:
   exposure_audit2.py (STATIC manifest audit: encoder segments in corpora,
   spelling variants, holdout gates); dataset_profile expected exposure;
   trainer (upbn/acquire3.py) draw() shuffles donor/replay pools in epochs,
   checkpoint stores sampler state {order,pos,passes} + rng_python +
   exposure_rows=step*batch, but NO per-segment realised counts are logged.
   Formulation options: (a) offline reconstruction by replaying sampler+RNG
   from checkpoint (fragile, exact only if sampler code unchanged);
   (b) minimal trainer counters behind an opt-in flag (default off = zero
   behaviour change): increment per drawn row's encoder segments (already
   tokenised for the batch), dump counts at checkpoint; overhead O(tokens
   already computed). Which do you endorse, and what is the honest label for
   (a) on existing runs (expected/epoch-coverage bounds, not realised)?
7. Evaluation Artifact Store (lightweight). EXISTS: queue standalone.json
   entries with expect-artifact specs; per-run dirs exp/nc1/<ARM>/ with
   recognition.json/provenance; readout-input-*/ receipt jsons; ledger.
   MISSING: one read-only indexer producing a JSONL index over a runtime
   root: run id, checkpoint path+sha256(optional, mmap-safe flag), evaluator
   pin(s) from provenance files, panel manifest sha, seed, cfg/eos settings
   where recorded, artifact paths+hashes of small jsons, metrics summary
   pointers. No database platform, no copying/moving artifacts; rescoring
   and listening-pack assembly consume the index. Formulation: pure-python
   scanner, deterministic sorted output, --hash-large opt-in default off.
8. EOS & Temporal Stress Suite. EXISTS: eos_offline_roc.py (logged traces),
   completion_calib.py (content-completion controls on real audio),
   cfg_tomography.py, STIT eos_margin/ctc_tail/gross/content at the pin.
   MISSING: one UPB protocol classifying per-item temporal failure modes
   from EXISTING artifacts (recognition.json items: hit_max_frames, edits,
   ref_len; generation manifests; recognised text/IPA when present):
   premature stop (cap with tail deletions), missing stop (cap, low tail
   insertions), spoken tail, silent tail (needs audio measures: abstain
   without audio), repetition (recognised-token repetition when tokens
   present, else abstain), truncation, duration drift vs reference frames.
   STIT-generic measures stay in STIT; this is the UPB protocol layer over
   recognition artifacts. Formulation: categories with explicit
   available/abstain per item, paired deltas via STIT paired core reused,
   no new audio measurement code.

Questions: (Q1) Is the gap map right? What duplicates STIT atlas/inventory/
coverage_loss at the pin? (Q2) Atlas evidence grades: is Wilson-CI +
coverage gate enough, or do you want a posterior/three-valued rule?
(Q3) Transfer matrix: forward-transfer definition and anchor-score abuse risks.
(Q4) Cost profiler: first_pass with all gates incl. caps — too strict/lax?
(Q5) Exposure: (a) vs (b) vs bounds-only. (Q6) Activation similarity: CKA vs
Procrustes vs RSA for token-mean encoder/flow activations; what would
actually discriminate the P2 downstream-collapse claim?
(Q7) EOS stress: which categories are decidable from recognition.json alone?
(Q8) What is NOT on this list but missing for cheap incremental acquisition
(e.g. data-side titration curves, speaker-robustness cells, codec-domain
cells)? Rank BUILD NOW by value/cost/reuse. Keep the answer structured and
ground every code claim in the inlined files.
