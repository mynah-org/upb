You are an independent ML/scientific co-reviewer. Read-only review: do not edit, run commands, or launch jobs. Confirm receipt by echoing END OF INPUT and file count in your first line.

=== FILE 1: REPLAY_DESIGN section 4 (share x dose frontier) ===
## 4. Share × dose frontier experiment (next LAN window, preregistration-ready)

Design rule carried from PLAN §13.32: intermediate AR share / protected
extension, pre-registered before queueing, gates copied from PREREG_V2/V3.1
**forms unchanged** (point gates; the cluster-bootstrap CI-lo leg remains
open exactly as in V2/V3.1 — reported beside points, never substituted).
Parent, recipe, donor manifest, seed (23) identical to KAEJ1/KAEJ2AR2:
`SEQSTEP5D3AAR-S23/checkpoint_003000.pt` EMA, VELDIST8, scope joint,
twin-weight 0, anchor-vel 1.0, anchor-eos .01, flow-batch-multiplier 4,
`--max-replay-rows 4000`, saves 100/250/500/1000 (+1600 on extended arms;
constant-LR caveat as PREREG_V2). Every new donor arm is paired with an
FS0-analog (donor-share 0) at matched steps/pool — the V2/V3 control
discipline. Existing cells are reused, not retrained: KAEJ1-D1000
(AR 0 draws, donor 2000), KAEJ2AR2-D1000 (AR ~639, donor 2000),
KAEJ1FS0/KAEJ2FS0AR controls.

### 4.1 Arms (staged; stop rules §4.3)

| arm | pool | steps | donor draws | expected AR draws | new trainings |
|---|---|---|---|---|---|
| B1 | v2 3021 + **180** AR rows (=3201) | 1000 | 2000 | 6000×180/3201 ≈ **337** | donor + FS0 |
| B2 | same 3201 | **1600** | 3200 | 9600×180/3201 ≈ **540** | donor + FS0 |
| B3 | v2 3021 + **360** AR rows (=3381) | **1600** | 3200 | 9600×360/3381 ≈ **1022** | donor + FS0 |

Separations built in: B1 vs KAEJ2AR2 isolates **share at fixed dose** (337 vs
639 AR draws, donor 2000 both). B2 vs KAEJ2AR2 isolates **dose at ~similar
absolute AR draws** (540 vs 639) with donor 3200 vs 2000. B2 vs B3 isolates
**AR share at fixed donor dose 3200** (540 vs 1022 draws; 5.6% vs 10.6% of
replay). The 180-row subset must be stride-subsampled from the same audited
AR train file with a fresh overlap receipt (filename/text/speaker vs dev
panel + ar500, as PREREG_V3 v3.1) and exposure_contract pre-train PASS before
queueing.

### 4.2 Gates (copied forms, D-primary checkpoint = final step; intermediate saves diagnostic)

- **AR leg (V3.1):** paired median dPER vs parent ≤ +.01 AND vs FS0 ≤ +.01
  AND aggregate dPER (err/ref) vs parent ≤ +.015. FS0 vs parent < −.015
  flags masking → verdict INCONCLUSIVE unless donor-vs-FS0 ≤ +.01 also holds.
- **ka H1 leg (V2/V3.1):** lab+vel EJ recall ≥ .40 each AND Δ vs FS0 ≥ +.30
  points (CI-lo ≥ +.20 leg still open, reported not gated), generation
  ASP-FA ≤ .10, VOI-FA ≤ .10, alignment coverage ≥ .50 with Manski bounds.
- **Collateral (V3.1):** PT100/DE100/ES100 paired median dPER ≤ +.01 each +
  replay-FA on PT/DE/ES; EOS cap rate ≤ .02 and duration-ratio median within
  ±.05 of parent on AR and ka panels.
- **STOP-harm (V2):** EOS-guardrail breach at step 500 → no extension, no
  further arms in that stage.
- **Partial/Pareto (V3.1):** AR dPER in (+.01, +.03] with ka pass, or either
  leg failing at any donor dose → Pareto report, no promotion language, no
  intra-amendment sweep.

### 4.3 Adaptive staging and what each outcome distinguishes

**Stage 1 — B1 pair (~1.5 GPU-h).**
- AR ✓, ka ✓ → protection threshold ≤337 draws at donor 2000: operating
  point exists at half share; §3 allocator takes m_AR ∈ [337, 639] bracket.
  **Stop; B2/B3 not run.** Distinguishes cheap-share protection from the
  KAEJ2 point-drop being noise/high-share cost.
- AR ✓, ka vel ✗ → share axis exhausted for acquisition; dose binding →
  run Stage 2a (B2).
- AR ✗ → threshold ∈ (337, 639] at donor 2000 → run Stage 2a (B2 tests
  whether 540 draws protect at the higher donor dose 3200).

**Stage 2a — B2 pair (~2.2 GPU-h; donor 3200, AR ~540).**
- ka ✓, AR ✓ → extended dose compensates at moderate share ("protected
  extension" of PLAN §13.32 realized). **Stop; B3 not run** unless the
  preregistration pre-commits B3 as ratio confirmatory (recommended: run
  only if B2 passes, as the m_c ∝ donor-dose test).
- ka ✗, AR ✓ → run Stage 2b (B3): at fixed donor 3200, AR 540→1022.
- AR ✗ → required AR draws scale with donor dose (interference ∝ dose,
  S72-07 curve) → B3 preserves the KAEJ2 ratio 639/2000 ≈ 1022/3200 ≈ 1:3.1.

**Stage 2b — B3 pair (~2.2 GPU-h; donor 3200, AR ~1022).**
- AR ✓, ka ✓ → ratio-invariant protection + dose-extended acquisition:
  the frontier's operating point is dose extension at fixed AR:donor ratio.
- ka vel worse than B2 at same donor dose → AR share itself costs
  acquisition (gradient competition / dilution at fixed dose): remedy is
  the §3 allocator with stratified quotas or capability-targeted rows
  (fewer, denser AR rows), not more steps.
- ka ✗ at all (share, dose) cells → Pareto persists across the grid:
  close the ka-line dose/share axis; route per PLAN §13.32 (Amharic
  measurer-first prep unchanged; capability-allocator design with
  stratified sampler becomes the next preregistration, not a sweep).

**Envelope:** Stage 1 ≈1.5 GPU-h, Stage 2a ≈2.2, Stage 2b ≈2.2; worst case
≈5.9 GPU-h (1000-step training ≈0.6 GPU-h from PREREG_V3's "2 trainings
~1.2 GPU-h", 1600-step ≈0.96; generations ~0.15 GPU-h/arm from V3's 0.3 for
two arms) against 157.438 GPU-h remaining at the §13.32 close. Estimates are
extrapolations of the V3 envelope, labelled as such (§6). Readouts run on
the worker chain (generation → scoring → readout), SHA-256 verified per
script per repo rule 10; this Mac window queues nothing.


=== FILE 2: EOS_TAXONOMY section 4 (next EOS intervention) ===
## 4. Next EOS intervention: one primary, one fallback (not threshold-delay)

Constraints every candidate must respect (all measured, §1): premature-side
headroom is zero on PT+AR (oracle 0/18, 0/30); the remaining content defects
are late/silent-tail, cap, babble/extra and (unmeasured) internal omission;
under TF the head already suppresses when content is missing and fires at
warp completion (§71b) — the defect is closed-loop; frozen free-run states
carry no *linear* remaining-content signal beyond elapsed+length
(partial dR² ≤0 in 5/6 E6 cells; elapsed alone R² 0.52–0.71); TF-trained
probes track acoustics, not the text plan (M1 terminal AUC 0.29–0.52 on
suffix/mismatch; variant-(a) p_hat AUC 0.72 on now-known-content-complete
proxy labels, m_hat null). Ranking criterion: discriminating power per GPU-h
for the *first* test (DESIGN_NOTES.md), re-ranked after the oracle.

| candidate | first test | est. GPU-h | prior against | verdict |
|---|---|---|---|---|
| **A. Residual-content aux head, frozen backbone, free-run captures** | elapsed-matched readout vs clock/VAD baselines on existing captures (§4.1) | 0–1.0 | E6 linear-z negative narrows, does not close, MLP/multi-tap/word-target forms | **PRIMARY** |
| B. EOS-logit calibration refit on free-run trajectories (D1-form) | diagnose→fit→validate on child free-run states, late/cap labels (§4.2) | 0.6–1.0 | grafts inert; bias cure falsified; pooled refit validate-failed once (SEQSTEP4AR) | **FALLBACK** (conditional fire) |
| C. Terminal-content hard negatives in replay | matched 500-step arms (DESIGN_NOTES #3) | 3–5 + builder review | TF suppression already exists (TRUNC_ONLY); free-run form needs rollout machinery absent from `acquire3.py` | DEFERRED (becomes live only if A is positive) |

### 4.1 PRIMARY — residual-content auxiliary-head screen (frozen backbone, free-running states)

- **Hypothesis:** a remaining-content signal exists in the child's free-run
  states beyond elapsed time and acoustic-end cues, readable by a small head
  the EOS head does not currently use (H_readout). If true, training-time
  auxiliary supervision or head-level use has something to work with; if
  false at adequate readout capacity, every head/calibration route is dead
  for this backbone and only trajectory-level retention (§3.1 rule 4) or
  acceptance remains. E6 tested linear reads of z; this screen extends to
  MLP heads, multi-tap features (z, L12, L20, z+L12+L20 — the variant-(a)
  taps), and word-level targets (LEVEL2 L0/L1 forms), on **free-run** states
  with GEN-domain labels.
- **Data:** existing FREECAP/pt captures (D3A3000, 100 items, H taps + Z
  stored, `VARIANT_A_FREERUNNING_NOTE.md`) with labels from the oracle
  alignment spans (`end_frame_by_phone` in `oracle_v1.json`): per-frame
  remaining phones, binarized 0-left vs ≥2-left. Training and test both
  GEN-domain, speaker-disjoint (even/odd speakers, screen_a convention) —
  RT-trained heads are prohibited by the measured RT→GEN collapse
  (AUC 0.357–0.675, three contrasts below chance). AR arm joins only if its
  captures store H taps; verifying that is a CPU prerequisite check, and a
  capture block (anchored ≤0.6 GPU-h, §2.5) is costed if absent. No phone
  interpolation inside words; word targets from words[] spans only.
- **Matched controls / baselines (every table):** (i) clock f(t) =
  elapsed frames (+ prompt length Lsym); (ii) VAD/silence-energy + elapsed
  (acoustic-end cue predictor); (iii) the EOS logit itself as a predictor;
  (iv) shuffled-target negative. Primary evaluation is **elapsed-matched**:
  0-left vs ≥2-left pairs at the same elapsed frame t, where a pure clock
  scores AUC 0.50 by construction.
- **Gates (‡ proposed, pre-register before fitting):** G1 elapsed-matched
  AUC ≥0.80 with utterance-bootstrap lo95 ≥0.75 **and** ≥ best clock/VAD
  baseline +0.15; G2 cross-condition transfer (TF-fit → free-run, or PT-fit →
  AR) AUC ≥0.75; G3 non-regression of the backbone is vacuous (frozen) —
  instead, specificity recorded: deranged-plan cells expected ≈0.50
  (faithful wrong-plan generation, variant-(a) correction), not a failure.
- **Falsifiers:** best head ≤ best baseline +0.03 ⇒ H_readout dead for the
  tested taps/forms (primary killed; do not escalate readout capacity
  post-hoc — a larger head is a new pre-registration). TF-positive /
  free-run-negative ⇒ closed-loop-specific absence (the §66 pattern);
  no serving or controller use. Any positive is a *screen* result:
  promoting it toward a controller or aux training requires the battery v2
  content leg (§4.3 traps) under its own pre-registration.
- **GPU-h:** 0 on existing PT captures (CPU fits); ≤+0.6 if an AR capture
  block is needed; +~0.4 for a transfer-validation generation block if G2
  needs fresh gens (LEVEL2 anchor). Screen total **≤1.0 GPU-h** (±50%).

### 4.2 FALLBACK — EOS-logit calibration on free-running trajectories (D1-form, late/cap-labelled)

- **Hypothesis:** the linear EOS head, refit *only* on the child's own
  head-silenced free-run states labelled from generated-audio content end,
  restores stopping on the defect classes that remain (late silent-tail,
  cap) without touching acoustics (DESIGN_NOTES candidate #1, narrowed by
  the oracle: labels are content-based, never duration bands; premature-side
  items are excluded from the objective because they are content-complete).
- **Design:** dumps (PV + TGT panels, child checkpoint) → conservative
  audio-derived labels (alignment coverage end + STIT bounds) → head-only
  refit (L2 1e-3 to original head, per `eos_repair.py` diagnose→label→fit→
  validate→export) → free-run validation GEN, speaker-disjoint from fit
  states. **Fire condition:** only if §4.1 is positive (readable signal
  exists) or a fresh cap-anatomy read shows late/cap content defects
  dominating a panel where §4.1 was inconclusive. Not fired on duration
  proxies.
- **Matched controls:** original head, same checkpoint/dumps (primary);
  bias-only shift arm (negative control — falsified form, included for
  attribution); TF-state fit arm (separates free-run-state specificity);
  **healthy-checkpoint control** (the pipeline is documented to harm a
  healthy checkpoint, DE +0.04 PER — refit must not degrade it).
- **Gates (‡ proposed):** paired content-leg improvement on held-out
  free-run validation — late-stop silent-tail rate and pooled cap rate down
  with CI excluding 0; PER guard Δ ≤+0.01; content-truncation rate
  (§2.1 estimand) not worse. Offline replay improvement alone never passes.
- **Falsifiers:** TF margins improve, free-run rates unchanged ⇒ dead.
  Healthy control degrades ⇒ dead (regime coverage). Validate-split failure
  (the SEQSTEP4AR pooled-refit precedent: Δgood ≤0 every regime) ⇒ dead.
- **GPU-h:** **0.6–1.0** (dump + validation GEN anchored on the measured
  EOS-dump-class block, 0.6 GPU-h/25 min; label/fit CPU).

### 4.3 Traps both candidates must survive (pre-registered, any promotion)

1. **"Delays EOS but adds babble."** Success is never a duration-ratio or
   frames-to-stop shift. Pass requires content-leg movement: truncation-labelled
   items (§2.1) down **without** extra-tail/babble rate (transcript length vs
   reference + cap-anatomy EXTRA_SPEECH) rising. The oracle pattern (silenced
   continuations to cap, zero recovery) is the standing warning.
2. **"Reduces caps by increasing omissions."** Cap-rate improvement with
   coverage<1.0 rate or transcript deletion rate rising is a reject, even if
   caps8 passes. Both rates are reported in the same receipt, paired.
3. **Clock masquerade.** Any readout that does not beat elapsed+length and
   VAD baselines on elapsed-matched pairs is a timer, not progress evidence
   (E6/M1 lesson; warp cells are clock-collinear by construction).
4. **Single-seed / single-panel rescue.** Both-seeds rule (§3.1 rule 5)
   applies to any training-side follow-up; screen positives on PT alone do
   not generalize to AR (panels have differed before).

### 4.4 Deferred — terminal-content hard negatives in replay

Legitimate mechanism (teach must-not-fire before completion on free-run
states; must-fire after completion+silence), but third in line: the TF form
teaches suppression the head already exhibits under GT (TRUNC_ONLY), and the
free-run form needs rollout/state-labelling machinery that does not exist in
`acquire3.py` today (new code + review, DESIGN_NOTES #3: 3–5 GPU-h matched
arms). It becomes the primary *training* candidate **iff** §4.1 shows a
readable residual signal the head ignores — then hard negatives (zero-splice
text-perturbation negatives + natural-pause controls, splice-artefact killer
controls retained from DESIGN_NOTES #3) are how the head is taught to use it.
Explicitly not revived: global EOS bias/threshold cure (falsified §61),
duration-weighted replay (E4 negative: 0.238 vs 0.280 proxy, within noise —
and the endpoint is now known to be a proxy), DELETE-family manipulations
(non-convergent §71), m_hat/p_hat serving (gates fail §64c), RT-trained
soft-DP verification (chance + transfer collapse), trimming alone as an
EOS fix (target-end-truth adopted for labels; EOS-fix claim unproven, §67
readout INCONCLUSIVE as an EOS screen).

=== FILE 3: DOMAINSHIFT_PROTOCOL sections 2-3 (hypotheses + LAN protocol) ===
## 2. Hypotheses for the REAL→GEN collapse — each with a distinguishing prediction

| # | hypothesis | distinguishing prediction (what must be observed if true) |
|---|---|---|
| H1 | Covariate shift in Z (mean/covariance/scale differ RT vs GEN; phonetic directions survive up to an affine map) | Domain AUC ≈0.99 (utterance); GEN per-dim std ratios ≠1; a linear map (diag/CORAL/Procrustes) fit on **train speakers only** restores cross-domain AUC ≥0.80 without test labels |
| H2 | Normalization-path difference: RT `Z_rt=(raw−emb_mean)/emb_std` via Mimi encoder (`real_rt_capture.py`) vs GEN flow-emitted Z in input_linear space; possibly wrong stream (`Z[:,0,:]` of `[step,2,32]` in `m3_gap.py:152`) | A purely **diagonal** per-dim affine (train-stats renorm) recovers most of the gap; stream `Z[:,1,:]` behaves differently from `[:,0,:]`; residual inversion after diagonal rules H2-pure out |
| H3 | Temporal misalignment of GEN labels (oracle spans /4-tiled onto generated audio with different rate/articulation; uniform lag/lead) | Lag sweep (±1,±2 codec frames) shows a peaked cross-AUC at lag≠0; short-phone contrasts (STOP) invert most, long-phone (VOWNAS) least — **already matches**: STOP contrasts 0.357/0.429 vs VOWNAS 0.675. GEN-trained heads stay high because train/test share the bias |
| H4 | Recognizer label noise on generated (sometimes babble) audio, correlated with acoustics | Per-item cross-AUC correlates with recognizer confidence/coverage (`nat_align.reached_idx`); high-confidence GEN subset recovers above chance while low-confidence inverts; uniform lag sweep (H3) cannot explain item heterogeneity |
| H5 | Speaker/context leakage inflates the GEN-trained recovery (0.835–0.907) | Text-grouped split (same sentence never in train+test) or strict prompt-speaker join drops GEN→GEN AUC materially; shuffling speaker keys (keeping item split) leaves AUC unchanged ⇒ split was effectively item-level |
| H6 | Class-prior shift (OTHER 42.7%→7.7%, STOP 8.2%→22.6%) | Pure prior shift **cannot** invert AUC (rank statistic); prior-matched resampling leaves cross-AUC unchanged. If instead OTHER-boundary frames drive the inversion (silence phone-labelled on GEN), excluding ±2 frames around OTHER boundaries recovers AUC ⇒ contamination variant of H6 |

### H5 verification from `m3_gen_train.py` logic (read, not assumed)

- Key per item: `row["speaker"] or row["voice"] or row["prompt_speaker"] or filename` (:148).
- Split gate: `"key"` iff the **first manifest row only** carries `speaker`/`voice` (:153;
  `prompt_speaker` is *not* checked by the gate). If key-branch and ≥4 unique keys: train =
  `uniq[::2]` (`speaker/voice-disjoint`, :155-157); else item-parity fallback (:159-163).
- Receipt `m3_gen_train_v1.json` records `split_mode="speaker/voice-disjoint"`, train 7,443 /
  test 6,501 frames ⇒ the key branch **was** taken on the recorded run. So the split was
  speaker/voice-disjoint *as keyed by that manifest field*, conditional on (a) the first-row
  gate passing (it did, per receipt) and (b) the manifest `speaker`/`voice` field being the
  generation prompt voice. (b) is **not verified** locally (manifest lives on the worker).
- Residual leakage channels even under a true speaker split: identical texts rendered by
  train/test speakers (text leakage); recognizer failure modes shared across speakers.
  `m3_complete_head.py:207` keys on `speaker or voice or filename` (no `prompt_speaker`
  fallback) and its receipt carries no `split_mode` field — the 0.720 split is therefore
  **unverifiable from the receipt alone** if the manifest used `prompt_speaker`.

## 3. Runnable LAN protocol (CPU, existing captures, no new captures)

Run on dgx1 in a LAN window (queue/CPU wrapper per `docs/STANDALONE.md`; CPU jobs via
`$STAGE/cpu.sh`). Record SHA-256 of every input + script before running (AGENTS rule 10).
Reuse `m3_gap.py`/`m3_gen_train.py` functions (`windows`, `ridge_fit/pred`, `auc_q`, `broad`)
by import — do not reimplement the label tiling.

### Inputs (resolve absolute paths on the worker; cell names are exact, roots are not in this repo)

- REAL_RT pt196 (cell `REALRT-PT196`): `item_*.npz` with `Z_rt [T,32]` (normalized) +
  sibling `pt196_traces.jsonl` + manifest (`filename→speaker,ipa,audio`). Optional secondary:
  pt100 cell `REALRT-PT6` (needed for item-matched CKA, S5).
- FREECAP/pt (D3A3000): `tf/probe/item_*.npz` (`Z [step,2,32]`, `Z_steps`) +
  `ev/eval_manifest.jsonl` + `ev/eos_traces.jsonl`. Item pairing is by trace order (zip by
  index in both scripts) — the join must be re-verified by `filename`, fail closed on mismatch.
- GEN labels: `oracle_v1.json` (`rows[].nat_align.end_frame_by_phone`; local copy
  `reviews/20261225_eosinv/oracle_v1.json`). RT labels: sidecar `m3_phone_v1_labels.npz`
  (worker copy; regenerate via `m3_phone_emission.py` procedure if absent — record which).
- Pinned recognizer vocab + STIT `expected_phones`/`viterbi_states` (historical pin
  `~/stit-integration/src` as in `m3_gap.py:94`; record commit).
- Worker discovery (run **on dgx1**, not from this Mac): locate the two cells under
  `$UPB_STAGE`/runtime by receipt/cell name, e.g.
  `find $UPB_STAGE ~/upb-runtime -maxdepth 6 -name 'pt196_traces.jsonl'` and
  `find $UPB_STAGE ~/upb-runtime -maxdepth 6 -path '*FREECAP*probe/item_*.npz' | head`.
  Expected internal layout is fixed by the scripts above; absolute roots are NOT-verified here.

### Steps and metrics

- **S0 Integrity.** Hash all inputs; assert counts (RT 196 / GEN 100 items), `Z_rt`/`Z` dims,
  trace↔npz filename join, `speaker` field present on **every** manifest row (fixing the
  first-row gate), speaker-set overlap RT∩GEN reported explicitly.
- **S1 Distribution diagnostics.** Per-dim mean/std (overall, per broad class, OTHER-only),
  frame-norm quantiles + histograms, covariance eigenspectra, mean-vector distance, per-item
  norm-vs-length slope. Output one table; no modelling choices downstream may cherry-pick dims.
- **S2 Domain classifier.** Ridge (λ=10) REAL-vs-GEN: frame-level and utterance-mean AUC,
  speaker-disjoint (even speakers train in both domains). Control S2b: within-RT
  speaker-held-out "domain" AUC (speaker-set confound baseline). If RT/GEN speaker sets are
  disjoint, S2 AUC mixes speaker-set and domain effects — S2b bounds the speaker part.
- **S3 Separability matrix.** 2×2 {train RT, train GEN}×{test RT, test GEN} × 4 contrasts,
  identical tiling/erosion, test speakers unseen in either train split. Replica gate first
  (below). Report with utterance-cluster bootstrap CI (frames within an item are correlated;
  frame-count CIs are anti-conservative — see §5 shuffled-control anomaly).
- **S4 Alignment maps (train speakers only; test labels never seen).** Fit on train-split
  frames only: (a) mean-shift, (b) diagonal renorm to target train stats, (c) CORAL
  (whiten source train cov → recolor target train cov), (d) orthogonal Procrustes on
  train-split class-mean pairs (labelled, train only). Apply GEN→RT with frozen RT heads and
  RT→GEN with frozen GEN heads. Metric: mapped cross-domain AUC per contrast.
- **S5 CKA (item-paired subset only).** Utterance-mean vectors for filenames present in both
  REALRT-PT6 and FREECAP/pt: linear CKA on centered Gram matrices + shuffled-pair control
  (≈0 expected). Fallback if pairing fails: class-mean Gram CKA (labelled means, train split).
- **S6 Controls.** Utterance-level shuffled domain labels; shuffled phone labels; GEN label
  lag sweep {−2,−1,0,+1,+2} frames; high-confidence GEN subset (top half by `reached_idx`);
  text-grouped GEN→GEN split; prior-matched GEN test resampling; OTHER-boundary (±2 fr)
  exclusion; GEN stream `Z[:,1,:]` repeat of S3 cross cell.

### Gates (pre-registered, fail-closed)

- **Replica gate (run first, STOP on failure):** RT→RT within ±0.02 of `m3_phone_v1.json`
  (0.877/0.942/0.890/0.932) and GEN→GEN within ±0.03 of `m3_gen_train_v1.json`
  (0.896/0.907/0.835/0.890) under identical splits. Failure ⇒ pipeline/label drift; no
  cross-domain number from this run is interpretable.
- **"Mapping recovers transfer"** requires ALL of: mapped cross-AUC ≥0.80 on ≥3/4 contrasts
  with none <0.65; mapped AUC ≥ (within-domain AUC − 0.05) per contrast; post-map utterance
  domain AUC ∈ [0.40, 0.60]; shuffled controls ∈ [0.45, 0.55]. Domain-AUC→0.5 **alone never
  counts** (Duplex W348: CORAL nulls domain separability yet WER stays 0.873 vs 0.853;
  reproduced locally in §5).
- **Failure interpretations.** Map recovers ⇒ H1/H2 (affine shift; GEN-domain training or a
  train-fit map is the fix — §4 boundary still applies). Lag peak at ≠0 recovers ⇒ H3 (fix
  GEN labels; the published gap is then partly a labelling artefact and must be re-measured).
  Confidence subset recovers ⇒ H4. Text-grouped GEN→GEN collapses ⇒ H5 (0.835–0.907
  overstated; completeness 0.720 inherits the doubt). No map recovers + low CKA ⇒
  non-affine representational shift (GEN-domain training required; no affine serving fix).
  No map recovers + high CKA ⇒ label-side failure (H3/H4), latents are fine.


=== QUESTIONS ===
Context (measured, receipts exist): Georgian ejective acquisition at 1000 steps (lab .625 vel .500) degraded Arabic retention dose-dependently because the frozen replay pool contained zero Arabic rows; adding 360 AR rows (~639 draws) fully restored AR (median dPER 0.0000) but velar recall fell to .357 and labial ASP-FA rose to .115 (n=14-16 tokens; Pareto point gates failed). M3: RT-trained phone-emission heads invert on generated latents (AUC .36-.43) while GEN-trained recover (.84-.91); a discriminative completeness head reaches .72 vs DP functionals .52-.62. EOS oracles on PT+AR: duration-premature items are content-complete (no threshold headroom).

1. Frontier staging (B1 180 AR rows/1000 steps -> B2 same pool/1600 -> B3 360 rows/1600, stop rules in file 1): is the staging discriminating and economical? Any arm redundant or missing (e.g. stratified sampler arm, AR-dose-matched at 1000 with more rows but same draws via shorter rows)? Are point gates at n=14-16 acceptable as registered gates with Fisher/bootstrap beside, or should token counts be enlarged first?
2. EOS primary (file 2: residual-content aux head on frozen free-run states, elapsed-matched vs clock/VAD, <=1 GPU-h): is this the most informative cheap test, or is the fallback (free-run calibration refit) actually first? Any leakage in elapsed-matched design?
3. Domain-shift protocol (file 3): are the recovery gates (train-speaker-only CORAL/Procrustes, cross-domain AUC recovery) sufficient to distinguish covariate shift from label-lag/noise? Missing control?
Classify measured facts vs hypotheses. End with clear verdicts per question: PROCEED / PROCEED WITH CHANGES / HOLD.
END OF INPUT
