You are the independent scientific co-reviewer (Neon High) for the UPB universal phonetic backbone program. Read-only review: do not ask to edit files, run commands, or access anything beyond this bundle. Confirm in your first line: the END OF INPUT marker and the number of FILE sections.

Measured facts are in the receipts below; hypotheses are labelled as such there. Classify claims likewise in your answer. Five questions:

Q1 DOSE EXTENSION (section 61.4). Two-seed endpoint agreement at 2000 natural steps (q recall .352/.370, PT dual PASS both, ayn retained both). R1B dose curve: q .074/.241/.296/.333 at 500/1000/1500/2000, AUC .548/.732/.788/.833, delta CI-lo monotone rising, FA flat .05-.09, slope 1500->2000 +.037 recall (decelerating). Design (DOSE_EXTENSION_DESIGN.md): single package arm, 3000 steps seed 23, PT-context-expanded replay at matched speech-seconds (196 rows/28 speakers -> ~392 rows/50+ speakers from a 1033-file/55-speaker pool), EOS endpoints mandatory. Judge: (a) package vs dose-only vs context-only arms given the deceleration and the ALLOCATION grad-probe result; (b) LR schedule scaling options from the 2000 recipe (cosine-to-3000 vs warm restart implications); (c) seed choice (23 first for matches vs 11); (d) what outcome would falsify the consolidation reading vs memorization at 3000.

Q2 EOS. B3b official diagnose: PV late .360 (lowest arm; parent .50), PT premature .304 (worst arm; parent .174, A1 .280, A2 .100), caps8 2.26% pooled (item-effect >> seed-effect variance). Section 61.3 target-end-truth condition (PV late >= .40) NOT met -> arm closed. Judge: (a) is closing 61.3 right, or does PT premature .304 at 2000 dose itself motivate a boundary-targeted arm (and which mechanism, given late=fast/early=slow speech-rate split)? (b) rollout-state head refit diagnostic priority now? (c) EOS endpoints needed in the dose arm to separate dose vs seed for PT premature.

Q3 TRACK C. Falsifier-1 (PTACQ 2-pair mismatched donor): INCONCLUSIVE instrument (no pair with both valid matched+mismatched cells; off-manifold collapse both directions). Scaled TRIM25P falsifier (13 pairs, rotation donors, L12 alpha1.0) running/just-read (see FT3 section if present). v2 design: shared-prefix + span-only patching with built-in off-window/mismatched-span/alpha0 falsifiers and length-stratified readout. Judge: (a) is v2 the right successor, or should scaled whole-trajectory falsifier on TRIM25P decide first? (b) span definition risks (halo, token-to-step mapping); (c) what result pattern would upgrade section-57 causal claims from provisional.

Q4 PROMOTION PATH. q full form fails recall-point (>=.40) and CI-lo (>+.20) legs on both seeds at 2000 (recall .352/.370, CI-lo +.177/+.154, n_marked=54). Promotion requires all five Neon #15 gates. Judge: (a) what evidence legitimately closes the q legs (dose to 3000 extrapolation suggests recall ~.38-.42 — is that sufficient without panel enlargement, and is a larger probe panel a gate-form change requiring preregistration?); (b) sequencing of dose/context/EOS evidence toward a section-62 candidate; (c) anything in the current gate stack you would challenge as too weak/strong, with reasons.

Q5 REPLAY QUALITY. Grad probe: ALLOCATION (donor energy ~25x PT replay per batch, orthogonal). Q5 audit: PT erosion diffuse vowel drift, replay = 196 rows/28 speakers/2853s (~4 draws per unique row). Judge the context-expansion sourcing plan (matched speech-seconds, more speakers) vs alternatives (consolidation branch from 1000 steps; per-contrast replay targeting given diffuse erosion). What measurement in the D3 arm would discriminate context-diversity benefit from dose benefit?

End with a clear verdict per question and an overall recommendation. Distinguish measured facts from hypotheses throughout.


===== FILE: docs/SUPERVISED_TRACK.md (sections 60-61) =====
## 60. B3 replication + dose curve + B3b EOS completion (PREREGISTERED 2026-12-20)

DIAGNOSTIC_ONLY. Budget reconciled 184.43/380 entry-wall
(`reviews/20261220_budget/`); §60 envelope cap 5.0 GPU-h (expected
~3.8). No promotion decision in this section regardless of outcome.
Gate forms unchanged from §59 declarations (Q3 Type-7, PV valid-only
seed-matched, AR criterion in code, q form, ʕ retained form, loops 0).
Enrichment and replay-share boost lines stay closed (no new
discriminating hypothesis).

**Arm R1 (dgx):** B3 recipe replicated on train seed 11 — parent
TRIM25P-S23, 2000 steps natural donor, standard replay,
**save-every 500** (checkpoint_000500/001000/001500/002000 preserved).
Full panels (DE/ES/PT/AR/PV500/PV47 gens+scores) at ckpt_002000;
AR500 gens+scores at ckpt_000500/001000/001500 (dose curve: AR PER +
probe q/ʕ at 500/1000/1500/2000). Decision: R1 replicates B3b (PT dual
PASS AND q recall ≥0.33 AND AUC ≥0.80) → natural-dose consolidation
real, design §61 dose extension (3000 steps) + second-seed already in
hand; R1 PT dual FAIL or q recall <0.15 → B3b was a seed fluctuation,
close the dose line and document; intermediate (PT PASS, q
0.15–0.33) → dose plateau, stop dose escalation.

**B3b completion (dgx2, ckpt sha `43a46714e6fd160c3c9afa07c383cf157a7f239bf292d199e53b7dd35b161861`):** EOS dumps PV11/PT11 +
diagnose; caps at 5 fresh PV gen-seeds (53/59/61/67/71) with the
expect-glob rename defect fixed in the builder (asserted). Decision
input to §61 only: B3b 8-seed caps rate and PV late-stop reported
against parent/A1/A2 (50.0/44.1/46.0%) — no recipe claim from one seed.

**Defect-class controls (steer §8):** builders assert seed-glob/expect
consistency and checkpoint-step consistency fail-closed; the §59
PV47S expect-glob defect (INCONCLUSIVE gens, manual scores) is the
regression case. Entry-preflight enhancement for seed-glob checks is
deferred to §61 with its own review (trainer-adjacent surface).

**Outcome (2026-12-20, `reviews/20261220_s60/REPORT.md`):** R1 seed-11
endpoint MET the replicate criterion — PT dual PASS (pooled +0.0020),
AR criterion PASS (0.2594 ≈ B3b 0.2588), q recall .352 (Δ +.296,
CI-lo +.177), AUC .852, FA .055; ʕ retained PASS (.969). Two seeds
agree: natural-dose consolidation is real, not seed fluctuation.
q full §59 form still fails recall-point (≥.40) and CI-lo (≥+.20)
legs on both seeds; promotion remains halted. Dose curve:
--save-every is a step LIST (builder defect; run1 saved {500,2000},
curve GENs failed closed) — R1B retrain with the corrected list is
running; curve (R1B): q .074→.241→.296→.333 at 500/1000/1500/2000, AUC
.548→.833, ΔCI-lo monotone rising, FA flat, ʕ stable — still
rising at 2000 (decelerating), §61.4 condition met. B3b EOS
completion: PV late .360 (lowest arm), PT premature .304 (worst),
caps8 19/840 (2.26%) — `reviews/20261220_eos_cpu/B3B_EOS.md`.

## 61. Mechanism diagnostics: Track C falsifier, Q5 gradient probe, EOS target-end-truth (PREREGISTERED 2026-12-20; conditional arms)

DIAGNOSTIC_ONLY throughout; no promotion decision in this section.
Budget: reconciled 184.43/380 entry-wall at §60 launch; §61 envelope
cap 6.0 GPU-h cumulative across arms below (falsifier ~0.5, gradient
probe ~0.2, target-end-truth arm ~2.5 incl. panels if fired).
Gate forms unchanged (§59 declarations). Arms fire on their stated
conditions only; a failed precondition closes the arm, not the gate.

**61.1 Track C mismatched-donor falsifier (Neon #15 Q1 step 0).**
`donor_pairing` opt-in shipped with independent review
(`reviews/20261220_trackc/`; B1 fixed, 119 pure tests, live smoke +
bad-hash refusal on dgx2). Cells: PTACQ 2-pair pool (only captured
pairs on dgx2), both topologies × creation/abolition × layers
6/12/18 × alpha 1.0/0.5 = 24 (`FALSIFIER_DESIGN.md` there; matched
controls in PTPATCH-SWEEP-PTACQ). Decision rule fixed pre-results:
mismatched ≈ matched directional nasal effect ⇒ specificity
falsified, §57 causal claims downgraded to site-sensitivity;
mismatched ≈ null ⇒ specificity holds on this pool, scale the
falsifier to the TRIM25P captured pool on dgx after symmetric
deploy (dgx2 deployed sha `7b04fc19…`; dgx pending idle worker).
Shared-prefix + span-only Track C v2 design follows the falsifier
outcome (Neon #15 rank-1), with its own falsifiers from the start.
**Falsifier-1 read 2026-12-20: INCONCLUSIVE (instrument)** on the
PTACQ pool — no pair has both valid matched and mismatched cells
(240-frame cap breaches mirror-image), and applied mismatched cells
collapse probe scores off-manifold in both directions instead of
null or matched-like effects (`reviews/20261220_trackc/FALSIFY1_RECEIPT.md`).
Scaled TRIM25P-pool falsifier still owed (dgx deploy when idle);
shared-prefix/span-only v2 remains the principled successor.

**61.2 Q5 gradient-cosine probe (Neon #15 Q5 step 2).**
`upbn/grad_probe3.py` (reviewed, 14 tests;
`reviews/20261220_s61prep/`): deterministic plain-loss gradients at
the TRIM25P fork, AR donor vs PT/PV replay, decision rule fixed
pre-data (INTERFERENCE ≥3 layer groups below noise / ALLOCATION
share-dominance / NO_CONFLICT). Outcome orders the replay arm:
interference → consolidation/distillation branch design;
allocation-or-drift → context-diverse PT replay at matched
speech-seconds (196 rows/28 speakers today) as the next arm.
Estimand limit recorded: eval/dropout-0 fork geometry, not the
training-time distribution (recipe dropout 0.2).

**61.3 EOS target-end-truth arm (CONDITIONAL on §60 B3b diagnose).**
Fires only if B3b PV late-stop (official diagnose estimand) is in
the parent class (≥40%) — i.e. the pathology is not cured by the
natural-dose arm either. Design per
`reviews/20261220_s61prep/EOS_TET_DESIGN.md`: exact B3b recipe with
AR donor AND all replay targets trimmed at content end
(speech_bounds energy-end +0.15 s, §44 form, both-side trimming —
SEQ46-03 lesson), seed 23 matched vs B3b. Endpoints: PV late +
PT premature (diagnose), caps-8, AR/PT/DE/ES retention guards.
Falsifier: PV late unchanged ±5pp ⇒ trailing targets are not the
driver at this dose. Trimming builder + receipt + independent
review precede queueing. CPU evidence already fixed
(`reviews/20261220_eos_cpu/`): bias cure falsified, PV late
item-persistent inherited, late=fast/early=slow speech.
**Condition evaluated 2026-12-20:** B3b PV late = 36.0% (official
diagnose; parent .500 / A1 .441 / A2 .460) — below the ≥40%
condition; **§61.3 does not fire.** B3b's dominant EOS defect is PT
premature-stop 30.4% (worst arm), which trimming does not address
mechanistically (`reviews/20261220_eos_cpu/B3B_EOS.md`).

**61.4 Dose extension (CONDITIONAL on §60 tree).** 3000-step
natural-dose arm (proper LR schedule, not dead-LR continuation)
only on the §60 replicate branch (PT dual PASS AND q ≥0.33 AND
AUC ≥0.80 on R1, curve still rising 1500→2000). Plateau or
fluctuation branches close the dose line per §60. Promotion
remains halted until all five Neon #15 gates hold on a candidate
(2-seed q+PT, clean EOS/8-seed caps, capability matrix,
receipts/IPA provenance, specification review).


===== FILE: reviews/20261220_s60/REPORT.md =====
# §60 harvest report — B3 replication + dose curve + B3b EOS (2026-12-20)

Status: endpoint judged; dose curve completing via R1B (see defect).
Budget: §60 envelope cap 5.0 GPU-h cumulative.

## Arms as run

- **R1 run1 (dgx, seed 11)**: B3 recipe, 2000 steps natural, train COMPLETE
  (queue label INCONCLUSIVE = pass-token defect only). Panels DE/ES/PT/AR/
  PV500/PV47 PASS. Curve GENs: C500 PASS; C1000/C1500 FAILED closed
  (checkpoint never saved — `--save-every` is a step LIST; builder set
  "500" → saves {500, 2000} only. Fail-closed behavior correct; builder
  defect mine, ledger candidate).
- **R1B (dgx, running)**: lean retrain, `--save-every 500,1000,1500,2000`,
  PT@2000 + AR@2000 panels + AR curve 500/1000/1500 (11 entries).
- **B3b EOS completion (dgx2)**: 12/12 PASS; diagnose + caps8 in
  `reviews/20261220_eos_cpu/B3B_EOS.md` (PV late .360 lowest of arms,
  PT premature .304 worst, caps 19/840 = 2.26%).

## R1 endpoint (corrected readout v2, `r1_corrected2.json`)

- PT_vs_PARENT dual_gate_Q3 **PASS** (pooled Δ +0.0020, winsor Δ −0.0033).
- DE/ES dual PASS; PV valid-only dual PASS. AR criterion PASS
  (pooled PER 0.2594 vs bound 0.265; B3b 0.2588).

## Probe (frozen Kabyle L12, `probe_work/r1_probe_delta.json`)

| arm | q recall | Δq [CI] | AUC | FA [CI-up] | ʕ recall | Δʕ [CI-lo] |
|---|---|---|---|---|---|---|
| parent | .056 | — | .485 | .036 | .892 | — |
| B3b s23 | .370 | +.315 [+.154, …] | .873 | .000 [CP .053] | .938 | retained PASS |
| R1 s11 | .352 | +.296 [+.177, +.438] | .852 | .055 [.135] | .969 | +.077 [−.014] |

ʕ retained-form (R1): floor .969 ≥ .85 ✓, Δ ≥ −0.03 ✓, CI-lo −0.014 ≥
−0.08 ✓, AUC .999 ✓, FA 0 ✓ → PASS. q full §59 form FAILs both seeds
on recall-point/CI-lo legs (unchanged); FA legs PASS both seeds
(B3b CI closed this session, `b3_fa_ci.txt`).

## §60 tree judgment (endpoint legs)

Replicate criterion (PT dual PASS AND q recall ≥0.33 AND AUC ≥0.80):
**MET on seed 11** (PT PASS, q .352, AUC .852), consistent with seed 23
(.370/.873). Natural-dose consolidation is real across seeds, not a
single-seed fluctuation. Remaining tree input: curve slope
(500/1000/1500 from R1B + run1 C500) for the §61.4 dose-extension
condition (still rising 1500→2000). Promotion stays halted (§61 five
gates; q form incomplete on both seeds).

## Dose curve (R1B trajectory, `probe_work/r1b_curve_delta.json`)

| steps | q recall | Δq [95% CI] | AUC | q FA | ʕ recall |
|---|---|---|---|---|---|
| 500 | .074 | +.019 [−.074, .130] | .548 | .091 | .938 |
| 1000 | .241 | +.185 [+.064, .315] | .732 | .073 | .923 |
| 1500 | .296 | +.241 [+.086, .411] | .788 | .091 | .923 |
| 2000 | .333 | +.278 [+.132, .440] | .833 | .055 | .969 |

Slope 1500→2000: recall +.037, AUC +.045 — still rising,
decelerating (1000→1500 was +.056). Δ CI-lo rises monotonically;
FA flat (no memorization signature); ʕ retained throughout
(endpoint CI-lo 0.0). §61.4 condition (still rising at 2000) MET;
dose-extension design fires subject to Neon #16 on LR schedule +
PT-context package. Same-seed realization variance: endpoint q
.333 (R1B) vs .352 (run1); C500 identical .074 both trajectories.

## Defects recorded

1. `--save-every` list semantics (builder) — curve points missing;
   R1B recovery running. Ledger candidate.
2. Queue `result.json` naming + missing `pass_statuses` → completed
   entries labelled INCONCLUSIVE (builders fixed; harvest reads
   artifacts directly, §57 precedent).
3. R1B TRAIN preflight exposure-contract warning (no context
   supplied at enqueue; command shape identical to run1 which ran
   under the contract at runtime) — noted, no effect observed.

NOT verified: curve slope (R1B pending); R1B endpoint realization
(same-seed retrain variance); C500 run1 probe point (scorer pending
at write time).


===== FILE: reviews/20261220_eos_cpu/B3B_EOS.md =====
# B3b EOS completion — diagnose + caps8 + CPU transitions (2026-12-20)

Official diagnose (`eosdiag_b3_receipt.json`, this dir): verdict
**EOS_PATHOLOGY** (kind both), recommendation PROCEED-TO-REPAIR.
Checkpoint `43a46714…` verified before use; dumps PV11/PT11 from the
§60 B3EOS chain (12/12 PASS).

## Per-regime rates (official estimand; late / premature / never)

| arm | PV11 late | PV11 prem | PT11 late | PT11 prem |
|---|---|---|---|---|
| PAR | .500 | .071 | .174 | .174 |
| A1 | .441 | .068 | .120 | .280 |
| A2 | .460 | .060 | .150 | .100 |
| **B3b** | **.360** | .060 | .130 | **.304** |

Caps 8-seed (valid-only, `caps8_count.py`): B3b pooled80 **19/840 =
2.26%** (per-seed spikes recur: seed-61 cell 6/60) vs A1 26/480
(5.4%), A2 18/480 (3.8%) Stage-1.

## Reading

- PV late-stop: B3b is the lowest of the four arms (36.0%) but
  remains parent-class in kind — inherited pathology, partially
  modulated by training (CPU transitions PAR→B3b, all-items join:
  late→late persistence 24/36 = 67%, 11 late→good repairs, most of
  any arm). No bias shift cures it (sweep extension: min PV late
  28% at shift −4 bought with 39% never).
- PT premature-stop: B3b is the worst arm (30.4%, 7/23 judged;
  parent .174, A1 .280, A2 .100). CPU: parent PT-early items persist
  4/5 under B3b; 2 good→early new. Q3-3 pattern holds for B3b
  (PT early items slow: 7.1 ph/s vs good 11.8; PV late fast:
  15.9 vs 14.2). PT boundary behavior remains the
  training-modulated, dose-sensitive component — note 2000-step
  natural dose (B3b) vs 500-step boosted (A2 .100): longer exposure
  correlates with more PT premature here, opposite to its PT PER
  improvement. One seed each; do not over-read.

## §61.3 condition evaluation

Pre-registered condition: target-end-truth arm fires only if B3b PV
late ≥40% (parent class). Measured 36.0% → **condition not met;
§61.3 arm does not fire.** The dominant B3b EOS defect is PT
premature (30.4%), which trailing-target trimming does not address
mechanistically (slow-speech duration-prior reading, Q3-3). EOS
repair remains available experimentallly (diagnose-first,
fail-closed) but is not mandatory per acquisition (§59 stance
retained).

Limits: PT11 judged n=23 (labelled share .333 < .35 floor — the
diagnose itself flags it); single seed; CPU estimand differs from
receipt estimand as documented in EOS_CPU.md.


===== FILE: reviews/20261220_eos_cpu/EOS_CPU.md (first 6000 chars) =====
# EOS CPU analyses — bias Pareto sweep + parent→child transitions (2026-12-20)

Neon #15 Q2/Q3 items 1–2 (CPU, 0 GPU-h). Script `eos_cpu_analyses.py`
(reuses `experiments/r9/next/eos_replay.stop_frame/classify` verbatim,
threshold −1.0, countdown 1); results `eos_cpu_results.json`; data copied
from dgx/dgx2 `staging-step4/eosdiag_s59_*` items + `EOSDUMP-S59-*` traces
into `data/` this session.

## Validation vs §59 diagnose receipts — rates align, denominators differ

This is an independent re-analysis on the same dumps, NOT a reproduction
of the diagnose gates: the receipts' pooled/raw estimand uses
unique-(language,filename) fit denominators (judged 79/84/70), this
script uses all valid labelled items joined to traces (PV judged
83/85/76, PT 32/34/29). PV late at shift 0: PAR 50.6% (receipt-pooled
figure 50.0%), A1 43.5% (44.1%), A2 48.7% (46.0%). Rates agree within
≤2.7pp; exact-count reproduction FAILS by subset definition and is not
claimed. All comparisons below are within-script (same subsets across
arms/shifts), which is what the sweep and transitions need.

## Joint bias sweep — bias cannot cure PV late on these dumps (MEASURED)

PV late rate vs head-bias shift (−2/0/+2/+4), all valid items:

| arm | −2 | 0 | +2 | +4 | PV never @+4 | PV premature @+4 | PT premature @0→+4 |
|---|---|---|---|---|---|---|---|
| PAR | .542 | .506 | .434 | .374 | .000 | .072 | .156→.188 |
| A1 | .400 | .435 | .377 | .282 | .000 | .082 | .235→.235 |
| A2 | .566 | .487 | .395 | .303 | .000 | .053 | .103→.103 |

No shift in [−4,+4] brings PV late ≤2% on any arm (min over grid:
A1 23.5% at −4, bought with 56.5% never). Post-speech EOS logits on
late items sit ≪ threshold−4: the trajectory simply never approaches
the stop region. **Bias-only cure (Neon Q2b) is falsified as a cure on
these dumps** — it is not even effective masking. This strengthens the
dual-origin reading: PV late-stop is a backbone-trajectory property
inherited from the parent (see transitions), not a head-calibration
offset. Source prevention (Q2a target-end-truth on acquisition AND PV
replay targets) remains the primary test; rollout-state head refit
(Q2c) stays diagnostic.

## Paired transitions PAR→child (items valid in both)

PV (n=73→A1, 67→A2): late→late persistence 28/38 (74%) and 26/33 (79%);
late→good repair only 8 and 6 items; good→late newly broken 3 and 4.
The late item set is largely stable across acquisitions → inherited
item-level pathology, modest churn both ways.

PT (n=30→A1, 28→A2): A1 creates 3 good→early (PT premature 15.6%→23.5%
all-items; early items persist 3/3). A2: 1 good→early, 2 early→good,
1 good→never — churn without systematic degradation. PT boundary
behavior is training-modulated at item level (consistent with §58:
A1 PT early-stop 28% vs A2 10% on the diagnose estimand), while PV
late is parent-carried.

## Addendum Q3-3 — frames-per-phone / speech-rate split (`q33_frames_per_phone.py`)

Ref phones = IPA characters in the eval manifest (digraphs count as
their characters, consistent across arms); rate = ref phones /
last_phone_end_s; classes from the same replay join as above.

- **PV late items are fast**: median rate 15.5–15.9 ph/s vs 13.3–13.9
  for good (frames/phone 0.79 vs 0.94), consistent across PAR/A1/A2,
  and their audio energy ends ≈0.1 s after the last phone
  (non-speech-tail share only 0.27–0.32 vs 0.63–0.70 for good — good
  items are the ones whose head-silenced audio babbles on, while the
  replay rule still stops in-window).
- **Early items are slow**: PV early median rate 3.6–4.0 ph/s
  (frames/phone 3.2–3.5, n=4–7/arm); PT early 8.6–9.0 vs PT good
  11.9 (frames/phone ≈1.4 vs 1.05, n=3–8/arm — weak cells).
- Reading (HYPOTHESIS): the EOS logit behaves substantially like a
  duration prior — fast content ends before the prior fires (late),
  stretched content outlasts it (early). This predicts target-end-truth
  trimming helps mainly by sharpening the content-end boundary in
  training targets, and that rate variation will keep producing
  early/late tails even after a head refit unless the head conditions
  on content progress. Q3-4 (boundary jitter normalized by
  within-parent across-seed jitter) is NOT computed: only seed-11
  dumps exist per checkpoint; PV47S generation seeds have no dumps.

## Addendum Q3-2 — caps variance decomposition, item vs seed (`caps_variance_decomp.py`)

B3b PV panels, balanced grid 60 items × 8 seeds = 480/480 cells,
grand rate 19/480 = 3.96% over the seed panels (PV500/PV47 valid-only
contract as caps8):

- seed rates: s11 .000, s29 .017, s47 .050, s53 .033, s59 .067,
  s61 .100, s67 .050, s71 .000.
- item-effect variance ≈ 0.0091 vs seed-effect ≈ 0.0004 (method of
  moments net of Bernoulli sampling): **item identity dominates
  seed by >20×**. 52/60 items never cap, 8 mixed, 0 always.
- Reading: fresh-seed caps spikes (§59 Stage-1) are item×seed
  residual cells on a few cap-prone items, not systematic seed
  effects — consistent with the §59 retraction of the §58 A2 caps
  PASS as sampling variance at panel level. Caps-rate comparisons
  across arms should use pooled 8-seed rates (as §59/§60 do), not
  single-seed panels.

A1/A2 decompositions NOT recomputed: their PV47S scores were
completed manually (§59, preserve_score.sh) and live in
evaluator-output layouts outside the standard
`<panel>_preserve/recognition.json` contract; §59 caps8 counts
stand as recorded. B3b is the current candidate arm and its grid
is complete.

## Limits

Trace logits are the dump's rounded values; subsets are the labelled
valid items only (reject rate high: 115/302 PAR items labelled — the
unlabelled majority could behave differently); n per cell is small
(PT judged ≈30/arm → ±9pp binomial noise at 1σ). B3b dumps join this
analysis when the §60 B3EOS chain finishes (PV11 running since
21:00Z 2026-12-20, PT11 + PV47S pending).


===== FILE: reviews/20261220_s61prep/GRADPROBE_RECEIPT.md =====
# Q5 gradient probe — receipt (2026-12-20, dgx2)

Entry `SA-E1-DGX2-GRADPROBE3-TRIM25P` (queue INCONCLUSIVE label = the
`result.json` naming defect, fixed in builders since; output artifacts
complete and read directly). Driver `upbn/grad_probe3.py` sha
`c0be1a52…` deployed dgx2; results `gradprobe3_results.json` (this dir).
Parent TRIM25P-S23@500 EMA sha `e22565b7…` ✓ (matches B3b config).
32 draws × batch 8 per task; rows cached ar 381 / pt 194 / pv 362;
always-None params 0 in all tasks; no non-finite draws.

## Verdict (pre-registered rule): ALLOCATION

- `ar_share` (AR mean-grad energy / (AR+PT)) > 0.8 in **31/31 groups**
  (range 0.92–1.00; layer groups 0.96–0.98).
- Interference groups: **none**. cos(AR,PT) of mean gradients is
  near zero in layers 00–16 (−0.03…+0.09), mildly negative in late
  layers 17–23 (−0.05…−0.15) and `out_norm` (−0.34), but everywhere
  inside the same-task noise band (noise_ar 0.16–0.40 ≫ |cos|).
  `out_eos` cos +0.63 with noise_ar 0.93 (EOS head gradients are
  high-variance small-sample; not read).

## Reading (bounded)

At the fork the donor (new-language) gradient energy per batch is
~25× the PT replay gradient energy in essentially every parameter
group, and the directions are near-orthogonal, not opposed. PT
erosion under acquisition is therefore consistent with
**energy swamping + drift**, not destructive interference:
tripling PT replay share (§59 B2, already falsified as a rescue)
raises a ~4% energy share to ~11% — still swamped — which matches
the observed boost-null and the doubled ɐ-drift under boost
(Q5 audit). Per the pre-registered branch, the next discriminating
arm is context-diverse PT replay at matched speech-seconds
(196 rows / 28 speakers today), not share boosting and not
distillation (no interference to distill against).

Limits (recorded pre-data in design + review): deterministic
eval/dropout-0 fork estimand, not the training-time distribution;
mean-energy includes a variance/32 term (share this extreme cannot
flip under that correction); noise band is per-draw-pair scale
(conservative by construction); single fork point (parent), no
trajectory. The 3000-step dose question (§61.4) is the consumer:
if R1 replicates and dose extends, context-expanded replay is the
matched companion arm.

NOT verified: trajectory of cosines/shares during training
(only fork measured); whether context expansion actually rescues
PT at longer dose (that is the next experiment, not this receipt).


===== FILE: reviews/20261220_s61prep/DOSE_EXTENSION_DESIGN.md =====
# §61.4 dose extension + PT context expansion — design (2026-12-20)

Status: DESIGN, conditional. Fires only on the §60 replicate branch
(MET at endpoint) AND R1B curve still rising 1500→2000. If the
curve plateaus (flat 1000→2000) or collapses, this design is
closed without queueing (plateau → stop escalation per §60 tree;
collapse → seed-variance forensic first).

## Evidence this design must answer

- Two-seed endpoint agreement at 2000 natural steps (q .352/.370,
  PT dual PASS both, ʕ retained both) — consolidation real.
- Curve so far (run1): 500 steps q .074 (Δ CI includes 0) → 2000
  .352. Slope shape 1000/1500 pending R1B.
- Grad probe (ALLOCATION): donor energy ~25× PT replay per batch,
  orthogonal directions — PT protection at longer dose needs
  either more PT exposure diversity (28 speakers today) or
  consolidation separation, not share boosting (falsified §59).
- B3b PT premature-stop .304 (worst arm) warns longer dose may
  trade PT PER retention against PT boundary behaviour — EOS
  endpoints mandatory in this arm.

## Arm D3 (single package arm, seed 23 first)

- Recipe: B3 exact, **3000 steps** natural AR donor (share 0.25),
  proper LR schedule for 3000 (schedule scaled, not dead-LR
  continuation of the 2000 recipe), save-every 500,1000,1500,2000,3000.
- Replay: standard pool EXCEPT PT slice expanded: PT rows from the
  wider PT pool (target ≥56 speakers, ≥2× unique rows) with PT
  speech-seconds per step matched to B3b (same expected PT seconds
  per 1000 steps; more unique contexts instead of repeats).
  Manifest builder + receipt (speaker/row/second accounting,
  fail-closed asserts) precede queueing; originals untouched.
- Panels at 2000-equivalent and 3000: DE/ES/PT/AR/PV500/PV47 +
  AR curve probes at 2000/2500/3000; EOS dumps PV11/PT11 at 3000
  + caps8. Seed 11 replicate only if seed 23 signals.

## Decision inputs (no promotion in D3)

- q form legs + PT dual + EOS (PV late, PT premature) + caps8 at
  3000 vs B3b/R1 endpoints. Dose-response read across
  500/1000/1500/2000/3000 within seed 23 trajectory checkpoints.
- If 3000 improves q without PT/EOS regression → §62 candidate
  design (still needs §61 five gates incl. 2-seed + capability
  matrix). If PT premature worsens further → dose/context trade
  is the finding; consolidation-branch design (Neon Q5 item 2)
  becomes the successor, not more dose.

## Cost

~2.2 GPU-h (train 3000 ~1.5h + panels/dumps ~0.7h) within §61
envelope (6.0 GPU-h cap; falsifier+probe already spent ~0.7h).

Pool census (dgx, 2026-12-20): recipe_eu PT audio holds 1033 files
across 55 speaker prefixes vs the replay slice's 196 rows / 28
speakers — ≥2× expansion at matched seconds is feasible; builder
must still produce IPA rows + hashes from the step-3 PT pool
provenance (receipt will state exact source manifest).

NOT verified: curve slope (R1B);
LR schedule scaling choice (to be fixed in preregistration text
before queueing, with Neon #16 consult).


===== FILE: reviews/20261220_trackc/FALSIFY1_RECEIPT.md =====
# Falsifier-1 readout — mismatched donor on PTACQ pool (2026-12-20)

Cells: 24 queued (§61.1); readout `falsify1_readout.json` via the
falsifier variant of `sweep_readout.py` (tags grouped by patch_run
target); comparison `falsify1_compare.json` (`compare_falsifier.py`):
probe_frozen Δ vs own clean condition, mismatched vs §57 matched
controls (`sweep_readout_dgx2.json`).

## Verdict: INCONCLUSIVE (instrument) — neither pre-registered branch

Integrity first (frames from patch_run; §57 precedent excludes
240-cap cells): matched controls are all f=132 for pair …000002 and
all f=240 (cap) for pair …000117; mismatched cells are the mirror
image (f=240 for …000002, f=132 for …000117, two cells f=7 aborted).
**No pair has both a valid matched and a valid mismatched cell** —
the falsifier is undecidable on this pool. The PTACQ pool was
already instrumentally inconclusive in §57 (dgx2 read); this run
reproduces that weakness rather than falsifying anything.

Where cells did apply cleanly (pair …000117 mismatched, f=132),
Δprobe_frozen is strongly negative in BOTH directions
(creation −31…−39, abolition −24…−30) vs matched Δ −4…+7:
wrong-utterance donor activations collapse the probe score
off-manifold instead of producing a directional nasal effect or a
null. That third pattern says the mismatched-donor manipulation
confounds donor identity with utterance content/length mismatch —
exactly what Neon #15 rank-1 (shared-prefix onset + span-only
patching, same utterance, nasal span transplanted) is designed to
eliminate. Two cells aborted at 7 frames (immediate EOS under
mismatched patch); recorded, not dropped silently.

## Disposition

- §57 causal claims remain PROVISIONAL/downgraded; this run neither
  confirms specificity nor falsifies it.
- Scaled falsifier on the TRIM25P pool (dgx; interpretable matched
  read in §57) still owed — requires symmetric deploy to dgx when
  idle, then queue. Same OOD caveat applies there; the
  shared-prefix/span-only v2 (Neon #15) is the principled successor
  and should carry falsifiers (mismatched span, off-window,
  α=0 identity) from the start.
- Queue INCONCLUSIVE labels on all 24 cells are the known
  `result.json` naming defect (builders fixed since); artifacts
  verified directly (expect READY, patch_run COMPLETE/applied or
  recorded refusals).

NOT verified: any specificity conclusion; TRIM25P-pool falsifier;
span-only machinery (design only).


===== FILE: reviews/20261220_trackc/TRACKC_V2_DESIGN.md =====
# Track C v2 design — shared-prefix + span-only patching (2026-12-20)

Status: DESIGN (no implementation yet). Follows Neon #15 Q1 rank-1
recommendation and the falsifier-1 lesson: whole-trajectory
mismatched patching confounds donor identity with utterance
content/length (off-manifold collapse, frames-cap breaches).
Preregistration + implementation + independent review precede any
GPU entry. Diagnostic-only.

## Mechanism question (unchanged)

Is the nasal feature causally specific — does transplanting ONLY the
nasal-span activations (same utterance, same prefix trajectory)
move realization bidirectionally, while transplanting a matched
non-nasal span (off-window control) or an α=0 blend does not?

## Intervention definition

- Pair: host `__base` / mod `__replace_nasal` rows of one item
  (same speaker, same audio, IPA differs only at the nasalized
  segment — panel construction already guarantees minimal pair).
- Shared prefix: frames [0, onset) unpatched, where onset = first
  AR step whose token differs between host/mod tokenizations
  (segment-level diff of the two IPAs via the pair builder's
  marked-token positions; the probe readout's target_js are the
  same positions in token space).
- Span: frames [onset − halo, end_of_nasal_span + halo] patched,
  halo = 1 frame (Neon #15), span end from the mod token's
  segment boundary mapped to AR steps through the capture's
  per-step token alignment (captures store per-AR-step rows; the
  token→step map comes from token lengths in the featurized pack,
  recorded at capture time — verify at implementation).
- Suffix: frames after span end unpatched (generation continues
  freely; EOS behaviour downstream is an outcome, not clamped).
- Donor: the SAME pair's mod (creation) / host (abolition)
  capture — donor identity is then exact by construction; the
  falsifiers below vary span/donor mismatch explicitly.

## Built-in falsifiers (same entries family, pre-registered)

1. Off-window control: patch an equal-length oral span elsewhere
   in the same utterance with the same donor condition.
2. Mismatched-span donor: patch the nasal span with donor frames
   from a DIFFERENT pair's same-condition capture (span-aligned
   by relative position, length-clamped to span; donor exhaustion
   = recorded refusal).
3. α=0 identity: must reproduce clean generation bit-exactly
   (frames + wav hash vs clean host/mod runs).
4. Length-stratified readout: report aligned (host/mod live-step
   counts equal) vs unaligned separately; the span design admits
   unaligned pairs that §57 excluded — selection-bias stratum
   pre-registered, not post-hoc.

## Readout

Same frozen legs as §57 (probe_frozen/primary continuous deltas
vs own clean + posterior f5), integrity = patch_run
frames/applied steps + exporter status. Oral-context panel
expansion (285/288 tokens nasal-context today) is a corpus task
tracked separately; v2 runs on the existing aligned pool first
plus newly admitted unaligned pairs under stratum 4.

## Implementation surface (when approved)

`activation_patching.py` extension: spec `span` mode computing
frame windows from pair token diffs at preflight (fail-closed:
no unique diff segment → refuse item, recorded). Reuses
`donor_pairing` provenance. New pure tests: window computation
on synthetic tokenizations, halo clamp at boundaries, α=0
identity shape, falsifier tagging in records. Independent review
(OPenCode wrapper) + worker smoke gating as §61.1.

NOT verified: token→AR-step map availability in existing
captures (implementation must confirm; if absent, captures must
be regenerated with alignment metadata — costed then).


===== FILE: FT3_RECEIPT.md =====
# FT3 scaled falsifier — patch-level receipt (2026-12-20)

Scaled TRIM25P falsifier: 13 aligned pairs, rotation donors
(next pair's capture), L12 alpha 1.0, creation+abolition = 26 cells.
Batch history: FT (staging panel, wrong base set) 24/26 preflight
refusals fail-closed + 2 applied (pair pt__2959_2564_000005);
FT2 (builder panel-replace no-op) 24/24 preflight refusals;
FT3 (capture panel ALL88/panel_items.jsonl) 17 PASS + 7 recorded
refusals by queue label. Builder defect class entered in ledger
follow-up; no generation ran under a wrong panel.

## Patch-level outcomes (patch_run.json audit, this receipt)

Applied COMPLETE (19 cells, frames 113-180, donor_mismatched=true
recorded): both directions for pairs 12865_000009, 2959_000005,
2959_000020, 2959_000024, 4367_000024, 4367_000121, 9217_000005,
9485_000003 (8 pairs); abolition-only 10250_000014, 9351_000077;
creation-only 9217_000031.
Refused FAILED (7 cells, donor exhaustion class, recorded in
patch_failures): 10250_000014 creation, 9217_000031 abolition,
9351_000077 creation, 9485_000004 both, 9485_000019 both.
No 240-frame cap breaches among applied cells (max 180).

## Probe readout

PENDING at write time (sweep_readout export on dgx running).
Comparison script ready (`compare_trim.py`): per pair/direction
Δprobe_frozen mismatched vs matched (sweep_readout_all13 controls),
frames integrity from readout cells. Decision rule (pre-registered
in FALSIFIER_DESIGN.md, generalized): mismatched ≈ null directional
→ specificity holds on this pool; mismatched ≈ matched directional
→ specificity falsified; off-manifold collapse both directions →
manipulation confounded (v2 span-only successor). Refused cells
counted, never dropped.

NOT verified: probe deltas (readout pending); any specificity
conclusion.


END OF INPUT
