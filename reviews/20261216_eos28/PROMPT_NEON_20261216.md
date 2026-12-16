# UPB — Neon High co-investigator consultation (2026-12-16, read-only)

You are an independent scientific co-investigator, NOT an approver. Read-only: do not edit files, run commands, launch jobs, or grant GO. First line of your reply: confirm the END OF INPUT marker and how many files you received. Then classify every material statement as MEASURED (in the inputs) vs HYPOTHESIS (your inference). End with a clear verdict per question.

Context: UPB is building one universal compositional phonetic TTS backbone (pocket-tts based). French/Kabyle continuation arms show: retention degrades at 4000 steps (PV4000 macro-PER fail) in every recipe variant tested (replay ratio, LR schedule, donor dose all falsified as rescues), clean at 2000; and PV500 generations cap (hit frame max) in every arm despite clean macro-PER. An inference EOS-threshold shift of -2/-3 rescues PV500 caps at zero measured PER cost. Section 26 Stage A ran seam-controlled transplants (head, encoder), a cross-trajectory teacher-forced audit, and same-checkpoint activation patching. Results are in the receipt below; three files follow: the E1 receipt, the cross-trajectory audit core, the patching runner header/spec, the derive_transplant core, section 26/27.1 of the supervised track, and the two registered leads.

QUESTIONS
Q1 (cross-audit reading): Discrete labels saturate because the parent is broken on its own generated trajectories in 46/50 cells (conditional TF logits at the serving threshold are uncalibrated on generated trajectories). Continuous paired end-margins show the child logit shifted down even on GT. Is the continuous-margin reading the right discriminant, and what is the single most informative next EOS measurement (e.g. guided-logit TF audit, margin-distribution calibration per arm, hidden-state affine probe)?
Q2 (graft interpretation): Head and encoder grafts both directions are inert; caps follow the base. Backbone grafts BB0/BB1/BB2 are queued. Give the outcome table: which patterns confirm backbone locus vs seam vs interaction, and what each outcome implies for the locus claim.
Q3 (section 28 design): Rank these training-side EOS candidates as the FIRST matched training arm (control = B3 recipe, donor share 0.25, seed 11, checkpoints 500/2000, gates: PV500 caps calibrated delta vs W2, PV4000-style macro at 2000, FR guard PER): (a) parent-anchored conditional-EOS-logit matching loss on replay/GT batches (penalize logit drift vs frozen parent); (b) terminal-margin hinge loss on the EOS logit at the final frame; (c) EOS-bias-only fine-tune; (d) duration-ratio/stretch penalty. State the falsifier for the chosen arm and what negative result would imply.
Q4 (Lead B patching): Host->mod patching at L0-L18 attenuates the emphatic probe score (4.34 -> 0.6-1.8) with uniform seam shortening; mod->host, alpha=0.5 and multi-pair runs are queued. What outcome pattern would prove a causal site vs seam degradation, and what site pattern would change training/architecture priorities?
Q5 (sequencing): Given ~250 GPU-h remaining of a 380 cap and two workers, what would you stop, accelerate, or do next across EOS (Lead A), patching/geometry (Lead B), codec-D1 calibration, and trait measurers (nasalization/quantity)?

END OF INPUT MARKER IS AT THE VERY END OF THIS BUNDLE. Confirm it in line 1.

===== FILE 1: reviews/20261215_research/E1_TRANSPLANT_CROSS_PATCH_RECEIPT_20261216.md =====
# E1 receipt — head/encoder transplants, cross-trajectory audit, patching sweep (2026-12-16)

Status: MEASURED components; causal reading narrowed, not closed. All generations
existing artifacts only; no parent checkpoint modified (derived checkpoints are new
files with transplant receipts under `exp/nc1/E1-DERIVED/` on dgx).

## 1. Seam controls and transplants (PV500, EMA, calibrated paired readout)

| graft | vs base (ΔPER, caps) | vs donor-side reference | reading |
|---|---|---|---|
| S1 CTRL@2k + W2 head | vs CTRL@2k: Δ +0.0000 [0,0], caps 5 vs 5 | vs W2: Δ +0.0007 CI crosses 0, caps 5 vs 2 | W2 head into the PV-clean CTRL@2k changes nothing → head-graft seam penalty ≈ 0 at this site |
| S2 W2 + B3@500 head | vs W2: Δ +0.0000 [0,0], caps 2 vs 2 | vs B3@500: Δ +0.0108 CI crosses 0, caps 2 vs 10 | child head into W2 does **not** transfer cap polarity |
| A2a B3@500 + W2 encoder | vs B3@500: Δ −0.0000, caps 9 vs 10 | vs W2: caps 9 vs 2 | W2 encoder does **not** rescue B3 caps |
| A2b W2 + B3@500 encoder | vs W2: Δ −0.0038 CI crosses 0, caps 1 vs 2 | vs B3@500: Δ +0.0070 CI crosses 0, caps 1 vs 10 | B3 encoder does **not** break W2 |

Caps polarity follows the base checkpoint (backbone + flow path) in all four grafts.
Encoder grafts exclude `cpe.lang_film.w` (shape mismatch: fr row added in child) —
lang_film stayed with the base in both directions; stated limit. No dedicated
encoder seam control (CTRL@2k + W2 encoder) was run, so the A2 reading is weaker
than S1/S2; the backbone seam control BB0 (CTRL@2k + W2 transformer, §3 below) is
queued with the backbone grafts.

## 2. Cross-trajectory audit R2 (W2 vs B3@500, 25 items × 2 seeds = 50 cells)

Report: dgx `readout-input-r0r5/cross_traj_b3500_r2.json` (panel sha `c63737b3…`,
config fingerprint `edd64d66…`). Discrete labels: H1_H2_AND_H4 44, H1_H2 3, H4 3,
H3 0, INCONSISTENT_WITH_TF 0, CLEAN 0.

**The discrete labels are saturated and must not be read as locus evidence.**
Broken = no EOS at end (conditional logit ≤ −1) OR any crossing strictly before
the end, applied to *conditional* teacher-forced logits at the serving threshold.
Parent on its own generated trajectory is "broken" in 46/50 cells (only 11/50
clean at end): free-running generation stops under cfg-guided logits, so the
conditional TF criterion is uncalibrated on generated trajectories. Generated-
trajectory cells are broken for both evaluators (45–47/50); GT cells are mostly
clean at end (46/50 both models) with broken driven by premature crossings
(parent 8, child 10).

Continuous paired end-margins (child − parent, same trajectory; negative = child
further from stopping):

| trajectory | mean | median | child lower | parent flow loss | child flow loss |
|---|---|---|---|---|---|
| GT | −0.263 | −0.190 | 36/50 | 0.2514 | 0.2529 |
| parent-generated | −0.754 | −0.637 | 41/50 | 0.1592 | 0.1610 |
| child-generated | −0.972 | −1.076 | 44/50 | 0.1465 | 0.1448 |

Reading (measured): (i) on identical GT acoustics the child conditional EOS
end-logit is already shifted down modestly — an evaluator-side stop-decision
shift exists independent of trajectory; (ii) the shift grows on generated
trajectories; (iii) the parent scores child trajectories as *less* OOD than its
own (flow 0.1465 vs 0.1592) — child acoustics are not garbage/off-manifold.
Together with §1: the locus is neither head weights nor encoder weights alone;
it sits in the backbone conditioning path and/or free-running dynamics
(duration stretch). The Δb threshold rescue (E1_DB_SCAN_20261216.md) remains the
logit-level compensation evidence; its free-running guided magnitude need not
equal the TF conditional shift above.

## 3. Queued next discriminants (2026-12-16, preflight OK, guard COMPLETE)

- dgx backbone grafts (`model.flow_lm.transformer.*`, 192 tensors swapped):
  BB1 B3@500+W2bb, BB2 W2+B3@500bb, BB0 CTRL@2k+W2bb seam control; PV500 GEN+SCORE.
- dgx2 patching: mod→host at L0/L6/L12/L18 (α=1), host→mod α=0.5 at L0/L18
  (single pair), and multi-pair (15 captured pairs) L6/L18 both directions α=1.

## 4. Activation patching sweep (K0L, pair kab_24280028, α=1 host→mod)

Controls: α=0 null reproduces the clean mod wav bit-exact (sha `8a387082…`);
L23 host→mod reproduces the clean host wav bit-exact (`16dbc226…`) and reverse
mod→host reproduces mod bit-exact. L23 sufficiency is by proximity to the output
(plumbing validation), not a commitment-site discovery.

L0/L6/L12/L18 host→mod: wav hashes all distinct from both clean wavs
(`df373333…`, `aa481437…`, `0a0e3009…`, `05f9a3b5…`); all stop at 44 frames/3.52 s
vs 49/3.92 s for both clean conditions (uniform shortening = seam signature to
control for). Kabyle L12 probe `zˤ|z` medial score (kab_probe_score `c9eca6c9…`,
probe npz sha `69c97dbe…`; historical STIT tree caveat as in prior readouts):

| condition | zˤ\|z score | retained Δ fraction |
|---|---|---|
| clean host (z) | −1.876 | 0 |
| clean mod (zˤ) | +4.339 | 1 |
| patch L0 | +0.696 | 0.42 |
| patch L6 | +0.607 | 0.40 |
| patch L12 | +0.843 | 0.44 |
| patch L18 | +1.770 | 0.59 |
| patch L23 (bit-exact host) | −1.876 | 0 |

Reading (n=1 pair, descriptive): single-site host substitution at ≤L18 attenuates
the modifier realisation strongly but does not abolish it — downstream layers
re-create part of the emphatic (all patched outputs still judged marked). The
Lead-B falsifier "patching the Δ at backbone sites does not move realisation"
does **not** fire. The uniform 5-frame shortening means attenuation is partly
seam degradation until the mod→host direction and α dose-response read out
(queued §3): if mod→host patches raise the host-run score toward +, sites
≤L18 are causal carriers; if scores only attenuate toward 0 in both directions,
the effect is seam-dominated.

## Not verified

Backbone-graft polarity; encoder seam control; guided-logit (serving-path) TF
audit; patching beyond n=1 pair/direction; codec-condition calibration of the
probe (D1, §27.1 F5) for quotable trait claims from generated audio.

===== FILE 2: reviews/20261215_research/E1_DB_SCAN_20261216.md =====
# E1 zero-seam EOS-bias scan (Δb) readout — 2026-12-16 (§26 Stage A, DGX1)

Design: `docs/SUPERVISED_TRACK.md` §26.1 (Neon F3 zero-seam control S3).
Method: B3@500 generations on the PV panel_test8 manifest with the
evaluator EOS threshold shifted (bias-equivalent: threshold −1.0→−2.0/−3.0
boosts the stop logit by +1/+2), seeds 11 and 29 separately; French guard
generation at −2.0. Generation entries initially misclassified
INCONCLUSIVE by cloned expect counts and a duplicated `--seed` token
(records [11,11] / [11,29]); recovery without regeneration: dedup copies
with per-arm `DEDUP_RECEIPT.json` (original results SHA-256, first record
per (filename,seed), seed filter) scored by the standard preserve wrapper —
duplicates removed **before** scoring and bootstrap, originals untouched
(`_dedup` dirs + `.dup404` preserved scoring on dgx). Paired statistics vs
the unshifted B3@500 baseline on common (language,filename,seed) keys
(`paired_recognition.py`, receipts `e1_paired_*.json` on dgx).

## Results (calibrated PV subset, paired vs B3@500 thr −1.0)

| arm | caps seed11 | caps seed29 | ΔPER cal. seed11 | ΔPER cal. seed29 |
|---|---:|---:|---|---|
| baseline −1.0 | 4 | 6 | — | — |
| thr −2.0 | 2 | 3 | +0.0031 [−0.0003,+0.0072] | +0.0003 [−0.0031,+0.0029] |
| thr −3.0 | 1 | 1 | +0.0006 [−0.0047,+0.0064] | −0.0010 [−0.0051,+0.0025] |

French guard @−2.0: ΔPER −0.0005 [−0.0017,+0.0005], caps 1 vs 1 — no
truncation cost on the acquired language. Caps dose-response is monotone
in both seeds; at −3.0 calibrated caps (1) reach the parent W2 level (2)
within the §22.4 Δ≤+2 gate, at zero measured PER cost on PV or FR.

## Reading (mechanism evidence, not a serving change)

A pure stop-decision offset rescues most of the PV500 cap failure:
the EOS logit at clean endings sits just below threshold after
continuation training — consistent with a small calibration shift in the
stop decision (head weights barely moved in A0, so conditioning-z drift
shifting effective logits is equally compatible; Δb compensates either).
This does **not** authorise a serving threshold change (diagnostic only;
a threshold tuned on PV would need multi-seed/multi-panel validation and
its own preregistration). Next discriminators per §26.1: S1 seam control
(CTRL@2k graft), S2 reverse transplant (W2 + child head), cross-trajectory
audit for the @4000 interior failure — the Δb result predicts S2 should
transfer cap polarity if the locus is logit-level.

Not verified: tail-deletion cost at −3.0 on PV (paired ΔPER ns bounds it
only coarsely at n=60/seed); FR at −3.0 (only −2.0 guarded); any
multi-seed operating-point claim.

## Routing-cursor read (single-row captures, B3@500 vs W2)

28 PV items (16 shared-cap filenames from A0 + clean controls) captured
single-mode on dgx (73,320 routing events B3 / 50,832 W2, 0 errors;
`pv_cursor_stats.json`). On cap items B3@500 generations run far longer
(median 125 vs 84 frames on the same items) while normalised cursor
last position (0.43 vs 0.45) and final-token mass are indistinguishable
from W2; on clean controls frames match (53 vs 52). Reading: the cap
phenomenon on these items is temporal stretching per position (more
frames consumed advancing the same cursor), not cursor stall at a
position and not a final-token attention failure — consistent with the
Δb rescue (more stop logit per frame eventually fires) and with H3/H4
trajectory components. Caveat: capture generations use each row's own
prompt, preserve generations use evaluator prompt selection, so absolute
lengths are not directly the recognition lengths; the paired B3-vs-W2
contrast on identical capture conditions is the quotable part.

===== FILE 3: FINDINGS.md lines 286-340 (promising leads) =====
## Promising leads (2026-12-16; measured components, causal reading still open)

Two results from the December EOS/activation nights are registered here as
priority scientific leads — not conclusions — because each could generalise
beyond the checkpoints and languages tested. Each carries its falsifiers;
§26/§27 of `docs/SUPERVISED_TRACK.md` and PLAN §13.17 own the follow-ups.

**Lead A — EOS stop-decision calibration + temporal stretch.**
MEASURED: (i) shifting the EOS threshold by −1/−2 logit units (bias-equivalent,
zero seam: no weight touched) monotonically rescues PV500 clean-ending caps
at both seeds (calibrated caps 4→2→1 and 6→3→1) at zero measured PER cost,
with a clean French guard (ΔPER −0.0005 ns, caps 1 vs 1)
(`reviews/20261215_research/E1_DB_SCAN_20261216.md`); (ii) on the shared cap
items, B3@500 generations stretch in time (median 125 vs 84 frames vs W2 on
identical items) with indistinguishable normalised cursor position and
final-token mass — stretch, not cursor stall. LIMITS: threshold shift is a
diagnostic, not a serving change (tuning it on PV would need its own
validation); head weights barely moved (rel-delta 0.009 @4k) so the locus may
be conditioning-z drift moving effective logits, not the head itself.
STATUS 2026-12-16 (`E1_TRANSPLANT_CROSS_PATCH_RECEIPT_20261216.md`): head and
encoder grafts in both directions are inert for caps (polarity follows the base;
S1 seam ≈ 0), so the head-weight form of the locus is falsified; the discrete
cross-trajectory labels saturate (parent broken on own trajectories 46/50 —
conditional TF criterion uncalibrated on generated trajectories), but continuous
paired end-margins show the child conditional EOS logit shifted down even on
identical GT acoustics (mean −0.26, 36/50 lower; −0.75 on parent trajectories)
with child acoustics not off-manifold for the parent (flow 0.1465 vs 0.1592).
Backbone grafts (BB0/BB1/BB2) queued as the next discriminant.
FALSIFIERS: reverse transplant (W2 + child head) does not transfer cap
polarity; Δb rescue vanishes under the CTRL@2k seam control reading; the
cross-trajectory audit shows ℓ_c clean on GT/parent trajectories and
ℓ_p failing on child trajectories (then the locus is teacher-forced-invisible
trajectory drift, and threshold compensation is symptomatic only).

**Lead B — modifier geometry preserved at the encoder, lost downstream.**
MEASURED: contrast-Δ (host+modifier − host) alignment W2→K0L over 20 Kabyle
pairs: encoder_output Procrustes residual median 0.248 with Δ norm amplified
×1.22 and unchanged Δ-vs-host orientation; downstream (flow probe, last
transformer block, z_pre_eos) residuals ≈0.7–0.94 where frames align, with
heavy alignment attrition (26/74 candidate rows) (`D3_CAPTURE_FIRST_20261216.md`,
consistent with Probe P2). LIMITS: n=1–4 at depth; parent captures use
null-language conditioning (no kab in W2 mapping); observational geometry,
not causation. STATUS 2026-12-16 (`E1_TRANSPLANT_CROSS_PATCH_RECEIPT_20261216.md`):
same-checkpoint patching validated (α=0 bit-exact; L23 both directions
bit-exact); host→mod substitution at L0/L6/L12/L18 moves the `zˤ|z` probe score
from +4.34 (clean mod) to +0.70/+0.61/+0.84/+1.77 (n=1 pair, descriptive) —
attenuated, not abolished, with uniform seam shortening (49→44 frames) as a
confound; mod→host direction, α dose-response and 15-pair replication queued.
FALSIFIERS: same-checkpoint
counterfactual patching (host Δ into mod run at backbone sites) does not move
realisation toward the donor condition; deeper-layer residuals stay ≈1 even
on frame-aligned clean pairs after the single-row/measured captures mature
(then "downstream loss" is alignment attrition, not geometry loss); encoder
Δ amplification fails to replicate on a second trait (e.g. quantity) once its
measurer exists.

===== FILE 4: docs/SUPERVISED_TRACK.md lines 1528-1725 (sections 26, 27, 26.1, 27.1) =====
## 26. Block E1-EOS-CAUSAL: locate the free-running EOS/retention drift before any new loss (DESIGN 2026-12-16, HELD pending Neon validation; DGX1)

**Phenomenon to explain (measured across B1/B2-B/B3).** Parent-panel (PV)
free-running retention degrades by 4k steps (macro ≈+0.020…+0.025 FAIL)
while teacher-forced parent loss improves or stays flat; PV500 caps fail
in every arm at 500 steps (Δ+6…+9 calibrated caps vs W2) even where PV500
PER passes; French acquisition is real by 500 steps. Halving donor dose
removes the TF memorisation pattern without rescuing PV4000 (D3, causal
scope corrected). Four candidate loci, deliberately separated here:
- **H1 stop-head alteration:** the EOS head (`out_eos`) itself drifts with
  steps, shifting logit calibration on otherwise intact inputs.
- **H2 input-representation drift:** encoder/backbone conditioning (z)
  drifts in norm/direction, so an intact head reads out-of-distribution
  inputs (the tomography ‖Δz‖/norm-inflation observations live here).
- **H3 TF/free-running mismatch (exposure bias):** teacher-forced metrics
  are blind to autoregressive compounding; identical TF behaviour coexists
  with diverging free-running trajectories.
- **H4 acoustic-trajectory deterioration:** flow sampling itself degrades
  (duration/RMS/phone-density drift) independently of the stop decision.

**Stage A0 — reuse first (CPU, zero GPU).** `artifact_index.py` inventories
(both workers, done 2026-12-16: dgx 572 runs/282 recognitions, dgx2 274/36);
`eos_temporal_stress.py` over existing PV500/PV4000 recognitions (CTRL/B2B/B3
+ CTRL@2k); `weight_delta.py` parent→child per arm grouped (EOS head /
encoder / backbone norms and cosines at 500/2k/4k); `exposure_replay.py`
expected passes per arm from saved configs. No generation in A0; its output
selects which Stage-A arms are worth GPU time.

**Stage A1 — EOS-head transplant (H1).** Derived copy of CTRL@4000 (and
B3@4000) with the parent W2 `out_eos` head weights transplanted (donor
checkpoint never modified; derived file + parity control: identity
transplant child→child must reproduce the child readout). Generate PV4000
(+PV500) panels, score caps/PER/macro vs W2. Restoration ⇒ H1 supported.
**Stage A2 — conditioning transplant (H2).** Mixed checkpoints: child
backbone+head with parent encoder, and parent backbone+head with child
encoder (weight mixing via the existing derive/merge tooling, construction
recorded verbatim). Same PV panels. The 2×2 (head × conditioning source)
with A1 separates H1 from H2.
**Stage A3 — prefix-rollout probe (H3).** Force k ground-truth Mimi frames
from real PV targets, release free-running for m frames; measure EOS-logit
and latent divergence vs horizon m for parent vs child. Divergence growth
from an identical TF start ⇒ H3 component quantified. Runner is new code:
pure tests + one smoke entry read before the measured run (pattern of
`cfg_tomography.py`).
**Stage A4 — TF EOS audit.** Per-language teacher-forced EOS loss/margin on
PV-slice items (existing split-loss slices extended to PV languages),
parent vs child at 500/2k/4k. H1/H2 predict TF-EOS degradation somewhere;
H3 predicts TF-EOS intact while A3 diverges.

**Decision table (primary: PV4000 macro + caps; guard: FR PER regression
≤+0.01 vs the unmodified child).** Head transplant rescues caps/macro →
H1 locus. Encoder-swap rescues → H2. Neither rescues but A3 diverges from
identical prefixes → H3 dominant. TF-EOS (A4) degrades in the rescued
configuration's locus → corroborates. Mixed outcomes are reported as
mixed; no single-cause claim without its intervention. **Stage B**
(training-side EOS calibration / stop-head regularisation / scheduled
sampling — choice follows the locus) is a separate preregistration (§28)
written only after Stage A readout. Budget Stage A: A0 CPU 0; A1/A2 ≈0.6
GPU-h; A3 smoke+run ≈0.5; A4 CPU/GPU-minutes ≈0.1; **total ≤1.5 GPU-h**,
DGX1, under the 380 envelope (guard COMPLETE before queueing). Launch
requires: this section Neon-validated, each new runner smoke-read on ONE
entry first, derived checkpoints as new files with equality/parity proofs,
no parent checkpoint ever overwritten.

## 27. Block D1-DIAG: complementary diagnostics on DGX2 (DESIGN 2026-12-16, HELD pending Neon validation; zero training)

Four inference/CPU diagnostics that unblock measurement for §26 and for
composition claims, each independently gated; none trains anything.

- **D1 codec ceiling (CPU, 0 GPU-h).** Real panel audio → Mimi
  encode/decode → roundtripped WAVs (`codec_ceiling.py`); `identity_calib`
  calibrate on real vs roundtripped (FR donor + PV subsets); report
  threshold/AUC/balanced-accuracy deltas per symbol. Closes the
  "real recordings only (no codec condition)" limit before any probe is
  trusted on generated (codec-passed) audio. Fail-closed: a symbol whose
  calibrated rule does not survive the codec is marked codec-fragile and
  excluded from later gates.
- **D2 voice-invariance panels (GPU ≈0.5).** `challenge_generator.py
  prompt_pairs`: French donor contrast rows × {donor-language,
  parent-language, unseen-speaker} prompts (unseen speakers disjoint by
  construction, fail-closed). Generate + score on dgx2; report per-contrast
  prompt gap (donor-prompt vs parent-prompt recall, twin FA) via the
  calibrated identity readout where D1 permits, else PER-by-condition
  descriptive. This is the control that separates a reusable phonetic
  representation from donor-speaker/prompt entanglement.
- **D3 activation capture → patching (GPU ≈0.6, staged).** Observational
  capture first (`activation_capture.py`: encoder output, conditioning,
  backbone layers × flow timesteps, pre-EOS; matched host/mod pairs,
  parent vs child) analysed with `activation_analysis.py` contrast-Δ
  alignment (including Δ-vs-host angles). Causal patching (backbone sites,
  `intervene.py` marker/quarantine pattern extended beyond the encoder)
  only if capture discriminates a locus; patching runner is separate code
  + smoke + review. Feeds §26 H2/H3 localisation as its DGX2 complement.
- **D4 zero-shot compositional holdout (GPU ≈0.4).** Existing checkpoints
  only (W2, CTRL/B3@500/1k, K0L): `unseen_combos` panels (host×modifier
  combos absent from a stated training manifest) + synthetic-IPA strata
  labelled diagnostic-only. Read per-combo recall/FA into
  `capability_atlas.py` rows (evidence grades, not verdicts) to measure
  current compositional transfer before any composition training design.
  Trait-general measurer gaps (which traits have calibrated joint probes
  beyond pharyngealisation) are inventoried in
  `reviews/20261216_measurers/` and reviewed with Neon alongside §26.

Budget DGX2: **≤1.5 GPU-h** total (D1 CPU-only), guard COMPLETE per stage.
Launch requires: this section Neon-validated; D1 runner deployed symmetric
and smoke-read (CPU) before D2/D4 scoring relies on it; D3 capture runner
one-entry smoke read before the measured run; panel manifests hashed and
recorded. FR remains a testbed throughout: no diagnostic here promotes a
checkpoint, a language, or a serving change.

### 26.1 Amendments after Neon validation + Stage A0 (2026-12-16; supersedes Stage-A ordering above)

Neon verdict on §26 as first written: **FAIL for GPU stages** (A0 PASS-WITH-FIXES);
on §27: PASS-WITH-FIXES (`reviews/20261216_measurers/NEON_EOS27_RAW_20261216.txt`
+ reconciliation). Stage A0 is complete (zero GPU) and changes the design:

- **Two phenomena, separated.** PV500 caps (23–24/188 every arm, 18 items
  identical across CTRL/B2B/B3, hyp/ref≈1, tail_ins≈0: clean-ending caps,
  EOS did not fire) are the EOS target — tested at **500 steps** (B3@500:
  caps 10 vs 2 calibrated, macro clean, minimal seam drift), not @4000
  (caps 3 vs 2, no power). PV4000 macro failure (+0.025) decomposes
  (A0 receipt) into interior substitutions/deletions/insertions
  (B3@4000 vs W2: sub +102, ins +95, del +79; sw del +48 with tail_del −2)
  with tail deletions a minority (+40 tokens) — EOS-head grafts on @4000
  are **not** the primary macro-PER test.
- **F1 A0 hard gate (done):** decomposition, cap taxonomy + cross-arm
  overlap, weight trajectories incl. targeted `out_eos` tensors (rel-delta
  0.0094 @4k vs encoder group 0.151 — head barely moved), per-language
  replay passes (epoch-cycled sampler ⇒ passes are uniform across
  languages within an arm; the sw/xh smaller-pool hypothesis is refuted
  for unstratified CTRL/B3 subsets). RAW-vs-EMA PV500 caps remain
  unmeasured (no RAW PV generations exist — a Stage-A candidate, §26 A1b).
- **F2 targets:** PV500 caps → B3@500 (+CTRL@500 control); PV4000 macro →
  B3@4000 via cross-trajectory audit (below), not head grafts. Duplicate
  CTRL@4000 grafts dropped.
- **F3 seam controls (mandatory before any transplant reading):** S1
  CTRL@2000 seam-compatibility control (graft W2 head/encoder into the
  PV-clean CTRL@2k; degradation there measures seam penalty directly);
  S2 reverse transplant (W2 + child head must reproduce the child failure
  polarity); S3 zero-seam H1 tests first — scalar EOS-bias shift Δb and
  affine logit calibration at inference, plus Procrustes-aligned frozen
  probe `H_p(R·h_c)`. Module boundaries verified in checkpoint keys:
  `cpe.*` encoder (36), `model.flow_lm.transformer.*` backbone (192),
  `model.flow_lm.flow_net.*` flow head (66), `out_eos` (2), `out_norm` (2);
  conditioning is prefix self-attention (objective3 assemble), so routing
  capture (§27 D3) targets prefix-attention mass. A rescue failure without
  S1–S3 controls is uninterpretable and must not be read as H3.
- **F4 cross-trajectory audit replaces naive A3:** teacher-force both
  models (W2, child) on {GT, Y_W2, Y_child} PV trajectories: EOS logits
  ℓ_p/ℓ_c on all three + parent flow-loss OOD score ℒ_p(·) (timing-invariant).
  Reading: ℓ_c broken on GT/Y_p ⇒ H1/H2; ℓ_p also fails on Y_c ⇒ H4;
  only ℓ_c(Y_c) fails ⇒ pure H3. Prefix-rollout (end-anchored Δ∈{1,3,8,20,T},
  paired noise) secondary, with dual nulls W2 **and CTRL@2000**, statistics
  = stop-time error, ℒ_p growth, norm/cursor growth; H3 falsifiers:
  zero-horizon failure at Δ=1, or failure already at 5-frame horizon.
- **Revised budget:** A0 0; S3 bias scan + A1@500 grafts+controls ≈0.5;
  cross-trajectory (TF evals, cheap) ≈0.3; rollout if needed ≈0.4;
  **≤1.5 GPU-h unchanged**, DGX1. Stage B (§28) still follows the locus.

### 27.1 Amendments after Neon validation (2026-12-16)

- **F5 D1 three regimes + tiers:** Real→Real, Real→Codec (real-calibrated
  probe on roundtripped), Codec→Codec (codec-calibrated, speaker-disjoint).
  Codec path must be the exact inference Mimi path (verify continuous vs
  RVQ at smoke). Gates: AUC ≥0.90, BA ≥0.85, target recall ≥0.80, twin
  FA ≤0.15 (ΔFA ≤+0.05), ΔAUC ≥−0.05, alignment coverage ≥95%.
  Tiers: `QUOTABLE` (Real→Codec passes) / `CODEC_CALIBRATED` (only
  Codec→Codec) / `CODEC_FRAGILE` (excluded from confirmatory gates).
- **F6 D2 disentangling:** conditions read as seen-donor-speaker (donor),
  unseen-donor-speaker, unseen-parent-speaker (parent, cross-language);
  per-condition caps/duration/coverage reported beside PER. A
  **speaker-leakage check** (sim(gen,prompt) vs sim(gen, donor voices)) is
  required before any voice-invariance claim — no packaged speaker
  evaluator exists in STIT/UPB today, so D2 readouts stay descriptive
  (PER-by-condition) until that instrument is built; covert
  voice-switching would otherwise pass a prompt-gap test. W2 baseline
  generation deferred (descriptive first pass).
- **F7 D3 attention routing from the start:** capture per-frame attention
  cursor (center-of-mass over prefix positions), entropy, final-token
  mass, and target-token mass/value-norm (prefix self-attention verified
  in `upbn/objective3` assemble) alongside layer activations; capture both
  TF and free-running trajectories on A0 failing-vs-clean PV500 cap items;
  patching (when reached) validates same-checkpoint counterfactuals before
  cross-checkpoint grafts. D3 runs parallel to D1 (no D1 dependency).
- **F8 D4 union check:** unseen-combo absence verified against the union
  of parent+donor training manifests (fail-closed file construction);
  combos without a D1-closed joint probe are `DIAGNOSTIC/EXPLORATORY`
  only — no composition verdict. Trait-general priorities (Neon Q7):
  nasalization first (French/Portuguese-type panels, oral twins excluding
  nasal-adjacent contexts, coda-insertion guard), quantity/gemination
  second (split vowel/consonant, rate-normalized, phrase-position
  stratified), both gated through D1; PER/marking-only claims forbidden
  meanwhile (§27 D4 readouts are atlas evidence rows, not verdicts).

===== FILE 5: experiments/prosody/cross_trajectory_audit.py lines 1-230 (docstring+reading table) =====
#!/usr/bin/env python3
"""Cross-trajectory teacher-forced audit (parent W2 vs child, section 26.1 F4 / Neon Q2).

Design
------
For the same PV panel items, evaluate BOTH checkpoints teacher-forced on three
trajectory sets: ``Y_GT`` (real target audio, the panel row's ``audio``),
``Y_p`` (parent-generated wavs) and ``Y_c`` (child-generated wavs).  That is
six (evaluator, trajectory) cells per item -- ``l_p(Y_GT)``, ``l_p(Y_p)``,
``l_p(Y_c)``, ``l_c(Y_GT)``, ``l_c(Y_p)``, ``l_c(Y_c)`` -- where ``l_m(Y)`` is
the EOS decision model ``m`` makes teacher-forced on trajectory ``Y``.

Per item / trajectory / evaluator model this tool records:
  (a) an EOS logit trace summary -- the logit at the true end (terminal)
      frame, whether any frame at/before the end first crosses the serving
      threshold, and the first-crossing frame vs the trajectory length; and
  (b) the teacher-forced flow loss under the evaluating model (read
      ``l_p(Y_c)`` flow loss as a parent-manifold OOD score for the child
      trajectory, and ``l_c(...)`` likewise for the child).  Flow loss is
      reported evidence only: the reading table below has no flow-loss
      threshold, and none is invented here.

Reading table (implemented exactly by ``classify_reading``; ``A`` means
``l_c(Y_GT)`` or ``l_c(Y_p)`` broken, ``B`` means ``l_p(Y_c)`` broken, ``C``
means ``l_c(Y_c)`` broken; "broken" is defined under EOS summary below):
  * ``l_c(Y_GT)`` or ``l_c(Y_p)`` broken while ``l_p(Y_c)`` clean -> H1/H2
    (child stop decision broken even on clean acoustics);
  * ``l_c(GT/Yp)`` clean AND ``l_p(Y_c)`` also fails (no/early EOS agreement)
    -> H4 (child acoustics themselves not finished/garbled);
  * only ``l_c(Y_c)`` fails -> pure H3 (child OOD on own latents);
  * all clean but free-running child caps -> report INCONSISTENT_WITH_TF
    (generation-time stochasticity itemised).
The ``A``-and-``B`` cell is not covered by the table above; it is reported as
label ``H1_H2_AND_H4`` (both patterns co-occur) instead of forcing one label.
All-clean with no free-running cap evidence is label ``CLEAN``.  Parent broken
on clean acoustics (``l_p(Y_GT)`` / ``l_p(Y_p)``) does not change the table
label; it is recorded as a flag/reason so the reading can be discounted.

EOS summary / "broken" (``summarize_eos_trace``): the teacher-forced trace has
one logit per step, step ``i`` consuming teacher frame ``i-1`` (step 0 consumes
bos), so a trajectory of ``T`` frames has ``T+1`` logits and the EOS-positive
terminal step is index ``T`` (the training terminal slot).  A cell is clean iff
the logit at the end is strictly above ``eos_threshold + margin`` AND no frame
strictly before the end crosses ``eos_threshold`` (strict ``>``, the serving
test).  Broken iff either fails (no EOS at the end, or a premature crossing).
Defaults: ``eos_threshold=-1.0`` (the serving threshold), ``margin=0.0``.

CLI
---
  cross_trajectory_audit.py --parent CKPT --child CKPT --panel PANEL.jsonl \\
      --parent-wavs DIR --child-wavs DIR --out OUT.json \\
      [--weights ema] [--device cuda] [--eos-threshold -1.0] [--margin 0.0] \\
      --model-dir MD --pocket-root PR [--wav-seed N] \\
      [--parent-condition C] [--child-condition C] [--child-capped JSONL] \\
      [--eos-weight 0.1] [--fbm 4] [--eval-seed 424242] \\
      [--max-seconds 20.0] [--prompt-seconds 5.0]

``--model-dir``/``--pocket-root`` are required by ``make_model`` (as in
split_loss_eval); they are additions to the minimal CLI above because the
checkpoint does not reliably carry worker-local paths.  ``--weights`` defaults
to ``ema`` (split_loss_eval/acquire3 semantics).

Wav-dir layout: each of ``--parent-wavs``/``--child-wavs`` is a preserve
generation directory.  Wavs are read from ``<DIR>/wav/*.wav`` when that
subdirectory exists, else directly from ``<DIR>/*.wav``.  Every wav name must
match ``<condition>__<filename>__s<seed>.wav`` (condition must not contain
``__``); condition and seed are parsed from the name and two files mapping to
the same ``(filename, seed)`` (e.g. two conditions) are refused as ambiguous
unless ``--parent-condition``/``--child-condition`` selects one condition.
Alignment is by panel filename + seed: with no ``--wav-seed``, the parent and
child seed sets for an item must be identical (missing-set / seed-mismatch
refusals); parent/child conditions may differ.  GT wavs come from the panel
rows' ``audio`` paths as written.  Panel rows must carry non-empty
``filename``, ``audio``, ``ipa``, ``language`` and ``prompt_audio``; the prompt
is the panel prompt for every trajectory/evaluator (the generation condition),
encoded the same way as the trajectories.

Optional ``--child-capped`` JSONL supplies per-item free-running cap evidence
for the INCONSISTENT_WITH_TF branch: rows ``{"filename": ..., "seed": int
(optional wildcard), "hit_max_frames": bool}`` (aliases ``capped`` /
``free_running_child_capped`` accepted).  Without it, all-clean items are
``CLEAN`` with the cap flag recorded as unknown -- INCONSISTENT_WITH_TF is
never asserted from wav length alone.

Outputs / resume: the final report ``--out`` is refused if it already exists.
Per-combo records are appended incrementally (flush+fsync per combo) to the
sidecar ``<out-stem>.items.jsonl`` next to ``--out``.  Re-running with the same
``--out`` resumes: completed (item, model, trajectory) combos whose sidecar
record matches the current config fingerprint and wav are skipped, a torn
final sidecar line (killed mid-write) is dropped, anything else fails closed.
Checkpoints are loaded one at a time (parent phase, then child phase); latent
encodings are computed once with the first phase's Mimi (same base model,
SHA-checked) and reused for the child phase so both evaluators see identical
latents.  The per-combo eval seed depends on (filename, seed, trajectory) but
not on the evaluator, so parent/child flow losses are noise-paired per cell.

Status: the torch/GPU loop is SMOKE_UNVERIFIED -- it has not run on a worker.
Release it as ONE small (1-2 item) entry first and read the sidecar/report
(exit 0 is not a pass).  The pure core (manifest, EOS summary, classifier,
aggregation, sidecar/resume, CLI validation) is unit-tested without torch.

Reuse / verified API lines (read in source at implementation time)
-------------------------------------------------------------------
* Flow/EOS losses: ``upbn.objective3.native_loss3`` (objective3.py:102-159)
  via ``experiments/prosody/split_loss_eval.evaluate_rows`` (:436-441)
  imported by path, with batch=1 per item (per-item records are the product;
  a batched native_loss3 mean cannot be split per item afterwards).
  ``native_loss3`` metrics ``flow``/``eos`` are used as-is; the loss is not
  re-implemented.  Dropout is 0.0, matching split_loss_eval's eval pattern.
* EOS trace: a second backbone pass on the same collated batch reusing
  ``upbn.objective3._backbone_z`` (:85-90) and ``upbn.objective3._eos_loss``
  (:93-99) logits, with ``upbn.train.assemble`` (train.py:204-228) -- the
  plumbing of native_loss3:112-133, read-only for logits.  This is the
  conditional (training-path) EOS logit, not the cfg-guided serving logit.
* Encoding: wav -> mono -> ``convert_audio`` to the Mimi rate ->
  ``mimi.encode_to_latent``, the cfg_tomography teacher-encoding steps
  (cfg_tomography.py:297-313).  Unlike ``cache_audio_rows`` there is no
  silence trimming and no silent drop of long rows: a trajectory longer than
  ``--max-seconds`` fails closed naming the item.  Normalisation stays inside
  native_loss3 (objective3.py:113); latents are cached raw, as in training.
* Crossing semantics: ``eos_offline_roc.trigger_crossing`` (:460-466), strict
  ``>``, imported by path from the sibling file when present (identical local
  fallback otherwise, matching cfg_tomography.first_crossing:126-131).
* Model construction mirrors split_loss_eval._run_gpu: ``make_model``
  (train.py:320-333), base-model SHA check (train.py:50-55), checkpoint
  schema (train.py:47), ``_weights_of`` semantics (split_loss_eval.py:703),
  ``fresh_encoder`` (acquire3.py:369-374), pack featurization
  (split_loss_eval.py:781-788), ``collate`` (train.py:180-201), seeded eval
  with RNG snapshot/restore (acquire3.py:262-281 pattern).

Limits
------
* TF-only audit: sampling noise, CFG guidance, countdown and free-running
  dynamics are absent by construction; a TF-clean item can still cap or stop
  early in free-running generation (that is exactly INCONSISTENT_WITH_TF).
* The EOS logits are conditional training-path logits (text+voice kept, no
  cfg blend); applying the serving threshold -1.0 to them is the instructed
  comparison, not a serving simulation.
* Wav-set alignment is by filename+seed only; whether a wav truly came from
  the named checkpoint/condition is the caller's directory hygiene (the
  condition parsed from the name is recorded per item).
* Flow loss per item is a single seeded draw (times ``--fbm`` repeats inside
  the loss); it is an OOD score for reading beside the EOS cells, not a
  calibrated likelihood.  Comparing flow losses needs matched
  ``--fbm``/``--eos-weight``/``--eval-seed`` (recorded in the report).
* Panel prompts are taken as the conditioning for all cells; an independent
  (non-panel) prompt would be a different audit.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path

SCHEMA = "upb-cross-trajectory-audit/1"
COMBO_SCHEMA = "upb-cross-trajectory-audit-combo/1"
GPU_PATH_STATUS = "SMOKE_UNVERIFIED"

MODELS = ("parent", "child")
TRAJECTORIES = ("GT", "parent", "child")
DEFAULT_EOS_THRESHOLD = -1.0
DEFAULT_MARGIN = 0.0

LABEL_H1_H2 = "H1_H2"
LABEL_H4 = "H4"
LABEL_H3 = "H3"
LABEL_MIXED = "H1_H2_AND_H4"
LABEL_INCONSISTENT = "INCONSISTENT_WITH_TF"
LABEL_CLEAN = "CLEAN"
ALL_LABELS = (LABEL_H1_H2, LABEL_H4, LABEL_H3, LABEL_MIXED, LABEL_INCONSISTENT, LABEL_CLEAN)

READING_TABLE = {
    LABEL_H1_H2: "l_c(Y_GT) or l_c(Y_p) broken while l_p(Y_c) clean -> H1/H2 "
                 "(child stop decision broken even on clean acoustics)",
    LABEL_H4: "l_c(GT/Yp) clean AND l_p(Y_c) also fails (no/early EOS agreement) "
              "-> H4 (child acoustics themselves not finished/garbled)",
    LABEL_H3: "only l_c(Y_c) fails -> pure H3 (child OOD on own latents)",
    LABEL_INCONSISTENT: "all clean but free-running child caps -> INCONSISTENT_WITH_TF "
                        "(generation-time stochasticity itemised)",
    LABEL_CLEAN: "all relevant cells clean and no free-running cap evidence -> CLEAN",
    LABEL_MIXED: "l_c(GT/Yp) broken AND l_p(Y_c) broken -> H1_H2_AND_H4 "
                 "(cell not covered above; both patterns co-occur)",
}

_GENERATED_WAV_RE = re.compile(r"^(?P<condition>.+?)__(?P<filename>.+)__s(?P<seed>-?\d+)\.wav$", re.IGNORECASE)


def _load_sibling_module(module_name: str, filename: str):
    """Load a sibling pure module by file path (works as script or package
    import, and in a deployed tree).  Returns None if unavailable/broken;
    callers with a mandatory dependency fail closed on None."""
    path = Path(__file__).resolve().parent / filename
    if not path.is_file():
        return None
    try:
        spec = importlib.util.spec_from_file_location(module_name, str(path))
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except Exception:
        return None


_eos_offline_roc = _load_sibling_module("upb_eos_offline_roc_for_cross_trajectory", "eos_offline_roc.py")


def _load_split_loss_eval():
    return _load_sibling_module("upb_split_loss_eval_for_cross_trajectory", "split_loss_eval.py")


# --------------------------------------------------------------------------
# Small pure helpers (no torch)
# --------------------------------------------------------------------------

def _finite_number(value, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be a number, got {value!r}")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{what} must be finite, got {value!r}")
    return v

===== FILE 6: experiments/prosody/cross_trajectory_audit.py lines 500-700 (summarize_eos_trace + classify_reading) =====
            raise ValueError(f"{path}: line {i + 1} has no hit_max_frames/capped field")
        val = r[key_field]
        if type(val) is not bool:
            raise ValueError(f"{path}: line {i + 1} {key_field!r} must be a boolean, got {val!r}")
        s = _seed_int(r["seed"]) if r.get("seed") is not None else None
        key = (fn, s)
        if key in out and out[key] is not val:
            raise ValueError(f"{path}: conflicting cap evidence for filename={fn!r} seed={s}")
        out[key] = val
    return out


def child_capped_for(capped_map, filename: str, seed: int) -> bool | None:
    """Cap evidence for one item: exact (filename, seed) wins over the
    (filename, None) wildcard; None when the map has neither."""
    if not capped_map:
        return None
    if (filename, seed) in capped_map:
        return capped_map[(filename, seed)]
    return capped_map.get((filename, None))


# --------------------------------------------------------------------------
# EOS trace summary and the 2x2 reading classifier (pure)
# --------------------------------------------------------------------------

def summarize_eos_trace(trace, *, n_frames: int, eos_threshold: float = DEFAULT_EOS_THRESHOLD,
                        margin: float = DEFAULT_MARGIN) -> dict:
    """Summarise one teacher-forced EOS trace.  ``trace`` must have exactly
    ``n_frames + 1`` finite logits (step ``n_frames`` is the EOS-positive
    terminal step; see module docstring).  Clean iff
    ``logit_at_end > eos_threshold + margin`` (strict) and no crossing
    strictly before the end; broken otherwise.  Crossing uses the serving
    threshold itself (strict ``>``), the at-end test uses threshold+margin."""
    n = _positive_int(n_frames, "n_frames")
    thr = _finite_number(eos_threshold, "eos_threshold")
    marg = _finite_number(margin, "margin")
    if marg < 0:
        raise ValueError(f"margin must be >= 0, got {margin!r}")
    if isinstance(trace, (str, bytes, Mapping)) or trace is None:
        raise ValueError(f"trace must be a sequence of numbers, got {type(trace).__name__}")
    try:
        values = [_finite_number(v, f"trace[{i}]") for i, v in enumerate(trace)]
    except TypeError as exc:
        raise ValueError(f"trace must be a sequence of numbers: {exc}") from exc
    if len(values) != n + 1:
        raise ValueError(
            f"trace length {len(values)} does not match n_frames+1={n + 1} "
            "(teacher-forced traces include the terminal EOS step)")
    logit_at_end = values[n]
    fc = first_crossing(values, thr)
    at_end_clean = logit_at_end > thr + marg
    crossing_before_end = fc is not None and fc < n
    reasons: list[str] = []
    if not at_end_clean:
        reasons.append("eos_at_end_not_above_threshold_plus_margin")
    if crossing_before_end:
        reasons.append("crossing_before_end")
    broken = not at_end_clean or crossing_before_end
    return {
        "n_frames": n,
        "trace_len": len(values),
        "end_index": n,
        "logit_at_end": logit_at_end,
        "end_margin": logit_at_end - thr,
        "eos_at_end_clean": bool(at_end_clean),
        "first_crossing_frame": fc,
        "crossing_before_end": bool(crossing_before_end),
        "crossing_at_end": bool(fc is not None and fc == n),
        "any_crossing_at_or_before_end": bool(fc is not None and fc <= n),
        "broken": bool(broken),
        "clean": bool(not broken),
        "broken_reasons": reasons,
        "eos_threshold": thr,
        "margin": marg,
    }


def _validate_broken_map(broken) -> dict:
    if not isinstance(broken, Mapping):
        raise ValueError(f"broken map must be an object per model, got {type(broken).__name__}")
    unknown_models = sorted(set(broken) - set(MODELS))
    if unknown_models:
        raise ValueError(f"unknown evaluator model(s) {unknown_models}; expected {sorted(MODELS)}")
    out: dict[str, dict[str, bool]] = {}
    for model in MODELS:
        per = broken.get(model)
        if not isinstance(per, Mapping):
            raise ValueError(f"broken[{model!r}] is missing or not an object")
        unknown = sorted(set(per) - set(TRAJECTORIES))
        if unknown:
            raise ValueError(f"unknown trajectory set(s) {unknown} for model {model!r}")
        row: dict[str, bool] = {}
        for traj in TRAJECTORIES:
            if traj not in per:
                raise ValueError(f"broken[{model!r}] has no {traj!r} cell")
            v = per[traj]
            if type(v) is not bool:
                raise ValueError(f"broken[{model!r}][{traj!r}] must be a boolean, got {v!r}")
            row[traj] = v
        out[model] = row
    return out


def classify_reading(broken, *, child_free_running_capped: bool | None = None) -> dict:
    """The 2x2 reading classifier (module docstring table, verbatim).
    ``broken`` is ``{model: {trajectory: bool}}`` over MODELS x TRAJECTORIES
    (bool = EOS-broken per ``summarize_eos_trace``).  Derived cells:
    A = child broken on GT or parent trajectory (clean acoustics);
    B = parent broken on child trajectory; C = child broken on own trajectory.
    Returns ``{"label", "reasons", "flags", "derived"}``."""
    if child_free_running_capped is not None and type(child_free_running_capped) is not bool:
        raise ValueError(f"child_free_running_capped must be a boolean or None, got {child_free_running_capped!r}")
    b = _validate_broken_map(broken)
    a = b["child"]["GT"] or b["child"]["parent"]
    bb = b["parent"]["child"]
    c = b["child"]["child"]
    parent_clean = b["parent"]["GT"] or b["parent"]["parent"]
    derived = {
        "child_broken_on_clean_acoustics": bool(a),
        "parent_broken_on_child_trajectory": bool(bb),
        "child_broken_on_own_trajectory": bool(c),
        "parent_broken_on_clean_acoustics": bool(parent_clean),
    }
    flags = dict(derived)
    flags["child_free_running_capped"] = child_free_running_capped
    flags["only_child_on_child_broken"] = bool(not a and not bb and c)
    reasons: list[str] = []
    if a and bb:
        label = LABEL_MIXED
        reasons.append(
            f"l_c(GT)={b['child']['GT']}, l_c(Yp)={b['child']['parent']} broken (A) and "
            f"l_p(Y_c)={bb} broken (B): H1/H2 and H4 patterns co-occur; "
            "this cell is not covered by the reading table and is reported mixed")
    elif a:
        label = LABEL_H1_H2
        reasons.append(
            f"l_c(GT)={b['child']['GT']} or l_c(Yp)={b['child']['parent']} broken while "
            f"l_p(Y_c)={bb} clean: child stop decision broken even on clean acoustics (H1/H2)")
    elif bb:
        label = LABEL_H4
        reasons.append(
            f"l_c(GT/Yp) clean and l_p(Y_c) broken (l_c(Y_c)={c}): parent does not agree "
            "the child trajectory is finished; child acoustics themselves not "
            "finished/garbled (H4)")
    elif c:
        label = LABEL_H3
        reasons.append(
            "only l_c(Y_c) broken (l_c(GT/Yp) clean, l_p(Y_c) clean): "
            "child OOD on own latents (pure H3)")
    elif child_free_running_capped is True:
        label = LABEL_INCONSISTENT
        reasons.append(
            "all relevant EOS cells clean teacher-forced (l_c(GT/Yp), l_p(Y_c), l_c(Y_c)) "
            "but the free-running child generation capped: "
            "INCONSISTENT_WITH_TF (generation-time stochasticity)")
    else:
        label = LABEL_CLEAN
        if child_free_running_capped is None:
            reasons.append(
                "all relevant EOS cells clean teacher-forced; free-running cap status "
                "unknown (no --child-capped evidence), so INCONSISTENT_WITH_TF cannot be asserted")
        else:
            reasons.append(
                "all relevant EOS cells clean teacher-forced and the free-running child "
                "generation did not cap: CLEAN")
    if parent_clean:
        reasons.append(
            f"parent control not clean on clean acoustics (l_p(GT)={b['parent']['GT']}, "
            f"l_p(Yp)={b['parent']['parent']}): label follows the table on the "
            "child / parent-on-Y_c cells; read with this flag")
    return {"label": label, "reasons": reasons, "flags": flags, "derived": derived}


def broken_from_summary(summary) -> bool:
    """Broken boolean from one ``summarize_eos_trace`` dict (validated)."""
    if not isinstance(summary, Mapping):
        raise ValueError("EOS summary must be an object")
    if "broken" in summary:
        if type(summary["broken"]) is not bool:
            raise ValueError(f"summary 'broken' must be a boolean, got {summary['broken']!r}")
        return summary["broken"]
    if "eos_at_end_clean" in summary and "crossing_before_end" in summary:
        return bool(not summary["eos_at_end_clean"] or summary["crossing_before_end"])
    raise ValueError("EOS summary has neither 'broken' nor eos_at_end_clean/crossing_before_end")


def classify_from_summaries(summaries, *, child_free_running_capped: bool | None = None) -> dict:
    """``classify_reading`` over nested ``{model: {trajectory: eos_summary}}``."""
    if not isinstance(summaries, Mapping):
        raise ValueError("summaries must be an object per model")
    broken = {}
    for model in MODELS:
        per = summaries.get(model)
        if not isinstance(per, Mapping):
            raise ValueError(f"summaries[{model!r}] is missing or not an object")
        broken[model] = {traj: broken_from_summary(per.get(traj)) for traj in TRAJECTORIES}
    return classify_reading(broken, child_free_running_capped=child_free_running_capped)


# --------------------------------------------------------------------------

===== FILE 7: experiments/prosody/activation_patching.py lines 1-200 (docstring+spec) =====
#!/usr/bin/env python3
"""Activation PATCHING runner (smoke-labelled): counterfactual donor-activation substitution.

Problem (section 27 D3, second stage): ``activation_capture.py`` is validated and records, per
matched host/mod pair and checkpoint, backbone-internal activations in per-pair ``.npz`` files
(``<layer>@t<tt>__host|mod``, ``tokens_hash``). Capture is observational: ``activation_analysis.py``
measures geometry over those matrices, but geometry cannot say whether the information at a site is
causally used downstream. This runner is the causal second stage, following the safety pattern of
``experiments/r9/next/intervene.py``: a declared spec, a marker written BEFORE generation, the
pinned evaluator executed unchanged, and its output renamed to a non-standard schema so no standard
consumer can mistake a patched run for a standard readout.

Design decision -- donor-npz-first (single-purpose tool)
--------------------------------------------------------
Patching consumes EXISTING capture ``.npz`` files produced by ``activation_capture.py`` runs. It
never captures on the fly: capturing a donor panel inside the patching runner would fuse two tools
(one observational, one interventional) into a single unverifiable path and would blur which
checkpoint/seed produced the donor. The spec therefore declares ``donor_captures``: one existing
pair-capture ``.npz`` per selected pair. Capture first (one checkpoint, or parent and child in two
runs), then patch. A donor file that is missing, unreadable, token-misaligned or lacks a required
site is refused before anything is written.

What patching does (first use: SAME checkpoint)
-----------------------------------------------
The live generation is the TARGET condition row (``direction.target``, host or mod). At each
declared site the donor activation from the DONOR condition of the same pair (``direction.donor``,
the other side) is blended into the live activation::

    output = (1 - alpha) * original + alpha * donor        alpha in [0, 1]

So ``{"target": "mod", "donor": "host"}`` patches host activations into the mod run ("is the host
activation at this site sufficient to restore host-like downstream behaviour on the mod text?") and
the reverse direction asks the complementary necessity question. Sites sit at the same transformer
layer outputs the capture runner hooks (``flow_lm.transformer.layers.<N>``, pre-flow ``@t0.00``):
forward hooks on the resolved block modules blend the donor row into the conditional row's newest
position (``[0, -1]``) -- exactly the row capture stacking extracts per AR step (``out[0, -1]``).
The donor frame index is the AR step index: frame ``f`` of the donor matrix (row ``f`` of the
captured ``(frames, dim)`` matrix) patches step ``f`` of the live run. ``frame_range`` selects the
steps to patch (``[start, end)``; ``end = null`` or a null/absent range means open-ended).

Length discipline (never silent truncation)
-------------------------------------------
* An explicit ``frame_range`` end beyond the donor frame count refuses the item BEFORE its
  generation steps (recorded in ``patch_failures.jsonl``, then the run fails closed).
* An open-ended range patches every live step; a live step that reaches past the last donor frame
  (donor exhausted mid-generation) is a recorded per-item refusal and fails the run closed --
  patching never quietly stops applying the declared intervention.
* Steps outside a declared range are unpatched by design (that is the declaration, not truncation).
  If EOS ends the live run before a declared range ends, the steps that occurred were all patched
  as declared and the realised counts are recorded per item in ``patch_run.json``.
* A donor/live dimension mismatch at a site refuses the item the same way (recorded, fail closed).

Cross-checkpoint patching and the seam caveat (section 26.1)
------------------------------------------------------------
``donor_checkpoint`` may differ from ``checkpoint`` (parent activations patched into a child, or
vice versa) purely as a data-provenance declaration: the donor captures must then come from a
capture run of that other checkpoint. EXPECTED READING: a cross-checkpoint patch failure is
uninterpretable on its own. Two checkpoints need not share a feature basis/gauge, so a donor row
can be meaningless in the target's coordinates (a "seam" between models) even when both models
encode the same information. Per section 26.1, a cross-checkpoint result needs S1-style seam
controls before any causal reading: the same-checkpoint patch of the same site/direction (the
seam-free control), the ``alpha = 0`` null patch (must reproduce the unpatched run), and ideally a
self-patch (donor = target condition, same checkpoint) which must be a no-op. Without those
controls, "the patch did not transfer" cannot distinguish "the site does not carry it causally"
from "the two bases do not align at the seam".

Reading rules for same-checkpoint-first use
-------------------------------------------
1. Run the null spec (every ``alpha = 0``) and confirm bit-parity against a clean unpatched run
   before reading any ``alpha > 0`` result (the ``intervene.py`` null-parity discipline; the
   evaluator's internal parity probe here only proves the hooks are inert when inactive).
2. Patch both directions (host->mod and mod->host) at the same site: sufficiency in one direction
   and necessity in the other are different claims.
3. Sweep ``alpha`` (0, partial, 1) rather than reading a single blend as on/off.
4. A patched effect at one site localises information TO THAT SITE for this checkpoint/panel; it
   does not prove the backbone "uses" a named linguistic feature, and a null patch does not prove
   the site carries nothing (the donor row is one recorded trajectory, not the site's full code).

Safety pattern (mirrors ``intervene.py``)
-----------------------------------------
* Declared spec JSON, schema ``upb-activation-patch/1``, validated before any write (unknown keys
  refused; nothing ignored silently). See "Specification" below.
* The output directory must not already exist; once created, the marker ``PATCHED.json`` (spec +
  spec sha256 + donor capture paths/hashes) is written BEFORE the evaluator starts, so a run killed
  half-way is still recognisable.
* The pinned evaluator (``scripts/eval_upb_native.py``) is loaded as a module and only its
  ``generate`` is replaced, exactly as in ``cfg_tomography.make_generate_diag`` /
  ``activation_capture.make_generate_capture``. The evaluator's own contract checks still run; the
  parity probe (``cfg=2.0``, ``max_frames<=60``) always runs coupled with hooks inert and no
  recording. Real rows arrive with the sentinel ``cfg`` ``PATCH_CFG_SENTINEL`` (9201).
* When the evaluator finishes (or crashes), its ``results.json`` is quarantined to
  ``evaluator_output.unlabelled.json`` (wrapped under another schema, as in ``intervene.py``) and
  the result is re-emitted as ``results.patched.json`` with schema ``upb-activation-patched/1``
  embedding the spec. No plain ``results.json`` remains in the evaluator output directory (asserted).
  ``standard_readout_guard(dir)`` in this module raises on patched (and intervened) directories,
  mirroring/augmenting ``intervene.standard_readout_guard``. Residual window, stated as in
  ``intervene.py``: a process KILLED between the evaluator's ``results.json`` write and the rename
  leaves a standard-looking file next to the marker -- patched runs therefore live outside trees
  that standard consumers read, and ``patch_run.json`` (status COMPLETE) is what a queue checks.
* Only target-condition rows are generated live (the filtered panel holds target rows only);
  donor activations come from the declared captures, never from a live donor generation in this run.

Specification (JSON, schema ``upb-activation-patch/1``)
--------------------------------------------------------
  name              free label
  checkpoint        target checkpoint path the live run uses (declared; the CLI ``--checkpoint``,
                    if given, must AGREE with it -- the spec is the authority, CLI does not override).
                    Relative spec paths (checkpoint, donor_checkpoint, donor_captures) resolve
                    against the spec file's directory; absolute paths are recommended
  donor_checkpoint  checkpoint the donor captures were made with (optional; defaults to
                    ``checkpoint`` -- the same-checkpoint case). Recorded, never silently assumed.
  donor_captures    {pair_base: path-to-existing-pair-capture-.npz} -- exactly the selected pairs
                    (coverage is validated fail-closed). Paths are resolved relative to the spec
                    file's directory when relative. Pair captures only: single-row ``__single``
                    captures have no host/mod donor condition and are refused by the key check.
  direction         {"target": "host"|"mod", "donor": "host"|"mod"} with target != donor, or the
                    shorthand string "<donor>-><target>" (e.g. "host->mod" patches host into mod)
  sites             non-empty list of {"layer": <fnmatch pattern over discovered
                    transformer.layers.<N> block modules>, "frame_range": [start, end|null] | null
                    (optional, default null = every frame), "alpha": number in [0, 1]}.
                    One site per layer pattern; alpha 0 everywhere is the null spec (``is_null``).
  note              optional free text

Donor npz schema consumed (``activation_capture.py`` output): ``{<layer>@t0.00__host |
<layer>@t0.00__mod: float32 (frames, dim), tokens_hash}``. For each selected pair the donor
``tokens_hash`` must equal ``pair_tokens_hash(host_row, mod_row)`` over the panel pair (fail
closed), and for each site (after runtime resolution of the pattern to block modules) the exact
key ``<resolved.layer>@t0.00__<donor>`` must exist with a finite 2-D matrix.

Limits / unverified until the worker smoke
------------------------------------------
* GPU PATH IS SMOKE-VALIDATED ONLY. This file was developed and pure-tested on the development
  machine; no GPU/worker execution has run it. The coordinator runs ONE smoke entry first and
  reads its output files (exit code 0 is not a pass).
* Unverified in the deployed ``pocket_tts``: that blocks are named ``transformer.layers.<N>`` and
  reachable via ``flow_lm.named_modules()``; that a block's forward output is a tensor (or a
  tuple/list headed by one) of shape ``(rows, positions, dim)`` with the newest position last;
  that blending ``[0, -1]`` at block ``k`` is actually consumed by blocks ``> k`` in the deployed
  stateful (cached KV) implementation rather than bypassed by cached state; that the transformer is
  called exactly once per AR step (the frame-index alignment rests on this and on the capture
  runner's identical assumption).
* Frame alignment when host/mod lengths differ: donor captures only contain layers whose host/mod
  captured frame counts aligned in the CAPTURE run (``activation_capture`` skips misaligned layers),
  but the live PATCHED run may generate a different number of frames than either capture because
  patching changes EOS behaviour. The open-ended-range donor-exhaustion refusal above is the guard;
  whether EOS usually stops inside the donor length is a smoke finding, recorded per item.
* Only transformer-block sites are patchable here. Pseudo-layers (``encoder_output``, ``z_pre_eos``)
  and ``flow_net`` internals (flow-time dependent, ``@t<tt>`` grids) are capture-only in this design;
  a site pattern matching no discovered transformer block refuses at runtime resolution.

usage: activation_patching.py --spec SPEC.json --panel PANEL.jsonl --out-dir DIR
       --model-dir DIR --pocket-root DIR --phoneme-root DIR
       [--items ITEMS.json|inline] [--checkpoint CKPT] [--cfg 2.0] [--seed 11]
       [--evaluator ...] [--cpe-root DIR] [--temp 0.3] [--eos-threshold -1.0]
       [--eos-countdown 1] [--max-frames 240] [--voice-sec 5.0] [--lang-mode true|null]
       [--weights raw|ema] [--unknown-language error|null] [--device cuda]

All validation (spec, panel/pair selection, donor coverage, donor file load + tokens_hash +
site-key preflight, checkpoint/evaluator existence, fresh out-dir) happens BEFORE any write; a
validation failure exits nonzero with the output directory untouched.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
try:
    import numpy as np
except Exception:  # numpy is optional at import time (activation_capture style)
    np = None


def _load_sibling_by_path(name: str):
    """Load ``experiments/prosody/<name>.py`` by file path (standalone deployed copy fallback)."""
    path = Path(__file__).resolve().with_name(f"{name}.py")
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location(f"_upb_patching_{name}", path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


try:
    from experiments.prosody import activation_analysis as _aa
    from experiments.prosody import activation_capture as _ac
except Exception:  # standalone deployed copy without the repo package layout: load by path
    _ac = _load_sibling_by_path("activation_capture")
    _aa = _load_sibling_by_path("activation_analysis")


===== FILE 8: experiments/prosody/derive_transplant.py lines 1-130 (core) =====
#!/usr/bin/env python3
"""Checkpoint transplant builder: tensor-subset swaps between two checkpoints.

Problem (§26.1 EOS causal localisation, ``docs/SUPERVISED_TRACK.md:1638-1685``)
------------------------------------------------------------------------------
Two derived checkpoints are needed, each a *seam-controlled* graft of one
module from a donor checkpoint into a base checkpoint, everything else
byte-for-byte the base's:

* **S1** -- CTRL@2000 (PV-clean) + the W2 ``out_eos`` head: degradation
  there measures the seam penalty directly (``SUPERVISED_TRACK.md:1663-1665``).
* **S2** -- W2 + the child (B3@500) ``out_eos`` head (reverse transplant):
  must reproduce the child failure polarity (``:1666-1667``).

Later encoder/backbone swaps use the same tool with wider patterns.
Parents and donors are only read; the output is a new file plus a receipt.
A rescue failure without the S1/S2 seam controls (and S3) is
uninterpretable and must not be read as H3 (``:1673-1674``); this tool
builds the controlled objects, it makes no capability claim.

Why a new tool (existing derived-checkpoint builders cannot do this)
---------------------------------------------------------------------
* ``experiments/r9/next/derive_eos_ckpt.py:19,30-49`` replaces the EOS head
  *in one weight set only*, from a separate head file -- the opposite of
  the S1/S2 requirement that raw and EMA stay consistent.
* ``experiments/r9/next/derive_chimera.py:38-41`` swaps the *whole* ``cpe``
  dict between two arms of the same parent (refusals at ``:29-34``) and
  nulls the optimizer; no tensor-subset selection.
* ``experiments/r9/next/derive_merge.py:2-6,82-83,120`` builds an
  arithmetic merge ``P + lam*((A-P)+(B-P))`` over whole equal tensor sets
  of one parent; it never transplants a subset verbatim.
* ``experiments/r9/next/derive_weights_mix.py:45-64,132-133`` moves one
  checkpoint's *own* raw tensors toward its *own* EMA for given prefixes;
  there is only one source checkpoint, so a cross-checkpoint graft is
  inexpressible, and it nulls optimizer and EMA.

Checkpoint format (verified in code)
-------------------------------------
``upbn/acquire3.py:683-689`` saves::

    {"schema", "step", "model": model.state_dict(), "cpe": enc.state_dict(),
     "cpe_config", "ema": ema.shadow | None, "optimizer", "acq_sampler",
     "sampler_order", "sampler_pos", "completed_passes", "rng_python",
     "rng_cpu", "rng_cuda", "rng_flow", "config", "clip_stats", "parent",
     "exposure_rows"}

by ``torch.save`` to a ``.tmp`` file, fsync, ``os.replace``
(``acquire3.py:690-695``; directory sync at ``:218-224``) -- the atomicity
convention this tool follows. Reading with ``--weights ema`` overlays
``ck["ema"]["<group>.<name>"]`` onto the raw state dicts, each EMA tensor
cast to the raw tensor's dtype (``acquire3.py:424-433``, the ``weights_of``
closure; same overlay in generation/eval at
``scripts/eval_upb_native.py:477-487``). The EMA shadow holds *trainable*
parameters only -- ``model.<k>`` for ``requires_grad`` model parameters
plus ``cpe.<k>`` for all encoder parameters (``acquire3.py:603-606``),
stored as float clones (``upbn/train.py:300-303``) -- so a tensor absent
from ``ck["ema"]`` (e.g. a frozen ``out_eos``) is read from the raw dict
even under ``--weights ema``. ``experiments/prosody/weight_delta.py:795``
loads with ``torch.load(..., mmap=True, weights_only=False)`` and applies
the same overlay strictly at ``:808-833``; ``weights_only=False`` means:
only load checkpoints you trust.

Tensor-name conventions (flat names, verified)
----------------------------------------------
Patterns match the *flat* qualified names used by the loaders
(``model.<state-dict key>`` / ``cpe.<state-dict key>``; raw state-dict keys
themselves are unqualified, e.g. ``ck["model"]["flow_lm.out_eos.weight"]``
at ``derive_eos_ckpt.py:19``):

* EOS head: ``model.flow_lm.out_eos.{weight,bias}``
* encoder: ``cpe.*`` (``upbn/objective3.py:375-376``)
* backbone: ``model.flow_lm.transformer.*`` (``objective3.py:378-379``;
  192 tensors, ``SUPERVISED_TRACK.md:1670-1671``)
* flow head: ``model.flow_lm.flow_net.*`` (``objective3.py:380-383``;
  66 tensors, ``SUPERVISED_TRACK.md:1671``)

Matching is ``fnmatch.fnmatchcase`` on the full flat name, so ``*`` also
crosses ``.``: ``model.flow_lm.out_eos.*`` selects exactly the head.

Semantics and limits
--------------------
* The swap is applied **per container**: raw ``model``, raw ``cpe`` and
  the EMA dict (keyed by flat names). A tensor present in the base
  container and matched by a pattern takes the donor container's tensor
  (same flat name); in the torch IO path it is cast to the *target*
  container's dtype, detached to CPU and cloned, mirroring the
  cast-to-raw-dtype overlay above. Tensors absent from a base container
  are never invented, and donor-only tensors are never inserted: swaps
  iterate over base names, so a donor tensor with no base counterpart
  keeps the base's (absence of a) tensor. If the head is not in the EMA
  shadow, the EMA container simply has nothing to swap and an
  ``--weights ema`` reading falls back to the transplanted raw tensor.
* A shape mismatch on any matched tensor (in any container) refuses the
  whole transplant (``ValueError``, no output). A pattern matching no
  base tensor, and a matched base tensor absent from the donor container,
  leave the base tensor unchanged and are reported (receipt
  ``missing.patterns`` / ``missing.donor_tensors_by_container``); a clean
  transplant reading requires both to be empty -- read the receipt.
* All other payload fields are preserved verbatim from the base
  checkpoint (same objects), **including its optimizer state, which is
  therefore stale for every swapped tensor**. Derived checkpoints are
  inference/generation objects only: never resume them, never use them
  as a training parent. No provenance key is inserted into the payload
  (unlike the ``chimera`` builders) so that a whole-checkpoint diff
  against the base shows exactly the swapped tensors and nothing else;
  provenance lives in the receipt.
* Refuse-to-overwrite: the output checkpoint, the receipt and their
  ``.tmp`` siblings must not exist; the output must differ from both
  sources. Base and donor must be distinct files unless
  ``--allow-identity`` is given (the identity control: swapping a
  checkpoint with itself must yield a tensor-equal derived file).

Pure core (no torch)
--------------------
``swap_tensors(base_sd, donor_sd, patterns)`` over plain dicts whose
values are tensor-like (a ``.shape`` attribute, as torch/numpy/fakes have)
or nested lists/tuples/scalars: returns ``(new_sd, swapped_names,
missing)`` where ``missing`` is the sorted union of unmatched patterns
and matched base tensor names absent from the donor. Inputs are not
mutated; values are shared, not copied (the IO layer clones via its
adapter). ``swap_checkpoint_payloads`` lifts the same core to whole
checkpoint payloads (raw + EMA containers). ``validate_patterns`` /
``validate_paths`` are the spec checks (non-empty, duplicate-free
patterns; distinct sources; output distinct from sources and receipt).

CLI
---
    derive_transplant.py --base CKPT --donor CKPT --swap PATTERN
                         [--swap PATTERN ...] --out DERIVED.pt
                         [--receipt PATH] [--allow-identity]

===== END OF INPUT =====
