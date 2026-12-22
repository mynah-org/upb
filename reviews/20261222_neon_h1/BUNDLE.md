Independent scientific consultation (read-only; do not edit, execute,
launch jobs, access credentials, or grant any GO). You are co-investigator
for one night of autonomous research on UPB (Universal Phonetic Backbone).
Only ONE GPU worker (dgx1) is available to UPB tonight; the other (dgx2)
is reserved for an independent project and must not be used for UPB loads.
Budget remaining is ample but the design must be economical and sequential.

CONTEXT (all evidence in the inlined files, in order):
1. TF_V3_ANALYSIS.md — paired differential just completed: EOS head fires
   after Tend-trim+silence far more than after 0.5*Tend+silence (pv 51%/48%
   vs 1%, discordant 38v0/36v0; delta-logit ~+10 at k=3, CIs exclude 0).
   Preregistered branch A1 taken: completion-contingent response, so H8-lite
   (auxiliary countdown head) is excluded pending new evidence. H1 audit:
   replay pool trailing silence p90 1.0s vs Arabic donor 0.15s.
2. EOS_LOSS_AUDIT.md — _eos_loss label construction audited: no lost EOS
   positive (collate terminal slot); falsified as a mechanism.
3. A3_READOUT_RECEIPT.md — Track C LOPO steering: verdict INCONCLUSIVE
   (C1 median +0.212 vs clean gap +3.43, below 25% floor 0.86; C9 exact 0;
   C3 wrong-delta +1.25 and C12 k=2 +1.34 descriptive medians exceed C1).
4. GATE0B_RECEIPT.md — anchored prefill transplant Gate-0b: L12 creation
   +1.15 pooled vs clean gap +3.43; distant +0.04, wrong-modifier -0.36.
5. excerpt_60.md / excerpt_62.md — Arabic dose + enlarged q panel:
   /q/ recall enlarged parent 0.042 -> D3a@3000 0.446, D3b 0.502; dose
   +0.103 [+0.023,+0.190]; PT-context +.056 inconclusive. EOS pathology:
   PV late 0.42-0.47 inherited all doses; PT premature 0.24-0.32 from 1k.
6. excerpt_64.md + excerpt_64c.md — TF v1/v2/v3 preregistrations and the
   sec.64c branch rule (A1/A2/B) under which TF v3 was run.
7. tf_eos.py — the teacher-forced wrapper (v3 helpers: trim/silence; hook
   feeds pre-encoded GT latents step by step, EOS silenced, exact logits
   recorded). The pause/stretch probe must extend THIS tool.

QUESTIONS — answer each with concrete design choices, numbers where the
evidence supports them, and explicit falsifiers. Classify claims as
measured facts vs hypotheses. End with a ranked tonight-plan (next 3
experiments on one GPU, cheapest discriminating first) and what NOT to run.

Q1 (H1 intervention). Design the speech-bounds trimming experiment:
- Which pools to trim (Arabic donor? replay pools? both?) and how to verify
  bounds accuracy / terminal phonetic-content preservation with existing
  STIT instruments before training.
- Parent checkpoint and dose for a screen (continue from D3a@3000? fresh
  step from PAR23?), and the matched control that separates target-quality
  effects from exposure/duration confounds (e.g. trim-only vs duration-
  matched untrimmed, or silence-replaced vs silence-removed variants).
- Donor/replay ratio in seconds and frames before/after trimming; how to
  keep retention attribution clean.
- Primary EOS endpoints (PV late, PT premature, silent-tail duration
  distribution, caps, repetition) + retention duals + Arabic /q/ guard;
  decision rule for promoting H1 to a full continuation vs abandoning.
- Risks: bounds errors eating terminal phones, distribution shift,
  shortening changing effective dose.

Q2 (pause/stretch anti-leakage probe). Design the discriminating TF probe
to separate: (i) open-loop elapsed/remaining timer, (ii) closed-loop
response to actual phonetic progress, (iii) residual-content representation,
(iv) acoustic-end/silence cues. Manipulations must be implementable in
tf_eos.py by transforming the pre-encoded GT latent stream. For each
manipulation give the predicted firing-frame/logit pattern under each
mechanism, the exact endpoint (alignment to manipulated vs original Tend),
and leakage/alignment controls (frame-repeat vs silence vs noise insertion;
insertion position; total-length confounds). Pick the minimal cell set
that discriminates, with cell costs in items x arms.

Q3 (Track C after A3 INCONCLUSIVE). Why might Gate-0b's positive causal
signal (+1.15 pooled, matched donor transplant) fail to appear as an A3
LOPO-steering effect (+0.21 median, floor 0.86)? Consider estimand
(pooled-token vs per-pair median), intervention mismatch (transplant vs
estimated direction), alignment, saturation, downstream propagation, and
the C3/C12 descriptive inversions. Recommend ONE next discriminating
experiment for tonight (generation/scoring only, no training unless cheap
and justified), with controls (identity alpha=0, distant span, wrong
modifier, KV-bypass where applicable), dose-response and bidirectionality
checks, and the decision rule that would count as progress vs closure of
this line. Do not propose merely repeating A3 with different alpha.

Q4 (routing). Given A1 + H1 audit, is H8-lite correctly excluded, and what
evidence tonight would legitimately reopen it? Any other high-value
diagnostic on the single available GPU before committing to training?


===== FILE: reviews/20261222_tfsmoke/TF_V3_ANALYSIS.md =====
# TF v3 paired differential — analysis and sec.64c branch (2026-12-22)

Data: 8 cells COMPLETE (wrapper `5bea2315…`, review fixes F1-F9 +
clip amendment): D3A3000 on dgx, PAR23 on dgx2; panels pt
(100 items, 34 judged) and pv (202 items, 90 judged); per judged
item paired {trim 1.0, trim 0.5} x silence-25. Traces and receipts
in `v3/<ARM>_<panel>_f<frac>/`; machine-readable paired stats in
`v3/full_paired_analysis.json` (script `tf_v3_analysis.py`).

Exclusions (both, counted): clipped items (labelled Tend beyond
encoded GT; effective trim clipped, silence from physical audio
end) — pt 6/34, pv 13/90, identical item sets in both arms;
censored windows: 0 beyond clipped (every window filled).

## Measured (paired, per arm x panel)

| arm | panel | n | fire f1.0 | fire f0.5 | both | f10-only | f05-only | McNemar p |
|---|---|---|---|---|---|---|---|---|
| D3A3000 | pt | 28 | 9 (32%) | 2 (7%) | 0 | 9 | 2 | 0.065 |
| PAR23 | pt | 28 | 10 (36%) | 2 (7%) | 0 | 10 | 2 | 0.039 |
| D3A3000 | pv | 77 | 39 (51%) | 1 (1%) | 1 | 38 | 0 | ~7e-12 |
| PAR23 | pv | 77 | 37 (48%) | 1 (1%) | 1 | 36 | 0 | ~1.5e-11 |

Paired delta-logit Dl(k) = logit_Tend(trim+k) - logit_0.5Tend(0.5trim+k),
median [bootstrap CI95], all twelve CIs exclude 0:

| arm/panel | k3 | k6 | k12 |
|---|---|---|---|
| D3A pt | +8.05 [+6.41,+11.31] | +3.36 [+2.16,+5.66] | +3.22 [+1.81,+4.40] |
| PAR pt | +8.68 [+6.59,+11.72] | +3.84 [+2.56,+6.22] | +3.16 [+1.85,+4.25] |
| D3A pv | +9.61 [+8.36,+11.08] | +4.37 [+3.81,+4.84] | +3.02 [+2.61,+3.72] |
| PAR pv | +9.81 [+8.95,+11.04] | +4.65 [+3.94,+5.18] | +3.10 [+2.59,+3.59] |

Arm profiles are again near-identical (D3A3000 vs PAR23): the
paired differential, like TF v1/E6, does not isolate the PAR->D3A
EOS regression.

## Branch (sec.64c, preregistered): A1

The head fires after the Tend trim (+silence) at materially higher
paired rates than after the 0.5*Tend control (+identical silence)
on both panels and both arms — pv cleanly (f0.5-only = 0, both-fire
= 1 item/arm), pt with a minority caveat (2/28 items per arm fire
only at the 0.5 trim; Tend firing itself reaches only ~1/3 of pt
items within 12 silence frames vs ~1/2 on pv). Panels are
concordant in direction (no A1-vs-A2 discordance), delta-logits are
large positive everywhere. Per the locked branch rule this is the
**A1 pattern: content-completion-contingent response; do NOT run
H8-lite.** Routed next investigations (already partly executed):
H1 trailing-silence/target-end mismatch between training pools
(audit measured in the 2026-12-22 early window: replay trail
p90 1.0s vs AR donor 0.15s; `_eos_loss` label audit this window:
no drop — see EOS_LOSS_AUDIT.md), and free-run vs TF calibration.

Caveats (evidence classes): firing is probabilistic, not
deterministic — about half of pv and two-thirds of pt items do not
cross -1 within 12 silence frames even at Tend, although their
paired delta-logits are strongly positive. This design cannot
distinguish closed-loop content tracking from an open-loop
elapsed+length timer (Neon anti-leakage pause/stretch probe still
owed for any mechanism claim); the A1 routing follows the
preregistered branch definition as written. Clipped items
(pt 6/34, pv 13/90) are excluded from denominators; their f1.0
readings (silence from physical audio end) are in the traces for
descriptive use. Single seed (11), cfg=2, two arms, one checkpoint
pair — no cross-checkpoint/speaker generalization claim.

## NOT verified

- Branch robustness on the clipped-item subset (excluded by design).
- Pause/stretch closed-loop probe (owed before any H8-style claim).
- H1 causal role in the PAR->D3A regression (audit measured;
  intervention — STIT speech-bounds trimming of training pools —
  not yet run).
- Free-run vs TF calibration gap quantification.


===== FILE: reviews/20261222_tfsmoke/EOS_LOSS_AUDIT.md =====
# `_eos_loss` longest-in-batch label audit (2026-12-22, sec.64c owed item)

Question (Neon H8 consult): does `_eos_loss` drop the positive EOS
label on the longest sequence per batch?

**Answer: NO (measured, code-traced + simulated).** The suspicion is
falsified in its tested form by the collate's terminal EOS slot:

- `upbn/train.py:183` collate pads to `t_max = max_len + 1`
  ("latents with one terminal EOS slot", docstring line 181), so
  even the longest row (length `t_max-1`) has a padding frame at
  index `L`.
- `upbn/objective3.py:96-102` `_eos_loss`: `shifted[t] = mask[t-1]`
  (with `shifted[0] = mask[0]`), `is_eos = ~mask` with
  `is_eos[0] = False`. For a row of length L the positive term
  `softplus(-logit)` lands exactly at `t == L` (first padding frame,
  shifted=True), and negative terms cover `t = 0..L-1`. The longest
  row's positive therefore exists at the terminal slot; tied-longest
  rows each get theirs.

Executable check (pure-Python replica of the mask/shift logic,
synthetic lengths incl. ties, single-row and all-length-1 batches):
every row gets exactly one positive at `t == L` and `L` negatives —
PASS all cases.

Scope limits: this audits label construction only. It does not
measure whether the terminal-slot input (zero latent at the padding
position, backbone input shifted by one frame via `assemble`) makes
the positive example harder/easier to fit, nor any duration-coupled
effect through sampling frequency. Those remain open hypotheses, not
findings. No code change warranted by this audit.


===== FILE: reviews/20261222_a3impl/A3_READOUT_RECEIPT.md =====
# Track C A3 readout receipt — verdict INCONCLUSIVE (2026-12-22)

Status: readout EXECUTED on dgx2 (2026-12-22T08:19–08:27+01:00, under
`cpu.sh`). Raw: `a3_readout.json` (this dir). Decision module:
`experiments/prosody/a3_decide.py` (embedded in the readout and
recomputed identically on the dev Mac from the same dict — only
last-ulp float differences in three cell means, numpy worker vs
CPython summation order; verdict and every decision field equal).

## Blocker resolved (previous window's open item)

`pt_hidden_export.py`/`feat_candidates.py`/`probe_fit.py` were
reported not found after searches of the worker home trees. They
exist in this repo (`reviews/20261218_ptnasal/`, plus
`pt_nasal_export.py` in `reviews/20261217_ptnasal/`) and on dgx2 at
`/tmp/ptpatch_read/` + `/tmp/ptnasal18/` (R1 pools:
`r1_hidden` prefix, 3856 tokens, 2026-12-18). SHA-256 on dgx2,
dgx (deployed symmetric 2026-12-22) and this checkout agree:
exporter `73a3e6b0…`, feat `1db156b2…`, probe `6fe1c27d…`,
pt_nasal_export `c4d5bf1b…`. Deployed `readout_a3.py`
(`63959ba3…`) to `~/upb/reviews/20261222_a3impl/` on both workers
(`a3_decide.py` `b3f5edce…` already identical on dgx2; deployed
to dgx this window). Environment fingerprint both workers:
python 3.12.3, torch 2.10.0+cu130, numpy 2.5.4, transformers
4.56.0; STIT pin `8b9631f` src used explicitly.

Inputs: PAIRS `staging-ptpatch/pt_nasal_pairs.jsonl` (30 rows),
CAPTURE_DIR `PTPREFILL-CAPTURE-GATE0B`, SWEEP_ROOT
`exp/nc1` (12 `A3-C*` dirs), R1_PREFIX `/tmp/ptnasal18/r1_hidden`,
R1_EXTRACT `/tmp/ptnasal18/r1_hidden.jsonl`, EXPORTER_DIR
`/tmp/ptpatch_read`, STIT_SRC `upb-runtime/stit/8b9631f/src`.
Frozen thresholds reproduce Gate-0a exactly: probe_frozen
-4.857163, probe_primary -6.958065, posterior_f5 -2.093172.
Integrity: 15 pairs, 180 cell items (12 parity skipped by design),
0 skipped cell dirs, applied 15/15 in every cell, C9 (alpha=0)
delta exactly 0.0 (max abs 0.0, n=14 usable after cap exclusion),
machinery_failed=false, qualifying n=15.

## Verdict (locked DESIGN sec.8 / sec.65 rules): INCONCLUSIVE

Reason code: `c1_median_below_25pct_of_clean_gap`.

Primary leg (probe_frozen, per-pair token-mean deltas vs own clean):

| quantity | value |
|---|---|
| clean gap median (15 pairs) | +3.43 (mean +3.46) — replicates Gate-0b +3.43 |
| C1 tgt-delta L12 a1.0 median | +0.212 (mean +1.028; pooled-token median -0.147, desc.) |
| 25% of clean gap (magnitude floor) | 0.857 — C1 median isbelow it |
| C1 median bootstrap CI95 | [-1.28, +2.34] (contains 0) |
| C2 a0.5 median | -0.166 (dose monotone C2<C1 holds trivially) |
| C3 wrong-delta median | +1.252 |
| S = median[d(C1)-d(C3)] | +0.247, CI95 [-1.21, +0.79] (contains 0) |
| C5 zero-shot delta median | -0.022 (no corroboration) |
| C7 distant median | +0.176 (within 0.25xgap null band) |
| C10 L0 median | -0.137 (within band) |
| C6 median / additivity | +0.430 / dominance (A=+0.210) |
| C11 (mod, -delta) median | +0.242 vs clean_mod (descriptive) |
| C12 (k=2 tgt) median | +1.345 (mean +2.264; descriptive, not gated) |

Reading (evidence classes): the locked rule fires INCONCLUSIVE, not
NEGATIVE — C1 and S medians are positive but C1 is far below the
25%-of-gap magnitude floor, C5 does not corroborate, and both CIs
contain zero. The k=1 LOPO steering direction does not reproduce
the Gate-0b A1 creation effect (+1.15 pooled) on this readout: the
pooled-token descriptive for C1 is -0.15. Descriptively (hypothesis
only, not gated): the wrong-modifier delta (C3 +1.25) and the k=2
span (C12 +1.34) shift the frozen leg more than the k=1 tgt delta,
which is the opposite specificity pattern from Gate-0b's falsifiers;
whether that reflects span width, delta estimation noise at n=14
estimators, or direction non-specificity is not resolved by this
readout. Per sec.65, a clean negative would route to the Neon #18
pivot; this is not a clean negative, and no larger-N steering is
licensed by this result alone. Any follow-up (k=2 primary, pooled
estimand, different layer) needs a new preregistration decision.

Limitations carried: F6 local integrity gates absent (sec.65
decision 6); single checkpoint (TRIM25P-S23@500), 15-pair pool;
per-pair token-mean estimand (pooled descriptive reported beside,
Gate-0b continuity); cap-frame exclusions 1/cell in C2-C6/C8-C10.

## NOT verified

- Scientific claim above PROVISIONAL-mechanism scope: one
  checkpoint/one panel; independent review of the readout path was
  the a3review PASS WITH FINDINGS (fix receipt) — this execution
  adds worker evidence (C9 exact identity, thresholds reproducing
  Gate-0a, embedded/recomputed decision agreement) but no new
  checkpoint replication.
- C12/C11 descriptive cells (not part of the gated verdict).
- Why C3/C12 descriptives exceed C1 (hypotheses above untested).


===== FILE: reviews/20261221_gate0a/GATE0B_RECEIPT.md =====
# Track C Gate-0b receipt — TRIM25P pool rerun (2026-12-21, diagnostic-only)

Design: `DESIGN_GATE0B.md` (= Gate-0a cells/rules, TRIM25P-S23@500 pool).
Raw: `gate0b_readout.json`. Integrity: 13/13 artifact-COMPLETE; 15/15
capture NPZs; every cell applied 15/15 items; cap-frame (240) items
<=1/cell excluded from deltas and counted.

## Machinery (reproduced panel-wide)

- Alpha=0 at L12: paired frozen-leg delta exactly 0.00 (n=19).
- L23 at alpha 0.5/1.0: delta exactly 0.00 (n=19) -- structural null.
- Posterior f5 sentinel (-1e9) recurs on specific tokens incl. alpha=0;
  posterior leg read by median only and is ~0 in all cells (insensitive).

## Phonetic readout (paired delta vs own clean condition)

Clean mod-host frozen gap over 15 pairs: median +3.43, 14/15 positive
(healthy instrument vs Gate-0a's saturated PTACQ baseline).

Frozen leg, creation (median / mean):
- L0: a0.5 +0.15/+0.43, a1.0 +0.19/+1.93 (mean outlier-driven)
- L6: a0.5 +0.03/+0.55, a1.0 -0.43/-0.72
- L12: a0.0 0.00/0.00, a0.5 +0.09/+0.07, a1.0 +1.15/+1.14
- L18: a0.5 +0.06/-0.51, a1.0 +0.10/+0.16
- L23: 0.00/0.00 at both doses
Primary leg at L12: a0.5 median -0.85 -> a1.0 median +1.33.
Abolition L12 a1.0 (diagnostic only): median +0.08 ~ 0, as expected
under the structural KV-bypass of the reverse direction.

## Verdict: localization rule MET at L12 (diagnostic scope)

Pre-registered rule: alpha=1 effect at a mid layer exceeding L0 and L23
controls, monotone in dose. At L12 (frozen leg): 0.00 (a0) < +0.09
(a0.5) < +1.15 (a1.0), vs L0 median +0.19 and L23 0.00. Median effect
~1/3 of the median clean host->mod gap (+3.43). L6/L18 show no
comparable pattern; the L0 mean is outlier-driven (median ~0).

Scope limits: one checkpoint (TRIM25P-S23@500), 15 pairs, saturated
host baseline (continuous deltas only, no binary flips), and the
distant-suffix / wrong-modifier falsifiers are NOT yet run (spec-mode
extensions owed). Status: PROVISIONAL positive for anchored-prefill
A1 mediation at L12; no causal claim published from Gate-0b alone.
Next per Neon #18 branch rule: A1 passes -> A3 design (leave-one-pair-
out with wrong-modifier contrasts) after the two falsifier extensions.

## Falsifier addendum (2026-12-21T22:20Z): distant-suffix + wrong-modifier

Cells (same capture/pool/readout; `gate0b_falsifier_readout.json`,
420 cell items). Frozen-leg paired medians vs clean host:

- A1 L12 a1.0 (positive control, reproduced): +1.15 (mean +1.14, n=22)
- DIST L12 a1.0 (span >=4 symbols downstream): +0.04 (mean -0.30)
- DIST L6 a1.0: +0.12 (mean -0.04, 1 cap item excluded)
- WRONGMOD L12 a1.0 (length-marked wrong donor, same site/span): -0.36
  (mean -0.77)
- WRONGMOD L12 a0.5: -0.46 (mean +0.05)

Both falsifiers pass: the L12 effect is span-localized (off-target
span null) and donor-identity-specific (wrong-modifier donor null),
under the same application/integrity records (15/15 applied per cell,
wrong_modifier recorded). Verdict upgrade: diagnostic positive at L12
on TRIM25P-S23@500 (15 pairs, continuous probe deltas, saturated host
baseline -- no binary endpoint). Still PROVISIONAL as a mechanism
claim: single checkpoint/pool; independent replication owed. Next per
Neon #18 branch rule: A3 design (leave-one-pair-out composition with
wrong-modifier contrasts), not run tonight.


===== FILE: reviews/20261222_neon_h1/excerpt_60.md =====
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



===== FILE: reviews/20261222_neon_h1/excerpt_62.md =====
## 62. Enlarged q panel evaluation (PREREGISTERED 2026-12-20; Neon #16)

DIAGNOSTIC_ONLY. Promotion remains HALTED; this section licenses at
most a §60-style promotion-candidate DESIGN if every §59 branching
condition holds on the enlarged panel. No §62 generation entry may
queue before the panel manifest is built, hash-frozen, and recorded
here (Neon #16: enlarged panel must be preregistered before §62
evaluation; thresholds unchanged).

**Panel.** Plain-k/q Arabic evaluation items, n ≥ 150 target items
(current §59/§60 panel: 54 common items, 24 speakers,
`r1_probe_delta.json`; recall SE ≈ 0.065 — the CI-lo leg
is under-powered at that size). Construction reuses the existing
ar-probe panel builder and item filters verbatim; only the item
count grows (next eligible items from the same eval pool, same
selection rules). Frozen manifest sha256 recorded in this section
before first generation. Speakers eval-disjoint from the AR donor
train pool (asserted by builder, receipted). GT-side twins (plain k)
included per existing panel form; FA estimand unchanged.

**Gate form (unchanged from §59, verbatim legs):** q pass = recall
≥0.40 OR Δrecall ≥+0.30 (speaker-cluster CI-lo ≥+0.20), AND FA point
≤0.15 AND cluster CI-up ≤0.25, AND AUC ≥0.75; computed by the frozen
readout (`corrected_readout.py` v2 hashes). ʕ retained form and PT
dual-bulk Q3 form also unchanged and reported alongside.

**Primary comparisons (predeclared, no seed shopping):**
1. Dose: D3a@3000 (seed 23) vs B3b@2000 (seed 23), enlarged panel.
2. Context: D3b@3000 (seed 23) vs D3a@3000 (seed 23), enlarged panel.
Secondary (reported, not decisive alone): R1 (seed 11) endpoints on
the enlarged panel; D3a/D3b intermediate checkpoints if the dose
curve legs warrant. Both train seeds reported for every checkpoint
that has them.

**Power note.** At n=150, recall SE ≈ 0.04 near 0.35; the Δrecall
CI-lo ≥+0.20 leg remains the binding constraint and is the point:
a pass must be a measurement, not a lucky draw.

**EOS legs.** PV47S multi-seed gens + caps-8 required before any
promotion-candidate design (Neon #15 gate 2); §62 diagnostic
readouts report PV47 single-seed as-is and label caps8 NOT MEASURED
where absent. EOS diagnose dumps at D3a@1000/2000/3000 and
D3b@3000 (fixed retry entries; mkdir defect per D3B-02) precede any
§62 claim about EOS state.

**Budget.** Generation + scoring only; cap 3.0 GPU-h for this
section (expected ~1.5–2.5). Budget at preregistration:
188.5/380 (guard read 2026-12-20T23:41Z, incl. 0.5 peer margin).

**§62 addendum (Neon #17, 2026-12-21; `reviews/20261221_neon17/`).**
CPU sizing done before freeze: parent p0 = 0.056, paired SD(d) =
0.505, speaker ICC rho = 0.082, DEFF = 1.11 at n=54 (optimistic —
few clusters). Pool ceiling MEASURED: the heldout written pool has
95 q-rows / 28 speakers — n≥150 and G≥40 are unreachable from it.
Panel source therefore expands to the full CV17 Arabic test split
under the same written-IPA route as the heldout pool, receipted,
speaker-disjoint from donor train, targeting n≥150, G≥40,
per-speaker cap ≤6, seeded-hash-shuffle builder ordering
(documented). Estimands: full panel AND disjoint fresh extension
side by side (extension = unpeeked confirmatory estimand; promotion
may not rest on the original 54 alone). Holm-Bonferroni 97.5% CIs
across the two primary comparisons (no fixed-sequence gatekeeper);
tie-break prefers simpler D3a unless D3b beats it on its criterion
without regressions; second-seed confirmation required if the
winner clears only via the delta leg below recall 0.40. FA=0 uses a
non-degenerate speaker-level exact bound (n_eff), not the degenerate
bootstrap CI-up = 0. MDE predeclared ≈12–14pp: arm-vs-arm CIs
spanning zero are INCONCLUSIVE, never equivalence. Sizing target
n_eff ≥110. Fallback if pool expansion slips: heldout-only panel
(≤95 items, G=28) labelled UNDER-POWERED in advance.

**Panel freeze (2026-12-21, CPU build on dgx).** Builder
`reviews/20261220_s61prep/build_s62_panel.py` (seeded hash order
`s62panel-v1`, cap 6/speaker, duration [1,15] s, audio-exists
assert; fail-closed). Manifest
`staging-step4/s62panel/s62_q_panel.jsonl` sha256
`48744a7c6e45e3a436e0aed9be5e4a695d1e2cce40c235df23801db2b7d6635a`:
**150 items / 81 speakers** (current 34 unique items / 54 marked
rows locked in; extension 116 items). Tier composition: written
44 items (34 current + 10 extension), other tiers 106 — the
written subset is reported as a continuity stratum alongside the
full panel and the disjoint extension (116 items). No §62
generation may run on any other manifest; deployment to the second
worker requires the same sha256 verified.

**§62 outcome (2026-12-21; `reviews/20261220_s61prep/D3_REPORT.md`).**
Enlarged panel (213 marked / 81 speakers): D3a@3000 recall .446
(Δ+.404, CI-lo +.338, AUC .893, FA .038) and D3b@3000 .502
(Δ+.460, CI-lo +.386, AUC .922, FA .009) pass the §59 q form on
full AND extension-only estimands; B3b passes via the delta leg
(Δ+.300, CI-lo +.226). Primary comparisons at 97.5% simultaneous
CIs: dose D3a−B3b +.103 [+.023,+.190] (real); context D3b−D3a
+.056 [−.004,+.120] (INCONCLUSIVE — tie-break selects the simpler
D3a recipe; D3b PT-retention advantage recorded). EOS diagnose on
all D3 checkpoints: EOS_PATHOLOGY throughout (PV late .42–.47,
PT premature .24–.32) — clean-EOS gate not met, promotion stays
HALTED per §59 branching (EOS mechanism track next, AR recipe
frozen at D3a-3000-natural). Seed-11 @3000 replica queued for the
two-seed gate. Endpoint-checkpoint builder defect S62-04 recorded
(first-pass endpoint cells ran @2000; corrected entries reran).



===== FILE: reviews/20261222_neon_h1/excerpt_64.md =====
## 64. EOS teacher-forced counterfactual + H8-lite gate (2026-12-22, PREREGISTERED)

Context: E6 CPU diagnostic on frozen free-running dumps
(`reviews/20261222_e6/E6_REPORT.md`): no generalizable linear
remaining-content signal in z beyond elapsed+length (partial dR2 <= 0
in 5/6 cells), EOS head orthogonal to all progress probes, no
pre-cutoff drift elevation, stop time compresses duration
(stop ~ 0.2*Tend + 0.5*Lsym). Neon EOS review branch rule: TF-clean +
drift => H2 screen; TF-fails + no remaining signal => H4 -> H8-lite.

Design (0-training diagnostic, `experiments/r9/next/tf_eos.py`):
evaluator-wrapper like `eos_dump.py`; the evaluator's own generate
loop runs unchanged except a forward hook on `flow.input_linear`
replaces the fed latent embedding from step 1 onward with the
reference utterance's GT latent (Mimi-encoded, normalized
(raw-emb_mean)/emb_std per `upbn/objective3.py`), armed per row via a
`voice_latents` wrap (disarmed during the generation-parity probe).
EOS silenced (threshold 1e9) so the full TF trajectory runs;
exact logits recorded by an `out_eos` hook and cross-verified against
the evaluator's own rounded traces (fail-closed on mismatch).
Injection stops at GT end; the tail free-runs. Classification by
`eos_replay.classify` (threshold -1.0, countdown 1, margins
early 0.1 s / late 0.6 s) against the labelled bounds in
`reviews/20261221_eosmech/D3A3000/items.jsonl` (relayed, sha in receipt).

Arms: PAR = SEQSTEP3TRIM25P-S23/train/checkpoint_000500.pt (ema);
D3A3000 = SEQSTEP5D3AAR-S23/train/checkpoint_003000.pt (sha256
cdcf1bf10e...). Panels: pt judged (34) + pv judged (90), seed 11,
cfg 2, lang-mode true, same manifests/prompts as the S61 dumps.

Decision rules (locked before the run):
- TF-good >= 80% on both panels (both arms): H2-residual supported ->
  screen = short-rollout / latent-noise robustness training.
- TF still premature/late (good < 80% on either panel, either arm):
  H4 confirmed -> H8-lite screen (training-time auxiliary remaining-
  frames supervision from z, prediction head discarded at inference;
  separate preregistration + Neon design review before any training).
- Intermediate (60-80%): INCONCLUSIVE between H2/H4; Neon consult
  before choosing. Removing GT-length tail items (>= 240 frames cap)
  is a counted stratum, never a silent exclusion.
Falsifiers: hook-slice vs evaluator-trace mismatch aborts the entry;
armed-sequence mismatch aborts; parity probe runs hook-free.
Cost estimate <= 1.6 GPU-h total (4 entries x ~0.4), smoke entry first.
No checkpoint is modified; no gate threshold changes.

## 65. Track C A3 LOPO steering (2026-12-22, PREREGISTERED under delegated window)

Authority: `reviews/20261222_a3design/DESIGN_A3.md` (design draft) with
coordinator decisions LOCKED 2026-12-22 (delegated autonomous window):
(1) minimal Neon-faithful instantiation — LOO steering-direction
primary at L12 (cells C1-C12), weak same-site additivity C6; C13
two-span two-feature composition BLOCKED (no second-feature panel
exists; must not be relabelled); (2) symbol (CPE segment) coordinates
locked; (3) steering semantics mirror Gate-0b A1 (live + alpha*sign*
Delta at anchored prefill row, conditional row only — KV-bypass
confound carried explicitly); (4) raw-mean Delta, norms recorded, no
renormalisation; (5) thresholds locked as DESIGN sec.8 (C1 median
>= 25% of clean gap, S = median[d(C1)-d(C3)] > 0, dose monotone,
C7/C10 null bands |median| <= 0.25 x C1, N >= 12 pairs floor,
additivity band +/-0.25 x d(C1)); (6) F6 local gates absent — every
claim carries the limitation. Machinery: commit 8e80da82; independent
review PASS WITH FINDINGS (reviews/20261222_a3review/): F2/F4/F5 fixes
and the capture-side Delta builder must land before the batch; worker
smoke incl. C9 alpha=0 bit-equality gates the batch. Panel: Gate-0b
15-pair PT nasal pool, checkpoint TRIM25P-S23@500, frozen readout legs
unchanged. Cost estimate 2.2-2.4 GPU-h for 11-12 entries (Gate-0a
basis, +/-50%). A clean negative routes to the Neon #18 pivot
(mod_A<->mod_B), not to larger-N steering. Results are PROVISIONAL
until review+smoke complete; no claim ceiling above "shared direction
+ same-site additivity" on one checkpoint/one panel.



===== FILE: reviews/20261222_neon_h1/excerpt_64c.md =====
### 64c. TF v3 paired differential (2026-12-22, PREREGISTERED; supersedes sec.64b bands)

Neon H8 consult (reviews/20261222_neon_h8/): naive TF v2 trim is
non-discriminating by causality (pre-trim states bit-identical to v1;
post-trim free-tail firing confounds stream-end tracking with
discontinuity response). The sec.64b decision bands above are
SUPERSEDED by this paired-differential design; the v2 smoke already
run (pt11v2, counts identical to v1) stands as a descriptive data
point only. TF v1 measured results (sec.64/64b) are unchanged.

Design (tf_eos.py extensions, default off; pure helpers pinned by
tests/test_tf_eos_v3.py):
- `--trim-frac F`, F in {1.0, 0.5} (other values refused): pre-encoded
  GT latents sliced at round(F*Tend_frames); Tend = midpoint of the
  labelled [end_min,end_max] interval (audio clock, FPS=12.5 =
  eos_replay.FPS, asserted at receipt). Judged items only; unjudged
  items run untrimmed and are recorded with trim_len null.
- `--silence-continue S`, S=25 (Neon +25 frames): after the trim,
  S Mimi-encoded digital-silence latent frames (3 s silence encoded
  once per run, normalised identically to GT) are fed instead of a
  free tail. Refused without --trim-frac and combined with the v2
  --trim-content-end flag (mutually exclusive trims). Flag values
  are canonical-spelling only (frac exactly "1.0"/"0.5", silence
  exactly "0"/"25", `--trim-content-end` exactly "0"/"1"; `=` forms
  refused; review F1/F2/F6, reviews/20261222_tfrev3/). A requested
  trim longer than the encoded GT is CLIPPED to the encoded length
  (silence then starts at the physical audio end), recorded per
  item as trim_requested vs trim_len with a receipt count, and
  clipped items leave the paired primary denominator — smoke
  pt11v3f10 evidence: 6/34 judged pt items overshoot by 3-81
  frames, so refuse-the-run (the first F4 fix) would have killed
  the batch; amended before any v3 batch entry ran.
- Index convention (hook-pinned): exact[0] is the boundary step (no
  injection); GT frame i is injected at step i+1, so the last
  GT-influenced logit index is trim_len and silence-relative logit
  k (1-based) is exact[trim_len+k].
- Cells: per judged item, paired {trim 1.0, trim 0.5} x silence-cont
  25, arms PAR23 + D3A3000, panel pt (34) + pv (90). Same parent,
  recipe seed 11 evaluator settings frozen in sec.64 (cfg=2, seed=11,
  lang-mode true, EOS silenced); smoke ONE entry first (D3A3000 pt,
  trim 1.0), read its TF_RECEIPT/output files, then the rest.

Primary endpoint: uncensored firing rate per cell (any exact logit
> -1 strictly within the 12 silence-fed logits after trim_len; a run
ending before the window fills is window_censored, reports
window_fired=null, and is excluded from the paired denominator —
never counted as firing; free-tail steps are never labelled
silence-relative) + paired delta-logit
Dl(k) = logit_Tend(trim+k) - logit_0.5Tend(0.5trim+k), k in {3,6,12}
(silence-relative indices as above), median + paired bootstrap CI
over judged items per panel/arm-pair. Secondary: logit@Tend and
max logit in [Tend-4, Tend] (already measured in v1).

Branch rule (Neon reconciliation, reviews/20261222_neon_h8/):
- A1: fires after Tend-trim AND NOT after 0.5*Tend-trim -> content
  completion is tracked; do NOT run H8-lite; investigate H1
  (trailing-silence/target-end shift PAR23 vs D3a) and free-run vs
  TF calibration.
- A2: fires after BOTH trims -> acoustic silence/discontinuity
  trigger, not text completion -> H8-lite redesigned (sec.64d owed)
  becomes eligible as the next training screen.


===== FILE: experiments/r9/next/tf_eos.py =====
#!/usr/bin/env python3
"""Teacher-forced EOS counterfactual (SUPERVISED_TRACK sec.64).

Wrapper around the pinned free-running evaluator, mirroring eos_dump.py:
the evaluator's own generate loop runs unchanged except that a forward
hook on flow.input_linear feeds the reference utterance's GT latent
(Mimi-encoded, normalized (raw-emb_mean)/emb_std) from step 1 onward
instead of the model-produced latent. EOS is silenced (--eos-threshold
>= 1e8 required) so the full trajectory runs; exact logits are recorded
by an out_eos hook and cross-verified against the evaluator's rounded
eos_trace (fail-closed). Injection stops at GT end (tail free-runs).

TF v3 (SUPERVISED_TRACK sec.64c, Neon-paired differential): --trim-frac
{1.0,0.5} slices pre-encoded GT latents at round(frac*Tend_frames)
(Tend = midpoint of labelled [end_min,end_max], audio clock, FPS=12.5;
a request beyond the encoded GT is clipped to the encoded length and
recorded) and --silence-continue S appends S Mimi-encoded digital-silence latent
frames (encoded once per run, normalized identically) after the trim
instead of a free tail. Primary endpoint per judged item: uncensored
firing (any exact logit > -1) in the 12 logits after the last
GT-influenced logit, plus paired delta-logit at silence-relative
k in {3,6,12}. Flags default off: absent, behaviour is v1/v2.

Arming: voice_latents is wrapped; call 1 is the evaluator's generation
-parity probe (hook disarmed). Each later call arms the GT of the
manifest row whose prompt_audio was passed. The pinned evaluator calls
generate once per row for cfg=2/seed=11/lang=true; anything else is a
recorded refusal. Outputs under --tf-out: tf_traces.jsonl (exact logits
per item), TF_RECEIPT.json (classification + provenance).
"""
import hashlib
import json
import os
import sys

SILENCED = 1e8


def _arg(argv, name):
    if any(a.startswith(name + "=") for a in argv) or argv.count(name) > 1:
        raise SystemExit(f"{name} must be given once, as `{name} VALUE`")
    if name not in argv or argv.index(name) + 1 >= len(argv):
        raise SystemExit(f"the evaluator arguments must include {name}")
    return argv[argv.index(name) + 1]


def _own(argv, name):
    """Own wrapper argument, given as `--tf-name VALUE` inside rest."""
    return _arg(argv, name)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


FPS = 12.5  # must equal eos_replay.FPS (asserted in the receipt section)
TRIM_FRACS = (0.5, 1.0)
SILENCE_KS = (3, 6, 12)
SILENCE_WINDOW = 12


def parse_tf_v3_flags(rest):
    """(trim_frac|None, silence_n) from own `--trim-frac/--silence-continue`.

    Fail-closed refusals (SystemExit): `=`-form spellings (they would
    escape the exact-token checks and leak into the evaluator argv),
    non-canonical values (frac must be exactly "1.0"/"0.5", silence
    exactly "0"/"25" per sec.64c, --trim-content-end exactly "0"/"1"),
    silence without a frac trim, and both trims together. Duplicates
    and missing values are refused by _arg.
    """
    for flag in ("--trim-frac", "--silence-continue", "--trim-content-end"):
        if any(a.startswith(flag + "=") for a in rest):
            raise SystemExit(f"{flag}=VALUE form is refused; use `{flag} VALUE`")
    has_frac = "--trim-frac" in rest
    trim_content_end = False
    if "--trim-content-end" in rest:
        val = _arg(rest, "--trim-content-end")
        if val not in ("0", "1"):
            raise SystemExit(
                f"--trim-content-end must be exactly 0 or 1, got {val!r}")
        trim_content_end = val == "1"
    if has_frac and trim_content_end:
        raise SystemExit("--trim-frac and --trim-content-end are mutually exclusive")
    frac = None
    if has_frac:
        raw = _arg(rest, "--trim-frac")
        if raw not in ("1.0", "0.5"):
            raise SystemExit(f"--trim-frac must be exactly 1.0 or 0.5, got {raw!r}")
        frac = float(raw)
    sil = 0
    if "--silence-continue" in rest:
        raw = _arg(rest, "--silence-continue")
        if raw not in ("0", "25"):
            raise SystemExit(
                f"--silence-continue must be exactly 0 or 25 (sec.64c), got {raw!r}")
        sil = int(raw)
        if sil > 0 and frac is None:
            raise SystemExit("--silence-continue requires --trim-frac (TF v3)")
    return frac, sil


def trim_length(frac, end_min, end_max, fps=FPS):
    """GT latent frames kept: round(frac * Tend_frames), audio clock."""
    tend = 0.5 * (float(end_min) + float(end_max)) * fps
    return int(round(frac * tend))


def clip_trim(requested, available):
    """Effective trim actually fed: min(requested, encoded GT frames).

    A labelled Tend beyond the encoded audio (smoke pt11v3f10: 6/34
    judged items, overshoot 3-81 frames) cannot be sliced further
    than the audio that exists; silence then starts at the physical
    audio end. The requested length is recorded per item and clipped
    items leave the paired primary denominator (sec.64c amended).
    """
    return min(int(requested), int(available))


def silence_endpoint(logits, trim_len, silence_len=0,
                     window=SILENCE_WINDOW, ks=SILENCE_KS):
    """Uncensored firing + silence-relative logits for one item.

    Index convention (pinned by the hook): exact[0] is the boundary
    step (no injection); GT frame i is injected at step i+1, so its
    logit is exact[i+1]. The last GT-influenced logit index is therefore
    trim_len, and silence-relative logit k (1-based) is exact[trim_len+k].
    Only silence-fed steps count: the window spans at most silence_len
    logits and k is reported only for k <= silence_len (free-tail steps
    are never labelled silence-relative). window_censored records a
    window that did not fill (run ended or silence shorter than the
    window); a censored window reports window_fired=None (unknown,
    excluded from paired denominators) — loop-end and partial windows
    never count as firing.
    """
    out = {"window_fired": None, "window_censored": None}
    for k in ks:
        out[f"logit_silence_k{k}"] = None
    if trim_len is None:
        return out
    seg = logits[trim_len + 1:trim_len + 1 + min(window, silence_len)]
    out["window_censored"] = len(seg) < window
    out["window_fired"] = (None if out["window_censored"]
                           else any(v > -1.0 for v in seg))
    for k in ks:
        idx = trim_len + k
        if k <= silence_len and idx < len(logits):
            out[f"logit_silence_k{k}"] = float(logits[idx])
    return out


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    evaluator, rest = os.path.realpath(argv[0]), argv[1:]
    out = _own(rest, "--tf-out")
    items_path = _own(rest, "--items")
    trim_content_end = ("--trim-content-end" in rest
                        and _arg(rest, "--trim-content-end") == "1")
    trim_frac, silence_n = parse_tf_v3_flags(rest)
    if float(_arg(rest, "--eos-threshold")) < SILENCED:
        print(f"--eos-threshold must be >= {SILENCED:g} (head silenced)", file=sys.stderr)
        return 4
    if any(a.startswith(("--cfg=", "--seed=", "--lang-mode=")) for a in rest) \
            or rest.count("--cfg") != 1 or rest.count("--seed") != 1 or rest.count("--lang-mode") != 1:
        print("a TF run is made for exactly ONE guidance value, ONE seed and ONE "
              "language mode, all given explicitly", file=sys.stderr)
        return 4
    if "--base-text-control" in rest:
        print("--base-text-control is not supported in a TF run", file=sys.stderr)
        return 4
    if _arg(rest, "--cfg") != "2" or _arg(rest, "--seed") != "11" or _arg(rest, "--lang-mode") != "true":
        print("TF sec.64 is preregistered for --cfg 2 --seed 11 --lang-mode true only",
              file=sys.stderr)
        return 4
    if os.path.exists(out):
        print(f"{out} exists", file=sys.stderr)
        return 6
    manifest_path = _arg(rest, "--manifest")
    rows = [json.loads(l) for l in open(manifest_path) if l.strip()]
    # Replicate the pinned evaluator's assign_prompts exactly: rows without
    # prompt_audio get a deterministic same-speaker mate; unpromptable rows
    # are skipped by the evaluator and must not enter the FIFO queues.
    def _select_prompt(row):
        audio = os.path.realpath(str(row["audio"]))
        prompt = row.get("prompt_audio")
        if not prompt:
            return None, "no_prompt_audio"
        if os.path.realpath(str(prompt)) == audio:
            return None, "prompt_is_target_recording"
        split = row.get("split") or {}
        if row.get("self_prompt") and split:
            ps, ts = split.get("prompt_s"), split.get("target_start_s")
            if ps is None or ts is None or float(ts) < float(ps):
                return None, "self_prompt_overlaps_target"
            return str(prompt), "self_split"
        if row.get("prompt_ipa") is not None and \
                str(row["prompt_ipa"]).strip() == str(row["ipa"]).strip():
            return None, "prompt_shares_target_text"
        return str(prompt), "explicit_independent"

    _by_spk = {}
    for r in rows:
        _by_spk.setdefault((str(r["language"]), str(r["speaker"])), []).append(r)
    _kept = []
    for r in rows:
        prompt, policy = _select_prompt(r)
        if prompt is None and policy == "no_prompt_audio":
            audio = os.path.realpath(str(r["audio"]))
            mates = sorted(
                (m for m in _by_spk[(str(r["language"]), str(r["speaker"]))]
                 if os.path.realpath(str(m["audio"])) != audio
                 and str(m["ipa"]).strip() != str(r["ipa"]).strip()),
                key=lambda m: m["filename"])
            if mates:
                digest = int(hashlib.sha256(
                    str(r["filename"]).encode()).hexdigest(), 16)
                prompt, policy = str(mates[digest % len(mates)]["audio"]), "speaker_mate"
        if prompt is None:
            continue
        _kept.append({**r, "prompt_audio": prompt, "prompt_policy": policy})
    rows = _kept
    items = {}
    for l in open(items_path):
        if l.strip():
            r = json.loads(l)
            items[r["id"].split("|")[1]] = r
    by_prompt = {}
    for r in rows:
        by_prompt.setdefault(str(r["prompt_audio"]), []).append(r)
    # Replicate the pinned evaluator's choose_rows order exactly (group by
    # language sorted, sha256(filename) order, duration window, per-language
    # cap): generation order is NOT manifest order (smoke r2 caught this
    # fail-closed). The armed-vs-trace filename check remains as the net.
    def _opt(name, default):
        return _arg(rest, name) if name in rest else default
    _langs = set()
    _lang_arg = _opt("--languages", "")
    if _lang_arg:
        _langs = {s for s in _lang_arg.split(",") if s}
    _per_lang = int(_opt("--per-language", "0"))
    _min_s = float(_opt("--min-seconds", "1.5"))
    _max_s = float(_opt("--max-seconds", "14.0"))
    _by_lang = {}
    for r in rows:
        if _langs and str(r["language"]) not in _langs:
            continue
        d = r.get("duration")
        if d is not None and not (_min_s <= float(d) <= _max_s):
            continue
        _by_lang.setdefault(str(r["language"]), []).append(r)
    ordered = []
    for lang in sorted(_by_lang):
        o = sorted(_by_lang[lang],
                   key=lambda r: hashlib.sha256(str(r["filename"]).encode()).hexdigest())
        ordered.extend(o[:_per_lang] if _per_lang else o)
    prompt_fifo = {}
    for r in ordered:
        prompt_fifo.setdefault(str(r["prompt_audio"]), []).append(r)
    os.makedirs(out)
    with open(os.path.join(out, "TF_MARKER.json"), "w", encoding="utf-8") as f:
        json.dump({"schema": "upb-tf-eos-marker/1", "evaluator_args": rest,
                   "ordered_filenames": [r["filename"] for r in ordered],
                   "trim_content_end": trim_content_end,
                   "trim_frac": trim_frac, "silence_continue": silence_n,
                   "tf_eos_sha256": sha256_file(os.path.realpath(__file__)),
                   "evaluator_sha256": sha256_file(evaluator),
                   "items_sha256": sha256_file(items_path),
                   "manifest_sha256": sha256_file(manifest_path)}, f,
                  ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    for p in (os.path.dirname(evaluator), _arg(rest, "--cpe-root"),
              _arg(rest, "--phoneme-root"), _arg(rest, "--pocket-root")):
        sys.path.insert(0, os.path.abspath(p))
    import numpy as np
    import torch
    import torch.nn.functional as Fn
    from hybrid.tts.phonemes import batch as serving

    state = {"armed": None, "step": 0, "voice_calls": 0, "logits": [],
             "arms": [], "refusals": []}
    load = serving.PhonemeBatchTTS.load

    def load_tf(*a, **k):
        tts = load(*a, **k)
        fl = tts.flow

        def eos_hook(_m, inputs, output):
            z = inputs[0].detach().float().cpu()
            if z.ndim != 2 or z.shape[0] != 1 or output.numel() != 1:
                raise RuntimeError(f"unexpected EOS head call: {tuple(z.shape)}")
            state["logits"].append(float(output.detach().float().reshape(-1)[0]))

        fl.out_eos.register_forward_hook(eos_hook)

        def il_hook(module, inputs, output):
            if state["armed"] is None:
                return None
            gt = state["armed"]["gt"]
            k = state["step"]
            state["step"] += 1
            if k == 0 or k - 1 >= len(gt):
                return None
            R = inputs[0].shape[0]
            g = gt[k - 1].to(module.weight.dtype)
            x = g.view(1, 1, -1).expand(R, 1, -1).contiguous()
            return Fn.linear(x, module.weight, module.bias)

        fl.input_linear.register_forward_hook(il_hook)
        orig_vl = tts.voice_latents

        def encode_gt(audio_path):
            from pocket_tts.data.audio import audio_read
            from pocket_tts.data.audio_utils import convert_audio
            try:
                wav, sr = audio_read(audio_path)
            except Exception:
                import soundfile as sf
                x, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
                wav = torch.from_numpy(x.T.copy())
            wav = wav.mean(0, keepdim=True) if wav.dim() == 2 else wav[None]
            wav = convert_audio(wav, sr, tts.sr, 1)
            return _normalize(wav)

        def _normalize(wav_1ch):
            with torch.no_grad():
                raw = tts.mimi.encode_to_latent(wav_1ch[None].to(fl.bos_emb.device).float())[0]
            if raw.shape[-1] != fl.ldim:
                raise RuntimeError(f"GT latent dim {raw.shape[-1]} != ldim {fl.ldim}")
            return (raw.float() - fl.emb_mean.float()) / fl.emb_std.float()

        _silence_cache = {}

        def silence_latents(n):
            """First n normalized latents of 3 s digital silence (once/run)."""
            if "lat" not in _silence_cache:
                from pocket_tts.data.audio_utils import convert_audio
                wav = convert_audio(torch.zeros(1, int(tts.sr * 3)), tts.sr, tts.sr, 1)
                _silence_cache["lat"] = _normalize(wav)
            lat = _silence_cache["lat"]
            if n > lat.shape[0]:
                raise RuntimeError(
                    f"encoded silence has {lat.shape[0]} frames < requested {n}")
            return lat[:n]

        def vl_wrap(path):
            state["voice_calls"] += 1
            out_v = orig_vl(path)
            if state["voice_calls"] == 1:
                return out_v  # generation-parity probe: disarmed
            queue = prompt_fifo.get(str(path), [])
            if not queue:
                state["refusals"].append(
                    {"prompt": str(path), "candidates": 0})
                raise RuntimeError(f"prompt {path} has no queued manifest row")
            row = queue.pop(0)
            stem = os.path.splitext(os.path.basename(str(row["audio"])))[0]
            if stem not in row["filename"]:
                state["refusals"].append(
                    {"prompt": str(path), "filename": row["filename"],
                     "audio_stem": stem, "reason": "audio stem not in filename"})
                raise RuntimeError(
                    f"GT audio stem {stem} not in filename {row['filename']}")
            gt = encode_gt(row["audio"])
            gt_len_full = int(gt.shape[0])
            trim_len_val = None
            trim_requested = None
            sil_len = 0
            it = items.get(row["filename"])
            if trim_frac is not None:
                if it is not None and it.get("end_min") is not None \
                        and it.get("end_max") is not None:
                    n_req = trim_length(trim_frac, it["end_min"], it["end_max"])
                    if n_req <= 0:
                        raise RuntimeError(
                            f"trim length {n_req} for {row['filename']}")
                    trim_requested = n_req
                    trim_len_val = clip_trim(n_req, gt_len_full)
                    gt = gt[:trim_len_val]
                    if silence_n > 0:
                        gt = torch.cat([gt, silence_latents(silence_n)], 0)
                        sil_len = silence_n
            elif trim_content_end:
                if it is not None and it.get("end_max") is not None:
                    n_req = int(round(float(it["end_max"]) * FPS))
                    if n_req <= 0:
                        raise RuntimeError(
                            f"trim length {n_req} for {row['filename']}")
                    trim_requested = n_req
                    trim_len_val = clip_trim(n_req, gt_len_full)
                    gt = gt[:trim_len_val]
            state["armed"] = {"filename": row["filename"], "gt": gt,
                              "logit_start": len(state["logits"])}
            state["step"] = 0
            state["arms"].append({"filename": row["filename"],
                                  "gt_len": (trim_len_val if trim_len_val is not None
                                             else gt_len_full),
                                  "gt_len_full": gt_len_full,
                                  "trim_len": trim_len_val,
                                  "trim_requested": trim_requested,
                                  "silence_len": sil_len,
                                  "trim_frac": trim_frac,
                                  "logit_start": len(state["logits"])})
            return out_v

        tts.voice_latents = vl_wrap
        state["tts"] = tts
        return tts

    serving.PhonemeBatchTTS.load = staticmethod(load_tf)
    import runpy
    ev_rest = []
    skip = False
    for a in rest:
        if skip:
            skip = False
            continue
        if a in ("--tf-out", "--items", "--trim-content-end",
                 "--trim-frac", "--silence-continue"):
            skip = True
            continue
        ev_rest.append(a)
    sys.argv = [evaluator] + ev_rest
    rc, crash = 0, None
    try:
        runpy.run_path(evaluator, run_name="__main__")
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except BaseException as e:
        rc, crash = 1, e
    ev_out = _arg(rest, "--out")
    receipt = {"schema": "upb-tf-eos/1", "evaluator_rc": rc,
               "crash": repr(crash) if crash else None,
               "voice_calls": state["voice_calls"],
               "trim_frac": trim_frac, "silence_continue": silence_n,
               "tf_eos_sha256": sha256_file(os.path.realpath(__file__)),
               "refusals": state["refusals"], "n_logits": len(state["logits"])}
    ok = (rc == 0 and crash is None and not state["refusals"]
          and os.path.exists(os.path.join(ev_out, "eos_traces.jsonl"))
          and os.path.exists(os.path.join(ev_out, "results.json")))
    if ok:
        traces = [json.loads(l) for l in open(os.path.join(ev_out, "eos_traces.jsonl"))]
        arms = state["arms"]
        if len(arms) != len(traces):
            receipt["error"] = f"arms {len(arms)} != traces {len(traces)}"
            ok = False
    if ok:
        receipt["n_trimmed"] = sum(1 for a in state["arms"]
                                    if a.get("trim_len") is not None)
        receipt["n_silenced"] = sum(1 for a in state["arms"]
                                     if a.get("silence_len", 0) > 0)
        receipt["n_trim_clipped"] = sum(
            1 for a in state["arms"]
            if a.get("trim_requested") is not None
            and a.get("trim_len") is not None
            and a["trim_requested"] > a["trim_len"])
        if trim_frac is not None and receipt["n_trimmed"] == 0:
            receipt["error"] = "trim-frac run trimmed no item (no judged items?)"
            ok = False
        if silence_n > 0 and receipt["n_silenced"] == 0:
            receipt["error"] = "silence-continue run fed silence to no item"
            ok = False
    if ok:
        import eos_replay as er
        if er.FPS != FPS:
            receipt["error"] = f"eos_replay FPS {er.FPS} != tf_eos FPS {FPS}"
            ok = False
        bounds = {}
        trows = []
        for i, (arm, tr) in enumerate(zip(state["arms"], traces)):
            if arm["filename"] != tr["filename"]:
                receipt["error"] = (f"armed/trace filename mismatch at item {i}: "
                                    f"{arm['filename']} != {tr['filename']}")
                ok = False
                break
            lo = arm["logit_start"]
            hi = (state["arms"][i + 1]["logit_start"] if i + 1 < len(state["arms"])
                  else len(state["logits"]))
            exact = state["logits"][lo:hi]
            ref = tr["eos"]
            if len(exact) != len(ref) or any(
                    round(a, 3) != b for a, b in zip(exact, ref)):
                receipt["error"] = (f"hook/trace mismatch at item {i} "
                                    f"{arm['filename']}")
                ok = False
                break
            it = items.get(arm["filename"])
            frames, fired, _ = er.stop_frame(exact, -1.0, countdown=1)
            if it is None or it.get("end_min") is None or it.get("end_max") is None:
                cls = "unjudged"
            else:
                cls = er.classify(frames, fired, it["end_min"], it["end_max"])
            ep = silence_endpoint(exact, arm.get("trim_len"),
                                  arm.get("silence_len", 0))
            trows.append({"filename": arm["filename"], "cls": cls,
                          "stop_frame": int(frames) if fired else None,
                          "fired": bool(fired), "gt_len": arm["gt_len"],
                          "gt_len_full": arm.get("gt_len_full"),
                          "trim_len": arm.get("trim_len"),
                          "trim_requested": arm.get("trim_requested"),
                          "silence_len": arm.get("silence_len", 0),
                          "trim_frac": arm.get("trim_frac"),
                          "window_fired": ep["window_fired"],
                          "window_censored": ep["window_censored"],
                          "logit_silence_k3": ep["logit_silence_k3"],
                          "logit_silence_k6": ep["logit_silence_k6"],
                          "logit_silence_k12": ep["logit_silence_k12"],
                          "logits_exact": [float(v) for v in exact],
                          "n_frames_run": len(exact),
                          "tend_frames": (0.5 * (it["end_min"] + it["end_max"]) * er.FPS
                                          if it and it.get("end_min") is not None
                                          and it.get("end_max") is not None else None)})
        if ok:
            from collections import Counter
            receipt["cls_counts"] = dict(Counter(r["cls"] for r in trows))
            receipt["n_items"] = len(trows)
            with open(os.path.join(out, "tf_traces.jsonl"), "w") as f:
                for r in trows:
                    f.write(json.dumps(r) + "\n")
            bounds = {r["filename"]: r for r in trows if r["tend_frames"] is not None}
            receipt["cap_stratum"] = sum(1 for r in trows if r["n_frames_run"] >= 375)
    receipt["status"] = "COMPLETE" if ok and "error" not in receipt else "FAILED"
    with open(os.path.join(out, "TF_RECEIPT.json"), "w") as f:
        json.dump(receipt, f, indent=1)
    print(json.dumps({"status": receipt["status"], "evaluator_rc": rc,
                      "cls_counts": receipt.get("cls_counts"),
                      "error": receipt.get("error")}))
    return 0 if receipt["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))


===== END OF INPUT. Files inlined above, in order: reviews/20261222_tfsmoke/TF_V3_ANALYSIS.md; reviews/20261222_tfsmoke/EOS_LOSS_AUDIT.md; reviews/20261222_a3impl/A3_READOUT_RECEIPT.md; reviews/20261221_gate0a/GATE0B_RECEIPT.md; reviews/20261222_neon_h1/excerpt_60.md; reviews/20261222_neon_h1/excerpt_62.md; reviews/20261222_neon_h1/excerpt_64.md; reviews/20261222_neon_h1/excerpt_64c.md; experiments/r9/next/tf_eos.py =====
First line of your answer: state whether you can see this END OF INPUT marker and the file count (9).