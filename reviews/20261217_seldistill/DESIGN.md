# Follow-up consolidation screens after SEQDIST — design (2026-12-17)

CPU-only design document. No trainer code was written, no GPU job was queued,
no worker was touched. Status: **PROVISIONAL design** — every arm below still
needs its pre-registration in `docs/SUPERVISED_TRACK.md`, symmetric deployment
where code changes, and (for code-changing arms) independent review before any
result is authoritative. The draft Neon High prompt for the selective-distill
decision is in `PROMPT_DRAFT.md` in this directory (not invoked).

Evidence classes used throughout: **MEASURED** (in a cited readout/receipt),
**HYPOTHESIS** (mechanistic prediction, untested), **NOT-VERIFIED** (listed in
§5; nothing in those items may be quoted as fact).

## 0. Basis, and two corrections to the tasking premises

Basis read: `reviews/20261217_seqdist/REPORT.md` (s11 readout),
`docs/SUPERVISED_TRACK.md` §§37, 40, 41, 45, `reviews/20261217_phaseA2/REPORT.md`,
`reviews/20261217_arch_recovery/REPORT.md`, `upbn/objective3.py`
(`anchor_vel_term`, `native_loss3`), `upbn/acquire3.py` (CLI flags, anchor
wiring), `reviews/20261217_r8impl/REPORT.md`, `reviews/20261217_neon7/NEON_RAW7_20261217.txt`,
`reviews/20261217_neon5/NEON_RAW5_20261217.txt`.

Correction 1 — where the ARCH-03 Rule-2 conditions are. The tasking pointed at
`reviews/20261217_neon8/`. That directory contains the r8 *implementation*
reviews (#8, #8B: `NEON_RAW8_20261217.txt`, `NEON_RAW8B_20261217.txt`); a search
of it for `ARCH-03`, `precondition`, `null-space`, `Rule 2` returns **no hits**
(verified by grep for this design). The Rule-2 conditions are in Neon #7 Q2
(`reviews/20261217_neon7/NEON_RAW7_20261217.txt:112-119`), with the earlier
formulation in Neon #5 Q1/Q2/Q4 (`NEON_RAW5_20261217.txt:42-61,85,158-164`).
§3 below quotes #7 as primary and #5 as supporting. Neon #8/#8B remain relevant
to variant (a) feasibility (§2a).

Correction 2 — timing provenance. "SEQDIST train 563 s" is **not in**
`reviews/20261217_seqdist/REPORT.md` (which publishes no wall times); it is
taken here as coordinator-supplied observed timing (tasking), class
NOT-VERIFIED in-repo. The queued entry files give stage *estimates* instead:
`reviews/20261215_research/SEQDIST_ENTRIES_20261217.json` (identical estimates
in `SEQDIST2_…` and `SEQDIST23_…`): TRAIN 1.3 h, DE gen 0.3 h, ES gen 0.3 h,
PV gen 0.15 h, SCORE entries estimated 0 — total **2.05 GPU-h envelope per
screen**. All GPU-h figures below use that envelope as the planning upper
bound and note the measured-train lower bound (563 s = 0.156 h) where it
matters. Scoring (ASR recognition) wall time is estimated 0 in the entry
files and is **not measured** in any document read — treat 2.05 h as an
envelope with unknown scoring slack, not as a measurement.

Canonical base recipe for every variant (change only the named flag(s); copy
the exact SEQDIST entry command at queue time): parent `DEACQ-S11@500` EMA,
donor ES R1, `--donor-share 0.25`, replay `seqrep_replay/replay_mixed.jsonl`
(2099 rows: 70% PV pool + 30% DE capability pool, §37), 500 steps, seed 11,
`--scope joint --twin-weight 0 --parent-weights ema --anchor-eos-weight 0.01
--anchor-z-weight 0`, velocity term `--anchor-vel-weight λ --anchor-vel-null-prob 0`
unless stated. Anchor rows are **all replay rows drawn into the batch, marked
by position** (`acquire3.py:785-789,834-838`); there is no per-row anchor flag
in the manifests today. That single fact drives the feasibility split in §2.

Established starting point (MEASURED, SEQDIST readout §§1-6, s11):

| quantity | λ_vel=0 (SEQANCH, eos-only matched control) | λ_vel=1.0 (SEQDIST) |
|---|---|---|
| DE ΔPER vs parent (paired mean-utt) | +0.0360 | **+0.0144 [+0.0051, +0.0237]** — §37 FAIL on CI-upper (>+0.020) |
| DE Δ vs λ=0 arm | — | −0.0217 [−0.0329, −0.0114] vs SEQANCH |
| ç recall / x FA | 0.965-class (SEQ ctrl) | **0.9558 / 0.0429 PASS** (1 token and 1 FA token of margin) |
| ES PER pooled / mean-utt | — | 0.0883 / 0.0910 **PASS** (≤0.095) |
| PV macro Δ vs parent | — | +0.0145, CI-upper +0.0287 **FAIL** |
| PV caps (valid-only, historical def.) | 10 (SEQANCH) | **4 FAIL** (bound ≤3) |
| `anchor_vel_weighted_ratio` median ≥step50 | — | **0.0090** (~0.9% of flow loss; max 0.0138) |
| `anchor_vel_rel` median | — | 0.00181 ⇒ student/teacher velocity RMS deviation ≈4.3% |

Residual DE regression is diffuse: other-substitutions 78% of Δ, deletions
33%, ç/x-token subs 12% (readout §5). Prior falsifications binding on this
design: encoder freeze (SEQENC, §40) cut DE loss only +0.0372→+0.0324 despite
encoder gradient cosine −0.167 — encoder-only protection is bounded at ~13%;
EOS-only anchor (SEQANCH, §41) is insufficient (+0.0360). Velocity
distillation is the first term that moved DE retention materially (~60% cut),
at ~1 seed, one panel — seed replication is queued as SEQDIST-S23 (§45).

## 1. Dose-response logic for λ_vel, and pre-committed λ=2 decision rules

### 1.1 What the λ=1 point does and does not say

Weighted ratio 0.0090 at λ=1 is a **loss-magnitude** share, not a gradient
share (readout §4: no per-term gradient norms exist in telemetry). What *is*
exact: the anchor loss is linear in λ, so at fixed θ its gradient contribution
scales exactly with λ. What is not known: the gradient-norm ratio
‖λ∇L_vel‖/‖∇L_flow‖ at any step (HYPOTHESIS: order 0.01–0.1, because the
terms share units and the velocity deviation is ~4% RMS — unmeasured).

Naive linear extrapolation in DE ΔPER: effect of the first unit of λ is
−0.0216 (λ0→λ1, vs SEQANCH). Linear zero-crossing at λ≈1.67; λ=2 would predict
Δ≈−0.007. A negative DE Δ is mechanistically implausible as a *distillation*
effect — the teacher is the parent itself, so on replay support the student
can at best return to parent function; the LSD replay term (present in both
λ0 and λ1 arms) already had its chance to teach DE beyond parent and did not
(SEQREP Δ+0.0369). HYPOTHESIS: the dose-response therefore saturates to a
floor Δ∈[0.000, +0.008] before or at λ=2, the remaining regression living
off-support (unconditional CFG branch, free-running exposure, rows/contexts
absent from replay). λ=2 is well chosen: it sits just past the linear
zero-crossing, so it discriminates linear-vs-floor cleanly. λ=4 (naive
weighted ratio ≈0.036, still small as a loss share) is informative *only* if
λ=2 is still on the linear part — otherwise it buys a second confirmation of
a plateau at full screen cost.

Feedback complicates the loss-share reading (HYPOTHESIS, testable from
telemetry): as λ rises the student is held closer to the parent on replay
rows, so `anchor_vel` itself shrinks along the trajectory. Pre-committed
telemetry discriminator, computed identically to readout §4 (medians over
steps ≥50):

- `weighted_ratio(λ=2) / weighted_ratio(λ=1) ≈ 2.0` → no feedback yet; the
  dose genuinely doubled (linear regime in loss terms).
- ratio ≈ 1.0 → full feedback (raw `anchor_vel` halved; product constant).
  DE Δ may still improve via gradient direction, but loss-share reasoning
  no longer applies — treat outcome, not telemetry, as primary.
- ratio ≥ 4 → drift *larger* under λ=2 trajectory: stop and inspect before
  interpreting (possible instability/clipping interaction).

Power note (MEASURED basis): DE panel is 100 sentence-units; vs-parent CI
half-width ≈0.009. Paired λ2-vs-λ1 on the same items is tighter (readout
comparisons vs controls had half-widths ≈0.010). Pre-committed thresholds
below therefore use **0.008 point + paired CI** for "improves": smaller
point movements are INCONCLUSIVE at screen power and default to *no
escalation* (conservative on GPU spend; reversible later).

### 1.2 Regimes and branch rules (pre-committed before the λ=2 readout)

Primary paired quantity: DE ΔPER (mean-utt, STIT paired tool) vs parent, and
the direct paired λ2-vs-λ1 DE difference. ES guard: pooled PER (gate ≤0.095)
plus mean-utt Δ vs the λ1 arm on the same ES panel items (descriptive —
§31 ES cells rejected; readout §2 claims no calibrated ES paired contrast).
Ç|x cell as §37. PV is a promotion gate (§1.3) but only a *veto* on dose
escalation (§1.2, last row) — caps sit on the EOS pathway, which velocity
dose does not directly anchor (eos anchor is a separate λ=0.01 term;
SEQANCH showed eos-only does not move DE Δ).

| λ=2 branch (all vs λ=1 SEQDIST unless stated) | Definition (pre-committed) | Action |
|---|---|---|
| **IMPROVES, gates pass** | DE Δ point ≤ λ1 −0.008 **and** paired λ2−λ1 CI-upper <0; ES pooled ≤0.095 and mean-utt Δ ≤+0.005; ç PASS; **and all §37 gates pass** (DE CI-upper ≤+0.020, PV macro CI-upper ≤+0.020, caps ≤3) | **Stop escalation. λ=2 is the operating point.** Repoint s23 confirmation to λ=2 (coordinator decision; §45's queued s23 is λ=1); §37 promotion path. No λ=4. |
| **IMPROVES, gates fail** | DE/ES/ç as above, but ≥1 §37 gate still fails (expected candidates: PV caps/macro, DE CI-upper) | **Escalate to λ=4 screen** (single variable), *unless* the failing gate is PV-only and DE already ≤+0.005 with CI-upper ≤+0.020 — then λ=4 cannot plausibly fix caps (EOS pathway) and the screen should go to variant (a)/(d1) instead (see §4). |
| **STALLS (saturation/floor)** | |DE Δ(λ2)−Δ(λ1)| point <0.008, or paired CI includes 0 with point gain <0.008; ES fine | **No λ=4.** Operating λ = 1.0 (smallest dose within noise of best DE Δ — plasticity margin). Proceed to selective variants §2 at λ=1. Saturation is a NEGATIVE for "more of the same dose", scoped to λ∈[1,2] on this recipe/seed. |
| **ES-DEGRADES (plasticity/rigidity)** | ES pooled >0.095, **or** ES mean-utt Δ vs λ1 >+0.010 (margin erosion: λ1 already sits 0.004–0.007 from the gate), or median late `flow` telemetry lifted >+0.02 vs λ1 arm (interference signature; aggregated-row resolution only) | **No λ=4.** Operating λ = 1.0. Rigidity evidence triggers variant (e) consideration (§2e) and row-restriction logic (b); do not raise dose. |
| **NON-MONOTONE (DE worsens)** | DE Δ point ≥ λ1 +0.008 (paired CI-lower >0 preferred; point alone sufficient to stop) | **No λ=4.** Revert to λ=1. Inspect telemetry first (weighted-ratio discriminator, grad-norm/clip fields if present in raw telemetry — NOT-VERIFIED whether the readout extract retained them). |
| **PV veto on escalation** | In IMPROVES branches only: PV caps_valid(λ2) ≥ caps_valid(λ1)+3, or PV macro point worsens >+0.010 vs λ1 paired | Escalation to λ=4 blocked regardless of DE; PV failure is handled by the EOS line (§45 EOSPIPE on SEQDIST-S11), not by dose. Record as veto, not as DE/ES evidence. |

λ=4 itself, if fired, inherits the same table with λ4-vs-λ2 as the contrast
and a hard stop: no λ=8 screen is pre-committed by anything in this design;
a λ=4 improvement would open a new design question (operating point vs
selectivity), not an automatic escalation.

### 1.3 Gates reused for every screen (§37, unchanged)

Promotion gates (conjunctive; screen verdicts also report each clause):
DE Δ point ≤+0.015 **and** CI-upper ≤+0.020; ç recall ≥0.95 and x FA ≤0.05
(QUOTABLE provisional chain — readout §6 fragility caveat carries over:
λ1 passed recall by one token, FA at the largest passing count);
ES pooled ≤0.095 (mean-utt reported beside it); PV macro CI-upper ≤+0.020
(valid languages cs/en/it/sw/xh); PV caps valid-only ≤3 (historical
definition established in readout §3). Screen-continuation decisions use the
branch table in §1.2; promotion claims require all gates **and** s23
confirmation at the operating λ. No gate is weakened by anything here.

## 2. Selective-distillation variants, ranked by information / cost

Ranking criterion: new causal information per (GPU-h + code/review risk),
given λ0/λ1 measured and λ2/s23 already queued (§45). All variants share the
§1.3 gates; each adds its own falsifier against its matched control.
Cost unit: one s11 screen = train + DE/ES/PV gens + scoring ≈ **2.05 GPU-h
envelope** (entry estimates, §0), measured-train lower bound ≈0.9 GPU-h +
unmeasured scoring. Train-only multipliers are stated where a variant
changes training compute.

### 2a. Rank 1 — (a) Unconditional-branch (null) velocity distillation, `null_prob > 0`

- **Arm:** base recipe with `--anchor-vel-weight 1.0 --anchor-vel-null-prob 0.5`
  (operating λ substituted if §1.2 picks λ=2; never stack a first null screen
  on an undecided λ). Everything else identical to SEQDIST.
- **Hypothesis (HYPOTHESIS):** serving combines branches (upstream CFG;
  Neon #7 H3: `v_cfg = 2·v_cond − v_uncond` at cfg=2 — serving cfg for these
  panels is evaluator-side, NOT-VERIFIED from the readout documents), and
  the unconditional branch drifts freely during ES because SEQDIST anchors
  only the conditioned pass (objective3 LIMIT, `objective3.py:127-130`).
  Residual diffuse DE regression and PV failure are partly unconditional
  drift amplified at inference. The r8 null pass anchors exactly that branch
  (`objective3.py:228-266`, sliced student/teacher passes, `keep_text` forced
  off on drawn replay rows).
- **Dose arithmetic (MEASURED from code):** null contribution =
  `λ · (n_null/n_anchor) · anchor_vel_null`, expected weight `p·λ` at any
  replay-row count (Neon #8 fix, verified in code at `objective3.py:235-256`).
  At p=0.5, λ=1: expected null weight 0.5 beside conditioned 1.0. Per step
  n_anchor=6 replay rows (batch 8, donor share 0.25), n_null~Bin(6, 0.5) —
  step variance is real but averages over 500 steps. p=1.0 is the cleaner
  dose (full-weight null on every replay row) at roughly double the null
  compute; p=0.5 is the cheaper first screen and, paired with SEQDIST2
  (λ=2, p=0), discriminates "more conditioned dose" from "add the missing
  branch at moderate total dose".
- **Matched control:** SEQDIST λ=1, p=0 (existing). Falsifier (pre-committed):
  paired DE Δ vs SEQDIST improves by <0.008 point or CI includes 0 → branch
  hypothesis NEGATIVE at p=0.5/λ=1 (scoped). Supporting telemetry reading:
  if `anchor_vel_null_rel` median is ≫ conditioned `anchor_vel_rel` yet DE Δ
  does not improve, unconditional drift exists but is not causal for the
  residual — record that distinction explicitly.
- **Code change:** **none.** Flags exist (`acquire3.py:127-133`), locked
  options and pre-r8 back-compat in place, 34 tests incl. null grad
  attribution/isolation/fractional-p/sliced≡full (Neon #8B items 3–4
  ADDRESSED). **Owed before the screen:** a 6-step GPU smoke with
  `null_prob > 0` — Neon #8B's APPROVE-FOR-SMOKE was for the
  conditioned-only smoke (`null_prob=0.0`); `r8impl` §9 leaves the null
  smoke as a follow-on eyeball of telemetry. SEQDIST and SEQDIST2 both ran
  p=0, so the null GPU path (CUDA Generator draws, sliced assemble) is
  unit-verified only. Smoke cost: minutes; coordinator-queued, one entry.
- **Cost:** train ×~1.25–1.5 at p=0.5 (HYPOTHESIS — sliced pass on ~3 of 8
  rows, student+teacher; smoke must measure). Screen envelope ≈2.1 GPU-h.
- **Cheap pre-check (recommended, gates the screen):** forward-only
  unconditional velocity drift between DEACQ parent and SEQDIST/SEQ-control
  on held-out DE rows (text dropped, matched noise/`t`): if relative
  unconditional drift ≤ conditioned drift, deprioritize (a). Tooling: no
  existing flag measures keep_text=False drift (`grad_audit` drift path uses
  the normal assembled pass); a small standalone forward script or a
  `grad_audit` extension is owed — coordinator-owned, ~0.05–0.3 GPU-h
  class (NOT-VERIFIED exact cost).

### 2b. Rank 3 — (b) Distillation restricted to DE-capability replay rows

- **Arm:** base recipe, λ=1.0, but anchor rows = replay rows with
  `language == de` only (the manifest's DE capability pool: ç/x rows +
  speaker-stratified general DE — §37 construction), instead of all replay
  rows (which include the 70% PV pool). PV rows keep LSD replay training;
  they lose only the velocity anchor.
- **Hypothesis (HYPOTHESIS):** anchoring every replay row spends gradient
  budget and plasticity on PV rows whose retention is comparatively robust,
  diluting the per-row anchor pressure on DE function; concentrating the
  same λ on DE rows (loss is a mean over selected frames, so magnitude is
  preserved, variance rises as frames/step fall ~3–5×) cuts DE residual
  further at equal ES cost. Counter-hypothesis (also live): PV macro
  already fails at λ=1 (+0.0145, driven by xh +0.040 / sw +0.028) — removing
  the PV anchor may worsen PV, and the diffuse DE residual (78%
  other-subs) may live in general-DE contexts the capability pool
  under-covers (Neon #7 H1/H0 replay-support warning).
- **Matched control:** SEQDIST λ=1 broad-anchor (existing). Falsifiers:
  DE paired Δ vs SEQDIST improvement <0.008 → restriction does not help DE;
  PV macro worsening >+0.010 vs SEQDIST (paired) → breadth was load-bearing
  for PV. Either falsifier is a §37-relevant result, not a failed run.
- **Code change (small trainer revision, acquire3-only):** today
  `anchor_rows = arange(batch) >= n_donor` (position-based,
  `acquire3.py:789`). Exact change: add CLI `--anchor-rows-language`
  (default empty = current behaviour), store in locked options
  (`RESUME_LOCKED` + back-compat default for pre-existing checkpoints,
  following the r8 precedent), and in the training loop compute the anchor
  mask from the drawn rows' `language` fields intersected with the replay
  tail (`acquire3.py:834-838` site; rows are in hand before `collate`, so
  `objective3.py` is untouched). Refuse (fail closed) if the filter matches
  zero replay rows in the manifest. Telemetry: log anchored-row count per
  aggregated row. Tests owed: mask correctness vs drawn-row languages;
  bit-identical total/telemetry when filter empty (current path);
  zero-match refusal; mutation (ignore filter → test fails). Review:
  independent code+test review (Neon #8 pattern), worker torch tests,
  symmetric deployment with SHA-256 + env fingerprint, new queue stage
  registration if the guard requires it. Estimate: hours of code, one
  review cycle — materially cheaper than (c)/(e), not free.
- **Zero-code cousin (not a substitute):** reweighting the replay manifest
  itself toward DE changes LSD replay *and* anchoring together — confounded,
  and it spends PV replay share. It cannot support a claim about anchor
  restriction; listed only so it is not mistaken for this arm.
- **Cost:** screen envelope ≈2.05 GPU-h + code/review cycle. Train wall
  slightly *lower* (fewer anchored frames; teacher velocity pass still runs
  on masked selection only — actually `tz` backbone pass still runs on all
  replay rows; saving is only in `flow_net` masked frames. Treat as ≈1.0×).

### 2c. Rank 5 — (c) Layer-band-restricted "velocity" matching

- **Feasibility verdict first:** as stated, this variant is **not
  implementable via existing hooks**, because velocity matching is
  inherently full-path: `anchor_vel_term` compares `flow_net(z)` outputs
  where `z` is post-L23 (`objective3.py:88-93,287-316`), so its gradient
  flows through encoder + all 24 layers + `flow_net` by construction. There
  is no per-layer capture in `_backbone_z` (monolithic `fl.transformer(x)`
  call). "Restricting velocity matching to a band" therefore collapses into
  hidden-state matching at band boundaries — variant (d2) below. Any design
  claiming band-restricted *velocity* matching without new capture code is
  incoherent; the honest arm is (d2).
- **Evidence gate:** Neon #5 Q4 outcome 3 allows band restriction only if
  drift/conflict localizes (>70% of ‖Δh_DE‖ or ⟨g_DE, dESstep⟩ in a narrow
  sub-band). Current evidence (PhaseA2): at the SEQ point (not the branch
  point) backbone cosines are small-negative everywhere (bands ±0.008, worst
  subgroup bb_L01_attn −0.060; encoder −0.167 is the only strong conflict);
  the 4-row drift smoke shows broad L01-upward elevation and is explicitly
  plumbing-only. The deciding 64-row branch-point audit (PhaseA2 §6a) is
  **pending coordinator queue** — localization is INCONCLUSIVE today.
- **Cost if ungated:** largest of all variants (new capture hooks, new loss
  terms, full review/registration cycle — see 2d). Rank last; build only if
  the 64-row audit localizes drift *and* (a)/(d1) have failed.

### 2d. Rank 2 — (d) Hidden-state distillation alternatives

Two sub-forms with very different costs; do not conflate them.

**(d1) Final-conditioning `z` anchor added to velocity (zero code).**
Arm: SEQDIST + `--anchor-z-weight w_z > 0` (existing flag,
`acquire3.py:122-123`; term in `anchor_terms`, `objective3.py:271-284`:
relative MSE of student vs frozen-parent `z` on anchor rows).
Hypothesis: velocity matching controls `z` drift only indirectly (through
`flow_net` output); direct `z` matching closes any residual conditioning
drift that `flow_net` can compensate for on replay rows but that generalises
poorly free-running. Diagnostic value either way: if `z` is already pinned
by the velocity term, (d1) ≈ SEQDIST and the residual is downstream
(`flow_net`/CFG/exposure); if (d1) improves DE Δ ≥0.008 paired, upstream
drift was still live. Known blind spot (MEASURED from tests, Neon #7):
`anchor_z` gradient reaches enc+transformer+out_norm+z_proj but **not**
`flow_net` — so (d1) cannot substitute for velocity matching, only complement it.
Calibration (zero-GPU pre-step): `anchor_z` magnitude during SEQDIST is
logged by the trainer (`objective3.py:215`) but was not extracted into
`telemetry_rows.csv`; extract its late-training median from the worker
`train_telemetry.jsonl` and set `w_z` so `w_z·anchor_z ≈ 0.01–0.02 × flow`
(the λ=1 velocity weighted-ratio scale). Neon #7's prior range λ_z∈[2,10]
is consistent with relative-MSE scale ~0.01; the extracted median replaces
the guess. If extraction is impossible, a 6-step smoke cannot calibrate
(step-0 anchor_z ≡ 0 at the fork by construction) — then (d1) waits.
Falsifier: paired DE Δ vs SEQDIST improvement <0.008 at calibrated `w_z`.
Cost: one screen ≈2.05 GPU-h envelope, zero code, zero smoke beyond the
standard entry (flag path already exercised by §28-era arms at z_weight=0;
NON-blocking: `anchor_z` value path is pre-r8 code). Ranked below (a)
because the pathway is partially redundant with velocity matching, above
(b) because it is free of code cost.

**(d2) Intermediate hidden-state matching at layer boundary/band (new code).**
Arm form: relative-MSE matching of `h^(l)` student-vs-teacher for
`l ∈ {17}` or a band `{l1..l2}`, optionally composed with velocity.
Exact code change owed (trainer revision): `_backbone_z`
(`objective3.py:88-93`) must optionally return intermediate activations —
either by registering forward hooks on transformer layers during the
student/teacher passes or by looping layers (the latter risks breaking
pocket_tts `Transformer.forward` semantics — hooks are the safer surface;
**attribute path `fl.transformer.layers` is NOT-VERIFIED in this repo**
(pocket_tts is external/pinned on workers) and must be confirmed on the
worker copy before lock). Captured tensors must be sliced to valid audio
frames (prefix offset, as in `_backbone_z`) before the loss; student
captures retain the graph, teacher runs under `no_grad` with existing
RNG-snapshot discipline (`body_rng` restore) so dropout draws stay matched.
Tests owed: zero-at-identity per captured layer; gradient attribution
(layers ≤ captured boundary nonzero from the hidden term, layers above and
`flow_net` exactly zero — the discriminating test vs velocity matching);
RNG neutrality; bit-identical loss/telemetry with the new weight at 0;
mutation (detach captured activations → attribution test fails). Review +
registration: full cycle (independent implementation review on the diff,
worker tests, symmetric SHA deployment, smoke, stage registration) — the
most expensive code path in this design after ARCH-03. VRAM: capturing
full-sequence activations for student+teacher at several layers until
backward; budget in the smoke.
Gate: build only under the same conditions as (c) — 64-row branch-point
audit localizes drift, or (d1) shows upstream drift is live but final-`z`
matching is insufficient.

### 2e. Rank 4 — (e) Two-phase acquire-then-consolidate schedule

- **Form that matches the hypothesis:** Phase 1 acquires ES unconstrained
  (already exists for s11: SEQDEESR-S11, and SEQREP-S11). Phase 2 starts
  from the Phase-1 checkpoint (student has ES, DE already degraded) and
  consolidates toward the DE parent's function on replay rows while LSD on
  ES donor rows holds ES. This is Neon #7 Q5's "direct sequential +
  parent distillation, staggered" — distinct from multi-teacher
  consolidation (two simultaneous teachers), which needs a two-teacher
  objective and is out of scope/cost here.
- **Why it is not runnable today (MEASURED from code):** the trainer's
  frozen teacher **is** the init parent — same checkpoint, same weight
  selection (`acquire3.py:566-592`: teacher built from `ck`/`pck` ==
  `--parent`). Phase 2 as desired needs init=SEQDEESR (ES-trained) with
  teacher=DEACQ (DE function): a `--anchor-teacher-parent` separation.
  The degenerate runnable form (init=teacher=SEQDEESR, anchor replay rows
  to the already-degraded DE function) anchors DE rows to a teacher that
  has forgotten DE — the velocity term would fight LSD recovery on those
  rows. Do not run the degenerate form; it cannot support the hypothesis.
- **Exact code change (acquire3-only, moderate):** optional
  `--anchor-teacher-parent PATH` (+`--anchor-teacher-weights`); teacher
  encoder extended to the student's language list using the existing
  donor-admission precedent (`acquire3.py:573-574`: `add_language` zero-row
  for the donor language the teacher lacks — for DEACQ teacher that is the
  `es` row; anchor rows are replay-only so the zero `es` row is never read
  by the anchor loss, but the language-list asserts at `:577-580` must pass);
  atomic-vocab equality assert unchanged (both checkpoints 229 — PhaseA2 §3,
  MEASURED). New locked options; resume must lock teacher-parent identity.
  Tests: teacher≠init fork term equals the measured inter-checkpoint drift
  (nonzero — the identity test becomes a *value* test against a forward-only
  reference); frozen-teacher assert; bit-identical behaviour when teacher
  parent == parent (default). Review/registration: one independent review
  cycle + symmetric deploy + smoke (heavier than (b): provenance now spans
  two checkpoints).
- **Hypothesis / falsifier:** joint distillation during acquisition taxes
  ES plasticity (rigidity while learning); staggering lets ES reach its
  ceiling first, then consolidation recovers DE without re-learning ES.
  Falsifier: Phase-2 paired DE Δ improvement vs SEQDIST <0.008, or ES PER
  >0.095 after consolidation (Phase-2 ES forgetting), or §37 PV worsening
  vs SEQDIST. Trigger condition (pre-committed): run only if λ=2 hits the
  ES-DEGRADES branch (§1.2) or (a)+(d1) both fail — i.e. rigidity/schedule
  evidence exists. Absent that trigger, (e) spends a code cycle to test a
  schedule nobody has implicated yet.
- **Cost:** Phase 1 sunk (existing checkpoints); Phase 2 = one screen
  ≈2.05 GPU-h envelope + code/review cycle.

### 2f. Ranking summary

| rank | variant | code change | review/registration | screen cost (envelope) | decisive falsifier |
|---|---|---|---|---|---|
| 1 | (a) null-branch p=0.5 | none (6-step null smoke owed) | none new | ~2.1 GPU-h | paired DE gain vs λ1 <0.008 |
| 2 | (d1) +final-z anchor | none (calibration extraction owed) | none new | ~2.05 GPU-h | paired DE gain vs λ1 <0.008 |
| 3 | (b) DE-rows-only anchor | acquire3 flag+mask | 1 review cycle | ~2.05 GPU-h | DE gain <0.008 or PV macro +>0.010 vs control |
| 4 | (e) two-phase consolidate | acquire3 teacher separation | 1 review cycle (2-ckpt provenance) | ~2.05 GPU-h (phase-2 only) | DE gain <0.008 or ES >0.095 post-consolidation |
| 5 | (c)/(d2) band/intermediate hidden | objective3 capture hooks | full cycle + stage | ~2.05 GPU-h + VRAM risk | gated: 64-row audit localization first |

## 3. ARCH-03 soft preconditioning: what would justify it now

ARCH-03 recovered form (arch-recovery catalogue): null-space projection of
donor gradients against cached replay-activation covariance (Neon,
2026-12-11, `docs/IDEA_INVENTORY.md:208-209`), revived by Neon #5 only in
**soft** form: `g̃_ES^(l) = (I + λ·C_DE^(l))^{-1} g_ES^(l)` on L0–17 linear
projections, `C_DE^(l) = E[h_DE^(l) h_DE^(l)ᵀ]` at θ_DE@500, zero inference
cost. Hard null-space projection was rejected by Neon #5 itself (shared
low-frequency speech activations → capacity starvation). PCGrad (ARCH-02)
is the dead sibling: PhaseA2's SEQ-point cosines (bands ±0.008, worst
backbone subgroup −0.060) lean against it, but the branch-point trigger
test is still pending the 64-row audit (§2c).

**Rule-2 conditions (Neon #7 Q2, `NEON_RAW7:112-116`) — prototype
`(I + λC_DE)^{-1}` on L0–17 only if ALL hold:**

1. Causal module-swap localizes **≥70%** of DE PER degradation strictly
   inside L0–17 (flow_net + L18–23 + other_backbone combined <25%);
2. L0–17 activation covariance is strongly low-rank: `r_eff/d ≤ 0.20`
   (participation ratio `(tr C)²/(d·tr C²)`), top-20% singular vectors
   capture ≥80% variance;
3. `ΔW_ES` concentrates in the DE subspace: `ρ_l = ‖ΔW_ES,l U_DE,l^(k)‖²_F /
   ‖ΔW_ES,l‖²_F ≥ 2.0×(k/d_l)` **and** ≥0.40, at k capturing 80% of tr(C_DE);
4. Either `L_vel` fails **due to ES rigidity**, or the run explicitly tests
   replay-free sequential updates.

Plus Neon #7 Rule 0 (replay-support gate runs first: if in-pool replay
utterances degrade <0.008 while general DE degrades >0.030, broaden replay
before any mechanism choice) and Rule 1's default-to-distillation triggers.
Supporting older form (Neon #5 Q4 outcome 2): cosines in −0.05..+0.20
(raw + PV-projected) **with** `ρ_act > 0.70` (top-k subspace capturing 80%
of C_DE; overlap `Tr(U_DEᵀ C_ES U_DE)/Tr(C_ES)`) **and** drift peaking in
L0–17 → close PCGrad, go distillation → ARCH-03 on top-drift blocks. Note
`ρ_act` (#5, activation-overlap) and `ρ_l` (#7, ΔW-energy fraction) are
different metrics; a future audit must report both, not substitute one.

**Status against Rule 2 today: 0 of 4 conditions measured-met.**

| condition | status | evidence |
|---|---|---|
| (1) module-swap ≥70% in L0–17 | NOT MEASURED | No swap run exists. I2 graft locus (L0–17) is suggestive (arch-recovery §2) but is a different intervention (weight graft, FR/caps readout), not a DE-PER swap decomposition. |
| (2) C_DE low-rank | NOT MEASURED | No covariance spectrum computed. `grad_audit` v1 reports mean-only drift (PhaseA2 §7: ρ_act not implemented). |
| (3) ΔW_ES subspace concentration | NOT MEASURED in this form | Weight-delta cosine +0.055 (Neon #5 FILE6) is a direction cosine, not ρ_l. |
| (4) L_vel rigidity failure | NOT MET (contrary evidence) | At λ=1 ES **passed** with margin 0.0883≤0.095 (pooled). Rigidity would be evidenced by the λ=2 ES-DEGRADES branch (§1.2) — unread. |
| (#5 support) ρ_act>0.70, drift peaks L0–17 | NOT MEASURED / plumbing only | 4-row smoke drift broad from L01 up (PhaseA2 §4); 64-row branch-point run (a) pending. |

Owed measurements, in order: (i) PhaseA2 run (a) 64-row branch-point audit
(cosines at fork + real drift; coordinator-queued, Neon #5 estimated
~0.3 GPU-h class); (ii) extension of that audit (or a sibling forward pass)
to per-layer covariance spectra + ρ_act/ρ_l — tool work, CPU-cheap to
design, GPU-minutes to run; (iii) causal module-swap gens (enc / L0–17 /
L18–23+other / flow_net swaps into DEACQ, DE panel read) — each swap is a
gen+score screen fraction (~0.3 GPU-h envelope class per swap panel;
NOT-VERIFIED exact). Items (i)–(iii) are also exactly the measurements
that gate variants (c)/(d2). Until (1)–(3) are measured and (4) flips,
ARCH-03 stays **held behind distillation**, per both Neon #5 and #7.

**Trainer-revision cost, ARCH-03 vs §2 variants.** ARCH-03 needs: offline
per-layer covariance extraction at θ_DE (artefact + hash + provenance);
per-matrix regularised inverse/Cholesky (1024×1024-class objects across
L0–17 projections); an **optimizer-hook** gradient transform in the
training loop with an explicit, reviewed answer to the Adam-interaction
question (preconditioning gradients before Adam's second-moment scaling
is distorted by `v̂^{-1/2}` — Neon #7 Q2 point 3; preconditioning the final
step is a different algorithm and must be chosen deliberately); ordering
vs gradient clipping (clip at 1.0 today) and EMA semantics; λ stability
calibration (Neon #5: 10-step stability check); identity-at-λ=0,
subspace-attenuation, RNG and resume tests; independent review; stage
registration; symmetric deployment; smoke. Neon #5's ~2.0 GPU-h covers only
extraction+smoke+screen compute — the engineering/review term dominates
and is **strictly larger than every §2 variant** ((a)/(d1): zero code;
(b)/(e): one acquire3 flag each; (d2): objective hooks but no optimizer
surgery). Scientific discount on top: `C_DE` is frozen at θ0 while velocity
distillation recomputes the exact Gauss–Newton metric
`J_DEᵀJ_DE` at the current θ every step (Neon #7 Q2 point 1) — ARCH-03
pays more engineering for a staler, layer-local approximation. It is
justified only if Rule 2 fires *and* distillation's failure mode is
specifically the one preconditioning addresses (rigidity with a clean
low-rank DE subspace to hide ES updates in).

## 4. Recommended sequence (conditional on the already-queued §45 arms)

Nothing below queues anything; ordering is pre-committed logic for the
coordinator once SEQDIST2 (λ=2, dgx) and SEQDIST-S23 (λ=1, dgx2) read out.

1. **Read λ=2 through §1.2 first.** Its branch selects the operating λ and
   whether any selective screen runs at λ=1 or λ=2. Do not stack (a)/(d1)
   on an undecided λ.
2. **Zero-GPU pre-steps (CPU, worker telemetry extraction):** late-training
   `anchor_z` median (calibrates (d1)); grad-norm/clip fields if present in
   raw SEQDIST telemetry (informs rigidity reading). Rule-0 replay-support
   audit if constructible from existing artefacts.
3. **Tiny-GPU pre-checks (coordinator-queued single entries):** 6-step
   null>0 smoke (gates (a)); unconditional-drift forward measurement
   (gates (a) priority); PhaseA2 64-row branch-point audit (gates (c)/(d2)
   and ARCH-03 evidence (2)/(3) partially).
4. **First selective screen by branch:** IMPROVES+gates-pass → stop,
   confirm operating λ on s23, done. STALLS → (a), then (d1). ES-DEGRADES
   → (a) at λ=1 still admissible (branch coverage ≠ dose), (b)/(e) enter
   consideration per their triggers. NON-MONOTONE → (a) only after the
   telemetry inspection explains λ=2.
5. **Gate-kept builds:** (b) code change only after (a)/(d1) readouts or a
   Rule-0 support finding; (e) only on rigidity evidence; (c)/(d2) and
   ARCH-03 only on audit localization + Rule-2 measurements (§3).

## 5. NOT verified

- SEQDIST train wall time 563 s and any gen/score wall times: not in the
  readout documents (563 s is tasking-supplied; entry-file estimates are
  planning envelopes, scoring estimated 0). All GPU-h figures inherit this.
- Whether the null (`vel_null_prob>0`) GPU path has ever run on a worker:
  unit-tested and Neon #8B-reviewed; no null>0 smoke record found in-repo.
  Serving cfg value for the PV/DE panels (assumed cfg=2 from Neon #7/upstream
  context, not verified against the evaluator invocation used for SEQDIST).
- `anchor_z` magnitude during SEQDIST (logged by trainer; not extracted in
  the readout CSV read here) — (d1) calibration depends on extracting it.
- Per-term gradient norms at any λ (no instrumentation exists); the
  loss-share→gradient-share inference is HYPOTHESIS.
- pocket_tts transformer attribute structure for hooks (`fl.transformer.layers`)
  — external code, not in this repo; (c)/(d2) design assumes the standard
  layout and must confirm on the worker copy.
- Branch-point (θ_DE@500) gradient cosines, ρ_act, covariance spectra,
  module-swap decomposition: none measured. PhaseA2 numbers are at the SEQ
  point (valid there) plus a 4-row plumbing smoke.
- Whether raw SEQDIST `train_telemetry.jsonl` retains grad-norm/clip fields
  (readout extract did not include them); §1.2 telemetry inspection may find
  them absent.
- Exact cost (dev-days) of review/registration cycles; §2/§3 comparisons are
  ordinal (relative), grounded in diff surface area, not measured effort.
- s23 replication of any SEQDIST effect (queued §45, unread): every
  quantitative effect quoted here is single-seed s11.
