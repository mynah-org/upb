# Neon High reconciliation DRAFT — next-cycle design review (2026-12-26 night)

Run record: model `gemini-4-neon-high`, `--effort high --mode plan`, bundle
[BUNDLE.md](BUNDLE.md) 36,420 bytes, 4 files inlined (limit 150,000 OK),
first attempt (no `--dangerously-skip-permissions` retry needed), exit 0.
Raw answer: [NEON_RAW.txt](NEON_RAW.txt) (35,862 bytes). Marker confirmation:
PRESENT, first line states END OF INPUT visible + 4 files. Prompt persisted
as [PROMPT.md](PROMPT.md); builder [build_bundle.py](build_bundle.py)
(sanitises `/Users/<name>` and `/home/<name>` to `~`, IPs, owner name).
DRAFT only: classifications below are the runner's, awaiting coordinator
adoption; no finding/ledger change made by this run.

## Number verification vs bundled sources (headline)

Verified exactly in FILE 1 (NIGHT_NOTES.md): FS0->D1000 lab +0.427
[0.292,0.552] PASS all legs; vel +0.154 [-0.050,+0.359], n_clusters=3, FAIL
recall leg only, recorded INCONCLUSIVE-power; FS0->AR2 lab +0.448
[0.333,0.561], vel +0.051 [-0.139,0.225]; FS0->D500 lab +0.271 [0.143,0.400]
pt-route PASS; coverage 0.578 (225/389); PLAST S11 ES L3 0.0881 / L4 0.0889 /
floor 0.1088, DE retention PENDING; Tamil stop_voiceless JOINT_CALIBRATED
codec AUC-lo95 .965/.967/.972 (h8/h12/h16), approximant MARKING_LEVEL_MAX,
lateral FAIL both tiers; budget 222.552/380h.

## Per-finding reconciliation

### Q1 Velar panel
- CONFIRMED (derivation from FILE 1+2): C=3 bootstrap degeneracy —
  P(worst cluster x3)=(1/3)^3=0.037>0.025 pins CI-lo to worst cluster delta;
  midpoint (-0.050+0.359)/2=+0.1545 ≈ point +0.154 corroborates. Current vel
  data genuinely inconclusive between ~0 and gate-clearing +0.30..+0.36;
  point estimate is half the +0.30 delta gate. ASP-FA collapse 0.373->0.015
  is diagnostic only (FILE 2 semantics).
- CONFIRMED (derivation from FILE 2 Manski semantics): at cov=0.578, s=1,
  Manski lo excludes zero only if delta > (1-cov)/cov = 0.729; at delta=0.35
  needs cov>0.741. Coverage, not just clusters, bounds decisiveness.
- ALREADY-KNOWN (FILE 1): vel evaluable-n below 50 target; n_clusters=3
  power blocker B1; no frontier queued on vel basis; conjunctive lab+vel
  FAIL stands, historical FAIL not rewritten (FILE 2 gates verbatim).
- UNVERIFIED (Neon assumptions, not in bundle): sigma_w=0.55, rho=0.15-0.20
  inferred from the 3-cluster range — no per-cluster deltas in bundle.
  Consequently the power table (>=55-65 aligned clusters / >=110 aligned vel
  EJ tokens for SE<=0.0535 at m=2/cov=0.58) is arithmetic conditional on
  those inputs: NOT-verified until the proposed 0-GPU-h dump audit measures
  sigma_c/rho and explains 13 tokens/cluster (prompt-replication vs
  alignment attrition — Neon hypothesis, not a bundle fact).
- DESIGN ADVICE (coordinator decision, not evidence): keep conjunctive
  lab+vel on a fresh blind KABIG-disjoint KAVEL-V1 (~110-130 unique vel
  sentences + ~30-40 lab top-up, 1 prompt/sentence, 6-8 prompts, panel
  frozen by SHA before generation, text-only stratification); vel-only
  primary only as conditional addendum; companion CI-lo>=+0.20 confirmation
  beside the pt>=.40 route. Costs (~0.35-0.45 GPU-h FS0+D1000) are Neon
  linear extrapolations from ~21-22 min/389 rows: NOT-verified.
- REJECTED: nothing in Q1 contradicted bundle evidence. Note Neon's
  "0.07 GPU-h lab top-up" and "~9-11 min/arm" inherit the same unverified
  linear-scaling assumption.

### Q2 PLAST plasticity
- ALREADY-KNOWN (FILE 1): revision crossing r7 SEQDEESR vs r9 PLAST
  (encoder/schema_v3/train/objective3/acquire3 differ); arm-vs-arm
  unaffected; L3/L4 ES@500 essentially tied at S11 below the real floor.
- CONFIRMED (FILE 1+FILE 3): DE retention, L1, S23 readouts all PENDING, so
  no retention claim is currently possible; hitmax 0.00 vs 0.01 at n=100 is
  0 vs 1 utterance (Wilson CIs Neon cites are standard).
- DESIGN ADVICE: Gate-0 problem-existence (L4 material forgetting >=+0.020
  vs DEACQ parent, else L4 wins by parsimony); ES NI margin +0.015 and DE
  superiority point<=-0.015 with paired CI-hi<0, both seeds, within-seed
  pairing only (2 seeds = directional screen, never pooled); hitmax as hard
  veto (<=0.03; >=+0.03 over L4 fails), never ranking. Margins are Neon
  proposals sized to n=100 CI half-widths in FILE 1 (+/-0.0085..0.0095);
  paired-bootstrap half-width ~0.006-0.008 assumes utterance r~0.5-0.7:
  NOT-verified from bundle (FILE 3 emits marginal CIs only).
- UNVERIFIED / HYPOTHESIS: step-size confounder (L3 win replicable by plain
  L4 with lower LR / 250-step early stop, since ES already below floor at
  500). Discriminating check is 0 GPU-h (loss trajectories, layerwise drift)
  per Neon; no trajectories in bundle. Bridge-arm / reduced-LR control
  costs (0.8-1.5 GPU-h) are Neon precedent estimates: NOT-verified.
- NOT-verified numbers (prompt-supplied, absent from FILE 1-4; Neon concurred):
  SEQDEESR(r7) ES PER 0.0932; exact freeze masks (L1 encoder-only, L3 layers
  0,13-23, L4 joint). FILE 1 names arms only. Coordinator must receipt these
  before any L4-vs-SEQDEESR use; Neon's restrict-to-r9 recommendation makes
  the decision insensitive to 0.0932.

### Q3 Tamil screen
- CONFIRMED (FILE 1+FILE 4): approximant hull leg None (no hull negatives
  calibrated) + PROVISIONAL twin route = double marking cap; lateral FAIL
  REAL+codec; sentence-disjoint (no speaker_id) ceiling; PER floor .479
  INVALID_EVALUATOR; codec gates AUC-lo95>=.80/BA>=.75/FA_twin<=.15 at frozen
  REAL thresholds; Hindi in-hull retroflexes (FILE 4: 1758 unique ta glyph in
  Mixed23 — grep-verified in bundle) make FS0-pass a live confound requiring
  paired delta-vs-FS0, not absolute gates alone.
- CONFIRMED-as-owed (FILE 4 S2): RT FA_hull at frozen thresholds listed as
  owed; place-identity criterion (c), permutation null, unseen-word results
  not printed in FILE 1 — Neon's pre-readout 0-GPU-h receipt check stands;
  until verified, cap stop_voiceless at marking-level (Neon advice, adopted
  here as the fail-closed reading already implied by FILE 4 S1 joint criteria).
- DESIGN ADVICE: frozen h8 only; fixed-sequence save gatekeeper 500->250->100
  (100-only PASS = INCONCLUSIVE non-monotonic); exact claim sentences per
  save/FS0 outcome in NEON_RAW S(b)Q3 (coordinator to adopt/cut, not evidence);
  calibrated-cell FAIL defaults INCONCLUSIVE domain-gap-confounded, NEGATIVE
  only after 0-GPU-h triage (threshold-free gen AUC ~chance + coverage OK +
  no F3 separation). Lateral FAIL licenses no claim either way (measurer-blocked).
- UNVERIFIED (Neon flagged, confirmed absent from bundle): numeric RT
  FA_twin/FA_hull for JOINT_CALIBRATED cells; domain-shift control metric
  name/language (values 0.868/0.446/0.511/0.527 in FILE 1 only); measurer-leg
  PASS restated in FILE 1 only for parent->FS0 and FS0->D1000 — for AR2/D500
  arms NOT-verified-in-bundle (grep: only 2 measurer mentions in FILE 1).

## NOT-verified list (explicit, per runbook)
1. SEQDEESR(r7) ES PER 0.0932 (absent FILE 1-4).
2. PLAST freeze masks L1/L3(0,13-23)/L4 exact (prompt only).
3. Measurer legs PASS for AR2 and D500 arms (FILE 1 restates FS0/D1000 only).
4. Q1 power inputs sigma_w/rho and resulting cluster/token targets; all
   Neon GPU-h estimates (KAVEL-V1 0.35-0.45h, bridge 0.8-1.5h, panel
   expansion 0.2-0.4h, parent@0 0.15h) — extrapolations, not measurements.
5. Q2 paired-CI half-widths (assume utterance correlation 0.5-0.7).
6. Tamil RT FA_twin/FA_hull numerics, place-identity (c), permutation null,
   unseen-word validation; domain-shift metric identity/language.
7. Step-size confounder and 13-tokens/cluster replication hypothesis
   (both labelled hypotheses by Neon; 0-GPU-h checks proposed, not run here).

## Verdict summary (Neon's, not adopted by this run)
Q1: hold frontier; 0-GPU-h KABIG dump audit, then prospective KAVEL-V1 FS0+D1000
keeping conjunctive lab+vel. Q2: restrict claims to r9 arm-vs-arm +
parent-relative; L3 gated on ES NI + DE superiority both seeds, hitmax veto.
Q3: proceed with fail-closed ceilings, receipt checks before reading generated
audio, paired-vs-FS0 required, approximant capped, lateral inconclusive.
