# §59 factored discrimination readout (B1/B2, seed S23) — 2026-12-20

Diagnostic-only per §59 preregistration (`docs/SUPERVISED_TRACK.md` §59;
Neon #14 reconciled in `RECONCILIATION.md`). Promotion stays HALTED.
Gate forms: §59 declarations (Q3 winsor Type-7 pinned; PV valid-only
seed-matched unit contract; AR criterion in code; q form recall ≥0.40
OR Δrecall ≥+0.30 (cluster CI-lo ≥+0.20) AND FA point ≤0.15 AND cluster
CI-up ≤0.25 AND AUC ≥0.75; ʕ retained Δ≥−0.03 AND CI-lo ≥−0.08 + floors).
Readout code `corrected_readout.py` v2 sha `c4cb7d42…` (PROVISIONAL).
Arms: B1 = 1000-step enriched standard replay (dgx); B2 = 500-step
enriched + PT replay boost ×3 (PT 196→588/3413 rows, sha `f22ba645…`;
dgx2). Both from TRIM25P-S23, donor slice sha `0ed4037e…`.

## B2 (complete)

Retention dual vs parent (`b2_corrected2.json`): DE PASS (−0.0056/+0.0016
CI-up pooled; winsor-Q3 −0.0037), ES PASS (pooled −0.0017 CI-up +0.0051),
PV valid-only PASS vs parent+anchor, **PT FAIL both legs** (pooled
+0.0214 [+0.0077,+0.0370]; winsor-Q3 +0.0133 [+0.0029,+0.0281]) —
statistically indistinguishable from A2 (+0.0226): PT boost ×3 did not
rescue PT. PT decomposition (recognizer tokens): Δ vs parent
ins +60 / del +31 / **sub +177** (substitution-dominated, as A2;
0 truncated hyps). AR PER 0.2732 pooled / 0.2849 mean-utt PASS, paired
Δ −0.0465 CI<0. Caps (valid-only, staged files): **1/180 PASS** (0/0/1).

Probe (generated AR500, frozen thr=0): q|k recall **0.296** (16/54),
FA point 0.109, AUC 0.699, Δrecall +0.241 speaker-cluster CI
[+0.085,+0.407] (`b2_probe_delta_cluster.json`; parity asserted).
ʕ|ħ recall 0.892 (58/65), FA 0.000, AUC 0.980, Δ vs parent 0.000
cluster CI [−0.113,+0.086] — retained-form CI-lo leg FAILs (< −0.08);
floor legs pass. Diagnostic pairs: ħ|h Δ +0.107 [−0.107,+0.318];
sˤ|s Δ −0.182 (n=11).

**B2 verdict: DIAGNOSTIC_FAIL — PT boost ineffective (PT dual FAIL);
q form FAIL (recall/AUC/Δ point); ʕ retained-form FAIL on CI-lo;
caps PASS; AR PASS.** Per §59 branching: B2 PT failure → no B3a.

## B1 (complete)

Retention dual vs parent (`b1_corrected2.json`): DE PASS, ES PASS, PV
valid-only PASS vs parent+anchor; **PT FAIL both legs marginally**
(pooled +0.0096 [−0.0024,+0.0218]; winsor-Q3 +0.0080 [−0.0046,+0.0212] —
same pooled point as A1 natural-1000). PT decomposition Δ vs parent
ins +47 / del +52 / sub +21 (deletion-heavier than B2; 0 truncated).
AR PER 0.2681 pooled PASS, paired Δ −0.0515 CI<0. Caps **FAIL 6/180**
(2/2/2 spread; pooled >5). Checkpoint sha `0095966e…`.

Probe: q|k recall **0.185** (10/54), FA 0.109, AUC 0.636, Δrecall
+0.130 speaker-cluster CI [0.000,+0.278] (touches 0). ʕ|ħ recall 0.862
(56/65), FA 0.000, AUC 0.984, Δ −0.031 [−0.189,+0.078] — retained-form
FAIL (Δ point −0.031 < −0.03 by 0.001; CI-lo leg fails; floors pass).

**B1 verdict: DIAGNOSTIC_FAIL on every §59 form that matters — PT dual
FAIL (marginal both legs), caps FAIL, q STALL (recall <0.33 AND
AUC ≤0.72 per Neon Q1 licensing), ʕ retained-form FAIL.**

Factorial reading (MEASURED, single seed): q recall by cell —
500nat 0.074 / 500enr 0.241 / 1000nat 0.241 / 1000enr 0.185. No monotone
dose or enrichment effect survives the fourth cell; all enriched/1000
cells sit in one another's cluster-CI noise (half-width ≈0.11). PT
fails in every cell except step-4-natural-500 (marginal PASS there),
worst under enrichment at 500 steps; PT boost ×3 (B2) does not move it.

**§59 branch taken:** B1 stall → B3b (2000-step natural) licensed per
preregistration; B2 PT failure → no B3a, enrichment sweeps halted.
B3b queued on dgx2 behind Stage-1 (see Stage-1 section); its readout
decides the Neon Q5 close-vs-continue fork for the next window.

## B3 (2000-step natural, complete) — q-stall branch cell

Retention dual vs parent (`b3_corrected2.json`): DE PASS, ES PASS, PV
valid-only PASS vs parent+anchor, **PT PASS both legs with improvement**
(pooled −0.0094 [−0.0184,0.0]; winsor-Q3 −0.0103 [−0.0193,+0.0010]).
PT decomposition Δ vs parent ins −25 / del −22 / sub −71 (all improved;
0 truncated). AR PER pooled 0.2588 / mean-utt 0.2674 (best of all arms),
paired Δ −0.0608 CI<0 PASS. Caps standard panel **PASS 4/180** (0/1/3).

Probe: q|k recall **0.370** (20/54), FA **0.000** (0/55), AUC **0.873**,
Δrecall +0.315 speaker-cluster CI [+0.154,+0.490]. §59 q form: Δ point
≥+0.30 ✓ and AUC ✓ and FA point ✓, but recall 0.370 <0.40 and CI-lo
0.154 <+0.20 → **form FAIL on those two legs only** (nearest miss of any
arm). ʕ|ħ recall **0.938** (61/65), FA 0.000, AUC 0.998, Δ +0.046
[−0.055,+0.129] → §59 retained form **PASS** (all legs; literal ≥0.90
also met). Diagnostic pairs: ħ|h 0.964/0.103 AUC 0.979; sˤ|s 0.364/0.000
AUC 0.846 (n=11, diagnostic tier only).

**B3 verdict: DIAGNOSTIC — retention+caps+AR+ʕ PASS; q near-miss.**
Factorial completed: q recall {500nat .074, 500enr .241(B2 .296),
1000nat .241, 1000enr .185, 2000nat .370}. Reading (MEASURED cells,
HYPOTHESIS mechanism): dose at natural mix is monotone-ish (500→1000→
2000: .074→.241→.370); enrichment is not beneficial at matched steps
(500enr .241≈1000nat; 1000enr .185 worst) and damages PT at 500 steps
without rescue by replay boost. Single train seed throughout — the
2000-step point is one draw.

**§59 fork outcome:** §60 promotion-candidate DESIGN is **not licensed**
(Neon Q5 conditions require the full q form + caps/EOS controlled on
the candidate recipe; B3b q misses two legs, B3b 8-seed caps and EOS
diagnose unmeasured, one train seed). Cumulative AR promotion remains
halted. Justified next block (next window): B3-recipe replication on a
second train seed + dose extension decision (3000-step natural), with
B3b EOS diagnose + 8-seed caps measured before any recipe claim.

## Stage-1 caps/EOS (inference-only)

**Entry defect (recorded, artifacts preserved):** PV extra-seed GEN
entries cloned from PV47 kept the expect stage glob `*__s47.wav`, so all
10 seed generations (5 per worker) verified INCONCLUSIVE despite
COMPLETE generations (188 wavs each); score entries BLOCKED on the
dependency. Scores were completed manually with the same validated
`preserve_score.sh` wrapper (precedent R0P7; dgx for A2 seeds native and
A1 seeds relayed hash-checked from dgx2 gen dirs; no generation
repeated). Queue files never edited.

**Caps at 8 gen-seeds (valid-only; distinct-seed pooled /480):**
A1 **26/480 = 5.42%** (per-seed 11:1, 29:2, 47:3, 53:1, 59:6, 61:8,
67:4, 71:1); A2 **18/480 = 3.75%** (0,0,2,0,5,8,3,0). Script pooled80
(s11 rows replicated across PV47S panels, /840): A1 32/840 = 3.81%,
A2 18/840 = 2.14%. Fresh-seed spikes at 59/61 in both arms.
**Neon Q3 rule triggered:** A2's 8-seed rate ≥2.0% under either count —
the §58 2/180 PASS was sampling variance on a shared unresolved
pathology; no recipe-level caps claim is licensed (any such claim
would need ≥2 train seeds, §60 precondition).

**EOS diagnose (continuous, per checkpoint; receipts archived):**
parent EOS_PATHOLOGY — PV11 good 39.3%, **late 50.0%**, never 3.6%
(judged 56); PT11 good 65.2%, early 17.4%, late 17.4% (judged 23).
A2 EOS_PATHOLOGY — PV11 good 48.0%, **late 46.0%** (judged 50);
PT11 good 70.0%, early 10.0%, late 15.0% (judged 20, labelled 0.29).
A2 does not reduce PV late-stop vs parent (−4pp, inside judged-n noise)
and stays ≥35% → **Neon Q3 decision rule fires on both legs** (caps
rate ≥2.0% AND late-stop ≥35%): A2's §58 caps PASS was sampling
variance on a shared, parent-carried EOS pathology. Caps route to the
dedicated EOS mechanism track; no recipe-level caps claim licensed.
A1 EOS_PATHOLOGY likewise — PV11 good 44.1%, late 44.1% (judged 59);
PT11 good 60.0%, early 28.0% (judged 25). PV late-stop across
parent/A1/A2: 50.0% / 44.1% / 46.0% — no arm moves the continuous
mechanism; the pathology is inherited, not recipe-induced.

## NOT verified

- Single train seed (s23) throughout; n=54 q-marked tokens.
- B2 FA cluster CI-up not computed (point 0.109; q form fails on
  recall/AUC/Δ regardless). B3 FA cluster CI-up likewise not computed
  (point 0.000/55 — bound by inspection ≪0.25; q form fails on the
  recall/CI-lo legs regardless). B3b EOS diagnose + 8-seed caps not
  measured (Stage-1 ran on parent/A1/A2).
- Corrected readout code PROVISIONAL (own review owed).
- No listening; PER/probe numbers only.
- REVIEW_V2 (independent, 2026-12-20): no HIGH residual; F1/F2/F3/F6
  verified closed synthetically. V2-A (MEDIUM, ANCHOR_PT leg absent from
  code) closed by evidence: native anchor dgx2
  `SEQSTEP3TRIM25P-S23PT-EMA/.../recognition.json` sha `ff07aa27…` equals
  staged `parent_pt.json` sha `ff07aa27…` (source_hashes_dgx2.txt), so the
  §59 conjunctive anchor leg is the identical contrast; B3 PT PASS stands
  as conjunctive. Code-level assert owed in v3 before reuse. Caps/EOS
  numbers remain outside v2 scope (UNVERIFIED by that review).
