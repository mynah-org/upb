# Preregistration draft — Georgian ejective-stop screen (2026-12-25)

Status: DRAFT for independent review (Neon High) + owner GO. Nothing queued.
Track: S (supervised acquisition screen, diagnostic). Promotion is out of
scope: this screen can license a promotion-candidate *design*, never promote.
Thresholds below are copied from measured precedents (§59/§62 forms, §31
retention forms); no threshold is weakened to fit an outcome.

Question: can plain supervised training on a contrast-dense Georgian slice
teach the shared backbone the glottalic (ejective) contrast on stops —
recall gained over parent, twin false-alarm controlled, retention/EOS costed
vs parent — and does the trait transfer to a held-out place?

Hypotheses:
- H1 (acquisition): ejective recall rises with dose; PASS form §5 at ≤1000 steps.
- H2 (retention neutrality): DE/ES/PT/AR/PV dual-bulk PASS vs parent (forms §4).
- H3 (transfer, second arm only on H1 PASS): held-out kʼ realised above parent
  with plain-k FA controlled (worst-neighbour: vs k AND vs tʃʼ template).
- Nulls: H1 null = AUC ≈0.5 flat (generation gap like ar@500); H3 null =
  kʼ realised as k (place template wins, cf. held-out q→k NEGATIVE).

## 1. Parent checkpoint — decision and traded alternatives

**Chosen parent: D3a@3000, seed 23** — `SEQSTEP5D3AAR-S23/train/checkpoint_003000.pt`,
sha256 `cdcf1bf1…` (index-verified 2026-12-24, MODEL_MATRIX #2), EMA weights,
recipe frozen at D3a-3000-natural. Coordinator must re-hash on target worker
before queueing (TODO, SELECTION §6.7).

| candidate | coverage | retention evidence | EOS | seeds | marginal cost | verdict |
|---|---|---|---|---|---|---|
| **D3a@3000 s23 (CHOSEN)** | broadest measured hull: G1+DE/ES/PT+AR(q PASS enlarged .446, ʕ retained) | PT −.0189 (worse leg known, bounded); DE/ES/PV PASS | PATHOLOGY measured baseline (PV late .42–.47, PT prem .24–.32, caps8 2.26% FAIL) — deltas decidable | s23 + s11 replica PASS (.521/.547) | step-5 cumulative test (informative fork) | parent: frozen recipe, tie-break winner §62 |
| D3b@3000-R1 s23 | = D3a + PT-expanded replay | PT −.0056 better; q .502 | same pathology class | s23 (+R1 replica) | same | REJECTED as parent: advantage is PT-replay-specific + non-blind listening preference (discounted, not evidence); context effect +.056 [−.004,+.120] INCONCLUSIVE, §62 tie-break prefers simpler D3a. Kept as sensitivity replica only if H1 PASSes — never parent-shopping after results |
| G1.1/A0b@2000 | G1+DE/ES/PT, no AR | best validated public; 2-of-3 seeds qualified | least-bad baseline (defects present, no clean-EOS claim) | 2/3 seeds | fork (skips AR) | REJECTED as primary parent: narrower hull wastes the cumulative question; release-manifest cross-check PENDING adds identity risk. Retained as fallback parent if D3a EOS delta breaches guardrail (§3) |

Listening preference ("R1/D3b sound particularly good", owner, non-blind)
is recorded as preference signal only (MODEL_MATRIX). It plays no role in
parent selection; blinded listening is a separate readout.

## 2. Training contract (plain Track-S recipe, no new loss)

Trainer: `acquire3` joint scope, `--twin-weight 0` (plain flow-matching +
stop loss; twin term falsified for plain twins, FINDINGS §28–30), parent-weights
EMA, stage VELDIST8-equivalent (λ_vel=1.0 velocity distillation + EOS anchor
0.01 as in D3 lineage — matched to parent recipe so delta is attributable).
Donor-share 0.25 (donor draws ≈1000 @1000 steps; slice ~500 rows ⇒ ~2 passes
at 1000, ~1 @500 — passes recorded per checkpoint).
LR: constant as parent recipe (`lr_min_ratio=1.0` measured for D3a; no schedule
change mid-screen). Saves at 100/250/500/1000 (step LIST asserted; S60 builder
defect regression). One training seed (23, matched to parent) for screen;
second seed (11) only on PASS (seed discipline §7).
Controls (mandatory, same parent/steps/seeds): (i) parent zero-shot on ka
panels; (ii) replay-only FS0-analog (`--donor-share 0`, 500 steps) — separates
continuation drift from donor learning (ES lesson: zero-shot already at floor).

## 3. Dose curve and stop rules

Checkpoints @100/250/500/1000 from the single run; contrast + PER read at each
(paired common samples vs parent on identical texts/prompts/gen-seeds).
- **STOP-advance:** if H1 PASS form met at 500 with AUC ≥.75 and FA controlled,
  1000 still generated (curve completeness) but no extension beyond 1000.
- **EXTEND (only exception to 1000 max):** AUC monotone rising 500→1000 AND
  recall < PASS point → one extension to 2000 steps (new run, LR schedule per
  parent recipe, seed 23) labelled dose-extension; q precedent (3000 to PASS)
  is the justification, capped at 2000 for this screen.
- **STOP-flat:** AUC Δ(250→500) and Δ(500→1000) both ≤.05 with recall <.20 →
  close dose line, report generation-gap negative for tested dose (cf. ar@500
  AUC .525); do not escalate steps to chase recall.
- **STOP-harm:** any retention dual-bulk FAIL (§4) or EOS guardrail breach (§5)
  at 500 → no extension, no second seed; failure interpretation §8.
- **STOP-FA:** ejective FA rises with AUC flat (recall bought by marking
  everything) → FAIL form (§5), close; enrichment/dose cannot rescue FA.

## 4. Replay / exposure contract + retention panel

Replay: trimmed (speech_bounds energy-end +0.15 s, both-side; SEQ46-03 lesson)
union pool DE+ES+PT+AR+PV, `--replay-languages` explicitly listing de,es,pt,ar
+ PV langs (SEQ46-01 regression: DE slice silently excluded when default used).
Pool: TRIM25P-style 25% proportional (≤~700 eff. rows) OR full trimmed union if
coordinator records draw-share dilution estimate — one choice, frozen before
training, receipted with manifest shas both workers. Donor AND replay trimmed
(§61.3 form); prompt = ≥5 s same-speaker prompt from another utterance
(prompt-policy asserted; self-prompt continuation rows excluded/counted).
Exposure audit (§6 SELECTION): EXPECTED draws per language/trait recorded via
`exposure_replay.py`; REALISED only from counter dump if available (else
UNKNOWN, stated). Per-trait donor exposures (ejective tokens seen) computed
CPU from slice manifest × draws — enrichment a priori REJECTED (ar factorial:
enrichment never beneficial, PT-damaging); natural token distribution only.

Retention panel (paired vs parent, dual-bulk Q3 form Type-7, vs parent AND
frozen anchors, conjunctive): DE500, ES500, PT500, AR500 (q|k + ʕ|ħ legs
included — AR retention is part of retention, not only acquisition history),
PV500 (valid-only unit contract, pooled ≤5/180 AND each ≤3/60 standard panel).
Macro CI-upper ≤ bound per §59/§62 forms (PV ≤+.020 analog; per-lang legs as
registered in §56–§62 readouts — coordinator copies exact numbers into final
prereg, no re-derivation mid-run). Loops (Q3 companion) = 0 required.
Anti-ratchet: Δ vs step-0 (G1.1/A0) anchors reported beside Δ vs parent.

## 5. Contrast gates (target recall AND twin FA, paired)

Primary cells (each own gate, Holm 97.5% simultaneous CIs across dose
comparisons as §62; speaker-cluster bootstrap):
- ka ejective tʼ\|t, kʼ\|k, pʼ\|p (marking probe + identity leg where built;
  if probe-only validated, claim ceiling = marking separation, labelled).
  PASS form (copied §59 q form): recall ≥.40 OR Δrecall ≥+.30 (CI-lo ≥+.20),
  AND FA point ≤.15 AND CI-up ≤.25 (FA=0 → speaker-level exact bound, §62),
  AND AUC ≥.75. Reported on full panel AND disjoint extension; promotion
  language may not rest on original items alone.
- PER leg (only if floor ≤.30): ka PER within .05 of floor at checkpoint AND
  paired Δ vs zero-shot CI<0 AND vs FS0-analog. Floor >.30 ⇒ PER leg INCONCLUSIVE
  (probe legs still decidable); floor >.40 ⇒ STOP (§9).
- Worst-neighbour control (PLAN §13.5, mandatory): ejective tokens scored
  against plain twin AND affricate templates (tʃʼ/tsʼ); success = worst margin.
  Affrication substitution (ejective heard as affricate) reported by decode.
- Coverage honesty: alignment coverage + Manski missing-token bounds beside
  every rate; tokens scorer cannot align counted, never dropped silently.
- §59 probe form is PROVISIONAL until codec tier upgrades the cell; codec-tier
  recall/FA reported beside real-tier (ka D3-style: codec REJECTED cells stay
  descriptive). ʕ retained-form analog for AR legs unchanged.

## 6. EOS battery hooks + transfer test

EOS (co-primary, vs parent on identical items/gen-seeds 11/29/47 standard +
8-seed caps before any promotion design): diagnose PV late-stop %, PT
premature-stop %, AR good % (eos_replay classify, threshold −1.0); caps
pooled/each-seed; trail>5 s late-stop rate (`speech_bounds` CPU); duration
ratio vs parent ∈ [0.85,1.15]. Guardrail: Δcaps vs parent >+2 (any seed) or
PV-late +10pp or PT-premature +10pp at 500 ⇒ STOP-harm (§3). PT/ES
completeness batteries LOCK_FAILED — no completeness claim; tails read via
EOS diagnose + duration ratio only, labelled. Clean-EOS gate (PV late <35%
AND caps8 ≤2.0%) required for promotion design, NOT for screen PASS — parent
already fails it; screen reports delta honestly.

Transfer (at least one, predeclared): **held-out place** — second arm (only if
H1 PASS) trains pʼ tʼ (+affricates) with kʼ rows excluded (same steps/replay/
seed), generates kʼ panel; PASS = kʼ recall Δ vs parent CI-lo >0 with k FA
controlled + worst-neighbour vs tʃʼ. Secondary (reported, not decisive alone):
Amharic kʼ zero-shot panel (snapwre test split, probe-scored; PER leg void
while am floor .483 — probe leg only, labelled). Unseen-host (ejective on
voiced stops bʼ — phonotactically absent in ka) is NOT claimed: no donor.

## 7. Seed discipline

Training seeds: screen seed 23 only (matched parent). Seed 11 replication
runs ONLY if H1 PASS + H2 PASS at same checkpoint (predeclared, no seed
shopping: both seeds reported for every checkpoint that has them; a 1-of-2
pass = PARTIAL, never winner-picked). Generation seeds {11,29,47} standard
panel + fresh {53,59,61,67,71} for caps8 — generation-seed spikes (fresh-seed
caps in §59: 59/61) are measured, not averaged away. EMA weights primary
(parent recipe); raw reported beside EMA at 1000 only (raw/EMA direction
reversals documented — no post-hoc weight choice).

## 8. GPU-hour estimate, falsification, failure interpretation

Estimate (measured loop rates: 500 steps ≈450–475 s; 100-row gen ≈180 s;
charged flat 1.3 h/train, 0.3 h/gen dominates guard accounting):
screen = 1 train (1000) + FS0-analog (500) + zero-shot gens + 4 checkpoint
gens/scores (ka + retention subset) ≈ **1.0 GPU-h realised / ≈3.5–4.5 h
charged**. Extension (+1000) ≈+1.8 charged. Transfer arm ≈+3.5 charged.
Second-seed replication ≈+4 charged. Envelope cap for this section:
**12 GPU-h charged** (STOP at cap; budget 217.4/380, guard COMPLETE read
before queueing). CPU-first items (floor, probe, IPA, receipts) = 0 GPU-h.

| outcome | interpretation (scoped, no goal change) |
|---|---|
| H1 PASS + H2 PASS, transfer PASS | ejective learned as trait; license promotion-candidate DESIGN (§60-style: 2 seeds + clean-EOS path + capability matrix) — screen itself promotes nothing |
| H1 PASS, transfer FAIL (kʼ→k) | trait learned on trained hosts only; place composition falsified for tested form (cf. q→k). Next: host-balanced/episodic design (Track C), not more steps |
| H1 FAIL flat AUC≈.5 (donor real recall high) | generation gap for fast laryngeal contrast at this dose/recipe (cf. ar@500); codec-ceiling check (burst measures on real round-trip) decides latent-space vs objective locus — do not escalate dose blindly |
| H1 FAIL via FA (AUC flat, FA↑) | marking without discrimination; twin damage — plain-recipe limit, enrichment rejected a priori |
| H2 FAIL (retention) with H1 PASS | acquisition–retention tradeoff at step-5 (cf. PT legs §58); route to replay/distillation mechanism work; no promotion design |
| EOS guardrail breach | STOP-harm; EOS mechanism track owns fix (H4/H8 lineage), donor recipe not blamed without TF evidence |
| PER PASS, contrast FAIL | access without separation (ES pattern) — labels learned, contrast not; claim stays PER-level, labelled |
| Floor >.30 (PER void) but probe PASS | probe-level acquisition only; PER claims INCONCLUSIVE; recogniser fix precedes any promotion |

Falsifiers (any one closes the claim): AUC CI includes .5 at 1000+extension;
Δrecall CI-lo ≤0 on full AND extension; FA CI-up >.25; worst-neighbour margin
≤0 (affricate template wins); FS0-analog matches donor (continuation effect,
no donor learning); ejective exposures ≈0 in audit (contract breach — run
void, not negative).

## 9. What would make us NOT run it (explicit)

DO NOT QUEUE if any holds (fail closed, record blocker in STATE.md):
1. ka PER floor >.40 on eval100 (INVALID) — or floor unmeasured.
2. No validated measurer: `representable()` FAIL + hidden-probe validation
   FAIL (AUC-lo <.75 / BA <.70 / permutation null / codec tier collapsed)
   on ka real speech. PER-only training without a contrast leg is not run.
3. No receipted IPA route (per-row frontend status absent) or slice receipt
   check FAIL / two-build unequal / licence unpinned (incl. CV22 terms).
4. Speaker disjointness unassertable (donor/eval overlap) or contrast panel
   <100 target tokens / <20 speakers identifiable (under-powered by design).
5. Parent sha mismatch, EMA `cpe.*` absent, STIT pin drift, disk <100 GB,
   budget guard ≠ COMPLETE, or exposure dry-run shows replay-language hole.
6. Independent review (Neon High, actual source + tests read) not PASS-WITH-
   FIXES-or-better, or owner GO absent. Adaptation: fallback (Kabyle slice)
   inherits gates 3–6 with its own measurer legs (spirant re-validation;
   geminate leg INCONCLUSIVE-labelled, never gating).

Fallback-parent trigger: if D3a EOS guardrail breaches at 500 in screen,
fallback parent A0b@2000 may be preregistered as a *separate* screen (new
review) — not swapped mid-run.
