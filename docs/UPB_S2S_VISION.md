# UPB → phonetic ASR → temporal control → composable S2S: staged vision

Status: **DESIGN/HYPOTHESIS, not programme approval.** Records where UPB should go *if*
gates pass, and what must be true before each stage. Authorises nothing.
Claims labelled **MEASURED / HYPOTHESIS / DESIGN**. Authority: `PLAN.md` §0 >
`docs/ECOSYSTEM.md` > track docs > this file. Budget/governance live in
`STATE.md` ("Budget rule") and `AGENTS.md` — linked by section, not restated.

## 1. North star and current position

**North star (DESIGN, binding):** ONE universal backbone with shared,
controllable, compositional phonetic representations from a *small* number of
phonetically representative languages; generalises to unseen languages/phones/
combinations/contexts with minimal data/compute, no per-language fine-tuning
(`PLAN.md` §0; `docs/objectives.md` 1–6). UPB-7/G1 and W2-HYBRID are
proof-of-concept anchors, not the destination; many-language models,
per-language adapters, inventory coverage are references/baselines only
(`PLAN.md` §0.1–3). Measures that count (held-out): G-lang, G-phone, G-feat,
G-ctx, G-ctl (single-feature causal control), G-cost; retention constrains all.

**Measured today (PROVISIONAL Gate-0/R0 readouts):**

- **MEASURED French (in-hull):** parent PER 0.351 (2/100 caps) → 0.104/0.105 at
  500 steps (paired Δ −0.247 [−0.262,−0.232]); 2k−500 ≈ +0.007, CI ∋ 0. Floor
  0.178: sub-floor PER ≠ "acquired" without duration covariates
  (`reviews/20261215_research/R0_PARENT_RETENTION_20261215.md`).
- **MEASURED 4k degradation:** 4k−500 = +0.056/+0.072 PER, both seeds, CIs >0;
  bulk sub/del rise + tail insertions +47–62%, caps rise — overexposure
  (`NEON_T1_DESIGN_20261215.md` §0/Q1a).
- **MEASURED Kabyle (out-of-hull):** q-recall parent 0.121 → K0L/K0Lb@2k 0.576,
  k-FA 0.000/0.024 (33q/41k, calibrated); @4k q 0.848/0.727 (`STATE.md` Gate-0).
  Slower, consolidates unlike French — cost depends on hull distance.
- **MEASURED retention is step-dependent:** FX3-500 Δ −0.0094 (intact);
  FX3-4k +0.0207 CI [+0.007,+0.034] breaches +0.015 bound; K0L-2k caps 20 vs 10
  (`STATE.md`). Per-language, never macro-hidden (`NEON_T1_DESIGN` Q2).
- **MEASURED EOS/CFG load-bearing:** FX3-500 cfg=1.0: PER 0.168, **54/100 caps**
  vs cfg=2.0: 0.104, 1 cap; cfg=1 penalty intrinsic (del ×2.58)
  (`R0_PARENT_RETENTION_20261215.md`). Parent RAW caps 6/100 vs EMA 2/100.
- **MEASURED backbone, not encoder, decides:** encoders near-additive (~4%
  residual), features separated at input; flat parent fails held-out emphatic
  transfer, hybrid succeeds on 2 parents; identical inputs → 2–4× acoustic
  spread across seeds; held-out host collapses >trained strength, trained
  hosts don't (`PLAN.md` §13.1/13.6/13.7/13.13/13.15). Mechanism OPEN (§13.9).
- **MEASURED/INCONCLUSIVE composition = easy case so far:** spreading modifier
  transfers graded/causal/voicing-specific (EXPLORATORY); fast-segment features
  (stop voicing/place) untested; `q` was extrapolation not composition
  (`PLAN.md` §13.0/13.6). Valid held-out cells in G1's 7 languages: 20, **all
  vowels, no consonant** (§13.12) — a design fact.
- **MEASURED generation faster than real** (10.2–10.9 vs 8.27 phones/active-s;
  level drifts up with exposure): sub-floor PER is not slow hyper-articulation;
  trails 1.09→0.58–0.82 s vs real 0.42 s (energy estimates, not calibrated VAD).

Track S (supervised evolution) and Track C (composition/causality) judged apart,
one ledger/budget (`AGENTS.md`); G1 immutable, no consolidated G2 (`PLAN.md` §1).

## 2. Staged vision

Later stages may be prototyped on paper/CPU while gates are open; none consumes
training budget or claims results until its entry gate passes (§6).

### A. UPB — compositional phonetic backbone (few languages)

Purpose: acquire/retain/compose/control features in one shared model
(`PLAN.md` §0; `docs/objectives.md`).
**Entry:** met (anchors, frozen panels). Promotion needs closure first: codec
round-trip validity, RAW+EMA, parent retention (`NEON_T1_DESIGN` §0/Q4).
**Exit (all MEASURED):** (1) held-out *core-lane* cell (each value seen
elsewhere) realised, base intact, twin FA ≤ gate — current form recall ≥0.70
(or ≥+0.40 over parent) AND FA ≤0.05, coverage ≥0.95 (`NEON_T1_DESIGN` Q2),
≥2 parents/seeds, calibrated + signal measures (§13.14 worst-neighbour rule);
(2) G-ctl: single-feature edit changes only target property, graded (§11.4);
(3) retention per language ≤ bound (+0.015 CI-upper form), RAW+EMA;
(4) zero-shot language passes four-verdict I/Q/S/P (`PLAN.md` §9.4; thresholds
owner-revisable, §12.5), valid recogniser, cross-speaker prompt;
(5) EOS caps ≤ gate (≤3% form); (6) steps-to-criterion falls/flat with host
coverage (§3) — the economic claim.
**Risks (HYPOTH):** codec/frame-rate ceiling on fast contrasts (signal measures
show no codec loss yet, weak for stops even raw, §13.10–11); prompt/language
leakage D4 (§13.2); host imbalance → unidentifiable feature (§13.7–9);
recogniser fragility mimicking model failure.

### B. Multilingual phonetic ASR — same features as recogniser front-end

Purpose (DESIGN): reuse encoder/feature schema speech→phonetic coordinates.
**Entry (must be MEASURED first):** G-ctl passes (features causal, not opaque
codes, §0); cross-voice access closed (today INCONCLUSIVE,
`docs/objectives.md`); host-collapse patched/bounded; per-cell STIT calibration
exists, recogniser-blind cells INCONCLUSIVE never passed (`NEON_T1_DESIGN` Q2;
STIT owns calibration, `docs/ECOSYSTEM.md`).
**Exit (DESIGN):** held-out-language accuracy within pre-registered gap of a
matched supervised recogniser, seen/unseen phone split, no per-language tuning.
Else B stays a UPB diagnostic instrument.
**Risks:** features generative-only; prompt-channel leakage; codec drops fast cues.
**Non-goals now:** no ASR programme/product; no floor generalisation claims.

### C. Temporal controller — learned duration/prosody/EOS layer

Purpose (DESIGN): replace implicit stop head (measured weakest point: caps,
cfg-dependence, seed-shared frames; `PLAN.md` §1/S5) with explicit monotonic
control. Candidate forms analysed in §8.2: progress conditioning (streaming-
safe, preferred), utterance/per-phone duration (breaks incremental text);
I7 gestural phases + monotonic progress (§13.3). A GRU is one candidate
implementation; the requirement is the control property, not the cell type.
**Entry (MEASURED):** mechanism discriminated cheaply first — cap forensics,
core-vs-tail split, decoupled guidance test cfg(flow)=2/cfg(EOS)=1
(`NEON_T1_DESIGN` Q3.5; `STATE.md` CFG track). No controller training before that.
**Exit (DESIGN):** 0 caps (2 seeds), no truncation, tail p95 in gate (§9.4-S),
pause/duration control acoustically measured (energy estimates alone insufficient,
prosody update `PLAN.md` header), streaming latency/incremental text preserved.
**Risks:** trained on untrimmed tails learns defect (§6.1 data contract);
tone/length unmeasured (§6.8). **Non-goal:** architecture frozen now; head-only
refit shipped without free-running confirmation (hypothesis only today).

### D. Composable multilingual S2S — phonetic interlingua

Purpose (DESIGN): speech X → shared phonetic interlingua (A+B+C) → speech Y,
one path, no per-language modules. Runtime/streaming = mynah-s2s only; UPB
contributes *published releases only* (`docs/ECOSYSTEM.md` interface table).
**Entry (all MEASURED):** A–C exits pass; release passes Reproducibility
Contract (`docs/reproducibility.md`) + owner-GO publication; export/card/
example/IPA contract exist. **Exit (DESIGN):** held-out pairs meet §9.4
verdicts per language; ASR-side vs generation-side errors attributable.
**Risks:** interlingua drops tone/length/prosody (schema today unmeasured,
§6.8); latency forces utterance duration (§8.2); cascaded errors hidden by one
recogniser (§6.6). **Non-goal now: no S2S implementation in UPB (§6).**

## 3. Anchor thesis: hosts before languages

**HYPOTHESIS:** value comes from feature-host diversity in one anchor, not
language count. (i) A feature on one host is confounded with it; criterion ≥3
hosts in ≥2 languages per value (`PLAN.md` §11.1/12.1a); Neon: ≥3 hosts/modifier
(1 memorisation, 2 dual prototypes, ≥3–4 compression pressure)
(`NEON_T1_DESIGN` Q3.2). (ii) Unseen feature *pairs* are the confounded cases;
host weights are wildly uneven (ðˤ 960 vs tˤ 220 tokens, §13.7). (iii) Symbol
set-cover is an instrument only — 5 greedy languages beat present 7 on symbols
but ignores acoustics/corpus (§9.2); selection validated on held-out families,
test pool fixed first (§12.1).

**First investment (DESIGN):** spanning-based selection (values×pairs×hosts×
languages, phonotactics, realisation spread, cost §12.1a–e); contrast-dense
micro-pools 15–45 min/language stratified by contrast×host×length×tail instead
of Zipfian dumps that overexpose (French 4k, §1; `NEON_T1_DESIGN` Q3.2); STIT
QC first (level/clip, bounds, EOS, prompt quality, overlap preflight —
`docs/ECOSYSTEM.md`; no new QC code while pinned STIT provides it).

**Marginal-cost curve (HYPOTHESIS + DESIGN measurement):** steps-to-criterion
per new trait should *fall* as host coverage grows (recombination vs de-novo
carving: French ≤500 in-hull vs Kabyle q 0.576@2k out-of-hull). Measure every
acquisition at **100/250/500/1k/2k/4k**, RAW+EMA, equal-steps *and*
equal-donor-exposure (`NEON_T1_DESIGN` Q2); report steps-to-joint-gate
(recall+FA+retention+EOS) vs host count for that trait. No fall → thesis
refuted at that coverage; don't add languages to chase the average (§0.5).

## 4. Continue vs new anchor — decision framework

Neither assumed correct. Default: continue+measure. A new anchor must earn cost.

| Trigger (MEASURED) | Reading | Next step |
|---|---|---|
| Retention ceiling at every titrated point (RAW+EMA, equal-exposure) | Recipe/interference limit | One matched replay/LR block (B1 form); fail → §3/anchor question |
| Host collapse localised by patching; encoder adequate (base recoverable) | Backbone locus found | Locus-targeted objective/interface (§11.2); protocol `NEON_T1_DESIGN` Q3.3–4 |
| Zero-shot/vowel cells compose; no valid consonant cell exists | Design can't test core composition | Balanced masked hold-out (ɡ/b/d) or selection creating cells (§13.12) |
| Dose-response graded→cliff (observed) vs snapping | Interface vs identifiability split (§13.14) | Group-normalised interface first (§13.15); I9-bal/I9 after/on it |
| Codec ceiling on a contrast | Instrument, not model | Retarget to round-trip rate (§10.2 rows 1–2) |
| EOS survives data+schedule fixes | Stop head architectural | Stage C entry via §8.2 reading |

**New English-foundation anchor must prove (DESIGN):** beats continued W2 on
*held-out* G-measures at same gates (§0.4), not panel numbers; spanning-validated
selection (§3); cost curve measured; inside authorised envelope (`STATE.md`
"Budget rule") with pre-registration+review. One anchor = "this interface, on
this anchor" only (§13.15). Frozen `upb-23`/Mixed23 = reference ceiling only;
return hybrids not authorised (§9.3/§12.3). Consolidation route (joint retrain
vs continuation vs task-vector merge `W2+αΔ_FR+βΔ_KAB`, `NEON_T1_DESIGN` Q3.4)
decided by matched arms (§6.4/§11.5), not habit.

## 5. Profiles vs acquisition: triage

DESIGN from `NEON_T1_DESIGN` Q3.1: backbone owns primitives; frontend declares
broad→narrow realisation rules. Per candidate language: **0-training diagnostic**
(50–100 sentences, frozen backbone) partitioning errors **in-hull** (spanned;
French-like) vs **out-of-hull** (missing q/ˤ/click/ejective/tone), per-phone
seen/unseen split (§6.3; §13.8 pair predictions as prior). **In-hull →**
Lightweight Language Profile: declarative zero-parameter rewrite+timing table,
no training; validated by §9.4 gates — needing training means misclassified.
**Out-of-hull →** pooled titrated acquisition (100–250-step class), never 4k/
language; cost logged on §3 curve. Report recall+FA per cell, not PER alone:
fluent-wrong-phones is the failure mode triage must catch.

## 6. Guardrails

- No S2S implementation until Stage-D entry passes (§2D); cross-repo only via
  published release (`docs/ECOSYSTEM.md`; `docs/RELEASE_POLICY.md`).
- No per-language models/adapters as result (§0.2/§8.1 baselines only).
- Evidence: MEASURED/NEGATIVE (tested form only)/INCONCLUSIVE/HYPOTHESIS;
  CI∋0 ≠ equivalence; recall without twin FA ≠ capability (`AGENTS.md` 1–2);
  local gain ≠ progress (§0.4). Never weaken gates; re-based = 2nd verdict.
- Budget: live caps/admission in `STATE.md` "Budget rule" only (re-read guard);
  B1/B2-class envelopes in `NEON_T1_DESIGN` Q2 are ceilings inside it.
  Training: pre-registration + independent review + owner GO (`PLAN.md`
  §12.2/12.3 row 14; `AGENTS.md` 7/10/11).
- Data: no authoritative pool without receipt+integrity+deterministic rebuild;
  unknown prosody explicit never negative (`docs/reproducibility.md`);
  G1-original/recovered/enhanced separate. New conclusion-affecting components
  PROVISIONAL until independently reviewed (`AGENTS.md`; `docs/REVIEW_POLICY.md`).

**Falsifiers (DESIGN):** core-lane gates fail across interface+objective arms
(→ claim narrows to spreading modifiers, §13.4); cost curve flat vs hosts
(→ §3 refuted); G-ctl = opaque codes (→ Stage B never opens); EOS survives
fixes (→ Stage C critical path). Negatives narrow mechanism, never §0 goal (§0.5–6).

## Addendum — Neon mission review (2026-12-15, `reviews/20261215_research/NEON_MISSION_RECONCILIATION_20261215.md`)

- **Stage B arrow inverted:** train the articulatory-feature ASR on *real*,
  receipt-clean speech mapped to `schema_v3` features first (never primarily
  on UPB synthesis — echo-chamber risk); it doubles as the calibrated
  evaluator that unblinds STIT cells. Soft feature posteriors + constrained
  prosodic residual replace the hard-IPA bottleneck (competing dual-stream
  design retained, §2D alternatives).
- **Pre-anchor battery (~10–14 GPU-h, zero anchor retraining):** vowel-cell
  causal audit (2×2 squares + dose sweep on G1's 20 valid cells) → activation
  patching + norm-ratio intervention (1.75× modifier norm dilution is now a
  named hypothesis) → two-hop retention (B1/B2) → trait-stratified titration
  cost curves. Continue/new-anchor/stop-and-fix decided by that matrix (§4),
  with kill criteria both ways. Measured motivator: pharyngealized has
  0 hosts/0 tokens in the G1 pool (`PHONETIC_COVERAGE_G1_20261215.md`).
- **Selection objective upgraded:** host count ≥3 is insufficient under
  collinearity; target is D-optimal orthogonal coverage (logdet over the
  modifier design matrix) + minimal pairs + phonotactic/prosodic/speaker
  terms under hard STIT QC, retrospectively validated before prospective
  micro-pools. The shipped coverage tool measures the naive layer only.
