Adversarial review of Block N2 — reading §16 against §§12–14, the night readout, and the trainer to check matching, confounds, and decidability.

Section 16 diverges from readout 35's plain-chain prescription and the allocation review's M1–M3. Now verifying each partner recipe in the queued specs.

The gated verdict tool needs twin gates the §16 rules don't name. Checking its plan and the EMA diagnostic's scope.

Before writing the verdict, confirming B6d's exact recipe and the d′ computation used in readout 34.

## Overall

**GO WITH FIXES for training tonight; NO-GO for generation as written.** The trainings are cheap, EMA-independent, and checkpoints keep both weights (`upbn/acquire3.py:683-684`). The generation spend (5.8 of 9 GPU-h, §16:497) must not start until the blocked items below are fixed.

## 1. Per-arm assessment

### AB0 `[BLOCKER: wrong arm for the titled question]`
Matched to `AB6n` on: A raw start, B rows (exclude `ðˤ,tˤ,rˤ,zˤ,sˤ`, cap 3000 after exclusion, `acquire3.py:469-475`), 1,000 steps, seed 20261209, raw readout. Confounds:
- **Start is twin-trained, not plain.** A was trained with the revision-5 twin on 6 pairs (`docs/SUPERVISED_TRACK.md` §16 partner table; readout §35: start joint 110, q already 0.27 sub-panel). Readout §35's consequence explicitly prescribed the missing cell as **plain A→B, 2,000 steps each** (`NIGHT_READOUT.md:1443-1447`), as did the allocation review (R-E). AB0 tests only "remove twin in stage 2 from a twin-trained start" — §16:519 admits it "says nothing about a chained generation," which contradicts the block title "plain sequential retention."
- **Targeted-draw confound (same flaw as T6L).** Partners add 4 contrast draws/step from `contrast_rows` (`acquire3.py:760`; 0% text dropout, `objective3.py:242`) — AB0 gets 4,000 uniform B draws, AB6n gets 8,000 (4,000 targeted). `AB6` adds a retain batch too (`acquire3.py:772`). AB0 vs partners is therefore *twin package (loss + targeted exposure + extra forwards)*, not loss alone.
- **Partners disagree with each other by more than the margin:** AB 89, AB6n 104, AB6 122 — spread 33 > 18. "Against the contrast arms" has no single answer; AB6n (detached, no retain) must be named primary partner now.
- **Stage-happened gate is weak:** `q ≥ 0.32` vs A-start q ≈ 0.27, and recall alone can be met by k→q drift (§30.4 item 7). Add plain-k conditions (judged q ≤ 4/73, decoded k ≥ 45/73) as in §16 rule 4.

AB0 is the correct arm only for the narrow stage-2 question. For the titled question it must be **replaced by a fully plain chain** (plain A on A-rows → plain B on B-rows, `--twin-weight 0` throughout). Cost delta over AB0 is ~1 GPU-h of training — trivial against 9 h. Retention for the chain must be judged **relative to its own A_plain start** (drop on paired tokens), with the absolute ≥100 bar demoted to secondary, since A_plain's starting level is unknown.

### K0X `[SHOULD FIX]`
Design is sound and training-efficient (4 checkpoints, one run; resume-to-4,000 is impossible because `steps` is resume-locked, `acquire3.py:55,448-450`). Matching: with `--lr-min-ratio 1.0` (default, `acquire3.py:121`) the LR factor is warmup-only and independent of total steps (`train.py:111-119`), `save()` consumes no RNG (`acquire3.py:679-697`), and `evaluate()` snapshots/restores all RNG (`acquire3.py:267,279-280`). So in exact arithmetic step 2,000 **is** K0L, bitwise. GPU nondeterminism breaks bitwise identity and can amplify chaotically over 2,000 constant-LR steps — hence:
- `[BLOCKER]` Require a free CPU check before interpreting any K0X generation: tensor hash/max-abs-diff of K0X@2000 vs K0L@2000 (and @1000 vs K0). Identical weights + different joint = generation nondeterminism; ~1e-6 diffs + >18 joint = chaotic sensitivity; large diffs = steps/save/routing bug. Without this the replication check cannot attribute failure.
- Curve confounds: raw constant-LR jitter per checkpoint; if read on EMA, the EMA window itself grows with step (~110→400 steps, §14.1:417-419), so an EMA curve mixes exposure with smoothing length. Pre-commit: **curve on raw; EMA @2000/@4000 descriptive only.**
- Generation-heavy: trim q-panel generations at 1,000/3,000 steps (~0.9 GPU-h saved).

### K0W `[SHOULD FIX spec; design sound]`
At fixed steps/draws this bundles unique rows + speakers + contexts + passes (0.82 vs 2.67) + prompt pool (`acquire3.py:493`) — that bundle *is* the G2-relevant treatment ("use all 9,793 rows or 3,000?"). Replay draws necessarily diverge via the shared RNG stream (§10:171-172); inherent, name it. The informative comparison is **same-seed K0W vs K0L**; rule 3's "above both seeds by >18" wastes the pairing and reduces to ">126". One dose point cannot locate a knee (no 1,000-row point), and a flat result means only "at 2,000 steps / 8,000 draws" — §16's wording already scopes this correctly; keep that scope in the readout.

### T6L `[BLOCKER: replace]`
- **Not "equal exposure" (§16:494 is false).** T6L = K0L main draws (8,000) **plus** 8,000 targeted contrast draws at 0% text dropout, plus an adaptive hinge gradient on the student's top-25% frames. Steps and main-batch rows are equal; total donor exposure is not.
- **Not the B6d recipe transplanted.** B6d: B-rows (emphatics excluded), pairs `q:k,ħ:h` only, 1,000 steps (`docs/OBJECTIVE_R6.md` §5 stage 1). T6L: all rows, all 7 default pairs, 2,000 steps. Every factor differs from both B6d and K0L.
- **Lowest decision value in the block.** Detached rev-6 already failed its stage-1 joint gates (B6d d′=0.85, plain-k judged q 29/73; §30.1/30.4). §14's re-entry conditions (plain fails/plateaus **and** targeted exposure fails **and** matched 2-seed EMA win, §16:362-364) are not met, and a 1-seed raw T6L cannot satisfy them even if it "wins." Replace with **M1 (`T2k`): the revision-5 twin arm at 2,000 steps** (seen recipe + `--steps 2000 --save-every 1000,2000`) — the named missing cell in §31.4 item 1, existing trainer, no new code.

### All arms `[BLOCKER: spec pinning]`
§16:485-488 omits `--max-donor-rows` (default 0 = **all rows**, `acquire3.py:82,474-475`), `--replay-stratified`, LR/warmup/EMA/eos options, and AB0's `--allow-existing-language` (trainer refuses without it, `acquire3.py:505-506`). Before queueing, diff every queued spec against each partner's recorded `config.json` `options` (the `RESUME_LOCKED` fields, `acquire3.py:53-59`) and publish the diff in §16. Note K0L/K0Lb were queued **without** `--replay-stratified` — pin its absence/presence to the partners', not to §3's prose.

## 2. Rules and thresholds

- **18 tokens `[SHOULD FIX]`**: origin is the seen-arm seed range (100–118; `docs/NEXT_CYCLE.md` rule 3-4), i.e. a max range of 2–3 seeds, not an SD or CI. Observed seed ranges since: 16 (K0L/K0Lb), 13 (K0/K0b). Panel noise alone on 150 tokens is ±~11 (§31.4), plus one generation seed (§14.1:423-425). >18 is roughly 1–1.5 SD of a seed difference: acceptable as a coarse pre-registered bar only if paired evidence sits beside it. §16 states count margins but **no paired tests, no coverage/missing-sample bounds** (AGENTS rule 2; owed since §31.3/31.4 item 5). Require per-token discordant counts + exact McNemar (the §14.1 template) for every rule-1–4 comparison.
- **d′ + 0.5 `[BLOCKER for rule 4 as written]`**: partners' false alarms are 2–3 of 73 (§34). One false-alarm token moves d′ by ~0.29 (z(1/73) vs z(2/72)); §30.4's formula has no zero-count correction (0/73 → ∞). +0.5 is <2 false-alarm tokens of noise. Require J (Youden) as primary or a stated correction (e.g. +0.5 count) with coupon CIs, computed by a named script.
- **K0X replication**: see hash check above. "Within 18 or every 18-token rule is restated" (§16:503-504) conflates nondeterminism, generation noise, and trainer bug; the hash check separates them for free.
- **Gated-tool precedence `[BLOCKER]`**: §16 invokes the gated tool but no plan with gates exists (`experiments/nc1/plan_nc1.json` has none and `verdicts.py:66-76` refuses it outside legacy mode), and §16 never states that a gated `TWIN_DAMAGED`/`INCONCLUSIVE` overrides the count rules (`verdicts.py:216-219`). Write the plan (coverage/twin gates per capability, arms AB0/etc.) before readout; ħ stays UNSUPPORTED as a capability (`NEXT_CYCLE.md:185-187`) — plain-h decoded is a twin-preservation metric only.
- **Patterns that leave questions open** (must be stated in §16 now): AB0 in 87–121 (within 18 of AB6n — most of the predicted range); K0X@2000 replication failure; K0W within 18 of K0L; any OR-metric split (joint flat but d′ up, or vice versa); q-gate passed with plain-k failed; gated INCONCLUSIVE; stopping explosion under rule 5, which "does not stop the block" and so cannot void a curve verdict.

## 3. Predictions

Written before runs — good — but: **(i)** PARTIAL band 24–99 covers most plausible outcomes, and the q<0.32 voiding case is not excluded from the prediction. **(ii) `[BLOCKER]`** "FLAT or rising by less than 25" overlaps the ±18 FLAT band at 19–24, where the rule says "still rising" and the prediction can still claim HELD; the falling side is unbounded/ambiguous. Rewrite with disjoint bands (Δ≤−19 falling; −18…18 flat; ≥19 rising). **(iii)** "within 18 of K0L" is nearly the whole plausible range, and prediction-held ≡ verdict "not shown" — conflates a successful prediction with an inconclusive result. **(iv)** is a genuine falsifiable conjunction — the only strong one. No numeric predictions exist for sˤ, stopping, or parent languages (rule 5 is descriptive only) `[SHOULD FIX]`: add per-arm stopping ranges or explicitly label them non-predictive.

## 4. Missing work; cut/reorder

- **M2 targeted-draw plain arm** (plain + contrast-row draws, no loss; §31.4, allocation E2) is the missing control for *both* AB0 and any twin arm. It needs a trainer option (`acquire3.py:590,759` gate the contrast draw on the twin term) + review — correctly excluded tonight, but queue it next; without it every twin comparison tonight stays confounded.
- **Plain held-out {zˤ,sˤ} (seed 2)** is the Track-C decisive test (all existing holdouts are twin-confounded) but has zero G2 decision value (§1: tracks judged apart). It does not belong in this block.
- A second seed of a twin arm tonight buys only an obligation ( §14 requires 2-seed EMA to reopen); spend the slot on M1/plain-chain instead.

**Cut to three tonight: T2k (→T6L slot), K0W, K0X (trimmed generations).** Add the **plain chain** as fourth arm using the freed AB0/T6L budget if queue space allows (train w1: K0X then A_plain→B_plain dependent; w2: K0W, T2k). Drop AB0 (superseded for the titled question; runnable later in ~1.2 GPU-h from the existing A checkpoint) and T6L (confounded, low prior). Generate final checkpoints before K0X intermediates.

## 5. Must NOT be concluded from this block

No recipe/promotion decision (already §16:519 — keep, and extend): no "plain sequential works/fails" from AB0; no "twin adds/nothing" from any twin arm without the targeted-draw control; no exposure attribution from K0X/K0W alone; no step-cap recommendation for export weights from a raw curve; no stopping claim beyond "raw cap counts on these panels" (§14.1 pending, yo uncalibrated); no ħ/B claim; no acquisition claim from joint zˤ alone (sˤ 23/57 and q 0.49 vs real 0.97 remain partial, §31.4); no equivalence from "within 18" (inconclusive ≠ negative, AGENTS rule 1); no G2 dose/data choice from single-seed Kabyle points generalized to other languages.

## 6. EMA wait?

Train tonight; **do not wait to train, do not auto-start generation.** Training is identical under either readout and checkpoints preserve EMA. But §16:486-488's "same length" extrapolation is invalid: EMA effects are arm-specific, windows grow with step (§14.1:415-428 states these limits itself), K0X@3000/4000 lengths are uncovered by §14.1, and A/AB/AB6 are not in §14.1 at all. It also contradicts §14.1(e) ("later readouts use EMA," §16:446-448) and §13.1 amendment (b) (EMA owed before any recipe decision). Exact procedure: queue trainings tonight behind the running §14.1; hold generation entries until the §14.1 verdict (queue order makes this likely free); then generate final checkpoints on **both** weights for primary panels (zˤ, full q, preservation), K0X curve on raw with EMA at 2,000/4,000. Pre-commit the fallback now: if §14.1 is still pending when generations would start, raw generations proceed (matched to raw partners) and EMA generations are added later from kept checkpoints — duplicate generation cost only, no retraining.

## Verdict: GO WITH FIXES

Required before queueing (trainings) / before generation (readouts):
1. `[BLOCKER]` Replace T6L with M1 `T2k` (rev-5 twin, 2,000 steps, save 1000/2000, seed 20261209, parent EMA); write its numeric prediction (joint/marked/d′/plain-h/plain-k) before it runs.
2. `[BLOCKER]` Replace AB0 with the plain chain A_plain→B_plain (per §35/allocation R-E; specify steps, fork weights, A_plain reference generations, relative-retention rule), or rename the block and rule 1 to the narrow stage-2 question with AB6n as sole primary partner. Not both wordings.
3. `[BLOCKER]` Pin every locked option per arm (incl. `--max-donor-rows`, `--replay-stratified` as in partners, `--lr-min-ratio 1.0`, parent-weights/allow-existing, save-every) and publish the diff vs partner `config.json` options in §16.
4. `[BLOCKER]` Add K0X weight-hash check vs K0L@2000/K0@1000 as a pre-generation readout step.
5. `[BLOCKER]` Rewrite prediction (ii) with disjoint bands; state q-gate conditionality in prediction (i).
6. `[BLOCKER]` Write the gated plan (gates + new arms) and state gated-verdict precedence over count rules.
7. `[SHOULD FIX]` Paired McNemar/discordants + coverage and missing-sample bounds for every rule-1–4 comparison; J primary (or corrected d′ with stated formula); exposure accounting table (main/contrast/replay draws and passes per pool, from config/telemetry) for every arm.
8. `[SHOULD FIX]` Amend the EMA header per §6 above; hold generation entries until §14.1 reports or the stated fallback triggers.
9. `[NOTE]` Commit the amended §16 before queueing; past-cycle decisions were pushed after runs (§31.3) — the pre-registration value depends on commit order.