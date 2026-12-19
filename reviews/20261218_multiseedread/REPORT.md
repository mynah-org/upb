# Multi-seed PV caps readout — STEP3TRIM2 S11/S23, gen seeds 11/29/47 (CPU only, 0 GPU-h)

Task: readout (§6 plan of `reviews/20261218_multiseed/REPORT.md`) of the completed
multiseed generations (all 8 entries PASS per tasking: seeds 11/47 × checkpoints
S11/S23 via the direct `run_generate` route, 94 items/seed generated), against the
PV500 preserve baselines (seeds 11+29) from `reviews/20261218_promptaudit/REPORT.md`
(seed-11 zero-valid-caps finding). **Items-only analysis of `recognition.json`** on dgx
via `$STAGE/cpu.sh` (`~/fable-upb-staging/cpu.sh`), read-only on all artifacts; the only
worker writes are this subagent's scratch dir `~/upb-runtime/staging-multiseedread/`.
No GPU, no queue entry, no commit, no edits outside this dir.

**Status: PROVISIONAL** (single-pass CPU readout; no independent second-model review of
this analysis script — see NOT-verified).

## Method / canonical cells (predeclared in `analysis.py`)

- Cap = item `hit_max_frames`; valid languages from each source's own `valid_languages`
  (asserted = {cs,en,it,sw,xh} true / {hi,rw,yo} false in **all 6 sources** — MEASURED).
  Condition is `upb_true_cfg2` for every item in every cell — MEASURED.
- **One canonical source per (arm, seed)**, to avoid double-counting a seed draw:
  seed 11 = baseline PV500 preserve; seed 29 = baseline PV500 preserve;
  seed 47 = `…PV8G47-EMA` preserve filtered to `seed==47`; G11 seed-11 and
  G47 seed-11 are **replication checks only** (§4), never pooled.
- PER macro (valid) = mean over the 5 valid languages of corpus PER
  (Σedits/Σref_len per language), recomputed from items. **Validation (MEASURED):**
  recomputed pooled-seed (11+29) per-language PER matches each baseline's
  `by_condition_language` `per` with max abs diff **0.0** over all 16 arm×language
  cells (`per_validation_baseline_pooled.csv`). Baseline per-seed macros reproduce
  the §6 values of the multiseed prep report exactly (S11 0.2348/0.2331,
  S23 0.2241/0.2518).
- Item sets: filename sets **and ordered lists are identical** across seeds 11/29/47
  within each arm (94/94 all-lang, 60/60 valid; ordered equality true) — MEASURED
  (`itemset_checks.csv`). Paired (same-item) seed tests are therefore aligned.

## Headline result

Valid-language caps per seed (primary) — S11: **11→0, 29→3, 47→3** (max 3, passes a
per-seed ≤3 caps component on all three seeds); S23: **11→0, 29→4, 47→4** (fails ≤3
on two of three seeds). Seed 47 *replicates the seed-29 counts exactly in both arms*
(3 and 4), while seed 11 is 0 in both. Whether that is a seed-11 property or a lucky
draw is not decidable from 3 fixed seeds (§3) — but the ≤3@seed-11 reading from the
prompt audit does **not** survive seed 47 for S23, and S23's seed-29 excess is not a
one-off: it repeats at seed 47.

## 1. Per seed × arm (canonical cells)

| arm | seed (source) | valid caps | valid rate | all-lang caps | invalid caps | PER macro valid |
|---|---|---|---|---|---|---|
| S11 | 11 (baseline) | 0/60 | 0.0% | 0/94 | 0/34 | 0.2348 |
| S11 | 29 (baseline) | 3/60 | 5.0% | 12/94 | 9/34 | 0.2331 |
| S11 | 47 (G47) | **3/60** | 5.0% | 4/94 | 1/34 | 0.2432 |
| S23 | 11 (baseline) | 0/60 | 0.0% | 1/94 | 1/34 | 0.2241 |
| S23 | 29 (baseline) | 4/60 | 6.7% | 13/94 | 9/34 | 0.2518 |
| S23 | 47 (G47) | **4/60** | 6.7% | 5/94 | 1/34 | 0.2418 |

MEASURED (`per_seed_arm.csv`, `per_seed_language_valid.csv`). Per-language valid caps:
S11@29 en2+xh1; S11@47 en1+sw1+xh1; S23@29 en2+sw1+xh1; S23@47 it1+sw2+xh1; cs=0 at
every seed/arm. PER macro varies modestly across seeds (S11 range 0.0101;
S23 range 0.0277) — descriptive only; no paired PER test was tasked or run.

All-lang caps are dominated by invalid `yo` at seed 29 (9/arm) vs seed 47 (1/arm)
and seed 11 (0 S11 / 1 S23, the single `yo__2150408803603130300` item) — secondary
only, never pooled into the valid rate.

### Capped-item overlap across seeds (valid items; `item_seed_caps_valid.csv`, `capped_items_any.csv`)

| arm | item | lang | cap@11 | cap@29 | cap@47 |
|---|---|---|---|---|---|
| S11 | en__14695089505774308 | en | – | ✓ | ✓ |
| S11 | en__16971641335479052495 | en | – | ✓ | – |
| S11 | sw__common_voice_sw_29296601 | sw | – | – | ✓ |
| S11 | xh__59976144483832243 | xh | – | ✓ | ✓ |
| S23 | en__14449439516409895989 | en | – | ✓ | – |
| S23 | en__5952076577037505884 | en | – | ✓ | – |
| S23 | it__5077_5411_000017 | it | – | – | ✓ |
| S23 | sw__common_voice_sw_29791174 | sw | – | ✓ | ✓ |
| S23 | sw__common_voice_sw_29924575 | sw | – | – | ✓ |
| S23 | xh__59976144483832243 | xh | – | ✓ | ✓ |

MEASURED. Distribution over the 60 valid items: S11 never/once/twice/3× =
56/2/2/0; S23 = 54/4/2/0. Jaccard(seed29,seed47) = 0.50 (S11), 0.33 (S23);
Jaccard with seed 11 = 0 by construction (empty set). So caps are **neither**
the same items regardless of seed **nor** pure independent per-draw noise:
2 items/arm recur at both 29 and 47, the rest are seed-unique; no item caps at
seed 11 in either arm. Cross-arm: `xh__59976144483832243` caps in **both** arms at
both 29 and 47 — the only cross-arm recurring valid item (MEASURED, descriptive).
The recurring-vs-seed-unique split's causal reading (fragile items vs trajectory
lottery) is INCONCLUSIVE at these counts.

## 2. Pooled caps rates + seed-effect tests

Pooled over canonical seeds {11,29,47}, valid only (Wilson 95% CI;
MEASURED counts, interval arithmetic in `pooled_caps.csv`):

| scope | k/n | rate | Wilson 95% CI |
|---|---|---|---|
| S11 seeds 11+29+47 | 6/180 | 3.33% | [1.54%, 7.08%] |
| S23 seeds 11+29+47 | 8/180 | 4.44% | [2.27%, 8.52%] |
| both arms, seed 11 | 0/120 | 0.00% | [0.00%, 3.10%] |
| both arms, seed 29 | 7/120 | 5.83% | [2.85%, 11.55%] |
| both arms, seed 47 | 7/120 | 5.83% | [2.85%, 11.55%] |
| both arms pooled | 14/360 | 3.89% | [2.33%, 6.42%] |

Caveat carried from the §6 plan: pooled Wilson treats items×seeds as independent
and does not model seed/item clustering — precision summary only; per-seed rates
above are the primary seed-variance evidence.

**Seed-effect tests on paired items** (item sets verified identical, §Method;
`seed_effect_tests.csv`). Primary = valid items, Cochran's Q over the 3 seeds
(df=2) + exact McNemar pairwise (the exact conditional form of CMH stratified by
item):

| family | test | result |
|---|---|---|
| S11 valid (n=60) | Cochran Q (cols 0;3;3) | Q=4.50, p=0.105 — INCONCLUSIVE per-arm |
| S11 valid | McNemar 11v29, 11v47 | b/c = 0/3, 0/3, p=0.25 each |
| S11 valid | McNemar 29v47 | 1/1, p=1.0 |
| S23 valid (n=60) | Cochran Q (cols 0;4;4) | Q=5.33, p=0.069 — INCONCLUSIVE per-arm |
| S23 valid | McNemar 11v29, 11v47 | 0/4, 0/4, p=0.125 each |
| S23 valid | McNemar 29v47 | 2/2, p=1.0 |
| both arms valid (120 strata = arm×item) | Cochran Q (cols 0;7;7) | Q=9.80, p=0.0074 |
| both arms valid | McNemar 11v29 / 11v47 / 29v47 | 0/7 p=0.0156 / 0/7 p=0.0156 / 3v3 p=1.0 |

Reading (evidence-classed): the per-arm valid tests are **INCONCLUSIVE** (3–4
discordant pairs cannot resolve a seed effect; non-significance is not equivalence).
Pooling strata across arms gives p=0.0074 overall / 0.0156 for seed-11-vs-others —
MEASURED arithmetic, but it assumes a common seed ordering across arms (empirically
true here: seed 11 lowest in both) and treats arm×item strata as independent despite
shared items/prompts across arms (one item recurs cross-arm). The defensible claim
is narrow: **in these 3 fixed seed draws, seed 11 produced no valid caps in either
arm while seeds 29 and 47 produced identical counts (7/120 pooled) with partially
different items; seeds 29 vs 47 are indistinguishable (McNemar p=1.0).** Generalising
"seed 11 is safer" beyond these draws is a HYPOTHESIS — 3 seeds are fixed effects
here, not a sample of a seed population, and no mechanism for a seed-11 property was
tested (the evaluator draws `manual_seed(seed)` per row; nothing in the pinned code
privileges 11, per the multiseed prep report).

Secondary (all-lang, n=94): Cochran Q p=1.8e-4 (S11) / 3.4e-4 (S23) — MEASURED but
driven by invalid `yo` at seed 29 (9/arm vs 1/arm @47); not the gate quantity.

## 3. Determinism / replication check (multiseed seed-11 vs baseline seed-11)

**Perfect agreement at the recognition-item level.** For both arms and both
replicate sources (G11 seed-11 and the seed-11 portion of G47) vs baseline
preserve seed-11 (`replication_seed11_summary.csv`, per-item `replication_seed11_items.csv`):

- hyp token lists identical: **94/94 all-lang and 60/60 valid**, every comparison
  (376 arm×source×item comparisons, 0 diffs to explain);
- `edits`, `frames`, `ref` also identical 94/94 everywhere; caps agree 94/94
  (including S23's single invalid caps item at seed 11, replicated in both sources);
- PER macro (valid) difference = **0.0000** in all 4 comparisons
  (S11 0.2348, S23 0.2241 both sides).

MEASURED. This is end-to-end pipeline determinism (generation + recognition jointly)
at the item level, across routes (preserve-route baseline vs direct `run_generate`
multiseed) and repeated runs. It also retroactively validates the canonical-cell
choice: seed-11 numbers are source-independent. **Not** measured: wav bit-identity
(items-only scope — see NOT-verified), and generation-vs-recogniser stage attribution.

## 4. Gate interpretation — is ≤3 a seed lottery at n=60?

Measured inputs (above) + model-based estimates (`gate_probs.csv`). Plug-in =
Binomial(n=60, p=pooled rate); beta-binomial = posterior-predictive under a
Uniform prior on p (accounts for rate uncertainty, still assumes iid items/seeds):

| pooled rate basis | p | P(caps>3 \| n=60) plug-in | beta-binomial | plug-in at Wilson bounds |
|---|---|---|---|---|
| S11 (6/180) | 3.33% | **0.140** | 0.218 | 0.014 – 0.622 |
| S23 (8/180) | 4.44% | **0.277** | 0.346 | 0.047 – 0.763 |
| both arms (14/360) | 3.89% | **0.205** | 0.246 | 0.051 – 0.543 |
| S11 seeds 29+47 only *(post-hoc sensitivity)* | 5.00% | 0.353 | 0.436 | 0.050 – 0.886 |
| S23 seeds 29+47 only *(post-hoc sensitivity)* | 6.67% | 0.573 | 0.607 | 0.149 – 0.954 |

Assessment — **yes, at these rates a single-seed ≤3@60 gate is lottery-like**
(MEASURED counts; probabilities are model-based estimates, classed accordingly):
the threshold (5.0% = 3/60, expected count ≈2.0–2.7/seed at the pooled rates)
sits inside ordinary binomial variation, giving a per-draw failure probability of
roughly **1-in-7 (S11 plug-in) to 1-in-4 (S23 plug-in)**, 1-in-5 pooled — and the
Wilson-bound sensitivity (0.01–0.76) shows the failure probability itself is poorly
pinned at n=180/seed-pool. Empirically (the same data, not independent validation):
2 of 6 arm×seed cells exceeded 3 — both S23 cells at seeds 29/47 — and both arms
passed at seed 11 only. Excluding the all-zero seed 11 post hoc (sensitivity rows,
not a proposed estimand) pushes P(>3) to 0.35/0.57 plug-in. The prep report's
baseline-only illustration (p=5.8% at seed 29 → P(k≥4)≈0.47) is consistent with
this range. Plug-in independence assumptions (iid items, iid seeds) are knowingly
wrong in detail — §1 shows recurring fragile items — so treat these as scale
estimates, not fitted seed-distribution parameters; with 3 seeds no seed-level
variance component is estimable.

### Defensible multi-seed gate form (recommendation for FUTURE screens only)

Options against the measured STEP3TRIM2 triples (caps component only; PER clause
not judged here):

| candidate form (preregistered) | S11 {0,3,3} | S23 {0,4,4} | nature |
|---|---|---|---|
| **A. ≤3 on EACH of 3 seeds (max≤3)** | PASS | FAIL | preserves per-draw ≤3 meaning; stricter overall (false-fail ↑: plug-in P(pass all 3) = 0.64 S11 / 0.38 S23 / 0.50 pooled, iid illustration) |
| B. pooled ≤9/180 (5% over 3 seeds) | PASS (6) | PASS (8) | **different, weaker-in-worst-seed criterion** — a 9-cap seed could be offset by zeros; applying B now would flip S23 to PASS = retroactive weakening |
| C. at least 2 of 3 seeds ≤3 (median-type) | PASS | FAIL (1/3) | tolerates one bad draw; here agrees with A |
| D. pooled rate + CI bound only | — | — | estimation, not a per-seed protection claim |

**Recommendation:** for future screens, preregister **form A** if the intent of
"≤3" is per-generation protection — seeds fixed before running, one canonical
source per seed, valid set and n=60 frozen, pooled rate + Wilson reported as a
secondary precision summary (not a pass/fail lever). Acknowledge prospectively
that A raises false-fail risk versus the historical single-seed gate (plug-in
all-3 pass probabilities above); if the owner/coordinator judge that cost
unacceptable, forms B or C are legitimate **only as explicitly chosen new
estimands preregistered before future runs** — never applied retroactively to
these checkpoints. Under A (and C), the caps-component verdicts on already-measured
data are: **S11 PASS (0,3,3), S23 FAIL (0,4,4)**. Under B both would pass — which
is exactly why B must not be adopted after seeing {0,4,4}. This readout's
recommendation is not a decision: gate-form choice is the coordinator/owner's,
recorded before any future screen.

## Evidence classes (summary)

| claim | class |
|---|---|
| Per-seed valid/all caps, PER macros (method validated exact vs `by_condition_language`), item-set/order identity, capped-item overlap, pooled rates/Wilson CIs | MEASURED |
| Seed-11 replication: hyp/edits/frames/ref identical 376/376 comparisons, PER diff 0.0 | MEASURED (item level) |
| Paired seed tests arithmetic (Cochran/McNemar); per-arm valid = inconclusive; 29 vs 47 indistinguishable | MEASURED (tests); INCONCLUSIVE (per-arm seed effect) |
| "Seed 11 is systematically safer" / fragile-item mechanism | HYPOTHESIS (3 fixed seeds; no mechanism tested) |
| P(caps>3) plug-in / beta-binomial figures | model-based estimates from MEASURED inputs (assumptions stated; not fitted seed distribution) |
| Gate-form recommendation (§4) | recommendation for future preregistration; not a retroactive verdict change |

## NOT verified (explicit)

- **Wav bit-identity not checked** (items-only tasking): hyp/edits/frames equality is
  measured; wav sha256/sample equality vs baseline (§6 step 1 of the prep plan) was
  out of scope here and remains open — a differ would not change item-level numbers
  but is unreported, not absent.
- Generation `results.json` contracts (checkpoint sha, panel sha, seeds, EMA) and
  queue PASS statuses taken as given from tasking/prep report; not re-read here.
  Eval-manifest prompt assignments not compared (items carry no prompt field);
  filename set/order equality is the items-level proxy.
- Recogniser calibration/validity inherited from the scoring pipeline; PER is
  recomputed, not re-scored. Invalid languages (hi/rw/yo) excluded from primary
  rates per the gate definition; all-lang reported secondarily only.
- Seed-47 measured via the G47 direct route only; route equivalence is empirically
  supported at seed 11 (§3) but a hypothetical preserve-route seed-47 was not run
  (by design — no launcher expresses it).
- No independent second-model review of `analysis.py` (status PROVISIONAL); dgx2
  not inspected, no symmetric-deployment claim. No listening/EOS/audio analysis.
- Per-seed PER differences are descriptive (no paired PER inference tasked/run).

## Appendix — reproducibility

```
# worker (dgx), CPU only via ~/fable-upb-staging/cpu.sh; scratch ~/upb-runtime/staging-multiseedread/
scp analysis.py probe.py dgx:~/upb-runtime/staging-multiseedread/
ssh dgx '~/fable-upb-staging/cpu.sh ~/upb-runtime/staging-multiseedread/analysis.py \
  ~/upb-runtime/staging-multiseedread/out > ~/upb-runtime/staging-multiseedread/run.log 2>&1'
```

Deliverables in this dir: `analysis.py` (stdlib-only), `probe.py`, `run.log`,
`summary.json`, `per_seed_arm.csv`, `per_seed_language_valid.csv`,
`per_validation_baseline_pooled.csv`, `pooled_caps.csv`, `gate_probs.csv`,
`itemset_checks.csv`, `item_seed_caps_valid.csv`, `capped_items_any.csv`,
`seed_effect_tests.csv`, `replication_seed11_summary.csv`,
`replication_seed11_items.csv`.
Source `recognition.json` sha256 (dgx, from `summary.json`):
S11 baseline `ffb41d48…`, G11 `18d3d762…`, G47 `fb9d99d7…`;
S23 baseline `2cbf1797…`, G11 `f0663d0a…`, G47 `e844e9e9…`
(full hashes in `summary.json`). All sources status PARTIAL (hi/rw/yo-invalid form,
as baseline).
