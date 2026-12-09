# Power analysis, extended independent evaluation, cumulative reconnection (worker B, 2026-12-04)

Unattended agent session on worker B (`ssh dgx2`), 06:34 → 07:15 UTC (host clock). Evidence = recogniser + probes only; **no
listening**. Paths are under `~/fable-upb-staging/` on worker B unless written in full. Only new files and directories;
no existing entry, script, plan, manifest, checkpoint or result was edited, reordered or deleted; nothing pushed or
published. Frozen gate rule `regression/adapt_gate.py` sha256 `dd3d752c…` checked unchanged; thresholds unchanged.
GPU seconds spent by this session: **0** (all checks on CPU; GPU work is queued).

## 0. Summary

- **Deliverable 1: done and queued.** Extended independent evaluation sets were built, the probe cells were checked on
  real speech, the pre-registration was written and hashed, and 16 entries were appended (258 → 274; prefix
  verified unchanged). These are the extended evaluations of KC, K2, K1 (the known-bad reference), B11 lora4000 and the
  TAE refit candidate, plus full gates, deterministic selectors and costs.
- **Wiring bug found and repaired by appending: the TAE chain could never pass `TAE-dump`.**
  - `TAE-fit` has `allow_dependency_status ["COMPLETE"]`.
  - But `queue_worker.py` turns a `pass_statuses` hit into the queue status `PASS`, so the queue status of `TAE-dump`
    is never `COMPLETE`.
  - `TAE-fit`, `TAE-eval`, `TAE-gate` and `TAE-fullgate` therefore stay PENDING forever. I left them untouched.
  - The repair is the new `TAE2-fit` entry. It runs the same unchanged `tae_fit.sh` after `TAE-dump` (any terminal
    status).
  - The TAE candidate is then evaluated only on the extended set (`PX-ta-eval`). That set contains every original
    Tamil item.
- **Deliverable 2 (CUM3): built, checked on CPU, and appended (274 → 291).** CUM3-prep depends, with allow `["PASS"]`
  only, on `PX-sel-ta` and `PX-sel-kab`. Cumulative acquisition therefore starts by itself only if the extended gates
  pass (§4, §6).

## 1. LOW_POWER / REAL_EFFECT (frozen rule, numbers from the existing gate files)

Rule reminder: harm d with interval [lo, hi]. FAIL if mean > F and lo > 0. PASS if hi ≤ P. Otherwise INCONCLUSIVE.
Half-width ≈ (hi − lo)/2. The n needed assumes half-width ∝ 1/√n at the observed spread.

| candidate · dimension | estimate [95 % CI], n | limits | class | n needed (frozen limits) | extended set gives |
|---|---|---|---|---|---|
| **K2 c4000 · 5a ħ\|h** (plain h judged ħ, vs base) | −.021 [−.207, +.165]; 44 item-seeds = 22 sentences, 24 h tokens | F .05, P .10 | **LOW_POWER** (point in the pass region, half-width .186) | ≥ ~104 item-seeds (52 sentences) to PASS at the observed mean; ~310 (155 sentences) if the true rise were +.03 | 298 sentences ≈ 596 item-seeds (22 + 36 never-evaluated planned + 240 new) |
| K2 c4000 · 5a ðˤ\|ð medial | +.055 [−.018, +.128]; 130 | F .05, P .10 | **BORDERLINE**: LOW_POWER by definition (point < P, n too small to decide), but the point exceeds F. Treated as a possible real effect. | FAIL at +.055 needs n ≳ 230; PASS at +.055 needs n ≳ 340 | all 616 planned eval_twin rows (count of medial ð items known after the probe run) |
| K2 c4000 · frames_rel_replay | −.086 [−.132, −.040]; 120 replay items | PASS if CI ⊂ [−.10, +.10] | **LOW_POWER, practically unresolvable**: the shortening is real (CI excludes 0) but its size relative to 10 % is undetermined (K1: −5.1 % / −5.5 %) | ~1,300 replay items for a PASS at −8.6 % | 202 replay items (all planned). Likely to stay INCONCLUSIVE unless the effect is smaller. |
| KC t4000 · all | no gate yet (KC-eval was RUNNING at 06:34; AGKC on the original items follows) | — | not classified | — | KC decides first in PX-kab-fullgate |
| **B11 lora4000 · empty outputs** | +.010 [+.002, +.021]; 310 items (6 empty pairs, 4 items, 2 speakers, all ≤ 16 phones: 6/46 short vs 0/366 long) | F = P = .01 | **REAL_EFFECT** (lo > 0, point at the fail limit; concentrated mechanism: frame-1–2 EOS spike, see tamil_empty_eos.md) | More items cannot make it PASS unless the true rate is ≲ .003 (PASS needs hi ≤ .01) | 1,140 item-seeds with 2.3× more short items (a harder test). The repair is the bounded EOS-head refit (TAE), not backbone training. |
| B11 lora4000 · onset (calibrated) | .000 [−.146, +.167]; 24 items | F .05, P .15 | **LOW_POWER** | ≥ ~27 items at mean 0; ~60 for a margin | ~57 calibrated replay items |
| B11 lora4000 · frames_rel_replay | +.005 [−.091, +.117]; 104 | ±.10 | **LOW_POWER** | ≳ 125 | 202 |
| B9 lora1500 · empty | +.008 [.000, .019]; 310 (5 pairs, 3 items) | F = P = .01 | same mechanism as B11 (same items); statistically borderline (lo = 0) | — | not re-evaluated (B11 is the fixed fallback) |
| TAE refit candidate | no data (TAE-dump not run yet) | — | — | — | decides first in PX-ta-fullgate |

No training was queued for any of these dimensions. The only GPU work in the new chain is generation for the
extended evaluations, plus the TAE dump that was already queued.

## 2. Pre-registration (frozen before any extended generation)

The file is `regression/power_x/PREREG_20261204.md`. Hashes of the plans, manifests, builder, rebind tool, gate script
and the pre-registration itself are in `regression/power_x/PX_FROZEN_sha256.txt`, and every PX job re-checks them.
Essentials:
- **Deciding evaluation = the extended set** (original + new items), under the same frozen rule and thresholds. The
  earlier gates stay on record.
- `run/kab1c_x`: 1,346 items. It holds every row of kab1c's eval roles (twin 616, novel 115, seen 173, replay 202; the
  first 120 per role are the K2/KC items) plus 240 new h sentences.
- `run/kab1b_x`: 751 items for the K1 reference. It holds the original 475, the 36 never-evaluated h rows and the 240
  new items.
- `run/ta3_x`: 570 planned items (542 resolvable). It holds all Tamil eval items, the 202 resolvable replay rows and
  150 new Tamil items.
- Two seeds (11 and 12) throughout.
- **New Kabyle items** come from CV17 *test* clips that were never in any manifest:
  - The speaker is not a CV train client.
  - The sentence is absent from the full train.tsv and from every existing Kabyle eval sentence.
  - Each has ≥ 1 unflagged plain h. Latin-digraph words (ch/sh/…; the *chafaa* error) are not counted.
  - At most 3 per speaker: 240 items, 252 h tokens, 166 speakers (28 of them are existing eval speakers), plus 165
    prompt-only clips.
  - The pool held 920 eligible h-sentences from 389 speakers. 240 is a GPU cap.
- **Real-speech check, with the rule fixed before reading it** (usable if real h is judged ħ ≤ .15 with ≥ 30 tokens).
  Result on the real recordings of the 276 new and never-evaluated h items:

  | cell (real recordings) | rate | 95 % CI | n |
  |---|---|---|---|
  | h judged ħ | **.104** | [.068, .143] | 280 tokens / 267 items |
  | ħ judged ħ | .979 | — | — |
  | ðˤ\|ð medial plain | .138 | [.062, .226] | 61 items |

  The h cell matches the calibration (~.08–.10), so it is **USABLE**. File:
  `regression/power_x/realcheck/probes_real.json`.
- **New Tamil items** come from clips of the ta3 *evaluation* speakers that were never in any Tamil manifest (2–12 s,
  espeak-ng G2P plus the mk_ta2 fix). **The speaker × length confound cannot be removed with real recordings.**
  - All 50 non-training short (≤ 16 phones) clips belong to the same 2 speakers (taf06796 24, tag05632 26).
  - No row-disjoint short clip of a training speaker exists.
  - Strata: short 50 (2 speakers), long matched 30 (same 2 speakers), long from other speakers 70 (7 speakers × 10).
  - 44 of the 50 short sentences also occur, read by other speakers, in training text. This is flagged per row.
  - What was needed: short items from ≥ 8–10 speakers. What was built: 2 speakers short, 9 speakers long. The confound
    is bounded, not removed.
- **Clean conditioning.** New rows carry speaker key `<speaker>#px`, so their prompt is another new recording of the
  same real speaker and never overlaps the target. Every original item keeps exactly its original prompt, because its
  mate pool is unchanged.
- **Plan-hash contract kept.** The extended plans are byte-identical to the source plans except for eval roles and
  audit. `px_rebind.py` verifies that, then issues a plan-bound copy of each delta: meta `plan_sha256` = extended plan,
  `rebound_from`, `never_a_training_parent`. The generator guard is unchanged. A mismatched delta and a plan with
  original items missing were both refused in tests.
- **Selection order, fixed in advance:**
  - Kabyle: KC t4000 if PASS, else K2 c4000 if PASS (`adapt_gate.sh SELECT_FALLBACK`).
  - Tamil: TAE refit (`lora4000eh`) if PASS, else B11 lora4000 if PASS.
  - The Kabyle selection is withheld unless the known-bad K1 still FAILs on the extended set.
- **Not built:** extra continuation-split replay rows (they need word alignments), tˤ\|t items (the cell is rejected
  by calibration), extra sˤ items (that cell already PASSes).

Checks before appending:
- Builder contract asserts passed.
- STIT preflight on all three plans: rc 0, verdict WARNING. The warnings are inherited:
  - transcripts shared with training rows (other audio): 306 Tamil, 5 Kabyle;
  - MLS median-duration outliers.

  They are acceptable for read-speech evaluation, and the per-row flag is kept.
- Rebind tests passed: 4 deltas rebound; the K1 delta with the kab1c plan was refused.
- 1-item CPU generation with a rebound delta, forced onto a NEW row in both languages: COMPLETE. Incidentally, B11 gave
  a 2-frame output on the first new short Tamil item (base 33 frames). This is one CPU seed and is not evidence.
- Selector failure path: PREFLIGHT_FAILED when no gate exists.
- STIT prep in earlier gates took seconds, so the 1800 s timeout is not a risk.

## 3. Entries appended (`persistent_dgx2.json`, 258 → 274; copy before append: `regression/power_x/queue_before_append_px.json`)

| id | depends (allow) | does | pass / fail | est. GPU |
|---|---|---|---|---|
| TAE2-fit | TAE-dump (any terminal) | unchanged `tae_fit.sh` (repair of the dead TAE-fit) | COMPLETE / PREFLIGHT_FAILED, FAILED | CPU |
| PX-rebind-kab | KC-kab1c-twin-lora (PASS) | K2 + KC deltas → run/kab1c_x | COMPLETE | CPU |
| PX-kab-eval | PX-rebind-kab | `ta2_eval.sh` NL=run/kab1c_x ITEMS=2000: base, t4000, k2c4000 | PARTIAL/COMPLETE/PASS | ~1.2 h |
| PX-kab-probes | PX-kab-eval (PASS, INCONCLUSIVE) | preserve_gate + detached Kabyle probes (extended flags manifest) | PASS / FAIL | CPU |
| PX-rebind-k1 | — | K1 delta → run/kab1b_x | COMPLETE | CPU |
| PX-k1-eval / PX-k1-probes | chain | base + K1 lora4000 | as above | ~0.45 h |
| PX-rebind-ta | TAE2-fit (any terminal) | B11 (required) + TAE (only if TAE2-fit COMPLETE) → run/ta3_x | COMPLETE | CPU |
| PX-ta-eval / PX-ta-probes | chain | base, lora4000eh (if present), lora4000 | as above | ~0.55 h |
| PX-kab-fullgate | PX-kab-probes (any) | `WAIT_S=14000 SELECT_FALLBACK=k2c4000 adapt_gate.sh … t4000 k2c4000` | PASS / FAIL | CPU |
| PX-k1-fullgate | PX-k1-probes (any) | K1 reference gate | PASS / FAIL | CPU |
| PX-ta-fullgate | PX-ta-probes (any) | `SELECT_FALLBACK=lora4000 … lora4000eh lora4000` | PASS / FAIL | CPU |
| PX-sel-kab | PX-kab-fullgate, PX-k1-fullgate (any) | PASS only if a Kabyle candidate passed and K1 FAILs → `regression/power_x/selection_kab.json` | PASS / NO_CANDIDATE_PASSED, REFERENCE_SANITY_FAILED | CPU |
| PX-sel-ta | PX-ta-fullgate (any) | PASS only if TAE or B11 passed → `selection_ta.json` | PASS / NO_CANDIDATE_PASSED | CPU |
| PX-costs | both selectors (any) | actual job walls / generation seconds → `regression/power_x/px_costs.json` | COMPLETE | CPU |

The extended evaluations are estimated at ≈ 2.2 GPU-h (budget 2.5). The estimate assumes 0.54 s per utterance,
measured from K2-kab1c-eval (2,850 utterances in 1,536 s of job wall). TAE-dump adds ~17 GPU-min; it was already
queued. The actual seconds will be in `px_costs.json`.

Expected order (the worker picks the first runnable entry in queue order):
1. KC-eval, then GKC → AGKC (CPU, waits for the probes) → KC-costs.
2. TAE-dump → TAE2-fit.
3. PX-rebind-kab → PX-kab-eval → … → PX-ta-eval.
4. The three full gates. Each waits for its detached probe file; the Kabyle scoring of ~8,000 files is ≈ 80 CPU-min.
5. The selectors.

## 4. Decision table: outcome → what the queue does

| PX-kab-fullgate (KC first, then K2) | PX-k1-fullgate | PX-ta-fullgate (TAE first, then B11) | queue action |
|---|---|---|---|
| PASS (KC or K2) | FAIL | PASS (TAE or B11) | PX-sel-kab and PX-sel-ta are PASS → **CUM3-prep runs** → seqR → joint → seqN (train → per-arm EOS refit if TAE was selected → eval) → three readouts, each a full gate with `--prior ta:ta_orig --prior kab:kab_orig` → CUM3-costs. ≈ 4.4–5.4 GPU-h. |
| PASS | not FAIL | any | PX-sel-kab = REFERENCE_SANITY_FAILED (FAIL): the instrument did not reproduce the known-bad result, so nothing unlocks. |
| INCONCLUSIVE / FAIL for both KC and K2 | any | any | PX-sel-kab = NO_CANDIDATE_PASSED. Kabyle stays blocked, with the dimension tables in `regression/night/adapt_gate_PX-kab-eval-*.{txt,json}`. No training is queued automatically. A FAIL with adequate n (e.g. ðˤ\|ð medial lo > 0) is a REAL_EFFECT and calls for an owner decision on a fix. A dimension that stays INCONCLUSIVE at the extended n (e.g. frames −8 %) is reported as unresolvable at feasible n. |
| any | any | INCONCLUSIVE / FAIL for both | PX-sel-ta = NO_CANDIDATE_PASSED. Tamil stays blocked. Empty outputs that FAIL on the extended set count as a REAL_EFFECT (EOS, or prompt-echo on single words). |
| TAE-dump or TAE2-fit fails | — | — | PX-rebind-ta binds B11 only. PX-ta-eval runs without lora4000eh. The gate decides on B11 (the first choice is absent, so INCONCLUSIVE, then fallback). |
| Any eval job FAILED (rc ≠ 0, timeout) | | | Its probes, gate and selector receive no data. The selector gives PREFLIGHT_FAILED or NO_CANDIDATE_PASSED. Nothing unlocks. |

Any PASS carries the flags `leakage_evaluator_uncalibrated` and `contrast_original_languages_not_measured`. If a
cumulative run is later unlocked, it is unlocked **under those limitations**: leakage is only "not detected (lower
bound)", and the contrasts of the 23 original languages are not measured.

## 5. Old chains

`CUM-*` and `CUM2-*` are untouched and will never unlock (AGK2 FAIL, AGTA-select INCONCLUSIVE). `TAE-fit`, `TAE-eval`,
`TAE-gate` and `TAE-fullgate` are untouched and dead (see §0). `TAE-dump` will run and feed `TAE2-fit`.

## 6. CUM3: built, checked and appended (291 entries; prefix verified; copy before: `regression/cumulative3/queue_before_append_cum3.json`)

All files are new: `regression/cumulative3/` and `run/cum_tk3/`. `CUM-*`, `CUM2-*` and their scripts are untouched.

- **`mk_cum3.py`** (a copy of mk_cum2) builds three arm plans.
  - Training roles are **byte-identical to CUM2's** (asserted), including the same 700 Tamil rehearsal rows.
  - Evaluation roles are a pre-declared subset of the extended sets, 1,021 items × seeds 11/12:
    - Tamil: the original 190 + the new short 50 + the matched long 30;
    - Kabyle: the original first-120 per role + all 276 other h items;
    - replay: the original 120.
  - The union manifest adds no speaker across sources, so every item keeps its PX prompt.
  - **Limitation:** the ðˤ|ð medial cell of the cumulative arms keeps the original n.
- **`cum3_jobs.sh`** (a copy of cum2_jobs.sh):
  - prep requires `regression/power_x/selection_{ta,kab}.json` = PASS from the current PX gates and both PX-sel jobs
    PASS. It merges **B11 lora4000** (never the refitted head) into `run/cum_tk3/models/ta_lora4000_B11`, re-checks
    rows, and writes `run/cum_tk3/selection.json` with the gate flags ("unlocked under those limitations").
  - train uses the selected Kabyle recipe on the same data (run/kab1c): `train_r1.py` for K2, or `train_r1_twin.py`
    with `h:ħ`, w 5e-4, margin 6.0 for KC.
  - eosdump and eosfit run only if the Tamil selection is `lora4000eh`. They apply the same TAE procedure to each
    cumulative model (copies `eos_dump_cum3.py` with the model dir from env, and `make_delta_cum3.py` with the arm
    delta). Otherwise they are no-op COMPLETE.
  - eval: base + arm.
  - readout: `combine3.py`. base, `ta_orig` (the selected Tamil model) and `kab_orig` (the selected Kabyle model) come
    from PX-ta-eval / PX-kab-eval. It is followed by preservation → STIT → probes → **full gate with
    `--prior ta:ta_orig --prior kab:kab_orig`** → `regression/night/adapt_gate_cum3_<arm>.*`.
  - costs3 / cum3_summary write `regression/night/acquisition_costs3.*` (actual GPU job walls per arm).
  - The frozen hashes in `CUM3_FROZEN_sha256.txt` are re-checked by every stage.
- **CPU checks before appending (all passed)** (`run/cum_tk3/dry/`, `regression/cumulative3/smoke/`, `run_dry3.out`):
  - merge of B11;
  - check_rows: the same 88 inherited unresolved training rows as CUM2, no evaluation-row problem;
  - STIT preflight: WARNING, rc 0 (inherited warnings + "ta only in validation" for seqN, as expected);
  - `--dry-run --device cpu` DRY_RUN_OK with step-0 parity 0.0 and restoration PASS for seqR with the twin trainer on
    merged B11, joint with the twin trainer, seqN with train_r1, and joint with train_r1;
  - a 1-item CPU generation with the seqR dry delta: COMPLETE;
  - the EOS-refit path end to end (2-item dump → fit → arm + head delta → 1-item generation): COMPLETE. The 2-item head
    is degenerate (bias +9.5, immediate stop), as expected from 2 items: this checks only the plumbing;
  - failure paths by hand: prep without selections, and train / readout without selection.json, give PREFLIGHT_FAILED
    with no GPU.
- **Entries:**
  - `CUM3-prep` (deps PX-sel-ta + PX-sel-kab, allow `["PASS"]`);
  - per arm `train → eosdump → eosfit → eval`. joint and seqN start after the previous arm's evaluation, with any
    terminal status allowed plus the in-job selection check, as in CUM2;
  - `CUM3-{seqR,joint,seqN}-readout` (status = gate verdict);
  - `CUM3-costs`.
- **Estimated GPU:**

  | part | estimate |
  |---|---|
  | training | seqR ~40–45 min, joint (8,000 steps) ~70–80 min, seqN ~40 min |
  | evaluations | ~37 min × 3 |
  | EOS dumps (only if TAE is selected) | ~17 min × 3 |
  | total | **≈ 4.4 GPU-h (K2 / KC with B11) to ≈ 5.3 GPU-h (with TAE)** |

  The upper end is slightly over the ~5 GPU-h target.

NOT VERIFIED: `combine3.py`, `cum3_summary.py` and `costs3.py` were not run end to end (no PX or arm data exists yet).
They are string-level copies of CUM2 scripts that were themselves only smoke-tested.

## 7. NOT VERIFIED / limitations

- No extended generation has run yet. Every power number in §1–2 is a projection from the existing intervals. The
  GPU-h figures are estimates.
- The Tamil speaker × length confound remains: the short items come from 2 speakers. The per-stratum readout is
  descriptive.
- The Kabyle probe interval combines two unpaired item-bootstrap intervals (conservative). The Tamil probe interval
  treats tokens as independent (anti-conservative). Both are unchanged parts of the frozen rule.
- frames_rel_replay is likely to stay INCONCLUSIVE for K2/KC at any feasible n, unless the effect is smaller on the new
  replay rows. If it does, the Kabyle gate stays INCONCLUSIVE and CUM3 never unlocks, which is correct under the frozen
  rule.
- The prompt-echo reading of the *pˈinnʌr* items, and any TAE effect, are not verified.
- Leakage remains only "not detected (lower bound)". The 23 original languages' contrasts are not measured.
- No listening.

## 8. Files (worker B, all new)

- `regression/power_x/`:
  - code and frozen inputs: `mk_px.py`, `mk_px_audit.json`, `px_rebind.py`, `px_jobs.sh`, `mk_px_entries.py`,
    `entries_px.json`, `PREREG_20261204.md`, `PX_FROZEN_sha256.txt`, `queue_before_append_px.json`;
  - checks: `realcheck/`, `smoke/`, `smoke_refused_v1/` (the refused first smoke), `stit_{kab1c_x,kab1b_x,ta3_x}/`,
    `test_rebind/`, `test_jobs/`.
- `run/kab1c_x/`, `run/kab1b_x/`, `run/ta3_x/` (plans and manifests).
- `regression/cumulative3/`: `mk_cum3.py`, `cum3_jobs.sh`, `combine3.py` (+ `mk_combine3.py`), `costs3.py`,
  `cum3_summary.py`, `eos_dump_cum3.py`, `make_delta_cum3.py`, `mk_entries3.py`, `entries_cum3.json`,
  `CUM3_FROZEN_sha256.txt`, `run_dry3.sh` / `.out`, `smoke/`, `test_pf/`, `queue_before_append_cum3.json`.
- `run/cum_tk3/`: `{seqR,seqN,joint}/{plan,train,eval}`, `build_summary.json`, `dry/`, and
  `models/ta_lora4000_B11` (the merged research copy).
- `data/kab_raw/wav_px/` (405 extracted CV test clips).
- Outputs to come:
  - `regression/night/adapt_gate_PX-*.{json,txt}`, `regression/night/probes_PX-*.json`;
  - `regression/power_x/selection_{kab,ta}.json`, `regression/power_x/px_costs.json`.
