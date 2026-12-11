# Evaluation recovery after the prompt/target contract audit — 2026-12-03 night

Scope: re-establish, with contract-clean voice prompts, the evaluation conclusions that the audit
(`contract_audit.md`, section 1c) found were measured with overlapping prompt/target (reference leakage).
GPU work is queued only (worker A lane 2), CPU work was done on the hosts. Nothing on the Mac except this note.
**Status when written: jobs queued, NO RESULTS YET. Every verdict below is NOT VERIFIED until the jobs finish.**
Evidence will be recogniser-only (wav2vec2-xlsr-53-espeak phone recogniser, STIT energy estimates, WavLM-SV);
no listening.

## 1. Design

Matched A/B per conclusion: same systems, same items, same target audio and target text, same generation seeds;
the ONLY difference is the voice prompt:

| item kind | target / text | (i) overlap prompt | (ii) clean prompt |
|---|---|---|---|
| reader rows (de es fr it nl pl pt; speaker ids) | original recording, original IPA | the ORIGINAL `mls23prompt/proc` prompt (5 s speech window of the target, safe gain) — the exact file the published numbers used | another utterance of the same reader, picked exactly as `assign_prompts` did on `mls23/test` (seed 20261201), same proc recipe (window + gain) |
| self-prompt rows (16 languages incl. cs, en; no speaker ids) | REST of the recording after an inter-word pause; IPA = words after the pause (word times of the backbone training manifest, `mk_replay_split.py` rule) | proc recipe applied to the target part = a speech-active window INSIDE the target (as `prep_proc23.py` built the originals) | START of the recording up to the pause (continuation), proc recipe applied |

Holding the target text fixed is deliberate: comparing the original full-text rows with cut-text rows would confound
the prompt change with a shorter, different target. The published-condition numbers on the same items are given for
reference (section 4).

Estimate: difference-in-differences DiD = (X − Y | clean) − (X − Y | overlap), X−Y being the gap the conclusion is
about (encoder − teacher, factorized − shuffled, guided − base, ...). 95 % CI from a cluster bootstrap over items
(2000 resamples; both seeds and all systems of an item move together). PER is pooled as sum(edits)/sum(ref phones)
inside each resample, as in the published tables. Verdict (deterministic, in each `results.json`): computed on the
calibrated pool (cs de en es fr it) only — `STANDS` if the DiD CI lies within ±0.02, `CHANGED` if it excludes 0 and
|DiD| > 0.02, else `INCONCLUSIVE`; conclusion = CHANGED if any primary pair is CHANGED, STANDS if all are STANDS.
Other languages are reported as exploratory (`exploratory_only` verdict, not conclusion-bearing).
Dimensions, each in its own column with its own DiD/CI (never aggregated): PER per language, first-phone error
(first reference phone not recognised as itself), empty output (no recognised phone), cap hits, STIT `trail_s_est`
(trailing silence) and `near_silent`/`empty`, WavLM-SV cosine (generated vs the real target recording — the same
reference in both conditions), held-out-phone realised rate (holdout conclusions).

## 2. Clean evaluation set (built, CPU, done)

`~/fable-upb-staging/data/eval_clean/` (built on worker B with `regression/eval_recovery/build_eval_clean.py`, copied
host-to-host to worker A; `BUILD.DONE`, `build_audit.json`). Source `data/mls23/test.jsonl`, 666 rows:

- 186 reader rows → independent same-reader prompt (0 dropped).
- 395 self-prompt rows split into continuation (mean target 4.97 s); dropped and counted: 48 with < 6 aligned words,
  37 without a usable pause (end of prompt in 2–5 s, gap ≥ 60 ms, ≥ 1.5 s left). Drops by language: rw 20, tr 17,
  lg 14, ru 10, sw 9, cs 7, et 3, ko 3, sn 1, zu 1, others 0. Word sequence of the alignment equals the row IPA for
  every kept row (checked; mismatches would have been dropped: 0).
- 581 rows kept; `overlap/test.jsonl` and `clean/test.jsonl` are row-identical except `prompt_audio` (asserted).
- Per-conclusion subsets `sets/<SET>/{overlap,clean,preflight}` + `sets/plan.json` (`make_sets.py`).

Calibrated items: cs 22–23, en 30 (continuation), de 28, es 30, fr 25, it 27–28 (independent).

## 3. Queued jobs (worker A, lane 2 `persistent_dgx1b.json`, run dirs `worker-runtime/dgx1b/runs/<id>-<ts>/`)

All independent of each other (a failure blocks nothing but the summary's completeness); each has an in-job preflight
(input files exist; 2 items × all systems generate with a 900 s timeout; the recogniser scores them; on failure
`{"status":"PREFLIGHT_FAILED"}`, exit 0), then overlap and clean generation (`eval_cpe_heldout.py`, unchanged since
12-01), recogniser scoring (`score_recognition.py` + `reaggregate_recognition.py`), `analyse_ab.py extract`
(STIT observe-audio, WavLM-SV) and `report`. Script: `regression/eval_recovery/ab_job.sh`.
Estimates use the measured 1.2 s/utterance of `C3-cpe23-retention-proc-full` on an idle GB10; lane 2 shares the GPU
with the main lane, so wall time may be up to ~1.5× longer (timeouts allow for it).

| id | conclusion re-tested | systems | items × seeds × conds | est. GPU-min | output |
|---|---|---|---|---|---|
| R1a-headline-cal-readers | model-card retention: UPB-23 s1/s2 ≈ teacher PER (0.345/0.344 vs 0.349) — calibrated de es fr it | teacher, UPB-23-seed1, UPB-23-seed2 (bundles) | 110 × 2 × 2 | ~30 | `night/R1a_headline_cal_readers.{txt,json}` |
| R1b-headline-cal-continuation | same, calibrated cs en | same | 52 × 2 × 2 | ~15 | `night/R1b_headline_cal_continuation.*` |
| R2-strict-holdout-g | card: strict-holdout factorized reaches held-out ɡ (0.80 vs teacher 0.82), shuffled does not (0.07) | teacher, N3 strict3 factorized, N3 strict3 shuffled (sha = released `research/strict-holdout-*`) | 77 × 2 × 2 | ~20 | `night/R2g_strict_holdout_g.*` |
| R2-strict-holdout-nj | same, ɲ (0.63 vs 0.77 vs 0.00) | same | 47 × 2 × 2 | ~12 | `night/R2nj_strict_holdout_nj.*` |
| R2-strict-holdout-zh | same, ʒ (0.88 vs 0.89 vs 0.01) | same | 62 × 2 × 2 | ~16 | `night/R2zh_strict_holdout_zh.*` |
| R3-lolo5-heldout-languages | held-out-language transfer (L2 eval): lolo5 factorized s2 vs UPB-23 s1 and vs lolo5 shuffled on es ko pl sn yo | teacher, UPB-23 s1, L2 lolo5 factorized s2, L2 lolo5 shuffled | 60 × 2 × 2 | ~21 | `night/R3_lolo5_heldout_languages.*` |
| R4-g7-guidance-nj | guidance distillation G7: guided g2 raises held-out ɲ (orig. 0.49) over base N5 (0.30) and g0 control (0.31) | teacher, N5 strict3s4, G7 g2, G7b g0 | 47 × 2 × 2 | ~17 | `night/R4_g7_guidance_nj.*` |
| R1c-headline-exploratory | retention claim on the 17 other languages (exploratory only) | teacher, UPB-23 s1/s2 | 129 × 1 (seed 11) × 2 | ~17 | `night/R1c_headline_exploratory.*` |
| R9-eval-recovery-summary | CPU: pooled headline (R1a+R1b calibrated, R1c exploratory) + summary table | — | — | ~1 | `night/R1_headline_pooled.*`, `night/R_summary.{txt,json}` |

Total ≈ 145 GPU-min (+ load/scoring overhead), within the 4 GPU-hour cap. R9 depends on all eight with
`allow_dependency_status` PASS/FAIL/INCONCLUSIVE/FAILED, so it runs whatever happens to the others.
`regression/night/` = `~/fable-upb-staging/regression/night/` on worker A; per-record tables are copied to
`regression/eval_recovery/records_<name>.json`.

Order on lane 2: behind the encoder agent's `E1-enc-overlap-diag` (RUNNING when appended); any E2–E4 appended later
run after these. The lane-2 worker was started with `--max-runtime-s 28800` (~21:28 host time), so it stops taking
new jobs at about 05:28; at the estimates above all R jobs start well before that unless E1 runs for hours.

## 4. Reference: published condition on the same items (existing audio, no GPU)

PER from `C3-cpe23-retention-proc-full` (the run behind the card's 0.349 / 0.345 / 0.344; full text + proc window
prompt), restricted to the recovery items: R1a items teacher 0.130, s1 0.136, s2 0.127; R1b items 0.179 / 0.182 /
0.175; R1c items (seed 11) 0.427 / 0.419 / 0.420. For R1a the overlap arm re-runs exactly these prompts, texts and
seeds, so its levels double as a reproduction check of the original run.

## 5. Conclusions not re-tested, and why

- **nobantu (F2/F4) and the F3 unseen click/lateral evaluations**: all six evaluation languages (lg rw sn sw xh zu)
  are outside the calibrated set, so no re-run could yield a conclusion-bearing verdict; left as affected (100 %
  overlapping prompts), NOT VERIFIED.
- **Non-strict holdout (C3 multi, card table 1)** on `mls23/test` (72 % overlapping): superseded in the card by the
  strict table (R2); not re-run for budget. NOT VERIFIED.
- **lolo5 other seeds / Q2–Q3 row-dose variants, N4/N5 strict seeds, G4–G6/H1**: same mechanism as the re-tested
  representatives; not re-run.
- **G7 training side**: G7 encoders were trained on rollouts generated with window prompts plus overlapping replay;
  that is a training-data issue (handled by the encoder agent's `enc_cond` work), not measurable by an eval A/B.
- **Short-utterance / EOS studies**: outside the persistent ledgers, so the audit did not map their prompts; whether
  they overlapped is NOT VERIFIED and they were not re-tested.
- **B3/B8 ta2 replay preservation**: already being re-run on `run/ta3` by worker B's own chain (B9/B10); not duplicated.

## 6. Results

Verified while writing (22:15 CET): R1a started 21:49 on lane 2 (E1 had finished with FAIL), in-job preflight
`PREFLIGHT_OK` on GPU, overlap arm scored: PER teacher 0.130, s1 0.136, s2 0.127 on 660 records — identical to the
published run on the same items (section 4), so the overlap arm reproduces the original evaluation exactly.
Measured lane-2 speed under main-lane contention: ~2.1 s/utterance (vs 1.2 idle). Revised wall times: R1a ~52 min,
R1b ~22, R2g ~32, R2nj ~20, R2zh ~26, R3 ~34 (4 systems), R4 ~26 (4 systems), R1c ~27 → all done ≈ 01:50 CET,
each inside its timeout; ~4 h of shared-GPU wall time ≈ 2.5 h of idle-GPU work.

Everything else PENDING. Read `~/fable-upb-staging/regression/night/R_summary.txt` on worker A, then the per-conclusion
`R*.txt` tables.

## 7. NOT VERIFIED / limits

- All verdicts: NOT VERIFIED until the jobs complete; recogniser-only, no listening.
- Continuation rows have shorter targets (≈5 s) than the published rows; the A/B is matched within the cut items, so
  the DiD is valid for them, but their absolute PER is not comparable to the published table.
- The clean reader prompt is a different utterance, i.e. also differs in content and recording session; that is the
  contract, not a confound to remove.
- With small calibrated item counts (R2nj 29 held-out items, R2g cs 5) and realised rates near 0 or 1, the ±0.02
  STANDS band is hard to reach: expect INCONCLUSIVE where the data cannot decide; a CI of [0, 0] on a saturated rate
  yields STANDS by the rule even with few items (check `items`).
- WavLM-SV similarity is an uncalibrated proxy (cosines ~0.93–0.98 in the smoke); STIT silence values are energy
  estimates.
- CPU smoke (exactly `ab_job.sh`, `SMOKE=1 DEVICE=cpu`, R2nj and R1b, 2 items, 1 seed) passed end to end with every
  dimension populated; the bootstrap/verdict path was exercised on synthetic records only (2 items < 3 needed).
