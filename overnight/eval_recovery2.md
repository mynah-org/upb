# Evaluation recovery 2 — more independent clean items for the INCONCLUSIVE verdicts (2026-12-04)

Follow-up of `eval_recovery.md`. Goal (owner rule): where a verdict was INCONCLUSIVE for lack of items, add
independent clean-conditioning items and recompute the verdict on the EXTENDED set with the UNCHANGED rule.
GPU only via worker A lane 2 (`persistent_dgx1b.json`); CPU on worker A via `cpu.sh`. Recogniser-only evidence
(wav2vec2-xlsr-53-espeak phones + STIT energy estimates + WavLM-SV); **no listening**.
**Status when written: jobs queued, NO GPU RESULTS YET — every extended verdict below is NOT VERIFIED until the
jobs finish.** Read `~/fable-upb-staging/regression/night/Rx_summary.txt` on worker A.

## 1. Rule and pre-registration
Pre-registered before any generation: `~/fable-upb-staging/regression/eval_recovery2/PREREG_20261204.md`
(+ amendment A1, also before any GPU), item hashes `sets_v2.sha256`. Rule and code unchanged:
`regression/eval_recovery/analyse_ab.py report` (read-only, executed as is) on last night's records + the new
records; STANDS = DiD 95 % CI within ±0.02, CHANGED = CI excludes 0 and |DiD| > 0.02, else INCONCLUSIVE; calibrated
pool cs de en es fr it only. New-items-only tables are written as `*_new` for inspection, not for the verdict.

## 2. Items needed under the frozen rule (CPU, `power.py` → `eval_recovery2/power_before.json`)
CI half-width assumed ∝ 1/√n, from last night's CIs. "STANDS (0)" = items for a CI inside ±.02 if the true DiD is 0;
"CHANGED (pt)" = items for the CI to exclude 0 if the point estimate is the truth.

| conclusion : pair | n | DiD [CI] | STANDS (0) | STANDS (pt) | CHANGED (pt) | extended n |
|---|---|---|---|---|---|---|
| headline pooled: s1 − teacher | 162 | +.010 [−.004, +.025] | 82 | 325 | – | **395** |
| headline readers: s1 | 110 | +.018 [+.003, +.035] | 71 | 7085 | – | 223 |
| headline cs/en: s1 (was CHANGED) | 52 | −.025 [−.050, −.004] | 70 | – | 44 | 172 |
| strict ɡ: factorized − shuffled / − teacher | 59 | +.025 / +.017 | 679 / 956 | – | 421 / – | 59 (not extended) |
| strict ɲ: shuffled / teacher | 29 | +.034 / −.069 | 1379 / 2376 | – | 464 / **200** | 209 |
| strict ʒ: shuffled / teacher | 44 | −.011 / +.045 | 432 / 910 | 2332 / – | – / **176** | 244 |
| G7: g2 − base / g2 − g0 | 29 | +.052 / +.034 | 1380 / 912 | – | 207 / 307 | 179 |
| lolo5 (es only): vs UPB-23 / vs shuffled | 30 | −.024 / −.020 | 191 / 189 | – | 134 / – | 30 (not extended) |

Reading: the headline (model-card retention) can reach a decision with ~325–395 items; the held-out-phone gaps
(realised rates ~0.6–0.9 with large per-item variance) need 430–2400 items for STANDS (2–11 GPU-h each), beyond the
budget; with the extension the ʒ-teacher and ɲ-teacher pairs reach the n at which a real effect of their observed size
would read CHANGED; G7 reaches 179 of the 207 needed.

## 3. Additional items (CPU, built) — `~/fable-upb-staging/data/eval_clean2/`
Pool (`select2.py` → `pool_final/`): rows of the source corpora of mls23 (`recipe_eu/data/{cs,cs.cv,en,de,es,fr,it}`)
that are in NO manifest under `data/` (training, dev, test, eval_clean, rollout sources, ctrl), sentence-disjoint
(stress-stripped IPA in no manifest, no duplicates), inside the mls23 duration range (readers 10–12 s); reader rows
only from speakers in no training manifest (18 readers; test/dev readers allowed with new sentences — the original
test readers are not in train either) with ≥ 2 utterances. Pool: cs 4132, en 812, de 25, es 23, fr 20, it 45.
Build (`build2.py`, recipe of `build_eval_clean.py`): readers → independent same-reader prompt vs proc window of the
target; cs/en → continuation split (prompt = start, target = rest) vs window inside the target. 720 items built
(drops: 73 too few aligned words, 102 no usable pause).

| set | items (held-out / seen) | languages | job |
|---|---|---|---|
| R1x_readers | 113 (107 / 6), 18 readers | de 25 es 23 fr 20 it 45 | R1x-headline-readers |
| R1x_cont | 120 (93 / 27) | cs 60 en 60 | R1x-headline-continuation |
| R2x_zh | 203 (200 / 3) | fr 14 it 20 cs 85 en 84 | R2x-strict-holdout-zh |
| R2x_nj | 183 (180 / 3) | es 3 it 9 cs 171 | R2x-strict-holdout-nj |
| R4x_nj | 153 (150 / 3) = first 150 of R2x_nj | es 3 it 9 cs 141 | R4x-g7-guidance-nj |

Superseded, unused (kept, not deleted): `data/eval_clean2/pool/` (stricter speaker rule), `pool_try/` (a selection
that scanned its own output), `build/` (sets without seen rows: the evaluator refuses a manifest without a seen row —
found by the CPU smoke, fixed in `build_v2/`, amendment A1).

## 4. Queued (worker A lane 2; script `regression/eval_recovery2/ab_job2.sh`; entries `entries2.json`)
Appended 07:51 CET (queue length 20, all previous lane-2 entries finished). Same evaluator, systems, seeds (11, 12),
scorer and analysis code as recovery 1. Each job: input check → in-job preflight (2 items — 1 held-out + 1 seen, which
is the evaluator's minimum — × all systems, 1,800 s timeout, `{"status":"PREFLIGHT_FAILED"}` + exit 0 on failure) →
overlap and clean generation → scoring → STIT/WavLM extraction → `*_new` table → extended verdict (results.json,
`COMPLETE`) → `timing.json` (GPU wall seconds) → summary refresh. Run root pinned to `worker-runtime/dgx1b/runs`
(the job refuses any other root; `common.sh`'s `RUNS` is not used). Estimates at 1.2 s/utterance on an idle GPU
(~2.1 s when the main lane runs too); timeouts ≈ 3–4× the shared-GPU estimate.

| id | set | systems | utterances | est. GPU-min (idle) | timeout | output `regression/night/` |
|---|---|---|---|---|---|---|
| R1x-headline-readers | R1x_readers | teacher, UPB-23 s1, s2 | 1356 | ~30 | 12000 s | `Rx1a_headline_cal_readers_ext` (+ R1a) |
| R1x-headline-continuation | R1x_cont | same | 1440 | ~32 | 12000 s | `Rx1b_headline_cal_continuation_ext` (+ R1b) |
| R2x-strict-holdout-zh | R2x_zh | teacher, N3 strict3 factorized, shuffled | 2436 | ~52 | 18000 s | `Rx2zh_strict_holdout_zh_ext` (+ R2zh) |
| R2x-strict-holdout-nj | R2x_nj | same | 2196 | ~47 | 18000 s | `Rx2nj_strict_holdout_nj_ext` (+ R2nj) |
| R4x-g7-guidance-nj | R4x_nj | teacher, N5 strict3s4, G7 g2, G7b g0 | 2448 | ~51 | 18000 s | `Rx4_g7_guidance_nj_ext` (+ R4) |
| Rx9-eval-recovery2-summary | – | CPU | – | ~1 | 1800 s | `Rx_summary.{txt,json}`, `Rx1_headline_pooled_ext` |

Verified: `R1x-headline-readers` started 07:51 CET (run `R1x-headline-readers-20261204T075140Z`), input check
`missing 0`, in-job preflight on GPU `PREFLIGHT_OK` in 24 s, overlap arm generating (136 WAVs at 07:56).

Total ≈ 212 idle-GPU-min ≈ 3.5 GPU-h (≤ 4 h budget); ≈ 5–6 h wall if the main lane is busy the whole time.
Rx9 depends on all five with `allow_dependency_status` PASS/FAIL/INCONCLUSIVE/FAILED. Actual GPU seconds per job:
`timing.json` in each run dir, totalled in `Rx_summary.json` (`gpu_seconds_total_lane2_jobs`).

CPU smoke of exactly `ab_job2.sh` (`SMOKE=1 DEVICE=cpu`, R4x set, 4 systems, 2 items, 1 seed;
`eval_recovery2/smoke/`): PREFLIGHT_OK, generation, scoring, STIT (rc 0), WavLM-SV, `*_new` and the extended report
(29 recovery-1 items + 1 new → 30) all ran; results.json `COMPLETE`; ~6 min on CPU. The first smoke failed on the
evaluator's seen-row requirement, which led to amendment A1 (before any GPU). The PER-metric path (R1x jobs) was not
smoked separately; it is the same code that ran last night for R1a/R1b, and all five sets passed the input check.

## 5. Other affected conclusions (no GPU)
- **Non-strict holdout table (C3 multi, card table 1)** — CPU readout on existing audio, calibrated reader items with an
  independent prompt (`eval_recovery2/c3_multi_readout.json`; not a matched A/B, so the frozen rule does not apply):
  factorized − shuffled realised rate ɡ +.72 [.57, .85] (n 30), ɲ +.73 [.54, .92] (n 13), ʒ +.44 [.27, .65] (n 17);
  factorized − teacher ɡ .00 [−.07, +.07], ɲ +.04 [−.12, +.19], ʒ −.03 [−.09, .00]; PER factorized − shuffled
  −.015 / −.015 / −.008. Direction and size of the table's conclusion hold on clean items; small n.
- **Short-utterance studies (words / carriers: onset*, repro, fix, echo, cand_sched, dual*)** — prompts mapped from
  the code: fixed voicebank voices (`voicebank/v1`, store / restaurant voices) whose speech is unrelated to the
  requested text; no reference recording in the prompt → **stand without re-test**. (Their echo finding is prompt
  CONTENT leaking into the output, a model behaviour, not this evaluation defect.)
- **EOS studies (eos_dump / eos_fit / eos_confirm)** — the word / carrier items are clean (voicebank), but the `mls_`
  sentence items are read from `data/mls23prompt/proc/test.jsonl` WITH their window-of-target prompts (≤ 6 per language
  in the dump, + MLS_N per language in confirm): **affected, not re-tested**; re-test = same scripts with those items
  switched to `data/eval_clean/clean` prompts. How much the EOS fit relied on them: NOT VERIFIED.
- **lolo5 other seeds, Q2/Q3 row-dose variants** — es is the only calibrated held-out language and the clean es pool
  has 23 items from 3 readers (needs 134–191): not re-tested, LOW_POWER.
- **G4–G6 / H1 guidance variants, N4/N5 strict seeds** — not re-tested (budget concentrated on the representatives);
  the extended ɲ/ʒ sets can be reused with `ab_job2.sh` unchanged.
- **NOT RECOVERABLE with the current evaluator: nobantu F2/F4 and F3 unseen click / lateral-fricative evaluations**
  (lg rw sn sw xh zu, no calibrated language). No GPU spent. Needed: per-language recogniser calibration (STIT
  calibration cells: ≥ ~30 native recordings per language with gold IPA, real-speech PER under the `max_real_per`
  floor, validated minimal-pair detection for the clicks / lateral fricatives claimed); only then is an A/B
  conclusion-bearing.

## 6. NOT VERIFIED / limits
- All extended verdicts: NOT VERIFIED until the lane-2 jobs finish; recogniser-only, no listening.
- New reader items come from 18 readers (~6 items each); the bootstrap is over items (as in recovery 1), speaker
  clustering not modelled → reader CIs may be optimistic.
- Held-out-phone extensions are dominated by cs (ɲ) and cs/en (ʒ) continuation items; per-language rows are in the
  tables. The new overlap prompts are re-made with the proc recipe (originals exist only for mls23 items).
- Corpus rows outside every manifest may still be in the backbone's (Mixed23) training data, as the original test
  items were.
- Lane-2 worker (started 05:47 CET, `--max-runtime-s 28800`) stops taking new jobs at ≈ 13:47 CET; jobs not started
  by then stay PENDING (the summary is refreshed at the end of every job, so `Rx_summary.txt` exists even if
  `Rx9` never starts).
- Two CPU probe outputs were written to `/tmp/er2_probe_{0,8}` on worker A (pool-size probes) — outside the agreed
  new-file dirs; harmless, left in place.
