# Encoder conditioning (overlap) test of UPB-23 — 2026-12-03 night, worker A (`ssh dgx`), lane 2

Question: the released UPB-23 encoders (seed1, seed2) were distilled on `data/mls23/train.jsonl` with 76.9 % of rows
"prompt = first 5 s of the target file" (audit: `contract_audit.md`). Did that teach them to lean on the prompt?
Plan: E1 forward-only diagnostic → E2 clean manifest → E3 matched clean retrain → E4 matched clean-only evaluation.
I added a control retrain (E3b) and its evaluation (E4b) for the confound E2 creates (see E2).

All files on worker A: scripts and logs `~/fable-upb-staging/regression/enc_cond/`, data `~/fable-upb-staging/data/mls23clean/`
and `data/mls23clean_ovlctl/`, checkpoints `~/fable-upb-staging/checkpoints/enc_cond/`, lane-2 runs
`~/upb-remote-evacuation-20261129/worker-runtime/dgx1b/runs/<id>-<timestamp>/`. Nothing existing was modified.

## Queue (lane 2: `coordinator/upb_dual_dgx/queues/persistent_dgx1b.json`)

| id | depends (allowed) | pass / fail statuses | timeout | est. GPU time | state when I left |
|---|---|---|---|---|---|
| E1-enc-overlap-diag | — | OVERLAP_DEPENDENT / NO_EVIDENCE | 50 min | 7 min (measured: 430 s) | **done: FAIL = NO_EVIDENCE** (`E1-enc-overlap-diag-20261203T214223Z`) |
| E3-enc-clean-retrain | E1 (PASS, INCONCLUSIVE, FAIL) | COMPLETE / — | 5 h | 1.2-2 h (released seed1 took 72 min for 6000 steps alone on the GPU) | PENDING |
| E4-enc-clean-eval | E3 (PASS) | COMPLETE / — | 2 h | 30-50 min | PENDING |
| E3b-enc-ovlctl-retrain | E1 (PASS, INCONCLUSIVE, FAIL), E3 (same) | COMPLETE / — | 5 h | 1.2-2 h | PENDING |
| E4b-enc-clean-vs-ovlctl-eval | E3b, E3 (PASS) | COMPLETE / — | 2.5 h | 40-60 min | PENDING |

Gate choice for E3: **FAIL (NO_EVIDENCE) also unlocks the retrain.** A forward pass cannot rule out a training effect; the
causal test is the retrain itself, and E1+E3+E4 is ~2.5-3.5 GPU-hours (< 6 h), the retrain alone < 4 h. E3 does not
run if E1 crashed (FAILED). E4 needs E3 PASS (a checkpoint exists); E4b needs E3b and E3 PASS.

**Scheduling risk (not under my control):** while I was working, another session appended nine eval-recovery jobs
(R1a … R9) to the same lane-2 queue, ahead of my E3-E4b. The worker runs the first eligible PENDING entry in file
order, so E3 starts only after R1a-R1c and R9 finish (timeouts sum to ~7.3 h; real durations unknown). The lane-2
worker was started with `--max-runtime-s 28800` at ~21:28 CET, so it stops taking new jobs at ~05:28 CET. If the R
jobs take ~4 h, E3 starts ~02:15 and E4 ~04:00 (fits); if they take ≥ 5.5 h, E3 or E4 will not be started tonight.
E3b/E4b are queued after E4 deliberately, so they only consume time E4 does not need. Re-run, if needed: restart the
lane-2 worker (same command line) — the PENDING entries are self-contained.

Second risk, noted only: `jobs/common.sh` sets `RUNS=$(ls -dt worker-runtime/*/runs | head -1)`. Now that
`worker-runtime/dgx1b/runs` exists, a main-lane job resolves `latest` correctly only because its own run dir was just
created in `dgx1/runs`; a lane-2 run dir created in the same instant, or a main-lane script that re-sources
`common.sh` later, would look in `dgx1b/runs`. Pending main-lane jobs source it once at start (checked), so the risk
is negligible tonight; `common.sh` was not changed (read-only rule). My lane-2 jobs resolve lane-2 dirs themselves.

## E1 — forward-only diagnostic (RESULT: NO_EVIDENCE under the pre-registered rule; small effect measured)

Script `regression/enc_cond/e1_overlap_diag.py` (rule in its docstring, written and CPU-smoked before the GPU run).
Rows: AFFECTED = 350 split rows (sp16: 160 training + 160 held-out dev/test; nl/pl self-prompt: 20 + 10), CONTROL =
135 reader rows of de es fr it pt nl pl (70 training + 65 held-out). Conditions on AFFECTED rows: C (prompt = start,
target = rest, text = rest), O (prompt = first 5 s of that same target; target and text identical → exactly paired),
F (as trained: prompt = head of the full file, target = full file). CONTROL: I (the trainer's own independent mate)
vs O. Models: backbone token table (teacher), UPB-23 seed1, seed2. Target trimmed as in training. "cov" = target
frames < 5 s into the (untrimmed) target file.

Rule (pre-registered): C1 relative z_mse gap R = (z_clean − z_O)/z_O > 10 % with CI > 0, and exceeding the control's R by
> 10 points (CI > 0); C2 relative drop in encoder-vs-teacher text sensitivity in covered frames Q > 10 % with CI > 0
and beyond control by > 10 points; OVERLAP_DEPENDENT if C1 or C2 for both seeds.

| | seed1 | seed2 |
|---|---|---|
| C1 R affected | +6.7 % [+4.7, +8.8] | +7.0 % [+4.8, +9.1] |
| C1 R control | +0.5 % | +0.7 % |
| C1 affected − control | +6.2 pts [+3.9, +8.4] | +6.3 pts [+4.0, +8.6] |
| C2 Q affected | +6.7 % [+5.9, +7.5] | +6.6 % [+5.8, +7.4] |
| C2 Q control | +0.8 % | +0.6 % |
| C2 affected − control | +5.9 pts [+5.1, +6.7] | +5.9 pts [+5.1, +6.8] |

Status: **NO_EVIDENCE** (neither criterion reaches the 10 % margin), queue status FAIL.
Reading (descriptive, not a decision): both seeds show a small, consistent, overlap-specific dependence — on the
affected languages they match the teacher ~7 % better under the overlapping conditioning they were trained on, and in
the first 5 s their text sensitivity relative to the teacher falls ~6-7 % more under overlap; on the reader-language
control both effects are ≤ 1 %. All CIs exclude 0, but the effect is below the margin I fixed beforehand.
Bigger effects are in the frozen teacher itself (descriptive, sp16 all rows): flow loss 0.330 (C) → 0.274 (O);
text sensitivity in covered frames −23 % under O (control −3 %); flow-loss rise with a wrong transcript in covered
frames 0.115 (C) → 0.082 (O) for the teacher and 0.103 → 0.067 for seed1. I.e. an overlapping prompt makes the
backbone partly copy instead of read the text, and the encoder trained there shows slightly more of it.
Caveat: AFFECTED targets are the rests (short, mostly entirely "covered"), CONTROL targets full files (~40 % covered),
and AFFECTED clean prompts come from the same recording, CONTROL ones from another utterance; C2 uses covered frames
only, C1 all frames. Numbers: `dgx1b/runs/E1-enc-overlap-diag-20261203T214223Z/results.json` (+ per-row `e1_rows.json`).

## E2 — clean training manifest (CPU, done, PASS)

`regression/enc_cond/build_clean_mls23.py` (generalises `mk_replay_split.py`; same split rule: last word of the prompt
ends in [2, 5] s, pause ≥ 60 ms, ≥ 2 prompt and ≥ 3 target words, ≥ 1.5 s of target, widest pause, 0.1 s margin).
Word times: `data_N/train_ipa.jsonl` on dgx2, extracted for the 9,925 mls23 paths and copied host-to-host
(`regression/enc_cond/words_mls23.jsonl`, sha256 checked). Transcript cut = the manifest's own IPA words after the
pause (the manifest IPA matches the aligned words word-for-word in all 7,596 self-prompt rows). Reader rows unchanged.
Output `data/mls23clean/{train,dev,test}.jsonl`, wavs `data/mls23clean/wav/{prompt,target}/`, audit
`clean_split_audit.json`; check `regression/enc_cond/e2_check.json` (`check_clean_mls23.py`).

| split | rows orig → kept | split | dropped (<6 aligned words / no pause) | hours orig → kept |
|---|---|---|---|---|
| train | 8,718 → 7,612 | 5,602 | 584 / 522 | 21.08 → 14.11 |
| dev | 541 → 464 | 331 | 41 / 36 | 1.33 → 0.89 |
| test | 666 → 581 | 395 | 48 / 37 | 1.62 → 1.12 |

Per language (train rows kept/orig, hours kept/orig): am 386/400 0.60/1.02; cs 274/400 0.31/0.69; en 396/400
0.56/0.96; et 356/400 0.44/0.82; ha 396/400 0.61/1.03; hi 397/400 0.58/0.99; ko 386/400 0.64/1.07; lg 259/400 0.28/0.70;
ru 284/400 0.32/0.70; rw 154/400 0.15/0.59; sn 382/400 0.63/1.07; sw 296/400 0.29/0.67; tr 214/400 0.27/0.66; xh 370/400
0.60/1.03; yo 395/400 0.64/1.09; zu 176/206 0.32/0.58; nl 389/400 0.91/1.09; pl 390/400 0.71/1.06; de es fr it pt
unchanged (393, 398, 390, 400, 131 rows; 1.20, 1.22, 1.20, 1.23, 0.40 h).

Checks: contract class of every row — train 5,602 continuation + 2,010 independent, 0 overlapping, 0 problems
(prompt + target ≤ source duration, distinct files, target ≥ 1.5 s). Trainer's own dry run (`train_cpe_distill.py
--dry-run`, exact released recipe, CPU, 12/3 rows per language): DRY_RUN_OK (`smoke/e2_dryrun.log`; 51 smoke rows
dropped for lack of a same-speaker mate — an artefact of the 12-row subsets of reader languages; the full manifest
keeps every reader row). STIT: the lab copy (`~/stit-integration`) has no prompt/target contract command
(`capabilities --search contract|prompt`), so the contract check is my own script — NOT a STIT check.

**Confounds of the clean retrain (why E3b exists):** affected languages lose 33 % of their hours overall (rw −74 %,
tr −60 %, lg −60 %, sw −56 %; en/ha/yo ≈ −42 %), so the language mix shifts toward de/es/fr/it/pt; utterance starts are
no longer targets; and 6 rare training segments disappear from the corpus that builds the atomic vocabulary
(d͡ʒʲ, pʼ, ŋ̩, ˈeːʰ, ˈœː, ˌr̩; 1-2 occurrences each). E3b (`data/mls23clean_ovlctl`) keeps exactly the same rows, targets,
transcripts and hours as `mls23clean` and only puts back the overlap (split rows: prompt = head of their own rest
target), so clean − ovlctl isolates the conditioning.

## E3 / E3b — matched retrains (queued)

`regression/enc_cond/jobs/e3.sh` (TAG=clean | ovlctl): exact training stage of `jobs/cpe23_all.sh` used for the released
seed1 (queue entry C3-cpe23-full-factorized, run 20261201T143253Z: UPB_TRIM_SILENCE=0.10,0.15, contextual_factorized,
6000 steps, batch 8, lr 5e-4, warmup 100, d_enc 256, lang dropout 0.4, distill layers 4,12, w z/layers/flow/eos =
1/0.5/0.25/0.1, seed 20261201, eval seed 424242, eval every 500, frozen Mixed23 `hf_v3`). In-job preflight: refuses an
existing checkpoint dir, checks manifests and the contract (clean: no row prompts with its own file; ovlctl: exactly the
split rows do), runs the trainer's 4-step dry run (timeout 20 min); any failure writes `PREFLIGHT_FAILED` and exits 0.
Checkpoints: `checkpoints/enc_cond/UPB-23-{clean,ovlctl}-seed1-<run id>/` (made read-only). Same seed but a different
row count, so the batch order is not identical to the released run (unavoidable).

## E4 / E4b — matched evaluation (queued)

`regression/enc_cond/jobs/e4.sh` → `eval_cpe_heldout.py` exactly as the released seed1's retention probe (holdout k /
neighbour t, `--probe --allow-shared-readers`, max 184 items per role, seeds 11 and 12, n-bins 4006) on
`data/mls23clean/test.jsonl` only (split rows: prompt = start, target = rest; reader rows: independent same-speaker
prompt via `assign_prompts`), one run generating teacher, released seed1, clean retrain (and the overlap-control
retrain in E4b) → same items and seeds; `score_recognition.py` (wav2vec2-xlsr-53 espeak), `reaggregate_recognition.py`,
`preservation.py`; then `regression/enc_cond/e4_analyze.py`: per language and pooled, PER, first-phone error (first
reference phone not matched in the minimum-edit alignment), empties, cap hits, frames, voice_cos (log-mel statistics
vs the real target; coarse proxy), paired deltas clean − seed1, seed1 − teacher, clean − teacher (E4b also clean −
ovlctl, ovlctl − seed1) with 95 % item-cluster bootstrap CIs; calibrated cs de en es fr it in a separate block, others
"exploratory, does not decide"; no aggregate score; the analysis also lists any evaluated item whose prompt is its own
target (must be 0). Outputs: `~/fable-upb-staging/regression/night/E4_clean_retrain.{txt,json}` and
`E4b_clean_vs_ovlctl.{txt,json}` (both refuse to overwrite).

How to read tomorrow: a training effect of the overlap would show as clean − ovlctl < 0 on calibrated PER /
first-phone error (E4b). clean − seed1 (E4) mixes the conditioning with the 33 % data loss; read it only together
with E4b. Calibrated languages in this test set are de es fr it (unaffected readers; their prompts are independent in
every arm) and cs, en (affected, split rows) — so the calibrated evidence on an affected language rests on cs and en.

## Smoke tests (CPU, `CUDA_VISIBLE_DEVICES=""`)

- E1: script on 8 rows, CPU (`regression/enc_cond/smoke/e1.log`): ran end to end, INCONCLUSIVE as expected for 8 rows.
- E3: trainer dry run with the exact recipe on the clean smoke manifests: DRY_RUN_OK. The job's own GPU preflight was
  not run tonight (it runs in-job).
- E4: full `e4.sh` path on CPU (2 items per role, dry-run checkpoint standing in for both retrains, fake lane-2 run dirs
  via `L2_RUNS`, output to `smoke/E4_smoke.*`): COMPLETE end to end in 21 min — generation of 4 systems × 2 seeds,
  recogniser scoring, preservation, analysis table with all columns incl. dCond, contract violations 0 (the 2-step
  dry-run encoder gives PER > 1, as expected; the numbers mean nothing).
- At 22:11 CET: E1 FAIL (NO_EVIDENCE) finished 21:49; R1a (other session) RUNNING since 21:49; my four entries PENDING.
- E4 preflight path (no E3 run): writes `{"status":"PREFLIGHT_FAILED","stage":"no_e3_run"}`, rc 0 — checked.

## Verified / NOT VERIFIED

- VERIFIED: E1 started (RUNNING, files in its run dir), finished in 430 s with NO_EVIDENCE; E3/E4/E3b/E4b appended
  (PENDING); E2 manifests and checks as above.
- NOT VERIFIED: that E3, E4, E3b, E4b start tonight (queued behind another session's R1a-R9; worker stops taking jobs
  at ~05:28 CET); any E3/E4 result; the in-job GPU preflight of E3; GPU memory of E3 alongside main-lane jobs (the
  released run used little; not measured tonight).
- Not done: a second seed of the retrain; listening; recogniser calibration beyond cs de en es fr it.
