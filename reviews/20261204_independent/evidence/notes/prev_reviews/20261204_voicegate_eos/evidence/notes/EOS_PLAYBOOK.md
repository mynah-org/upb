# EOS playbook: what to do when a model stops too early, too late or never

Private working guide (lab paths included). It records the procedure that fixed stopping twice: on the 21-language
model in November 2026 (procedure "D1", release candidate R2h) and on Mixed23 / UPB-23 on 2026-12-03. Use it before
inventing a new fix. The public, path-free account of the first case is in the STIT repository
(`docs/case-study-eos-recovery.md`, `docs/case-study-eos-supervision.md`).

## 1. Symptoms and what they usually are

| symptom | usual cause | NOT fixed by |
|---|---|---|
| output runs to the frame cap, or seconds of trailing silence | EOS head fires late on this backbone's own free-running states | corrected EOS targets in the data alone (measured: cap rate did not move) |
| empty output or stop after a few frames on short text | EOS head fires early at the start (worse with a feature encoder: 53 % of isolated words empty) | higher guidance alone |
| speech stops before the last word | head fires on an internal pause | — |
| training on new data adds long lead / trail silence everywhere | training targets carry untrimmed silence (data contract), not the head | head refit (fix the data: `UPB_TRIM_SILENCE=0.10,0.15`) |
| the voice prompt is continued or echoed at the start | prompt cut mid-speech, guidance | head refit (use prompt preparation) |
| wrong first phone | guidance 3 in the first frames | head refit |

Rule: **measure stopping separately from content**. A long output with correct content is an EOS problem; do not read
it through PER.

## 2. Why a head refit works

The EOS decision is a linear head (`flow_lm.out_eos`, 1,025 parameters) on the guidance-combined backbone state,
thresholded at −1. Any training that moves the backbone (new languages, adapters) leaves the head fitted to states
the model no longer produces in free running. The backbone state still separates "speaking" from "done": refitting
only the head on the model's OWN free-running states recovers stopping without changing one acoustic weight.

Consequences:
- A refitted head belongs to one backbone state. After further backbone training it must be refitted again; a
  refitted checkpoint is never a training parent (the trainer would retrain the head and the optimizer state would be
  stale). Train from the raw parent, refit the candidate at the end.
- The fit must contain the regimes that will be served: guidance values, a guidance schedule if used, the feature
  encoder if used, short and long utterances. A head fitted at guidance 2 on sentences says nothing about words at
  guidance 3.

## 3. Procedure

1. **Dump trajectories** with the head SILENCED past the expected length, so that frames after the true end exist
   also for items that would have stopped early. Save the state the head reads at every step and the original logit.
   Items: isolated words, words in carriers, short sentences, normal sentences in every language; every served
   regime; every system that shares the backbone. Split fit / eval by ITEM, not by generation.
   Tool: `regression/short_utterance_20261202/eos_dump.py` (job `jobs/eos_dump.sh`), worker A.
2. **Label from the audio**, conservatively: content end = time of the last reference phone; accept only if that
   phone is aligned, the phone error up to that time is < .5 and the energy end is not earlier by more than 0.5 s.
   Frames up to end − 0.1 s = keep going; frames from end + 0.3 s = should have stopped; nothing in between.
   Rejected items are counted, never used as positives. Labels depend on the recogniser: outside its calibrated
   languages fewer items survive.
3. **Fit** with the existing tool, unchanged: `eos_head_refit.py fit` (logistic regression with L2 towards the
   existing head, item-balanced, bias chosen so that the production rule fires early on at most 2 % of fit items).
   Wrapper: `regression/short_utterance_20261202/eos_fit.py DUMP/eos OUT`.
4. **Offline replay** on the eval items (same wrapper): first threshold crossing relative to the content end, old vs
   new head: early (> 0.1 s before), late (> 0.6 s after or never). Cheap, CPU. It is a screening step, NOT a result:
   after a different stop the trajectory would differ.
5. **Free-running confirmation** on items in neither the fit nor the replay, matched seeds and prompts, head replaced
   in memory: empty, last phone not reached, trailing silence, cap, duration, phone error; paired against the current
   serving setting with a bootstrap over items. Tools: `eos_confirm.py`, `eos_confirm_an.py` (job `jobs/eos_confirm.sh`).
6. **Preservation**: normal sentences in every language at larger n (env `MLS_N`, `SEEDS`), and the echo study on the
   short-sentence set with every guidance setting that the new head makes usable (`cand_refit.py`).
7. **Only then** propose the head for a release candidate. Publishing changes weights: owner GO, new tag, old tags
   untouched.

Budget of the 2026-12-03 run: dump 70 GPU-min (1,242 trajectories; the recogniser on CPU is the bottleneck), fit and
replay 2 CPU-min, confirmation 36 GPU-min.

## 4. Results on record

| model | before | after | notes |
|---|---|---|---|
| 21-language release candidate (D1, Nov 2026) | caps on the raw parent (.29 on one evaluation set; the public STIT case study reports .196 / .149 African and .042 / .018 European clone on the final sets) | 0 caps, .01–.02 s wasted | fitted on natural trajectories, guidance 2, sentences; use the case-study numbers when citing |
| Mixed23, normal sentences (2026-12-03) | trailing silence > 0.6 s 43 %, mean 5.3 s | 0 %, 3.4 s | refit, guidance 2, no floor |
| UPB-23, isolated words | empty 53 % (13 % with `SHORT_SAFE`) | 3 % | refit, guidance 2 or schedule, no floor |
| both, 65 held-out items | early 8 %, late 17 % (offline) | 2 %, 0 % | per regime the same |

Open on the Mixed23 refit: possible early stop on Mixed23 normal sentences at guidance 2 (5 vs 2 of 42, recogniser
flag; job `A2-eos-confirm-sentences23`), echo with guidance 2 (`cand_refit`). Files: `regression/eos_refit_mixed23/` on
worker A. Not adopted, nothing published.

## 5. Mistakes already made (do not repeat)

- Selecting a bias / threshold on a grid without recording the grid (the "−2.75 / −2.8" lesson of D1).
- Counting only produced wav files: a missing output is a failure in the denominator.
- Judging truncation from an earlier stop alone: needs lost content (ASR / phone evidence).
- Treating a frame floor or a higher guidance as the fix: they hide early stops, cost onsets (guidance 3 → wrong
  first phone in 45–50 % of utterance-initial positions) and do nothing for late stops.
- Fitting and evaluating on overlapping texts or voices.
- Reading a "late stop" as babble without checking the audio: on Mixed23 the tail is silence.
- Training from a refitted checkpoint.
- EOS-loss weighting on padded frames (one external package supervised 8.5 padding positives per real boundary).

## 6. Where the pieces are

- 21-language tools: `~/frankenstein-lab/code-*/labs/phoneme_tts/{eos_head_refit,eos_probe,eos_analysis,eos_supervision,
  eos_target_fix,eos_head_drift}.py`; runs under `~/frankenstein-lab/phon/v3_060/eos_*`; diagnosis in
  `.work/reviews/2026-11-28_g4_mixed21-diagnosis-and-ft-strategy.md` (section 3.1); gates in `.work/RUNBOOK.md`.
- Mixed23 / UPB tools: worker A `~/fable-upb-staging/regression/short_utterance_20261202/{eos_dump,eos_fit,eos_confirm,
  eos_confirm_an,cand_refit}.py`, jobs `~/fable-upb-staging/jobs/eos_{dump,confirm}.sh`.
- STIT: `stit eos-margin`, `stit eos-fix` (target proposals), `stit eos-positives`, `stit regress` (gates: empty,
  premature end, long trail, cap). The trajectory labelling and the refit wrapper are candidates to move into STIT.
- Dated results: `NEXT.md`, entries "A1 RESULT".


## 7. After every backbone adaptation (added 2026-12-04; sections above unchanged)

Source: `overnight/tamil_empty_eos.md`, `overnight/adapt_gate_and_cumulative.md`. Evidence: recogniser, frame counts,
EOS logits, energy; Tamil recogniser and probes uncalibrated for this use (EXPLORATORY); no listening.

- **The head is frozen, its inputs are not.** `train_r1.py` trains only the LoRA factors and the text table; `out_eos`
  is not trainable and is in no saved delta (97 tensors, none `out_eos`). The adapted model uses Mixed23's head on
  states the adapter moved (`--w-eos 0.1` only moves the backbone states the head reads). "Keep the original head" is
  therefore not a repair option: it is already the original head.
- **Symptom:** 1–3-frame (empty) outputs on SHORT items only, never on base. Tamil corrected adapters: lora500 18,
  lora1500 5, lora2500 4, lora4000 6 pairs of 620; lora4000 items ≤ 16 ref phones 6 / 46, > 16 phones 0 / 366 (speaker
  and length confounded). EOS logit: base ≤ −6.6 in steps 0–3; failing adapted items show a one- or two-step **spike at
  frame 1–2** (up to +13), then ≈ −9; suppressing the first 5, 10 or 20 frames gives identical outputs (transient
  spike). The adapters also stop earlier everywhere (trailing silence −.40 vs base in the full gate).
- **Two causes, separate them before repairing** (pre-registered test, `regression/ta_eos/eos_early_gen.py`, rule sha
  `7b52973a…`): 5 / 8 failing outputs recovered under suppression → INCONCLUSIVE (≥ 70 % needed). Two-word items 5 / 5
  recovered (head calibration: early false positive); one-word *pˈinnʌr* items did not (base itself echoes the prompt
  text there: short-text / prompt-echo regime of §1, not a threshold problem). A refit can address the first only.
- **Mandatory check (from now on):** before the adaptation gate, generate a SHORT-utterance stratum (items ≤ N phones,
  N = 16 by default; many speakers), paired against the base on matched items and seeds: empty (≤ 2 frames / near-zero
  active speech), last reference phone not reached, cap, trailing silence; log the EOS logit of the first 3 steps;
  report prompt-echo items apart. A missing stratum or measure is INCONCLUSIVE, never PASS. STIT equivalent: `stit
  regress --adaptation backbone --eos-short-phones 16 --eos-content-langs cs,de,en,es,fr,it`
  (`case:post-adaptation-eos-short-utterances`; integration branch, not pushed).
- **Refit candidate (pending):** §3 procedure on the ADAPTED model's own trajectories (B11 lora4000 merged, cfg 2,
  playbook items minus plan rows + 100 Tamil train rows), head delta added to the adapter delta, re-gated with the frozen
  full gate. Chain TAE-dump → TAE-fit → TAE-eval → TAE-gate → TAE-fullgate on worker B (≈ 40 GPU-min), queued after the
  KC chain. **Result PENDING.** Expectation stated before the run: it can fix the two-word early stops, not the one-word
  prompt-echo items (3 of lora4000's 6 empty pairs = .005 may keep the dimension open). The refitted head is never a
  training parent; refit again after any further backbone training (cumulative stages included).
- Files: worker B `regression/ta_eos/` (characterise, decisive test `cpu_short/`, `refit/` scripts and
  `entries_tae.json`; GPU version of the decisive test `run_job.sh`, not queued).

## 8. Guidance results on record: A8 / A9 (pointers; added 2026-12-04)

- **A7 / A8 two-branch rule** (`NEXT.md` ~line 330): z = z_voice + s · (z_text+voice − z_voice), s = 3 — with the
  voice-only branch as baseline, text strength 3 removes the onset damage of joint guidance 3 (paired vs joint 3:
  −.333 / −.237 / −.280 first-phone error for Mixed23 / UPB s1 / UPB s2) while the echo depends on text strength; 4
  empty UPB outputs because the head never saw these states → A8 = trajectories under the rule (text 2 and 3) + head
  refit on the union ("refit 2", worker A `regression/eos_refit_mixed23/fit_union_tv/head_refit.pt`) + free-running
  confirmation. A8 confirmation tables: worker A `regression/night/a8_confirm_{short,sent23}.txt`,
  `a8_confirm_summary.json` (`overnight/track_a_night.md`). **Not read into these notes: PENDING here.**
- **A9 joint guidance table** (`regression/night/a9_guidance_joint.txt`, refit-2 head): served setting (g) first-phone
  bad .52 / .44 (Mixed23 / UPB-23), trailing silence .10 / .04; joint 2 .21 / .24; two-branch tv3 .21 / .16 with echo
  not worse and the lowest phone error on the echo set among two-branch rules (.237 / .257); schedule 2×4-then-3 .26 /
  .23 with the lowest incomplete (.015 / .038); three-branch vt similar to tv3 at +50 % cost (UPB empties 0 vs .045 for
  tv3). **No rule dominates on every column** (tv3 best on onset, 2×4-then-3 best on completeness): read the paired
  sections before choosing; nothing adopted, nothing published. Calibrated cells in the sent23 set have n = 1 item per
  language.
