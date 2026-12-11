# Prompt-target contract audit (UPB campaign) — 2026-12-03 night

Scope: CPU-only, read-only audit of every manifest the UPB campaign consumed, of the loaders that turn rows into
(voice prompt, target) pairs, and of the existing B3 generations. No generation, no GPU, no queue writes.
All scripts and JSON live on the hosts in `~/fable-upb-staging/regression/contract_audit/` (dgx2 has everything;
dgx has the classification of its own manifests, the dgx1 ledger dump and its recovery outputs).
A file `stit_contract_validator.md` appeared in the dgx2 directory during the session; it is not mine.

Contract: prompt = START (~5 s) of a recording and target = the REST (continuation), or an independent recording of
the same speaker. Classes used below: `continuation`, `independent_same_speaker`, `overlapping` (prompt audio is, or is
inside, the target audio), `different_speaker`, `no_prompt_or_unknown` (row dropped by the loader for lack of a mate).

## 0. How the prompt is really built (loaders read, not field names)

| consumer | prompt derivation (code) | consequence |
|---|---|---|
| `upb_iface/data.py::assign_prompts` (used by `train_r1.py`, `generate_acquisition.py`, `eval_cpe_heldout.py`, `eval_cpe_contrastive.py`, `feature_steering.py`, `generate_beja.py`, `generate_free_running.py`, `train_interface.py`, `train_acquisition.py`, `train_composition.py`, `layer_probe.py`, `tf_counterfactual.py`, `contrastive_guidance.py`, `regression/ta_upb.py`) | rows with `self_prompt` AND `prompt_audio` keep their `prompt_audio`; every other row gets another utterance of the same (language, speaker) from the same manifest (seed 20261201 or the trainer seed); no mate → row dropped | the `self_prompt` branch was added 2026-12-01 12:26:09 CET (file mtime; `.pre_selfprompt.bak` of the encoder trainer shows the same change). Before that, self-prompt rows had a unique speaker id (`xx-utt-…`) and were dropped |
| `train_r1.py` lines 158-180 | as above, then `own_prompt` (any manifest `prompt_audio`) overrides; prompt = `read_audio(prompt, crop=--prompt-seconds 5.0)` (head only); target = whole file (`trim_edges`) | a `self_prompt` row with `prompt_audio == audio` trains "prompt = first 5 s of the target" |
| `train_cpe_distill.py` (`assign_independent_prompts`, `cache_audio_rows`) | same rule; prompt cropped to the first 5 s, target = whole (optionally edge-trimmed) file | same overlap for every self-prompt row of every encoder trained after 12-01 12:26 |
| generators (`tts.voice_latents`, `voice_sec 5.0`) | first 5 s of the prompt file | eval prompt = head of target (`raw`) or a 5 s speech-active window cut from the target recording (`mls23prompt/proc`, `prep_proc23.py`; `roll_src_*`, `prep_rollout_source.py`) |
| `build_distill_manifests.py` | rollout rows: target = generated rollout, prompt = the processed window of the REAL recording of the same utterance; replay rows: reader rows get another reader utterance, self-prompt rows keep their own recording | rollout distillation sets are overlapping (same utterance) |
| `prepare_beja.py` | prompts = concatenations of OTHER utterances of the speaker (asserted: "prompt contains its own target utterance" raises) | independent |
| `mk_replay_split.py` (run/ta3, run/kab1b) | prompt wav = start .. inter-word pause, target wav = pause .. end, text = words after the pause | continuation (checked: prompt dur + target dur ≤ source dur for 202/202 eval and 300/1045 train rows, 0 violations) |

Manifest builders that create the overlap: `jobs/build_mls23.py` (every non-MLS-reader row: `prompt_audio = own path`,
`self_prompt`), `jobs/prep_proc23.py` (EVERY test row, readers included, gets a window of its own recording),
`regression/mk_ta2.py` (replay rows taken from `mls23prompt/proc`).

## 1. Historical manifest audit

Method: `audit_manifests.py` reproduces the loader resolution for every jsonl under `run/`, `data/`, generated
`manifests/` in run dirs and `worker-runtime/shared` on both hosts (dgx: 104 files, dgx2: 109) and classifies each row
(same path; split pair; window-of-own-recording by prompt file stem; identical bytes where sizes match; else speaker of
the prompt file from a global audio→speaker index). `map_jobs.py` maps the 278 ledger jobs with a start time
(`persistent_dgx1.json` from dgx, `persistent_dgx2.json` from dgx2) to the manifests they consumed (rules transcribed
from `jobs/*.sh`; env `DATA`, `NL`, `MAN`, `ARM`, `TRAIN` honoured) and applies the pre-/post-12-01-12:26 rule.

### Totals (65 distinct manifests consumed by ledger jobs, 108,335 rows)

| class | rows | share |
|---|---|---|
| continuation | 0 | 0 % (the corrected `run/ta3`, `run/kab1b` are not consumed yet: B9/B10/K1 PENDING) |
| independent_same_speaker | 42,665 | 39.4 % |
| overlapping | 65,233 | 60.2 % |
| different_speaker | 0 | 0 % |
| no_prompt_or_unknown (dropped by loader) | 437 | 0.4 % |

By consumer role (rows of the distinct manifests in that role): encoder training 56,617 overlapping / 83,906;
encoder dev 3,648 / 5,984; backbone adaptation 1,248 / 9,966; evaluation 3,256 / 7,470; rollout sources 464 / 464;
frozen-backbone interface training (P1/P5b, mls4 + DoReCo) 0 / 1,473.

### (a) Backbone adaptation (known harmful, probable cause)

| job(s) | manifest | rows | overlapping | languages |
|---|---|---|---|---|
| B3-ta2-lora, B3-ta2-replay_only, B3-ta2-table_only, B3s2-ta2-lora, B3s2-ta2-table_only, **B8-ta2-table_only-to16000 (RUNNING now)** | `run/ta2/train.jsonl` | 5,057 | 1,248 (24.7 % of all rows; 1,248/1,610 = 77.5 % of replay rows; plan `train_replay` 1,046/1,350 used = 77.5 %) | all 70 rows of am cs en et ha hi ko lg ru rw sn sw tr xh yo zu; **nl 60/70, pl 68/70**; de es fr it pt 0/70 |

Clean backbone adaptations: R1-beja / R1t-beja (`run/beja`, independent concatenated prompts), R1ta / R1tb
(`run/ta`, all independent), FABLE-P4 es-trill (`data/mls4`). Pending B9/B10 (`run/ta3`: 1,045 continuation + 3,722
independent + 87 dropped) and K1-kab1b (`run/kab1b`: 1,045 continuation + 10,067 independent) are contract-clean.
`run/kab1/train.jsonl` has the same 1,248 defective rows but no ledger job consumed it.

Discrepancy with the "16 vs 7" grouping: nl and pl are in the "7 others" but 60/70 and 68/70 of their replay rows were
self-prompt. Task 2 reports both splits.

### (b) Frozen-backbone encoder distillation with overlapping conditioning (NOT assumed harmless)

53 encoder trainings (every one started after 2026-12-01 12:26) used manifests with 47-93 % overlapping rows; the dev
manifests used for in-training evaluation were 67-75 % overlapping. Clean encoders: R3 (mls4, 3 arms), R3b (mls4, 11),
R3c (mls7, 2), C2-cpe7 (mls7d, 3 → released `upb-7`), all reader prompts.

| family | jobs | train manifest | overlapping rows / rows | overlapping languages |
|---|---|---|---|---|
| **released `upb-23`** = C3-cpe23-full-factorized (dgx1 run 20261201T143253Z, bundle `UPB-23-seed1`) | 1 | `data/mls23/train.jsonl` | 6,708 / 8,718 (76.9 %) | 16 entirely (am cs en et ha hi ko lg ru rw sn sw tr xh yo zu), nl 175/400, pl 327/400; de es fr it pt none |
| **released `upb-23-seed2`** = C3-cpe23-full-factorized-seed2 | 1 | same | same | same |
| C3 multi (factorized/shuffled, seed1+2), F1 featv2 | 5 | same | same | same |
| N2 strict | 1 | `data/mls23strict` | 2,039 / 2,935 (69.5 %) | |
| N3/N4/N5 strict3 | 6 | `data/mls23strict3` | 1,521 / 2,185 (69.6 %) | 17 entirely (+pl), nl 167/391 |
| B1 pal / palctl | 2 | `data/mls23pal`, `mls23palctl` | 7,809 / 10,425; 7,917 / 10,425 | |
| L1/L2/L3 lolo5, Q2/Q3 lolo5p25/p100 | 11 | `data/mls23lolo5*` | 5,181-5,508 / 6,720-7,220 (~77 %) | 13 entirely + nl |
| F2/F4 nobantu | 2 | `data/mls23nobantu` | 4,502 / 6,512 (69 %) | |
| rollout distillation G2 (4), G4/G4b/G5 (12), H1 (2), G6 (2), G7/G7b (2) | 22 | `RUNS/*/manifests/{random,selected,replay}/train.jsonl` | 430-1,006 / 600-1,171 (72-86 %): rollout rows (target = rollout, prompt = window of the real recording of the same utterance) + self-prompt replay rows | 23 |
| B5b-realign-ta800, B5b-realign-replayonly800 (on the ta2-adapted merged backbone) | 2 | `data/ta2_realign/train*.jsonl` (dgx) | 2,134 / 4,571 (46.7 %); 2,134 / 2,300 (92.8 %) | cs en et lg nl pl ru rw sw tr xh |

Also frozen-backbone (token-table only) and trained on the defective replay: B3-ta2-table_only, B3s2-ta2-table_only,
B8 (running).

Why it could matter (hypothesis, not measured): under teacher forcing the target frames before t are inputs anyway,
but an overlapping prompt also contains the target frames AFTER t (up to 5 s). The frozen teacher can therefore
predict those frames by copying from the prompt, so on the first ~5 s of every overlapping row (most of a 3-12 s row)
the teacher's z / flow targets carry little text dependence; the encoder receives a weak or misleading text signal
there and is trained in a regime it never meets at inference. The distillation targets are the teacher's own outputs
under the same leak, so "matching the teacher" does not protect against it.

Cheapest experiment that measures it (not run, needs GPU minutes):
- E0, forward only, no training: for the ~1,000 mls23-train rows that now have a contract split
  (`data/mls23split/wav/{prompt,target}`, made by `mk_replay_split.py`), run the trainer's own diagnostics for the
  frozen teacher and the released `upb-23` encoder under (A) the trained conditioning (prompt = head of the full
  recording, target = full recording) and (B) the contract (split prompt, target = rest): distillation z-MSE / flow
  loss and the trainer's existing "wrong transcript" text-sensitivity z-MSE (`train_cpe_distill.py` ~line 246),
  separately for frames inside vs after the prompt-covered span. Prediction if the overlap mattered: under A the
  teacher's text sensitivity collapses inside the covered span, and the encoder-to-teacher gap is larger under B than
  under A on the same rows.
- E1, only if E0 is positive (~1 GPU-hour): a matched 800-step continuation of `UPB-23-seed1` (`cpe_realign.sh`
  recipe) on `mls23/train` with the overlapping rows replaced by their split versions vs unchanged, same seed, read on
  a contract-compliant eval (ta3 eval replay rows + mls23 test reader rows) with paired PER.

### (c) Evaluations with overlapping prompt/target (reference leakage)

77 evaluation jobs read manifests with overlapping rows:

| eval manifest | overlapping | kind | jobs |
|---|---|---|---|
| `data/mls23prompt/proc/test.jsonl` | 666/666 (100 %) | 5 s window inside the target (mean start 1.45 s), readers included | 46: B1-cpe23-pal-eval-nj, B5c-preserve23-{adapted-backbone,mixed23,pairings}, C3-cpe23-prompt-preprocessing, C3-cpe23-retention-proc-full, D1-upb23-deficit-eval-{gh,lj,ng,rr,th,x}, F1-cpe23-featv2-eval-{c,retention}, G1/G1b/G1c/G1d/G1e contrast evals, G2-nj-distill-eval-{g,nj}, G3-cpe23-contrast-eval-{g,zh}, G4-nj-gd-eval-nj, G4b-nj-gd-eval-{g,nj}, G5-nj-gd-s{1,2}-eval-nj, G6/G7/G7b/H1 gd evals (nj, zh), N1-cpe23-multi-eval-nj-procprompt, N2-cpe23-strict-eval-{g,nj}, N3/N4-cpe23-strict3(s2)-eval-{g,nj,zh}, N5-cpe23-strict3-seeds-eval-{nj,zh} |
| `data/mls23prompt/raw/test.jsonl` | 666/666 | head of target | C3-cpe23-prompt-preprocessing |
| `data/mls23/test.jsonl` | 480/666 (72 %) | head of target (non-reader rows) | 9: C3-cpe23-full-factorized (retention), C3-cpe23-full-factorized-seed2 (retention), C3-cpe23-multi-eval-{g,g-fact,nj,zh}, C3-cpe23-multi-seed2-eval-{g,nj,zh} |
| `data/mls23qc/test.jsonl` | 220/376 (59 %) | head | C3-cpe23-retention-qc-prompts |
| `data/mls23prompt/proc_lolo5/test.jsonl` | 150/150 | window | L1, L2, L3-a, L3-b, Q2, Q3 lolo5 evals (the held-out-language results) |
| `data/mls23prompt/proc_bantu/test.jsonl` | 180/180 | window | F2, F4 nobantu evals, F3 unseen click/lateral-fricative evals |
| `data/ctrl/*/test.jsonl` | 100 % | window (counterfactual `__sub` rows share audio and prompt) | K2-ctrl-{b-to-p,p-to-b,l-to-r,s-to-sh}-eval |
| `run/ta2/eval.jsonl`, `run/ta2_disjoint/eval.jsonl` | 230/487: all 23-language `eval_replay` rows (readers included, windows of the target); Tamil roles independent | window | B3-ta2-eval-1, -2, -all, -all-r1, B3s2-ta2-eval, B3-ta2-eval-disjoint → also the gates that read them (G8, G9 pending; preserve_gate) |
| `data/roll_src_ɲ/test.jsonl` | 464/464 | window | rollout generation G2-nj-rollouts, H1/G6/G7 rollouts (these audios became distillation targets, see (b)) |

Clean evaluations (38): everything on mls4, mls7, mls7d, ta_probe, run/ta, run/beja, run/ta2/ta_eval_fixed
(B5, B5b-realign-eval), DoReCo.

How optimistic are they? Existing paired data answer it for the frozen backbone and the encoders: the same reader
items and seeds were generated once with an independent same-speaker prompt (`mls23/test`, C3-…-seed2 retention) and
once with a window of their own recording (`proc/test`, C3-cpe23-retention-proc-full). Paired PER (window − independent):
teacher −0.009 [−0.039, +0.011] (calibrated cs/de/en/es/fr/it, 32 items) and −0.008 [−0.030, +0.017] (exploratory,
24 items); upb23-seed2 −0.008 [−0.028, +0.006] and −0.012 [−0.029, +0.003]
(`leak_teacher_mls23test_vs_proc.json`, `leak_upb23s2_mls23test_vs_proc.json`). So for models that were NOT
trained on overlap, the leak did not measurably lower PER (inflation > ~0.04 excluded on these items; the proc prompt
also differs in gain and window position, so this is an upper-bound-style check, not a pure leak isolation). For
adapted backbones that learned to copy the prompt (task 2) the same condition is not neutral: their replay scores
were taken with a prompt that is part of the answer.

## 2. Did the defective replay change generation behaviour? (existing audio only)

Inputs: `B3-ta2-eval-all-r1-20261203T165140Z` (base, lora500, lora4000, replay4000, table4000; 200 replay items + Tamil
roles, seeds 11/12), replications `B3-ta2-eval-2`, `B3-ta2-eval-1`, `B3s2-ta2-eval`. STIT first: `observe-recognition`
and `observe-audio` on adapter-built manifests (`b3_to_stit.py`: campaign transcripts from `gen/per.json` as
`stit.recognition/0`), voice prompts transcribed on CPU with STIT `examples/runners/phone_recognizer_runner.py
--only-prompts` (321 prompts, same wav2vec2 espeak model) so that STIT's `prompt_leak` could be computed. Own code only
for what STIT lacks: error position by thirds, onset/last-phone from the alignment, window echo, prompt-prefix echo
(`gen_behaviour.py`, `prompt_prefix_echo.py`). Paired model − base on identical (item, seed), 95 % cluster bootstrap over
items. Recogniser calibrated for content only in cs, de, en, es, fr, it; everything else is exploratory. Both leak
detectors failed calibration: every echo/leak number is a LOWER BOUND and INCONCLUSIVE as a gate.

Structural limit: on `eval_replay` the prompt is a window of the target itself, so copying the prompt produces text
that is in the request; STIT `prompt_leak` (3-grams in the prompt and NOT in the request) is blind there by
construction, and PER barely sees it. Only the Tamil roles (prompt = another utterance) can show copying.

### Replay rows, eval-all-r1, model − base (PER; errors per third normalised by third length)

| group | model | PER | onset bad | errors start / mid / end | frames | trailing silence (s, STIT) | window echo (LB) |
|---|---|---|---|---|---|---|---|
| SP16 calibrated (cs, en; 13 items, 26 pairs; base PER 0.199) | lora500 | +0.060 [+0.014, +0.126] | −0.08 [−0.27, +0.15] | +0.08 / +0.06 / +0.04 | +1.5 [−3.3, +6.9] | −0.41 [−0.67, −0.15] | 0 |
| | lora4000 | +0.124 [+0.062, +0.197] | +0.12 [−0.12, +0.31] | +0.14 / +0.12 / +0.11 | +5.2 [−0.7, +11.2] | −0.29 [−0.63, +0.03] | 0.25 (n=2) |
| | replay4000 | +0.205 [+0.132, +0.275] | +0.27 [+0.04, +0.50] | +0.18 / +0.23 / +0.20 | +2.8 [−2.3, +8.5] | −0.24 [−0.57, +0.08] | 0 |
| | table4000 | +0.007 [−0.006, +0.021] | 0.00 | −0.00 / +0.02 / +0.01 | −0.8 | −0.10 [−0.22, −0.01] | 0 |
| other7 calibrated (de, es, fr, it; 28 items; base 0.133) | lora500 | +0.068 [+0.029, +0.119] | −0.16 [−0.32, −0.02] | +0.05 / +0.08 / +0.08 | −2.4 | +0.07 [+0.05, +0.08] | 0.07 |
| | lora4000 | +0.006 [−0.008, +0.022] | −0.09 | +0.01 / +0.01 / +0.00 | +1.6 | +0.03 | 0 |
| | replay4000 | +0.036 [+0.006, +0.070] | −0.04 | +0.05 / +0.02 / +0.04 | +3.1 [−0.2, +6.3] | +0.04 | 0 |
| | table4000 | −0.009 [−0.018, +0.000] | −0.02 | −0.01 / +0.00 / −0.02 | −0.1 | −0.04 | 0 |
| SP16 exploratory (14 langs, 110 items; base 0.432) | lora4000 | +0.160 [+0.137, +0.185] | +0.13 [+0.04, +0.22] | +0.20 / +0.18 / +0.10 | −12.0 [−23.1, −2.3] | −1.22 [−1.99, −0.51] | +0.09 [+0.03, +0.17] |
| | replay4000 | +0.227 [+0.202, +0.254] | +0.26 [+0.18, +0.35] | +0.29 / +0.23 / +0.17 | −14.4 [−25.6, −4.8] | −1.38 [−2.13, −0.73] | +0.05 [+0.01, +0.09] |
| | table4000 | −0.000 [−0.006, +0.006] | +0.03 | 0.00 / 0.00 / 0.00 | −1.7 | −0.03 | 0 |
| 18 mostly-self-prompt (incl. nl, pl) vs 5 clean (de es fr it pt), all languages | lora4000 | +0.138 [+0.116, +0.161] vs +0.002 [−0.011, +0.017] | | | | | |
| | replay4000 | +0.210 [+0.187, +0.235] vs +0.034 [+0.010, +0.060] | | | | | |

Cap hits: no change (|Δ| ≤ 0.03); empty outputs: none; last reference phone missing: Δ ≈ 0 for lora4000/replay4000
(lora500 +0.09 [+0.02, +0.17] in other7). Replications (eval-1, eval-2, B3s2: lora1500, lora1500s2, table1500s2)
show the same pattern: SP16 calibrated lora1500 +0.07 to +0.10, other7 calibrated ≈ 0, table arms ≈ 0.

### Tamil roles (prompt = another utterance of the speaker; exploratory language, recogniser not calibrated)

| model | PER | onset bad | errors start / mid / end | STIT prompt_leak | leak flag | output starts with the prompt's content (prefix echo) |
|---|---|---|---|---|---|---|
| base (level) | 0.646 | 0.305 | | 0.032 | | 3.8 % [1.7, 6.3] (control with another item's prompt 0.9 %) |
| replay4000 − base | **+0.412 [+0.363, +0.467]** | **+0.66 [+0.61, +0.72]** | **+0.62 / +0.34 / +0.28** | **+0.092 [+0.075, +0.108]** | **+0.171 [+0.122, +0.221]** | **22.4 % [17.3, 27.7]** (control 1.5 %) |
| lora500 / lora4000 − base | −0.13 / −0.18 | ≈0 / −0.10 | uniform | +0.004 / −0.011 | ≈0 | 3.8 % / 2.1 % |
| table4000 − base | −0.163 | ≈0 | uniform | +0.003 | +0.016 | 4.0 % |
| B3s2: lora1500s2, table1500s2, lora1500 | −0.15 to −0.18 | ≈0 | uniform | ≈0 | ≈0 | 1.6-3.3 % |

replay4000 on eval-2 (same checkpoint, item subset): PER +0.417, prompt_leak +0.103 [+0.082, +0.125].

Reading:
- The replay-only adapter (77.5 % of its training rows had prompt = head of target, no Tamil) starts its output by
  reproducing the prompt in 22 % of Tamil items vs 4 % for base, with errors concentrated in the first third and a
  STIT leak increase. That is the behaviour the overlap teaches ("the target begins with the prompt"). Evidence level:
  exploratory language, uncalibrated detectors, lower bound — strongly consistent with the probable root cause, not a
  calibrated proof. It is NOT VERIFIED in a calibrated language, because no existing run has calibrated-language items
  with an independent prompt for these models.
- The LoRA adapters (50 % Tamil rows with independent prompts in each batch) do not copy on Tamil items, yet they lose
  +0.12 to +0.16 PER on the self-prompt languages' replay rows and nothing on the clean ones (+0.006 calibrated,
  +0.002 all clean5). In calibrated cs/en the extra errors are spread evenly (start/mid/end +0.14/+0.12/+0.11), so the
  calibrated damage is not "copies the prompt at the start"; in exploratory SP16 languages they are start-weighted
  (+0.20/+0.18/+0.10) and the window echo rises (+0.09, lower bound).
- EOS: on SP16 exploratory replay rows the adapted models end earlier (−12 to −14 frames) with less trailing silence
  (−1.2 to −1.4 s, base has 1.7 s) and no rise in cap hits or missing last phones; in calibrated languages frames and
  trailing silence do not change significantly. No evidence of premature stops.
- table_only (frozen backbone) is neutral everywhere (|Δ PER| ≤ 0.01), matching the earlier −.017.
- The group split confounds prompt type with language family; nl and pl sit in "other7" although 86-97 % of their
  rows were self-prompt (the 18-vs-5 split is cleaner and gives the same answer).

## 3. Recovery list

| evaluation / conclusion | affected | recoverable from existing WAVs? | how |
|---|---|---|---|
| B3 ta2 Tamil acquisition (seen/novel/twin; B3-ta2-eval-1/-2/-all-r1, B3s2) | no (independent prompts) | already valid | subset outputs in `recovered/B3-*__non_overlapping_*` |
| B3 ta2 replay preservation (+.068 lora, +.225 replay, −.017 table) and gates G8/G9/preserve_gate | yes: all 230 replay rows (23 languages, readers included) had a window of the target as prompt | NO: the conditioning is in the audio; regenerate on `run/ta3/eval.jsonl` (B9-ta3-eval / B10-ta3-eval already queued: 202 of the 230 replay rows were split into prompt = start / target = rest, 28 dropped; Tamil rows unchanged) | — |
| C3 retention / multi evals on `mls23/test` (9 runs) and `mls23qc` (1) | 72 % / 59 % of rows (head of target) | PARTLY: the 186 reader rows (de es fr it pt + nl/pl readers) are independent; outputs written | see command below; e.g. C3-cpe23-full-factorized teacher 0.230 vs upb23 0.235 (non-overlap heldout, n=112) |
| every eval on `mls23prompt/proc`, `proc_lolo5`, `proc_bantu`, `raw`, `ctrl/*` (61 jobs: N1-N5, G1-G7, H1, D1, F1-F4, L1-L3, Q2-Q3, K2, B1, B5c, C3 prompt/proc) | 100 % | NO (no clean item); the paired check above suggests the absolute PER of base/encoders is not inflated by more than ~0.04, and arm-vs-arm comparisons under identical prompts stay interpretable as relative numbers; any model trained on overlap (ta2 adapters, B5b realigned encoders on the merged backbone) must be regenerated | regenerate with a contract prompt set (independent reader prompt, or `mls23split` continuation) |
| rollout-distillation encoders (G2/G4/G5/H1/G6/G7) | targets are rollouts made with window prompts + overlapping replay | NO | — |
| everything on mls4 / mls7 / mls7d / ta_probe / run/ta / run/beja / ta_eval_fixed / DoReCo | no | valid | — |

Recovery command (CPU, already executed tonight on both hosts; outputs in `regression/contract_audit/recovered/`,
`recovered/summary.json`):

```
cd ~/fable-upb-staging/regression/contract_audit
# one line per run: PER_JSON EVAL_MANIFEST REFERENCE_MODEL  (see recover_list.txt on each host)
bash recover.sh < recover_list.txt
# equivalent single run:
python3 filter_per.py RUN/gen/per.json ~/fable-upb-staging/run/ta2/eval.jsonl recovered/X__non_overlapping_per.json
~/fable-upb-staging/cpu.sh ~/fable-upb-staging/fable-experiments/bin/reaggregate_recognition.py \
  --per recovered/X__non_overlapping_per.json --reference-model base --out recovered/X__non_overlapping_recognition.json
```

The non-overlapping subset of mls23/test is the reader-language subset, so it is easier (PER ~0.21-0.27 vs ~0.42 on
the overlapping subset); the two subsets differ by language, not only by prompt. Observation (not a conclusion): on the
clean subset the factorized-vs-shuffled gap is larger (e.g. g held-out 0.217 vs 0.250, seed2 0.230 vs 0.259) than on
the overlapping subset (0.416 vs 0.423).

Reproduce task 2:
```
cd ~/fable-upb-staging/regression/contract_audit
~/fable-upb-staging/cpu.sh b3_to_stit.py RUN_DIR ~/fable-upb-staging/run/ta2/eval.jsonl stit/RUN
~/fable-upb-staging/cpu.sh ~/stit-integration/stit_cli.py observe-recognition stit/RUN/gen.jsonl --recognition stit/RUN/rec.jsonl --obs-out stit/RUN/obs_rec.jsonl --quiet
~/fable-upb-staging/cpu.sh ~/stit-integration/stit_cli.py observe-audio stit/RUN/gen.jsonl --obs-out stit/RUN/obs_audio.jsonl --quiet
~/fable-upb-staging/cpu.sh ~/stit-integration/examples/runners/phone_recognizer_runner.py --manifest stit/prompts_gen.jsonl --model-dir $CTC --out stit/prompts_rec.jsonl --only-prompts --threads 6
~/fable-upb-staging/cpu.sh gen_behaviour.py RUN_DIR stit/RUN ~/fable-upb-staging/run/ta2/eval.jsonl ~/fable-upb-staging/run/ta2/train.jsonl stit/prompts_rec.jsonl gen_behaviour_RUN.json
~/fable-upb-staging/cpu.sh prompt_prefix_echo.py RUN_DIR stit/RUN stit/prompts_rec.jsonl prompt_prefix_echo_RUN.json 6
```

## NOT VERIFIED / limits

- Jobs outside the persistent ledgers (manual runs, listening and release packs, short-utterance campaign, the older
  dgx1/dgx2 non-persistent queues) were not mapped; release/listening packs use voicebank voices with other text.
- Duplicate-content check only for byte-identical files (hashed when sizes match); re-encoded duplicates of the same
  recording under another name are not detected.
- "Window inside the target" is established from the builder code (`prep_proc23.py`, `prep_rollout_source.py`) and the
  stem match, not by audio correlation.
- `gd_distill` jobs were mapped to `manifests/${ARM:-random}`; all variants have 72-86 % overlap, so the class holds.
- Calibrated-language evidence of prompt copying: none available (see task 2); Tamil evidence is exploratory.
- Effect of (b) on the encoders: not measured (E0/E1 proposed, not run). No listening was done.
- `upb-23` and `upb-23-seed2` in `release/pocket-tts-upb` were trained with 76.9 % overlapping rows; whether that
  release was published externally was not checked.

## Files (hosts)

dgx2 `~/fable-upb-staging/regression/contract_audit/`: `audit_manifests.py`, `manifest_classes.json`,
`ledger_jobs.json`, `map_jobs.py`, `job_map.json` (job → manifests → classes, both queues), `md_manifests2.md`,
`b3_to_stit.py`, `stit/<run>/{gen,rec,obs_rec,obs_audio}.jsonl`, `stit/prompts_rec.jsonl`, `gen_behaviour.py`,
`gen_behaviour_<run>.json`, `prompt_prefix_echo_<run>.json`, `paired_leak.py`, `leak_*.json`, `filter_per.py`,
`recover.sh`, `recover_list.txt`, `recovered/`. dgx: same scripts, its own `manifest_classes.json`,
`ledger_jobs.json`, `recovered/` for the dgx1 runs.

## Appendix: per-manifest classification (both hosts; mirror copies under shared/peer-runtime omitted)

Columns: rows, languages, then class counts (share) under the consumer's resolution (`r1` rule for backbone
adaptation manifests, `assign_prompts` otherwise).

| manifest (host) | rows | langs | continuation | indep. same spk | overlapping | diff. spk | no prompt | overlap kind | used by (role: jobs) | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| `WR/dgx1/runs/G2-nj-distill-guided-20261202T024538Z/manifests/random/train.jsonl` (dgx) | 1171 | 23 | 0 | 165 (14%) | 1006 (86%) | 0 | 0 | prompt = first 5 s of target file, rollout target; prompt = window of real recording of same utterance | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `WR/dgx1/runs/G2-nj-distill-guided-20261202T024538Z/manifests/replay/train.jsonl` (dgx) | 600 | 23 | 0 | 165 (28%) | 435 (72%) | 0 | 0 | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `WR/dgx1/runs/G2-nj-distill-guided-20261202T024538Z/manifests/selected/train.jsonl` (dgx) | 1171 | 23 | 0 | 165 (14%) | 1006 (86%) | 0 | 0 | prompt = first 5 s of target file, rollout target; prompt = window of real recording of same utterance | encoder_train: 1 (G2-nj-distill-guided) | (b) encoder distillation with overlapping conditioning |
| `WR/dgx1/runs/G2-nj-distill-random-20261202T025904Z/manifests/random/train.jsonl` (dgx) | 1149 | 23 | 0 | 170 (15%) | 979 (85%) | 0 | 0 | prompt = first 5 s of target file, rollout target; prompt = window of real recording of same utterance | encoder_train: 13 (G2-nj-distill-random, G4-nj-gd-g0, G4-nj-gd-g1, G4-nj-gd-g2…) | (b) encoder distillation with overlapping conditioning |
| `WR/dgx1/runs/G2-nj-distill-random-20261202T025904Z/manifests/replay/train.jsonl` (dgx) | 600 | 23 | 0 | 170 (28%) | 430 (72%) | 0 | 0 | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `WR/dgx1/runs/G2-nj-distill-random-20261202T025904Z/manifests/selected/train.jsonl` (dgx) | 1149 | 23 | 0 | 170 (15%) | 979 (85%) | 0 | 0 | prompt = first 5 s of target file, rollout target; prompt = window of real recording of same utterance | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `WR/dgx1/runs/G2-nj-distill-replay-20261202T031223Z/manifests/random/train.jsonl` (dgx) | 1149 | 23 | 0 | 170 (15%) | 979 (85%) | 0 | 0 | prompt = first 5 s of target file, rollout target; prompt = window of real recording of same utterance | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `WR/dgx1/runs/G2-nj-distill-replay-20261202T031223Z/manifests/replay/train.jsonl` (dgx) | 600 | 23 | 0 | 170 (28%) | 430 (72%) | 0 | 0 | prompt = first 5 s of target file | encoder_train: 1 (G2-nj-distill-replay) | (b) encoder distillation with overlapping conditioning |
| `WR/dgx1/runs/G2-nj-distill-replay-20261202T031223Z/manifests/selected/train.jsonl` (dgx) | 1149 | 23 | 0 | 170 (15%) | 979 (85%) | 0 | 0 | prompt = first 5 s of target file, rollout target; prompt = window of real recording of same utterance | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `WR/dgx1/runs/G2-nj-distill-selected-20261202T023215Z/manifests/random/train.jsonl` (dgx) | 1149 | 23 | 0 | 170 (15%) | 979 (85%) | 0 | 0 | prompt = first 5 s of target file, rollout target; prompt = window of real recording of same utterance | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `WR/dgx1/runs/G2-nj-distill-selected-20261202T023215Z/manifests/replay/train.jsonl` (dgx) | 600 | 23 | 0 | 170 (28%) | 430 (72%) | 0 | 0 | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `WR/dgx1/runs/G2-nj-distill-selected-20261202T023215Z/manifests/selected/train.jsonl` (dgx) | 1149 | 23 | 0 | 170 (15%) | 979 (85%) | 0 | 0 | prompt = first 5 s of target file, rollout target; prompt = window of real recording of same utterance | encoder_train: 1 (G2-nj-distill-selected) | (b) encoder distillation with overlapping conditioning |
| `WR/dgx2/runs/G6-nj-manifests-strict3s2-20261202T220239Z/manifests/random/train.jsonl` (dgx2) | 1006 | 23 | 0 | 168 (17%) | 838 (83%) | 0 | 0 | prompt = first 5 s of target file, rollout target; prompt = window of real recording of same utterance | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `WR/dgx2/runs/G6-nj-manifests-strict3s2-20261202T220239Z/manifests/replay/train.jsonl` (dgx2) | 600 | 22 | 0 | 168 (28%) | 432 (72%) | 0 | 0 | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `WR/dgx2/runs/G6-nj-manifests-strict3s2-20261202T220239Z/manifests/selected/train.jsonl` (dgx2) | 1006 | 23 | 0 | 168 (17%) | 838 (83%) | 0 | 0 | prompt = first 5 s of target file, rollout target; prompt = window of real recording of same utterance | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `WR/dgx2/runs/G7-nj-manifests-strict3s4-20261203T055811Z/manifests/random/train.jsonl` (dgx2) | 894 | 23 | 0 | 174 (19%) | 720 (81%) | 0 | 0 | prompt = first 5 s of target file, rollout target; prompt = window of real recording of same utterance | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `WR/dgx2/runs/G7-nj-manifests-strict3s4-20261203T055811Z/manifests/replay/train.jsonl` (dgx2) | 600 | 23 | 0 | 174 (29%) | 426 (71%) | 0 | 0 | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `WR/dgx2/runs/G7-nj-manifests-strict3s4-20261203T055811Z/manifests/selected/train.jsonl` (dgx2) | 894 | 23 | 0 | 174 (19%) | 720 (81%) | 0 | 0 | prompt = first 5 s of target file, rollout target; prompt = window of real recording of same utterance | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `WR/dgx2/runs/H1-nj-manifests-strict3-20261202T114705Z/manifests/random/train.jsonl` (dgx2) | 1118 | 23 | 0 | 162 (14%) | 956 (86%) | 0 | 0 | prompt = first 5 s of target file, rollout target; prompt = window of real recording of same utterance | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `WR/dgx2/runs/H1-nj-manifests-strict3-20261202T114705Z/manifests/replay/train.jsonl` (dgx2) | 600 | 23 | 0 | 162 (27%) | 438 (73%) | 0 | 0 | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `WR/dgx2/runs/H1-nj-manifests-strict3-20261202T114705Z/manifests/selected/train.jsonl` (dgx2) | 1118 | 23 | 0 | 162 (14%) | 956 (86%) | 0 | 0 | prompt = first 5 s of target file, rollout target; prompt = window of real recording of same utterance | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `WR/shared/agentB_repr/deepseek_doreco_mixed/test_fit.jsonl` (dgx2) | 308 | 2 | 0 | 308 (100%) | 0 | 0 | 0 |  | py_manifest: 14 (C02-deepseek-b1-device-smoke, C04-deepseek-b1-device-smoke-pathfix, C06-deepseek-b1-device-smoke-devicefix, DS1R-deepseek-b1-smoke-v2…); train_py_dev: 10 (DSA0-deepseek-interface-segseq-dry-run-doreco, DSA1-deepseek-interface-segseq-all-400, DSA2-deepseek-interface-scramble-400, DSA2R-deepseek-interface-scramble-400-check-fix…) | clean |
| `WR/shared/agentB_repr/deepseek_doreco_mixed/train_fit.jsonl` (dgx2) | 290 | 2 | 0 | 290 (100%) | 0 | 0 | 0 |  | interface_train_frozen_backbone: 10 (DSA0-deepseek-interface-segseq-dry-run-doreco, DSA1-deepseek-interface-segseq-all-400, DSA2-deepseek-interface-scramble-400, DSA2R-deepseek-interface-scramble-400-check-fix…); py_manifest: 1 (D01-fable-p5a-layer-probe-device-smoke) | clean |
| `WR/shared/deepseek_doreco_mixed/test_fit.jsonl` (dgx2) | 308 | 2 | 0 | 308 (100%) | 0 | 0 | 0 |  | py_manifest: 1 (C02-deepseek-b1-rekey-gap-doreco-limited) | clean |
| `WR/shared/fable_p1_doreco_manifest/dev.jsonl` (dgx) | 32 | 1 | 0 | 32 (100%) | 0 | 0 | 0 |  | train_py_dev: 2 (B42-fable-p1-stage-a-control, B43-fable-p1-stage-a-mixed) | clean |
| `WR/shared/fable_p1_doreco_manifest/train.jsonl` (dgx) | 96 | 1 | 0 | 96 (100%) | 0 | 0 | 0 |  | interface_train_frozen_backbone: 2 (B42-fable-p1-stage-a-control, B43-fable-p1-stage-a-mixed) | clean |
| `WR/shared/fable_p5_doreco_all/all_fit.jsonl` (dgx2) | 598 | 2 | 0 | 598 (100%) | 0 | 0 | 0 |  | py_manifest: 5 (D03-fable-p5a-layer-probe-device-smoke-all-speakers, D05-fable-p5a-layer-probe-device-smoke-outputfix, D06-fable-p5a-layer-probe-doreco-outputfix, F01-fable-p3a-tf-counterfactual-doreco…) | clean |
| `data/ctrl/b_to_p/test.jsonl` (dgx2) | 84 | 8 | 0 | 0 | 84 (100%) | 0 | 0 | prompt = 5 s window inside target | eval: 1 (K2-ctrl-b-to-p-eval) | (c) evaluation leakage |
| `data/ctrl/b_to_p/train.jsonl` (dgx2) | 8718 | 23 | 0 | 2010 (23%) | 6708 (77%) | 0 | 0 | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/ctrl/l_to_r/test.jsonl` (dgx2) | 118 | 8 | 0 | 0 | 118 (100%) | 0 | 0 | prompt = 5 s window inside target | eval: 1 (K2-ctrl-l-to-r-eval) | (c) evaluation leakage |
| `data/ctrl/l_to_r/train.jsonl` (dgx2) | 8718 | 23 | 0 | 2010 (23%) | 6708 (77%) | 0 | 0 | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/ctrl/p_to_b/test.jsonl` (dgx2) | 98 | 9 | 0 | 0 | 98 (100%) | 0 | 0 | prompt = 5 s window inside target | eval: 1 (K2-ctrl-p-to-b-eval) | (c) evaluation leakage |
| `data/ctrl/p_to_b/train.jsonl` (dgx2) | 8718 | 23 | 0 | 2010 (23%) | 6708 (77%) | 0 | 0 | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/ctrl/s_to_ʃ/test.jsonl` (dgx2) | 134 | 10 | 0 | 0 | 134 (100%) | 0 | 0 | prompt = 5 s window inside target | eval: 1 (K2-ctrl-s-to-sh-eval) | (c) evaluation leakage |
| `data/ctrl/s_to_ʃ/train.jsonl` (dgx2) | 8718 | 23 | 0 | 2010 (23%) | 6708 (77%) | 0 | 0 | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/ctrl_draft_225144/b_to_p/test.jsonl` (dgx) | 84 | 8 | 0 | 0 | 84 (100%) | 0 | 0 | prompt = 5 s window inside target | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/ctrl_draft_225144/b_to_p/train.jsonl` (dgx) | 8718 | 23 | 0 | 2010 (23%) | 6708 (77%) | 0 | 0 | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/ctrl_draft_225144/l_to_r/test.jsonl` (dgx) | 118 | 8 | 0 | 0 | 118 (100%) | 0 | 0 | prompt = 5 s window inside target | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/ctrl_draft_225144/l_to_r/train.jsonl` (dgx) | 8718 | 23 | 0 | 2010 (23%) | 6708 (77%) | 0 | 0 | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/ctrl_draft_225144/n_to_m/test.jsonl` (dgx) | 28 | 5 | 0 | 0 | 28 (100%) | 0 | 0 | prompt = 5 s window inside target | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/ctrl_draft_225144/n_to_m/train.jsonl` (dgx) | 8718 | 23 | 0 | 2010 (23%) | 6708 (77%) | 0 | 0 | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/ctrl_draft_225144/p_to_b/test.jsonl` (dgx) | 98 | 9 | 0 | 0 | 98 (100%) | 0 | 0 | prompt = 5 s window inside target | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/ctrl_draft_225144/p_to_b/train.jsonl` (dgx) | 8718 | 23 | 0 | 2010 (23%) | 6708 (77%) | 0 | 0 | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/ctrl_draft_225144/r_to_l/test.jsonl` (dgx) | 24 | 5 | 0 | 0 | 24 (100%) | 0 | 0 | prompt = 5 s window inside target | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/ctrl_draft_225144/r_to_l/train.jsonl` (dgx) | 8718 | 23 | 0 | 2010 (23%) | 6708 (77%) | 0 | 0 | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/ctrl_draft_225144/s_to_ʃ/test.jsonl` (dgx) | 136 | 10 | 0 | 0 | 136 (100%) | 0 | 0 | prompt = 5 s window inside target | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/ctrl_draft_225144/s_to_ʃ/train.jsonl` (dgx) | 8718 | 23 | 0 | 2010 (23%) | 6708 (77%) | 0 | 0 | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/ctrl_draft_225144/t_to_k/test.jsonl` (dgx) | 28 | 8 | 0 | 0 | 28 (100%) | 0 | 0 | prompt = 5 s window inside target | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/ctrl_draft_225144/t_to_k/train.jsonl` (dgx) | 8718 | 23 | 0 | 2010 (23%) | 6708 (77%) | 0 | 0 | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/ctrl_draft_225144/ʃ_to_s/test.jsonl` (dgx) | 14 | 2 | 0 | 0 | 14 (100%) | 0 | 0 | prompt = 5 s window inside target | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/ctrl_draft_225144/ʃ_to_s/train.jsonl` (dgx) | 8718 | 23 | 0 | 2010 (23%) | 6708 (77%) | 0 | 0 | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/mls23/dev.jsonl` (dgx2) | 541 | 23 | 0 | 133 (25%) | 408 (75%) | 0 | 0 | prompt = first 5 s of target file | encoder_dev: 29 (C3-cpe23-full-factorized, C3-cpe23-full-factorized-seed2, C3-cpe23-multi-factorized, C3-cpe23-multi-seed2-factorized…) | overlapping rows, not consumed by a ledger job |
| `data/mls23/dev_smoke.jsonl` (dgx2) | 69 | 23 | 0 | 4 (6%) | 51 (74%) | 0 | 14 (20%) | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/mls23/test.jsonl` (dgx2) | 666 | 23 | 0 | 186 (28%) | 480 (72%) | 0 | 0 | prompt = first 5 s of target file | eval: 9 (C3-cpe23-full-factorized, C3-cpe23-full-factorized-seed2, C3-cpe23-multi-eval-g, C3-cpe23-multi-eval-g-fact…) | (c) evaluation leakage |
| `data/mls23/train.jsonl` (dgx2) | 8718 | 23 | 0 | 2010 (23%) | 6708 (77%) | 0 | 0 | prompt = first 5 s of target file | encoder_train: 7 (C3-cpe23-full-factorized, C3-cpe23-full-factorized-seed2, C3-cpe23-multi-factorized, C3-cpe23-multi-seed2-factorized…) | (b) encoder distillation with overlapping conditioning |
| `data/mls23/train_smoke.jsonl` (dgx2) | 276 | 23 | 0 | 33 (12%) | 192 (70%) | 0 | 51 (18%) | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/mls23lolo5/dev.jsonl` (dgx2) | 429 | 18 | 0 | 117 (27%) | 312 (73%) | 0 | 0 | prompt = first 5 s of target file | encoder_dev: 7 (L1-cpe18-lolo5-factorized, L2-cpe18-lolo5-factorized-s2, L2-cpe18-lolo5-shuffled, L3-cpe18-lolo5-factorized-s3…) | overlapping rows, not consumed by a ledger job |
| `data/mls23lolo5/dev_smoke.jsonl` (dgx2) | 54 | 18 | 0 | 4 (7%) | 39 (72%) | 0 | 11 (20%) | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/mls23lolo5/test.jsonl` (dgx2) | 150 | 5 | 0 | 60 (40%) | 90 (60%) | 0 | 0 | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/mls23lolo5/train.jsonl` (dgx2) | 6720 | 18 | 0 | 1539 (23%) | 5181 (77%) | 0 | 0 | prompt = first 5 s of target file | encoder_train: 7 (L1-cpe18-lolo5-factorized, L2-cpe18-lolo5-factorized-s2, L2-cpe18-lolo5-shuffled, L3-cpe18-lolo5-factorized-s3…) | (b) encoder distillation with overlapping conditioning |
| `data/mls23lolo5/train_smoke.jsonl` (dgx2) | 216 | 18 | 0 | 19 (9%) | 156 (72%) | 0 | 41 (19%) | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/mls23lolo5p100/dev.jsonl` (dgx) | 429 | 18 | 0 | 117 (27%) | 312 (73%) | 0 | 0 | prompt = first 5 s of target file | encoder_dev: 1 (Q2-cpe18-lolo5p100-factorized) | overlapping rows, not consumed by a ledger job |
| `data/mls23lolo5p100/train.jsonl` (dgx) | 7220 | 23 | 0 | 1699 (24%) | 5508 (76%) | 0 | 13 (0%) | prompt = first 5 s of target file | encoder_train: 1 (Q2-cpe18-lolo5p100-factorized) | (b) encoder distillation with overlapping conditioning |
| `data/mls23lolo5p25/dev.jsonl` (dgx) | 429 | 18 | 0 | 117 (27%) | 312 (73%) | 0 | 0 | prompt = first 5 s of target file | encoder_dev: 3 (Q2-cpe18-lolo5p25-factorized, Q3-cpe18-lolo5p25-factorized-s2, Q3-cpe18-lolo5p25-shuffled) | overlapping rows, not consumed by a ledger job |
| `data/mls23lolo5p25/train.jsonl` (dgx) | 6845 | 23 | 0 | 1572 (23%) | 5256 (77%) | 0 | 17 (0%) | prompt = first 5 s of target file | encoder_train: 3 (Q2-cpe18-lolo5p25-factorized, Q3-cpe18-lolo5p25-factorized-s2, Q3-cpe18-lolo5p25-shuffled) | (b) encoder distillation with overlapping conditioning |
| `data/mls23nobantu/dev.jsonl` (dgx) | 397 | 17 | 0 | 133 (34%) | 264 (66%) | 0 | 0 | prompt = first 5 s of target file | encoder_dev: 2 (F2-cpe17-nobantu-factorized, F4-cpe17-nobantu-shuffled) | overlapping rows, not consumed by a ledger job |
| `data/mls23nobantu/train.jsonl` (dgx) | 6512 | 17 | 0 | 2010 (31%) | 4502 (69%) | 0 | 0 | prompt = first 5 s of target file | encoder_train: 2 (F2-cpe17-nobantu-factorized, F4-cpe17-nobantu-shuffled) | (b) encoder distillation with overlapping conditioning |
| `data/mls23pal/dev.jsonl` (dgx) | 541 | 23 | 0 | 133 (25%) | 408 (75%) | 0 | 0 | prompt = first 5 s of target file | encoder_dev: 1 (B1-cpe23-pal-factorized) | overlapping rows, not consumed by a ledger job |
| `data/mls23pal/test.jsonl` (dgx) | 666 | 23 | 0 | 186 (28%) | 480 (72%) | 0 | 0 | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/mls23pal/train.jsonl` (dgx) | 10425 | 23 | 0 | 2616 (25%) | 7809 (75%) | 0 | 0 | prompt = first 5 s of target file | encoder_train: 1 (B1-cpe23-pal-factorized) | (b) encoder distillation with overlapping conditioning |
| `data/mls23palctl/dev.jsonl` (dgx) | 541 | 23 | 0 | 133 (25%) | 408 (75%) | 0 | 0 | prompt = first 5 s of target file | encoder_dev: 1 (B1-cpe23-palctl-factorized) | overlapping rows, not consumed by a ledger job |
| `data/mls23palctl/test.jsonl` (dgx) | 666 | 23 | 0 | 186 (28%) | 480 (72%) | 0 | 0 | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/mls23palctl/train.jsonl` (dgx) | 10425 | 23 | 0 | 2508 (24%) | 7917 (76%) | 0 | 0 | prompt = first 5 s of target file | encoder_train: 1 (B1-cpe23-palctl-factorized) | (b) encoder distillation with overlapping conditioning |
| `data/mls23prompt/proc/test.jsonl` (dgx2) | 666 | 23 | 0 | 0 | 666 (100%) | 0 | 0 | prompt = 5 s window inside target | eval: 46 (B1-cpe23-pal-eval-nj, B5c-preserve23-adapted-backbone, B5c-preserve23-mixed23, B5c-preserve23-pairings…) | (c) evaluation leakage |
| `data/mls23prompt/proc/train.jsonl` (dgx2) | 8718 | 23 | 0 | 2010 (23%) | 6708 (77%) | 0 | 0 | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/mls23prompt/proc_bantu/test.jsonl` (dgx) | 180 | 6 | 0 | 0 | 180 (100%) | 0 | 0 | prompt = 5 s window inside target | eval: 5 (F2-cpe17-nobantu-eval, F3-nobantu-unseen-click-alv-eval, F3-nobantu-unseen-click-dent-eval, F3-nobantu-unseen-lat-fric-eval…) | (c) evaluation leakage |
| `data/mls23prompt/proc_bantu/train.jsonl` (dgx) | 6512 | 17 | 0 | 2010 (31%) | 4502 (69%) | 0 | 0 | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/mls23prompt/proc_lolo5/test.jsonl` (dgx2) | 150 | 5 | 0 | 0 | 150 (100%) | 0 | 0 | prompt = 5 s window inside target | eval: 6 (L1-cpe18-lolo5-eval, L2-cpe18-lolo5-eval, L3-cpe18-lolo5-eval-a, L3-cpe18-lolo5-eval-b…) | (c) evaluation leakage |
| `data/mls23prompt/proc_lolo5/train.jsonl` (dgx2) | 6720 | 18 | 0 | 1539 (23%) | 5181 (77%) | 0 | 0 | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/mls23prompt/raw/test.jsonl` (dgx2) | 666 | 23 | 0 | 0 | 666 (100%) | 0 | 0 | prompt = first 5 s of target file | eval: 1 (C3-cpe23-prompt-preprocessing) | (c) evaluation leakage |
| `data/mls23prompt/raw/train.jsonl` (dgx2) | 8718 | 23 | 0 | 2010 (23%) | 6708 (77%) | 0 | 0 | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/mls23qc/test.jsonl` (dgx2) | 376 | 23 | 0 | 153 (41%) | 220 (59%) | 0 | 3 (1%) | prompt = first 5 s of target file | eval: 1 (C3-cpe23-retention-qc-prompts) | (c) evaluation leakage |
| `data/mls23qc/train.jsonl` (dgx2) | 8718 | 23 | 0 | 2010 (23%) | 6708 (77%) | 0 | 0 | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/mls23strict/dev.jsonl` (dgx) | 541 | 23 | 0 | 133 (25%) | 408 (75%) | 0 | 0 | prompt = first 5 s of target file | encoder_dev: 1 (N2-cpe23-strict-factorized) | overlapping rows, not consumed by a ledger job |
| `data/mls23strict/test.jsonl` (dgx) | 666 | 23 | 0 | 186 (28%) | 480 (72%) | 0 | 0 | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/mls23strict/train.jsonl` (dgx) | 2935 | 23 | 0 | 838 (29%) | 2039 (69%) | 0 | 58 (2%) | prompt = first 5 s of target file | encoder_train: 1 (N2-cpe23-strict-factorized) | (b) encoder distillation with overlapping conditioning |
| `data/mls23strict3/dev.jsonl` (dgx2) | 541 | 23 | 0 | 133 (25%) | 408 (75%) | 0 | 0 | prompt = first 5 s of target file | encoder_dev: 6 (N3-cpe23-strict3-factorized, N3-cpe23-strict3-shuffled, N4-cpe23-strict3s2-factorized, N4-cpe23-strict3s2-shuffled…) | overlapping rows, not consumed by a ledger job |
| `data/mls23strict3/test.jsonl` (dgx2) | 666 | 23 | 0 | 186 (28%) | 480 (72%) | 0 | 0 | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `data/mls23strict3/train.jsonl` (dgx2) | 2185 | 23 | 0 | 591 (27%) | 1521 (70%) | 0 | 73 (3%) | prompt = first 5 s of target file | encoder_train: 6 (N3-cpe23-strict3-factorized, N3-cpe23-strict3-shuffled, N4-cpe23-strict3s2-factorized, N4-cpe23-strict3s2-shuffled…) | (b) encoder distillation with overlapping conditioning |
| `data/mls4/dev.jsonl` (dgx2) | 240 | 4 | 0 | 240 (100%) | 0 | 0 | 0 |  | encoder_dev: 10 (R3b-cpe-factorized-holdout-g-seed2, R3b-cpe-factorized-holdout-lj, R3b-cpe-factorized-holdout-ng, R3b-cpe-factorized-holdout-nj…); train_py_dev: 9 (FABLE-P1-MLS-GPU-compact, FABLE-P1-MLS-GPU-control, FABLE-P1-MLS-GPU-dgx1-compact, FABLE-P1-MLS-GPU-dgx1-dry-run…) | clean |
| `data/mls4/eval.jsonl` (dgx2) | 480 | 4 | 0 | 480 (100%) | 0 | 0 | 0 |  | eval: 10 (P5C-fable-causal-feature-steering-full, R1-beja-eval, R1t-beja-eval, R3-cpe-heldout-free-running…); py_manifest: 2 (FABLE-P3A-MLS-GPU-counterfactual, FABLE-P3B-MLS-GPU-guided-relabel-compact) | clean |
| `data/mls4/test.jsonl` (dgx2) | 240 | 4 | 0 | 240 (100%) | 0 | 0 | 0 |  | eval: 12 (P5b-comp_L1-holdout-g-wA, P5b-comp_L6-holdout-g, P5b-embshuf-holdout-g, P5b-none-holdout-g…) | clean |
| `data/mls4/train.jsonl` (dgx2) | 1087 | 4 | 0 | 1087 (100%) | 0 | 0 | 0 |  | backbone_adapt: 3 (FABLE-P4-MLS-GPU-es-trill-local-contrast, FABLE-P4-MLS-GPU-es-trill-replay, FABLE-P4-MLS-GPU-es-trill-smoke); encoder_train: 13 (R3-neon-exp2-contextual_atomic_only, R3-neon-exp2-contextual_factorized, R3-neon-exp2-contextual_shuffled_features, R3b-cpe-factorized-holdout-g-seed2…); eval_aux: 1 (P5C-fable-causal-feature-steering-full); interface_train_frozen_backbone: 11 (FABLE-P1-MLS-GPU-compact, FABLE-P1-MLS-GPU-control, FABLE-P1-MLS-GPU-dgx1-compact, FABLE-P1-MLS-GPU-dgx1-dry-run…); py_manifest: 2 (FABLE-P5A-MLS-GPU-layer-probe, R3-P5A-neon-corrected-layer-probe-1000rows) | clean |
| `data/mls7/dev.jsonl` (dgx2) | 420 | 7 | 0 | 420 (100%) | 0 | 0 | 0 |  | encoder_dev: 2 (R3c-cpe7-factorized-holdout-g, R3c-cpe7-shuffled-holdout-g) | clean |
| `data/mls7/test.jsonl` (dgx2) | 680 | 7 | 0 | 680 (100%) | 0 | 0 | 0 |  | eval: 1 (R3c-cpe7-eval-holdout-g) | clean |
| `data/mls7/train.jsonl` (dgx2) | 3803 | 7 | 0 | 3799 (100%) | 0 | 0 | 4 (0%) |  | encoder_train: 2 (R3c-cpe7-factorized-holdout-g, R3c-cpe7-shuffled-holdout-g) | clean |
| `data/mls7d/dev.jsonl` (dgx2) | 334 | 7 | 0 | 334 (100%) | 0 | 0 | 0 |  | encoder_dev: 4 (C2-cpe7-full-factorized, C2-cpe7-multi-factorized, C2-cpe7-multi-factorized-seed2, C2-cpe7-multi-shuffled) | clean |
| `data/mls7d/test.jsonl` (dgx2) | 534 | 7 | 0 | 534 (100%) | 0 | 0 | 0 |  | eval: 8 (C2-cpe7-full-eval-probe-g, C2-cpe7-multi-eval-g, C2-cpe7-multi-eval-nj, C2-cpe7-multi-eval-zh…) | clean |
| `data/mls7d/train.jsonl` (dgx2) | 3073 | 7 | 0 | 3071 (100%) | 0 | 0 | 2 (0%) |  | encoder_train: 4 (C2-cpe7-full-factorized, C2-cpe7-multi-factorized, C2-cpe7-multi-factorized-seed2, C2-cpe7-multi-shuffled) | clean |
| `data/roll_src_ɲ/test.jsonl` (dgx2) | 464 | 16 | 0 | 0 | 464 (100%) | 0 | 0 | prompt = 5 s window inside target | eval_rollout_source: 4 (G2-nj-rollouts, G6-nj-rollouts-strict3s2, G7-nj-rollouts-strict3s4, H1-nj-rollouts-strict3) | (c) evaluation leakage |
| `data/ta2_realign/dev.jsonl` (dgx) | 601 | 24 | 0 | 193 (32%) | 408 (68%) | 0 | 0 | prompt = first 5 s of target file | encoder_dev: 2 (B5b-realign-replayonly800, B5b-realign-ta800) | overlapping rows, not consumed by a ledger job |
| `data/ta2_realign/train.jsonl` (dgx) | 4571 | 17 | 0 | 2347 (51%) | 2134 (47%) | 0 | 90 (2%) | prompt = first 5 s of target file | encoder_train: 1 (B5b-realign-ta800) | (b) encoder distillation with overlapping conditioning |
| `data/ta2_realign/train_replay_only.jsonl` (dgx) | 2300 | 16 | 0 | 76 (3%) | 2134 (93%) | 0 | 90 (4%) | prompt = first 5 s of target file | encoder_train: 1 (B5b-realign-replayonly800) | (b) encoder distillation with overlapping conditioning |
| `data/ta_probe/test.jsonl` (dgx2) | 132 | 1 | 0 | 132 (100%) | 0 | 0 | 0 |  | eval: 4 (C1-ta-upb23-probe-eval, C2-ta-probe-ll, C2-ta-probe-nn, C2-ta-probe-tt) | clean |
| `data/ta_probe/train.jsonl` (dgx2) | 3073 | 7 | 0 | 3071 (100%) | 0 | 0 | 2 (0%) |  | no ledger job (built, not consumed, or consumed outside the ledgers) | clean |
| `run/beja/eval.jsonl` (dgx2) | 291 | 1 | 0 | 291 (100%) | 0 | 0 | 0 |  | eval: 4 (R1-beja-eval, R1t-beja-eval, R3-beja-cpe-zero-shot-quantity, R3c-beja-cpe7-zero-shot-quantity) | clean |
| `run/beja/train.jsonl` (dgx2) | 1319 | 5 | 0 | 1319 (100%) | 0 | 0 | 0 |  | backbone_adapt: 5 (R1-beja-lora, R1-beja-replay_only, R1-beja-table_only, R1t-beja-lora…) | clean |
| `run/kab1/eval.jsonl` (dgx2) | 1582 | 24 | 0 | 1352 (85%) | 230 (15%) | 0 | 0 | prompt = 5 s window inside target | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `run/kab1/kab_eval.jsonl` (dgx2) | 1352 | 1 | 0 | 1352 (100%) | 0 | 0 | 0 |  | no ledger job (built, not consumed, or consumed outside the ledgers) | clean |
| `run/kab1/kab_train.jsonl` (dgx2) | 9793 | 1 | 0 | 9792 (100%) | 0 | 0 | 1 (0%) |  | no ledger job (built, not consumed, or consumed outside the ledgers) | clean |
| `run/kab1/train.jsonl` (dgx2) | 11403 | 24 | 0 | 10067 (88%) | 1248 (11%) | 0 | 88 (1%) | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `run/kab1b/eval.jsonl` (dgx2) | 1554 | 24 | 202 (13%) | 1352 (87%) | 0 | 0 | 0 |  | no ledger job (built, not consumed, or consumed outside the ledgers) | clean |
| `run/kab1b/kab_eval.jsonl` (dgx2) | 1352 | 1 | 0 | 1352 (100%) | 0 | 0 | 0 |  | no ledger job (built, not consumed, or consumed outside the ledgers) | clean |
| `run/kab1b/kab_train.jsonl` (dgx2) | 9793 | 1 | 0 | 9792 (100%) | 0 | 0 | 1 (0%) |  | no ledger job (built, not consumed, or consumed outside the ledgers) | clean |
| `run/kab1b/train.jsonl` (dgx2) | 11200 | 24 | 1045 (9%) | 10067 (90%) | 0 | 0 | 88 (1%) |  | no ledger job (built, not consumed, or consumed outside the ledgers) | clean |
| `run/ta/eval.jsonl` (dgx2) | 612 | 5 | 0 | 612 (100%) | 0 | 0 | 0 |  | eval: 4 (R1ta-base-scan, R1ta-base-scan-r1, R1ta-eval, R1tb-eval) | clean |
| `run/ta/ta_eval.jsonl` (dgx2) | 132 | 1 | 0 | 132 (100%) | 0 | 0 | 0 |  | eval: 2 (P5C4-ta-retroflex-recombination, P5C4-ta-retroflex-recombination-r1) | clean |
| `run/ta/ta_train.jsonl` (dgx2) | 1416 | 1 | 0 | 1416 (100%) | 0 | 0 | 0 |  | no ledger job (built, not consumed, or consumed outside the ledgers) | clean |
| `run/ta/train.jsonl` (dgx2) | 2503 | 5 | 0 | 2503 (100%) | 0 | 0 | 0 |  | backbone_adapt: 6 (R1ta-lora, R1ta-replay_only, R1ta-table_only, R1tb-lora…) | clean |
| `run/ta2/eval.jsonl` (dgx2) | 487 | 24 | 0 | 257 (53%) | 230 (47%) | 0 | 0 | prompt = 5 s window inside target | eval: 5 (B3-ta2-eval-1, B3-ta2-eval-2, B3-ta2-eval-all, B3-ta2-eval-all-r1…) | (c) evaluation leakage |
| `run/ta2/ta_eval.jsonl` (dgx2) | 257 | 1 | 0 | 257 (100%) | 0 | 0 | 0 |  | no ledger job (built, not consumed, or consumed outside the ledgers) | clean |
| `run/ta2/ta_eval_fixed.jsonl` (dgx2) | 257 | 1 | 0 | 257 (100%) | 0 | 0 | 0 |  | eval: 2 (B5-ta2-upb23-on-adapted-backbone, B5b-realign-eval) | clean |
| `run/ta2/ta_eval_text_disjoint.jsonl` (dgx2) | 83 | 1 | 0 | 83 (100%) | 0 | 0 | 0 |  | no ledger job (built, not consumed, or consumed outside the ledgers) | clean |
| `run/ta2/ta_train.jsonl` (dgx2) | 3447 | 1 | 0 | 3447 (100%) | 0 | 0 | 0 |  | no ledger job (built, not consumed, or consumed outside the ledgers) | clean |
| `run/ta2/ta_train_fixed.jsonl` (dgx2) | 3447 | 1 | 0 | 3447 (100%) | 0 | 0 | 0 |  | no ledger job (built, not consumed, or consumed outside the ledgers) | clean |
| `run/ta2/ta_train_used.jsonl` (dgx2) | 2271 | 1 | 0 | 2271 (100%) | 0 | 0 | 0 |  | no ledger job (built, not consumed, or consumed outside the ledgers) | clean |
| `run/ta2/train.jsonl` (dgx2) | 5057 | 24 | 0 | 3722 (74%) | 1248 (25%) | 0 | 87 (2%) | prompt = first 5 s of target file | backbone_adapt: 6 (B3-ta2-lora, B3-ta2-replay_only, B3-ta2-table_only, B3s2-ta2-lora…) | (a) DEFECT: backbone adaptation |
| `run/ta2_disjoint/eval.jsonl` (dgx2) | 487 | 24 | 0 | 257 (53%) | 230 (47%) | 0 | 0 | prompt = 5 s window inside target | eval: 1 (B3-ta2-eval-disjoint) | (c) evaluation leakage |
| `run/ta2_disjoint/train.jsonl` (dgx2) | 5057 | 24 | 0 | 3722 (74%) | 1248 (25%) | 0 | 87 (2%) | prompt = first 5 s of target file | no ledger job (built, not consumed, or consumed outside the ledgers) | overlapping rows, not consumed by a ledger job |
| `run/ta3/eval.jsonl` (dgx2) | 459 | 24 | 202 (44%) | 257 (56%) | 0 | 0 | 0 |  | no ledger job (built, not consumed, or consumed outside the ledgers) | clean |
| `run/ta3/train.jsonl` (dgx2) | 4854 | 24 | 1045 (22%) | 3722 (77%) | 0 | 0 | 87 (2%) |  | no ledger job (built, not consumed, or consumed outside the ledgers) | clean |
