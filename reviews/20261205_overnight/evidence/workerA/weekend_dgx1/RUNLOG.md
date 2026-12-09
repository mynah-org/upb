# DGX1 (worker A) weekend run log — plan reviews/20261204_plan EXECUTION_PLAN.md, owner conditional GO, cap 9.75 GPU-h until Sat 11:00 UTC

## 2026-12-04 21:10 UTC — A00 start
- State found: dgx1 lane RUNNING VI-B-N15-eval (N15-train already PASS 20:44-21:00, i.e. before the plan could move it); dgx1b lane RUNNING PDOSE-RRETRO (scoring stage). Not killed.
- CC2-eval finished INCONCLUSIVE (20:44). VI-B-CC2-summary stays PENDING (CPU, cpu.sh, depends on CC2-eval + N15-eval).
- HELD (status HELD + held_reason, kept in file): VI-B-CC-realign, VI-B-enc-base-eval, VI-B-enc-K1-eval, VI-B-enc-CC-eval, VI-B-CC-enc-summary. Queue backup: regression/weekend_dgx1/persistent_dgx1.before_A00.json.
- No pending zˤ dose entry left on either lane (PDOSE-RZH already PASS 19:46-20:02 UTC).
- N15 cannot be moved behind A10 (already trained); its eval output will serve A40 directly.
- Both queue workers run with --max-runtime-s 28800: dgx1b exits after PDOSE-RRETRO, dgx1 at ~23:00 UTC; relaunch with identical args when needed (one worker per queue).
- A10 balanced selection launched on CPU (a10_select.py = u7_select.py + k ±5 % and q/k position ±10 % gates, core salt core2, seed 20261202, half 1.35 h, a/b/c only).

## 21:21 UTC — A00 closed (GPU 30.6 min charged: N15-eval 20.9 + PDOSE-RRETRO 9.7, overlapping; cap 0.75 h)
- PDOSE-RRETRO PASS 21:09:44 (R1 dose-response, R2 local hold; probe-only). dgx1b worker exited at its 8 h limit (no keep-alive); not relaunched (single GPU lane = dgx1).
- VI-B-N15-eval and VI-B-CC2-eval: generation + CPU scoring completed, but vib_eval.sh line 62 aborted on an unbound VI_ENCODER (harness bug introduced 20:36) -> no results.json/source.json -> queue INCONCLUSIVE, and VI-B-CC2-summary ran with CC2 and N15 missing (VD/RS readings only).
  Fix: line 62 uses ${VI_ENCODER:-} (backup weekend_dgx1/vib_eval.sh.before_fix_2026120421). source.json + results_posthoc.json written from the finished outputs (no regeneration). Old VI_B_CC2.{txt,json} and out_cc2 moved aside (*.superseded_missing_CC2_N15_20261204T2130Z). Summary rerun on CPU: weekend_dgx1/a00/cc2_summary_rerun (detached).
- A10 balanced build PASS (selection, build, order, STIT WARNING-only contracts); PREREG_A10.md written 21:3x; A10-train-a started 21:21:03 on the dgx1 lane, then b, c, A10-eval queued.
- A30 registration done (a30/register.json, A30_STATUS.md): weights/tokenizer/config/licence registered, Mimi 87/87 bit-identical, table 4001 vs 4007; A30 NOT feasible tonight (no re-keyed English IPA parent, no CPE-adapter trainer for a backbone, ta3/hi rows not staged) -> A31/A31F.
- A20 holdout build done (weekend/compose/{ceiling,held}); held alias rows 0, ðˤ tokens 0, prompts alias-free; audit regression/weekend_dgx1/a20/audit_build.json.

## 21:31 UTC — prep complete, queue loaded (dgx1 lane, sequential): A10-train-a/b/c -> A10-eval -> A20-train-held/ceiling -> A20-enc-ho/sh/ceil -> A20-eval -> A31F-train-b -> A31F-eval
- CC2 summary rerun (CPU) COMPLETE: regression/night/VI_B_CC2.{txt,json}. CC2 (as CC) host d +.143 vs N15 +.082: CC2-N15 host +.061 [-.041, .17];
  CC2 donor floor NOT MET (Kabyle-voice ratio .52 of K1); N15 FAIL (cost). VD stays the only PARTIAL (host +.071 [.02,.134] vs K1, floor met).
- A40 resolved without GPU: N15 already trained + evaluated; CC2 vs N15 does not reach Δd ≥ .10 with lower > 0 and CC2 fails the donor floor
  -> CC encoder branch stays HELD for Saturday review. A40F (strongest completed mechanism + comparator, seed 20261203) decided after A31F.
- A31 not runnable tonight (no speaker-summary/4-slot projection in train_vi.py); A30 blocked (A30_STATUS.md) -> A31F per plan, PREREG_A31F.md.
- Scripts CPU-smoked: a10_readout (on worker B U7 outputs), a20_access (CPU, 3 items), a20_score+a20_an (end to end), a20_realign HO (preflight OK).
  Not smoked on CPU: a10_train full dry run (CPU dry run too slow, killed; GPU preflight inside the job passed for arm a), a31f_eval (= a10_eval with one system).

## 23:02 UTC — A10 FAIL (pre-registered rule: powered competent comparison, b ≈ a and c ≈ a) — branch: keep checkpoints, voice path (A31F queued)
- Trainings a/b/c COMPLETE 21:21-22:01 (13.2-13.4 min each, seed 20261202 verified); eval GPU stage 22:01-22:43 (42.2 min), CPU scoring detached, readout 23:02.
- Donor competence (U7S2 native, seeds 11/12): d a .520 / b .523 / c .547 (base ≈ .13, matches worker B base .133 -> cross-worker determinism check OK); every arm ≥ .30.
- Strict held-out host panel (104 heldout q|k pairs, seeds 11+12 pooled): base .034, a .038, b .010, c .038. b−a −.029 [−.077, .010], b−c −.029 [−.072, .010], c−a .000 [−.024, .024].
  b raises host plain FA +.034 [.010, .067] vs a (upper > .05: possible twin cost, not confirmed). Preservation gates a/b/c PASS.
- Scientific reading: at 1,500 steps no arm moves the host-voice probe off the floor; the equivalence is "no transfer in any mixture", consistent with U7 sentinel. Speaker-diversity reading not supported (c ≈ a).
  Acoustic reuse claim not testable (host cells calibrated for false alarm only). Outputs: a10/A10.{txt,json}, A10_s2.{txt,json}.
- Checkpoints: worker-runtime/dgx1/runs/A10-train-{a,b,c}-*/train/delta_001500.safetensors (a sha 564c56ac…).
- GPU so far 2.20 h (A00 0.51, A10 1.37). A20-train-held COMPLETE 22:43-22:57, merge PASS (merged sha 7c4df571…); ceiling training running.

## 00:33 UTC — A20 FAIL (pre-registered rule) — branch: A31F (queued), hold representation scale
- Backbones held/ceiling 22:43-23:11 (14.4 + ~13 min), merges PASS (held merged 7c4df571…); encoders HO/SH/CEIL 23:11-23:46 (11.6-11.8 min each,
  HO/SH removed_train_rows = 0); eval GPU 23:46-00:14 (27.3 min); CPU probes + readout 00:3x. Preservation gates held/ceil PASS; EOS clean.
- Ceiling valid: ceil+facc ðˤ|ð d .797 [.693, .901]; ceil+table .649. Seen emphatic learned by the held arm: held+fac zˤ|z .443 (≥ .30 and ≥ .5 × .842).
- Held-out phone: held+fac d .046 [−.016, .108] (hit .063); floor held+upb .000; HO − F .046 [−.048, .140]; upper d_HO .108 < half ceiling .399
  and upper gain < .15 -> FAIL: the factorized interface does NOT compose ð + pharyngealized onto an unseen /ðˤ/ after backbone + interface holdout.
- Control anomaly: shuffled-feature control held+shuf d .169 [.071, .267] > HO (HO − SH −.123 [−.239, −.007]); no PASS path affected; report.
- Exploratory (not pre-registered as decision): held+TABLE path d .131 [.038, .224] (ceiling table .649). The Mixed23 tokenizer splits ðˤ into
  pieces "ð" + "ˤ" and zˤ into "z" + "ˤ" (verified), so the held backbone receives a trained "ˤ" piece from zˤ/sˤ/tˤ/rˤ: a small piece-level
  composition signal (~20 % of ceiling) exists on the table path while the factorized encoder path shows none. Worth a pre-registered follow-up.

## 00:54 UTC — A31F FAIL (pre-registered A31 rule); A40F-single queued; GPU idle 00:43-00:53 corrected
- Status taxonomy used from here on, kept separate: TECHNICAL_FAILURE (tool/wrapper/env) / BLOCKED (missing prerequisite) /
  INCONCLUSIVE (evidence insufficient) / FAIL (scientific, by the pre-registered rule). A30 = BLOCKED (NOT TESTED), A31 = BLOCKED (NOT TESTED).
  A10, A20, A31F = FAIL for the TESTED configurations only. VI-B CC2/N15 eval = TECHNICAL_FAILURE (harness, repaired post hoc, no rerun needed).
- A31F (train_vi --target-voice-drop .5 on the A10 b manifest, seed 20261202): train 00:13-00:27, eval GPU 00:27-00:42, readout 00:53.
  donor d .462 vs neutral b .523 (ratio .88 < .90) -> donor-degradation clause; host d−b +.005 [−.034, .043] also excludes +.10. Preservation PASS.
  Reading: in this tested configuration prompt dropout does not create host-voice transfer at 1,500 steps and costs ~12 % donor d.
- GPU was idle 00:43-00:53 waiting on the A31F CPU readout (coordinator flagged). Fix: A40F-train-n (N15 kab1b seed 20261203, plan default
  comparator) queued 00:45 before the readout (PREREG_A40F amendment), A40F-train-d (VD 1500 seed 20261203) queued one job ahead;
  branch rule then gave A40F-single (A31F not PASS) -> A40F-eval-n/-d + CPU summary queued.
- Rollover (plan: unused time into specified paired replications): A10F (frozen U7 mixtures, seed 20261202) queued behind A40F, PREREG_A10F.md.
- A20 anomalies kept OPEN, no new representation strategy tonight: (1) shuffled-feature control above HO; (2) table-path piece-level
  ðˤ = "ð"+"ˤ" signal d .131. Piece-level follow-up to be pre-registered/staged only.

## 01:15 UTC — prerequisites recovered on CPU; queue extended (one GPU job always ahead)
- A31 prerequisite RECOVERED: train_vi_a31.py / a31_gen.py (mk_a31.py patches), CPU smokes PASS (both arms, 3 steps; generator smoke OK).
  Third A31 arm (twin margin) still BLOCKED. A31 preregistered (PREREG_A31.md) and queued ahead of the A10F rollover.
- A30 recovery: still BLOCKED (NOT TESTED); EU recipe ancestors s4..s10 found on worker A (not the English parent); details a30/A30_STATUS.md.
- A20P piece-level follow-up STAGED only (a20/STAGED_A20P_piece_level.md), needs review.
- Queue: A40F-train-n (running) -> A40F-train-d -> A40F-eval-n/-d -> A40F-summary (CPU) -> A31-train-i/-p -> A31-eval -> A10F-train-a/b/c -> A10F-eval.

## 02:00 UTC — owner directives 01:40: A31 replication, encoder realignment (KR5R, B20 on A), A30 stays BLOCKED
- A31R (seed 20261203, both arms, same manifest/steps/eval): PREREG_A31 amendment 1 written before any A31 generation; per-seed + pooled
  (a31_pooled.py, descriptive); seed-20261202 verdict stands. Placed BEFORE A10F (reason in the amendment: A10F replicates a FAIL on
  confounded frozen mixtures; a mechanism replication decides direction -> more information per GPU-h).
- (a) KR5R: preservation of the replay-only realigned encoder KR3 (never measured; KR5 covered KR2 only). PREREG_KR5R.md; job =
  kr_preserve.sh copy (outputs KR5R_preserve), kab_preserve_an rule unchanged. CPU smoke: preflight OK, full smoke running.
- (b) B20 on A (B11 pairing): prerequisites copied B->A directly (worker-to-worker, never via the Mac) with sha manifests: B11 delta +
  ta3/ta3_x manifests 9/9 OK, 1,333 Tamil wav OK. Merged B11 teacher PASS (5fcce1d9…). Data built (b20_build.py); control frames +11 %
  (±5 % not attainable with equal rows; stated deviation). PREREG_B20A.md. CPU smokes (realign 2 steps, eval end-to-end with B5b encoders) running.
- (c) C-MERGE/B25 realignment: NOT started ((a) and (b) not finished; no delta copied).
- A30: BLOCKED (NOT TESTED); ancestor-s4 2x2 not started (needs review); A30_STATUS.md unchanged for the Sol review.
- Queue: A40F-eval-d (running) -> A40F-summary (CPU) -> A31-train-i/-p -> A31-eval -> KR5R -> A31R-train-i/-p -> A31R-eval -> B20A-enc-ta/-ctl
  -> B20A-eval -> A10F (x3 + eval). A10F GATE: it starts only if GPU used ≤ 8.3 h at that moment (else HELD with reason; projected
  total with A10F ≈ 9.5 h, too close to the 9.75 cap for a low-information replication).
- Correction: GPU idle 00:43-00:53 UTC (not 00:46) while waiting on the A31F CPU readout.

## 02:10 UTC — A40F-single INCONCLUSIVE (pre-registered A31 absolute rule); smokes for KR5R / B20A PASS
- A40F trainings N15s3 / VD3 (run/kab1b, seed 20261203, 1,500 steps) 00:53-01:24, evals 01:24-02:06, summary 02:06 (a40f/A40F_single.txt).
  Host (H1KV-x, 98 pairs): VD3 .102 vs N15s3 .112 -> VD − N15 −.010 [−.076, .053] (upper < .10). Kabyle-voice d VD3 .265 vs N15s3 .276
  (ratio .96, no degradation) but BELOW the .30 donor floor -> not a competent comparison -> INCONCLUSIVE (insufficient donor competence
  at 1,500 steps). Preservation PRESERVED for both. In-language: VD3 retention ≥ N15 (q|k .47 vs .52, zˤ|z .88 vs .75).
  Reading: at the matched 1,500-step dose and a new seed, target-voice drop gives no host gain over its neutral control on the
  single-donor plan; together with A31F (mixed donor, same direction) the earlier VD PARTIAL (4,000 steps, vs K1) is not reproduced at 1,500.
- KR5R CPU smoke: COMPLETE (gen rc 0, analysis rc 0, kab+realign_replay verdict path exercised). B20A smokes: realign 2-step COMPLETE
  (teacher sha = merged B11 5fcce1d9…); eval end-to-end COMPLETE (generation, voice_cos, Tamil probes, readout; 1 item -> no eligible cell, expected).
- A31-train-i started 02:06. GPU used 5.11 h.

## 03:05 UTC — A31 (seed 20261202) FAIL by the pre-registered rule (pool vs identity); exploratory lead registered for the replication
- Trainings identity 02:06-02:17, pool 02:17-02:29 (seed 20261202 verified; delta shas b5eef872… / ef41a43c…; voice_summary modules saved
  at 500/1000/1500); eval GPU 02:29-02:54 (24.6 min), gates a/b PASS, readout a31/A31.txt.
- Decision: pool − identity host −.034 [−.082, .014] -> powered competent result excludes +.10 -> FAIL (for the tested pool design).
  Donor (U7S2) identity .562, pool .527 (A10 b neutral .523): no donor cost.
- EXPLORATORY (PREREG_A31 amendment 2, registered before any A31R generation; a31/A31_vs_neutral.txt): both 4-slot layouts sit above the
  matched raw-prompt neutral on host voices: identity − neutral +.091 [.024, .154], pool − neutral +.058 [.000, .120]; identity − base +.067
  [.005, .135]. Not a claim: "replicated" only if identity − neutral lower > 0 in BOTH training seeds (A31R runs next).
- KR5R running since 02:54. GPU used 5.95 h.

## 04:12 UTC — KR5R PASS (PRESERVED); A10F HELD by its budget gate
- KR5R 02:54-04:05 (71.2 GPU-min; estimate was 30-40 -> underestimated, charged in full). rc gen 0 / analysis 0.
  Decision of record "kab+realign_replay vs base+upb": PRESERVED, mean −.0093 [−.0248, .0042], n 164 calibrated (frozen rule).
  Within-run check: KR2 primary "kab+realign vs base+upb" PRESERVED −.0071 [−.0249, .013] (reproduces KR5). Italian cell for the
  replay-only encoder +.013 [−.006, .035] (no flag). The thin KR5 Italian flag belongs to KR2 (kab+realign − base+upb) and reproduces exactly in this run
  (+.050 [.005, .116], KR5R_preserve.txt line 55): the Italian warning is specific to the Kabyle-row realignment, not the replay-only one. Outputs regression/night/KR5R_preserve.{txt,json}.
- GPU used 7.14 h. A31R-train-i running since 04:05. Projection: A31R ~0.95 h + B20A ~0.65 h -> ~8.75 h > the 8.3 h A10F gate ->
  A10F entries set HELD (reason in queue). Margin to the 9.75 cap kept for B20A overrun.

## 05:05 UTC — A31R (seed 20261203) FAIL by rule; amendment-2 exploratory lead REPLICATED in both training seeds
- Trainings identity 04:05-04:17, pool 04:17-04:29 (seed 20261203 verified; delta shas 44c8e842… / 6a42a031…), eval 04:29-04:55 (25.9 min),
  gates a/b PASS, generation COMPLETE x4. Readout a31/A31R.txt.
- A31R verdict FAIL: pool donor d .446 < .9 × identity .556 (donor-degradation clause); pool − identity host −.019 [−.067, .024] also
  excludes +.10. A31 (seed 20261202) FAIL stands. Pooled over both training seeds (descriptive, a31/A31_pooled.txt): pool − identity
  −.026 [−.065, .007]; donor identity .559, pool .487.
- Amendment 2 (EXPLORATORY, registered 03:05 before any A31R generation): identity − matched neutral (A10 b, raw prompt, same manifest
  and panels) host d: seed 20261202 +.091 [.024, .154]; seed 20261203 +.082 [.029, .139]; identity FA ≤ neutral FA in both
  (−.029, −.019). Rule "lower > 0 in BOTH training seeds" met -> REPLICATED (exploratory). Pool − neutral +.058 [.000, .120] / +.062 [.014, .111].
  Donor competence kept by identity (.562 / .556 vs neutral .523); frozen preservation gate (incl. voice-similarity drop ≤ .02 on
  eval_replay) PASS for every A31 arm.
  Limits: host q|k cells are calibrated for false alarm only (probe endpoint; no positive-class / listening evidence); absolute host d
  stays small (~.09); the neutral arm has one training seed; the 4-slot layout changes the prompt for every request (no legacy bypass);
  mechanism unknown (fewer prompt frames -> weaker voice binding is one hypothesis). For Saturday review: candidate follow-up =
  identity-layout vs raw-prompt neutral at a second neutral seed + a positive-class-validated host cell / blind listening.
- GPU used 7.97 h at 04:55. B20A-enc-ta running since 04:54.
- 05:15 UTC: PREREG_A31 amendment 3 (exploratory): seed-matched raw-prompt neutral A31N (train_r1, A10 b manifest, seed 20261203)
  queued after B20A-eval, budget gate 9.10 h inside the job (~0.5 GPU-h). Reason: the replicated identity − neutral lead compares
  seed-20261203 identity with a seed-20261202 neutral; this closes that gap. a31_vs_neutral.py writes its merge under its own output
  prefix (no writes into other runs). C-MERGE/B25 realignment (c) not started: (a) KR5R done, (b) B20A still running; remaining budget
  after B20A + A31N (~0.55 h) does not cover a third realignment + eval with margin.

## 05:20 UTC — B20A-enc-ta COMPLETE; B20A-enc-ctl TECHNICAL_FAILURE (harness) -> fixed, rerun queued behind A31N with a budget gate
- B20A-enc-ta 04:54-05:11 (16.1 min; teacher sha 5fcce1d9… = merged B11; COMPLETE).
- B20A-enc-ctl 05:10:54-05:11:00: queue status INCONCLUSIVE = PREFLIGHT_FAILED (stage trainer): "insufficient train rows: 6" — my
  control PREFLIGHT manifest (16 replay rows) had too few rows with a same-speaker prompt. TECHNICAL_FAILURE (wrapper data), not a
  result. Fix: new control preflight = 8 speakers x 2 rows (old dir moved aside *.superseded_too_few_prompted_rows_0512Z); CPU smoke
  running. Rerun ids B20A-enc-ctl-r + B20A-eval-r (b20_eval_r.sh = b20_eval.sh pointing at the -r control; outputs B20A_with_control),
  queued AFTER A31N, each behind gate.sh (control ≤ 9.15 h used, eval ≤ 9.45 h used; else PREFLIGHT_FAILED stage budget_gate = BLOCKED).
- B20A-eval (running since 05:11) evaluates table / S1 / realign_ta only (control SKIPPED, logged by the job); it remains the decision
  record for the pre-registered B20 rule (which does not depend on the control); R − C is the mechanistic reading, deferred to B20A-eval-r.
- Order now: B20A-eval -> A31N-train-b -> A31N-eval -> B20A-enc-ctl-r -> B20A-eval-r. A10F HELD. GPU used 8.15 h at 05:11.

## 05:33 UTC — B20A (B20 on worker A, B11 pairing) INCONCLUSIVE by the pre-registered rule (one bound short on precision)
- B20A-eval GPU 05:11-05:19 (7.7 min; table / released S1 / realign_ta on B11, 107 ta3_x items x seeds 11/12 = 214 per system),
  probes + readout 05:32 (b20/B20A.txt). Control arm absent here (TECHNICAL_FAILURE, rerun queued).
- Primary ɻ|r (USABLE, n marked 40-46 / plain ~280): table d .900, released S1 .071, realigned .899.
  R − S1 +.828 [.712, .944] (lower > 0: met); R − table −.001 [−.121, .119] (lower −.121 < −.10: NOT met, by .021; binomial unpaired
  precision at ~45 marked tokens); plain FA R − table +.007 [−.010, .024] (met); clip/EOS: no max-frame and no ≤3-frame outputs for R
  (S1 has 4.7 % ≤3-frame clips); voice_cos R .967 vs table .970 (drop .002, met). -> INCONCLUSIVE: non-inferiority to the table not established.
- Secondary cells (all eligible): ʈ|t, ɖ|d, ɳ|n, ɭ|l: realigned within the CIs of both table and S1 (S1 already reaches these).
- Reading: realigning the released encoder onto the actual B11 backbone restores access to the acquired ɻ (S1 .07 -> .90, equal to the
  table point estimate) without FA, clip or voice cost; deciding the plan's −.10 non-inferiority bound needs more ɻ tokens, or a paired
  token-level interval. Worker B's own B20 is not superseded; this is a worker-A record (encoder run B20A-enc-ta-20261205T055446Z).
- GPU used 8.51 h. A31N-train-b COMPLETE 05:18-05:32; A31N-eval running.

## 05:55 UTC — A31N (seed-matched raw-prompt neutral, amendment 3): the identity lead is NOT replicated under a seed-matched control
- A31N-train-b 05:18-05:32 (seed 20261203 verified, delta sha 3b07afae…), eval 05:32-05:48 (15.2 min; generation COMPLETE x4; gate d PASS),
  readout a31/A31N.{txt,json} (a31_vs_neutral.py with the A31N run as neutral source; merge written under its own prefix).
- Neutral seed 20261203 host d .038 [.000, .082] (the seed-20261202 neutral was .010). Seed-matched: identity(s3) − neutral(s3)
  +.053 [−.000, .106]; pool(s3) − neutral(s3) +.034 [−.010, .077]. Amendment-3 rule (lower > 0 with the seed-matched neutral) NOT met
  (lower bound 0.000) -> "not replicated under a seed-matched control". Donor (U7S2) of the new neutral .475 (vs identity .556 / .562).
- Updated reading of the A31 lead: part of the earlier identity − neutral gap came from a low seed-20261202 neutral; identity stays
  above base in both seeds (.101 / .091 vs base .034) and above both neutrals in point estimate (+.053 to +.091), but the evidence is
  at the edge of the interval and on a probe endpoint calibrated for false alarm only. Recorded as an OPEN lead for review, no claim.
- GPU used 8.87 h. B20A-enc-ctl-r passed its 9.15 h gate and is running (since 05:47); B20A-eval-r behind its 9.45 h gate.

## 06:25 UTC — B20A with control; GPU idle from 06:13 (reason below); final summary
- B20A-enc-ctl-r 05:47-06:04 (16.0 min, gate passed at 8.76 h; COMPLETE), B20A-eval-r 06:04-06:14 (9.8 min, gate passed), readout
  b20/B20A_with_control.txt. Table / S1 / realigned rows reproduce B20A exactly (deterministic regeneration). Matched replay-only control
  on ɻ|r: C d .058 (S1 .071); R − C +.841 [.731, .951] -> the Tamil rows, not replay-only realignment onto the B11 teacher, restore ɻ
  access. Control has 2.3 % ≤3-frame clips (S1 4.7 %, R 0 %). B20A verdict of record unchanged: INCONCLUSIVE (R − table lower −.121).
- GPU IDLE since 06:14 UTC, one-line reason: remaining budget 0.56 GPU-h (9.19 of 9.75 used) does not cover any approved item with
  margin — A10F (1.4 h) HELD by its gate; C-MERGE/B25 realignment needs a delta copy + prereg + smoke + eval (> 0.6 h, not prepared);
  A20P piece-level follow-up and the ancestor-s4 2x2 need review. No new job queued (owner: do not burn budget).

### Final verdicts (taxonomy: FAIL = scientific by pre-registered rule; INCONCLUSIVE; BLOCKED; TECHNICAL_FAILURE)
- A00: done (0.51 h). VI-B CC2/N15 evals TECHNICAL_FAILURE (vib_eval.sh unbound var) -> repaired post hoc, no regeneration; CC2 summary rerun.
- A10 (core2, seed 20261202, k-balanced): FAIL for the tested mixtures (b ≈ a, c ≈ a; all at the host floor; donors ≥ .52).
- A20 (ðˤ held out of backbone + interface, audited): FAIL for the factorized interface (d_HO .046 vs ceiling .797). OPEN: shuffled > HO
  anomaly; table-path piece-level signal .131 (staged A20P, not run).
- A30: BLOCKED (NOT TESTED). A31F: FAIL (donor −12 %, no host gain). A40: resolved without GPU (CC2 below bar; CC branch HELD).
- A40F-single (VD vs N15, seed 20261203): INCONCLUSIVE (donor .265 < .30; host VD − N15 −.010 [−.076, .053]).
- A31 (4-slot pool vs identity) seed 20261202 FAIL, seed 20261203 (A31R) FAIL; third arm (twin margin) BLOCKED.
  Exploratory identity − raw-prompt neutral: +.091 / +.082 vs the seed-2 neutral, +.053 [−.000, .106] seed-matched -> OPEN lead, not replicated.
- KR5R: PASS / PRESERVED (replay-only realigned encoder). B20A: INCONCLUSIVE (ɻ restored S1 .07 -> .90 = table; non-inferiority bound
  missed by .021); control shows the restoration needs the Tamil rows. A10F: HELD (budget gate, BLOCKED by budget).
- GPU total 9.19 h of 9.75 (ledger GPU_LEDGER.tsv; lane wall time charged in full).
