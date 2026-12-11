# EOS repair of an adapted backbone without damage to other languages (worker B, 2026-12-04)

Agent session on worker B (`ssh dgx2`), lane-2 queue only (`queues/persistent_dgx2b.json`, worker `dgx2b`). Files:
`~/fable-upb-staging/regression/eos_repair/` (all new). Pre-registration: `regression/eos_repair/PREREG_20261204.md`,
hashed with every script it relies on in `ER_FROZEN_sha256.txt` (each job re-checks the hashes and refuses to run if
anything changed). Frozen rules unchanged: `regression/adapt_gate.py` sha dd3d752c, `regression/preserve_gate.py`,
thresholds, items, prompts, seeds. Evidence = recogniser, probes, frame counts, EOS logits; **no listening**.

## 1. What the existing files already say (CPU reads, before pre-registration)

- **TAE2 was not a Tamil-only fit.** Its dump (TAE-dump, 304 rows, 222 labelled; 171 fit items) contains 108 non-Tamil
  fit items (playbook words, carriers, short sentences, <= 8 s MLS sentences) + 63 labelled Tamil training rows. The
  difference is the **prompt path**: non-Tamil items were generated with the playbook's prepared voice prefix
  (`prompt_guard.voice_latents`, up to 10 s, voicebank voices); the gate generates with `tts.voice_latents` (first 5 s
  of the same-speaker prompt from `assign_prompts`). Only the Tamil rows used the gate's prompt path.
- **The TAE2 damage is selective.** PX-ta-eval records, lora4000eh / lora4000 frame ratio: Tamil items median .94–.98
  (< .8 in 1–9 %); non-Tamil replay items < .8 in 21–50 % (median am .30, es .57, zu .59, xh .61, pl .72, fr .74, it
  .75). Full gate: frames_rel_replay −.275, last phone missing +.263, content +.038. The refit head (bias −0.34 →
  +4.90, cos .92) fires inside non-Tamil utterances; it also made Tamil empties WORSE (17 vs 11 twin pairs <= 3 frames).
- **The Tamil spike is absent from every row-disjoint fit set**: original head early on the 60 short Tamil training
  rows of TAE-dump = 0 / 34 labelled. No refit fitted on training rows can see the frame-1–2 spike of the two
  short-item eval speakers.
- **Replay-only empties are <= 3-frame outputs on the target language**: B9 replay1500 66 / 620 Tamil pairs; K1
  replay4000 115 Kabyle + 4 Amharic of 950. CPU test (ta_eos): a 10-step floor turned only 10 / 36 replay1500 failures
  into normal speech.
- The gate's `empty` = "no recognised phone", so a stop floor cannot pass it by emitting silence or babble.
- Main lane state (read, not touched): PX selectors both FAIL; `CUM3-prep` requires PASS, so the whole CUM3 chain
  will stay PENDING — worker B's main lane is idle. **CUM3's own EOS refit (`regression/cumulative3/eos_dump_cum3.py`)
  is a copy of the TAE dump with the same playbook prompt path**, i.e. it would inherit the mismatch of H2 if it ever
  runs.

## 2. Mechanism hypotheses (pre-registered)

- **H1 (Tamil empties)**: a transient false-positive EOS at decoder steps 1–2 on short items; a no-stop prior on the
  first k steps removes it without touching any other output; it cannot fix the one-word prompt-echo items.
- **H2 (TAE2 damage)**: regime mismatch — the head was refitted on non-Tamil states produced under a different prompt
  path than the gate serves. A refit on trajectories generated exactly as the gate generates should keep non-Tamil
  stops. Alternative H2b: length extrapolation (no sentence > 8 s in the TAE fit).
- **H3 (replay-only arms)**: their target-language empties are not a stop-calibration failure: a floor removes the
  <= 3-frame outputs but the gate's empty / content dimensions stay failed.

## 3. Arms (chosen, with reasons)

| arm | mechanism change | why this one |
|---|---|---|
| **F** no-stop prior, k = 6 | decoder cannot stop in the first 6 steps; head and weights unchanged | cheapest; matches H1 exactly (transient spike, N5 = N10 = N20 identical in the CPU test); k taken from `SHORT_SAFE["min_frames_before_eos"]`, not tuned; by construction cannot change any output that is > 8 frames (harness-checked) |
| **R** regime-matched multilingual refit | same D1 fit tool and L2 as TAE2; ONLY the trajectories change: every item through the gate's prompt path, 8 train_replay rows per non-Tamil language, no length cap, + TAE's 100 Tamil rows | tests H2 directly (the single variable is the regime) and gives a general post-adaptation refit recipe that is valid for the served regime |
| **RF** | R head + F | reported combination |
| F on replay-only checkpoints | B9 replay1500 (Tamil), K1 replay4000 (Kabyle) | tests whether the repair is a general post-adaptation step (H3) |
| not run: joint `out_eos` training | — | nothing to learn: the spike is absent from every row-disjoint training set; only if F and R fail |
| not run: guidance (tv3, 2×4→3) | — | changes the served regime for every language and the onset; A9 shows no dominant rule; follow-up |

Implementation: `er_gen.py` wraps the unchanged `p4_acquisition/generate_acquisition.py` (same items / prompts /
seeds / delta contract / output schema) with a tap on `out_eos` (`ER_FLOOR`, `ER_HEAD` per model name, per-utterance
EOS logits logged). The R head is applied in memory, never written into a delta, never a training parent.
`er_jobs.sh` mirrors `ta2_eval.sh`, `preserve_gate.sh`, `adapt_gate.sh` with RUNS pinned to lane 2 and all outputs in
lane-2 run dirs or `regression/eos_repair/gates/<eval run>/` (nothing written to `regression/night/`).

## 4. Queue (lane 2, appended 11:37 UTC host time; run ids carry local time +1 h, run in this order; one lane worker, so my GPU jobs never overlap)

| id | what | est. | ETA (UTC) |
|---|---|---|---|
| ER-F-ta-eval | ta3_x all 570 items × 11/12: base (F), lora4000f = B11 lora4000 + F; harness vs PX-ta-eval | 45 GPU-min | ~12:25 |
| ER-F-ta-probes | frozen preserve gate + detached Tamil probes | CPU | ~12:25 |
| ER-R-dump | regime-matched trajectories, ~276 items | 30 GPU-min | ~12:55 |
| ER-R-fit | CPU: fit (eos_fit_copy.py, L2 1e-3) + `er_offline.py` (H2 mechanism + screen); COMPLETE only if the screen passes | CPU | ~13:00 |
| ER-R-eval | only if screen passes: base, lora4000r, lora4000rf on ta3_x all | 55–60 GPU-min | ~14:00 |
| ER-R-probes | preserve gate + probes | CPU | ~14:00 |
| ER-F-rta-eval | ta3 120/role × 11/12: base (F), replay1500f (B9 replay-only + F); harness vs B9-ta3-eval | 25 GPU-min | ~14:25 |
| ER-F-rkab-eval | kab1b 120/role × 11/12: base (F), replay4000f (K1 replay-only + F); harness vs K1-kab1b-eval-2 | 30 GPU-min | ~14:55 |
| ER-F-r{ta,kab}-probes | preserve gates + probes | CPU | — |
| ER-F-ta / ER-R / ER-F-rta / ER-F-rkab -fullgate | frozen adapt_gate.py on each evaluation (WAIT_S 9000 for probes) | CPU | ~15:00–15:30 |

Total ≈ 2.9 GPU-h (budget 4). The lane-2 worker's max runtime ends at ~19:21 UTC, so there is margin. No memory guard
exists in `jobs/`; generation runs one utterance at a time (batch 1), and the main lane is idle (see §1).
Outputs: `worker-runtime/dgx2b/runs/ER-*`, gates under `regression/eos_repair/gates/<eval run>/{preserve_gate.json,
probes.json, adapt_gate.{json,txt}}`, harness `ER-*-eval-*/harness.json`, per-utterance EOS logits
`ER-*-eval-*/eos_logits.jsonl`. Exact entries: `regression/eos_repair/entries_er.json`; queue before the append:
`queue_dgx2b_before_append.json`.

## 5. Smokes (CPU, exact scripts; `regression/eos_repair/smoke/`)

- `er_dump.py`: 2 items (am, sn), dump + labels written (1 labelled, 1 asr_mismatch); every item used the gate's prompt path.
- `er_gen.py`: 4 items × 3 models; the model-name mapping works (floor only on the floored model, head only on the
  head model). Unit checks: the in-memory head gives the same logits as TAE2's out_eos delta path (max diff 0.0); the
  floor suppresses exactly steps 0–5 and lets step 6 through; base is untouched.
- `er_jobs.sh eval` (CPU, scoring skipped) → harness written. CPU numerics: 25 % of frames identical (INVALID, expected:
  the ta_eos CPU test measured 27 % CPU/GPU parity). **GPU preflight of ER-F-ta-eval: 8 / 8 outputs bit-identical
  in frame count to PX-ta-eval for both base and lora4000f** (one capped by preflight max-frames 60), so the harness
  should be valid on GPU.
- `er_jobs.sh probes` / `fullgate` on a symlink to PX-ta-eval (WAIT_S 0): they reproduce PX's verdicts exactly
  (lora4000eh content FAIL +.038, empty +.025; lora4000 content PASS; contrast INCONCLUSIVE without probes, as the
  gate specifies). So the wrapper does not change the gate.
- `er_offline.py` on TAE-dump (TAE2's own trajectories): reproduces TAE2's fit report (non-Tamil early .019 → .031) →
  mechanism label NOT_REPRODUCED **on its own regime**. This is expected: the damage should appear only on states from
  the gate's regime, and ER-R-fit measures exactly that.

## 6. Results

None yet at the time of writing (11:40 UTC; ER-F-ta-eval is generating). Reading rules: PREREG §5. Summary of what each
outcome would mean:
- lora4000f full gate: PASS → H1 repaired with no refit at all. Empty still FAIL with ≤ 3-frame outputs down ≥ 50 % →
  PARTIAL (the remaining failures are the one-word prompt-echo items). Every other dimension must match lora4000's PX
  verdicts (harness-guaranteed for outputs > 8 frames).
- ER-R-fit `mechanism`: REGIME_MISMATCH_SUPPORTED / LENGTH_EXTRAPOLATION / NOT_REPRODUCED / MIXED (the rule is in the
  `er_offline.py` docstring). Free running, H2 is SUPPORTED if lora4000r's content and frames_rel_replay PASS where
  TAE2 FAILED on the same items.
- replay1500f / replay4000f: the floor counts as a general post-adaptation step only if both reach empty ≠ FAIL with no
  newly failed dimension. Expected: H3 (the replay-only failure is not about stopping).

## 7. Conclusions so far (kept separate)

- **Scientific (from existing data, CPU):** TAE2's damage is selective to non-Tamil utterances inside the gate's
  regime. Its fit data differ from the gate in prompt path, not in language coverage, so "Tamil-only refit" is the
  wrong label for it. A refit cannot address the Tamil frame-1–2 spike, because no row-disjoint fit set contains it.
- **Engineering:** an EOS refit is valid only for the regime its trajectories came from (EOS playbook §2, now with a
  concrete failure). CUM3's EOS steps copy the TAE dump and would repeat the mismatch: change them to
  `er_dump.py`-style items before CUM3 runs. A floor has to be part of the served decoder to count as a repair; the
  release short-text policy already has one (`SHORT_SAFE`, k = 6), but the gate does not use it.
- **Release-readiness:** nothing is adopted or published. Any repaired candidate still needs: listening; the served
  release regime (SHORT_SAFE = cfg 3 + 10 s prepared prefix, which this work does not measure); contrast preservation
  of the 23 original languages (NOT_MEASURED by the gate).

## 8. NOT VERIFIED
- Every result in §6 (queued and pending).
- Whether F and the R head behave the same under the release regime (cfg 3, prepared prefix).
- Speaker × length confound of the Tamil short items (2 speakers).
- The joint `out_eos` training arm and the guidance arms (not run, reasons in §3).

## 9. KC-4000 shortening (Kabyle t4000 / k2c4000; coordinator extension, 2026-12-04)

PX-kab-fullgate: t4000 and k2c4000 pass content, twins and onset. Completeness is blocked only by frames_rel_replay:
−.069 [−.102, −.034] for t4000 and −.078 [−.111, −.044] for k2c4000. That is INCONCLUSIVE under the rule (|mean| ≤ .10
but the lower bound is past −.10), not FAIL.

**Step 1: CPU decomposition of the existing PX-kab-eval outputs, with no generation.**
- The rule was pre-registered before running it: `regression/eos_repair/PREREG_ER2_20261204_step1.md` and the
  `er2_decompose.py` docstring, both hashed in `ER2_step1_sha256.txt`.
- Data: 202 replay items × seeds 11/12, paired against base. Durations come from STIT energy estimates; phone counts
  from recogniser hypotheses.
- Output: `regression/eos_repair/er2_decompose.json`.

| t4000 vs base (item bootstrap) | mean [95 % CI] |
|---|---|
| duration, relative | −.069 [−.103, −.034] |
| duration, s | −1.03 [−1.57, −0.56] |
| trailing silence, s | **−0.72 [−1.16, −0.34]** |
| leading silence, s | −0.04 [−0.07, −0.01] |
| speech span (incl. internal pauses), s | −0.26 [−0.65, +0.03] |
| longest internal pause, s | −0.18 [−0.47, +0.01] |
| recognised / reference phones | **+.011 [+.002, +.022]** (nothing lost) |
| last reference phone reached | +.027 [−.012, +.069] |
| phone error | +.006 [−.003, +.016] |
| share of the duration loss in lead + trail | **74 %** (k2c4000: 81 %) |

- **Pre-registered verdict: TRAIL for both models.**
- Post-hoc and descriptive (`er2_posthoc.py`, not part of the rule): with each output's trailing silence removed, the
  duration ratio is −.006 [−.027, +.016] for t4000 and −.004 [−.025, +.016] for k2c4000.
- Base trails more than 0.6 s on 37.6 % of replay outputs; t4000 does on 14.9 % and k2c4000 on 13.9 %.
- The loss is concentrated where base trails seconds of silence: cs −4.5 s, ko −3.6 s, lg −5.8 s, yo −3.6 s,
  zu −1.2 s of trail.
- Short and mid-length items show the largest relative loss (−11 % / −8 %), long items −1 %. That fits a roughly
  fixed amount of trail removed.
- The speech itself is not faster and nothing is cut off. Recognised phones per reference phone rise slightly, the
  last phone is reached as often, and the span change is n.s. and mostly shorter internal pauses.

**Consequences:**
- **EOS is not the lever.** The adapted backbones already stop closer to the end of speech than base does.
  - A floor cannot lengthen an output.
  - A refit would remove even more trail, which this metric would read as more "shortening".
  - F/R arms on KC t4000 are therefore **not run** (0 GPU-h).
- **Speaking rate is not the lever either.** The trail-trimmed duration is unchanged, so a rate-preservation term or
  replay re-weighting has nothing to correct. No training arm is proposed.
- **What blocks the candidates is the metric.** frames_rel_replay compares total frames against a reference that
  trails silence (base long-trail .28–.44). The same mechanism drives the long_trail dimension, which the
  candidates PASS.
  - Proposal, for the owner to decide (not applied, thresholds unchanged, no retroactive relabelling): from the next
    gate version, measure replay length relative to speech end (trail-trimmed duration, or last aligned phone time)
    and keep total frames as a reported column.
  - Under the frozen rule, t4000 stays INCONCLUSIVE on this dimension. More replay items cannot fix that cheaply:
    PX PREREG §4 estimated ~1,300 replay items for a PASS at −8.6 %.

**Conclusions, kept separate:**
- Scientific: the replay shortening of KC t4000 / K2 c4000 is base trailing silence that the adapted models no longer
  produce. It is not truncation and not a speaking-rate drift.
- Engineering: do not apply an EOS patch here.
- Release-readiness: unchanged. No listening was done, and the selection stays NO_CANDIDATE_PASSED under the frozen
  rule.

**Not used:** the main lane (`persistent_dgx2.json`) was not touched and no `ER2-*` entries were queued.

## 10. Adaptation gate v2 (owner GO 2026-12-04): built, detector NOT VALID, v2 cannot decide yet

Files on worker B:
- `regression/adapt_gate_v2.py` (v1 copy with one rule change)
- `regression/adapt_gate_v2_RULE.md` (rule, validity argument, detector acceptance D1–D6, re-read plan)
- `jobs/adapt_gate_v2.sh` (queue wrapper; v2 outputs only)
- `regression/gate_v2/`: `speech_bounds.py`, `bounds.py`, `validate_detector.py`, `detector_validation/`, the re-reads
  `<eval run>/{v1_rerun_*,adapt_gate_v2_*}.{json,txt}`, `descr_eff_ratio.json`

Everything the rule depends on was hashed in `gate_v2/V2_FROZEN_sha256.txt` before any v2 run (the RULE file is
f3cc577f…, the v2 gate 4f51519f…); orchestration scripts are hashed in `V2_RUNS_sha256.txt`. v1
(`adapt_gate.py`, dd3d752c) is untouched and no v1 file was overwritten. 0 GPU-h.

**The rule change (A, D).** Completeness `frames_rel_replay` uses the effective speech duration (end of speech minus
start, from the `stit.speech_bounds` estimates), with the same ±.10 interval rule. An output with no speech found
counts as −1. The base output needs at least 0.3 s of speech, otherwise the pair is dropped and counted. Total frames
stay as `frames_rel_replay_total` (REPORTED, not deciding). An efficiency block reports, per model, total, lead,
trail and effective-speech seconds and the seconds / frames / % saved. All other dimensions are v1 logic, unchanged.
The length check decides ONLY if the detector validation file says VALID; otherwise it is NOT_MEASURED, so
completeness can be at best INCONCLUSIVE.

**Detector (STIT, E).**
- New module `stit.speech_bounds`: 20 ms frames; threshold = max(p10 + 10 dB, p99 − 45 dB); no absolute level floor.
- Committed locally on `integration/2026-12`, not pushed: `02e3605` "Add level-independent speech-boundary estimates
  and two length cases".
- The commit adds the module, 6 synthetic tests (483 STIT tests pass, ruff clean), capability, schema and case
  entries `case:quiet-output-counted-as-silence` and `case:trailing-silence-is-not-length`, docs/cases.md and the
  CHANGELOG.
- The worker-B copy is the pre-lint version, with an identical AST.

**Why the old estimator could not be used.** STIT's `-55 dBFS` absolute floor calls complete but quiet generated
outputs silent: 64 of them in PX-kab / PX-ta, each with ≥ 3 recognised phones. The new detector finds speech in all
64 (D4).

**Detector validation (B), pre-registered criteria → NOT_VALID** (`gate_v2/detector_validation/validation.json`):

| set | result | criterion | pass |
|---|---|---|---|
| D1 real recordings (112 accepted, cs de en es fr it kab ta) | early cut 2.7 %, median error +0.16 s; final consonants 2/15 early (n < 20, not deciding; one is a −4.4 s reference failure) | ≤ 3 %, median in [−.05, .40] | PASS |
| D2 quiet (−20 / −30 dB) | clean: found 100 %, shift ≤ 0.04 s 100 %; with −75 dBFS noise: found 96.7 %, shift ≤ 0.10 s only 60 % | 100 / 97 %; 97 % / 90 % | **FAIL** |
| D3 synthetic | appended silence measured within ±0.06 s 97.3 %; truncation cut detected 100 % | 95 % | PASS |
| D4 quiet generated outputs | speech found 64/64 | ≥ 95 % | PASS |
| D5 generated outputs (409) | early cut 4.9 %, median +0.05 s, p90 +0.15 s | ≤ 3 % | **FAIL** |
| D6 known premature stops | (ii) ≤ 3-frame outputs: 191/191 flagged; (i) lora4000eh replay pairs missing the last phone: 70 % below −.10 | ≥ 90 % each | **FAIL** |

The criteria are kept as written. What the failures mean:
- **D6(i) was mis-specified.** Losing one final phone shortens speech by about 2–5 %, inside the ±.10 band, and the
  unchanged `last_phone_missing` check is the one that catches it. Gross truncation is detected: D3 cut 100 %,
  D6(ii) 100 %, and lora4000eh's effective ratio is −.164.
- **D5 early cuts are partly reference errors** (recogniser end time beyond the audible end; −4.4 s on one real
  clip). They are also asymmetric: t4000 8/103 vs base 4/101. That bias makes a candidate look shorter, not longer.
- **D2(b) is the energy floor's physical limit** at ~20 dB SNR for final fricatives.

None of these is waived here. Unlocking v2 needs a NEW pre-registration (v2.1), with:
- D6(i) replaced by the truncation tests above;
- D5 judged on differential bias (model minus base early-cut rate) plus an independent VAD cross-check reference;
- D2(b) at the noise levels measured on generated audio;
- validation on fresh items, not the ones that produced these failures.
This is an owner / coordinator decision and has not been started.

**Re-reads (C), v1 re-run vs v2 on identical inputs:** every model has the same v1 and v2 verdict and the same
blocking dimensions (the v2 length check is NOT_MEASURED). No v1 FAIL → v2 PASS anywhere.
- FAIL in both: PX-ta lora4000eh; PX-ta lora4000; B9 replay1500 and lora500; K1 lora4000, replay4000 and table4000
  (K1 twin blocking); PX-k1 lora4000 (twin).
- INCONCLUSIVE in both: PX-kab t4000 and k2c4000; KC t4000, t1500 and k2c4000; K2 c4000; B11 lora4000, 2500, 1500;
  B9 lora1500.

**Exploratory only (detector NOT_VALID, never a verdict):** effective-speech ratio on replay rows, computed exactly as
v2 would (`descr_eff_ratio.json`):
- PX-kab t4000 +.001 [−.019, +.021] and k2c4000 −.001 [−.021, +.018] (total frames −.069 / −.078).
- KC t4000 −.003, K2 c4000 −.002.
- PX-ta lora4000eh −.164 [−.201, −.130]: truncation still caught.
- B9 replay1500 +.023 (its failure is empty outputs, which are unchanged).

If a v2.1 detector is validated, KC t4000 would likely pass this check.
- **Efficiency, all rows (not deciding):** t4000 outputs are 1.99 s / 24.9 frames shorter per utterance than base
  (−40 %), 1.10 s of it trailing silence. Tamil lora4000: −2.31 s (−38 %), 1.24 s of it trailing silence.

**Conclusions, kept separate:**
- **Scientific:** total frames confound content with appended silence. Effective speech removes the confound
  (KC t4000 ≈ 0) and still detects truncation (lora4000eh −.16).
- **Engineering:** v2 is implemented, frozen and wired (`jobs/adapt_gate_v2.sh`; no queue entries or selectors
  changed). The detector fails three of its own pre-registered acceptance criteria, so v2 refuses to decide.
- **Release-readiness:** no Kabyle candidate is proposed. KC t4000 stays INCONCLUSIVE under both v1 and v2. If v2.1
  validates, it would still carry every unmeasured dimension: tˤ, 5c original-language contrasts, leakage
  calibration, listening.

## 11. Detector v2.1 (content-aware hybrid): NOT VALID on fresh items — stopped as instructed

This was a coordinator decision under the owner's v2 GO. The pre-registration is
`regression/gate_v2/v21/PREREG_v21.md`, hashed in `V21_FROZEN_sha256.txt` before the run; the v2 failure stays on
record.

**Mechanism.** Speech end = max(a, min(b, end of the contiguous run above p10 + 6 dB starting at a)), with a
symmetric start, where:
- (a) is the last frame in which the gates' CTC recogniser emits a non-blank phone;
- (b) is the `stit.speech_bounds` energy end.

No recognised content means no speech. The fixed criterion D6(i), a single final-phone loss, was removed with its
justification. `last_phone_missing_calibrated` and `empty` stay deciding and unchanged. The reference is Silero VAD,
so it is independent of the recogniser. All items are disjoint from v2.

**Result** (`v21/validation/validation.json`, CPU only):

| set | result | pass |
|---|---|---|
| D1 real (80 clips) | early cut vs VAD 7.5 % (> 3 %), median +0.004 s; final consonants 1/13 | **FAIL** |
| D2 quiet | clean: 100 % / 100 %; with −75 dBFS noise: found 100 %, end within 0.10 s only 66 % | **FAIL** |
| D3 synthetic | append 100 %, cut 100 % | PASS |
| D4 quiet generated (91) | found 100 % | PASS |
| D5 generated (574) | early cut vs VAD 36 % (base 33 %, t4000 41 %, lora4000 37 %); median −0.076 s | **FAIL** |
| D6 (ii) ≤ 3-frame outputs (68) | 100 % flagged | PASS |

**Components that failed:**
1. **Noise robustness of the energy extension (D2b).** The p10 floor rises with the added noise, so the contiguous
   extension past the recogniser's last phone shortens by 0.06–0.3 s.
2. **Agreement with the VAD reference on generated audio (D5).** On generated audio the hybrid ends 0.05–0.18 s
   before Silero's end (deciles −0.18 to 0.00 s).
   - The offset is the same order for base and candidates (33 % vs 37–41 % early cuts).
   - Silero ends speech only when probability drops below threshold − 0.15, in 32 ms chunks, which favours a late
     reference end.
   - These data cannot separate reference lag from detector error. That would need a third reference: forced
     alignment or a listening sample.
3. **Real recordings (D1)** are marginal: 6 of 80 early cuts.

**Consequences:**
- v2 / v2.1 still cannot decide, and v1 verdicts stand.
- KC t4000 stays INCONCLUSIVE and is not proposed.
- No historical re-read was run with v2.1.
- Replay-row hybrid bounds exist for PX-kab and PX-ta only. I stopped the remaining runs by PID; two partial `.tmp`
  files are left, unused.
- STIT commits are local on `integration/2026-12`, not pushed:
  - `02e3605`: speech_bounds and its two cases;
  - `986d853`: `measure_hybrid` plus 4 tests (487 tests pass).
- No further detector iteration without the coordinator. Options to decide:
  - a reference with sub-50 ms end accuracy (forced alignment, or a short listening-annotated end-time set);
  - judging D5 on differential bias only (model minus base early-cut rate), which would need a new pre-registration.

