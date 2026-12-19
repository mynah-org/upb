# Step-4 prep closure: licence close + PV47 caps leg + probe-leg design — 2026-12-19 (coordinator pass)

**Status: READY TO QUEUE (ARFS0 pair first).** CPU-only prep, 0 GPU-h spent.
Closes the two gaps of `reviews/20261219_step4entries/REPORT.md` §4.2 and
Neon #12 precondition 1. A delegated subagent attempted this pass first and
was blocked by sandbox-denied SSH (`Operation not permitted` on first
connect; it stopped without workaround, drafted nothing — its blocker notice
is the provenance for this coordinator re-run). All worker work below is
this session's, via escalated SSH; every worker Python job ran through
`~/fable-upb-staging/cpu.sh`.

## 1. Licence precondition CLOSED (RECORDED) — guard re-probed PASS

Evidence: `reviews/20261219_licence/` (REPORT + LICENCE_RECEIPT_V2.json +
captures). Mozilla Common Voice Legal Terms in force at CV17.0 collection
close (2024-03-14) and release (2024-03-19) — the 2018-11-30 edition as
link-updated 2022-04-14, `mozilla/legal-docs` @1976adb, sha256
`060049bd…` — §2 dedicates the Common Voice database under CC0 with waiver
of all copyrights. Edition timeline from the captured GitHub commits API:
no other edition between 2022-04-14 and 2024-06-28; measured diff
2018→2022 = one URL line.

Donor receipt update (both workers, identical result sha `a6df745d…`):
backup `R1.receipt.json.bak-20261219T2135Z` kept beside the receipt;
`licence` now names CC0-1.0 + governing edition + evidence path;
`licence_status: CLAIMED_TEXT_OPEN → RECORDED`;
`manifest_sha256 f06103f3…`, `dev_manifest_sha256 ecbbe119…`, `language ar`
unchanged (asserted in the edit script; fail-closed on mismatch).

Guard re-probe on dgx2 with the exact TRAIN inputs
(`upb_guard_donor R1.jsonl R1.receipt.json /tmp/step4donorguard2 dev.jsonl ar`):
**GUARD_EXIT=0** (verbatim in `reviews/20261219_licence/guard_probe.txt`).
Guard code unchanged — satisfied with evidence, not bypassed.

## 2. Gap 1 closed: PV47 pair added (entries v2)

`SEQSTEP4AR_ENTRIES_V2_20261219.json` (sha256 `6c5b07ac…`, builder
`make_entries_v2.py`): the 13 v1 entries byte-cloned (verified
`b[:13]==a`) plus a PV47 GEN/SCORE pair cloned from the measured
`SA-E1-DGX-T25PV47-S23` precedent in the dgx2 queue (direct
`run_generate.sh`, panel_test8, appended `--seed 47` ⇒ records seeds
{11,47}, expects 188 wavs = 94×s11 + 94×s47; preserve_score SCORE).
Substitutions: arm `SEQSTEP4AR-S23PV47-EMA`, checkpoint = future
`SEQSTEP4AR-S23/train/checkpoint_000500.pt`, `depends=[TRAIN]` on GEN.
With PV500 preserve (seeds {11,29}) the §56 joint caps gate
(pooled ≤5/180 AND each-seed ≤3/60 over {11,29,47}) is now measurable.
Charge: 15 entries, gpu_h sum **2.40** (guard stage-estimates: v1 2.95
incl. TRAIN's cloned 1.3 vs 0.6 charge, + PV47 GEN 0.15 ⇒ ~3.10;
coordinator declares both at queue time, inherited discrepancy noted).

Preflights on dgx2 (fresh snapshot 2026-12-19T21:29:19Z, queue sha
`1805f402…`, 1014 entries, 0 PENDING/RUNNING, 0 id collisions; verbatim
files in this dir): plain `ok:true` EXIT=0 (15 checked); exposure-wired
`ok:true` EXIT=0, no errors/warnings; exposure CLI overall PASS (TRAIN
all checks PASS); negative control `ok:false` EXIT=1 as required.
Pinned run_train sha from worker `84dcd9bf…` (matches repo).

## 3. Gap 2 closed by design: contrast-probe leg (post-hoc CPU on dgx)

`preserve_score.sh` scores PER only; the PER recogniser collapses
ˤ-marking, so §56's probe legs (`q|k`, `ʕ|ħ`) need the Kabyle-probe chain.
Design (precedent `reviews/20261219_arprobe` + `…_arcodec`, EXP-B
cross-copy form):

1. After AR500-GEN (and ARFS0-GEN for the parent baseline), copy the 60
   generated wavs dgx2→dgx with sha256 verification at both ends.
2. Build a scoring manifest from `ar500_eval_manifest.jsonl` rows with
   `audio` replaced by the generated wav path (filename/speaker/ipa
   carried verbatim; speaker needed for cluster bootstrap).
3. Run the unchanged scorer on dgx via `cpu.sh`:
   `~/fable-upb-staging/cpu.sh ~/fable-upb-staging/regression/ar_donor/ar_probe_score.py <manifest> <out> --threads 5`
   (scorer + Kabyle L12 probes exist on dgx only — MEASURED this session:
   no `ar_donor` tree on dgx2; scorer sha `acaae40d…` per arcodec §1,
   re-verify at execution).
4. Recompute recall/twin-FA at frozen thr=0 with speaker-cluster
   bootstrap (B=2000, seed 12345/pair form of `arprobe_recompute.py`,
   adapted paths recorded in the readout receipt).
5. Claim labels inherited from the codec tier (`reviews/20261219_arcodec`):
   `ʕ|ħ` quotable-form; `q|k` provisional-form (CI reported, no quotable
   claim at thr=0); `ħ|h` and `sˤ|s` diagnostic-only (REJECTED codec
   tier — numbers reported, no claim). Generated-speech tier adds the
   unmeasured TTS domain gap (arcodec §5) — stated in the readout.

This leg is CPU post-hoc work on already-generated audio (0 GPU-h),
executed and receipted with the step-4 readout; it does not gate queueing.

## 4. Queue order (one-entry-first)

1. **ARFS0 pair first** (`…-ARFS0-GEN/SCORE`): read outputs — expect 60
   wavs, `true_mode_null_fallback_rows` = 60 in the generation contract,
   EMA weights. Only then the remaining 13.
2. TRAIN (depends: none; guard now admits), then DE/ES/PT/AR500/PV500/
   PV47 GEN+SCORE pairs (depends wired). Keeper starts the worker on
   PENDING admission; 8 h window covers the chain (~3.1 stage-h).

## 5. NOT verified (explicit)

- No GPU job run yet: ARFS0 fallback count, AR500/PV wav counts, every
  PER/caps/probe number are future measurements.
- Post-train checkpoint will list `ar` in its language mapping (expected;
  launcher base `--unknown-language null` covers either case; contract
  records which happened).
- Probe-leg execution (step 3 above) not yet run; manifest-shape
  compatibility of generated-audio rows with `ar_probe_score.py` to be
  read on first execution (one-file smoke first, arcodec precedent).
- Budget guard at queue time: last fresh read 190.212/380 used
  (2026-12-19T21:25Z, dgx side, peer snapshot refreshed); re-read via the
  queue-time gate (entries carry UPB_STAGE_ESTIMATE_H).
- v2 builder/preflight evidence is this session's coordinator work;
  independent second-model review of the PV47 clone not obtained
  (subagent blocked). Mitigation: byte-clone of a PASS precedent +
  entry_preflight/exposure PASS + one-entry-first ARFS0 read before TRAIN.
