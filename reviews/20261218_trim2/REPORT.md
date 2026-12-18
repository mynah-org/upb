# Task B-TRIM — trimmed manifests for the SEQTRIM screen (dgx staging-trim2)

**Verdict: BUILT on dgx only, verified two-build byte-identical, NOT queued.**
No GPU work, no queue writes, no training/generation/scoring. Worker writes
were confined to `~/upb-runtime/staging-trim2/` (builder copy, outputs,
verification artifacts). Source manifests/audio untouched (source sha256s
re-verified after the builds). The updated entry draft
(`SEQTRIM_ENTRIES.json`, this directory) points at the real outputs and
passes structural preflight; queueing remains the coordinator's step.

- Worker/time: `dgx` (spark-950f), 2026-12-18T17:06–17:10Z.
- Evidence classes: **MEASURED** = hashed/counted/recomputed on the worker in
  this task. **INFERENCE** = labelled where it occurs (builder identity of
  the lost night-5 code). Everything not measured is under NOT verified.

## 1. The rule actually applied — and a load-bearing discrepancy in sec44's shorthand

The coordinator's brief (and `docs/SUPERVISED_TRACK.md` sec44) says: trim at
speech_bounds energy-end +0.15 s, rows with trail <0.1 s verbatim. Before
writing a new builder I tested that rule against the two surviving sec44
outputs (`frtrim_dose`, `pooltrim`) on dgx. Measured result:

- With **`stit.speech_bounds.measure`** (`measure_file`): frtrim cuts are a
  median 0.02 s *below* end+0.15 and the trail≥0.1 classification agrees
  with the precedent build only 529/722 rows (tp 478 / fn 11 / fp 182 / tn 51).
- With **`stit.audio.analyze`** (20 ms frames, floor 35 dB relative to the
  loudest frame, `speech_end_est`): **all 489 frtrim cuts and all 1925
  pooltrim cuts are exactly `speech_end_est + 0.15`**, and the
  trim/verbatim classification is reproduced with **zero mismatches on all
  3722 precedent rows** by: trim iff `exact_total_s − speech_end_est > 0.25`
  (strict), i.e. the saving beyond the +0.15 s pad is **> 0.10 s**.
  Precedent rows with trail exactly 0.25 s (saving exactly 0.10 s) are
  verbatim in both builds (3 frtrim + 3 pooltrim rows at the boundary,
  verified individually).

**INFERENCE:** the lost night-5 builder computed exactly this (estimator
identity is inferred from exact reproduction on 3722 rows; the code itself
did not survive). The sec44 text "trail <0.1 verbatim" is therefore read by
this build as the only reading consistent with what TRIM-S11/S23 actually
trained on: *less than 0.1 s actually removed (beyond the pad) → verbatim*.
The literal reading (trim whenever trail ≥0.1) would also try to cut rows
with trail in [0.10, 0.15) at a point past EOF, and would apply a different
treatment from the TRIM arm this screen is matched against.

This is the one place where this build deviates from the literal wording of
the brief. The builder exposes it as parameters (`--pad-s 0.15
--min-saving-s 0.10`, strict `>`); the default mirrors the measured TRIM
treatment, per the brief's "mirror what TRIM did" instruction for the dev
manifest. A pure literal trail≥0.1 rule is not expressible by flags alone
(`decide` also refuses any cut at/past EOF), so that variant would be a
small code change to `decide`, not a one-flag rebuild.

### Estimator and its known bias (explicit)

- **Used:** `stit.audio.analyze` at the pinned STIT
  (`~/upb-runtime/stit/current` → `8b9631f`, src verified on dgx) —
  energy mask within 35 dB of the loudest 20 ms frame.
- **Not used:** `stit.speech_bounds.measure` (level-independent
  peak/noise-relative estimator) — it does not reproduce the TRIM precedent
  (above); substituting it would change the treatment being screened.
- **Known bias of the used estimator** (its own docstring): frames within
  35 dB of the loudest count as speech, so noise above the floor extends
  the end (silence *under*-estimated on noisy recordings), while breathy /
  very quiet word endings below the floor count as silence (end can be
  early; the +0.15 s pad is the mitigation). It is an energy estimate, not
  VAD and not a listening check.
- **Calibration limits:** timing classes at the 0.10–0.30 s scale are
  provisional (M1/`boundary_gaps` B0/B1 provisional, B2 ≥0.30 s usable —
  that calibration is forced-alignment vs `words[]`, a related but distinct
  instrument). Our decision edge (trail 0.25 s) sits inside the provisional
  B1 band, and re-measuring outputs with `speech_bounds.measure` gives
  residual trails differing by up to ~0.2 s on individual rows (see spot
  checks in `verification.json`). This build therefore claims only:
  "the same energy-estimator treatment the TRIM arm received", not
  "speech ends were measured correctly".

Audio cutting uses soundfile sample slicing (PCM_16 FLAC out), not ffmpeg.
Checked on dgx: ffmpeg 6.1.1 present, sox absent; the soundfile path is
sample-exact and deterministic (two-build proof below) so no transcoder
was needed.

## 2. Outputs built (MEASURED on dgx, CPU via `$STAGE/cpu.sh`, ~15 s total)

Staging root: `~/upb-runtime/staging-trim2/` (248 MB; dgx free 712 GB).

| Output | sha256 | Rows | Trimmed | Verbatim | No-speech | Duration (exact file s, per-row sum) |
|---|---|---|---|---|---|---|
| `replay_trim.jsonl` (+ `audio/`, 1611 FLACs, 207 MB) | `0ea6b94f…` | 2824 (= source) | 1739 rows / 1611 unique files | 1085 | 0 | 25349.662 → 24320.906 (−1028.8 s) |
| `es_dose/R1.jsonl` (+ `es_dose/audio/`, 169 FLACs, 37 MB) | `c047bd4d…` | 241 (= source) | 169 | 72 | 0 | 3520.771 → 3428.860 (−91.9 s) |

- Replay language counts unchanged, **de 724 present** (cs 340, de 724,
  en 327, hi 284, it 374, sw 360, xh 70, yo 345) — duplicate source rows
  kept as rows (2584 unique source audios → 2824 rows; duplicates share
  one trimmed file, counted once in the unique-file count).
- ES donor: 241 rows all es.
- Receipts: `replay_trim.receipt.json` (`c54b9e1c…`), `es_dose/R1.receipt.json`
  (`1bc82baeb…`, frtrim form: `manifest_sha256`, `source`, `licence` CC BY 4.0,
  `licence_status` RECORDED, `language` es, `dev_manifest_sha256`, source
  manifest sha, rule params, trail stats, per-row source/target sha256 for
  every row). Copies are in this directory (`replay_trim.receipt.json`,
  `R1.receipt.json`).
- Trail stats (exact trail = file seconds − `speech_end_est`): replay
  trimmed median 0.56 s (min 0.2525, max 7.08), verbatim max 0.25; ES
  trimmed median 0.46 s (min 0.26, max 7.27), verbatim max 0.25.

### Dev manifest decision (mirrors TRIM arm)

**Reused untrimmed, in place:** `~/upb-runtime/exp/s1/es_dose/dev.jsonl`
(sha `6b0a999e…`), named by the ES receipt's `dev_manifest_sha256` and kept
as `UPB_DONOR_DEV_MANIFEST` in the draft. Evidence: TRIM-S11's config names
`frtrim_dose/dev.jsonl` as `donor_dev_manifest`, and that file is
byte-identical to `fr_dose/dev.jsonl` (sha `89beaaf0…`, verified on dgx) —
i.e. the TRIM arm's dev rows were untrimmed originals. No trimmed dev was
built.

## 3. Verification (MEASURED; `verify_trim.py` + `verification.json` here)

Run on dgx via cpu.sh against the built outputs; exit 0, donor-guard
simulation `bad=[]` (receipt manifest/dev sha, language es, licence fields
all match `standalone/guards.sh` logic).

- Row counts and language counts identical source→output (both manifests);
  de = 724 rows in the trimmed replay.
- Every output audio path exists (2824 + 241 rows).
- Every field except `audio`/`duration` identical source→output on every
  row (`prompt_audio` preserved verbatim everywhere); verbatim rows keep
  source path and duration exactly; trimmed rows' `duration` equals
  round(file seconds, 2) — the precedent convention (0 mismatches on
  frtrim/pooltrim, and 0 here).
- Every trimmed row: output-file sha == receipt target sha, source-file
  sha == receipt source sha, trail > 0.25, cut == end+0.15.
- Residual trail re-measured on **all** trimmed outputs with the builder
  estimator: exactly 0.15 s (min=median=max) on 1739/1739 replay and
  169/169 ES files.
- Spot checks (3 replay + 2 ES, full records in `verification.json`):
  re-measuring output audio with `stit.audio.analyze` *and*
  `stit.speech_bounds.measure_file`. Example disagreement to note: replay
  row 194 (`en__6275404187142633413`) — stit.audio residual 0.15 s vs
  speech_bounds residual 0.37 s (its end estimate is 0.22 s earlier).
  Estimator disagreement is real; see §1.
- **Two-build byte-identical:** outputs deleted (inside staging-trim2 only)
  and rebuilt with the same commands; sha256 lists over manifests +
  receipts + all 1780 FLACs (1784 files) compare equal (`cmp` clean;
  `build1.sha256`/`build2.sha256` here, identical sha `47fc22b4…`).
- Source manifests after build: seqrep `ebbbd45f…`, ES R1 `849d1c47…`,
  ES dev `6b0a999e…` — unchanged.
- Pure tests: `python3 -m pytest -q tests/test_build_trim_manifests.py`
  locally → **15 passed** (trail-threshold boundaries incl. trail exactly
  0.25 → verbatim, trail 0.26 → trim at end+0.15, no-speech, naming,
  row-transform field preservation; synthetic durations, no audio).

## 4. Entry draft updated (NOT queued)

- New file `SEQTRIM_ENTRIES.json` (sha `c0cd220d…`) in this directory =
  the blocked draft with exactly three env values changed in the TRAIN
  entry (parsed diff vs `SEQTRIM_ENTRIES_DRAFT_BLOCKED.json`: only
  `SA-E1-DGX-SEQTRIM11-TRAIN.command` differs):
  `UPB_REPLAY_MANIFEST=…/staging-trim2/replay_trim.jsonl`,
  `UPB_DONOR_MANIFEST=…/staging-trim2/es_dose/R1.jsonl`,
  `UPB_DONOR_RECEIPT=…/staging-trim2/es_dose/R1.receipt.json`.
  `UPB_DONOR_DEV_MANIFEST` stays `es_dose/dev.jsonl` (§2). Arm `SEQTRIM-S11`,
  recipe/gate/parent unchanged from the blocked draft.
- Preflight vs a fresh dgx queue snapshot (860 entries at snapshot time,
  sha `bb0debcde…`; snapshot taken to local scratch, not written to dgx),
  verbatim stdout in `preflight_output.json` (exit 0):

```json
{
 "ok": true,
 "errors": [],
 "warnings": [],
 "checked": 7
}
```

  Caveat (unchanged from trimprep): `entry_preflight.py` does not check
  donor/replay/parent existence. Separate exact-string existence test on
  dgx: all True — replay manifest, ES manifest + receipt, dev manifest,
  parent `DEACQ-S11/train/checkpoint_000500.pt` (sha re-verified
  `540bfcdb…`), `run.sh` (sha `6b1915d1…`). The old proposed
  `seqrep_trim/`/`estrim_dose/` paths remain absent (nothing was built
  there).
- The live queue file changed sha during this task (external activity:
  856 entries/0 pending at 03:37Z trimprep → 860/4 pending at ~17:09Z →
  different sha again at 17:10Z). This task never wrote to the queue; no
  SEQTRIM ids were present in the snapshot used for preflight.

## 5. Builder (new code, this task)

- `experiments/r9/build_trim_manifests.py` (sha `6d9e459d…`; the copy run
  on dgx at `staging-trim2/build_trim_manifests.py` is byte-identical).
  Generic: `--input-manifest/--output-manifest/--audio-dir/--receipt`
  plus rule params (`--pad-s`, `--min-saving-s`), receipt metadata
  (`--language/--source/--licence/--licence-status/--dev-manifest`),
  fail-closed refusals (output==input, missing audio, name collisions,
  refuse-overwrite without `--overwrite`). Pure rule logic (`decide`,
  naming, row transform) has no STIT/audio imports and is unit-tested.
- `tests/test_build_trim_manifests.py` (15 pure tests, above).
- Worker invocation used (from staging-trim2, CPU only):
  `$STAGE/cpu.sh build_trim_manifests.py --input-manifest … --output-manifest
  …/staging-trim2/… --audio-dir … --receipt … [--language es --licence
  "CC BY 4.0" --licence-status RECORDED --dev-manifest …/es_dose/dev.jsonl]`.
  Full commands are reproducible from the receipts' rule block; ES build
  wall time 2.3 s, replay 12.8 s (MEASURED, page-cache warm).

## 6. NOT verified / owed

- **No training, generation, scoring, smoke, budget-guard or ledger-gate
  run.** Trainer-effective counts are unmeasured (trimprep recorded the
  seqrep manifest 2824 rows → SEQDEREPLAY trainer 2583 incl. de 484,
  cause still unexplained); after any future TRAIN run, read
  `config.json` and confirm `de > 0` in `replay_rows_by_language` before
  interpreting readouts.
- **Threshold interpretation:** the `>0.25 s trail` (saving >0.10 s) default
  mirrors the measured night-5 precedent, not the literal sec44 shorthand.
  If the coordinator intended the literal `trail < 0.1` rule, that variant
  needs a small change to `decide` (flags alone cannot express it; see
  section 1) — flagged here rather than silently chosen.
- **dgx2:** outputs exist on dgx only (the entry is a dgx entry). Before
  any dgx2 use, copy `staging-trim2` and verify hashes there (symmetric
  deployment rule, AGENTS.md §11); not done here.
- **Independent review:** builder + this build are new components affecting
  a training screen; per `docs/REVIEW_POLICY.md` results from a run on
  these manifests stay PROVISIONAL until an independent reviewer reads the
  builder/tests. No review was commissioned in this task.
- **Docs:** usage is documented in the builder docstring/`--help` and §5
  here, per this task's file ownership; a `docs/RESEARCH_TOOLS.md` entry
  is owed by the coordinator when this lands.
- **Acoustic correctness of cuts:** no listening check; cuts are the energy
  estimator's end +0.15 s (see bias/calibration limits, §1). Whether
  trailing-silence content drives the step-2 caps clause is exactly what
  the (unrun) screen would measure.
- No commit was made (per task instruction); queue, budget guard and
  ledger gate were not re-read/adjusted by this task.

## Files in this directory

- `REPORT.md` — this report.
- `SEQTRIM_ENTRIES.json` — updated draft (7 entries, NOT queued).
- `preflight_output.json` — verbatim preflight stdout (exit 0; caveat §4).
- `replay_trim.receipt.json`, `R1.receipt.json` — builder receipts (copies).
- `verification.json` — machine-readable verification (incl. spot checks).
- `verify_trim.py` — the verification script run on dgx.
- `build1.sha256`, `build2.sha256` — two-build hash lists (identical).
