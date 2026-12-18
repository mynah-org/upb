# Trim4 prep — trimmed PT donor manifest + SEQSTEP3TRIM2-S11 entry draft (dgx staging-trim4)

**Verdict: BUILT on dgx only, verified two-build byte-identical, entry draft
preflight-ok and exposure-PASS, NOT queued.**
Preparation only. No GPU work, no `add_entries`, no queue writes, no
training/generation/scoring/smoke. Worker writes were confined to
`~/upb-runtime/staging-trim4/` on dgx (builder copy, scripts, outputs,
verification artifacts, queue snapshot copy). Source manifest/audio and the
source PT receipt were not modified (source sha256s re-verified after the
builds, §2). The entry draft (`SEQSTEP3TRIM2_ENTRIES.json`, this directory)
is a clone of `reviews/20261215_research/SEQSTEP3TRIM_ENTRIES_20261218.json`
with only the changes in §3; queueing remains the coordinator's step.

- Worker/time: `dgx` (spark-950f), 2026-12-18 ~20:02–20:04Z.
- Evidence classes: **MEASURED** = hashed/counted/recomputed on the worker in
  this task. Everything not measured is under NOT verified (§5).

## Context / scoping (binding for interpretation of any future run)

`SEQSTEP3TRIM-S11` (`reviews/20261218_covprop/REPORT.md` §C) used the trimmed
step-3 replay (`staging-trim3/replay_dees_trim.jsonl`) but the **untrimmed**
PT donor (`pt_dose/R1.jsonl`); its PV caps were valid-only **6** (vs step-2
TRIM parent 0, untrimmed step-3 12). The discriminator screen
`SEQSTEP3TRIM2` prepared here is the **exact SEQSTEP3TRIM recipe with the PT
donor ALSO trimmed** (§44 rule), so it differs from SEQSTEP3TRIM-S11 only by
the donor manifest/receipt env values (§3). Donor dev is reused untrimmed
(mirroring the trim2 ES-donor decision, §1). No claim is made here that
trimming the PT donor will cure the PV caps — that is what the (unrun) screen
would measure.

## 1. Build (MEASURED; CPU via `$STAGE/cpu.sh` = `~/fable-upb-staging/cpu.sh`)

- Source (verified before build, full sha):
  `~/upb-runtime/exp/s1/pt_dose/R1.jsonl` =
  `e86516cf55ba8075bd49f6e8557c56651ad32111893e358ae94e4f9825741036`
  (196 rows, all `pt`, 196 unique source audios, 0 missing source files).
  Source receipt exists: `pt_dose/R1.receipt.json` sha
  `d4fbcc017c00f7f9a2f81bfdb6ad4a0532c00c3600cfa1decb74c296427ef9f3`
  (`manifest_sha256 e86516cf…`, source "Common Voice Portuguese (recipe_eu pt
  subset via phoneme line v3a; deduplicated by path)", licence `CC0-1.0`,
  `licence_status RECORDED`, `language pt`,
  `dev_manifest_sha256 ddd1a390…`).
- Builder: `experiments/r9/build_trim_manifests.py` reused exactly as the
  trim2/trim3 builds did, copied to `staging-trim4/build_trim_manifests.py`,
  sha verified identical to the local file and to the trim2/trim3 copies:
  `6d9e459d6bbe8e2e9a2c10e199d29f6550fcb4503935f3431d71c64bc739bf7a`.
  Same §44 rule/flags: estimator `stit.audio.analyze` energy-end
  (`speech_end_est`) at pinned STIT `8b9631f`
  (`~/upb-runtime/stit/current` → `8b9631f`), cut at end + 0.15 s, trim iff
  saving beyond the pad > 0.10 s (strict; effective trail threshold > 0.25 s),
  `--pad-s 0.15 --min-saving-s 0.10`, soundfile PCM_16 FLAC sample slicing.
- Exact invocation (from `staging-trim4`, CPU only; run twice, §2):

  ```
  ~/fable-upb-staging/cpu.sh ~/upb-runtime/staging-trim4/build_trim_manifests.py \
    --input-manifest ~/upb-runtime/exp/s1/pt_dose/R1.jsonl \
    --output-manifest ~/upb-runtime/staging-trim4/pt_dose/R1.jsonl \
    --audio-dir ~/upb-runtime/staging-trim4/pt_dose/audio \
    --receipt ~/upb-runtime/staging-trim4/pt_dose/R1.receipt.json \
    --pad-s 0.15 --min-saving-s 0.10 --language pt \
    --source "Common Voice Portuguese (recipe_eu pt subset via phoneme line v3a; deduplicated by path) (pt_dose/R1.jsonl rows with trailing silence trimmed at stit.audio speech_end_est +0.15s)" \
    --licence "CC0-1.0" --licence-status RECORDED \
    --dev-manifest ~/upb-runtime/exp/s1/pt_dose/dev.jsonl \
    --dev-handling "reused untrimmed in place (pt_dose/dev.jsonl, not trimmed, not copied); mirrors trim2 ES-donor decision (reviews/20261218_trim2/REPORT.md sec.2 dev manifest) applied to the PT donor; receipt names the reused dev manifest by sha256" \
    --note "TRIM sec44 applied to PT donor for SEQSTEP3TRIM2-S11 discriminator screen (exact SEQSTEP3TRIM recipe with PT donor ALSO trimmed; replay staging-trim3/replay_dees_trim unchanged); source receipt ~/upb-runtime/exp/s1/pt_dose/R1.receipt.json (manifest sha e86516cf, CC0-1.0 RECORDED); all non-audio/duration fields preserved verbatim on every row"
  ```

- Outputs (`~/upb-runtime/staging-trim4/pt_dose/`; staging-trim4 total ~30 MB;
  dgx free 697 GB):

  | Output | sha256 | Rows | Trimmed | Verbatim | No-speech |
  |---|---|---|---|---|---|
  | `R1.jsonl` (+ `audio/`, 122 FLACs) | `42e17ef4e82f9b7573b8c7bba82e998ced912f40682ce591b6a2f3fb6eeebb18` | 196 (= source) | 122 rows / 122 unique files | 74 | 0 |
  | `R1.receipt.json` | `46bb6bdf11be8de84f50dd0b9d30b6595cbf3d93e185128be4c6c5203527a5cf` | — | — | — | — |

  Duration (exact file s, per-row sum): 2933.870 → 2853.454 (−80.416 s).
  Language counts unchanged source→output (`pt` 196). Trail stats (exact
  trail = file s − `speech_end_est`): trimmed median 0.465 s (min 0.26,
  max 5.298), verbatim median 0.06 (max 0.25). Build wall times 1.7 s / 1.8 s
  (MEASURED, page-cache warm). Receipt copy: `R1.receipt.json` in this
  directory (frtrim form as in trim2's ES donor receipt:
  `manifest_sha256`, `source`, `licence`/`licence_status`, `language`,
  `dev_manifest_sha256`, source manifest sha, rule params, trail stats,
  per-row source/target sha256 for every row).

### Dev manifest decision (mirrors trim2)

**Reused untrimmed, in place:** `~/upb-runtime/exp/s1/pt_dose/dev.jsonl`
(8 rows, all `pt`, sha `ddd1a390641626a361b1e0a7df428af4e11a4c6b31170ea2c68b9e26ebeee2c1`),
named by the new receipt's `dev_manifest_sha256` and kept as
`UPB_DONOR_DEV_MANIFEST` in the draft (§3). This mirrors the trim2 decision
for the ES donor (`reviews/20261218_trim2/REPORT.md` §2: donor dev reused
untrimmed, named by sha in the receipt). No trimmed dev was built.

## 2. Verification (MEASURED; `verify_trim4.py` + `verification.json` here)

Run on dgx via cpu.sh against the built outputs; exit 0, donor-guard
simulation `bad=[]` (receipt manifest/dev sha, language pt, licence
CC0-1.0/RECORDED, source/licence present — the `standalone/guards.sh`
donor checks).

- Source sha asserted == `e86516cf…` before and after; source receipt fields
  asserted (licence CC0-1.0 RECORDED, dev sha); new receipt
  `manifest_sha256`/`source_manifest_sha256`/`builder_sha256` all match
  recomputed hashes; dev = 8 `pt` rows.
- Row counts (196) and language counts identical source→output.
- Every output audio path exists (all 196 rows); audio dir contains exactly
  the 122 trimmed files referenced.
- Every field except `audio`/`duration` identical source→output on every
  row; verbatim rows keep source path and duration exactly; trimmed rows'
  `duration` == round(file seconds, 2); trimmed rows: output sha == receipt
  target sha, source sha == receipt source sha, trail > 0.25,
  cut == end+0.15.
- Residual trail re-measured on **all** trimmed outputs with the builder
  estimator: exactly 0.15 s (min=median=max) on 122/122 trimmed rows.
- Spot checks (first / middle / last trimmed rows; full records in
  `verification.json`):

  | Row | Filename | Receipt trail (s) | Src → out exact (s) | Residual `stit.audio` (s) | Residual `speech_bounds` (s) |
  |---|---|---|---|---|---|
  | 0 | `pt__10199_6390_000000` | 0.36 | 14.40 → 14.19 | 0.15 | 0.01 |
  | 84 | `pt__4783_3962_000000` | 0.53 | 12.95 → 12.57 | 0.15 | 0.11 |
  | 195 | `pt__9958_6390_000010` | 0.52 | 16.48 → 16.11 | 0.15 | 0.09 |

  Estimator disagreement is real on these rows (speech_bounds ends later;
  row 0's residual by that estimator is 0.01 s): the cuts follow the builder
  estimator exactly by design (§44 reuse), not a verified speech-end truth.
- **Two-build byte-identical:** outputs deleted (inside `staging-trim4/pt_dose`
  only) and rebuilt with the same command; sha256 lists over manifest +
  receipt + all 122 FLACs (124 files) compare equal (`cmp` clean;
  `build1.sha256` / `build2.sha256` here, identical list sha `2d240d74…`;
  build stdout files also identical).
- Pure tests locally: `python3 -m pytest -q tests/test_build_trim_manifests.py`
  → **15 passed** (builder unchanged, sha above; same test file as trim2/trim3).
- Source manifests/receipt after build: PT R1 `e86516cf…`, PT dev
  `ddd1a390…`, PT source receipt `d4fbcc01…` — unchanged (`existence_check.json`).

## 3. Entry draft (NOT queued; `make_entries_trim4.py` here)

- Clone of `reviews/20261215_research/SEQSTEP3TRIM_ENTRIES_20261218.json`
  (sha `5c8a58a3b3d9d551e2475c9cac414bae51edb0e69aaf7734f37b083741468613`,
  verified after copy to staging-trim4 and asserted in the script) →
  `SEQSTEP3TRIM2_ENTRIES.json`
  (sha `86ac345ce83159f593c0d4e7cb6c49f7dc6d2a3c70ad7118205bb9194f23b0d2`,
  9 entries, all `PENDING`). Independently re-parsed locally: only `id`,
  `command`, `expect` changed on every entry, plus `depends` on the 4 SCORE
  entries — exactly the renames below; no other field differs. Per-entry
  token diffs are in `make_entries_output.json`.
- Renames: ids `SEQSTEP3TRIM11 → SEQSTEP3TRIM2-11`
  (`SA-E1-DGX-SEQSTEP3TRIM2-11-{TRAIN,DE500,ES500,PT500,PV500}-{GEN,SCORE}`,
  TRAIN with no suffix pair); arm/paths `SEQSTEP3TRIM-S11 → SEQSTEP3TRIM2-S11`
  (train arm arg, GEN arm args `…-S11DE/ES/PT-EMA`, `…-S11PV500-EMA`, all
  TRAIN/GEN output and expect paths, SCORE `ARM@path` args, `depends`
  targets) — i.e. the TRAIN expect/ckpt paths move to the
  `SEQSTEP3TRIM2-S11/` arm dir and every GEN entry points at that new
  checkpoint. Status, timeouts, `gpu_h`, result files and expect structure
  unchanged.
- TRAIN-only env swaps (2 tokens; asserted in the script):
  1. `UPB_DONOR_MANIFEST=…/exp/s1/pt_dose/R1.jsonl` →
     `UPB_DONOR_MANIFEST=/home/gabriele/upb-runtime/staging-trim4/pt_dose/R1.jsonl`
  2. `UPB_DONOR_RECEIPT=…/exp/s1/pt_dose/R1.receipt.json` →
     `UPB_DONOR_RECEIPT=/home/gabriele/upb-runtime/staging-trim4/pt_dose/R1.receipt.json`
- Unchanged TRAIN envs (asserted token-equal in the script):
  `UPB_DONOR_DEV_MANIFEST=…/exp/s1/pt_dose/dev.jsonl` (untrimmed, §1),
  `UPB_DONOR_LANGUAGE=pt`,
  `UPB_REPLAY_MANIFEST=…/staging-trim3/replay_dees_trim.jsonl`.
  Recipe otherwise identical to SEQSTEP3TRIM TRAIN (gate `VELDIST8`, seed 11,
  500 steps, anchor weights λ_vel 1.0 / eos 0.01 / z 0,
  `--replay-languages en,it,hi,xh,yo,sw,cs,de,es`, donor-share 0.25).
- Parent: **constructed by glob in `make_entries_trim4.py`**
  (`~/upb-runtime/exp/nc1/SEQTRIM-S11/train/checkpoint_*.pt` → exactly one
  match, asserted equal to the canonical path and to the token already in
  the source TRAIN command; not hand-typed). Parent MEASURED: exists,
  5,021,307,697 bytes, sha256
  `42ca04f8e6aea07a8e75fc183bce15c98302068409185001d6d0cdc9557b732f` ✓.

## 4. Preflight + exposure (verbatim; NOT enqueued)

- Fresh dgx queue snapshot copied read-only into staging-trim4 at
  2026-12-18T20:03:24Z: `queue_snapshot.json` sha
  `2cb695278e11718da18351bbe3d0ecccc641621d992d6a269c9444efe5673b56`,
  885 entries (PASS 585 / BLOCKED 137 / FAILED 96 / INCONCLUSIVE 55 /
  SKIPPED 10 / RUNNING 1 / PENDING 1 — the RUNNING/PENDING entries are not
  this task's and were not touched), no `SEQSTEP3TRIM2` ids present; draft
  ids ∩ snapshot ids = ∅.
- Preflight command (dgx, cpu.sh; `entry_preflight.py` sha `c69486cf…`
  matches local):
  `entry_preflight.py SEQSTEP3TRIM2_ENTRIES.json --queue queue_snapshot.json --home /home/gabriele`,
  exit 0, verbatim stdout (`preflight_output.json` here):

```json
{
 "ok": true,
 "errors": [],
 "warnings": [
  {
   "id": "SA-E1-DGX-SEQSTEP3TRIM2-11-TRAIN",
   "check": "exposure_contract",
   "detail": "exposure contract not run: no context supplied; train entry is unchecked for SEQ46-01/02 (pass exposure={...} or the pf CLI --acquire3/--run-train-script/--expected-run-train-sha256/--stage flags to gate it)"
  }
 ],
 "checked": 9
}
```

  The warning is the default-mode behaviour (no exposure context supplied to
  `entry_preflight`); the exposure contract was therefore run separately
  below, as tasked. Caveat unchanged from trim2/trim3: default-mode
  `entry_preflight.py` does not check donor/replay/parent existence.
  Separate exact-string existence test on dgx (`existence_check.json`): all
  True — trimmed PT manifest + receipt, untrimmed PT dev, PT source
  manifest/receipt, replay trim3 manifest + receipt, parent checkpoint,
  `run.sh`, `run_train.sh`, `preserve_score.sh`, DE/ES/PT eval manifests
  (shas recorded there). Live queue sha re-read at 20:03:44Z: still
  `2cb69527…` (this task never wrote to it). The snapshot will go stale;
  re-preflight against a fresh snapshot at queueing time (coordinator step).

- Exposure pre-train command (dgx, cpu.sh, after `cd ~/upb && . standalone/env.sh`
  so `UPB_STAGE=/home/gabriele/fable-upb-staging`; documented form per
  `experiments/r9/exposure_contract.py` usage / `reviews/20261218_exposurefix/REPORT.md`):

  ```
  ~/fable-upb-staging/cpu.sh ~/upb/experiments/r9/exposure_contract.py \
    --entry ~/upb-runtime/staging-trim4/SEQSTEP3TRIM2_ENTRIES.json \
    --acquire3 ~/upb/upbn/acquire3.py \
    --run-train-script ~/upb/standalone/run_train.sh \
    --expected-run-train-sha256 84dcd9bf841ba23797406e0086bbbc7be0627101a4ef4793b5d3b1146abab5b6 \
    --stage "$UPB_STAGE" --home /home/gabriele
  ```

  Exit 0, verdict **PASS** (full JSON in `exposure_output.json` here; sha
  `c2f8fa12…`). TRAIN entry: all 9 checks PASS
  (`trainer_default_resolved`, `replay_manifest_exists` — replay
  `b745ae4e…`, 3065 rows, de 724 / es 241 present,
  `replay_languages_covers_manifest`, `replay_effective_rows_positive` =
  3065, `replay_cap_preserves_coverage` — cap 3000 preserves all 9 covered
  languages, `donor_manifest_exists` — trimmed PT `42e17ef4…`, 196 `pt` rows,
  2853.454 s, `donor_language_match`, `run_train_env_honouring`,
  `run_train_hash` — `84dcd9bf…`); the 8 GEN/SCORE entries are SKIP
  (non-training). Tool/launcher shas on dgx MEASURED identical to local:
  `exposure_contract.py a30a5962…`, `entry_preflight.py c69486cf…`,
  `upbn/acquire3.py 9dc709db…`, `standalone/run_train.sh 84dcd9bf…`.

## 5. NOT verified / owed

- **No training, generation, scoring, smoke, budget-guard or ledger-gate
  run, and no `add_entries` / queue write.** Trainer-effective counts are
  unmeasured for the trimmed donor: SEQSTEP3TRIM-S11's config recorded
  `donor_rows` 194 from the 196-row untrimmed manifest (covprop §C1), and
  trimming changes neither rows nor speakers, so 194 is *expected* — but
  after any future TRAIN run, read `config.json` and confirm
  `donor_rows`/`donor` language and `de > 0`, `es > 0` in
  `replay_rows_by_language` before interpreting readouts.
- **The discriminator hypothesis is untested:** trimming the PT donor may or
  may not move PV caps from SEQSTEP3TRIM-S11's valid-only 6 toward the
  step-2 TRIM parent's 0. No result is claimed or implied here.
- **Threshold interpretation** inherits trim2 §1/§6: the strict
  `trail > 0.25 s` (saving > 0.10 s beyond the +0.15 s pad) default mirrors
  the measured night-5 precedent, not the literal §44 shorthand.
- **Acoustic correctness of cuts:** no listening check; cuts are the energy
  estimator's end +0.15 s (estimator disagreement visible in the spot rows:
  `speech_bounds` residuals 0.01–0.11 s vs `stit.audio` 0.15 s).
- **dgx2:** outputs exist on dgx only (the draft entries are dgx entries).
  Before any dgx2 use, copy `staging-trim4` and verify hashes there
  (symmetric deployment rule, AGENTS.md §11); not done here.
- **Independent review:** builder is the same sha as the trim2/trim3 builds;
  per `docs/REVIEW_POLICY.md` results from a run on these manifests stay
  PROVISIONAL until an independent reviewer reads the builder/tests. The
  exposure verdicts above were produced by the fixed-revision tool
  (`a30a5962…`, worker copy hash-identical to local), whose own status per
  `reviews/20261218_exposurefix/REPORT.md` remains PROVISIONAL pending the
  coordinator's re-review. No review was commissioned in this task.
- No commit was made (per task instruction); queue, budget guard and ledger
  gate were not re-read/adjusted by this task beyond the read-only snapshot.

## Files in this directory

- `REPORT.md` — this report.
- `R1.receipt.json` — builder receipt for the trimmed PT donor (copy;
  sha `46bb6bdf…`; worker original at `staging-trim4/pt_dose/R1.receipt.json`).
- `SEQSTEP3TRIM2_ENTRIES.json` — entry draft (9 entries, NOT queued;
  sha `86ac345c…`).
- `preflight_output.json` — verbatim preflight stdout (exit 0, ok with the
  exposure-not-run warning; caveat §4).
- `exposure_output.json` — verbatim exposure-contract pre-train JSON
  (exit 0, verdict PASS).
- `verification.json` — machine-readable verification (incl. spot checks).
- `verify_trim4.py`, `make_entries_trim4.py` — scripts run on dgx.
- `make_entries_output.json` — entry-clone summary (parent glob/sha, donor
  env swap, unchanged envs, token diffs).
- `existence_check.json` — exact-string existence + sha256 for every path
  the draft references.
- `build1.sha256`, `build2.sha256` — two-build hash lists (identical,
  124 files).
