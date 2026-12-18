# Trim3 prep — trimmed step-3 replay manifest + SEQSTEP3TRIM-S11 entry draft (dgx staging-trim3)

**Verdict: BUILT on dgx only, verified two-build byte-identical, entry draft
preflight-clean, NOT queued.**
Preparation only, needed only if the SEQTRIM readout cures caps. No GPU work,
no `add_entries`, no queue writes, no training/generation/scoring. Worker
writes were confined to `~/upb-runtime/staging-trim3/` on dgx (builder copy,
scripts, outputs, verification artifacts, queue snapshot copy). Source
manifest/audio untouched (source sha256 re-verified after the builds). The
entry draft (`SEQSTEP3TRIM_ENTRIES.json`, this directory) is a clone of
`SEQSTEP3S11_ENTRIES_20261218.json` with only the changes in §3; queueing
remains the coordinator's step.

- Worker/time: `dgx` (spark-950f), 2026-12-18 ~18:37–18:41Z.
- Evidence classes: **MEASURED** = hashed/counted/recomputed on the worker in
  this task. Everything not measured is under NOT verified (§5).

## Scoping (binding for interpretation of any future run)

SEQSTEP3 recipe: parent = step-2 checkpoint, PT donor = `pt_dose/R1`. §44
TRIM treated donor+replay trimmed. For this step-3 TRIM prep the **PT donor
is deliberately left UNTRIMMED** (`pt_dose/R1.jsonl`, manifest sha
`e86516cf…`, plus its dev manifest and receipt, all carried over
byte-identical in the TRAIN env). Donor-PT trimming is a **second variable**
and is scoped OUT here: the screen differs from SEQSTEP3 only by
(1) replay trimming and (2) parent (`SEQTRIM-S11` vs `SEQDEREPLAY-S11`).
PT remains the untrimmed donor exactly as in the SEQSTEP3S11 entries. This
text is recorded verbatim in the builder receipt `note` and in
`make_entries_output.json` (`scope_note`).

## 1. Build (MEASURED; CPU via `$STAGE/cpu.sh`)

- Source (verified before build, full sha): `~/upb-runtime/staging-step3/replay_dees.jsonl`
  = `b415a6e4ab47ed6c08ea15a6d2be11f79ff4054cdf183c602fe48fd47df52049`
  (3065 rows = seqrep 2824 + ES R1 241 appended at rows 2824–3064;
  per-language cs 340, de 724, en 327, es 241, hi 284, it 374, sw 360,
  xh 70, yo 345; 2825 unique source audios; 0 missing source files).
- Builder: `experiments/r9/build_trim_manifests.py` reused read-only, copied
  to `staging-trim3/build_trim_manifests.py`, sha verified identical to the
  local file and to the trim2 build: `6d9e459d6bbe8e2e9a2c10e199d29f6550fcb4503935f3431d71c64bc739bf7a`.
  Same rule/flags as the trim2 build (`reviews/20261218_trim2/REPORT.md` §1/§5):
  estimator `stit.audio.analyze` at pinned STIT `8b9631f`
  (`~/upb-runtime/stit/current`), trim iff trail − pad > min-saving (strict),
  cut at `speech_end_est + 0.15 s` (`--pad-s 0.15 --min-saving-s 0.10`,
  effective trail threshold > 0.25 s), soundfile PCM_16 FLAC sample slicing.
- Exact invocation (from `staging-trim3`, CPU only; run twice, §2):

  ```
  $STAGE/cpu.sh ~/upb-runtime/staging-trim3/build_trim_manifests.py \
    --input-manifest ~/upb-runtime/staging-step3/replay_dees.jsonl \
    --output-manifest ~/upb-runtime/staging-trim3/replay_dees_trim.jsonl \
    --audio-dir ~/upb-runtime/staging-trim3/audio \
    --receipt ~/upb-runtime/staging-trim3/replay_dees_trim.receipt.json \
    --pad-s 0.15 --min-saving-s 0.10 \
    --source "staging-step3/replay_dees.jsonl rows (seqrep_replay 2824 rows + es_dose/R1 241 rows appended; per-row source_corpus as recorded in the source manifest) with trailing silence trimmed at stit.audio speech_end_est +0.15s" \
    --licence "per-source-row; mixed corpora, see source manifest rows (seqrep slice mixed corpora; es slice Multilingual LibriSpeech CC BY 4.0 RECORDED in es_dose/R1.receipt.json; no single licence asserted for this replay receipt)" \
    --licence-status RECORDED \
    --note "TRIM sec44 applied to step-3 replay (replay_dees = seqrep 2824 + ES R1 241) for SEQSTEP3TRIM-S11 prep screen; PT donor deliberately left UNTRIMMED (pt_dose/R1) so the screen differs from SEQSTEP3 only by replay trimming + parent (donor trimming is a second variable, scoped out); not a donor receipt; prompt_audio preserved verbatim on every row"
  ```

- Outputs (`~/upb-runtime/staging-trim3/`, 248 MB total; dgx free 707 GB):

  | Output | sha256 | Rows | Trimmed | Verbatim | No-speech |
  |---|---|---|---|---|---|
  | `replay_dees_trim.jsonl` (+ `audio/`, 1780 FLACs) | `b745ae4ed6b7ebb653f7a4ac83975e8993350db413d28fe553b46f7e160cbd2a` | 3065 (= source) | 1908 rows / 1780 unique files | 1157 | 0 |
  | `replay_dees_trim.receipt.json` | `4068d2f0fed89301f9b5c37c2f924b9be7fc2919d7f26877bb6b67e197877a80` | — | — | — | — |

  Duration (exact file s, per-row sum): 28870.434 → 27749.766 (−1120.667 s).
  Language counts unchanged source→output (de 724 and es 241 present; de
  trimmed 430/724). Cross-check against trim2's separate builds (MEASURED
  from this receipt's per-row slice): seqrep slice (rows 0–2823) trimmed
  1739 / verbatim 1085 / 1611 unique files and ES slice (rows 2824–3064)
  trimmed 169 / verbatim 72 / 169 files — exactly trim2's `replay_trim`
  (1739/1085/1611) and `es_dose/R1` (169/72/169) counts.
  Trail stats (exact trail = file s − `speech_end_est`): trimmed median
  0.550 s (min 0.2525, max 7.271), verbatim max 0.25. Build wall times
  18.4 s / 16.7 s (MEASURED, page-cache warm). Receipt copy:
  `replay_dees_trim.receipt.json` in this directory.

## 2. Verification (MEASURED; `verify_trim3.py` + `verification.json` here)

Run on dgx via cpu.sh against the built outputs; exit 0.

- Source sha asserted == `b415a6e4…` before and after; receipt
  `manifest_sha256`/`source_manifest_sha256`/`builder_sha256` all match
  recomputed hashes.
- Row counts (3065) and language counts identical source→output; de = 724,
  es = 241 present.
- Every output audio path exists (all 3065 rows); audio dir contains exactly
  the 1780 trimmed files referenced.
- Every field except `audio`/`duration` identical source→output on every
  row (`prompt_audio` preserved verbatim everywhere); verbatim rows keep
  source path and duration exactly; trimmed rows' `duration` ==
  round(file seconds, 2); trimmed rows: output sha == receipt target sha,
  source sha == receipt source sha, trail > 0.25, cut == end+0.15.
- Residual trail re-measured on **all** trimmed outputs with the builder
  estimator: exactly 0.15 s (min=median=max) on 1908/1908 trimmed rows.
- Spot checks (3 trimmed rows: first trimmed, first trimmed de, first
  trimmed es; full records in `verification.json`):

  | Row | Lang | Filename | Receipt trail (s) | Src → out exact (s) | Residual `stit.audio` (s) | Residual `speech_bounds` (s) |
  |---|---|---|---|---|---|---|
  | 1 | it | `it__r9__8828_7877_000025` | 0.335 | 13.715 → 13.53 | 0.15 | 0.15 |
  | 2 | de | `de__11546_11151_000019` | 0.81 | 17.63 → 16.97 | 0.15 | 0.13 |
  | 2828 | es | `es__10827_11991_000126` | 0.29 | 19.57 → 19.43 | 0.15 | 0.15 |

- **Two-build byte-identical:** outputs deleted (inside staging-trim3 only)
  and rebuilt with the same command; sha256 lists over manifest + receipt +
  all 1780 FLACs (1782 files) compare equal (`cmp` clean; `build1.sha256` /
  `build2.sha256` here, identical list sha `91bf15b4…`).
- Pure tests locally: `python3 -m pytest -q tests/test_build_trim_manifests.py`
  → **15 passed** (builder unchanged, sha above; same test file as trim2).
- Operational note: one ad-hoc existence-hash snippet looped on a file-reopen
  bug and was terminated by exact PID on dgx; all output/queue hashes were
  re-verified after it (values in this report). No queue or GPU state touched.

## 3. Entry draft (NOT queued; `make_entries_trim3.py` here)

- Clone of `SEQSTEP3S11_ENTRIES_20261218.json` (sha `57ecb920…`, verified
  after copy to staging-trim3) → `SEQSTEP3TRIM_ENTRIES.json`
  (sha `5c8a58a3b3d9d551e2475c9cac414bae51edb0e69aaf7734f37b083741468613`,
  9 entries, all `PENDING`). Parsed diff vs source: only `id`, `command`,
  `expect` changed on every entry, plus `depends` on the 4 SCORE entries —
  exactly the renames below; no other field differs (independently re-parsed
  locally). Per-entry token diffs are in `make_entries_output.json`.
- Renames: ids `SEQSTEP3S11 → SEQSTEP3TRIM11`
  (`SA-E1-DGX-SEQSTEP3TRIM11-{TRAIN,DE500,ES500,PT500,PV500}-{GEN,SCORE}` with
  TRAIN having no suffix pair); arm/paths `SEQSTEP3-S11 → SEQSTEP3TRIM-S11`
  (train arm arg, GEN arm args `…-S11DE/ES/PT-EMA`, `…-S11PV500-EMA`, all
  output/expect paths, SCORE `ARM@path` args, `depends` targets). Status,
  timeouts, `gpu_h`, result files and expect structure unchanged.
- TRAIN-only changes (3 tokens):
  1. `UPB_REPLAY_MANIFEST=…/staging-step3/replay_dees.jsonl` →
     `UPB_REPLAY_MANIFEST=/home/gabriele/upb-runtime/staging-trim3/replay_dees_trim.jsonl`
  2. arm `SEQSTEP3-S11` → `SEQSTEP3TRIM-S11`
  3. parent `…/exp/nc1/SEQDEREPLAY-S11/train/checkpoint_000500.pt` →
     `…/exp/nc1/SEQTRIM-S11/train/checkpoint_000500.pt`, **constructed by
     glob in `make_entries_trim3.py`**
     (`~/upb-runtime/exp/nc1/SEQTRIM-S11/train/checkpoint_*.pt` → exactly one
     match, asserted equal to the canonical path; not hand-typed). Parent
     MEASURED: exists, 5,021,307,697 bytes, sha256
     `42ca04f8e6aea07a8e75fc183bce15c98302068409185001d6d0cdc9557b732f`.
- PT donor envs **unchanged** (asserted token-equal in the script; files
  exist): `UPB_DONOR_MANIFEST=…/pt_dose/R1.jsonl`,
  `UPB_DONOR_DEV_MANIFEST=…/pt_dose/dev.jsonl`, `UPB_DONOR_LANGUAGE=pt`,
  `UPB_DONOR_RECEIPT=…/pt_dose/R1.receipt.json`. Recipe otherwise identical
  to SEQSTEP3S11 TRAIN (gate `VELDIST8`, seed 11, 500 steps, anchor weights,
  `--replay-languages en,it,hi,xh,yo,sw,cs,de,es`, donor-share 0.25).

## 4. Preflight (verbatim; NOT enqueued)

- Fresh dgx queue snapshot copied read-only into staging-trim3 at
  2026-12-18T18:39:06Z: `queue_snapshot.json` sha `f6527c5551c739dbf2523d4530593a1782281727a6d357c275d75ab0bfbc1e93`,
  869 entries (PASS 571 / BLOCKED 137 / FAILED 96 / INCONCLUSIVE 55 /
  SKIPPED 10), no `SEQSTEP3TRIM` ids present; draft ids ∩ snapshot ids = ∅.
- Command (dgx, cpu.sh; `entry_preflight.py` sha `9bd28810…` matches local):
  `entry_preflight.py SEQSTEP3TRIM_ENTRIES.json --queue queue_snapshot.json --home /home/gabriele`,
  exit 0, verbatim stdout (`preflight_output.json` here):

```json
{
 "ok": true,
 "errors": [],
 "warnings": [],
 "checked": 9
}
```

- Caveat: default-mode `entry_preflight.py` does not check donor/replay/
  parent existence. Separate exact-string existence test on dgx: all True —
  trimmed replay manifest + receipt, PT donor manifest/dev/receipt, parent
  checkpoint, `run.sh` (sha `6b1915d1…`, matches local). Live queue sha
  re-read after preflight: still `f6527c55…` (this task never wrote to it).
  The snapshot will go stale; re-preflight against a fresh snapshot at
  queueing time (coordinator step).

## 5. NOT verified / owed

- **No training, generation, scoring, smoke, budget-guard or ledger-gate
  run.** Trainer-effective counts are unmeasured (trimprep recorded the
  seqrep manifest 2824 rows → SEQDEREPLAY trainer 2583 incl. de 484, cause
  still unexplained); after any future TRAIN run, read `config.json` and
  confirm `de > 0` and `es > 0` in `replay_rows_by_language` before
  interpreting readouts.
- **Precondition:** this prep is needed only if the SEQTRIM readout cures
  caps; no SEQTRIM/SEQSTEP3TRIM result is claimed or implied here.
- **PT donor untrimmed by design (see Scoping):** a future fully-trimmed
  step-3 arm (donor PT also trimmed) would be a different, second-variable
  screen and is not prepared here.
- **Threshold interpretation** inherits trim2 §1/§6: the strict
  `trail > 0.25 s` (saving > 0.10 s beyond the +0.15 s pad) default mirrors
  the measured night-5 precedent, not the literal sec44 shorthand.
- **dgx2:** outputs exist on dgx only (the draft entries are dgx entries).
  Before any dgx2 use, copy `staging-trim3` and verify hashes there
  (symmetric deployment rule, AGENTS.md §11); not done here.
- **Independent review:** builder + this build are the same sha as trim2;
  per `docs/REVIEW_POLICY.md` results from a run on these manifests stay
  PROVISIONAL until an independent reviewer reads the builder/tests. No
  review was commissioned in this task.
- **Acoustic correctness of cuts:** no listening check; cuts are the energy
  estimator's end +0.15 s (estimator disagreement visible in the de spot
  row: speech_bounds residual 0.13 s vs stit.audio 0.15 s).
- No commit was made (per task instruction); queue, budget guard and ledger
  gate were not re-read/adjusted by this task beyond the read-only snapshot.

## Files in this directory

- `REPORT.md` — this report.
- `replay_dees_trim.receipt.json` — builder receipt (copy; sha `4068d2f0…`).
- `SEQSTEP3TRIM_ENTRIES.json` — entry draft (9 entries, NOT queued).
- `preflight_output.json` — verbatim preflight stdout (exit 0; caveat §4).
- `verification.json` — machine-readable verification (incl. spot checks).
- `verify_trim3.py`, `make_entries_trim3.py` — scripts run on dgx.
- `make_entries_output.json` — entry-clone summary (parent glob/sha, PT envs, token diffs).
- `build1.sha256`, `build2.sha256` — two-build hash lists (identical).
