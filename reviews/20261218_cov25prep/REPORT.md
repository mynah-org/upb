# COV25 coverage-selected 25% replay pool + SEQCOV25 entry draft — preparation report

**Status: PREPARED, NOT QUEUED. PROVISIONAL** (new data-selection builder authored
by this subagent; independent review owed per `AGENTS.md` rule 7 before the pool
is authoritative for a run). CPU-only on dgx2 (worker 2, `edgexpert-944a`), all
worker writes confined to `~/upb-runtime/staging-cov25/`. No GPU job run or queued.
Context: Neon #10 Q1 screen (d), `docs/SUPERVISED_TRACK.md` §53 (branch line:
coverage-selected 25% follows the PROP25 screen on either outcome).

Evidence classes used below: MEASURED = directly computed/read this session with
the artefact named; HYPOTHESIS = the screen's untested premise; NOT VERIFIED =
explicitly not done.

## 1. What was built (MEASURED)

| artefact | where | sha256 |
|---|---|---|
| `replay_cov25.jsonl` (647 rows) | dgx2 `~/upb-runtime/staging-cov25/` | `5ea311af0ed897f43158d7ab3ce64bdece79a26bf83b046bd23fc80f3052dba9` |
| `receipt.json` | same dir (copy: `receipt.json` here) | `e1f4447b93c92162a8605c8fcec4d6f7ca143b9c089974e68e0c7a6972c86dea` |
| builder `build_cov25.py` | same dir (copy here) | `cfd07face5a8aa180f06d036530aad00a4176893e333dd77d93be6a5264dd333` (local == worker) |
| entry draft `SEQCOV25_ENTRIES_DRAFT_20261218.json` (7 entries) | same dir (copy here) | `73acaf6e846f884cd6d633a17768017f57f843ae1c8ec40cb8a64e126fd3d1cb` |

Per-language counts (identical to PROP25 actuals, asserted fail-closed by the
builder against the PROP25 file): cs 85, de 121, en 82, hi 71, it 94, sw 90,
xh 18, yo 86 — **total 647**.

**Discrepancy flagged:** the task gloss says "M=646", but its own per-language
counts sum to 647, the actual PROP25 file has 647 rows
(`49b52473…`, its receipt explains it=94 vs the §53 config's 373 rows because
dedup yields 374 it source rows), and `docs/SUPERVISED_TRACK.md` §53 writes
"M≈646 of the 2583 effective rows". This build uses 647 to match PROP25 exactly
(2584 deduped source rows measured here; §53's 2583 is the pre-dedup-discrepancy
config count). The builder refuses to run if `--targets` ≠ PROP25 actual counts.

Source pool: `~/upb-runtime/exp/s1/seqrep_replay/replay_mixed.jsonl`
sha256 `ebbbd45fe51f4aa0fb6d9ff3eb8ed34fb395dc18f90994be495beeef5a787f6f`,
2824 raw rows → 2584 after first-occurrence filename dedup (240 duplicates
dropped; same convention as `staging-prop25/build_prop25.py`).

## 2. Method (deterministic definitions)

- Row fields used: `ipa` (IPA text), `language`, `filename`, `duration`, `speaker`.
- Segmentation reuses the checkout's canonical segmenter
  (`upbn/phonetics_v2.py` sha `de73c8d7…`, identical local/worker) with
  `SegmenterConfig(stress="attach", keep_punctuation=True, feature_version=2)` —
  the same config as `experiments/prosody/phonetic_coverage.py`. IPA is split on
  spaces into words; each word is segmented keeping diacritic/tie-combined
  segments whole (`segment_word`); segment identity is the stress-stripped
  segment text (`base_segment_key`, so `ˈk` == `k`, `kʰ` ≠ `k`).
  Punctuation-only segment keys are excluded from the universe (measured:
  0 such types in every language, so this exclusion changed nothing here).
- Row features: segment set; within-word adjacent segment bigrams (cross-word
  pairs excluded by definition); word-count bucket (≤3, 4–6, 7–10, 11–15, ≥16)
  and duration bucket (<3, 3–6, 6–10, 10–15, ≥15 s). **Buckets are diagnostics
  only — not in the greedy gain and not in the coverage universe**, because task
  METHOD step 2 defines the gain over segment+bigram features. If the coordinator
  intended buckets inside the objective, this pool differs from that variant.
- Greedy per language: repeatedly pick the remaining row maximising
  (#uncovered segments + #uncovered bigrams); tie-break ascending
  sha256(filename); stop at target. Output: original source JSON objects in
  PROP25 formatting (`json.dumps(..., ensure_ascii=False)`), sorted by
  sha256(filename) — presentation order matched to PROP25 so selection is the
  only difference.
- **Atlas reuse statement:** `experiments/prosody/capability_atlas.py` was read.
  It is a per-checkpoint evidence join (symbolic coverage + exposure + recall/FA)
  over `phonetic_coverage.py` / `dataset_profile.py` outputs; it encodes no
  per-row bigram inventory and performs no row selection, so it cannot drive
  this selection. `phonetic_coverage.py` does encode per-language segment
  inventories: its segmentation convention was adopted (above) and the tool was
  then run as an independent cross-check (§4). A self-contained greedy builder
  was therefore used, per the task's fallback.

## 3. Coverage comparison COV25 vs PROP25 (MEASURED, same source universe)

Universe per language = all segments/bigrams in that language's deduped source rows.

| lang | src rows | universe seg / big | PROP25 seg % | COV25 seg % | Δseg pp | PROP25 big % | COV25 big % | Δbig pp | rows shared |
|---|---|---|---|---|---|---|---|---|---|
| cs | 340 | 43 / 711 | 93.02 | 100.0 | +6.98 | 75.39 | 94.66 | +19.27 | 35/85 |
| de | 484 | 47 / 1005 | 93.62 | 100.0 | +6.38 | 79.00 | 95.22 | +16.22 | 48/121 |
| en | 327 | 49 / 861 | 100.0 | 100.0 | 0.00 | 71.89 | 92.22 | +20.33 | 26/82 |
| hi | 284 | 75 / 1090 | 90.67 | 100.0 | +9.33 | 60.37 | 85.96 | +25.59 | 23/71 |
| it | 374 | 53 / 680 | 90.57 | 100.0 | +9.43 | 77.94 | 95.59 | +17.65 | 34/94 |
| sw | 360 | 34 / 358 | 97.06 | 100.0 | +2.94 | 75.14 | 100.0 | +24.86 | 33/90 |
| xh | 70 | 51 / 409 | 90.20 | 100.0 | +9.80 | 62.10 | 79.95 | +17.85 | 6/18 |
| yo | 345 | 54 / 1065 | 96.30 | 100.0 | +3.70 | 69.01 | 91.08 | +22.07 | 26/86 |
| **summed** | 2584 | 406 / 6179 | 380 = 93.60% | 406 = 100% | — | 4395 = 71.13% | 5666 = 91.70% | — | 231/647 |

Notes: COV25 reaches 100% segment coverage in every language and 100% bigram
coverage for sw (greedy saturated: the last 12 sw picks added zero new
features — every other language had zero zero-gain picks). EN segments were
already fully covered by PROP25; its gain is bigrams only. 231/647 rows
(35.7%) are shared between the pools. Full machine-readable table: `receipt.json`.

### Measured confounds the coordinator must carry into the screen reading

Greedy max-coverage prefers long rows (more new features per row). The pools are
matched on row count per language, **not** on audio seconds or text length:

| diagnostic | PROP25 | COV25 |
|---|---|---|
| total duration (s) | 5377.60 | 6495.36 (+1117.76, +20.8%) |
| mean duration / mean words per row | 8.312 s / 17.015 | 10.039 s / 20.719 |
| distinct speakers | 539 | 547 |
| word buckets (4–6 / 7–10 / 11–15 / 16+) | 128 / 123 / 94 / 302 | 73 / 83 / 87 / 404 |
| duration buckets (0–3 / 3–6 / 6–10 / 10–15 / ≥15) | 69 / 192 / 141 / 176 / 69 | 34 / 125 / 165 / 205 / 118 |

Bucket *presence* sets are identical between pools (both lack any 1–3-word rows
although the source has some). Speaker diversity is essentially unchanged.
Consequence (MEASURED composition difference; its effect on the screen outcome is
HYPOTHESIS): a COV25-vs-PROP25 difference cannot be attributed to phonetic
coverage alone — unique seconds/text-token exposure per draw also rose ~21%.
Coverage here is also *symbolic label* coverage of the source universe, not
acoustic exposure or competence (the `capability_atlas.py` distinction), and the
greedy result is a heuristic maximum, not a proven optimal set cover.

## 4. Verification (all MEASURED)

- **Two-build byte-identical:** builder run twice via `$STAGE/cpu.sh`
  (`~/fable-upb-staging/cpu.sh`) to different output dirs; manifest and receipt
  both `cmp`-identical. `two_build_check.txt`.
- **Independent audit** (`audit_cov25.py`, separate code path, run on dgx2):
  `AUDIT_PASS` — all rows parse, filenames unique, counts match, subset of the
  deduped source, sha256 order, required fields present. `audit.txt`.
- **Independent existing tool cross-check:** `experiments/prosody/phonetic_coverage.py`
  run via `cpu.sh` on source + PROP25 + COV25 (`phonetic_coverage_pools.json`,
  sha `918f9ede…`). Its per-language `segment_inventory` sizes match the builder's
  universe (source) and covered-segment counts (both pools) **exactly for all
  8 languages × 3 pools**, and its pooled duration totals match the builder's
  to the printed precision (5377.60 / 6495.36 s).
- **Synthetic regression test** (dev machine, pure python, fabricated fixture):
  dedup, stress-stripping and greedy choice exercised as documented.
  `synth_test.txt` (fixture itself not retained).
- **Audio path existence (stat only, no decoding):** all 647 `audio` paths and
  all 501 `prompt_audio` paths present on dgx2 (PROP25 likewise 647/647, 494/494).
  `audio_paths_check.txt`, `check_audio_paths.py`.
- **Builder fail-closed asserts exercised on the real build:** targets ==
  PROP25 counts; PROP25 ⊆ deduped source; per-language source ≥ target.

## 5. Entry draft + preflight (MEASURED; NOT QUEUED)

Draft cloned mechanically from `reviews/20261215_research/SEQPROP25R_ENTRIES_20261218.json`:
textual replacements `SEQPROP25R → SEQCOV25` and
`staging-prop25/replay_prop25.jsonl → staging-cov25/replay_cov25.jsonl` only.
Verified: inverse replacement reproduces the source text exactly (modulo final
newline); 7 entries, ids `SA-E1-DGX2-SEQCOV25-11-{TRAIN,DE500-GEN,DE500-SCORE,E500-GEN,E500-SCORE,PV500-GEN,PV500-SCORE}`,
all `PENDING`; arm `SEQCOV25-S11`; train command otherwise byte-identical to the
SEQPROP25R clone (same parent DEACQ-S11, ES donor, λ_vel=1.0, seed 11, 500 steps).
Declared `gpu_h` unchanged from the clone: 0.6 + 0.3 + 0.3 + 0.15 = 1.35 GPU-h
(score entries 0.0).

Preflight on dgx2 against a fresh queue snapshot (copied 2026-12-18 18:10 UTC to
`staging-cov25/queue_snapshot.json`, sha `d89ba64f…`; status counts PASS 675 /
BLOCKED 134 / FAILED 102 / INCONCLUSIVE 41 / HELD 1 / SKIPPED 2; **0 PENDING or
RUNNING; no SEQCOV25 ids present**; all 7 SEQPROP25R entries show queue-status
PASS — a queue state, not a science readout, which is the coordinator's):

- plain `entry_preflight.py` (worker copy sha `9bd28810…`, identical to local):
  `{"ok": true, "errors": [], "warnings": [], "checked": 7}`, exit 0. `preflight_plain.txt`.
- exposure-context preflight (`--acquire3 ~/upb/upbn/acquire3.py --run-train-script
  ~/upb/standalone/run_train.sh`): same ok=true result, exit 0 — this variant
  resolves the replay manifest on the worker and checks its languages against
  `--replay-languages`. `preflight_exposure.txt`.
- **negative control:** same exposure preflight with the manifest path replaced
  by a missing file correctly fails (`ok: false`, `replay_manifest_exists`
  error on the TRAIN entry, exit 1), proving the passing exposure preflight
  actually reaches the manifest path. `preflight_negctrl.txt`.
- input existence/hash record (`input_verification.txt`): parent
  `DEACQ-S11/train/checkpoint_000500.pt` present (5,021,308,145 bytes,
  sha `540bfcdb…`); ES donor `R1.jsonl`/`dev.jsonl`/`R1.receipt.json`, DE/ES eval
  manifests, `experiments/nc1/run.sh`, `preserve_score.sh` all present.
- budget diagnostic at 18:10 UTC (read-only `standalone/budget.py 0 -`):
  164.895 / 380 GPU-h used, 215.105 remaining, stage estimate ignored (0).
  Recorded for context only; no budget mutation made.

## 6. Evidence classification + NOT verified

- MEASURED: pool construction, counts, hashes, two-build equality, coverage
  table and its exact cross-check by `phonetic_coverage.py`, length/speaker
  composition diagnostics, audio-path existence, entry-draft transformation,
  preflight outcomes (incl. negative control), parent/input existence, queue
  and budget snapshots above.
- HYPOTHESIS (the screen itself, untested here): that higher symbolic
  segment/bigram coverage at equal row count improves DE/ES/PV retention under
  the §53 endpoints — and, separately, how much of any screen difference is the
  measured +20.8% unique-seconds confound rather than coverage per se.
- PROVISIONAL: the builder (`build_cov25.py`) pending independent review
  (`AGENTS.md` rule 7 / `docs/REVIEW_POLICY.md`). It is kept in
  `staging-cov25/` + this directory only — deliberately **not** promoted into
  `experiments/r9/` as a reusable tool for this one-off preparation, per the
  task's allowance; the coordinator may promote it after review.
- NOT VERIFIED: (1) any GPU behaviour — no smoke, no training, no generation;
  trainer consumption of the manifest (sampling/shuffle/dedup inside
  `acquire3.py`) was not exercised beyond the exposure-preflight contract and
  manifest-level audits; (2) audio decodability/quality and IPA-vs-audio
  correctness (stat existence only); (3) alternative definitions not built —
  cross-word bigrams, buckets-in-gain, length-normalised greedy; (4) dgx
  (worker 1) symmetry — pool deployed on dgx2 only, per task; the entries are
  DGX2 entries; (5) PROP25 science readout (coordinator's, not assessed here).

## 7. Files in this directory

`REPORT.md` (this file) · `build_cov25.py` · `receipt.json` (worker copy) ·
`SEQCOV25_ENTRIES_DRAFT_20261218.json` · `phonetic_coverage_pools.json` ·
`audit_cov25.py` + `audit.txt` · `check_audio_paths.py` + `audio_paths_check.txt` ·
`two_build_check.txt` · `synth_test.txt` · `preflight_plain.txt` ·
`preflight_exposure.txt` · `preflight_negctrl.txt` · `input_verification.txt`.
Worker-only (not copied to the dev machine, data stays on DGX):
`replay_cov25.jsonl` and `queue_snapshot.json` in
`dgx2:~/upb-runtime/staging-cov25/`. Nothing was committed.
