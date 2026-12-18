# PROP10P prompt-aware 10% replay pool + SEQPROP10P entry draft — preparation report

**Status: PREPARED, NOT QUEUED. PROVISIONAL** (new data-selection builder authored
by this subagent; independent review owed per `AGENTS.md` rule 7 before the pool
is authoritative for a run). CPU-only on dgx2 (worker 2, `edgexpert-944a`), all
worker writes confined to `~/upb-runtime/staging-prop10p/`. No GPU job run or
queued; `add_entries` was **not** run. Context: SEQPROP10 (258-row pool) trained
only 227 effective rows because prompt assignment dropped 31 rows, 22 of them
de (`reviews/20261218_covprop/REPORT.md` §B1); §55 addendum in
`docs/SUPERVISED_TRACK.md` preregisters SEQPROP10P as the prompt-aware retry
("effective counts targeted, simulation-validated builder").

Evidence classes: MEASURED = directly computed/read this session with the
artefact named; SIMULATED = computed by the validated prompt-assignment
simulation (§2), not yet by a trainer run; HYPOTHESIS = the screen's untested
premise; NOT VERIFIED = explicitly not done (§6).

## 1. Trainer prompt-assignment rule (read precisely)

- `upbn/acquire3.py:513` builds `replay_raw` from the replay manifest filtered
  to `--replay-languages` (`en,it,hi,xh,yo,sw,cs,de` in the cloned entry;
  `upbn/train.py:111-112` `filtered`). `:514-524` applies the
  `--max-replay-rows` cap (3000 in the entry; both PROP10/PROP10P pools are far
  below it, so the cap is a no-op here).
- `upbn/acquire3.py:531`: `replay_raw, d3 = assign_independent_prompts(
  replay_raw, replay_raw, a.seed + 2)` — replay prompt seed **13** for train
  seed 11. `d3` is `dropped_prompt[2]` in the run config (`:694`).
- `runtime/cpe/bin/train_cpe_distill.py:120-138` (`assign_independent_prompts`,
  deployed on dgx2 at `~/upb/runtime/cpe/bin/...`, sha256 `0766ec88…`,
  identical to the local copy; `UPB_CPE_ROOT` is set to that tree by
  `standalone/env.sh`):
  - pool grouped by `(str(language), str(speaker))` (`:121-123`);
  - **self-prompt exemption (`:126`):** a row with truthy `self_prompt` *and*
    truthy `prompt_audio` is kept unconditionally (its own `prompt_audio` is
    its prompt; no same-speaker mate needed);
  - otherwise (`:129-137`) the row is kept iff at least one other pool row
    shares `(language, speaker)` with a different `filename`; the prompt mate
    is `mates[Random(f"{seed}:{filename}").randrange(len(mates))]` with mates
    sorted by filename. No mate ⇒ dropped, counted in `dropped_prompt`.
- `read_manifest` (`train_cpe_distill.py:100-117`) deduplicates rows by
  `filename`, first occurrence — mirrored by the builder.
- After assignment, `cache_audio_rows` (`:162-179`, called at
  `acquire3.py:600`) can drop rows whose *actual* audio (`sf.info`) exceeds
  `--max-seconds` (default 20.0, `acquire3.py:153`). This stage is not part of
  the prompt simulation; §4 audits actual durations of the new pool directly.

Source-pool composition (MEASURED, deduped `replay_mixed.jsonl`, 2584 rows):
cs/en/hi/sw/xh/yo are 100% self-prompt (exempt, never dropped); de is 0%
self-prompt (484 rows, 48 speakers × 9–12 rows in source); it is mixed
(288 self-prompt of 374; 86 non-self rows over 38 speakers, 15 of them
source-singletons that can never be rescued). Hence prompt-drops can only hit
de and it — exactly where PROP10/PROP25 lost rows.

## 2. Simulation validation (MEASURED; builder asserts fail-closed)

The builder's `simulate_assign` is a line-for-line mirror of
`assign_independent_prompts` (seed 13). Before building it asserts the
trainer-config effective counts from `reviews/20261218_covprop/REPORT.md`
§A1/§B1 (read from SEQPROP25R-S11 / SEQPROP10-S11 `train/config.json`):

| pool | pool rows | simulated effective | trainer-config effective | simulated dropped | config `dropped_prompt` | per-language effective (simulated) |
|---|---|---|---|---|---|---|
| PROP25 | 647 | **629** | 629 ✓ | 18 | 18 ✓ | cs85 de**111** en82 hi71 it**86** sw90 xh18 yo86 |
| PROP10 | 258 | **227** | 227 ✓ | 31 | 31 ✓ | cs34 de**26** en33 hi28 it**28** sw36 xh7 yo35 |
| COV25 (independent audit only) | 647 | **627** | 627 ✓ | 20 | 20 ✓ | cs85 de107 en82 hi71 it88 sw90 xh18 yo86 |

The first two rows are asserted inside `build_prop10p.py` (build refuses to
run on mismatch; receipt `simulation_validation` records them). The COV25 row
comes from the independent audit's separate group-size implementation
(`audit_prop10p.py`, `audit.txt`). Simulation therefore reproduces all three
known trainer outcomes exactly, including the de/it concentrations — it is
trustworthy for the prompt-assignment stage. (That the trainer configs'
`replay_rows` equal pool − dropped_prompt in all three runs also shows the
cache stage dropped 0 rows in those runs.)

## 3. PROP10P pool (MEASURED construction; SIMULATED effectiveness)

Method (deterministic, `build_prop10p.py` sha256 `e4afb34d…`, local == worker):
source deduplicated by filename (first occurrence, PROP10-builder
convention); per language, rows ordered by ascending `sha256(filename)` —
the exact order the PROP10 builder used (`~/upb-runtime/staging-prop25/
build_prop10.py` on dgx2, sha256 `19d313f8…`; per-language
`round-half-up(0.10·n)` prefix); the pool takes the **smallest such prefix
whose simulated effective count equals the target** (= PROP10 design count).
Extending the prefix beyond the PROP10 size is what adds same-speaker rows:
later same-speaker rows enter and rescue earlier singleton primaries. The
builder fails closed if the effective count jumps *over* a target at the
crossing prefix (possible in principle: adding a speaker's second row raises
effective by 2); measured here the crossings are exact (de 47→48 at prefix
66; it 35→37 at prefix 45). Output formatting matches PROP10 (original source
JSON objects, `json.dumps(ensure_ascii=False)`, global `sha256(filename)`
order, trailing newline).

| lang | source deduped | target effective | PROP10 pool / effective | **PROP10P pool** | **PROP10P effective (sim.)** | dropped in pool |
|---|---|---|---|---|---|---|
| cs | 340 | 34 | 34 / 34 | 34 | 34 | 0 |
| de | 484 | 48 | 48 / 26 | **66** | **48** | 18 |
| en | 327 | 33 | 33 / 33 | 33 | 33 | 0 |
| hi | 284 | 28 | 28 / 28 | 28 | 28 | 0 |
| it | 374 | 37 | 37 / 28 | **45** | **37** | 8 |
| sw | 360 | 36 | 36 / 36 | 36 | 36 | 0 |
| xh | 70 | 7 | 7 / 7 | 7 | 7 | 0 |
| yo | 345 | 35 | 35 / 35 | 35 | 35 | 0 |
| **total** | 2584 | **258** | 258 / 227 | **284** | **258** | 26 |

Pool > 258 as tasked: the 26 extra rows are the de/it prefix-extension rows;
26 rows inside the pool (de 18, it 8) are predicted trainer-dropped
singletons at admission (25 in-pool singletons + 1 it source-singleton that
no pool could rescue; `audit.txt`). PROP10P is a strict superset of PROP10
(all 258 PROP10 rows included; new rows: de +18, it +8). Predicted trainer
config if run as drafted (SIMULATED, not measured): `replay_rows` 258,
`dropped_prompt[2]` = 26, `replay_rows_by_language` = targets above.

Diagnostics vs PROP10 (`pool_diagnostics.txt`, MEASURED on manifest fields):
effective seconds 2145.9 s (PROP10P) vs 1738.4 s (PROP10 effective) — i.e.
PROP10P restores the designed 10% dose rather than exceeding it; effective
de speakers 20 (was 12), it speakers 29 (was 24). The screen hypothesis
(HYPOTHESIS, untested here) is that restoring the effective de/it dose to
design rescues the §54 legs PROP10 failed (DE Δ CI-upper, PV macro).

| artefact | where | sha256 |
|---|---|---|
| `replay_prop10p.jsonl` (284 rows) | dgx2 `~/upb-runtime/staging-prop10p/` | `81a971ca62b632b791c325dc7c5f3be29a105095e016a140e4a60f7aeaa99850` |
| `receipt.json` | same dir (copy here) | `7d36d513b055e23be69df2332c1ab186598d58f57a9f662ccd2f7fd19bf9042f` |
| builder `build_prop10p.py` | same dir (copy here) | `e4afb34dc8c98d9405f20b5adefb88b5f0a66660a94de1e6e2f8655e86900be1` |
| entry draft (7 entries) | same dir (copy here) | `7a79a4644f56fbe7a8f48616436f091c0e2ca0522b7c402c31e29ee5a9ba0c2a` |

Source: `~/upb-runtime/exp/s1/seqrep_replay/replay_mixed.jsonl`
(sha256 `ebbbd45f…`, 2824 raw → 2584 deduped).

## 4. Verification (MEASURED)

- **Two-build byte-identical:** builder run twice via `~/fable-upb-staging/
  cpu.sh` to different output dirs; manifest and receipt `cmp`-identical
  (`two_build_check.txt`).
- **Independent audit** (`audit_prop10p.py`, separate group-size code path):
  `AUDIT_PASS` — unique filenames, subset of deduped source, superset of
  PROP10, sha order, required fields, pool/effective counts as §3, reference
  pools reproduced (§2) (`audit.txt`).
- **Audio paths (stat only):** all 284 `audio` paths present; all 204 rows
  carrying a non-empty `prompt_audio` resolve (the 80 non-self de/it rows
  carry none — the trainer overwrites their prompt from the mate pick).
- **Cache-stage duration risk:** actual `sf.info` durations of all 284 pool
  audio files ≤ 19.95 s, none > 20.0 s; the 26 new rows max 18.99 s
  (`actual_duration_check.txt`). On current files the cache stage is
  predicted to drop 0 rows — this is still SIMULATED (no trainer run, §6).
- **Builder fail-closed asserts exercised:** simulation validation (§2),
  targets == PROP10 design counts, PROP10 ⊆ source, per-language superset,
  exact-effective crossing, manifest-duration ≤ 20.0 s, whole-pool
  simulation == targets.

## 5. Entry draft + preflight/exposure (MEASURED; NOT QUEUED)

Draft cloned mechanically from `reviews/20261215_research/
SEQPROP10_ENTRIES_20261218.json` by two textual replacements only:
`staging-prop10/replay_prop10.jsonl → staging-prop10p/replay_prop10p.jsonl`
and `SEQPROP10 → SEQPROP10P` (arm `SEQPROP10P-S11`, ids
`SA-E1-DGX2-SEQPROP10P-11-{TRAIN,DE500-GEN,DE500-SCORE,E500-GEN,E500-SCORE,
PV500-GEN,PV500-SCORE}`). Verified: inverse replacement reproduces the source
text exactly; 7 entries, all `PENDING`; declared `gpu_h` unchanged from the
clone (0.6+0.3+0.3+0.15 = **1.35 GPU-h**). Train command otherwise identical
(parent DEACQ-S11 EMA, ES donor R1, λ_vel=1.0, seed 11, 500 steps).

Queue snapshot copied this session (`queue_snapshot.json` on the worker,
sha256 `17871fef…`; 976 entries: PASS 689 / BLOCKED 134 / FAILED 102 /
INCONCLUSIVE 41 / HELD 1 / SKIPPED 2 / PENDING 6 / RUNNING 1; **no
SEQPROP10P ids present**; all 7 SEQPROP10 entries PASS — queue state, not a
science readout). Note the snapshot shows other work pending/running on dgx2;
nothing was touched. `add_entries` was not run; the draft is not queued.

- **Plain preflight** (`preflight_plain.txt`): `{"ok": true, "errors": [],
  "warnings": [exposure-not-run warning on TRAIN], "checked": 7}`, exit 0.
  The warning is the current code's expected no-context notice
  (`entry_preflight.py:456-462`).
- **Exposure-wired preflight, pinned** (`preflight_exposure.txt`;
  `--acquire3 ~/upb/upbn/acquire3.py --run-train-script
  ~/upb/standalone/run_train.sh --expected-run-train-sha256 84dcd9bf…`):
  `{"ok": true, "errors": [], "warnings": [], "checked": 7}`, exit 0.
  No `--allow-unpinned-run-train` (authoritative gates must not use it,
  §55). Tool hashes on dgx2 equal local: `entry_preflight.py c69486cf…`,
  `exposure_contract.py a30a5962…`, `run_train.sh 84dcd9bf…` (the deployed
  `84dcd9bf…` pin from `reviews/20261218_exposurefix/REPORT.md`).
- **Standalone exposure CLI** (`exposure_cli.txt`): verdict **PASS**, ok
  true, exit 0; TRAIN entry 9/9 checks PASS (`trainer_default_resolved`,
  `replay_manifest_exists` [284 rows, sha `81a971ca…`], 
  `replay_languages_covers_manifest`, `replay_effective_rows_positive`,
  `replay_cap_preserves_coverage`, `donor_manifest_exists`,
  `donor_language_match`, `run_train_env_honouring`, `run_train_hash`);
  gen/score entries SKIP (non-train). Recorded context notes: entry
  `--replay-languages` resolves all 8 languages (trainer default parsed for
  the record is `en,it,hi,xh,yo,sw,cs` — de enters only via the entry flag,
  which the SEQ46-01 contract verifies against the manifest).
- **Negative control** (`preflight_negctrl.txt`): same wired preflight with
  the manifest path replaced by a missing file FAILs as required
  (`ok: false`, `replay_manifest_exists: [FAIL] …`, exit 1), proving the
  passing run actually resolves the PROP10P manifest.
- Inputs verified present (`input_verification.txt`): parent
  `DEACQ-S11/train/checkpoint_000500.pt` (sha256 `540bfcdb…`), ES donor
  `R1.jsonl`/`dev.jsonl`/`R1.receipt.json`, DE/ES eval manifests,
  `run.sh`, `preserve_score.sh`. Disk 752G free on dgx2 at check time.

## 6. Evidence classification + NOT verified

- MEASURED: trainer-rule code read (file:line above, worker copies
  hash-identical to local); simulation reproduction of PROP25/PROP10/COV25
  trainer-config counts; pool construction, counts, hashes, two-build
  equality; superset/overlap relations; dropped-in-pool classification;
  audio-path existence; actual audio durations; entry-draft transformation;
  preflight/exposure outcomes incl. negative control; queue snapshot.
- SIMULATED (validated model, not a trainer run): PROP10P effective counts
  (258; de 48, it 37) and predicted `dropped_prompt[2]` = 26 / `replay_rows`
  = 258 if queued as drafted.
- HYPOTHESIS: that restoring effective de/it dose to the 10% design rescues
  the §54 DE/PV legs PROP10 failed — the SEQPROP10P screen itself, untested.
- PROVISIONAL: `build_prop10p.py` pending independent review (rule 7). Kept in
  `staging-prop10p/` + this directory only, not promoted into `experiments/`.
- NOT VERIFIED: (1) no trainer/GPU execution — smoke, training, generation
  and the cache stage at runtime were not exercised (actual durations audited
  by `sf.info` only); (2) audio decodability/quality and IPA↔audio
  correctness beyond existence/duration metadata; (3) alternative
  pair-aware constructions not built (e.g. mate-jumping selection with
  pool == effective == 258) — the prefix-extension design was chosen because
  it preserves the PROP10 builder's ordering exactly and is a strict
  superset of PROP10; a coordinator preferring a no-wasted-rows pool should
  say so before queueing, as the pools differ; (4) dgx symmetry — pool and
  draft are dgx2-only per task (entries are DGX2 entries); (5) entry
  behaviour under the live queue worker (preflight is static; `add_entries`
  and any release are the coordinator's steps, not done here).

## 7. Files in this directory

`REPORT.md` (this file) · `build_prop10p.py` · `audit_prop10p.py` + `audit.txt`
· `receipt.json` · `SEQPROP10P_ENTRIES_DRAFT_20261218.json` ·
`simulation-validation` is recorded in `receipt.json` (`simulation_validation`)
and `audit.txt` (`validation_reference_pools`) · `two_build_check.txt` ·
`actual_duration_check.txt` · `pool_diagnostics.txt` · `preflight_plain.txt` ·
`preflight_exposure.txt` · `exposure_cli.txt` · `preflight_negctrl.txt` ·
`input_verification.txt` · `queue_check.txt`.
Worker-only (not copied to the dev machine): `replay_prop10p.jsonl`,
`queue_snapshot.json`, `entries_negctrl.json`, `build2/` in
`dgx2:~/upb-runtime/staging-prop10p/`. Nothing was committed; no edits outside
this directory and that staging dir.
