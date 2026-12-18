# TRIM17P prompt-aware ~17% compressed trimmed step-3 replay pool + SEQSTEP3TRIM17P entry draft — preparation report

**Status: PREPARED, NOT QUEUED. PROVISIONAL** (new data-selection builder authored
by this subagent; independent review owed per `AGENTS.md` rule 7 before the pool
is authoritative for a run). CPU-only on dgx (worker 1, `spark-950f`,
2026-12-18 ~23:00–23:03 UTC), all worker writes confined to
`~/upb-runtime/staging-trim17p/`. No GPU job run or queued; `add_entries` was
**not** run. Context: Neon #10 Q4 + §55 — validate the compressed (~17%)
pool at step 3 in trimmed form (9 languages) before locking any compression
policy. This prep builds that pool and drafts its entries; it measures
nothing about retention/caps (that is the unrun screen's job).

Evidence classes: MEASURED = directly computed/read this session with the
artefact named; SIMULATED = computed by the simulation validated in §2, not
yet by a trainer run; HYPOTHESIS = the screen's untested premise;
NOT VERIFIED = explicitly not done (§6).

## 1. Trainer admission rule (read precisely)

Replica chain for replay rows in `upbn/acquire3.py` (worker copy sha256
`9dc709db…`, identical to local), mirrored line-for-line by the builder:

- `:513` `replay_raw = T.filtered(read_manifest(a.replay_manifest, 0, []),
  replay_langs)` — `read_manifest` (`runtime/cpe/bin/train_cpe_distill.py:100-117`,
  worker sha256 `0766ec88…`) deduplicates by `filename`, first occurrence;
  `filtered` (`upbn/train.py:111-112`) keeps `--replay-languages`
  (`en,it,hi,xh,yo,sw,cs,de,es` in the cloned entry).
- `:514-524` `--max-replay-rows` cap (3000 in the entry; not stratified):
  rows sorted by `sha256(filename)` (`:509`) and truncated to 3000. A no-op
  at the deduped sizes here (validation 2825 < 3000; new pool 511).
- `:531` `replay_raw, d3 = assign_independent_prompts(replay_raw, replay_raw,
  a.seed + 2)` — replay prompt seed **13** for train seed 11.
  `train_cpe_distill.py:120-138`: group by `(language, speaker)`; a row with
  truthy `self_prompt` and `prompt_audio` is kept unconditionally (`:126`);
  otherwise kept iff another pool row shares `(language, speaker)` with a
  different filename (mate pick `Random(f"{seed}:{filename}")`, `:129-137`);
  no mate ⇒ dropped (`dropped_prompt[2]`, recorded at `acquire3.py:694`).
- After assignment, `cache_audio_rows` (`train_cpe_distill.py:162-179`,
  called `acquire3.py:600`) drops rows whose actual `sf.info` duration
  exceeds `--max-seconds` (default 20.0). Not part of the prompt simulation;
  audited directly in §4. Config `replay_rows` is the post-cache count
  (`acquire3.py:691`).

Source composition (MEASURED, deduped trimmed source, 2825 rows): cs/en/hi/
sw/xh/yo are 100% self-prompt-exempt (never prompt-dropped); de is 0%
self-prompt (484 rows, 48 speakers); es is 0% self-prompt (241 rows, 24
speakers, 0 source-singletons); it is mixed (288 self-prompt of 374; 86
non-self rows, exactly 1 source-singleton — the sole prompt-drop in the
full-pool validation run). Prompt-drops in a sub-pool can therefore only
hit de, es and it.

## 2. Simulation validation vs STEP3TRIM2 (MEASURED; builder asserts fail-closed)

The builder first replays the full §1 chain on the trimmed source and
asserts equality with the SEQSTEP3TRIM2-S11 trainer config
(`~/upb-runtime/exp/nc1/SEQSTEP3TRIM2-S11/train/config.json`, sha256
`e8b6b766…`, read from the worker; source sha also asserted against the
config's `manifests_sha256` record and the task-stated `b745ae4e…`):

| stage | rows |
|---|---|
| raw trimmed manifest | 3065 |
| after filename dedup (240 duplicates dropped, all de: 724 → 484) | 2825 |
| after 9-language filter (0 filtered out) | 2825 |
| after `--max-replay-rows 3000` cap (no-op, `cap_applied=false`) | 2825 |
| simulated effective (seed 13) | **2824** |
| simulated `dropped_prompt[2]` | **1** (it) |

Per-language simulated effective == config `replay_rows_by_language`
exactly: cs340 de484 en327 es241 hi284 it373 sw360 xh70 yo345 (sum 2824);
config `replay_rows` 2824 and `dropped_prompt` `[2,0,1,0]` match. That the
config (post-cache) count equals the simulated post-prompt count also shows
the cache stage dropped 0 rows in that run. Any mismatch exits non-zero
before any pool is written (builder asserts: source sha, config seed 11 /
cap 3000 / not stratified, raw rows, replay_rows, dropped_prompt[2],
per-language equality, cap no-op). Receipt `simulation_validation` records
the full chain.

## 3. TRIM17P pool (MEASURED construction; SIMULATED effectiveness)

Invocation (dgx, via `~/fable-upb-staging/cpu.sh`, run twice — §4):

```
build_trim17p.py --source ~/upb-runtime/staging-trim3/replay_dees_trim.jsonl \
  --validate-config ~/upb-runtime/exp/nc1/SEQSTEP3TRIM2-S11/train/config.json \
  --targets cs=58,de=82,en=56,hi=48,it=64,sw=61,xh=12,yo=59,es=41 \
  --out ~/upb-runtime/staging-trim17p/replay_dees_trim17p.jsonl \
  --receipt ~/upb-runtime/staging-trim17p/receipt.json
```

Method (deterministic; generalises `build_prop10p.py`): deduped source
(trainer convention); per language, rows ordered by ascending
`sha256(filename)`; pool = **smallest such prefix whose simulated effective
count equals the target**. Targets are the task-specified PROP17P effective
counts (cs58 de82 en56 hi48 it64 sw61 xh12 yo59 — read back this session
from the dgx `staging-prop17p/receipt.json`, effective total 440) plus es41
(17% of the 241-row es effective source). All nine crossings are exact (no
overshoot; the builder fails closed if effective jumps over a target).
Extending the prefix beyond the target size adds same-speaker rows that
rescue earlier singleton primaries. Output rows are the original source
JSON objects re-dumped with `json.dumps(ensure_ascii=False)`, sorted
globally by `sha256(filename)`, trailing newline.

| lang | source raw → deduped | target effective | **pool prefix** | **effective (sim.)** | dropped in pool | max manifest dur. (s) |
|---|---|---|---|---|---|---|
| cs | 340 → 340 | 58 | 58 | **58** | 0 | 12.11 |
| de | 724 → 484 | 82 | **95** | **82** | 13 | 19.99 |
| en | 327 → 327 | 56 | 56 | **56** | 0 | 18.656 |
| es | 241 → 241 | 41 | **50** | **41** | 9 | 18.35 |
| hi | 284 → 284 | 48 | 48 | **48** | 0 | 19.0 |
| it | 374 → 374 | 64 | **72** | **64** | 8 | 15.97 |
| sw | 360 → 360 | 61 | 61 | **61** | 0 | 7.33 |
| xh | 70 → 70 | 12 | 12 | **12** | 0 | 7.64 |
| yo | 345 → 345 | 59 | 59 | **59** | 0 | 19.08 |
| **total** | 3065 → 2825 | **481** | **511** | **481** | **30** (de13 es9 it8) | |

Predicted trainer config if run as drafted (SIMULATED): `replay_rows` 481,
`dropped_prompt[2]` = 30, `replay_rows_by_language` = targets above; the
3000 cap stays a no-op (`final_chain_stages` in the receipt). The 30 extra
pool rows over the 481 target are predicted prompt-dropped in-prefix
singletons (de/es/it only). For the 8 pre-existing languages the prefixes
reproduce the untrimmed PROP17P pool sizes exactly (de 95, it 72, others
= target), as expected since trimming preserves every non-audio/duration
field; es is the only new selection (prefix 50, 9 dropped).

| artefact | where | sha256 |
|---|---|---|
| `replay_dees_trim17p.jsonl` (511 rows) | dgx `~/upb-runtime/staging-trim17p/` | `12a3446de856a4b3e71418485cf479e9ec13f20ed58aa7667ec6dbf010fd4de1` |
| `receipt.json` | same dir (copy here) | `266326b4bde78b91063922840ad9277818cde7bf8a34b7d4e47af926650e73e3` |
| builder `build_trim17p.py` | same dir (copy here) | `b94bb35584d7ec9ba84731f87d189af38a6891f75b0a601b5e17b9c0c4741286` |
| entry draft (9 entries) | same dir (copy here) | `b3a1d9c0f470377af83cd58f643f7ffc0bfcd76d6f512b596a99c20a91aa6e2c` |

Source: `~/upb-runtime/staging-trim3/replay_dees_trim.jsonl`
(sha256 `b745ae4e…`, 3065 raw → 2825 deduped).

## 4. Verification (MEASURED)

- **Two-build byte-identical:** builder run twice via cpu.sh (second build
  into `build2/` inside the staging dir); pool and receipt `cmp`-identical
  (`two_build_check.txt`).
- **Independent audit** (`audit_trim17p.py`, separate group-arithmetic code
  path — kept = self-exempt rows + non-self rows in groups of size ≥ 2;
  no Random picks): `AUDIT_PASS`, exit 0 (`audit.txt`) — unique filenames,
  subset of deduped source with parsed-object equality, sha order,
  counts/targets as §3, dropped-filename lists match the receipt per
  language, full-source group arithmetic reproduces the STEP3TRIM2 config,
  and pool-kept ⊆ full-pool-kept (every kept pool row was kept in the
  validated full run, where the cache stage dropped 0).
- **Audio paths / fields:** all 511 `audio` paths exist; all `ipa` non-empty;
  all 344 self-prompt rows' `prompt_audio` files exist and differ from the
  target recording (the `acquire3.py:534` prompt==target guard).
- **Cache-stage duration risk:** actual `sf.info` durations of all 511 pool
  audio files ≤ 19.99 s, none > 20.0 s (`audit.txt`). On current files the
  cache stage is predicted to drop 0 rows — still SIMULATED (no trainer
  run, §6).
- **Builder fail-closed asserts exercised:** source sha, config identity
  (seed/cap/not-stratified/manifest-record), §2 exact reproduction, targets
  == config replay languages and sum 481, exact-effective crossings,
  manifest-duration ≤ 20.0 s, pool under the 3000 cap, whole-pool chain
  simulation == targets, unique filenames.

## 5. Entry draft + preflight/exposure (MEASURED; NOT QUEUED)

Draft cloned by `make_entries_trim17p.py` (sha256 `337b04de…`) from
`reviews/20261215_research/SEQSTEP3TRIM2_ENTRIES_20261218.json` (sha256
`86ac345c…`, verified after copy to the staging dir, asserted in-script).
Transformations only: ids `SEQSTEP3TRIM2-11 → SEQSTEP3TRIM17P-11`
(`SA-E1-DGX-SEQSTEP3TRIM17P-11-{TRAIN,DE500,ES500,PT500,PV500}-{GEN,SCORE}`,
depends targets renamed likewise); arm/paths
`SEQSTEP3TRIM2-S11 → SEQSTEP3TRIM17P-S11`; TRAIN-only
`UPB_REPLAY_MANIFEST=…/staging-trim3/replay_dees_trim.jsonl →`
`UPB_REPLAY_MANIFEST=/home/gabriele/upb-runtime/staging-trim17p/replay_dees_trim17p.jsonl`
(new pool sha `12a3446d…` asserted in-script). Independently re-parsed
locally: only `id`, `command`, `expect` changed on every entry, plus
`depends` on the 4 SCORE entries; TRAIN command token diff is exactly the
replay env value and the arm token. 9 entries, all `PENDING`, declared
`gpu_h` unchanged from the clone (0.6 + 0.3×3 + 0.15 = **1.65 GPU-h**).
Recipe otherwise identical (gate `VELDIST8`, parent SEQTRIM-S11 EMA, seed
11, 500 steps, λ_vel 1.0 / eos 0.01 / z 0, donor-share 0.25).

- **PT donor envs unchanged** (asserted token-equal in the maker; files
  exist): `UPB_DONOR_MANIFEST=…/staging-trim4/pt_dose/R1.jsonl` (trimmed,
  sha `42e17ef4…`), `UPB_DONOR_RECEIPT=…/staging-trim4/pt_dose/R1.receipt.json`,
  `UPB_DONOR_DEV_MANIFEST=…/exp/s1/pt_dose/dev.jsonl` (untrimmed),
  `UPB_DONOR_LANGUAGE=pt`; `UPB_GATE_STAGE=VELDIST8` also unchanged.
- **Parent constructed by glob in the maker**
  (`~/upb-runtime/exp/nc1/SEQTRIM-S11/train/checkpoint_*.pt` → exactly one
  match, asserted equal to the canonical path and to the token already in
  the source TRAIN command; not hand-typed): exists, 5,021,307,697 bytes,
  sha256 `42ca04f8e6aea07a8e75fc183bce15c98302068409185001d6d0cdc9557b732f` ✓
  (`make_entries_output.json` records glob, token diffs, env swap).
- **Fresh dgx queue snapshot** copied read-only into the staging dir
  (`queue_snapshot.json`, sha256 `faf2e183…`; 912 entries: PASS 613 /
  BLOCKED 137 / FAILED 96 / INCONCLUSIVE 55 / SKIPPED 10 / RUNNING 1;
  `queue_check.txt`); no `SEQSTEP3TRIM17P` ids present; draft ids ∩
  snapshot ids = ∅. Live queue sha re-read after all runs: still
  `faf2e183…` — nothing was written to the queue (`input_verification.txt`).
  `add_entries` was not run; the draft is not queued.
- **Plain preflight** (`preflight_plain.txt`): `{"ok": true, "errors": [],
  "warnings": [exposure-not-run warning on TRAIN], "checked": 9}`, exit 0.
  The warning is the expected no-context notice.
- **Exposure-wired preflight, pinned** (`preflight_exposure.txt`;
  `--acquire3 ~/upb/upbn/acquire3.py --run-train-script
  ~/upb/standalone/run_train.sh --expected-run-train-sha256
  84dcd9bf841ba23797406e0086bbbc7be0627101a4ef4793b5d3b1146abab5b6` — full
  sha256 recomputed from the worker's `run_train.sh` this session):
  `{"ok": true, "errors": [], "warnings": [], "checked": 9}`, exit 0.
  No `--allow-unpinned-run-train`.
- **Standalone exposure CLI** (`exposure_cli.txt`; after sourcing
  `standalone/env.sh`, `--stage /home/gabriele/fable-upb-staging`):
  verdict **PASS**, ok true, exit 0; TRAIN entry 9/9 checks PASS
  (`trainer_default_resolved`, `replay_manifest_exists` [511 rows, sha
  `12a3446d…`], `replay_languages_covers_manifest`,
  `replay_effective_rows_positive` [covered 511],
  `replay_cap_preserves_coverage` [cap 3000 preserves all 9 languages],
  `donor_manifest_exists` [trimmed PT donor, 196 `pt` rows, sha
  `42e17ef4…`], `donor_language_match`, `run_train_env_honouring`,
  `run_train_hash` [`84dcd9bf…`]); the 8 GEN/SCORE entries SKIP (non-train).
  Recorded context: entry `--replay-languages` resolves all 9 languages
  (trainer default parsed for the record is `en,it,hi,xh,yo,sw,cs` — de/es
  enter via the entry flag, verified against the manifest by the contract).
- **Negative control** (`preflight_negctrl.txt`): same wired preflight with
  the replay path replaced by a missing file FAILs as required (`ok: false`,
  `replay_manifest_exists: [FAIL] …`, exit 1), proving the passing run
  resolves the TRIM17P manifest.
- Inputs verified present with hashes (`input_verification.txt`): source
  trimmed manifest/receipt, new pool, trimmed PT donor manifest/receipt,
  PT dev, parent checkpoint, DE/ES/PT eval manifests, `run.sh`,
  `preserve_score.sh`, STEP3TRIM2 config. Tool hashes on dgx equal local:
  `entry_preflight.py c69486cf…`, `exposure_contract.py a30a5962…`,
  `upbn/acquire3.py 9dc709db…`, `standalone/run_train.sh 84dcd9bf…`.
  Disk 682G free on dgx at check time.

## 6. Evidence classification + NOT verified

- MEASURED: trainer-rule code read (file:line above; worker copies
  hash-identical to local); §2 exact reproduction of STEP3TRIM2 config
  (2824 effective / 1 dropped, per-language) by two independent code paths
  (builder simulation and audit group arithmetic); pool construction,
  counts, hashes, two-build equality; subset/object-equality/order checks;
  audio existence and actual durations; entry-draft transformation and
  parent glob/sha; preflight/exposure outcomes incl. negative control;
  fresh queue snapshot and unchanged live-queue sha.
- SIMULATED (validated model, not a trainer run): TRIM17P effective counts
  (481; per-language targets) and predicted `dropped_prompt[2]` = 30 /
  `replay_rows` = 481 if queued as drafted; predicted cache-stage drop of 0
  (actual durations audited, pool-kept ⊆ validated full-run kept set).
- HYPOTHESIS: that the ~17% compressed trimmed pool at step 3 retains what
  the full trimmed pool retains (the Neon #10 Q4 / §55 screen premise) —
  untested here; this prep makes no retention, cap-rate or PER claim.
- PROVISIONAL: `build_trim17p.py` / `audit_trim17p.py` /
  `make_entries_trim17p.py` pending independent review (rule 7). Kept in
  `staging-trim17p/` + this directory only, not promoted into
  `experiments/`.
- NOT VERIFIED: (1) no trainer/GPU execution — smoke, training, generation
  and the cache stage/prompt==target guard at runtime were not exercised
  (actual durations and self-prompt file identity audited directly;
  non-self mate picks are simulated only); (2) audio decodability/quality
  and IPA↔audio correctness beyond existence, duration and
  source-object equality; (3) dgx symmetry — pool and draft are dgx-only
  per task (entries are DGX entries); before any dgx2 use, copy
  `staging-trim17p` and verify hashes there (AGENTS.md §11);
  (4) entry behaviour under the live queue worker — preflight/exposure are
  static checks; `add_entries` and any release are the coordinator's
  steps, not done here, and the snapshot will go stale (re-preflight
  against a fresh snapshot at queueing time); (5) alternative pair-aware
  constructions not built (e.g. a mate-jumping selection with pool ==
  effective == 481 and no wasted rows) — the sha-prefix-extension design
  was specified because it preserves the PROP10P/PROP17P builder
  convention exactly; a coordinator preferring a no-wasted-rows pool
  should say so before queueing, as the pools differ; (6) the 17% target
  derivation itself (round-per-language of deduped counts) was taken as
  specified in the task / PROP17P receipt, not re-litigated here.

## 7. Files in this directory

`REPORT.md` (this file) · `build_trim17p.py` · `audit_trim17p.py` +
`audit.txt` · `receipt.json` · `make_entries_trim17p.py` +
`make_entries_output.json` · `SEQSTEP3TRIM17P_ENTRIES_DRAFT_20261218.json` ·
`two_build_check.txt` · `preflight_plain.txt` · `preflight_exposure.txt` ·
`exposure_cli.txt` · `preflight_negctrl.txt` · `queue_check.txt` ·
`input_verification.txt` · `queue_snapshot_stats.py` · `run_preflights.sh`
(exact recorded commands; the `.txt` files hold the verbatim outputs).
Worker-only (not copied to the dev machine): `replay_dees_trim17p.jsonl`,
`queue_snapshot.json`, `entries_negctrl.json`, `build2/`, build/maker
stdout+stderr logs, and the staged copy of the source entries, in
`dgx:~/upb-runtime/staging-trim17p/`. Nothing was committed; no edits
outside this directory and that staging dir.
