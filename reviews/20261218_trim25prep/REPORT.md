# TRIM25P prompt-aware ~25% compressed trimmed step-3 replay pool + SEQSTEP3TRIM25P entry draft — preparation report

**Status: PREPARED, NOT QUEUED. PROVISIONAL** (new data-selection builder
authored by this subagent; independent review owed per `AGENTS.md` rule 7
before the pool is authoritative for a run; one specification deviation in
§2 needs coordinator confirmation before queueing). CPU-only on dgx
(worker 1, `spark-950f`, 2026-12-19 ~00:34–00:37 UTC), all worker writes
confined to `~/upb-runtime/staging-trim25p/`. No GPU job run or queued;
`add_entries` was **not** run. Context: STEP3TRIM17P (17% prompt-aware
trimmed pool, effective 481) FAILED the PV macro leg at step 3 s11
(Δ +0.0107, CI-upper +0.0239 vs the +0.020 bound; xh-led: xh +0.0437
[+0.0094, +0.0780], the only per-language CI excluding 0) although caps
passed and DE/ES/PT/ç passed (`reviews/20261218_trim17pread/REPORT.md`).
This prep builds the same screen's pool at 25% and drafts its entries; it
measures nothing about retention/caps (that is the unrun screen's job).

Evidence classes: MEASURED = directly computed/read this session with the
artefact named; SIMULATED = computed by the simulation validated in §2, not
yet by a trainer run; HYPOTHESIS = the screen's untested premise;
NOT VERIFIED = explicitly not done (§6).

## 1. Trainer admission rule (read precisely)

Replica chain for replay rows in `upbn/acquire3.py` (worker copy sha256
`9dc709db…`, identical to local), mirrored line-for-line by the builder
(full citations as in `reviews/20261218_trim17prep/REPORT.md` §1, same
trainer revision):

- `:513` read + dedup by `filename` (first occurrence) → language filter
  to `--replay-languages` (`en,it,hi,xh,yo,sw,cs,de,es` in the cloned
  entry).
- `:514-524` `--max-replay-rows` cap (3000 in the entry; not stratified):
  sorted by `sha256(filename)`, truncated to 3000. A no-op at the sizes
  here (validation 2825 < 3000; new pool 728).
- `:531` `assign_independent_prompts(..., a.seed + 2)` — replay prompt
  seed **13** for train seed 11: self-prompt rows kept unconditionally;
  other rows kept iff a same-(language, speaker) mate with a different
  filename is in the pool; no mate ⇒ dropped (`dropped_prompt[2]`).
- `cache_audio_rows` afterwards drops rows whose actual `sf.info`
  duration exceeds `--max-seconds` (default 20.0). Not part of the prompt
  simulation; audited directly in §4.

Source composition (MEASURED, deduped trimmed source, 2825 rows):
cs/en/hi/sw/xh/yo are 100% self-prompt-exempt (never prompt-dropped);
de is 0% self-prompt (484 rows, 48 speakers); es is 0% self-prompt
(241 rows, 24 speakers, 0 source-singletons); it is mixed (288
self-prompt of 374; 86 non-self rows, exactly 1 source-singleton — the
sole prompt-drop in the full-pool validation run). Prompt-drops in a
sub-pool can therefore only hit de, es and it.

## 2. Simulation validation vs STEP3TRIM2 + target derivation (MEASURED; builder asserts fail-closed)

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
config `replay_rows` 2824 and `dropped_prompt` `[2,0,1,0]` match. Any
mismatch exits non-zero before any pool is written.

**Target derivation — and a measured specification conflict.** Tasking
specified targets = round-half-up(0.25 × deduped per-language counts),
derived fail-closed from the source, builder generalised from TRIM17P
(whose targets were CLI-supplied; TRIM25P instead derives internally and
treats any `--targets` argument as a cross-check only). The deduped base
gives cs85 de121 en82 es60 hi71 **it94** sw90 xh18 yo86 (707). The first
builder run at exactly that specification **failed closed**:

```
FAIL CLOSED: it: effective count jumps over target at prefix 102: 95 != 94 (prev 93; no exact prefix)
```

Independent confirmation (`diag_it_jump.py` → `it_jump_diagnostic.txt`,
group arithmetic, full 374-prefix scan): the it effective curve is
monotonic non-decreasing, attains 93 at prefix 101 and 95 at prefix 102
(row `it__644_2532_000144`, non-self speaker `it-644`, rescues its
in-prefix singleton mate: +2), and **94 is attained by no prefix**. The
sha-prefix method therefore cannot realise the deduped-based it94 target
at any pool size. Deduped and effective counts differ only for it
(374 vs 373 — the single full-source prompt-drop singleton), so the
builder derives targets from the **validated simulated effective
counts** instead: round-half-up(n/4) = `floor((n+2)/4)` gives cs85 de121
en82 es60 hi71 **it93** sw90 xh18 yo86, total **706** — exactly the Neon
#10 proportional-25% table (646 over the 8 step-2 languages + es60). Both
bases are recorded in the receipt `target_derivation`; the audit
re-derives both independently and re-proves it94 unreachable
(`deduped_based_it94_unreachable_by_any_prefix`). **This base choice is
a deviation from the literal tasking formula and needs coordinator
confirmation before queueing** (§6). Tasking's "~741" estimate matches
neither measured number: built pool = 728 rows, simulated effective =
706 (741 is closest to the pool size; the deduped-based 707 was never
realisable).

## 3. TRIM25P pool (MEASURED construction; SIMULATED effectiveness)

Invocation (dgx, via `~/fable-upb-staging/cpu.sh`, run twice — §4):

```
build_trim25p.py --source ~/upb-runtime/staging-trim3/replay_dees_trim.jsonl \
  --validate-config ~/upb-runtime/exp/nc1/SEQSTEP3TRIM2-S11/train/config.json \
  --targets cs=85,de=121,en=82,hi=71,it=93,sw=90,xh=18,yo=86,es=60 \
  --out ~/upb-runtime/staging-trim25p/replay_dees_trim25p.jsonl \
  --receipt ~/upb-runtime/staging-trim25p/receipt.json
```

Method (deterministic; generalises `build_trim17p.py`): deduped source
(trainer convention); per language, rows ordered by ascending
`sha256(filename)`; pool = **smallest such prefix whose simulated
effective count equals the derived target**. All nine crossings are
exact (no overshoot; the builder fails closed if effective jumps over a
target — as it demonstrably did for it94). Extending the prefix beyond
the target size adds same-speaker rows that rescue earlier singleton
primaries. Output rows are the original source JSON objects re-dumped
with `json.dumps(ensure_ascii=False)`, sorted globally by
`sha256(filename)`, trailing newline.

| lang | source raw → deduped (effective) | target effective | **pool prefix** | **effective (sim.)** | dropped in pool | max manifest dur. (s) |
|---|---|---|---|---|---|---|
| cs | 340 → 340 (340) | 85 | 85 | **85** | 0 | 17.88 |
| de | 724 → 484 (484) | 121 | **130** | **121** | 9 | 19.99 |
| en | 327 → 327 (327) | 82 | 82 | **82** | 0 | 18.656 |
| es | 241 → 241 (241) | 60 | **65** | **60** | 5 | 19.02 |
| hi | 284 → 284 (284) | 71 | 71 | **71** | 0 | 19.0 |
| it | 374 → 374 (373) | 93 | **101** | **93** | 8 | 16.15 |
| sw | 360 → 360 (360) | 90 | 90 | **90** | 0 | 15.75 |
| xh | 70 → 70 (70) | 18 | 18 | **18** | 0 | 8.04 |
| yo | 345 → 345 (345) | 86 | 86 | **86** | 0 | 19.08 |
| **total** | 3065 → 2825 (2824) | **706** | **728** | **706** | **22** (de9 es5 it8) | |

Predicted trainer config if run as drafted (SIMULATED): `replay_rows`
706, `dropped_prompt[2]` = 22, `replay_rows_by_language` = targets
above; the 3000 cap stays a no-op (`final_chain_stages` in the receipt).
The 22 extra pool rows over the 706 target are predicted prompt-dropped
in-prefix singletons (de/es/it only). The TRIM25P pool is a per-language
superset of the TRIM17P pool (same sha-order prefixes at larger
targets; audited in §4).

| artefact | where | sha256 |
|---|---|---|
| `replay_dees_trim25p.jsonl` (728 rows) | dgx `~/upb-runtime/staging-trim25p/` | `e7d8108674886dbb22687e11297fae1bfcf8ad428cf2d4e4de6a24f05e2901da` |
| `receipt.json` | same dir (copy here) | `49a676d99f796de7f33d0c9d55850ba0c5efc4b9b5ca956dbc2372d15fcd69d5` |
| builder `build_trim25p.py` | same dir (copy here) | `bc58c68d44fc991807f1634475a3c2b6519263407d1bf60c3de6bc55f34f188b` |
| entry draft (9 entries) | same dir (copy here) | `b3c8e9f17cb2e48edcf0b697b2c7a300194b6fa696016f9abfc3e3aec4170e6f` |

Source: `~/upb-runtime/staging-trim3/replay_dees_trim.jsonl`
(sha256 `b745ae4e…`, 3065 raw → 2825 deduped → 2824 effective).
Receipt `builder_sha256` equals the copied builder's sha256 above
(verified locally after copy-back).

## 4. Verification (MEASURED)

- **Two-build byte-identical:** builder run twice via cpu.sh (second
  build into `build2/` inside the staging dir); pool and receipt
  `cmp`-identical (`two_build_check.txt`).
- **Independent audit** (`audit_trim25p.py`, separate group-arithmetic
  code path — kept = self-exempt rows + non-self rows in groups of
  size ≥ 2; no Random picks): `AUDIT_PASS`, exit 0, 20/20 checks
  (`audit.txt`) — unique filenames, subset of deduped source with
  parsed-object equality, sha order, counts/targets as §3,
  dropped-filename lists match the receipt per language, full-source
  group arithmetic reproduces the STEP3TRIM2 config, pool-kept ⊆
  full-pool-kept (every kept pool row was kept in the validated full
  run, where the cache stage dropped 0), TRIM17P pool ⊆ TRIM25P pool,
  targets re-derived from effective counts, deduped-based targets
  re-derived and recorded-not-used, and it94 proven unattainable by any
  prefix.
- **Audio paths / fields:** all 728 `audio` paths exist; all `ipa`
  non-empty; all 500 self-prompt rows' `prompt_audio` files exist and
  differ from the target recording (the `acquire3.py:534`
  prompt==target guard).
- **Cache-stage duration risk:** actual `sf.info` durations of all 728
  pool audio files ≤ 19.99 s, none > 20.0 s (`audit.txt`). On current
  files the cache stage is predicted to drop 0 rows — still SIMULATED
  (no trainer run, §6).
- **Builder fail-closed asserts exercised:** source sha, config identity
  (seed/cap/not-stratified/manifest-record), §2 exact reproduction,
  derived targets == pinned targets and caller `--targets` cross-check,
  deduped-count pins, exact-effective crossings (including the real
  it94 jump-over failure on the first run, §2), manifest-duration
  ≤ 20.0 s, pool under the 3000 cap, whole-pool chain simulation ==
  targets, unique filenames.

## 5. Entry draft + preflight/exposure (MEASURED; NOT QUEUED)

Draft cloned by `make_entries_trim25p.py` (sha256 `aa1e9643…`) from
`reviews/20261215_research/SEQSTEP3TRIM17P_ENTRIES_20261218.json`
(sha256 `b3a1d9c0…`, verified after copy to the staging dir, asserted
in-script). Transformations only: ids `SEQSTEP3TRIM17P-11 →
SEQSTEP3TRIM25P-11` (`SA-E1-DGX-SEQSTEP3TRIM25P-11-{TRAIN,DE500,ES500,
PT500,PV500}-{GEN,SCORE}`, depends targets renamed likewise);
arm/paths `SEQSTEP3TRIM17P-S11 → SEQSTEP3TRIM25P-S11`; TRAIN-only
`UPB_REPLAY_MANIFEST=…/staging-trim17p/replay_dees_trim17p.jsonl →`
`UPB_REPLAY_MANIFEST=/home/gabriele/upb-runtime/staging-trim25p/replay_dees_trim25p.jsonl`
(new pool sha `e7d81086…` asserted against the builder receipt
in-script, not hand-derived). Independently re-parsed locally: only
`id`, `command`, `expect` changed on every entry, plus `depends` on the
4 SCORE entries; TRAIN command token diff is exactly the replay env
value and the arm token; zero `TRIM17P` strings remain. 9 entries, all
`PENDING`, declared `gpu_h` unchanged from the clone (0.6 + 0.3×3 +
0.15 = **1.65 GPU-h**). Recipe otherwise identical (gate `VELDIST8`,
parent SEQTRIM-S11 EMA, seed 11, 500 steps, λ_vel 1.0 / eos 0.01 / z 0,
donor-share 0.25).

- **PT donor envs unchanged** (asserted token-equal in the maker; files
  exist): `UPB_DONOR_MANIFEST=…/staging-trim4/pt_dose/R1.jsonl` (trimmed,
  sha `42e17ef4…`), `UPB_DONOR_RECEIPT=…/staging-trim4/pt_dose/R1.receipt.json`,
  `UPB_DONOR_DEV_MANIFEST=…/exp/s1/pt_dose/dev.jsonl` (untrimmed),
  `UPB_DONOR_LANGUAGE=pt`; `UPB_GATE_STAGE=VELDIST8` also unchanged.
- **Parent constructed by glob in the maker**
  (`~/upb-runtime/exp/nc1/SEQTRIM-S11/train/checkpoint_*.pt` → exactly
  one match, asserted equal to the canonical path and to the token
  already in the source TRAIN command; not hand-typed): exists,
  5,021,307,697 bytes, sha256 `42ca04f8e6aea07a8e75fc183bce15c98302068409185001d6d0cdc9557b732f` ✓
  (`make_entries_output.json` records glob, token diffs, env swap).
- **Fresh dgx queue snapshot** copied read-only into the staging dir
  (`queue_snapshot.json`, sha256 `cc984d3b…`; 936 entries: PASS 636 /
  BLOCKED 137 / FAILED 96 / INCONCLUSIVE 55 / SKIPPED 10 / RUNNING 1 /
  PENDING 1 — the active entries are the coordinator's
  SEQSTEP3TRIM17P-23 PV500 pair, untouched; `queue_check.txt`); no
  `SEQSTEP3TRIM25P` ids present; draft ids ∩ snapshot ids = ∅. Live
  queue sha re-read after all runs: still `cc984d3b…` — nothing was
  written to the queue (`input_verification.txt`). `add_entries` was
  not run; the draft is not queued. Fresh budget diagnostic at session
  start (read-only): 171.364 / 380 GPU-h used, 208.636 remaining; this
  prep spent 0 GPU-h.
- **Plain preflight** (`preflight_plain.txt`): `{"ok": true, "errors":
  [], "warnings": [exposure-not-run warning on TRAIN], "checked": 9}`,
  exit 0. The warning is the expected no-context notice.
- **Exposure-wired preflight, pinned** (`preflight_exposure.txt`;
  `--acquire3 ~/upb/upbn/acquire3.py --run-train-script
  ~/upb/standalone/run_train.sh --expected-run-train-sha256
  84dcd9bf841ba23797406e0086bbbc7be0627101a4ef4793b5d3b1146abab5b6` —
  full sha256 recomputed from the worker's `run_train.sh` via
  `sha256sum` this session, inside `run_preflights.sh`): `{"ok": true,
  "errors": [], "warnings": [], "checked": 9}`, exit 0. No
  `--allow-unpinned-run-train`.
- **Standalone exposure CLI** (`exposure_cli.txt`; after sourcing
  `standalone/env.sh`, `--stage /home/gabriele/fable-upb-staging`):
  verdict **PASS**, ok true, exit 0; TRAIN entry 9/9 checks PASS
  (`trainer_default_resolved`, `replay_manifest_exists` [728 rows, sha
  `e7d81086…`], `replay_languages_covers_manifest`,
  `replay_effective_rows_positive` [covered 728],
  `replay_cap_preserves_coverage` [cap 3000 preserves all 9 languages],
  `donor_manifest_exists` [trimmed PT donor, 196 `pt` rows, sha
  `42e17ef4…`], `donor_language_match`, `run_train_env_honouring`,
  `run_train_hash` [`84dcd9bf…`]); the 8 GEN/SCORE entries SKIP
  (non-train). Recorded context: entry `--replay-languages` resolves
  all 9 languages (trainer default parsed for the record is
  `en,it,hi,xh,yo,sw,cs` — de/es enter via the entry flag, verified
  against the manifest by the contract).
- **Negative control** (`preflight_negctrl.txt`): same wired preflight
  with the replay path replaced by a missing file FAILs as required
  (`ok: false`, `replay_manifest_exists: [FAIL] …`, exit 1), proving the
  passing run resolves the TRIM25P manifest.
- Inputs verified present with hashes (`input_verification.txt`):
  source trimmed manifest/receipt, new pool, trimmed PT donor
  manifest/receipt, PT dev, parent checkpoint, DE/ES/PT eval manifests,
  `run.sh`, `preserve_score.sh`, STEP3TRIM2 config. Tool hashes on dgx
  equal local: `entry_preflight.py c69486cf…`,
  `exposure_contract.py a30a5962…`, `upbn/acquire3.py 9dc709db…`,
  `standalone/run_train.sh 84dcd9bf…`. Disk 672G free on dgx at check
  time.

## 6. Evidence classification + NOT verified

- MEASURED: trainer-rule code read (file:line above; worker copies
  hash-identical to local); §2 exact reproduction of STEP3TRIM2 config
  (2824 effective / 1 dropped, per-language) by two independent code
  paths (builder simulation and audit group arithmetic); pool
  construction, counts, hashes, two-build equality; subset/object-
  equality/order checks; audio existence and actual durations;
  deduped-based it94 unreachability (builder fail transcript +
  diagnostic full scan + audit full scan); entry-draft transformation
  and parent glob/sha; preflight/exposure outcomes incl. negative
  control; fresh queue snapshot and unchanged live-queue sha.
- SIMULATED (validated model, not a trainer run): TRIM25P effective
  counts (706; per-language targets) and predicted `dropped_prompt[2]`
  = 22 / `replay_rows` = 706 if queued as drafted; predicted
  cache-stage drop of 0 (actual durations audited, pool-kept ⊆
  validated full-run kept set).
- HYPOTHESIS: that the ~25% compressed trimmed pool at step 3 holds the
  PV macro leg the 17% pool failed (the discriminator premise) —
  untested here; this prep makes no retention, cap-rate or PER claim.
- PROVISIONAL: `build_trim25p.py` / `audit_trim25p.py` /
  `make_entries_trim25p.py` pending independent review (rule 7). Kept
  in `staging-trim25p/` + this directory only, not promoted into
  `experiments/`.
- DEVIATION REQUIRING COORDINATOR CONFIRMATION: targets derived from
  validated *effective* counts (it93, total 706) rather than the tasked
  *deduped* counts (it94, total 707), because it94 is unattainable by
  any sha-prefix of the deduped source under the specified selection
  method (§2, three independent computations). If the coordinator
  instead requires the deduped-based 707, the selection method itself
  must change (pair-aware selection, or accepting the it95 overshoot
  prefix) — neither is built here, and the pools would differ.
- NOT VERIFIED: (1) no trainer/GPU execution — smoke, training,
  generation and the cache stage/prompt==target guard at runtime were
  not exercised (actual durations and self-prompt file identity audited
  directly; non-self mate picks are simulated only); (2) audio
  decodability/quality and IPA↔audio correctness beyond existence,
  duration and source-object equality; (3) dgx symmetry — pool and
  draft are dgx-only per task (entries are DGX entries); before any
  dgx2 use, copy `staging-trim25p` and verify hashes there (AGENTS.md
  §11); (4) entry behaviour under the live queue worker —
  preflight/exposure are static checks; `add_entries` and any release
  are the coordinator's steps, not done here, and the snapshot will go
  stale (re-preflight against a fresh snapshot at queueing time);
  (5) alternative pair-aware constructions not built (e.g. a
  mate-jumping selection with pool == effective and no wasted rows) —
  the sha-prefix-extension design was specified because it preserves
  the PROP10P/PROP17P/TRIM17P builder convention exactly; a coordinator
  preferring a no-wasted-rows pool should say so before queueing, as
  the pools differ.

## 7. Files in this directory

`REPORT.md` (this file) · `build_trim25p.py` · `audit_trim25p.py` +
`audit.txt` · `diag_it_jump.py` + `it_jump_diagnostic.txt` (it94
unreachability evidence) · `receipt.json` · `make_entries_trim25p.py` +
`make_entries_output.json` · `SEQSTEP3TRIM25P_ENTRIES_DRAFT_20261218.json` ·
`two_build_check.txt` · `preflight_plain.txt` · `preflight_exposure.txt` ·
`exposure_cli.txt` · `preflight_negctrl.txt` · `queue_check.txt` ·
`input_verification.txt` · `queue_snapshot_stats.py` · `run_preflights.sh`
(exact recorded commands; the `.txt` files hold the verbatim outputs).
Worker-only (not copied to the dev machine): `replay_dees_trim25p.jsonl`,
`queue_snapshot.json`, `entries_negctrl.json`, `build2/`, build/maker
stdout+stderr logs, and the staged copy of the source entries, in
`dgx:~/upb-runtime/staging-trim25p/`. Nothing was committed; no edits
outside this directory and that staging dir.
