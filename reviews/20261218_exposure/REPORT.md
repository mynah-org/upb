# Effective-exposure contract — implementation report (Task A, 2026-12-18)

Status: **implemented and locally verified; PROVISIONAL pending independent review**
(`docs/REVIEW_POLICY.md`). Not committed (per task instructions). No trainer
changes, no GPU work, no queueing. Worker writes: `/tmp` scratch only
(`/tmp/exposure_contract.py`, `/tmp/exposure_scan.csv`, `/tmp/post_*.json` on dgx).

## 1. Existing infrastructure found — and why a new tool, not an extension

Found first, reused where it fits:

| Existing piece | What it does | Why it does not cover this contract |
|---|---|---|
| `experiments/prosody/exposure_replay.py` (Stable, `docs/RESEARCH_TOOLS.md` §16) | Offline *segment* exposure audit over caller-supplied `--config/--donor/--replay` files; EXPECTED/BOUND/REALISED/UNKNOWN labels; imports `exposure_audit2` for segment counting | Never resolves a queue entry's env+flags against the trainer's current defaults; never compares manifest languages to resolved `--replay-languages`; never inspects the deployed launcher; emits no pass/fail gate |
| `experiments/r9/next/exposure_audit2.py` | Static manifest segment audit (encoder segments per row) | Segment counting only; no entry/config/launcher reconciliation |
| `experiments/prosody/capability_atlas.py` | Per-checkpoint evidence join (coverage+exposure+recall/FA) | Joins readout evidence; does not gate training exposure |
| `experiments/nc1/entry_preflight.py` | Fail-closed queue-entry preflight (status, seeds, cardinality, format braces…) | No manifest-language vs `--replay-languages` check; no launcher-hash/env check; no trainer-default parsing |

Decision: **new tool `experiments/r9/exposure_contract.py`** (pure stdlib),
sharing only the manifests'/config's conventions (`language`, `duration`,
`replay_rows_by_language`, `manifests_sha256`) with the above. The contract is a
cross-file reconciliation (entry ↔ trainer default ↔ manifests ↔ deployed
launcher ↔ finished-run config), which none of the segment auditors attempt.

## 2. What was built

### `experiments/r9/exposure_contract.py` (new)

Schema `upb-exposure-contract/1`; verdicts `PASS` / `PASS_WITH_EXCLUSIONS` /
`FAIL` (exit 0 / 0 / 1; usage or unreadable input files exit 2 with a
structured error). One JSON object on stdout, optionally `--out FILE`.
UNKNOWN in any non-advisory required check ⇒ overall FAIL (fail-closed).

**Pre-train** (`--entry ENTRIES.json`; entry dict, list, or `{"entries":[…]}`;
non-training entries are reported `SKIP`):

- `trainer_default_resolved` — `--replay-languages` default **parsed from
  acquire3 source** (`--acquire3`, default repo `upbn/acquire3.py`); never
  hard-coded. Parse failure without an entry flag ⇒ FAIL.
- `launcher_arg_override` — launcher entries (`run.sh train` /
  `run_train.sh`) passing launcher-set flags (`--replay-manifest`, …) ⇒ FAIL.
- `replay_manifest_exists` — resolved manifest (`UPB_REPLAY_MANIFEST`, else
  `--stage`/`--replay-default` launcher default) exists; sha256 + per-language
  rows/seconds recorded (`duration`, else `seconds`; absent field ⇒ no seconds
  entry, never a fabricated 0). Rows without `language` ⇒ FAIL. No env and no
  stage ⇒ UNKNOWN ⇒ FAIL overall.
- `replay_languages_covers_manifest` — resolved languages (entry flag, else
  parsed default) ⊇ manifest languages, **or** every missing language is
  declared allowed-excluded in the entry: `exposure_allow_excluded_languages`,
  `exposure_contract.allow_excluded_languages`, env
  `UPB_EXPOSURE_ALLOW_EXCLUDED`, or CLI `--allow-excluded`. Declared-and-absent
  ⇒ `PASS_WITH_EXCLUSIONS` with the exclusion + source recorded.
- `donor_manifest_exists` / `donor_language_match` — donor manifest exists and
  **every** row's language equals the resolved donor language (entry
  `--donor-language`, else `UPB_DONOR_LANGUAGE`, else `kab` only for the
  launcher-default donor). Mixed-language donor manifests FAIL (trainer drops
  the rest silently).
- `run_train_env_honouring` / `run_train_hash` — deployed `run_train.sh`
  (`--run-train-script`, repeatable; default repo file) must assign `REPLAY`
  from `UPB_REPLAY_MANIFEST`; a hard-coded `REPLAY=…r9pool7s…` line without the
  env var ⇒ FAIL (SEQ46-02 shape). sha256 must equal the expected hash when
  supplied (`--expected-run-train-sha256 HEX|PATH=HEX`, repeatable, or
  `--run-train-sha256-map MAP.json`); no expected hash ⇒ recorded as WARN.

**Post-train** (`--run-dir DIR` = arm dir, its `train/` subdir, or `config.json`):

- `replay_manifest_coverage` — `replay_rows_by_language` keys cover the
  recorded replay manifest's languages (minus `--allow-excluded` declarations).
- `sampled_languages_match` — keys == config `replay_languages` ∩ manifest
  languages (minus declared). A binding `max_replay_rows` cap degrades a
  *missing* language to WARN (cap recorded as explanation); an *extra* sampled
  language always FAILs.
- `replay_rows_by_language_sum`, `replay_rows_positive`, `donor_rows_positive`,
  `donor_seconds_positive` (`--allow-zero-donor`/`--allow-zero-replay` ⇒ WARN).
- `parent_sha_recorded`, `donor_manifest_sha_recorded`,
  `replay_manifest_sha_recorded` — recorded presence; recomputed-and-compared
  when the manifest is readable. `--replay-manifest` override compares the
  intended manifest's sha against the recorded one (catches SEQ46-02 intent
  drift post-hoc).
- `donor_language_match` (post view) and `during_telemetry_languages`
  (**advisory**): `train_telemetry.jsonl` carries only sampler pass counts.
  Stratified runs' `replay:<lang>` keys are verified (FAIL on mismatch);
  non-stratified runs have **no per-language field** ⇒ UNKNOWN, verdict relies
  on the config checks (verified on real arms, §4). Advisory UNKNOWN never
  fails the verdict; advisory FAIL always does.

**Scanner** (`--scan-root ROOT [--arm-glob PAT] [--max-arms N] [--out CSV]`):
every `<ARM>/train/config.json` (sorted; bounded by glob/max-arms) → CSV with
columns `arm,config_path,replay_manifest,manifest_exists,
manifest_sha256_recorded,manifest_sha256_actual,manifest_languages,
config_replay_languages,replay_rows_by_language,replay_rows,donor_rows,
donor_seconds,missing_languages,extra_languages,status`; status ∈
`SEQ46_01_SIGNATURE | UNEXPECTED_LANGUAGES | OK | UNRESOLVABLE_MANIFEST |
UNREADABLE_CONFIG | NO_REPLAY_FIELDS`. The scanner is a *report*, not a gate:
exit 0 when the sweep completed (signatures are CSV rows).

Path resolution: `$HOME`/`~/` → `--home`; worker-recorded `/home/<user>/…`
remapped onto `--home` when the as-written path does not exist here.

### Wiring into `experiments/nc1/entry_preflight.py` (additive only)

Done, because it fitted cleanly: `preflight(…, exposure=None)` — when (and only
when) a context dict is supplied, training entries additionally run the
contract pre-train check; FAILs become `check="exposure_contract"` errors,
declared exclusions become warnings. Loader failure ⇒ error (fail-closed,
since the caller asked for the context). CLI flags `--acquire3`,
`--run-train-script`, `--expected-run-train-sha256` build the context.
**Without a context, behaviour is byte-for-byte the previous behaviour**
(existing 15 tests pass unchanged; pinned by a new test). The coordinator
decides when production invocations pass the flags; the standalone tool is
usable as the gate meanwhile.

### Files

- `experiments/r9/exposure_contract.py` (new)
- `tests/test_exposure_contract.py` (new, 30 tests)
- `experiments/nc1/entry_preflight.py` (modified additively: +98/−4 lines)
- `tests/test_nc1_entry_preflight.py` (appended wiring tests only, +51 lines)
- `reviews/20261218_exposure/REPORT.md` (this file)

No `upbn/*.py` changes. `git diff --name-only` shows only the two preflight files.

## 3. Verification (local, Mac, pure tests)

```
python3 -m pytest -q tests/test_exposure_contract.py        # 30 passed
python3 -m pytest -q tests/test_nc1_entry_preflight.py       # 17 passed (15 pre-existing + 2 wiring)
python3 -m pytest -q tests/test_exposure_replay.py tests/test_exposure_audit2.py  # 26 passed (untouched neighbours)
```

Regression shapes (each defective fixture paired with its corrected form,
flipping PASS↔FAIL — mutation-style discrimination):

- **SEQ46-01**: manifest {en,cs,de} + no `--replay-languages` + fake default
  excluding de ⇒ FAIL naming `de`; same entry with `--replay-languages …,de`
  ⇒ PASS. Real-trainer-default variant: entry against the actual
  `upbn/acquire3.py` default (`en,it,hi,xh,yo,sw,cs`) ⇒ FAIL (skips cleanly if
  a future default ever includes `de`). Parse-not-hardcode proven by a fake
  acquire3 whose default text drives the verdict both ways.
- **Declared exclusion**: entry-declared `de` (field, nested field, and env
  spellings) ⇒ `PASS_WITH_EXCLUSIONS` + recorded source; partial declaration
  (manifest also has undeclared `fr`) ⇒ FAIL.
- **SEQ46-02**: hard-coded `REPLAY=$UPB_STAGE/data/r9pool7s/train.jsonl`
  snippet ⇒ FAIL `run_train_env_honouring`; env-honouring form ⇒ PASS; sha256
  match/mismatch (incl. the repo launcher against the recorded fixed hash
  `84dcd9bf…`) ⇒ PASS/FAIL.
- Donor language mismatch, mixed donor manifest, missing manifest,
  unresolvable launcher default (UNKNOWN⇒FAIL), launcher-arg override,
  no-language rows, seconds counting (and seconds-absent ≠ 0).
- Post-train: SEQ46-01 signature config ⇒ FAIL on coverage; correct config ⇒
  PASS; declared exclusion ⇒ PASS_WITH_EXCLUSIONS; zero donor seconds, missing
  parent sha, extra sampled language, manifest sha mismatch, missing config ⇒
  FAIL; stratified telemetry present/absent-language and non-stratified UNKNOWN
  advisory behaviours.
- Scanner: signature/OK/unresolvable arms, CSV round-trip, glob+max-arms
  bounds, CLI exit 0 with signatures present / exit 2 on missing root.
- Module-copy robustness: loading the tool from a bare `/tmp`-style path must
  not crash (regression from the dgx smoke bug below).

Verified CLI usage (run on fixtures, Mac):

```
python3 experiments/r9/exposure_contract.py --entry bad.json \
  --run-train-script standalone/run_train.sh \
  --expected-run-train-sha256 84dcd9bf841ba23797406e0086bbbc7be0627101a4ef4793b5d3b1146abab5b6
# → exit 1, verdict FAIL (replay_languages_covers_manifest: ['de'] …)
# same entry + --replay-languages en,cs,de appended → exit 0, verdict PASS
python3 experiments/nc1/entry_preflight.py bad.json --acquire3 upbn/acquire3.py \
  --run-train-script standalone/run_train.sh   # → exit 1, exposure_contract error
```

## 4. Worker smoke (dgx, read-only, CPU) — scanner validated on real arms

Commands (tool copied to `/tmp` scratch; run through the worker CPU wrapper):

```
scp experiments/r9/exposure_contract.py dgx:/tmp/exposure_contract.py
ssh dgx '~/fable-upb-staging/cpu.sh /tmp/exposure_contract.py \
  --scan-root ~/upb-runtime/exp/nc1 --arm-glob "SEQ*" --max-arms 16 \
  --out /tmp/exposure_scan.csv'          # exit 0, 12 arms with train/config.json
ssh dgx 'sha256sum ~/upb/standalone/run_train.sh'
# 84dcd9bf841ba23797406e0086bbbc7be0627101a4ef4793b5d3b1146abab5b6  (== repo hash)
```

Bounded result (12 SEQ arms with a train config on dgx; full CSV at
`dgx:/tmp/exposure_scan.csv`):

| arm | status | missing | note |
|---|---|---|---|
| SEQANCH-S11 | **SEQ46_01_SIGNATURE** | de | replay_rows=2099 |
| SEQDIST-S11 | **SEQ46_01_SIGNATURE** | de | |
| SEQDIST2-S11 | **SEQ46_01_SIGNATURE** | de | |
| SEQDISTNULL-S11 | **SEQ46_01_SIGNATURE** | de | |
| SEQREP-S11 | **SEQ46_01_SIGNATURE** | de | |
| SEQREP-S23R | **SEQ46_01_SIGNATURE** | de | |
| SEQDEREPLAY-S11 | OK | — | de:484 sampled |
| SEQQDEREPLAY2-S11 | OK | — | de:484 |
| SEQSTEP3-S11 / SEQSTEP3L2-S11 | OK | — | de:484, es:241 |
| SEQDEESR-S11 / SEQENC-S11 | OK | — | r9pool7s replay (no de in manifest) |

This reproduces the ledger SEQ46-01 arm list exactly on the dgx subset, and
clears the corrected single-variable arms. Recorded manifest sha256 ==
recomputed sha256 for every row scanned (`ebbbd45f…` replay_mixed,
`44005561…` r9pool7s, `b415a6e4…` replay_dees).

Post-train spot checks on dgx (same invocation form, `--run-dir`):

- `SEQREP-S11` → exit 1, FAIL solely on `replay_manifest_coverage`
  (`sampled_languages_match` PASS: config ∩ manifest legitimately excludes de —
  coverage is the SEQ46-01 catcher, as designed).
- `SEQDEREPLAY-S11` → exit 0, PASS. `during_telemetry_languages` = UNKNOWN
  advisory on both (non-stratified: no per-language telemetry field exists) —
  confirming §2's design statement on real data.

**Bug found by the smoke and fixed:** the first dgx run crashed at import
(`Path(__file__).parents[2]` when copied to `/tmp`). Fixed with a
marker-based repo-root search (falls back gracefully outside a checkout) and a
regression test (`test_module_loads_when_copied_outside_repo`). Retrospective
impact: none on prior results — no prior results used this tool; the fix is in
the shipped revision and all 47 tests pass on it.

## 5. Docs section draft (for `docs/RESEARCH_TOOLS.md`; not applied — coordinator applies after review)

> ## 17. `exposure_contract.py` — fail-closed effective-exposure contract — **Experimental** (pending independent review)
>
> **Problem.** Two measured defects silently changed what a run trained on:
> SEQ46-01 (entries built a mixed-language replay manifest but never passed
> `--replay-languages`, so the trainer default excluded the manifest's DE
> slice; caught only from a finished run's config) and SEQ46-02 (one worker's
> deployed `run_train.sh` hard-coded the replay manifest, ignoring
> `UPB_REPLAY_MANIFEST`). This tool gates both before and after training.
>
> **How.** Pre-train resolves a queue entry's env/flags (replay/donor manifests
> and languages), parses the trainer's `--replay-languages` default from
> `upbn/acquire3.py` source (never hard-coded), counts manifest languages
> (rows + seconds where the field exists), and checks the deployed
> `run_train.sh` honours `UPB_REPLAY_MANIFEST` and matches an expected sha256
> when supplied. Excluded languages pass only when explicitly declared in the
> entry (`exposure_allow_excluded_languages`, env
> `UPB_EXPOSURE_ALLOW_EXCLUDED`, or `--allow-excluded`) and are recorded.
> Post-train reconciles `train/config.json` (`replay_rows_by_language`,
> `replay_languages`, `manifests_sha256`, parent sha) against the manifests;
> telemetry language checks are advisory (non-stratified runs record none).
> `--scan-root` retrospectively flags the SEQ46-01 signature in existing arms
> as CSV (a report, exit 0). Verdicts PASS / PASS_WITH_EXCLUSIONS / FAIL map to
> exit 0 / 0 / 1; UNKNOWN required checks FAIL closed.
>
> **Usage.**
> `python3 experiments/r9/exposure_contract.py --entry ENTRIES.json --run-train-script standalone/run_train.sh --expected-run-train-sha256 <HEX>`
> · `--run-dir <ARM>` for a finished run ·
> `--scan-root ~/upb-runtime/exp/nc1 --arm-glob 'SEQ*' --max-arms 16 --out scan.csv` for a bounded retrospective sweep.
> Also wired (opt-in) into `experiments/nc1/entry_preflight.py` via
> `--acquire3/--run-train-script/--expected-run-train-sha256`.
>
> **Limits.** Checks the effective *pool* (manifest languages vs sampled-language
> keys), not per-row realised draws (that is `exposure_replay.py`). Trainer
> audio-cache drops can empty a language slice; post-train then FAILs until the
> exclusion is declared — fail-closed by design. Worker paths need `--home`
> remapping off-worker. Scanner bounds (`--arm-glob/--max-arms`) must be stated
> whenever a partial sweep is quoted.
>
> **Tests.** `tests/test_exposure_contract.py`, `tests/test_nc1_entry_preflight.py`.

## 6. NOT verified / outstanding

- **Independent review pending** — results are PROVISIONAL until a second
  model reviews the actual source+tests (`docs/REVIEW_POLICY.md`). No Neon /
  OpenCode review bundle was run in this task.
- **dgx2 not scanned.** The smoke ran on dgx only (bounded 12-arm SEQ subset),
  per task scope. The full retrospective sweep (both workers, all arms) is the
  coordinator's separate retrospective-audit subagent's job; SEQ46-02-affected
  arms live on dgx2 and are therefore *not* re-verified here beyond their
  ledger entries.
- **No expected-hash map is deployed anywhere yet.** `run_train_hash` is WARN
  when no expected sha is supplied; the coordinator must supply per-worker
  expected hashes (repo hash `84dcd9bf…` verified on dgx and locally) for the
  hash check to bite. Env-honouring pattern check bites regardless.
- **`entry_preflight` wiring is default-off.** Existing production invocations
  without the new flags behave exactly as before; enforcement starts when the
  coordinator passes `--acquire3/--run-train-script` (or the standalone tool is
  invoked in the queue path).
- **DURING check is genuinely limited:** real arms are non-stratified, so the
  advisory check returned UNKNOWN on both dgx spot checks. Per-step sampled
  languages remain unrecorded by the trainer; closing that needs a trainer
  telemetry change (out of this task's scope — no `upbn/` edits).
- Scanner exit-0-with-signatures semantics is a design choice (report, not
  gate) — flagged for coordinator confirmation.
- Not run: any GPU job, queue entry, trainer test suite, or worker test suite.
  Local verification is pure-CPU pytest on the two named test files plus the
  dgx read-only smoke above.
