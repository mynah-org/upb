# Exposure-contract fix pass — implementation report (2026-12-18)

Status: **PROVISIONAL** — implemented by the owning subagent, **not yet
independently re-reviewed** (coordinator runs the re-review), not committed,
not deployed to any worker (deploy is the coordinator's step).

Spec: `reviews/20261218_exposureview/REPORT.md` (independent review, verdict
FIX-FIRST). Owned files changed only:

- `experiments/r9/exposure_contract.py` (1194 → 1739 lines, sha256 `a30a5962…`)
- `experiments/nc1/entry_preflight.py` (wiring only, sha256 `c69486cf…`)
- `tests/test_exposure_contract.py`, `tests/test_nc1_entry_preflight.py`
- this report. No trainer changes, no worker writes.

All four blocking items (§6.1–6.4 of the review) are fixed; the cheap second
wave items are fixed too, the rest are documented (see "Documented, not
fixed").

## Evidence (pre-fix discrimination + post-fix suite)

- Before any source edit, with the new tests in place:
  `python3 -m pytest -q tests/test_exposure_contract.py tests/test_nc1_entry_preflight.py`
  → **22 failed, 47 passed**. Every failure is a new test below; all 47
  pre-existing tests passed unchanged (the test-helper change — auto-pinning
  the launcher hash unless a test passes the hash kwargs explicitly — is
  compatible with the old source).
- Stash-check after implementation (source-only revert, tests kept):
  `git stash push -- experiments/r9/exposure_contract.py experiments/nc1/entry_preflight.py`
  → same **22 failed, 47 passed** on the old source; `git stash pop` restored.
- After fixes: **69 passed** (47 in `test_exposure_contract.py`,
  22 in `test_nc1_entry_preflight.py`).
  `python3 -m py_compile` on both source files: OK.
- Real-repo smoke (local, synthetic entry): `--replay-lang en,cs` (abbreviated)
  against the real `upbn/acquire3.py` default parser and the repo
  `standalone/run_train.sh` pinned at its verified sha256 `84dcd9bf…` →
  exit 0, verdict PASS, all 9 checks PASS; same invocation without the pinned
  hash → exit 1, verdict FAIL.
- Fallback option-list check (script): options parsed from the real
  `upbn/acquire3.py` vs the in-code fallback list → `real not in fallback: []`,
  `fallback not in real (minus --help): []` — the fallback is exactly today's
  trainer option set.

## Blocking fix 1 — preflight wiring fail-closed

`experiments/nc1/entry_preflight.py::_exposure_preflight` now maps **every
non-PASS check (FAIL, UNKNOWN, WARN)** to a preflight error
(`"<check>: [<STATUS>] <detail>"`), with a defensive FAIL-verdict-with-no-check
error. An empty or non-dict `exposure` context is an error per entry — no
silent skip when a context was requested. `allow_zero_replay` /
`allow_unpinned_run_train` context keys are threaded through (note: in the
pf wiring a resulting WARN still surfaces as an error, per the task's
"every non-PASS" rule; the recorded opt-outs are effective in the standalone
gate). `stage` works as an alias for `stage_dir`; string `allow_excluded`
and string `run_train_scripts` are normalised instead of iterated per-char.

CLI path added so pf can supply the full context:
`--stage`, `--replay-default`, repeatable `--run-train-script` (was
last-wins), repeatable `--expected-run-train-sha256`, `--run-train-sha256-map`,
repeatable `--allow-excluded`, `--allow-zero-replay`,
`--allow-unpinned-run-train`. The exact production context object is
documented in the module docstring. With no context at all, `ok` semantics
are unchanged (additive), but train entries now draw a warning
"exposure contract not run: no context supplied".

Tests (all fail pre-fix):
`test_exposure_wiring_unresolved_entry_fails_closed` (probe W-UNKNOWN),
`test_exposure_wiring_warn_surfaces_as_error` (WARN-only
`trainer_default_resolved`),
`test_exposure_wiring_empty_context_fails`,
`test_no_context_train_entry_warns_exposure_not_run`,
`test_exposure_cli_stage_repeatable_scripts_and_hash` (stage-default
resolution + two repeatable scripts/hashes PASS; same entry without
`--stage` exit 1).

## Blocking fix 2 — launcher gate (hash required, effective assignment)

`check_run_train_script(script, expected, *, allow_unpinned=False)`:

- **Hash REQUIRED in gate mode (the default for pre-train).** No expected
  hash at all → FAIL ("a pinned launcher hash is REQUIRED…").
  `--allow-unpinned-run-train` (CLI) / `allow_unpinned_run_train=True`
  (API + pf context) is the explicit recorded opt-out → WARN; a pinned hash
  that *mismatches* still FAILs under the opt-out. Behaviour change for
  measurement-only callers: they must now pass the pin (today's deployed
  hash `84dcd9bf…` is verified on both workers by the review and in the
  suite) or the explicit opt-out.
- **Key-spelling miss → FAIL listing received keys**
  (`_expected_sha_match` returns received keys + matched key; check data
  carries both). Matching order unchanged: exact path, basename, `'*'`.
- **Env honouring parses effective assignments**: `_replay_assignments`
  finds anchored `REPLAY=` assignments (line start or after `;`, optional
  `export`), skips comment-only lines, strips trailing comments on the
  assignment line itself, and never matches `echo` lines. Bash
  last-assignment-wins: FAIL if the *effective last* assignment doesn't
  reference `UPB_REPLAY_MANIFEST` (detail notes an overridden earlier honour
  line), PASS if it does — including hard-then-honour.

Tests: `test_run_train_hash_required_and_key_miss_fails` (missing → FAIL,
opt-out → WARN/PASS, wrong-key map → FAIL with received keys in detail+data),
`test_run_train_env_honouring_uses_effective_assignment` (honour-then-
override, comment-only honour, echo-only honour, trailing-comment honour →
FAIL; hard-then-honour → PASS),
`test_pre_train_cli_requires_pinned_hash_unless_allowed`.

## Blocking fix 3 — argparse abbreviation resolution

Entry tokens are resolved exactly as argparse would, against acquire3's
option strings (`acquire3_options`: parsed from the supplied acquire3 source
unioned with the verified-current fallback list + `--help`):

- unambiguous proper-prefix abbreviations resolve to their canonical flag
  everywhere it matters: `_arg_values/_arg_last/_flag_present/_flag_form`
  take an `options` argument, used for `--replay-languages`,
  `--replay-manifest`, `--donor-manifest`, `--donor-language`,
  `--max-replay-rows`, `--replay-stratified`, and the launcher-set-flag
  override detection (so `--donor-lang fr` on a launcher entry FAILs
  `launcher_arg_override`, while on a direct entry `--donor-lang es`
  resolves and PASSes). Resolved abbreviations are recorded in the report
  context (`flag_abbreviations_resolved`); the replay-languages source label
  notes "(via abbreviation …)".
- ambiguous abbreviations (prefix of ≥2 options, e.g. `--replay`) → new
  FAIL check `flag_abbreviation_ambiguous` with candidates listed. (The
  trainer itself would refuse these loudly; the contract now FAILs the
  entry instead of PASSing it on a default.)

Tests: `test_abbreviated_replay_languages_resolves_like_argparse`
(probes P1/P2 incl. `=` form; covering abbreviation PASSes),
`test_ambiguous_abbreviation_fails`,
`test_abbreviated_donor_language_resolves_for_direct_entry`,
`test_abbreviated_launcher_set_flag_fails`.

Related cheap fix in the same area: direct acquire3 entries take the donor
language from the `--donor-language` flag only — `UPB_DONOR_LANGUAGE` env no
longer satisfies a direct entry (review probe P19).
Test: `test_direct_entry_donor_language_env_only_fails`.

## Blocking fix 4 — effective-zero replay

New pre-train check `replay_effective_rows_positive`: covered rows
(manifest ∩ resolved replay languages) must be > 0. Empty manifest, or a
manifest whose every language is excluded/undeclared, FAILs pre-train.
`--allow-zero-replay` (now honoured pre-train as well as post-train; API
`allow_zero_replay=`, pf context/CLI `--allow-zero-replay`) downgrades to
recorded WARN. UNKNOWN when the manifest itself is unknown.

Tests: `test_empty_replay_manifest_fails_effective_zero`,
`test_all_declared_excluded_replay_fails_effective_zero` (both also assert
the allow-zero WARN/PASS_WITH_EXCLUSIONS form).

## Second wave — fixed

- **Cap-blind pre-train (P13/P14):** new check
  `replay_cap_preserves_coverage` simulates the trainer cap exactly
  (`_manifest_cap_simulation`: `sha256(filename)` order; stratified
  per-language quota `max // distinct pool languages`; 0/absent = uncapped;
  non-integer/negative → FAIL). A cap dropping any covered language — or a
  stratified quota of 0 emptying the pool — FAILs pre-train; a cap that
  preserves every covered language PASSes (no blanket cap rejection).
  Test: `test_replay_cap_effective_coverage` (incl. abbreviated
  `--max-replay-r`).
- **Scanner `--fail-on-signature`:** opt-in CLI flag exits 1 when any row is
  `SEQ46_01_SIGNATURE`; default remains exit 0 (report mode).
  Test: `test_scanner_fail_on_signature_cli`.
- **Scanner sha verification / garbage / isolation:** manifest unreadable →
  `UNREADABLE_MANIFEST` row (per-arm isolation, sweep continues);
  recorded≠actual sha (both present) → `SHA_MISMATCH` outranking `OK`;
  `<missing>` rows or non-positive sampled counts → `GARBAGE_ROWS`;
  `OK` now requires coverage + sha match + positive counts; signature
  still outranks all.
  Tests: `test_scanner_sha_mismatch_and_garbage_statuses`,
  `test_scanner_per_arm_error_isolation`.
- **Post-train asymmetries (review §1.4):** mixed donor manifest FAILs
  exclusivity (not mere presence); `<missing>`-language rows in the recorded
  replay manifest FAIL (`replay_manifest_rows_wellformed`); zero/non-numeric
  sampled counts FAIL (`replay_rows_by_language_positive`).
  Tests: `test_post_train_mixed_donor_manifest_fails`,
  `test_post_train_missing_lang_rows_and_zero_keys_fail`.
- **Trainer-default parse hardening (P23):** AST-based parse of the
  `add_argument("--replay-languages", default=…)` call (comments cannot
  poison it; multi-line calls parse), anchored regexes only as fallback
  when the source doesn't parse as Python.
  Test: `test_trainer_default_comment_does_not_poison_parse`.

## Documented, not fixed

Recorded in the module docstring "Known limits" (and here): whole-command
token scanning (no shell `;`-segment separation — synthetic-entry robustness
class, production entries are single-command); `run_train.sh`-only trust
boundary (`env.sh`/`guards.sh`/`nc1/run.sh` forwarding are outside the
hash — deployment hash checks remain the symmetric-deployment duty);
cwd-relative manifest paths; empty `--replay-languages ""` divergence
(safe-direction); post-train exclusions must be repeated via CLI;
`run.sh smoke`/indirect invocations are SKIP and unchecked; launcher
assignment parsing is file-order last-wins without evaluating bash
conditionals.

## Existing-test adjustments (helpers only, no weakened assertions)

`pre()` in `test_exposure_contract.py` auto-pins the fixture launcher's
sha256 unless a test passes `expected_run_train_sha256` /
`allow_unpinned_run_train` explicitly; the real-trainer-default test and the
pre-train CLI test pin explicitly; pf wiring tests use a new
`_exposure_ctx()` helper that pins the fixture launcher. All pre-existing
assertions stand.

## NOT verified

- **Independent re-review pending** — this report is the implementer's, the
  change is PROVISIONAL until the coordinator's reviewer confirms it
  (including probes P1–P23 re-runs against the new code).
- No worker deployment and no dgx/dgx2 scanner re-run: the new tool is not
  on the workers (deploy is the coordinator's step; the previously deployed
  copy there is still the reviewed `69b413b1…`). The optional bounded
  `SEQ*` scanner smoke on dgx was therefore not run — it would test the old
  deployed file. Scanner behaviour is covered by local fixture tests.
- No GPU/trainer execution; `upbn/acquire3.py` was not imported/executed
  (abbreviation semantics implemented from argparse rules + the option list
  parsed from its source, verified above against the real file; same caveat
  as the review).
- Docs outside the owned files (e.g. the §17 draft text in
  `docs/SUPERVISED_TRACK.md`, deployment/expected-hash-map rollout) were not
  touched — coordinator's step, together with committing.
- Nothing committed, per task instructions.
