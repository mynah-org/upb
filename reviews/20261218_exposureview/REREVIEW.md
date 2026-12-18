# Re-review — exposure-contract fix pass (2026-12-18)

Reviewer: same independent subagent as `REPORT.md` (FIX-FIRST). Scope: fix
report `reviews/20261218_exposurefix/REPORT.md`; changed sources
`experiments/r9/exposure_contract.py` (1739 lines, sha256 `a30a5962…`,
matches the fix report's prefix) and `experiments/nc1/entry_preflight.py`
(sha256 `c69486cf…`, matches), plus the two test files
(`git diff` shows **zero removed assertions** — helpers only, as claimed).

## Verdict: **APPROVE** (deploy/wire as documented, under the deploy conditions in §5)

All four blocking items from the original review are fixed in gate mode,
verified below by re-running the original adversarial probes (P1–P23, Q, S, W)
plus new counter-constructions against the fix's own parsers. Suite:
`python3 -m pytest -q tests/test_exposure_contract.py
tests/test_nc1_entry_preflight.py` → **69 passed** (re-run by me, Mac).
No regressions on real arms (§3).

| # | Blocking item | Status |
|---|---|---|
| 1 | Preflight wiring drops UNKNOWN/WARN | **FIXED** — every non-PASS check (FAIL/UNKNOWN/WARN) is now a preflight error; empty/non-dict context errors; no-context train entries warn "exposure contract not run" |
| 2 | Launcher WARN-as-PASS (missing hash / key miss / mention-not-assignment) | **FIXED in gate mode** — hash REQUIRED (missing or key-miss ⇒ FAIL, mismatch FAILs even under opt-out); honouring judged on effective last anchored assignment. Residual parser exotics in §4 (R1) only matter in the explicit unpinned tier |
| 3 | Abbreviation-blind `--replay-languages` | **FIXED** — argparse prefix resolution against parsed∪fallback options; restrict/abbrev/`=`/duplicate-last-wins all resolve like the trainer; ambiguous ⇒ FAIL |
| 4 | Effective-zero replay PASS | **FIXED** — `replay_effective_rows_positive` FAILs empty/all-excluded manifests; `--allow-zero-replay` is a recorded WARN (standalone) / error (pf wiring) |

---

## 1. Blocking items — adversarial verification

### Item 1 — wiring (W-UNKNOWN and friends)

Probed through `entry_preflight.preflight` with a pinned context:

- Unresolved entry (no `UPB_REPLAY_MANIFEST`, no stage): previously
  `ok=True`; now `ok=False` with four `[UNKNOWN]` exposure errors
  (replay_manifest_exists, covers, effective_rows, cap). ✔
- WARN-only case (unparseable acquire3, entry flag present): standalone
  verdict PASS with WARN; pf now `ok=False` with the WARN surfaced as an
  error. ✔ (fail-closed direction; see R4)
- `exposure={}` and `exposure="x"`: error per entry, no silent skip. ✔
- Context with only `acquire3`: error (`run_train_hash [FAIL]` — hash now
  required). Key-miss map in ctx: error. Unpinned-opt-out ctx: error
  (WARN mapped to error, as the fix report states). ✔
- No context: `ok` semantics unchanged (additive), but train entries now
  draw the warning *"exposure contract not run: no context supplied…"*. ✔
- Legit paths still work: corrected entry `ok=True`; declared-`de` entry
  `ok=True` + recorded-exclusion warning; stage-default entry with
  `stage_dir` in ctx `ok=True`, without it `ok=False` (UNKNOWNs mapped). ✔
- Unchanged documented limit: `run.sh smoke` entries remain SKIP even with
  a context (`ok=True` on a smoke-shaped SEQ46-01 entry) — same as before,
  documented in the fix report.

### Item 2 — launcher gate (P5–P8 + new shapes)

Original probes, re-run (pinned to the script's own hash unless noted):

- P5 honour-then-hardcode ⇒ `run_train_env_honouring=FAIL` (effective =
  last anchored assignment). P6 comment-only honour ⇒ FAIL. P7 echo-only
  honour ⇒ FAIL. Hard-then-honour ⇒ PASS (correct last-wins). ✔
- P8 no hash supplied ⇒ `run_train_hash=FAIL`, verdict FAIL. Key-miss map
  ⇒ FAIL (received keys listed), **including under
  `allow_unpinned_run_train=True`**. Wrong hash under opt-out ⇒ FAIL.
  Correct bare-hex pin ⇒ PASS. Opt-out with no hash ⇒ WARN/PASS standalone
  (explicit recorded tier). ✔
- Two scripts, each self-pinned: bad one's honouring FAILs the verdict.
  Basename-key pin applied to both: bad script FAILs hash + honouring. ✔
- Repo end-to-end: synthetic entry + real `upbn/acquire3.py` AST default +
  repo `standalone/run_train.sh` pinned at `84dcd9bf…` ⇒ exit 0 PASS
  (assignments list shows line 42 honoured); same invocation unpinned ⇒
  exit 1 FAIL. Reproduces the fix report's smoke claim. ✔

New parser counter-constructions (all pass `run_train_env_honouring` when
the script is pinned *to itself*, all FAIL hash against the correct-file
pin `84dcd9bf…`, and all FAIL unpinned in gate mode): **N1** fake honour
inside `echo "x; REPLAY=${UPB_REPLAY_MANIFEST}"` (semicolon in quotes —
the regex's `(?:^|;)` anchor fires inside the quoted string, so the fix
report's "echo lines never match" is overstated for this shape);
**N2** conditional override `if true; then REPLAY=hard; fi` after an
honour line (assignment after `then` is not anchored); **N3** `declare
REPLAY=hard` after honour; **N4** single-quoted `'${UPB_REPLAY_MANIFEST}'`
(no bash expansion). In the explicit `--allow-unpinned-run-train` tier,
N1+Pinned-hash-WARN ⇒ overall PASS (probed). These are recorded as
residual R1 in §4 — they do **not** reopen the blocking item, because in
gate mode the required pin to the verified correct launcher hash fails
every byte-different script regardless of parser behaviour; they matter
only if an operator pins a bad script's own hash or uses the unpinned
opt-out in a gate.

### Item 3 — abbreviations (P1/P2/P1b/P20)

- `--replay-lang en`, `--replay-lang=en`, `--replay-languag cs`,
  `--replay-l en` over manifest {en,cs} ⇒ all FAIL
  `replay_languages_covers_manifest` (resolved exactly like argparse,
  recorded in `flag_abbreviations_resolved` / source label). ✔
- Covering abbreviation `--replay-lang en,cs` ⇒ PASS (legit). ✔
- Duplicate full-then-abbrev: last (abbrev-restrict) wins ⇒ FAIL. ✔
- Ambiguous `--replay en` ⇒ FAIL `flag_abbreviation_ambiguous` with
  candidates. ✔
- Launcher `--donor-lang fr` ⇒ FAIL `launcher_arg_override` (+ donor
  mismatch). Direct-entry `--donor-lang es` ⇒ resolves, PASS; direct
  env-only donor language (P19) ⇒ FAIL UNKNOWN (flag-only, as fixed). ✔
- Residual (R2): misspelled *unknown* long flag (`--replay-languagess en`)
  PASSes on the default — the trainer's argparse refuses such tokens
  loudly, so no silent wrong training is possible; gate accuracy nit only.

### Item 4 — effective-zero replay (P3/P4)

- Empty replay manifest ⇒ FAIL `replay_effective_rows_positive`
  (`covered_replay_rows == 0`). Manifest {de} with declared exclusion of
  de (and nothing else) ⇒ FAIL (excluded list still recorded). ✔
- `--allow-zero-replay`: standalone ⇒ WARN + PASS (explicit recorded
  opt-out); via pf ctx ⇒ pf error (WARN mapping). ✔ as documented.
- Legit declared exclusion with other covered rows ⇒
  PASS_WITH_EXCLUSIONS. ✔

## 2. Second-wave spot checks (no regressions found)

| Item | Probe result |
|---|---|
| Cap simulation (P13/P14) | cap=1 non-stratified ⇒ FAIL (dropped langs named); cap=2 stratified ⇒ FAIL (`stratified_quota == 0`); abbreviated `--replay-stratifie` and `--max-replay-r 1` resolve and FAIL the same way; cap=3000 and cap=pool legit ⇒ PASS; cap=4 hash-order case PASSed (sim keeps all covered langs for those filenames — exact simulation, no blanket rejection) |
| Scanner `--fail-on-signature` | locally: signature present ⇒ exit 1 with flag / 0 default; clean ⇒ 0/0. On real dgx arms (below): exit 1 with flag, 0 default |
| Scanner SHA_MISMATCH / GARBAGE_ROWS / UNREADABLE_MANIFEST | sha-bad arm ⇒ `SHA_MISMATCH`; garbage-rows arm ⇒ `GARBAGE_ROWS`; zero-count key ⇒ `GARBAGE_ROWS`; chmod-000 manifest ⇒ `UNREADABLE_MANIFEST` row and sweep continues (later sorted arms still scanned) |
| Post-train donor exclusivity (Q3) | mixed es+pt donor manifest ⇒ FAIL `donor_language_match` (exclusivity, not presence) |
| Post-train wellformed/positive (Q1/Q4) | garbage + missing-language rows ⇒ FAIL `replay_manifest_rows_wellformed`; `de:0` key ⇒ FAIL `replay_rows_by_language_positive`; float counts (`2.0`) still PASS legit |
| AST default parsing (P23) | comment-poison ⇒ parses real default `aa`; multi-line call ⇒ parses; string-literal poison ⇒ parses real call. All three correct |
| Legit PASS paths | corrected pre PASS; declared PASS_WITH_EXCLUSIONS (standalone + pf); pinned repo launcher PASS; direct abbrev donor PASS; post-train correct PASS; post declared PASS_WITH_EXCLUSIONS; scanner OK arms unchanged |

## 3. Worker re-check (dgx, read-only, new code via /tmp copy only)

Copied the new module to `dgx:/tmp/exposure_contract_rereview.py`
(sha256 verified `a30a5962…` on the worker) and re-ran the bounded sweep
(`--arm-glob "SEQ*" --max-arms 16`):

- Same 14 arms, same 6 `SEQ46_01_SIGNATURE` arms, same 8 `OK` — **no status
  regressions** from the new SHA_MISMATCH/GARBAGE precedence (all real
  recorded shas matched, counts positive, no missing-lang rows).
- `--fail-on-signature` ⇒ exit 1; default ⇒ exit 0. ✔
- Post-train: `SEQREP-S11` exit 1 FAIL (coverage), `SEQDEREPLAY-S11`
  exit 0 PASS — unchanged. ✔
- The deployed worker copies are still the old `69b413b1…` (deploy is the
  coordinator's step); nothing on the workers was modified beyond `/tmp`
  scratch.

## 4. Residuals (non-blocking; fix or waive explicitly at deploy)

- **R1 — honouring parser exotics (see §1 item 2):** quoted-semicolon echo
  (N1), `then REPLAY=` conditional (N2), `declare REPLAY=` (N3),
  single-quoted honour (N4) fool `run_train_env_honouring` in isolation.
  Mitigated by the now-required hash pin in gate mode; live only under
  `--allow-unpinned-run-train` or pinning a bad script's own hash.
  Recommend a quote/segment-aware assignment parse in a later pass and
  correcting the "echo lines never match" claim. **Authoritative gates
  must not use `--allow-unpinned-run-train`.**
- **R2 — unknown long flags PASS** the contract (`--replay-languagess`);
  the trainer refuses them loudly at launch. Suggest a future
  unknown-flag FAIL check for gate accuracy.
- **R3 — scanner edges:** `OK` when the recorded sha is *absent* (no
  `manifests_sha256` entry — probed `SEQNOSHA → OK`); the fix report's
  "OK requires sha match" holds only when a recorded sha is present.
  `--fail-on-signature` flags only `SEQ46_01_SIGNATURE` — a
  `SHA_MISMATCH`/`GARBAGE_ROWS`-only sweep exits 0 under the flag
  (probed), so CI gates should also grep those statuses or run the
  post-train check.
- **R4 — pf opt-outs are inert:** `allow_zero_replay` /
  `allow_unpinned_run_train` via pf ctx surface as errors (WARN mapping,
  documented in the fix report). Fail-closed and safe, but operators
  needing those tiers must use the standalone gate; say so in the docs.
- **R5 — unchanged documented limits:** `run.sh smoke`/indirect SKIP
  scope; whole-command token scan across `;`; cwd-relative paths;
  lowercase-normalisation mutation still has no pinning uppercase fixture
  in the tests (code behaviour is correct — exact-match like the trainer —
  verified in the original review; no uppercase fixture added in this pass).

## 5. Deploy conditions (coordinator)

1. Deploy `a30a5962…` to both workers' trees (workers still carry
   `69b413b1…`); record per-worker hashes per AGENTS rule 10/11.
2. Gate invocations must pin the launcher: bare hex or map for
   `84dcd9bf…` (verified on both workers), via the standalone tool or pf
   CLI (`--expected-run-train-sha256`). Note the behaviour change: from
   now on, unpinned pre-train invocations FAIL by design (exit 1) —
   measurement-only callers need the explicit opt-out and should be
   labelled non-gating.
3. Scanner in CI: use `--fail-on-signature` **plus** a grep for
   `SHA_MISMATCH|GARBAGE_ROWS|UNREADABLE_MANIFEST`, or the post-train tool.
4. Docs (§17 draft) should carry the R1–R5 limits, the repeat-the-
   `--allow-excluded`-at-post-train requirement, and the
   `run_train.sh`-only trust boundary (unchanged from the original review).

## 6. NOT verified

- No re-run of the original mutation suite (M-A…M-D) against the new code;
  discrimination is instead established by (a) the implementer's
  stash-check (22 new tests fail on the old source — claimed, not re-run
  by me) and (b) my direct probes above flipping every original
  PASS-shapes to FAIL while legit shapes still PASS.
- dgx2 not re-scanned with the new code (dgx bounded sweep only, §3);
  full retrospective sweep remains the coordinator's audit.
- `acquire3.py` not imported/executed (abbreviation + AST behaviour
  verified against its source and replica argparse, as before).
- No code edits by me; no commit. Probes ran on the Mac and read-only on
  dgx (`/tmp` scratch only).
