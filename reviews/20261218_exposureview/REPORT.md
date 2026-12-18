# Independent adversarial review — effective-exposure contract (2026-12-18)

Reviewer: independent subagent (did not write the tool). Scope:
`experiments/r9/exposure_contract.py` (1194 lines, sha256 `69b413b1…eddf6ed8a`,
committed `6b89c748`), `tests/test_exposure_contract.py` (30 tests),
the additive wiring in `experiments/nc1/entry_preflight.py` (`_load_exposure_contract`,
`_exposure_preflight`, `preflight(…, exposure=None)`, CLI flags), and
`tests/test_nc1_entry_preflight.py` (2 wiring tests). Read
`reviews/20261218_exposure/REPORT.md` first, then the code line by line.

## Verdict: **FIX-FIRST**

The core reconciliation is sound and the two historical shapes are genuinely
caught in their canonical forms (verified live on dgx, §4). But four
fail-open paths survive in the *documented gate modes*, each demonstrated
below with a concrete probe (current code returns PASS/exit 0 where the
trainer/launcher semantics would silently drop a language or run the wrong
pool). Items 1–4 in §6 are blocking for authoritative gate use; the rest is a
second wave. The tool may stay deployed measurement-only (as now).

| # | Finding | Probe | Severity |
|---|---|---|---|
| 1 | `entry_preflight` wiring drops UNKNOWN verdicts (and all WARNs): an entry the standalone tool FAILs on unresolved inputs gets `ok=True` from `preflight(…, exposure=ctx)` | W-UNKNOWN (§1.3) | **Critical — wiring contradicts documented fail-closed semantics** |
| 2 | Launcher gate is WARN-as-PASS: no expected hash ⇒ PASS; expected-hash map whose key spelling misses ⇒ PASS; `run_train_env_honouring` passes on *any mention* of `UPB_REPLAY_MANIFEST` (comment/echo/overridden later) | P5–P8 (§1.2) | **Major — SEQ46-02 can pass exit 0 in gate mode** |
| 3 | Flag resolution is exact-match only; the trainer (argparse) accepts unambiguous abbreviations. `--replay-lang en` restricts sampling while the contract resolves the covering default | P1/P2/P1b (§1.1) | **Major — SEQ46-01 cousin** |
| 4 | Empty replay manifest, or a manifest whose every language is declared-excluded, PASSes pre-train with zero effective replay rows | P3/P4 (§1.1) | **Major — degenerate pool passes the pre gate** |
| 5 | Pre-train ignores `--max-replay-rows` (incl. stratified quota 0); post-train donor check ignores mixed donor manifests and `<missing>`-language rows; scanner `OK` ignores sha mismatch and zero-count keys | P13/P14, Q3/Q4, S1–S3 (§1.4, §2) | Major, second wave (post-train catches the cap case) |

What is **correct** (verified, not assumed): case/whitespace sensitivity
exactly mirrors the trainer's `str(r.get("language")) in languages` filter
(`upbn/train.py:111-112`, `upbn/acquire3.py:512-513`); `lang`-field variants
and missing-language rows FAIL pre-train; duplicate flags last-wins matches
argparse; partial declarations FAIL; `--allow-excluded` has no wildcard;
standalone `_overall` UNKNOWN⇒FAIL is real (mutation M-D killed by the suite);
the parsed-not-hardcoded default is genuinely proven by the fake-acquire3
test (mutation M-B killed); deployed files on both workers match the repo
hashes today (§4).

---

## 1. Fail-closed completeness (task item 1)

### 1.0 Every path that returns PASS / PASS_WITH_EXCLUSIONS

Standalone verdict (`_overall`, lines 377–384): FAIL if any check FAILs, or
any non-advisory check is UNKNOWN; else PASS_WITH_EXCLUSIONS iff
`excluded_effective` non-empty; else PASS. **WARN never blocks.** Complete
enumeration of PASS-reachable WARN/advisory paths:

- Pre: `trainer_default_resolved=WARN` (entry flag present, default
  unparseable — safe, flag is what the trainer sees);
  `run_train_hash=WARN` (no expected hash, or map key miss — **unsafe**, §1.2);
  coverage PASS with declared missing langs ⇒ PASS_WITH_EXCLUSIONS.
- Post: `sampled_languages_match=WARN` when capped (but `replay_manifest_coverage`
  still FAILs the same missing langs — probe Q2 — so this WARN cannot rescue
  a verdict; internally inconsistent documentation, fail-closed in effect);
  `*_sha_recorded=WARN` when the file is unreadable here (for replay this is
  always paired with `sampled_languages_match=UNKNOWN` ⇒ FAIL overall; for
  donor it is paired with `donor_language_match=UNKNOWN` ⇒ FAIL **unless**
  `donor_language` is absent from config, in which case no donor-language
  check is appended at all and the run PASSes — probed, requires a
  donor_language-less config the trainer never writes; minor);
  `--allow-zero-donor/--allow-zero-replay` ⇒ WARN (caller opt-in, recorded);
  `during_telemetry_languages=UNKNOWN` advisory on every non-stratified run
  (by design; FAIL in advisory *does* fail the verdict).
- Entries mode: SKIP entries never fail a mixed file (see §1.5);
  SKIP-only or empty ⇒ overall FAIL (good).

### 1.1 SEQ46-01 shape — silent unsampled language

Canonical shape works (tests + probes): manifest ⊄ resolved ⇒ FAIL naming
the language; declared ⇒ PASS_WITH_EXCLUSIONS; partial ⇒ FAIL.

Bypasses that PASS today (all probed against the shipped module):

- **Abbreviated flag (P1/P2/P1b).** Entry `--replay-lang en` (or
  `--replay-languag cs`, or `--replay-lang=en`) with manifest {en,cs} ⇒
  **PASS** (contract resolves the parsed default, which covers cs). Python
  argparse accepts any unambiguous abbreviation — verified with a replica
  parser over acquire3's option set (`--replay-lang` → `--replay-languages`;
  ambiguous prefixes error loudly) — and `standalone/guards.sh:102-104`
  explicitly documents that the trainer accepts abbreviations. Guards refuse
  abbreviations of *launcher-set* options and of `--steps/--save-every/--resume`,
  but not of `--replay-languages`, because the launcher does not set it. So
  the trainer really samples only `en`; cs is silently unsampled. The same
  blindness mis-detects launcher-set overrides (`--donor-lang fr` ⇒ PASS;
  here the runtime guard refuses loudly, so the consequence is a false gate
  PASS for a run that dies at launch — lesser harm, same root cause).
- **File-wide token scan ignores shell segment boundaries.** `_arg_last`
  scans every token of the command string. `… run.sh train … ; echo
  --replay-languages en,cs,de` ⇒ PASS with `resolved=['en','cs','de']`,
  source "entry --replay-languages", although the trainer (before the `;`)
  used the default excluding de. Same for a second `;`-joined train command
  carrying the flag/env for the first. Production entries are single-command
  (`… 2>&1; true`), so this is a robustness class, not a likely accident —
  but it is the same "scan text, not semantics" weakness as §1.2.
- **Empty / fully-excluded manifest (P3/P4).** Empty replay manifest ⇒
  `replay_manifest_exists=PASS` ("0 rows"), coverage trivially PASS ⇒
  verdict PASS. Manifest {de} only + declared exclusion of de ⇒
  PASS_WITH_EXCLUSIONS with zero effective rows. Pre-train has no
  covered-rows>0 check (post-train has `replay_rows_positive` on the
  aggregate). Post-train catches both (replay_rows=0 FAIL) unless
  `--allow-zero-replay` is passed — so the harm is a wasted run, not a
  silently accepted one. Still, the pre gate's whole purpose is to catch
  this before GPU spend.
- **Caps ignored pre-train (P13/P14).** `--max-replay-rows 1` over
  {en,cs,de} ⇒ PASS; `--max-replay-rows 2 --replay-stratified` over 3
  languages ⇒ PASS although the trainer's quota is `2//3 = 0` and the pool
  is empty (`acquire3.py:514-524`). Post-train FAILs these via coverage
  (probe Q2), so again wasted-run rather than silent-accept.
- **Relative manifest paths resolve against the checker's cwd (P21).**
  `UPB_REPLAY_MANIFEST=relative/replay.jsonl` PASSes when the file exists
  relative to wherever the checker runs; the worker's cwd is a different
  context. Production entries use absolute/$HOME paths; note as a limit.

Verified safe in this area: uppercase `DE` vs flag `de` ⇒ FAIL; `" de"` ⇒
FAIL; row with `lang` instead of `language` ⇒ FAIL (`<missing>`); empty
`--replay-languages ""` ⇒ FAIL (divergence: the trainer's `filtered()`
treats an empty set as "keep all", so this is a safe-direction false FAIL —
worth one line in the docs); flag with no value ⇒ falls back to default
(trainer would error loudly); duplicate flags last-wins; `--flag=value`
handled; `$HOME`/`~/`/`/home/<user>` remapping as documented.

### 1.2 SEQ46-02 shape — launcher ignores env

Canonical shape works: hard-coded `REPLAY=…r9pool7s…` with no honour line
⇒ FAIL; honour form ⇒ PASS; hash match/mismatch ⇒ PASS/FAIL (exact-spelling
keys). Non-`r9pool7s` hard-codes also FAIL via the else branch (probe P7b) —
good. But:

- **Mention, not effective assignment (P5/P6/P7).** `_HONOUR_RE` matches
  *any line* containing `REPLAY=…${UPB_REPLAY_MANIFEST…`. All PASS:
  honour line followed by a hard-coded re-assignment; honour only inside a
  comment above a hard-coded assignment; honour only inside an `echo`.
  Bash semantics are last-assignment-wins; the check is first-mention-wins.
- **Unpinned hash is WARN-as-PASS (P8).** No expected hash ⇒
  `run_train_hash=WARN`, verdict PASS, exit 0. Worse, a supplied map whose
  key spelling matches neither the script path as passed, its basename, nor
  `*` returns `None` from `_expected_sha_for` ⇒ same WARN/PASS, silently
  downgrading an operator who believes they pinned per-worker hashes.
  A CI gate consuming only the exit code sees green in all these cases.
  (The bare-hex `*` form works — P8b PASS with `run_train_hash=PASS`.)
- Combination matters: with the documented canonical invocation (bare hex
  `84dcd9bf…`), P5–P7 all FAIL on hash. The hole is live precisely in the
  modes REPORT §6 admits are current ("no expected-hash map is deployed
  anywhere yet"). Both workers' deployed `run_train.sh` *do* hash to
  `84dcd9bf…` today (§4), so pinning is deployable now.
- Scope note: only `run_train.sh` is inspected. The deployed
  `experiments/nc1/run.sh` (which forwards `"$@"`) and `standalone/env.sh`/
  `guards.sh` (sourced by `run_train.sh`) are inside the trust boundary but
  outside the hash. A deployed `run.sh` that stripped `--replay-languages`
  would pass. Symmetric-deployment hash checks (AGENTS rule 10) are the
  coordinator's separate duty; the report/draft docs should state this
  boundary explicitly rather than implying "the deployed launcher" is fully
  checked.

### 1.3 Donor, defaults, sha, missing/empty inputs

- Donor pre-train is genuinely fail-closed: mixed manifest FAILs, case
  mismatch FAILs, zero donor-language rows FAILs, missing file FAILs,
  unresolved language UNKNOWN⇒FAIL. Two nits: for *direct* acquire3 entries
  the contract accepts `UPB_DONOR_LANGUAGE` env as the donor language
  although the direct trainer takes it only from the required
  `--donor-language` flag (P19 PASSes a direct entry the trainer would
  refuse at argparse — loud failure, false gate PASS); donor *dev* manifest
  and receipt quartet are not modelled (runtime guards refuse loudly —
  acceptable, document it).
- Trainer-default parser: fake-default tests genuinely prove parse-not-
  hardcode for the single-line form. Fragilities (probed): a comment
  containing `--replay-languages", default="aa,bb"` *before* the real
  `add_argument` wins the regex search (P23 — comment-poison parse returns
  the comment's value); a multi-line `add_argument(…,\n default="aa,bb")`
  does not parse at all (P23b raises ⇒ FAIL without entry flag — safe
  direction, WARN with flag). Current `upbn/acquire3.py:89` is single-line
  and the only occurrence, so today is safe; anchor the regexes to
  `add_argument` or parse the AST in the second wave.
- Sha handling: recorded-vs-actual mismatch FAILs post-train when the
  recorded key matches by exact path *or* unique basename; multiple
  same-basename entries ⇒ recorded sha `None` ⇒ FAIL (safe). Pre-train
  records manifest shas but compares against nothing (entries carry no
  expected replay sha — inherent; post-train is the backstop).
- Missing files: replay/donor ⇒ FAIL; unreadable acquire3 ⇒ FAIL/WARN as
  above; unreadable manifest (permissions) propagates to exit 2 in
  standalone / error in wiring (fail-closed). Empty entries file and
  SKIP-only ⇒ FAIL. `--allow-excluded` abuse: no wildcard; declaring a
  language absent from the manifest is silently unused (PASS, stale
  declaration not flagged — cosmetic). Post-train declarations come *only*
  from the post CLI `--allow-excluded`, never from the entry fields that
  authorised the pre PASS — repeating the declaration is mandatory and
  currently undocumented in the draft §17 text.

### 1.4 Post-train asymmetries (the backstop has holes the pre gate doesn't)

- **Mixed donor manifest PASSes post-train (Q3):** `donor_language_match`
  checks only `rows[donor_language] > 0`, never exclusivity, and
  `donor_rows` is never reconciled with the manifest's donor-language
  count. Pre-train FAILs this shape; post-train (the check that runs when
  pre-train was skipped) does not.
- **`<missing>`-language/garbage rows PASS post-train (Q4):**
  `manifest_langs` strips `<missing>` and `n_missing_language` is never
  consulted post-train, although sha matches (the garbage *is* in the
  recorded file). Scanner likewise reports OK (S-GARBAGE).
- **Zero-count keys PASS everywhere (Q1/S-ZEROKEY):** coverage is
  key-presence only; `{"de": 0, …}` with matching sum PASSes post-train and
  scans OK. The real trainer derives keys from languages present in the
  pool, so a 0-count key cannot arise from an honest run — robustness nit,
  cheap to fix (`v > 0` per key).
- Capped-missing ⇒ sampled WARN but coverage FAIL (Q2): overall FAIL,
  correct direction, confusing documentation.
- Stratified telemetry: key presence counts even with 0 passes
  (A3 PASS vs A4 FAIL when `replay:de` absent); the `passes` dict is
  computed (line 745) and never used. Advisory only — minor.
- `parent_sha_recorded` is presence/format only (hex64), never recomputed
  against the parent file — as documented ("recorded presence"), fine.

### 1.5 Entry-kind scope (SKIP is silent in mixed files)

`is_train_entry` is substring matching on the command: `run.sh train`,
`run_train.sh`, or `acquire3.py`. Consequences (probed):

- `run.sh smoke` entries (which *do* train 6 steps via `run_train.sh` with
  appended caps) are SKIP: a smoke entry alone ⇒ standalone overall FAIL
  (good), but smoke + one good train entry ⇒ PASS, and in `entry_preflight`
  wiring smoke entries draw no exposure error at all. Smoke weights are
  discarded, so impact is limited to missed early warning.
- Any indirect training invocation (custom wrapper script, `python -m …
  acquire3`, variable-indirected launcher) is SKIP/'other': mixed files
  PASS with the indirect trainer unchecked. The standalone tool cannot
  prove a negative here; the draft docs must state that the gate covers
  only the three recognised command shapes.

## 2. Post-train scanner on real arms (task item 2)

Re-ran read-only on **dgx** with the exact report invocation
(`cpu.sh /tmp/exposure_contract.py --scan-root ~/upb-runtime/exp/nc1
--arm-glob "SEQ*" --max-arms 16`, out to `/tmp/exposure_scan_review.csv`):

- Deployed tool hash on dgx (`/tmp/…` and `~/upb/…`): `69b413b1…` — matches
  the local file. `run_train.sh` hash: `84dcd9bf…` — matches repo.
- **14 arms** now (report said 12; `SEQSTEP3TRIM-S11` and `SEQTRIM-S11`
  landed since — consistent with `git log`). All 6 reported
  `SEQ46_01_SIGNATURE` arms reproduce exactly (SEQANCH, SEQDIST, SEQDIST2,
  SEQDISTNULL, SEQREP-S11, SEQREP-S23R; missing=`de`); the OK arms are OK;
  recorded sha == actual sha on all 14 rows.
- Post spot checks reproduce exactly: `SEQREP-S11` exit 1 FAIL on
  `replay_manifest_coverage` only; `SEQDEREPLAY-S11` exit 0 PASS; both
  `during_telemetry_languages=UNKNOWN` advisory (non-stratified). ✔
- Supplementary (beyond assignment): same bounded scan on **dgx2** via the
  deployed `~/upb` copy — 9 SEQ* arms with configs, 2 signatures
  (`SEQDIST-S23C`, `SEQZ2-S11`); dgx2's deployed `run_train.sh` also hashes
  to `84dcd9bf…` and its tool copy to `69b413b1…`. The full retrospective
  sweep remains the coordinator's separate audit, as REPORT §6 states.

**Exit-code semantics — not CI-safe as-is.** `main()` returns 0 for every
completed scan, including the 6-signature dgx sweep just re-run (confirmed
live: `SCANNER_EXIT:0`). That is a defensible *report* choice, but any cron/
CI step that treats exit 0 as "gate passed" will silently bless SEQ46-01
arms. Recommendation (blocking *for gate use*, not for report use): add an
opt-in `--fail-on-signature` (or `--fail-on STATUS`) returning 1 when any
row has a listed status, keep default exit 0, and — until then — document
the grep-the-CSV gate (`grep -q SEQ46_01_SIGNATURE`) wherever the scanner
is wired. Also fix scanner status blindness found by probe: sha mismatch
(recorded ≠ actual) still yields `OK` (S-SHABAD), as do garbage rows and
zero-count keys; `OK` should require sha-match-when-both-present and
positive counts, or a distinct `SHA_MISMATCH` status should outrank `OK`.
Minor robustness: one unreadable manifest (permissions) aborts the whole
sweep with exit 2 and no CSV, discarding completed rows.

## 3. Preflight wiring (task item 3)

- **No-context behaviour is unchanged — verified.** `preflight([SEQ46-01
  entry])` without `exposure` returns `ok=True` with no exposure error
  (probe; the pinned test at `test_nc1_entry_preflight.py:207-209` asserts
  exactly the absence of `exposure_contract` errors, and the 15 pre-existing
  tests pass). It is also **silently unprotected**: nothing in the output
  marks that exposure was not checked. A green no-context preflight means
  *nothing* about SEQ46-01/02. Recommend a warning ("exposure contract not
  run: no context supplied") when a batch contains train entries — cheap,
  preserves `ok` semantics.
- **With-context behaviour is broken for UNKNOWN/WARN (finding 1).**
  `_exposure_preflight` maps only `status == "FAIL"` checks to errors.
  Probed: entry with no `UPB_REPLAY_MANIFEST` and no stage ⇒ standalone
  verdict FAIL (three UNKNOWNs) but `preflight(…, exposure=ctx)` ⇒
  **`ok=True`, no errors, no warnings**. The unpinned-hash WARN is likewise
  dropped invisibly. This directly contradicts REPORT §2's "loader failure
  ⇒ error (fail-closed, since the caller asked for the context)" — loader
  failures are errors, but the much more common *resolution* failures are
  not. It also compounds with the pf CLI having no `--stage` flag: via the
  pf CLI, launcher-default entries (no env manifest) are *always* UNKNOWN,
  hence always silently passed. Fix: map UNKNOWN ⇒ error (or verdict FAIL
  ⇒ error summarising the checks) and WARN ⇒ warning; add a wiring test
  with an unresolved entry asserting `ok=False`.
- Other wiring nits: repeated `--run-train-script` on the pf CLI keeps only
  the last (standalone appends); `--allow-excluded`/`--stage`/
  `--replay-default` exist only in the standalone CLI; loader-error path is
  correctly fail-closed.

**Exact opt-in commands** (gate use; run where manifest paths resolve —
i.e. on a worker — and inspect the JSON, not only the exit code):

```
# standalone gate (preferred; --stage needed iff an entry omits UPB_*_MANIFEST)
python3 experiments/r9/exposure_contract.py --entry ENTRIES.json \
  --acquire3 upbn/acquire3.py --run-train-script standalone/run_train.sh \
  --expected-run-train-sha256 84dcd9bf841ba23797406e0086bbbc7be0627101a4ef4793b5d3b1146abab5b6 \
  [--stage "$UPB_STAGE"] [--allow-excluded de]
# exit 0 = PASS / PASS_WITH_EXCLUSIONS · 1 = FAIL · 2 = unreadable input

# entry_preflight opt-in (any one of the three flags enables the context;
# no --stage flag exists here, so env-less launcher entries need the standalone)
python3 experiments/nc1/entry_preflight.py ENTRIES.json --home ~ \
  --acquire3 upbn/acquire3.py --run-train-script standalone/run_train.sh \
  --expected-run-train-sha256 84dcd9bf841ba23797406e0086bbbc7be0627101a4ef4793b5d3b1146abab5b6

# post-train (repeat every exclusion the entry declared)
python3 experiments/r9/exposure_contract.py --run-dir ARM [--allow-excluded de]
```

## 4. Worker evidence summary

See §2. Additionally re-verified locally: `python3 -m pytest -q
tests/test_exposure_contract.py tests/test_nc1_entry_preflight.py` ⇒
**47 passed** (30 + 17) on the Mac, matching REPORT §3. Trainer semantics
cited from `upbn/acquire3.py:89,512-524,695-713`, `upbn/train.py:111-112`,
`standalone/run_train.sh:42-58,13-15`, `standalone/guards.sh:102-117`,
`experiments/nc1/run.sh:47-52`. Abbreviation acceptance verified with a
replica argparse parser (importing acquire3 itself was NOT run — heavy
deps; the guards comment independently states the behaviour).

## 5. Test adequacy (task item 4)

Mutation experiments run against copies of the suite in /tmp scratch:

| Mutation | Result |
|---|---|
| Swap coverage direction (`resolved − manifest`) | **Killed** — 6 failed |
| Hard-code the parsed default (`en,it,hi,xh,yo,sw,cs`) | **Killed** — 1 failed (`test_trainer_default_is_parsed_not_hardcoded`) |
| Drop UNKNOWN⇒FAIL in `_overall` | **Killed** — 1 failed |
| Lowercase-normalise manifest languages + flag lists | **SURVIVES — 30 passed** |

Surviving mutation / behaviour classes (each is current behaviour, shown by
the probes in §1 — i.e. a mutant implementing them passes the suite):
lowercase-normalisation (no uppercase/whitespace fixture pins the trainer's
exact-match semantics); abbreviation-blind flag parsing; honour-mention
anywhere in `run_train.sh`; hash WARN on missing key / no expected hash;
empty-manifest PASS; cap-blind pre-train; post-train donor-exclusivity
removal; post-train `<missing>` stripping; scanner sha-blind `OK` and
zero-count keys; preflight UNKNOWN/WARN dropping (the wiring tests cover
only FAIL-mapping and PASS/declared paths, and the no-context test asserts
only the absence of exposure errors — not `ok` or identical output);
comment-poisoned default parsing; cwd-relative manifest resolution;
whole-command token scan across `;`. The paired defective/corrected fixture
style is good; it just doesn't yet extend to these shapes. Minimum
additions: uppercase/whitespace manifest language, `--replay-lang`
abbreviation, honour-then-override + comment-only honour launchers,
hash-map key-miss, empty replay manifest, capped stratified pre-train,
mixed donor post-train, garbage-row post-train, scanner sha-mismatch
status, and a preflight UNKNOWN entry.

## 6. Minimal blocking fixes (before authoritative gate use)

1. **Wiring:** in `_exposure_preflight`, map UNKNOWN ⇒ error and WARN ⇒
   warning (or any non-PASS verdict ⇒ error). Add the unresolved-entry
   wiring test. (≈5 lines + test)
2. **Launcher pinning:** make `run_train_hash` FAIL (not WARN) when no
   expected hash matches a checked script — including the supplied-map-
   key-miss case — or add an explicit recorded opt-out
   (`--allow-unpinned-run-train`); and base `run_train_env_honouring` on
   the *effective* (last, non-comment, anchored) `REPLAY=` assignment.
   Deploy the expected map `{run_train.sh: 84dcd9bf…}` (verified correct
   on both workers today). Add P5–P8 fixtures.
3. **Abbreviations:** FAIL on any token that is a proper prefix
   abbreviation of `--replay-languages` (incl. `=` form); apply the same
   prefix rule to launcher-set-flag detection. Add P1/P20 fixtures.
4. **Effective-zero replay:** pre-train FAILs when covered replay rows
   (resolved ∩ manifest, minus declared) sum to 0. Add P3/P4 fixtures.

Second wave (fix or explicitly waive in docs): exact cap simulation
pre-train (trainer order is deterministic: `sha256(filename)` sort,
`acquire3.py:509,514-524`); post-train donor exclusivity +
`<missing>`-row FAIL + per-key positivity; scanner `SHA_MISMATCH` status,
zero-count keys, `--fail-on-signature` exit mode, per-arm error isolation;
AST-anchored default parsing; shell-segment-aware token scan; reject
relative manifest paths; direct-entry donor-language from flag only;
preflight "exposure not run" warning; pf CLI `--stage/--allow-excluded`
and repeatable `--run-train-script`; document smoke/indirect SKIP scope,
post-train declaration repetition, empty-`--replay-languages` divergence,
and the `run.sh`/`env.sh` trust boundary.

## 7. NOT verified

- No GPU, queue, or trainer execution; no modification outside
  `reviews/20261218_exposureview/` and worker `/tmp` scratch (read-only
  scans + `/tmp/*.json` probe outputs on dgx/dgx2).
- dgx2 scanner was the bounded 16-arm SEQ* sweep (9 arms found), not the
  coordinator's full retrospective audit.
- `acquire3.py` itself was not imported/executed on the Mac (argparse
  abbreviation verified via replica + `guards.sh` statement).
- Probes P21 (relative paths) and the `;`-segment cases use synthetic
  entries; production entry generators emit absolute paths and single
  commands, so those classes are robustness findings, not observed
  production shapes.
- Nothing was committed; the reviewed revision is `6b89c748` as deployed
  (hash `69b413b1…` on both workers).
