# Third independent review (focused, after the second corrections): dispositions

Prompt `PROMPT_THIRD.md`, answer `NEON_THIRD.md` (the first call died with the development machine on 12 December
at about 18:39 UTC with an empty answer; re-run from the stored prompt at 21:13 UTC on unchanged code).
Reviewer's verdict: launcher guards **GO WITH CHANGES** (the critical step-count bypass and the finished-run
overwrite are closed; no high or critical bypass left in `guards.sh` / `run_train.sh`); `experiments/nc1/fetch.sh`
**NO-GO** until two new defects are fixed. Nothing below is fixed yet: the workers' chains of this night run from
the deployed trees, which are not changed while they run. Status of every item: OPEN, not reproduced unless said.

| # | item | severity (reviewer) | disposition | impact on runs so far and on the running chains |
|---|---|---|---|---|
| 1 | `fetch.sh`: byte total printed by `awk` in six significant digits (`mawk` above 2^31 bytes, POSIX `awk` above 10^6) — a truncated transfer can compare equal; `find` failures ignored | High | TO FIX (exact integer sum, exit status checked), with a test | CHECKED on worker 1: `awk` is `gawk`, a sum of 4.5 × 10^9 prints exactly; the fetched directories are 10-27 MB. Transfers made so far and tonight's are NOT affected on these machines; the defect is real on another `awk` |
| 2 | `fetch.sh`: under `set -e` the unguarded `ssh \| tar` and the remote count abort the caller before the quarantine | High | TO FIX | the two callers (`collect.sh`, `preserve_score.sh`) run with `set -uo pipefail`, without `-e`: not triggered today; the comment in the file claims safety under `set -e` that the code does not give |
| 3 | `fetch.sh`: no keep-alive, a stalled peer hangs the transfer | Medium | TO FIX | a hang would stop a readout chain, not corrupt it |
| 4 | `guards.sh`: the receipt's language check is nested under the dev-manifest check; `run_train.sh` runs the donor guard after gate, disk and budget and does not require the receipt variable early | Medium | TO FIX | every French arm passed manifest, dev manifest, language and receipt together: the skipped path was not taken (to be shown from the arms' receipt records) |
| 5 | `verdicts.py`: plan thresholds accept infinities, booleans, out-of-range margins | Medium | TO FIX | `plan_nc1.json` holds finite in-range numbers: verdicts unchanged (to be shown by the test) |
| 6 | `stit.select`: absolute rounding of gains to nine decimals collapses very small gains and can still split exact ties | Medium | TO FIX in STIT (relative precision or raw comparison), new selector version; old selections keep their version | selections made so far: to be re-run under the fix and compared (the French subsets were already shown stable across the earlier selector fix: 223 of 235 rows) |
| 7 | `stit.identity`: the finite-threshold fix is right, its test does not exercise the loop | Medium (test) | TO FIX (test) | none on results |
| 8 | surviving mutations: removing the donor guard, the budget guard or `--steps=` parsing from the launcher; three forbidden options; `.so` / `.pyd`; receipt file not read by a test; identity and selector mutations listed in the answer | Medium | TO FIX (tests) | none on results; the guards' guarantees stay PROVISIONAL until these tests exist |
| 9 | same-second collisions of dated guard records; receipt text without dev manifest hash and language; sourceless `.pyc` and symlinked directories under `upbn/` not compared with the pinned list | Low | TO FIX | none known |
Closed by reading (reviewer): step count, finished-run check, name validation and same-filesystem temporary
directory in `fetch.sh`, table-count validation and disjoint verdict boundaries, the selector's progress guard
(with a termination proof), retention profile, `stit.identity` deleted / mode / truth-value handling.
Not verifiable from the pasted files (reviewer): `upb_need_free` in `env.sh` — to be included in the next prompt.
