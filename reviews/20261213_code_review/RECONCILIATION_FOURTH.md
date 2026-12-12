# Fourth independent review (transfer helper rewritten, launcher guard corrections): dispositions

Prompt `PROMPT_FOURTH.md`, answer `NEON_FOURTH.md`. Verdicts: `guards.sh` GO, `run_train.sh` GO, `fetch.sh` GO WITH
CHANGES, its tests NO-GO as they were (the errexit cases called the function on the left of `||`, where bash
switches errexit off: reverting the pipe guard passed all 17).
| # | finding | severity | disposition |
|---|---|---|---|
| F1 | two concurrent calls for one directory nest a copy inside the published one | High | PATCHED: the move is a rename(2), which fails on a non-empty destination; the losing copy is kept as `.fetch_duplicate_*`; test with four concurrent calls |
| F2 | unset `X` / `UPB_PEER_SSH` / missing arguments end a `set -u` caller | Medium | PATCHED, test |
| F3 | `grep -c` inside a message could end an errexit caller before the quarantine | Medium | PATCHED (counts taken with `|| true` before use); the errexit tests now call the function as a plain statement |
| F4 | links and special files neither compared nor refused; `results.json` as a link | Medium | PATCHED: refused; tests |
| F5 | escaped checksum lines and non-UTF-8 names dropped on one side only | Medium | PATCHED: byte-wise `grep -a`, C locale, and a file name with a backslash or a newline is refused on every platform; test |
| F6 | a dangling link in place of the destination; manifest failure swallowed | Low | PATCHED: the link is set aside; the manifest is written before the move and a failure after it is reported (exit 2) |
| T1 | errexit tests could not fail | High | PATCHED (plain statement with an exit trap); two more failure modes (list cut short, ssh failing after a whole archive) |
| G1 | sourceless `.pyc` and linked directories under `upbn/` | Low | OPEN (ledger D13-03) |
| T2 | `--steps=1000` passed with the equals form removed; the budget assertion is skipped without GNU `df` | Medium | PARTLY: the equals form is now tested against a preceding `--steps 6`; the `df` stub is NOT added (the assertion runs on the workers: 70 tests passed on both) |
Fail-before: the new transfer tests against the helper of commit 9aec756: 7 failed, 22 passed (links, a link as
`results.json`, an escaped name, concurrent calls, unset settings, a dangling destination link). With the
corrected helper: 29 passed, on the development machine and on both workers (isolated copies).
NOT VERIFIED: neither file is deployed in the workers' live checkouts; the corrected helper has not transferred a
real generation.
