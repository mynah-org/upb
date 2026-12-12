# Dataset reproducibility receipt (STIT `stit.receipt`, UPB `experiments/s1/build_dose.py`): review and dispositions

Prompt `PROMPT.md`, answer `NEON.md` (high effort). The first version recorded what the owner asked for but could
not yet carry a rebuild across machines, and its checks were too permissive.
| finding | severity | disposition |
|---|---|---|
| `REPORT.json` and the receipt held the absolute source path: a rebuild from another place differed, and a host path leaked | High | PATCHED: `--sources-root`; the source is named relative to it; the command line in the receipt has no machine path; test with another working directory |
| missing audio recorded as a count only | High | PATCHED: digest of the missing ids and of the present rows in `exclusions`; test with two different missing files |
| `check` ignored a root for absolute sources and accepted outputs outside the receipt's directory | High | PATCHED (STIT): outputs must be relative and inside; a relative source needs a root, an absolute one refuses a root |
| `same_build` compared outputs by file name and sources as a sorted set | High | PATCHED: by relative path; sources in order |
| `validate` accepted empty or malformed parts | High | PATCHED, with fourteen refusal cases |
| a FAILED build checked as MATCH | High | PATCHED: `status` is part of `check` and `same_build` |
| source read twice, files left open | Medium | PATCHED: read once, hashed as parsed |
| the raw-line path filter | Medium | PATCHED: removed |
| the order of the source file and duplicate ids changed the build | Medium | PATCHED: rows sorted by (id, path), duplicates refused; test with a reversed source (same subsets) |
| `sum` of durations differs between Python versions | Medium | PATCHED: `math.fsum`; the Python version is now compared by `same_build` |
| digest of the excluded texts over a list with repeats; ordering and seed rules inexact; development readers not recorded | Medium | PATCHED |
| hours that build nothing reported COMPLETE | Medium | PATCHED: refused |
| `implementation()` on a zip import or a split package | Medium | PATCHED: refused |
| the rebuild test ran both builds in one environment | Medium | PATCHED: another hash seed and another directory; NOT covered: another machine, another Python minor version |
| selector version 5: equal gains can still be split at a rounding boundary; one of its tests cannot fail | Medium | OPEN. Version 5 is NOT the pin (the pin stays version 4, `66eb14b`); the reviewer's tie band at pop time is the next selector change, with its own review |
STATED LIMITS: the manifests carry the audio paths of the source rows, so a rebuild is byte-identical only where the
corpus is at the same path; non-Python package data would not enter the implementation digest (the package has
none today); a file changed between its hashing and its use by a later trainer is the trainer's check, not the
receipt's.
Status: PATCHED, second review of these corrections owed before the builder makes the next real subset. Nothing is
deployed on the workers; the STIT side is on a local branch (`feature/dataset-receipt`), not pushed.
Schema of the builder's report raised to `upb-dose-build/2` (the source is named relative to a root).
The French subsets of 12 December are not touched and not rebuilt (`docs/DATA_OUTCOMES.md`).
