# Neon High review — repaired ZS1 generation block

Date: 2026-12-14. Reviewer: local `agy`, `--effort high`.

Verdict: **READY**, subject to the live admission checks listed in the
specification.

Neon independently confirmed that `c89b99e` → `16ceef2` is an execution
contract repair: the pinned evaluator checks exact source hashes, and the
behavioral files used by the forward path are unchanged apart from
`atomic_fixed`-only helpers not called by this evaluator. It also confirmed
that `gen_zs1r` preserves the failed `gen_zs1` directories, that the effective
seeds are `[11, 29]`, that `1.5 <= duration <= 14.0` is inherited from the
existing `gen-lang` path, that `0.40 × 3 = 1.20` GPU-hours is a conservative
estimate, and that worker 1 (`dgx`) is the correct target for these paths.

The review requires, and the specification now states, all of the following
before scoring: commit the preregistration; verify panel size, duration
filter and prompt admissibility on CPU; admit only with fresh `gen_zs1r`
directories; run `audit_entries.py` with explicit prefix `SA-zs1r-`; require
all three entries to be `VERIFIED`; and compare sentence-by-seed rosters and
`chosen`/`admissible`/`skipped` counts across parents. A queue success or
partial generation is not a scientific result.

Remaining work is operational only: live queue/keeper/budget/disk checks,
checkpoint hash and source-hash validation, panel/prompt precheck, then the
gated admission. Neon did not run SSH or launch any generation.

