Independent read-only review — checking A1 parity, A2 anchoring, and the sec.68 decision against the spec.

Siblings (`a3_decide`, runner, frozen A3 readout) aren't in this workspace — verifying what can be checked locally and flagging the rest.

**Verdict: PASS WITH FINDINGS**

Core visible logic matches SEC68: A1 remains the default suffix path, A2 anchors at the differing segment, the four build/readout cells are correct, and every decision sign/branch in `decide_a2` reads as preregistered. Findings below are latent integrity risks, weak test pinning, and documentation/clone issues — no demonstrable sign, floor, or position error in the visible code. Unconditional PASS is not possible because sibling contracts/clone originals are absent from this workspace (see “Could not verify”).

Core checks that pass on reading:
- A1 default: `a3_build_deltas.py:598-600` `default="A1"`; A1 runner spec still includes `k` (`:328-330`); A1 refusal kind/text preserved (`:473-475`, kind `qualification_suffix`); `_resolve_a1` wrapper retained (`:343-345`).
- A2 positions: fallback returns `(d,),(d,)` for substitution (`:338-339`); wrong-modifier host-anchor equality (`:525-532`) remains meaningful in A2 — it still forces the host-vs-wrong diff index to equal the host-vs-mod diff index, now `[d]` vs `[d]` instead of suffix `[d+1]`.
- `build_a2.py` cells/spec: C1 tgt 1.0, C2 tgt 0.5, C3 wrong 1.0, C9 tgt 0.0, all L12/A2/k=1/sign=+1/target host (`:35-40,73-86`); missing delta/capture checks (`:59-66`) run before any spec/entry writes (`:68-104`); C9 routed to smoke file, others to batch (`:102-104`).
- `readout_a2.py` namespace: subset `CELL_DIMS` C1/C2/C3/C9 (`:40-42`), A2-only dir regex (`:43`), A2 scratch/panel/prefix (`:160-164`) — no A3 scratch-name collision; skipped dirs/nonpatched items counted and persisted (`:130-140,256-261`).
- `decide_a2`: floor `0.25*gap_med` (`readout_a2.py:358`), paired `S=dC1-dC3` (`:371`), SUPPORTED requires CI95 lower `>0` and `medC2<=medC1` (`:386-387`), NEGATIVE requires CI95 upper `< floor` (`:392`), C9 checked before any pass (`:367-381`).

## Findings

**F1 — Medium — A2 qualification universe is not locked to the A1 universe; “identical pairs” is not enforced.**  
`a3_build_deltas.py:27-30` still states suffix `>=k` as a qualification condition, but qualification now only gates verdict/polarity then delegates to the resolver (`:452-479`). In A2 the fallback accepts the differing segment even when suffix = 0 (`:338-339`), and the runner branch omits `k` (`:328-331`). SEC68 claims identical pairs (`SEC68.md:18-20`). A final-segment-diff pair (or wrongmod pair, `:529`) would qualify in A2 while being excluded in A1. Latent/panel-dependent, but the identical-set property is neither enforced nor tested (A1-only test `test_a3_build_deltas.py:223-237`; A2 test uses interior diff only, `:253-270`).

**F2 — Medium — Wrong-mode (A1-for-A2) delta substitution is undetectable by `build_a2`.**  
Builder filenames are mode-agnostic (`a3_build_deltas.py:708`) and the `compute_all_loo_deltas` call passes no mode (`:699-701`), so on visible code delta provenance cannot distinguish A1 vs A2 (both are 1-row, k=1). `build_a2.py:59-66` checks only `is_file()` for delta/capture — it never reads the delta dir’s `build_receipt.json` (`params.mode`, `a3_build_deltas.py:613`), nor opens the delta to check layer/held-out/vectors/capture hashes. Passing an A1 delta dir as `DELTA_DIR_A2` (`build_a2.py:13-14`) would silently produce A2-anchored specs steered by A1 vectors.

**F3 — Medium — `decide_a2` tests use degenerate constant fixtures; key mutations survive.**  
`test_a2_readout_decide.py:36-42` makes every pair identical with one token, so CIs collapse to a point. Surviving mutations despite the docstring claims (`:4-7`):
- NEGATIVE using CI lower bound instead of upper (`readout_a2.py:392` is correct) — `test_negative...:54-57` passes either way since lower=upper=0.1.
- SUPPORTED using S CI upper bound / `>=0` instead of lower `>0` (`:386`) — supported fixture CI=(2,2), specificity fixture CI=(0,0).
- Mean instead of median for C1/C2/S/clean-gap, and `S=medC1-medC3` instead of median paired diff — all constants.
- Wrong bootstrap seed/n/percentile method — seed-independent degenerate CIs.
- Boundary mutants `>` vs `>=` at floor (`:386`), dose `<` vs `<=` (`:387`), S lower `==0`, NEGATIVE upper `==floor` — no equality fixtures.
- C9 tolerance mutants (e.g. `1e-9`) and removing `bool(c9_vals)` empty-guard (`:368`) — only test is one pair at 0.5 (`:60-65`), no near-zero or missing/all-cap C9 case.
- Cap off-by-one (e.g. threshold 239) and cap applied only to C1 — only frames=240 on C1 tested (`:81-88`); no 239-included, C2/C3/C9-cap, or missing-frames case.

**F4 — Low — A2 builder test’s value oracle cannot distinguish A1/A2; A2 wrong/zs and provenance unpinned.**  
`test_a3_build_deltas.py:281-282` acknowledges row-linear fixtures make A1/A2 tgt values numerically identical; `:280` asserts only `tgt`. Positions/abs-rows (`:266-270`) do pin the resolver/extraction for an interior diff, but A2 wrong/zs values, delta provenance (`k`/any mode field), k≠1 behaviour, and the final-segment case (F1) are unasserted. No golden-file/bit-parity test against frozen A3 deltas exists in the provided tests (SEC68’s max-abs-diff claim, `SEC68.md:23-24`, is unverifiable here).

**F5 — Low — No tests for `build_a2`; smoke-before-batch is procedural only.**  
No `build_a2` test file is in the workspace, so spec fields (`build_a2.py:80-83`), entry ids/expect stages (`:98-101`), and refusal-before-write behaviour are pinned only by reading. All entries have `depends: []` (`:98-99`); nothing encodes SEC68’s smoke-first ordering (`SEC68.md:29-30`) beyond the docstring instruction (`build_a2.py:10-11`).

**F6 — Low — Readout clone docstring is stale; two silent-ish drop/overwrite paths.**  
Docstring still describes A3 dirs, C1..C12, `a3_decision`, and `readout_a3.py` usage (`readout_a2.py:8-21,28`) while code correctly uses A2/C1-C2-C3-C9/`a2_decision` (`:40-43,126,281`) — confusion risk only. Functionally: `base_of` returning `None` for unexpected target suffixes (`:249-254`) drops the item from `pairs` (`:268-275`) with no record; duplicate items mapping to the same pair/cell overwrite `entry["cells"][cell]` (`:275`). `skipped_no_wav` is flagged per-item (`:149-154`) but has no aggregate count in results (`:256-261`).

**F7 — Low — Cap exclusion fails open on malformed `frames`; C9 gate is token-mean equality.**  
Cap exclusion requires numeric finite non-bool `frames` (`readout_a2.py:345-350`); missing/NaN/inf/string frames are *not* excluded and not counted. This is outside SEC68’s literal `frames>=CAP` definition, but is a fail-open on malformed runner metadata. Separately, C9 exactness (`:368`) is per-pair token-*mean* equality: per-token deviations cancelling in the mean would pass, which is weaker than SEC68’s smoke wording “bit-equality vs clean host” (`SEC68.md:29-30`), though it matches the per-pair-delta operationalisation. No minimum-n or positive-gap guard exists (`:382-387`) — literal to SEC68, noted for completeness.

**F8 — Info — Same bootstrap seed for S and C1 CIs: deterministic, not a correctness bug on visible code.**  
Fresh `_random.Random(seed)` with the same seed is used for both CIs (`readout_a2.py:374-377`). CIs are used in disjoint branches (S only for SUPPORTED, C1 only for NEGATIVE; branches are mutually exclusive on `medC1` vs floor), so stream correlation has no joint-inference effect. It is fully deterministic given `per_pair` insertion order is sorted (`:332`). If independence was intended, spawn distinct streams (e.g. `seed+1`); currently untested (F3).

**F9 — Info — A1 receipt is not byte-identical; A2 `--k` is accepted but ignored.**  
Receipt `params` gains `mode` (`a3_build_deltas.py:613`), so whole-directory bit-parity cannot hold — delta *values* can still be identical, consistent with SEC68’s “max abs diff 0.0” delta-file claim. `--k` is validated/recorded for both modes (`:597,604-605,613`) but ignored in A2 resolution (`:328-331,334,338-339`); production path always k=1 (`build_a2.py:36-39`), so unaffected there. A2 refusal kind remains `qualification_suffix` with new text (`a3_build_deltas.py:477-478`).

## Could not verify

- **Sibling contracts absent from workspace:** `a3_steering` (delta provenance fields, whether mode is secretly recorded, `compute/write/read_delta_file`), `anchored_span` (`a2_span` signature/semantics, `segment_suffix_span` refusal), `activation_patching` (accepts A2 spec with `k` present from `build_a2.py:80` vs builder omitting `k` at `a3_build_deltas.py:328-331`; `direction`/`donor_captures` keying; runner output files `patch_run.json`/`PATCHED.json` expected at `build_a2.py:100-101`), `a3_decide` (`_pair_mean` ok-token/`probe_frozen_score` filtering, `_median` on empty, `_bootstrap_ci` percentiles/None-vs-raise on empty or n=1, `CAP_FRAMES` value), `feat_candidates`/`probe_fit`/exporter.
- **Clone fidelity:** frozen `readout_a3.py` and `build_a3.py` are not in this workspace, so “extraction unchanged except cell table/dirs/scratch” (`readout_a2.py:160-164` namespace part verified) cannot be diffed; only internal consistency was checked.
- **Execution:** tests import repo-layout paths (`experiments.prosody.*`, `reviews/.../readout_a2.py`) absent here; no test was run. Real A1-rebuild parity vs frozen delta files, panel suffix distribution (whether F1 is live), DGX runner behaviour, and the C9 smoke bit-equality outcome are all unverified.