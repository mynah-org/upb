# Independent review reconciliation — Track C v2 prefill extension

Reviewed commits: `0b95c4d1` (capture `--prefill-capture`) and
`f7256339` (anchored prefill patching), reviewed as the committed tree
of `f7256339`. Reviewer output: `opencode_review.md` (findings F1–F11);
prompt: `PROMPT.md`; raw session: `opencode_review.jsonl`.

## How the review was run

- Workspace: `git archive f7256339` extracted to `export/` (no `.git`),
  never the live checkout. `activation_capture.py` / `activation_patching.py`
  in the export are hash-identical to the live files (measured, sha256).
  `anchored_span.py` is NOT: the live file carries uncommitted additions
  (see F1).
- Wrapper: `tools/review/opencode_review.sh` with
  `REVIEW_MODEL='opencode/muse-ember-1.1-free#max'`, no `--auto`.
  First attempt failed before reviewing (relative prompt path resolved
  inside the workspace; empty prompt, rc=1, no tools used, workspace
  unchanged). Retried with an absolute prompt path. Accepted run:
  `rc=0 tools_rc=0`, tools used `{'grep': 5, 'read': 12}`, not read-only
  tools `[]`, workspace hash unchanged
  (`0ae170535dcd3b3628764432489a9e913921acb7aebbe260064bdb1620187279`
  before and after). The reviewer read the actual source and tests.
- Tests on the exported copy (this review, observed):
  `python3 -m pytest -q tests/test_activation_patching.py
  tests/test_activation_capture.py tests/test_anchored_span.py`
  → **244 passed, 2 failed** (`test_resolve_anchored_span_segment_substitution`,
  `test_resolve_anchored_span_width2_substitution_refused`;
  `AttributeError: module '_upb_patching_anchored_span' has no attribute
  'substitution_span'`). Same suites on the live working tree:
  **248 passed**. The commits' "248 passed" claims were measured on the
  dirty tree.

## Verdict

Reviewer verdict `FAIL` is **upheld** for the tree as committed:
F1 is measured-broken and F2 blocks the insertion stratum end to end.
Geometry, alpha=0 value identity, decode inertness, and (except F3)
legacy invariance were independently confirmed by both the reviewer
and this reconciliation's own read of the code.

## Findings reconciliation

Classifications use: CONFIRMED (code fact re-verified here) /
REJECTED / NEEDS-FIX. Line numbers are the committed (`f7256339`) tree.

- **F1 — confirmed, needs-fix (blocking).** `activation_patching.py:505-512`
  calls `mod.substitution_span` / `mod.segment_suffix_span`, absent from
  committed `anchored_span.py` (defines only `classify_pair`, `a1_span`,
  `a2_span`, `splice_wrong_modifier`, `distant_suffix_span`). Measured:
  2 test failures on the clean export (above). Root cause:
  `anchored_span.py` (+27 lines) and `tests/test_anchored_span.py`
  (+21 lines) additions are uncommitted in the working tree
  (`git status` measured). Live generate catches generic `Exception`
  (`activation_patching.py:1539-1544` region) so it fails closed with a
  recorded refusal — but the CPE substitution path is dead as committed
  and direct callers get `AttributeError`, not the documented `SpecError`.
  Fix: commit the sibling additions (or revert the widening).
- **F2 — confirmed, needs-fix (blocking for the INSERTION_2TOK stratum).**
  Pair-mode writer applies the legacy host/mod row-count equality check
  (`activation_capture.py:1429-1433`) before the prefill branch
  (`:1438-1441`). Insertion pairs legitimately differ in prefill rows
  (`offset+n_seg+1` per side, `:1370`), so pair-mode `--prefill-capture`
  writes extras with no `*_prefill` matrices; anchored patching then
  refuses (missing key, `activation_patching.py:1561-1565` region in
  live numbering; validate side `:834-838`). Scope note: equal-length
  substitution pairs (same voice offset, equal `n_seg`) are unaffected.
  Single mode cannot substitute (donor conditions are `host|mod`).
  Fix: exempt phase `prefill` from the equality skip (per-side geometry
  already asserted), keep the skip recorded for legacy phases.
- **F3 — confirmed, needs-fix (medium).** Legacy `donor_keys_for_pattern`
  does not exclude `_prefill` keys under wildcard patterns
  (`activation_patching.py:704-710`). Measured on the export:
  exact pattern excludes the prefill key; `transformer.layers.*` returns
  both keys legacy-side. Runtime values stay correct (entries use exact
  `donor_key_for_layer`), so impact is preflight pollution / late
  refusal, as the reviewer states. Fix: when `anchored=False`, skip
  layers ending `_prefill`.
- **F4 — confirmed as code mechanism (medium); runtime reachability
  unverified.** Present-labels-only prefill completeness
  (`activation_capture.py:1365-1381`); encoder labels hook CPE modules
  (`:1063-1070`) with phase `pre` set before `encode_texts` (`:1224-1228`).
  Transformer-only patterns (the Track C use) are unaffected; whether
  deployed CPE modules fire seq>1 during encoding needs a worker check.
- **F5 — confirmed, needs-fix (medium).** No post-generation assertion
  that an anchored entry applied; `patch_status` derives from alpha
  alone (`activation_patching.py:1743` live numbering). A never-called
  block would record `applied` with `n_applied=0`. Trigger is a model
  hypothesis; the missing check is a code fact. Fix: refuse/record when
  `applied_prefill_positions` is empty for an anchored entry.
- **F6 — confirmed count-only code fact (medium); divergence hypothesis
  unverified.** Only counts compared (`activation_capture.py:1362`,
  `activation_patching.py:1375-1377`); donor segments vs panel split
  checked (`:1582-1585`). Equal-count/different-boundary CPE
  tokenisation would patch wrong rows silently. Needs a worker-side
  CPE boundary check on the panel before any GPU batch.
- **F7 — confirmed (minor).** `int()` truncates float/multi-element
  offsets (`activation_patching.py:853`, `:1577`); measured
  `int(-0.5)==0`, `int(2.9)==2`. Corrupt/handmade donors only (capture
  writes int64). Fix bundled with F9 asserts: require integral scalar.
- **F8 — confirmed (minor, record semantics only).** Alpha=0 site
  records show applied positions/steps (`:1387-1390`, `:1735-1741`);
  reviewer and this read agree the returned tensor is the untouched
  input (identity correct, KV untouched, containers rebuilt at
  `:1397-1406`). Mixed-alpha records are ambiguous but carry `alpha`.
- **F9 — confirmed (minor, latent).** Live `seq == width+1` never
  asserted (`activation_patching.py:1378-1386` checks bounds only);
  `len(target)==len(donor)` and target-in-range not asserted at entry;
  blend `zip` (`:1392-1394`) would truncate. Current resolvers
  guarantee lengths; add asserts with F5/F7.
- **F10 — confirmed (minor).** Anchored × `donor_pairing`: permitted by
  `validate_spec`, span from selected pair, hash from donor pair,
  segment equality vs selected pair (`:1531-1556`, `:1582-1585`). In
  practice fail-closed (segment lists differ → recorded refusal);
  identical token lists would proceed index-wise with item-level
  `donor_mismatched` only. Decide + document intended semantics
  (falsifier-2 mismatched donors are currently impossible in anchored
  mode) before relying on either behaviour.
- **F11 — confirmed (minor, harmless today).** `anchored_info` lists
  shared by reference into every layer entry (`:1602-1604`); no in-place
  mutation found anywhere. Copy defensively when touching F9.

No finding was rejected. One reviewer typo: F8 evidence path
`prosory/` — substance unaffected.

## Unsupported claims (all confirmed)

- `resolve_anchored_span` docstring ("anything but INSERTION_2TOK",
  `activation_patching.py:484-491`) vs the widened dispatch (`:505-512`).
- Test comment "legacy mode never sees prefill rows"
  (`tests/test_activation_patching.py:821`) — exact patterns only (F3).
- Capture comment "exactly one seq>1 prefill forward per layer …
  failure recorded" (`activation_capture.py:1354-1358`) — absent layers
  silent (F4).
- `IMPL_STATUS.md` items 1–2 "not implemented" superseded; its counts
  predate the substitution tests that fail as committed (F1). An
  addendum is appended in this directory (`IMPL_STATUS_ADDENDUM.md`);
  the original file was not edited (read-only scope).

## Confirmed correct (reviewer + this reconciliation agree)

Prefill offset identity both sides (row 0 unpadded; capture
`n_b+n_v` ≡ live `width-n_seg`); capture-side
`rows == offset+n_seg+1` and one-forward-per-present-label assertions;
alpha=0 value identity with geometry validated first; decode-step
inertness, double-prefill refusal, seq==1-before-prefill refusal;
per-entry flags with `state["active"]` cleared in `finally`;
flag-off / non-anchored legacy paths identical except F3; count and
segment mismatches refuse recorded, never patch.

## NOT verified

- Worker smoke (6-step) of `--prefill-capture` and anchored patching:
  NOT run (no GPU in this review). All torch-side paths
  (`_blend_prefill` execution, hook replacement vs KV-cache semantics,
  block call counts/shapes in the deployed model) are static-read only.
- CPE tokenisation boundaries vs `ipa.split()` (F6 trigger), CPE module
  firing during encoding (F4 trigger), `anchored_span.py` deployment
  alongside patching on workers, alpha=0 bit-parity vs clean generation.
- `activation_analysis.load_capture` behaviour on the new extras keys
  (outside the reviewed file set).
- The uncommitted `anchored_span.py` / `test_anchored_span.py` additions
  were read as a diff; committing them closes F1's test failures but
  F2–F11 still apply to that tree.

Required before any GPU entry: commit sibling additions (F1), fix or
explicitly stratum-exclude F2, F3/F5/F9 asserts, worker smoke proving
F4/F6 triggers absent on the real panel.
