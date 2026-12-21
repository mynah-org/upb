# Re-review — Track C v2 prefill extension fix commits

You are a read-only implementation reviewer. This is a re-review of fix
commits on top of a previously reviewed tree (verdict FAIL there).
Read the actual source and tests in this workspace (workspace-relative
paths). Do not edit anything; you have only read/glob/grep/list tools.
Cite evidence as `path:line`. Distinguish code facts from hypotheses
needing runtime checks. If a commit message or docstring contradicts
the code, report it.

## What changed since the reviewed tree (verify, do not trust)

- F1: `anchored_span.py` gained `substitution_span` /
  `segment_suffix_span` (previously called but absent).
- F2: pair writer in `activation_capture.py` now calls a pure
  predicate `pair_write_skip_reason(phase, a_rows, b_rows)` that
  exempts phase `prefill` from the host/mod row-count equality skip.
- F3: `donor_keys_for_pattern(..., anchored=False)` now skips layers
  ending `_prefill`, so legacy matching cannot see prefill keys even
  under wildcard patterns.
- F5: new `anchored_unapplied(entries_by_layer)` helper plus a
  post-generation check in `make_generate_patched` that records a
  failure and raises when an anchored entry never applied.
- F7: new `require_integral_offset(value, label)` applied at both
  donor-offset read sites (`validate_donor_capture` and the
  `make_generate_patched` entry construction); fractional/non-finite
  offsets must refuse instead of truncating via `int()`.
- CPE symbol coordinates (intervening fix): capture meta now stores
  `cpe_symbols(cpe, ipa)` instead of `ipa.split()`; patching resolves
  anchored spans over `cpe_symbols(...)` of the panel IPAs. New
  `activation_capture.cpe_symbols` prefers
  `phonetics_v2.segment_utterance(text, seg_cfg)`, falling back to
  `encoder._segment_tokens(normalize_ipa(text), seg_cfg,
  phonetic_word_boundaries)`; `activation_patching.cpe_symbols`
  delegates to the capture sibling, with its own `_segment_tokens`
  fallback. Claims to verify: (i) when the segmenter/entry point is
  unavailable, every path fails closed (recorded refusal, never a
  guessed alignment); (ii) symbol texts from `segment_utterance`
  match `_segment_tokens` outputs (counts and texts) — read both
  implementations in `upbn/phonetics_v2.py` and `upbn/encoder.py`,
  including `featurize_texts`, and the boundary-flag policies.

## Files to read

- `experiments/prosody/activation_capture.py`: `cpe_symbols`,
  `pair_write_skip_reason` and its pair-writer call site, the harvest
  refusal-reason block (search `prefill_capture_refused`), meta set.
- `experiments/prosody/activation_patching.py`:
  `require_integral_offset` (both call sites incl. exception handling
  around each), `anchored_unapplied` and where its check sits relative
  to the generation try/finally and to site-record emission,
  `donor_keys_for_pattern`, both `cpe_symbols` implementations,
  anchored span resolution over panel IPAs, `_blend_prefill`
  (unchanged area — confirm by reading).
- `experiments/prosody/anchored_span.py`: `substitution_span`,
  `segment_suffix_span`.
- `upbn/phonetics_v2.py`: `segment_utterance`, `normalize_ipa`,
  `segment_word`. `upbn/encoder.py`: `_segment_tokens`,
  `featurize_texts`.
- Tests: the additions at the ends of
  `tests/test_activation_capture.py`, `tests/test_activation_patching.py`
  and `tests/test_anchored_span.py` (search `cpe_symbols`,
  `pair_write_skip_reason`, `require_integral_offset`,
  `anchored_unapplied`, `segment_substitution`).

## Focus checks

1. **F1**: helpers exist, refuse width != 1 / past-end correctly,
   and `resolve_anchored_span` returns `SpecError` (not
   `AttributeError`) on every path.
2. **F2**: predicate + call site: prefill matrices with unequal row
   counts are now written; legacy phases keep the exact prior skip
   reason string and recording; `present on one condition only` skip
   still applies to prefill (one-sided prefill must not write). Any
   path where exempting prefill writes a misaligned pair (dims,
   offsets) that downstream checks would not catch?
3. **F3**: legacy exclusion holds for wildcards and exact patterns;
   anchored mode unaffected; a real layer legitimately ending
   `_prefill` — any such module in this codebase?
4. **F5**: wiring: check fires for every anchored entry that never
   blended (incl. alpha=0 — applied positions are set before the
   identity return, so alpha=0 must NOT trip it); check placement
   cannot be bypassed by exceptions, parity calls, or non-recorded
   generations; refusal is recorded BEFORE raising; nothing downstream
   (site records, returned result) can still emit an `applied`
   record for that item.
5. **F7**: both read sites use `require_integral_offset`; fractional,
   inf/nan, non-numeric refuse. Check residual shapes: multi-element
   arrays (`reshape(-1)[0]`), booleans, 0-d vs 1-element arrays,
   negative values (still checked where?). Exception wrapping at the
   generate-side site must remain a recorded refusal.
6. **cpe_symbols**: (a) missing segmenter config, missing
   `segment_utterance` AND `_segment_tokens`, missing `upbn` imports —
    each path in BOTH modules: what escapes, and is it caught
   fail-closed by callers (capture harvest; patching span resolution
   try)? (b) `segment_utterance` first path does not pre-normalize
   and ignores `phonetic_word_boundaries` — verify against
   `segment_utterance`'s own body and `_segment_tokens` that texts
   AND counts are identical regardless (flags may differ; texts may
   not). (c) capture-time symbols vs patch-time symbols: donor
   `segments__<cond>` equality compares stored symbols against
   freshly computed ones — config drift between capture and patch
   runs must refuse, not misalign. (d) patching fallback uses
   `t.text` directly while capture uses `getattr(t, "text", t)` —
   consequence if a token lacks `.text`.
7. **Regressions vs previously confirmed claims**: offset identity
   (`offset == n_bos+n_voice`, live `width-n_seg`, `seq ==
   offset+n_seg+1` asserted donor-side), alpha=0 identity, decode
   inertness / double-prefill refusal, legacy invariance (flag-off
   capture; non-anchored specs incl. site-record shape). The delta
   touched harvest reasons, span-resolution inputs, and post-generation
   flow — check each claim still holds and name any break.
8. **Still-open prior items**: briefly state whether the delta changes
   F4 (partial/encoder prefill sink), F6 residual (count-only checks
   remain between independently computed symbol lists), F8 (alpha=0
   record semantics), F9 (live `seq==width+1` assert, span-length
   zip), F10 (anchored x mismatched pairing), F11 (shared lists).
   Closed / still-open / worse, with lines.

## Output format

- First line: list the files you actually read.
- Findings G1, G2, ...: severity (blocking/medium/minor), `path:line`
  evidence, concrete failure scenario, code fact vs hypothesis.
  For each of F1/F2/F3/F5/F7/cpe_symbols state explicitly
  CLOSED / STILL-OPEN / WORSE.
- Claims (commit messages/docstrings/tests) the code does not support.
- Explicit NOT-verified list (torch/GPU/worker behaviour).
- Final: `VERDICT: PASS` / `VERDICT: PASS WITH FINDINGS` /
  `VERDICT: FAIL` + one-sentence justification.
