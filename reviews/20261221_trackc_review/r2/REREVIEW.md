# Re-review reconciliation — Track C v2 fix commits (round 2)

Reviewed tree: `4fd0e668` (fix chain on the previously reviewed
`f7256339`; HEAD `2bb4871f` adds records only — no source/test/upbn
changes since `4fd0e668`, measured by diff stat). Reviewer output:
`opencode_r2.md` (findings G1–G13); prompt: `PROMPT.md` in this
directory; raw session: `opencode_r2.jsonl`.

## Protocol and measured evidence

- Workspace: fresh `git archive 4fd0e668` export, never the live
  checkout. Live reviewed files are unmodified vs the export
  (`git status` clean on all three; the round-1 dirty-tree cause of F1
  is gone).
- Wrapper: `REVIEW_MODEL='opencode/muse-ember-1.1-free#max'`, no
  `--auto`. Result: `rc=0 tools_rc=0`, tools used
  `{'read': 16, 'grep': 12}`, not-read-only `[]`, workspace hash
  unchanged (`0ce8d1f2d3c4d8548cc5871756bb8cc7f417` before/after).
- Tests on the EXPORT (this review, observed):
  `python3 -m pytest -q tests/test_activation_capture.py
  tests/test_activation_patching.py tests/test_anchored_span.py`
  → **254 passed, 0 failed**, matching the commit claim. Round 1 on
  the clean `f7256339` export was 244 passed / 2 failed.
- Independent probes by this review on the export (observed):
  `segment_utterance` texts == `_segment_tokens` texts (pb True and
  False, with/without pre-normalization) on a battery incl.
  punctuation-only strings; legacy wildcard donor matching now
  excludes `_prefill` keys; multi-element offset `[2, 999]` still
  reads as `2` at both sites (see F7).

## Per-finding verdicts

- **F1 — CLOSED.** `substitution_span` / `segment_suffix_span`
  committed in `anchored_span.py` with tests; clean-export suites
  pass (254 measured above; the two round-1 failures now pass).
  Reviewer residual (direct-API `TypeError` on malformed `k`) is
  unreachable in normal flow (spec validation + generate-side catch).
- **F2 — CLOSED.** `pair_write_skip_reason` exempts `prefill`;
  call site keeps the one-sided skip first, so one-sided prefill
  still never writes, and legacy phases keep the exact prior reason
  string. Per-side harvest geometry (`seq == offset+n_seg+1`, symbol
  count) is asserted before the writer. Residual (no cross-side dim
  compare in writer) is caught downstream at blend/preflight.
- **F3 — CLOSED.** Legacy branch skips `_prefill`-suffixed layers
  before fnmatch (measured probe agrees). No real module ending
  `_prefill` exists in-tree; patchable blocks are
  `transformer.layers.<N>` only.
- **F5 — CLOSED.** `anchored_unapplied` check sits after generation,
  before site-record emission/return; records failure, then raises.
  Alpha=0 does not trip it (positions set before identity return).
  Parity (`ctx is None`) skips it correctly. Exceptions during
  generation bypass the check but also bypass any success record —
  fail-closed. Note: the raise aborts the generate call, consistent
  with the pre-existing recorded-refusal pattern (evaluator-side
  per-row handling NOT verified, see below).
- **F7 — STILL-OPEN (minor residual; core closed).** Fractional /
  inf / nan / non-numeric scalar offsets now refuse at both sites.
  Residuals confirmed here: (i) both sites still slice
  `reshape(-1)[0]`, so multi-element arrays silently use element 0
  (measured); (ii) `True` passes as integral 1 (no bool guard);
  (iii) negativity checked only on the validate path (line 904),
  not at the generate entry site. Reachable only via
  corrupt/handmade donors — the capture writer stores scalar int64.
- **cpe_symbols — CLOSED for integrated flows; minor fallback
  residual.** Missing segmenter/entry-point/imports fail closed:
  capture harvest records `prefill_capture_refused` and writes
  legacy keys only; patching span resolution records a refusal.
  Text/count equivalence `segment_utterance` ≡ `_segment_tokens`
  confirmed two ways: shared `segment_word` in both bodies (flags
  differ under `phonetic_word_boundaries`, texts do not), and this
  review's executed battery on the export. Config drift between
  capture and patch runs refuses via stored-vs-recomputed segment
  equality. Residuals: patching fallback raises bare
  `AttributeError` for missing `_segment_tokens`/`.text` (caught
  recorded by the generate caller; direct-API exception types are
  inconsistent), and capture comment overclaims "what
  `featurize_texts` uses" (native featurize uses `_segment_tokens`;
  equivalence is via shared `segment_word`, not identical entry
  point — docstring-level, minor).
- **F4 — STILL-OPEN (unchanged, minor).** Present-labels-only
  prefill sink; encoder-tapped labels would poison prefill
  fail-closed; partial captures write subset layers and patching
  refuses per missing layer. Worker/CPE reachability unverified.
- **F6 — STILL-OPEN residual (narrowed, minor).** Symbol-coordinate
  redo removes the word-vs-symbol mismatch class; remaining checks
  are count equality between independently computed lists plus
  donor-side full equality. A same-count/different-text divergence
  in the deployed revision would escape capture/target seams.
- **F8 — STILL-OPEN (minor, unchanged).** Alpha=0 site records
  still show applied positions/steps; values are identity-correct.
- **F9 — STILL-OPEN (minor, mitigated by construction).** Live
  `seq == width+1` still unasserted; no explicit span-length
  equality assert before `zip`. All resolvers return equal-length
  tuples today.
- **F10 — STILL-OPEN (minor).** Anchored × mismatched pairing still
  permitted; in practice fail-closed via segment equality except
  identical donor symbol lists, which proceed with item-level-only
  `donor_mismatched` marking.
- **F11 — STILL-OPEN (minor, harmless).** Shared `anchored_info`
  lists across layer entries; no mutation path found.

## Regressions vs round-1 confirmed claims

None found by reviewer or this read. Offset identity unchanged
(capture `n_b+n_v` + asserted `seq == offset+n_seg+1`; live
`width-n_seg`); alpha=0 identity untouched (`_blend_prefill`
substance unchanged); decode inertness / double-prefill refusal
unchanged; legacy invariance holds (flag-off capture gates intact;
`cpe_symbols` called only under anchored specs; `tokens_hash`
whitespace convention unchanged; site-record shape unchanged for
legacy). The one intentional legacy-visible delta is F3's exclusion
itself. New stale docstrings (noted, minor): `substitution_span`
still says `ipa.split()`; PT-geometry test uses a default
`SegmenterConfig()`, not the live `EncoderConfig.segmenter`.

## NOT verified

- Worker smoke / GPU behaviour of all fixed paths (capture harvest
  with real CPE, anchored patching end to end, F5 raise inside the
  pinned evaluator loop, alpha=0 bit-parity, hook-vs-KV semantics).
- Deployed-revision equivalence of the two segmenters on the real
  panel (in-tree equivalence measured; cross-revision is code-read
  only), deployed `segmenter`/`phonetic_word_boundaries` values,
  symmetric deployment of `anchored_span.py` + `cpe_symbols` code.
- Whether any deployed module legitimately ends `_prefill`.

## Bottom line

Reviewer verdict `PASS WITH FINDINGS` is upheld: F1/F2/F3/F5 and
integrated `cpe_symbols` are closed on the committed tree with
clean-export suites green (254 passed, measured); F7 retains a
minor corrupt-donor residual, and F4/F6/F8–F11 remain minor
open items, none worse in normal flow. Round-1 blocking findings
do not survive this tree.
