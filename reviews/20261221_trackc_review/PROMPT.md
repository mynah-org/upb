# Independent implementation review — Track C v2 prefill extension

You are a read-only implementation reviewer. Read the actual source and tests
in this workspace (paths below are workspace-relative). Do not edit anything;
you have only read/glob/grep/list tools. Base every finding on code you
actually read, cited as `path:line`. Distinguish measured code facts from
hypotheses. If a claim in a commit message or docstring contradicts the code,
report the contradiction.

## Files to read (in full where indicated)

- `experiments/prosody/activation_capture.py` — especially `write_capture`,
  the `_hook` factory inside `make_generate_capture`, the prefill
  extension block after the generation loop (search `prefill`), and the
  pair/single payload writers.
- `experiments/prosody/activation_patching.py` — especially
  `resolve_anchored_span`, `prefill_donor_key_for_layer`,
  `donor_keys_for_pattern`, `validate_donor_capture`, `_blend_prefill`,
  `_make_hook`, and the anchored entry construction inside
  `make_generate_patched` (search `anchored`).
- `experiments/prosody/anchored_span.py` (full).
- `tests/test_activation_capture.py`, `tests/test_activation_patching.py`,
  `tests/test_anchored_span.py` — the Track C v2 additions at the ends of
  the capture/patching files and the resolved-span tests.
- If needed for intent: `reviews/20261220_trackc/TRACKC_V2_DESIGN.md` and
  `reviews/20261220_trackc/IMPL_STATUS.md`.

Context: two commits add (1) an opt-in `--prefill-capture` mode storing
full prefill-sequence block outputs plus `prefill_offset__<cond>` /
`segments__<cond>` npz extras, and (2) an opt-in anchored-span patching
mode that blends donor prefill rows at suffix-anchored positions during
the single prefill forward. Both claim legacy (non-anchored /
flag-off) behavior is unchanged.

## Focus checks

1. **Prefill geometry.** Verify the offset arithmetic end to end:
   capture stores `offset = n_bos_before_voice + n_voice` and asserts
   sequence rows `== offset + n_seg + 1` (the +1 is the first latent
   input appended after the prefix). Patching derives live
   `offset = prefill_width - n_seg_live` and donor absolute positions
   from the stored donor offset; only batch row 0 is written. Confirm
   or refute: (a) row 0 really has no left pad in both runners;
   (b) capture-side and patching-side offsets denote the same segment
   indexing; (c) every length the code relies on is asserted somewhere
   fail-closed — list any relied-on-but-unasserted equality; (d) the
   pair-mode writer's host/mod row-count check interacts correctly
   with prefill matrices whose row counts may differ between
   conditions.
2. **Alpha=0 identity.** In `_blend_prefill`, alpha 0 must be a true
   identity after geometry validation: same tensor values returned,
   no clone-and-write side effects, KV state untouched by the hook
   replacement. Check tuple/list output rebuilding too. Note which
   bookkeeping (applied positions/steps) is still mutated at alpha 0
   and whether that is consistent with the records.
3. **Decode inertness and double-prefill refusal.** After the prefill,
   single-position (seq==1) calls must be inert; a second
   prefill-shaped call must refuse; a seq==1 call before any prefill
   must refuse. Check the state flag used for this is per-entry and
   cannot be fooled across items/layers. Check what happens with
   multiple anchored entries on the same layer in one hook.
4. **Legacy behavior unchanged.** With the capture flag off and with
   non-anchored specs: capture files, donor-key matching, donor
   validation, entry construction, and site records must be identical
   to before. Verify the `anchored=False` path of
   `donor_keys_for_pattern` and the non-anchored branches of
   `validate_donor_capture` / `make_generate_patched` cannot observe
   prefill keys or extras — including under wildcard layer patterns
   (e.g. `transformer.layers.*`), not only exact layer names.
5. **Token source.** Both sides derive segments from whitespace split
   of the IPA string (`ipa.split()`) while the live segment count
   comes from the text encoder (`lens`). Trace every comparison:
   capture meta vs encoder count; patching target-token count vs live
   count; donor capture `segments__<cond>` vs panel tokens. Any path
   where a mismatch patches at wrong positions instead of refusing?
   Also check the `SUBSTITUTION_SPAN` widening in
   `resolve_anchored_span`: which pairs does it newly admit, and are
   width/non-contiguity refusals airtight?
6. **Fail-open hunt.** Missing extras, shape mismatches, partial
   captures (some layers present in the prefill sink, others absent),
   encoder-side layers firing during text encoding, empty/degenerate
   extras arrays, float offsets truncated by `int()`, shared mutable
   lists across entries, stale hook state between calls, anchored
   mode combined with a mismatched donor pairing (donor base != pair
   base): for each, state whether the outcome is refuse-recorded,
   refuse-silent, or silently proceeds. Quote the deciding lines.

## Output format

- First line: confirm you read the files above (list them).
- Findings numbered F1, F2, ... each with: severity
  (blocking / medium / minor), `path:line` evidence, the concrete
  failure scenario (inputs/state -> wrong outcome), and whether it is
  a code fact or a hypothesis needing a runtime check.
- A short section: claims from the commit messages/docstrings that
  the code does NOT support (quote both sides).
- Explicit NOT-verified list (things needing torch/GPU/worker runs).
- Final verdict line: `VERDICT: PASS` / `VERDICT: PASS WITH FINDINGS`
  / `VERDICT: FAIL`, with one-sentence justification.
