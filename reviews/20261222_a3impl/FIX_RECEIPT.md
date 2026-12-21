# A3 steering review fixes F2/F4/F5 (+ F7/F8 test subset) — fix receipt (2026-12-22)

Status: IMPLEMENTED + pure-tested on the development Mac. NOT committed
(coordinator commits), NOT GPU-run, no ssh. Results from this machinery remain
PROVISIONAL until independent re-review + worker smoke (`docs/REVIEW_POLICY.md`).

Review fixed: `reviews/20261222_a3review/a3review.md` (OpenCode, PASS WITH FINDINGS).
Design authority: `reviews/20261222_a3design/DESIGN_A3.md`. Implementation receipt:
`reviews/20261222_a3impl/RECEIPT.md`. F1/F3/F6 are out of scope here (unchanged).

Files changed (only the owned files):

- `experiments/prosody/activation_patching.py` — F2/F4/F5 fixes.
- `tests/test_a3_steering.py` — 8 new tests (see below).
- `reviews/20261222_a3impl/FIX_RECEIPT.md` — this receipt.

`experiments/prosody/a3_steering.py` was NOT edited (builder changes were not
needed: `compute_loo_delta` already emits provenance `vector_names`/`norms`
covering exactly the arrays `write_delta_file` stores, so the runner-side F4
equality checks pass on genuine builder files — confirmed by the roundtrip tests).
Residual builder-side note for the coordinator: the builder's own
`a3_steering.read_delta_file` still does not compare stored keys against
`vector_names`; the fail-closed enforcement now lives in the runner
(`activation_patching.parse_delta_capture`), which is the path that applies vectors.

## F2 — factory `delta_files_loaded` bypass (High/Medium)

Before: `make_generate_patched` checked only key coverage for loaded records and
then trusted `_rec["vectors"]/["provenance"]/["norms"]` blindly per item; a record
listing the held-out pair as estimator, or with a wrong layer/`k`, was applied
without refusal, and a malformed record raised `KeyError` mid-generate outside
the `_refuse_item` wrapper.

Fix (`experiments/prosody/activation_patching.py`):

- New `validate_loaded_delta_record(record, *, held_out_pair_id, layer,
  coordinate_system, vectors, k)` at `:1153`. Fail-closed `SpecError` unless:
  record is a dict carrying `vectors`/`provenance`/`norms` keys (missing key
  refuses at construction, never `KeyError` later); `verify_delta_provenance`
  passes keyed to the spec's held-out pair, site layer, locked coordinate and
  anchored `k` (leak / wrong layer / wrong `k` / bad hashes refuse);
  `set(record vectors) == set(provenance vector_names)`; every stored vector has
  shape `(k, dim)` via `validate_donor_matrix`; each recomputed Frobenius norm
  matches BOTH the provenance norm and the record `norms` entry (rel tol 1e-5);
  record norms form-checked; `hash_verified/unverified_pair_ids`, when present,
  must be lists.
- Factory construction (`:1943`, block at `:1928`ff) now runs this re-verification
  for every loaded record immediately after the existing coverage check, keyed to
  `spec["sites"][0]["layer"]`, `spec["steering"]` vectors/coordinate and
  `spec["anchored"]["k"]`. Factory docstring updated to state it.
- Behaviour tightening to note: hand-built loaded records must now carry norms
  for every stored vector (not only requested ones); genuine `preflight_deltas`
  output satisfies this. CLI/`main` behaviour unchanged: `main` passes
  `preflight_deltas` output (`activation_patching.py:2624` pre-fix numbering),
  which simply passes the re-verification (existing tests green).

## F4 — unrequested vectors / provenance↔file mismatch unchecked (Medium)

Fix (`experiments/prosody/activation_patching.py`):

- `parse_delta_capture` (`:1027`, equality refusal at `:1083`) now enforces
  `set(file delta_* keys) == set(provenance["vector_names"])` (unique list of
  strings), fail closed — a listed-but-absent or present-but-unlisted vector
  refuses whether or not it was requested.
- `verify_delta_provenance` (`:942`, coverage loop at `:1011`, refusal `:1014`)
  now requires a recorded norm for every vector in `vector_names`, not only
  requested ones (superset norms still tolerated; requested-vector checks kept).
- `validate_delta_capture` (`:1090`, all-vectors loop at `:1114`) now recomputes
  shape `(k, dim)` + Frobenius norm for ALL vectors present in the file; the
  returned `norms` dict covers every stored vector. Requested-but-absent refusal
  kept. Downstream consumers (`_steering_summary`, per-item steering entry) read
  only the requested subset and are unaffected (full suite green).

## F5 — steering spec does not lock to the C1–C12 cell matrix (Medium)

Fix (`experiments/prosody/activation_patching.py`), all in `_normalise_steering`
(`:432`), with lock constants at `:301-302` (`STEERING_VECTOR_SETS`,
`STEERING_LAYER_RE`) and the call site passing the normalised `anchored` dict
instead of a bool (`validate_spec`, `:601`):

- A2 refused with steering (`:448`): `anchored.mode == "A2"` → `SpecError`
  (DESIGN_A3 §4 excludes A2 geometry). A1/A1D remain accepted.
- Vectors whitelist (`:475`): `vectors` must be exactly one of `["tgt"]`,
  `["wrong"]`, `["zs"]`, `["tgt", "wrong"]` (C1–C5 singles, C6 sum in that
  order). Any other subset or order (`["tgt","zs"]`, `["wrong","zs"]`, all
  three, `["wrong","tgt"]`, …) refuses at spec time. Missing `vectors` /
  `delta_files` keys already refused pre-fix and still do (pinned by test).
- Exact-layer shape tightened (`:456`): the single site layer must full-match
  `transformer\.layers\.\d+` — the shape Gate-0b specs actually use
  (`reviews/20261221_gate0a/build_gate0b.py:69`,
  `f"transformer.layers.{layer_no}"` for layers 0/6/12/18/23). Arbitrary strings
  (`"foo.bar"`, `"layers.12"`, `"transformer.layers.x"`, `"encoder_output"`,
  negatives, wildcards) refuse at spec time instead of late at runtime
  resolution. Gate-0b-style specs unaffected (legacy golden below). The
  `FIELD_DESCRIPTIONS["steering"]` entry was updated to state the locked forms.

## Tests added (`tests/test_a3_steering.py`, 8 new tests)

- `test_factory_loaded_delta_records_reverified_at_construction` (`:645`, helper
  `_factory_setup` `:630`): genuine record constructs (non-vacuous sanity);
  provenance listing held-out `pairA` as estimator → `SpecError` "INCLUDES the
  held-out pair" at construction; provenance layer `transformer.layers.0` vs
  spec L12 → `SpecError` "layer"; record missing `vectors` key → `SpecError` at
  construction (never `KeyError` mid-generate).
- `test_unrequested_vector_tamper_refused` (`:515`): unrequested `delta_wrong`
  provenance-norm lie (99.0) refuses a tgt-only validation; scaled stored
  `delta_wrong` array refuses; untampered file validates and returned norms
  cover `{tgt, wrong, zs}`.
- `test_provenance_vector_names_must_match_file_arrays` (`:538`): provenance
  claiming only `tgt` while file stores all three arrays refuses in both
  `parse_delta_capture` and `validate_delta_capture`; provenance claiming all
  three while file stores only `delta_tgt` refuses.
- `test_spec_steering_a2_refused` (`:557`): A2+steering → `SpecError` "A2";
  A1/A1D still validate.
- `test_spec_steering_vector_whitelist_locked` (`:567`): the four locked forms
  pass; `["tgt","zs"]`, `["wrong","zs"]`, all three, `["wrong","tgt"]`,
  `["zs","tgt"]` refuse; missing `vectors` key and missing `delta_files` key
  refuse.
- `test_spec_steering_exact_layer_shape` (`:593`): Gate-0b layers
  0/6/12/18/23 pass; `"foo.bar"`, `"layers.12"`, `"transformer.layers"`,
  `"transformer.layers.x"`, `"transformer.layers.*"`, `"transformer.layers.-1"`,
  `"encoder_output"` refuse.
- `test_compute_all_loo_deltas_each_held_out_gets_its_own_delta` (`:607`, F7):
  keys == pool; every held-out's provenance/norms/deltas equal its own
  `compute_loo_delta` result and exclude itself; hand values p1 tgt `[1,1,1]`
  vs p2 tgt `[2,1,1]`; estimator lists per held-out asserted.
- `test_legacy_gate0b_spec_normalisation_golden` (`:675`, F8): minimal legacy
  Gate-0b-style spec (shape of `build_gate0b.py:70-81`) normalises to an exact
  expected dict, exact sorted-JSON string, and exact `spec_sha`
  `fd19e563…a182c`; no `steering` key.

### Pre-fix failure evidence (actually run)

Method: `git stash push -- experiments/prosody/activation_patching.py` (tests
kept), then
`python3 -m pytest -q tests/test_a3_steering.py -k "unrequested_vector_tamper or provenance_vector_names_must or steering_a2 or vector_whitelist or exact_layer_shape or compute_all_loo or factory_loaded_delta or legacy_gate0b"`,
then `git stash pop`. Observed pre-fix: `6 failed, 2 passed, 37 deselected`.

Per test:

- `test_factory_loaded_delta_records_reverified_at_construction` — FAILS pre-fix
  ("DID NOT RAISE SpecError" on the leaked record; the later layer/malformed
  subcases are masked by the first failure pre-fix and are post-fix evidence only).
- `test_unrequested_vector_tamper_refused` — FAILS pre-fix (first tamper subcase;
  later subcases masked pre-fix).
- `test_provenance_vector_names_must_match_file_arrays` — FAILS pre-fix.
- `test_spec_steering_a2_refused` — FAILS pre-fix (DID NOT RAISE).
- `test_spec_steering_vector_whitelist_locked` — FAILS pre-fix (unlocked subsets
  accepted). Note: its missing-`vectors` / missing-`delta_files` subcases already
  refused pre-fix (non-discriminating regression pins).
- `test_spec_steering_exact_layer_shape` — FAILS pre-fix (`"foo.bar"` etc.
  accepted). Note: the `"transformer.layers.*"` subcase already refused pre-fix.
- `test_compute_all_loo_deltas_each_held_out_gets_its_own_delta` — PASSES pre-fix
  by design: F7 was a coverage gap and the builder is untouched by this change.
  Mutation evidence instead: a scratch probe under `$TMPDIR` (not committed)
  simulating the F7 mutation (p2's delta returned for every held-out) is KILLED
  by these asserts — provenance `held_out_pair_id` mismatch for p1/p3/p4,
  per-pair `delta_tgt` mismatch vs own LOO result, p1==p2 mutation guard, and the
  p1 hand-value assert all fail on the mutant (observed output "MUTATION KILLED").
- `test_legacy_gate0b_spec_normalisation_golden` — PASSES pre-fix by design:
  legacy normalisation is unchanged by the fixes; the pin guards F5 tightening
  against legacy regressions (exact dict/JSON/sha).

## Verification (observed)

```
python3 -m pytest -q tests/test_a3_steering.py tests/test_activation_patching.py tests/test_anchored_span.py
# 193 passed in 1.94s   (185 pre-existing + 8 new; re-run after stash pop: 193 passed in 1.69s)
python3 -m py_compile experiments/prosody/activation_patching.py tests/test_a3_steering.py  # OK
git diff --stat  # activation_patching.py +169/-16ish, tests/test_a3_steering.py +201; deletions reviewed: only replaced lines
```

## NOT verified

- Worker smoke / GPU hook execution, C9 α=0 bit-equality on device — still owed
  (unchanged from RECEIPT); no GPU, no ssh in this change.
- `main` end-to-end CLI steering run: not re-executed. Evidence is unit-level
  (`preflight_deltas` tests + factory construction with a genuine record plus the
  tampered-record refusals). The RECEIPT's earlier throwaway CLI probe was not rerun.
- F1 (self-asserted provenance / no recomputation of the mean), F3 (partial
  capture-hash cross-check), F6 (float32-vs-live-dtype rounding vs A1 bitwise) —
  untouched, out of scope for this fix set.
- Pre-fix: within multi-subcase tests, only the first failing subcase is proven
  discriminating pre-fix (later subcases masked); missing-key and `"*"` subcases
  noted above already refused pre-fix.
- Builder-side `a3_steering.read_delta_file` key/vector_names equality (see
  residual note above); row extraction from worker captures remains caller-side.
