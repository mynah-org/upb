# Track C mismatched-donor pairing — implementation receipt (2026-12-20)

Purpose: make the Neon #15 Track C specificity falsifier (mismatched-donor cells,
`reviews/20261220_neon15/RECONCILIATION.md` Q1 step 0) runnable, via an explicit
opt-in pairing map in the activation patching tool. Implementation only: no
commit, no deployment, no GPU/worker run, no queue entry. Deployment and the
falsifier entries are the coordinator's job after independent review.

## Files changed (only these)

- `experiments/prosody/activation_patching.py`
- `tests/test_activation_patching.py`
- `reviews/20261220_trackc/RECEIPT.md` (this file)

## Design (as implemented)

New optional spec key `donor_pairing`: `{selected_pair_base: donor_pair_base}`.

- **Absent (default): byte-identical behaviour.** `validate_spec` adds no key to
  the normalised spec (so `spec_sha` of existing specs is unchanged);
  `validate_donor_coverage` keeps its original exact-selected-pairs refusal;
  marker/instrument/run records gain no fields; per-item records keep their
  original shape.
- **Present:** a selected pair B mapped to D != B loads its donor capture from
  `donor_captures[D]`; B's own capture is not required. Required donor keys =
  `{donor_pairing.get(b, b) for b in selected}`; `donor_captures` must cover
  exactly those (extra key refused, missing key refused). Two selected pairs may
  share one donor base (one capture, loaded once, used for both).
- **Mapping keys** must be a subset of the selected bases (stale key -> SpecError).
  **Mapping values** must be pair bases in the full panel pair list
  (`all_pairs` in `restrict_pairs`/`preflight_panel`) — a donor base outside the
  panel is refused. Mapping to self (D == B) is allowed and recorded as identity
  (it stays in the normalised spec and therefore in `spec_sha`).
- **tokens_hash:** for a mismatched donor the expected hash is that of the DONOR
  pair (from the full panel list), not the host pair; mismatch -> the existing
  fail-closed `SpecError`. Unmapped pairs keep the host-pair check unchanged.
  Both checks run at preflight (`preflight_donors`) and again per item inside
  the generate closure (`assert_donor_aligned`), as before.
- **Fail closed without panel context:** any mismatched mapping supplied to
  `preflight_donors`/`make_generate_patched` without `all_pairs` refuses
  (the donor pair/hash cannot be verified). Identity-only pairings do not need
  `all_pairs` (donor pair = the selected pair itself).
- **Provenance (never silent):** when `donor_pairing` is declared, the marker
  (`PATCHED.json`), `instrument.json` and `patch_run.json` carry
  `donor_pairing` (the resolved {selected: donor} map, sorted keys) and
  `donor_pairing_mismatched` (selected bases whose donor != themselves);
  the normalised spec (with the declared map) is embedded as before in the
  marker/result. Per item, `patch_run.json` items and the generate return dict
  carry `donor_base` (the donor base actually used) and `donor_mismatched`;
  `patch_failures.jsonl` records carry the same two fields when the pair is
  identified. `preflight_donors` records are keyed by donor base and carry
  `donor_base`, `used_for_selected`, `mismatched`.
- Every refusal raises `SpecError` with a message naming the offending
  keys/bases, in the existing repo style.

## Code changes

`experiments/prosody/activation_patching.py`:

- Docstring Specification: new `donor_pairing` entry; `donor_captures` line now
  says "exactly the required donor bases"; tokens-hash paragraph now requires
  the DONOR pair's hash.
- `SPEC_KEYS` += `donor_pairing`; `FIELD_DESCRIPTIONS` += `donor_pairing`.
- `validate_spec`: syntax-normalises `donor_pairing` (dict of non-empty strings,
  keys sorted) only when present.
- New `validate_donor_pairing(selected_bases, donor_pairing, all_bases=None)` ->
  resolved map (stale-key / outside-panel / unverifiable-mismatched refusals).
- `validate_donor_coverage(..., donor_pairing=None, all_bases=None)`: None keeps
  the original refusal verbatim; present resolves required donor keys exactly.
- `restrict_pairs(..., donor_pairing=None)`: passes pairing + full-panel bases.
- `preflight_panel`: passes pairing; context gains `donor_pairing` (resolved)
  and `expected_donor_tokens_hash` (per required donor base); the existing
  `expected_tokens_hash` (per selected pair) is unchanged.
- `preflight_donors(spec, selected_pairs, base_dir=None, all_pairs=None)`:
  validates coverage itself, iterates required donor bases, loads
  `donor_captures[D]`, checks D's hash; return keyed by donor base.
- `make_generate_patched(..., all_pairs=None)`: pairing-aware coverage for both
  the spec declarations and `donor_captures_loaded`; per item resolves
  `donor_base`, loads/checks against the donor pair, records provenance
  conditionally (see above).
- `main`: passes `all_pairs=panel_ctx["pairs"]` to `preflight_donors` and
  `make_generate_patched`; adds `donor_pairing`/`donor_pairing_mismatched` to
  marker extra, instrument and run record only when declared; `--items` help
  updated to say donor_captures must cover the required donor bases.

Backward compatibility: all signature changes are trailing optional kwargs;
existing two-argument calls keep working with unchanged semantics.

## Tests

`tests/test_activation_patching.py`: five new `donor_pairing` syntax-refusal
cases in `test_spec_refusals`, a `_pair_b` helper, and seven new pure tests:

1. `test_donor_pairing_mismatched_resolves_donor_from_mapped_base` — mismatched
   spec validates, resolves {pairB -> pairA}, preflight loads only pairA's donor
   and checks pairA's hash (asserted != pairB's), factory constructs with
   `all_pairs` and refuses without it.
2. `test_without_donor_pairing_mismatched_donor_captures_still_refused` —
   existing exact-coverage refusal preserved; normalised spec has no
   `donor_pairing` key.
3. `test_donor_pairing_stale_key_refused`
4. `test_donor_pairing_donor_base_not_in_panel_refused`
5. `test_donor_pairing_donor_tokens_hash_mismatch_refused` — donor file carrying
   the host pair's hash is refused (expected hash is the donor pair's).
6. `test_donor_pairing_extra_donor_capture_key_refused`
7. `test_donor_pairing_identity_mapping_recorded` — identity stays in the
   normalised spec/`spec_sha`, resolves as identity, `mismatched` is False,
   embedded in patched result and marker.

Command (development machine, pure tests only):

```
python3 -m pytest -q tests/test_activation_patching.py
```

Verbatim result:

```
........................................................................ [ 61%]
..............................................                           [100%]
118 passed in 0.48s
```

No existing assertion was weakened; the only edit to pre-existing tests is five
additional parametrize cases. `python3 -m py_compile` on the tool also passes.
numpy was present on this machine, so the suite ran in full.

## NOT verified

- **No GPU/worker run.** The patched-generation path with a mismatched donor
  (hook blending using another pair's capture, frame counts of the donor pair
  vs the live host run, EOS behaviour) is unexercised; per the module docstring
  the GPU path is smoke-validated only, and the coordinator runs ONE smoke
  entry first and reads its output files.
- **No independent review yet** (binding per `docs/REVIEW_POLICY.md`): this
  change is PROVISIONAL until reviewed; results from it are not authoritative.
- **Not deployed** to either worker (no SHA-pinned deployment, no symmetric
  deployment); **no falsifier queue entries created**; **not committed**.
- Per-item provenance fields (`donor_base`/`donor_mismatched` in
  `patch_run.json` items, generate return, `patch_failures.jsonl`) are set
  inside the torch generate closure and are covered only by construction-time
  and preflight tests here — they need the worker smoke to confirm end-to-end.
- Interaction of a mismatched donor's frame count with `frame_range`
  donor-exhaustion refusals is unchanged logic but unexercised for mismatched
  pairs (donor frame counts now come from a different pair's capture).
