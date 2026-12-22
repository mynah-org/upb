Reviewing the A2 steering acceptance — tracing every downstream consumer and checking the test pins.

No other A2 refusal found in the steering path so far — now verifying span resolution and live-row application.

## Verdict: PASS WITH FINDINGS

The A2 acceptance is functionally complete on the public `validate_spec` path, and no other A2 refusal exists downstream in `activation_patching.py`. Findings below are test-coverage and documentation/residual-trust issues, not blockers for the sec.68 smoke.

### Answers to the review questions

**1. Downstream completeness/safety — OK (by inspection).**
- Span resolution: `resolve_anchored_span` accepts A2 (`activation_patching.py:703`); the CPE substitution branch returns the differing segment `((d,), (d,))` (`:729-730`), the insertion branch delegates to `a2_span` (`:720`). Caller direction-swap is position-symmetric for A2 (`:2282-2293`).
- Delta application: per-item construction requires combined delta rows == `len(target_positions)` (`:2370-2375`), and the live hook re-checks `delta_t.shape[0] == len(abs_t)` before applying row-wise at the anchored position (`:2106-2113`). For A2 both are length 1. Alpha-0 (A2-C9) returns the live tensor unchanged before the steering branch (`:2098-2099`), preserving bit-identity; shape is still enforced earlier at entry construction.
- Provenance: `preflight_deltas` passes `k=spec["anchored"]["k"]` (=1 for A2) into capture verification (`:1270`), enforced in `verify_delta_provenance` (`:980-984`) and shape `(k, dim)` (`:1124-1126`); factory-loaded records re-verify with the same k (`:1946-1950`, `:1202`), as does the non-loaded per-item path (`:2359`). Anchored donor validation (`:1504`, `:1542`) and summaries/site records (`:1289`, `:2529`) branch only on `anchored` being present, not on mode. A full-text search for `A2` in the file shows no other guard.

**2. Locked-cell guarantees for existing A1 specs — not weakened.**
The change is confined to the A2 conditional at `activation_patching.py:448-453`. A1/A1D skip it; exactly-one-site (`:454`), exact-layer regex (`:458`), symbol lock (`:463`), vector whitelist `STEERING_VECTOR_SETS` (`:477`, unchanged at `:301`), sign and delta-file rules are untouched, as are the `donor_pairing`/`wrong_modifier` refusals (`:597-603`). Normalised anchored/steering dict construction (`:590`, `:496-497`) is unchanged, so existing A1 normalised specs remain byte-identical. Sec.68 cells reuse existing vector forms (tgt/wrong singles; alpha via site), requiring no whitelist expansion.

**3. Test adequacy — partial (see Findings 1–2).** Acceptance k=1 (`test_a3_steering.py:561-562`), refusal k=2 (`:563-564`) and A1/A1D mode acceptance (`:565-567`) are pinned at `validate_spec` level only.

**4. Doc consistency — mostly OK (see Finding 4).** `_normalise_steering` docstring (`activation_patching.py:433-439`) and FIELD_DESCRIPTIONS steering text (`:315`) both state the sec.68 A2 admission accurately.

### Findings

1. **Low — defensive A2 k-check is unpinned; mutation survives the changed test.** `test_a3_steering.py:563-564` matches `"A2 has no k"`, which is the *upstream anchored normaliser* message (`activation_patching.py:586`), raised before `_normalise_steering` is called (`:604`). Deleting/weakening the defence-in-depth check at `:448-453` would leave the changed test green. Current code is correct for direct calls with k=2 (raises at `:453`), and the public path is independently safe via `:585-586`, so this is a coverage gap, not a live bypass. Minor: the direct check uses `!= 1`, so `k=True`/`k=1.0` would pass it (`True == 1`); `validate_spec` rejects bool at `:583` (float 1.0 acceptance is pre-existing).

2. **Low — changed test is syntax-only; no A2 downstream pin.** `test_a3_steering.py:557-567` exercises neither `resolve_anchored_span` for A2, `preflight_deltas` with an A2 k=1 delta, factory construction with an A2 spec, nor the delta-rows-vs-span-length check. Those paths are covered for A1 by pre-existing tests (e.g. factory `:491-508`, preflight `:380-395`) and are mode-agnostic in code, but a future A2-specific downstream guard would not be caught. Relatedly, the A1/A1D loop (`:565-567`) asserts only `mode`, not k or the steering block; full A1/A1D pins exist elsewhere (`:404`, `:415`).

3. **Low (pre-existing pattern, amplified) — delta provenance carries no anchored mode.** `DELTA_PROVENANCE_FIELDS` (`activation_patching.py:303-305`) records layer/coordinate/k/dim/hashes but not site mode or row semantics, so a k=1 A1-suffix delta file supplied in an A2 spec would pass all runner checks and be applied at the segment row. This mirrors the pre-existing A1/A1D situation; sec.68 relies on the external builder (`SEC68.md:22-24`, `--mode A2`) and spec declaration, which the runner cannot verify.

4. **Nit — documentation enumeration incomplete.** The module docstring (`activation_patching.py:142`) says "any mode: A1 target / A1D distant spans", omitting A2/sec.68 (not false, but incomplete next to `:315` and `:434-436`). FIELD_DESCRIPTIONS steering text (`:315`) also does not state "A2 ⇒ k=1" explicitly; that constraint lives only in the normaliser error/docstring.

### Could not verify

- No execution was performed (read-only review; workspace lacks the `experiments.prosody` package layout, `anchored_span`/`a3_steering` siblings, torch/GPU worker), so pytest, the A2-C9 smoke bit-equality (`SEC68.md:29-30`), and `symbol`-coordinate resolution against real captures were not run.
- `anchored_span.a2_span`/`substitution_span` semantics (`activation_patching.py:705-730`) and the `a3_build_deltas --mode A2` builder/provenance stamping (`SEC68.md:23`) are outside this workspace; insertion-branch A2 length is therefore unverified, though downstream shape checks fail closed rather than misapply.
- No base version/diff was available, so "only this change" was assessed from the current snapshot's internal consistency, not a diff audit.