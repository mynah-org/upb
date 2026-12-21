# Independent review: Track C A3 steering machinery (read-only)

You are reviewing an uncommitted-to-production change at the exported
tree in this workspace. Read the actual source and tests; do not trust
the receipt's claims. This is a read-only review: do not edit, run
anything, or launch jobs.

Scope (changed/added files):
- experiments/prosody/activation_patching.py (new opt-in `steering`
  spec mode; diff is additive, legacy specs claimed byte-identical)
- experiments/prosody/a3_steering.py (NEW pure-numpy LOO Delta builder)
- tests/test_a3_steering.py (NEW, 37 tests)
Authority: reviews/20261222_a3design/DESIGN_A3.md sections 3 and 5;
implementation receipt: reviews/20261222_a3impl/RECEIPT.md.

Locked coordinator decisions under test: (1) Neon-faithful LOPO
steering primary cells; C13 two-span NOT implemented (blocked);
(2) symbol/CPE-segment coordinates locked; (3) steering mirrors
Gate-0b A1 anchored blend semantics (verify against _blend_prefill
and the Gate-0b runner specs in reviews/20261221_gate0a/);
(4) raw-mean Delta, no renormalisation, norms recorded;
(5) Delta provenance fail-closed (held-out excluded from estimators,
exact layer, coordinates, k, capture hashes).

Review questions:
1. LOO correctness: can the held-out pair's values leak into its own
   Delta by any path (builder, file format, runner preflight, per-item
   application)? Check sorted-determinism and key handling.
2. Provenance fail-closedness: enumerate every field check; find a
   Delta file/spec combination that passes verification but is wrong
   (wrong layer, wrong k/shape, estimator includes held-out, stale
   hashes, vector-name mismatch, sign/asymmetry errors).
3. Steering arithmetic: is live + alpha*sign*Delta identical to the
   A1 blend toward target+sign*Delta in ALL branches (including
   alpha=0 returning live untouched, k=2 rows, C6 two-vector sum)?
   Any dtype/device/shape hazard in the worker hook path?
4. Legacy regression risk: can an old spec without `steering` change
   behaviour or normalised shape? Check SPEC_KEYS/validate_spec paths.
5. Test adequacy: which failure modes would tests/test_a3_steering.py
   miss? Name concrete mutations of the new code that survive the
   suite (a surviving mutation is a missing test).
6. Spec validation holes: unknown keys, wildcard layers, donor_pairing
   or wrong_modifier combinations, vectors list abuse.

Output: verdict (PASS / PASS WITH FINDINGS / FAIL), findings ranked by
severity with file:line references, each classified as confirmed by
reading code vs hypothesis. State explicitly what you did NOT verify.
