# Track C A3 machinery — implementation receipt (2026-12-22, implementer → coordinator)

Status: IMPLEMENTED + pure-tested on the development Mac. NOT committed
(coordinator commits), NOT GPU-run, NOT worker-smoked. Results from any
run of this machinery are PROVISIONAL until independent review + worker
smoke (`docs/REVIEW_POLICY.md`, DESIGN_A3 §5/§10.9).

Design authority: `reviews/20261222_a3design/DESIGN_A3.md` §§3–5 with the
coordinator decisions LOCKED 2026-12-22 (delegated window):
(1) minimal Neon-faithful LOPO steering-direction cells C1–C12; **C13
two-span BLOCKED / not implemented**; (2) symbol (CPE segment)
coordinates locked; (3) steering mirrors Gate-0b A1 anchored semantics
(below); (4) raw-mean Delta, no renormalisation, per-pair norms recorded;
(5) §8 thresholds locked (readout not part of this change);
(6) **F6 local integrity gates NOT implemented** — limitation recorded
here and in both module docstrings; every A3 claim must carry it.

## Files changed (only the four owned files)

- `experiments/prosody/activation_patching.py` — opt-in `steering` spec mode.
- `experiments/prosody/a3_steering.py` — NEW pure-numpy LOO Delta builder (no torch).
- `tests/test_a3_steering.py` — NEW pure tests (37 tests).
- `reviews/20261222_a3impl/RECEIPT.md` — this receipt.

No other file edited. No ssh, no GPU, no commit.

## Gate-0b semantics confirmation (decision 3)

Read `reviews/20261221_gate0a/build_gate0b.py`,
`build_falsifier_distant.py`, `build_wrongmod.py` (the Gate-0b runner
specs) and `_blend_prefill` in `activation_patching.py`. Confirmed
implementation semantics of Gate-0b A1: a forward hook on the resolved
`transformer.layers.<N>` block module output; at the single prefill
forward, batch row 0 (conditional row only — the documented KV-bypass
confound is unchanged) at absolute positions `offset + segment_pos`
is blended as `(1-alpha)*live + alpha*donor_row` (alpha=0 returns the
live tensor untouched after geometry validation). Steering implements
the identical hook/blend with `donor = target + sign*Delta`, i.e. the
applied row is `live + alpha*sign*Delta` computed directly on the live
row in the same branch (`_blend_prefill`, `entry["steering"]`).
`tests/test_a3_steering.py::test_steering_row_equals_blend_toward_target_plus_delta`
pins this identity arithmetically for alpha ∈ {0, 0.25, 0.5, 1} and both
signs. What remains NOT verified: that the deployed worker code path
executes the steering branch identically (worker smoke incl. C9
alpha=0 bit-equality is owed before any batch; see NOT-verified).

## What was implemented

### `a3_steering.py` (builder, pure numpy)

- `compute_loo_delta(rows_by_pair, held_out, *, layer, capture_hashes=None,
  coordinate_system="symbol", k=None)`: strict LOO raw means
  `delta_tgt = mean(mod-host)`, `delta_wrong = mean(wrong-host)`,
  `delta_zs = mean(mod-wrong)` over estimator pairs only. The held-out
  pair's values are never read (presence of the key only). Estimator ids
  sorted for determinism. `wrong=None` for *all* estimators → tgt-only
  result (the C10/L0 form); mixed presence refuses (no subset averaging).
  Norms = Frobenius norms of the raw deltas, recorded, never used to
  rescale. Provenance dict: held_out, estimator ids, exact layer name,
  coordinate system, k, dim, capture_hashes (exactly the estimator set
  when supplied; `{}` + `capture_hashes_complete=false` when omitted —
  the runner then refuses the file), vector_names, norms.
- `compute_all_loo_deltas(...)`, `write_delta_file(path, result)`
  (`.npz`: `delta_tgt/delta_wrong/delta_zs` float32 `(k, dim)` +
  `provenance_json`), `read_delta_file(path)`.
- Row extraction from Gate-0b capture `.npz` files (anchored position =
  `prefill_offset__<cond> + anchored segment position`, layer key
  `<layer>_prefill@t0.00__<cond>`) is the offline caller's job and is
  NOT in this module — the builder consumes extracted rows.

### `activation_patching.py` (`steering` mode, opt-in)

Spec (`steering` key; absent = legacy normalised spec byte-identical):

```
"steering": {
  "delta_files": {"<pair_base>": "<delta .npz path>", ...},
  "vectors": ["tgt"],
  "coordinate_system": "symbol",
  "sign": 1
}
```

Validation (fail-closed `SpecError`): `anchored` required (A1/A1D/A2 span
resolution reused unchanged; distant = A1D, so C7/C8 reuse the existing
`segment_distant_span` refusal); exactly one site on an exact
wildcard-free layer; `coordinate_system` must be `"symbol"`; `vectors`
non-empty unique subset of `tgt|wrong|zs` (>1 entry sums them — C6);
`sign` ∈ {1,-1} (C11 uses -1); `delta_files` non-empty `.npz` paths;
`donor_pairing` and `anchored.wrong_modifier` refused with steering
(the wrong contrast enters as vectors, not captures). `donor_captures`
remain required and validated exactly as in Gate-0b.

Delta-file verification (`verify_delta_provenance` /
`validate_delta_capture` / `preflight_deltas`, run at CLI preflight
before any write and per item in the factory; per-item mismatches are
recorded refusals in `patch_failures.jsonl` via `_refuse_item`):
provenance fields required; `held_out_pair_id` must equal the selected
pair; **`estimator_pair_ids` must exclude the held-out pair (LOO leak =
refusal)**; layer must equal the spec site layer; coordinate must be the
locked `symbol`; `k` must equal the anchored spec `k`; `capture_hashes`
must cover exactly the estimator set with 64-char sha256 hex;
requested vectors must exist with shape `(k, dim)` matching provenance
and recomputed norm matching the recorded norm (tol 1e-5 rel).
`delta_files` must cover exactly the selected pairs. Estimator hashes
are cross-checked against the spec's `donor_captures` file hashes for
estimators declared there; others are reported per item/file as
`hash_unverified_pair_ids` (see NOT-verified: capture hash lineage).

Runtime: steering entry per selected pair loads its Delta record,
`combine_delta_vectors` sums `vectors` × `sign`, shape-checked against
the anchored span length and donor dim at entry build, then
`_blend_prefill` applies `live + alpha*Delta` at the resolved target
positions (alpha = site alpha; alpha=0 geometry-validated identity).
Per-site steering provenance (held-out, estimators, layer, coordinate,
file path+sha256, norms, hash verified/unverified lists, vectors, sign)
is recorded in `patch_run.json` items, the marker, the instrument, and
the run record (`steering` summary). Legacy specs/paths unchanged
(136 existing patching tests pass unmodified).

Cell coverage by construction: C1/C2 (tgt, alpha 1/0.5), C3/C4 (wrong),
C5 (zs), C6 (tgt+wrong sum), C7/C8 (A1D distant span, same Delta —
Delta is estimated at the target anchor per DESIGN §3), C9 (alpha 0 =
null spec, bit-identity by the existing alpha=0 early return), C10
(layer `transformer.layers.0`, tgt-only Delta), C11 (sign -1,
target=mod), C12 (anchored k=2, Delta rows `(2, dim)`). **C13 not
implemented (BLOCKED)** — no two-span machinery added.

## Verified (development Mac, pure tests — observed output)

Commands run (each file named explicitly, per repo rules):

```
python3 -m pytest -q tests/test_a3_steering.py          # 37 passed
python3 -m pytest -q tests/test_activation_patching.py  # 136 passed
python3 -m pytest -q tests/test_anchored_span.py        # 12 passed
python3 -m pytest -q tests/test_a3_steering.py tests/test_activation_patching.py tests/test_anchored_span.py
# 185 passed in 2.01s
```

New test names (`tests/test_a3_steering.py`, 37):

- Builder: `test_builder_hand_computed_loo_means_and_norms` (estimators
  p1/p3/p4 → delta_tgt `[2,1,1]` norm √6, delta_wrong `[1,3,1]` norm √11,
  delta_zs `[1,-2,0]` norm √5 = tgt−wrong),
  `test_builder_loo_exclusion_invariance_mutating_held_out` (mutating
  held-out rows changes nothing; mutating an estimator does),
  `test_builder_never_reads_held_out_rows` (NaN/junk held-out entry →
  identical result), `test_builder_k2_layer0_and_tgt_only`,
  `test_builder_refusals` (9 refusal asserts), 
  `test_builder_without_hashes_records_empty_lineage`.
- Arithmetic: `test_alpha_zero_identity_arithmetic`,
  `test_steering_row_equals_blend_toward_target_plus_delta` (×4 alphas ×2 signs),
  `test_steering_row_sign_and_refusals`,
  `test_two_vector_sum_semantics` (incl. `combine_delta_vectors` C6 sum).
- Provenance: `test_provenance_refusal_on_leaked_pair` (leak, held-out
  mismatch, layer, coordinate, missing/empty/extra capture_hashes,
  malformed hash, missing vector/norm, k), 
  `test_validate_delta_capture_roundtrip_and_hash_lineage` (builder→file→runner
  roundtrip; donor-hash cross-check pass+refuse; no-hash file refused),
  `test_validate_delta_capture_leak_and_tampered_norm_refuse`,
  `test_preflight_deltas_coverage_and_happy_path`.
- Spec: `test_spec_steering_c1_c6_examples_validate` (also C9-null, C7-A1D,
  C11 sign−1 forms), `test_spec_steering_refusals` (15 parametrized bad specs),
  `test_legacy_spec_shape_unchanged_without_steering`.
- Reuse/factory/imports: `test_distant_span_refusal_reuse` (existing
  `segment_distant_span` refusal via runner resolver A1D),
  `test_factory_construction_with_steering_delta_records`,
  `test_no_torch_imports_in_a3_modules`.

CLI wiring probe (throwaway script under `$TMPDIR`, not committed;
observed output): with a missing Delta file, `activation_patching.main`
refused at steering preflight — `error: steering Delta preflight failed:
pair 'pairA': steering Delta file not found` — exit 2 and the output
directory was **not** created. With a valid Delta (anchored donor
fixture), preflight passed, `PATCHED.json` was written carrying the
steering summary (`vectors ['tgt']`, held_out `pairA`, estimators
`['pairB']`, norms `{tgt: 3.162…}`, `hash_unverified ['pairB']`), and the
run then failed only at the evaluator-import stage on this Mac
(`ModuleNotFoundError: No module named 'hybrid'` — worker dependency,
unrelated to steering). `py_compile` clean on all three touched `.py`
files. `git diff` deletions in `activation_patching.py` are only the
intentionally extended lines (SPEC_KEYS, factory signature, fields
filter, factory call); no legacy logic removed.

## NOT verified (explicit)

- **Worker smoke**: the steering branch has never executed on a DGX
  (no GPU run). Owed per DESIGN §5: one-entry smoke incl. C9 alpha=0
  bit-equality vs clean (frames + wav hash), prefill assertions, and
  reading the smoke's output files. Exit code 0 is not a pass.
- **Gate-0b semantics beyond source reading**: confirmed from runner
  specs + `_blend_prefill` source (above), but live confirmation that
  the deployed hook consumes the steering edit identically (incl. KV
  reach at L12, batch-row-0-only parity with Gate-0b) awaits the smoke.
- **Capture hash lineage**: estimator capture hashes are verified
  against spec `donor_captures` files only for estimators declared in
  the spec (in a full 15-pair entry that is all estimators except the
  held-out pair's own file, which is correctly absent from its Delta);
  estimators not declared are format/coverage-checked and reported
  `hash_unverified_pair_ids`, not re-derived. The offline builder
  caller must supply true sha256s of the Gate-0b capture files; whether
  stored captures on the worker hash-match Gate-0b lineage (DESIGN
  §10.7) was not checked here.
- Delta row extraction from worker captures (anchored positions per
  pair/condition incl. synthetic wrong-modifier captures, k=1/k=2 and
  L0 tgt rows) — caller-side, not implemented or verified here.
- F6 local integrity gates: **not implemented** (locked limitation).
- Readout/thresholds (§6/§8): unchanged Gate-0b readout assumed; no
  readout code touched. Independent review (OpenCode wrapper) still owed.

## Spec JSON examples (validated by `test_spec_steering_c1_c6_examples_validate`)

Minimal single-pair forms (exactly as tested; production entries expand
both dicts to every selected pair — see below):

Cell C1 (`delta_tgt` @ target, α=1.0, L12):

```json
{
  "schema": "upb-activation-patch/1",
  "name": "a3-c1-dtgt-target-l12-a1.0-host",
  "checkpoint": "/ckpt/TRIM25P-S23@500.pt",
  "donor_checkpoint": "/ckpt/TRIM25P-S23@500.pt",
  "donor_captures": {"pairA": "captures/pairA__capture.npz"},
  "direction": {"target": "host", "donor": "mod"},
  "anchored": {"mode": "A1", "k": 1},
  "steering": {
    "delta_files": {"pairA": "deltas/pairA__delta.npz"},
    "vectors": ["tgt"],
    "coordinate_system": "symbol",
    "sign": 1
  },
  "sites": [{"layer": "transformer.layers.12", "alpha": 1.0}],
  "note": "Track C A3 C1: LOPO delta_tgt at anchored target span, L12 alpha=1.0 (DESIGN_A3)"
}
```

Cell C6 (`delta_tgt + delta_wrong` @ target, α=1.0 each, L12) — identical
except name/note and the two-vector sum flag:

```json
{
  "schema": "upb-activation-patch/1",
  "name": "a3-c6-dtgtplusdwrong-target-l12-a1.0-host",
  "checkpoint": "/ckpt/TRIM25P-S23@500.pt",
  "donor_checkpoint": "/ckpt/TRIM25P-S23@500.pt",
  "donor_captures": {"pairA": "captures/pairA__capture.npz"},
  "direction": {"target": "host", "donor": "mod"},
  "anchored": {"mode": "A1", "k": 1},
  "steering": {
    "delta_files": {"pairA": "deltas/pairA__delta.npz"},
    "vectors": ["tgt", "wrong"],
    "coordinate_system": "symbol",
    "sign": 1
  },
  "sites": [{"layer": "transformer.layers.12", "alpha": 1.0}],
  "note": "Track C A3 C6: LOPO delta_tgt+delta_wrong same-site sum, L12 alpha=1.0 ea. (DESIGN_A3)"
}
```

Production expansion (following `build_gate0b.py` exactly): for the
15-pair PT pool (`pt__10107_11436_000816`, `pt__10250_6390_000016`,
`pt__12249_10229_000212`, `pt__12249_10229_000259`,
`pt__12865_13396_000016`, `pt__2959_2564_000005`, `pt__2959_2564_000020`,
`pt__4367_3648_000117`, `pt__5677_4272_000136`, `pt__5677_4272_000173`,
`pt__5888_4811_000001`, `pt__5888_5270_000002`, `pt__7028_5323_000018`,
`pt__9217_6390_000016`, `pt__9217_6390_000031`):
`checkpoint`/`donor_checkpoint` =
`/home/gabriele/upb-runtime/exp/nc1/SEQSTEP3TRIM25P-S23/train/checkpoint_000500.pt`;
`donor_captures[base]` =
`/home/gabriele/upb-runtime/exp/nc1/PTPREFILL-CAPTURE-GATE0B/<base>__capture.npz`;
`steering.delta_files[base]` = the coordinator-generated LOO Delta path
(one file per held-out base). Other cells differ only as: C2/C4 α=0.5;
C3 vectors `["wrong"]`; C5 vectors `["zs"]`; C7/C8 anchored
`{"mode": "A1D", "k": 1}`; C9 α=0.0; C10 site
`transformer.layers.0` with L0 tgt-only Delta files; C11 direction
`{"target": "mod", "donor": "host"}` with `"sign": -1`; C12 anchored
k=2 with `(2, dim)` Delta files.
Queue command mirrors `build_gate0b.py` per cell:
`activation_patching.py --spec <spec> --checkpoint <CKPT> --panel <PANEL>
--items items_hosts_gate0b.json --out-dir <run> --model-dir ... --evaluator ...
--weights ema` (items = host filenames; C11 = mod filenames).

Offline Delta generation owed by the coordinator-side script (rows
extracted from the Gate-0b host/mod captures + wrong-modifier captures
at anchored positions; hashes = sha256 of each pair's capture file):

```python
from experiments.prosody import a3_steering as a3
all_deltas = a3.compute_all_loo_deltas(rows_by_pair, layer=12,
                                       capture_hashes=sha256_by_pair)
for held_out, res in all_deltas.items():
    a3.write_delta_file(f"<delta_dir>/{held_out}__delta.npz", res)
```

(L0 cells: same with L0 rows, `wrong=None` everywhere, `layer=0`.)


