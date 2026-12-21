# Track C A3 offline Delta builder — implementation receipt (2026-12-22)

Status: IMPLEMENTED + pure-tested on the development Mac. NOT committed, no
ssh, no GPU. This script closes the caller-side extraction gap flagged as
F1 in `reviews/20261222_a3review/a3review.md` (extraction was documented as
the offline caller's job; no extraction script existed in tree).

Design authority: `reviews/20261222_a3design/DESIGN_A3.md` sections 2-3,
locked symbol (CPE segment) coordinates, k=1 primary.

## Files (only the three owned files created)

- `experiments/prosody/a3_build_deltas.py` — NEW pure-numpy CLI builder.
- `tests/test_a3_build_deltas.py` — NEW pure tests (6).
- `reviews/20261222_a3impl/BUILDER_RECEIPT.md` — this receipt.

No other file edited (`activation_patching.py` / `a3_steering.py` imported,
never modified; their working-tree modifications predate this task).

## What the script does

```
a3_build_deltas.py --panel PANEL.jsonl --captures-root DIR \
  --wrongmod-captures DIR_OR_MANIFEST --out-dir DIR [--k 1] [--layers 12] [--layers 0,12]
```

1. Discovers host/mod pairs from the panel (pair_id groups, then
   `__base`/`__replace*` suffix groups — mirroring
   `activation_capture.select_pairs` precedence and base derivation;
   per-group problems are recorded, not raised away).
2. Wrong-modifier discovery: a captures DIR (derive
   `base -> base__wrongmod` from `<synth>__capture.npz` filenames), or a
   manifest JSON / a DIR holding only `wrongmod_manifest.json` (use its
   `built` list `{base, synth_base}`; captures expected beside the manifest
   unless an entry names an explicit capture path).
3. Per pair: sha256 the host/mod capture, verify stored `tokens_hash`
   against the panel pair, read capture-stored `segments__host/mod`,
   classify with `anchored_span.classify_pair`, resolve the A1 suffix span
   (segment positions), extract prefill rows at `offset + pos` per
   condition/layer. Wrong rows are resolved in the wrongmod capture's own
   `segments__mod` coordinates against the same host segments (cross-checked
   equal), mirroring the runner's wrong-modifier mode.
4. Qualification (DESIGN section 2): single-diff substitution geometry,
   suffix >= k, polarity (host/mod diff symbols share a base after stripping
   combining marks), complete captures (file, tokens_hash, extras, prefill
   keys at every requested layer, rows == offset+nseg+1, finite). Failures
   are a counted missing-sample stratum with reasons AND receipt refusals
   (nonzero exit); qualifying pairs still complete. Cap-frame (section 2.7)
   is generation-side and is NOT checked offline.
5. Estimator universe = qualifying pairs (global across requested layers).
   Below 12 the files are still written and the receipt flags
   `below_floor: true` (the batch decision stays the coordinator's).
   Fewer than 2 qualifying pairs: refusal, no Delta files.
6. Per layer: wrong rows for ALL universe pairs -> full form
   (tgt+wrong+zs); for NONE -> tgt-only (the L0 form); mixed -> that layer
   refused (a3_steering subset-averaging refusal semantics). Deltas via
   `a3_steering.compute_all_loo_deltas`; one
   `delta_<pair>_L<layer>.npz` per held-out pair via `write_delta_file`.
   Provenance `capture_hashes` = actual sha256 of each estimator's
   host/mod pair-capture file, exactly the estimator set (held-out absent);
   wrong-modifier file sha256s are recorded in the build receipt.
7. `build_receipt.json`: panel path+sha256, captures-root and wrongmod
   dir listings with per-file sha256, mapping + manifest sha, params,
   per-pair verdict/diff/positions (segment and absolute rows per layer),
   polarity, capture hashes, qualification reasons, estimator universe,
   BELOW_FLOOR flag, per-layer form + per-file norms/sha256, refusals.
8. Fail-closed exits: 0 = no refusals; 1 = any refusal (missing/malformed
   capture, schema/tokens/offset mismatch, position refusal, mixed-wrong
   layer, insufficient universe) with deltas for the qualifying universe
   still written and refused pairs getting no files; 2 = panel unreadable.

Parity by construction where importable: `resolve_anchored_span`,
`offset_from_extra`, `prefill_donor_key_for_layer`, `validate_donor_matrix`
are imported from `activation_patching` (tonight's working-tree version);
the fallback dispatches `anchored_span` directly, which is where the runner
delegates. Builder output is verified against the runner contract in tests
(`activation_patching.validate_delta_capture`).

## Schema facts relied on (file:line)

- Prefill capture keys `<layer>_prefill@t0.00__<cond>`:
  `experiments/prosody/activation_patching.py:1212-1225` (key builder),
  written at `experiments/prosody/activation_capture.py:1500-1503`.
- Extras `prefill_offset__<cond>` / `segments__<cond>` stored per condition:
  `activation_capture.py:1439-1442`; row-count invariant
  offset+nseg+1 at `activation_capture.py:1428-1430`, rechecked runner-side
  at `activation_patching.py:1411-1416` and `:2183-2186`.
- Donor absolute row = `donor_offset + donor_position`:
  `activation_patching.py:1946` (target side `:1944-1945`); donor segment
  equality assert `:2179-2182`; positions-in-range `:2187-2191`.
- A1 resolution dispatch (INSERTION_2TOK vs SUBSTITUTION_SPAN):
  `activation_patching.py:666-710`; `anchored_span.py:118-126`
  (`segment_suffix_span`), `:101-115` (`substitution_span` width-1 assert),
  `:41-59` (`classify_pair`).
- `tokens_hash` payload (host words, `--mod--`, mod words):
  `activation_capture.py:326-347`; runner fail-closed assert
  `activation_patching.py:1314-1325`.
- Pair bases from panel filenames: `activation_capture.py:497-524`;
  Gate-0b donor path `<CAP_OUT>/<base>__capture.npz`:
  `reviews/20261221_gate0a/build_gate0b.py:32,60`.
- Capture filename sanitisation `_safe_name`: `activation_capture.py:948-950`.
- Wrongmod layout: synth base `<base>__wrongmod`, manifest
  `{built:[{base,synth_base,rule}], skipped}` written at
  `reviews/20261221_gate0a/build_wrongmod.py:72,99-104`, captures at
  `:91,121`; runner wrong-modifier donor resolution from capture segments:
  `activation_patching.py:619-633`, used at `:2132-2139`.
- Delta builder semantics reused unchanged: mixed-wrong refusal and
  tgt-only form `experiments/prosody/a3_steering.py:194-207`, estimator-set
  hash semantics `:107-124`, provenance shape `:213-226`,
  `compute_all_loo_deltas` `:234-242`, `write_delta_file` `:245-257`.
- Runner provenance requires `capture_hashes` == estimator set:
  `activation_patching.py:976-982` (hence the host/mod file sha in that
  slot; wrongmod shas live in the build receipt).

## Test evidence (development Mac, observed)

```
python3 -m pytest -q tests/test_a3_build_deltas.py tests/test_a3_steering.py
# 51 passed in 0.47s   (6 new builder tests + 45 steering tests; no regression)
python3 -m py_compile experiments/prosody/a3_build_deltas.py   # clean
python3 experiments/prosody/a3_build_deltas.py --help          # CLI renders
```

New tests (`tests/test_a3_build_deltas.py`), fixtures schema-faithful
(keys/extras/tokens_hash as above; distinct per-condition offsets 5/7/3,
identifiable row values, hand-computed oracles):

- `test_correct_extraction_loo_and_hashes`: anchored rows at offset+segpos
  per condition; hand-computed tgt/wrong/zs means per held-out; provenance
  estimator lists exclude held-out; `capture_hashes` equal actual file
  sha256s; panel/listing shas in receipt; runner
  `validate_delta_capture` accepts every file; BELOW_FLOOR flagged at N=3.
- `test_loo_exclusion_mutating_held_out_changes_nothing`: mutating pairA's
  anchored mod row leaves pairA's delta bit-identical, changes pairB's.
- `test_missing_capture_refusal`: nonzero exit, refusal kind
  `missing_capture`, no delta file for the refused pair, others complete
  with the reduced universe.
- `test_qualification_exclusion_counted`: diff at last segment (suffix
  refusal) excluded with reason, counted in receipt, others complete.
- `test_tgt_only_layer_without_wrong_captures`: `--layers 0,12` with
  wrongmod captures at L12 only -> L0 files tgt-only, L12 full.
- `test_wrongmod_manifest_form`: manifest-path argument form resolves the
  mapping and hashes the manifest into the receipt.

One fixture defect was caught and fixed during development (last-segment
pair failed polarity before suffix); builder behaviour was correct.

## NOT verified (precise)

- **Real worker captures**: layout assumed flat `<base>__capture.npz` in
  `--captures-root` and `<base>__wrongmod__capture.npz` in the wrongmod dir
  (per `build_gate0b.py:60` / `build_wrongmod.py:121` on the worker paths).
  No worker access from this Mac; no real capture was read, hashed, or
  checked against Gate-0b lineage (DESIGN section 10.7 stays open).
- **Position parity on real captures**: parity is by imported runner
  helpers + synthetic tests only. Owed smoke: run the builder on worker
  captures and compare receipt absolute rows against a Gate-0b/A3
  `patch_run.json` `applied_prefill_positions` for the same pairs/layers.
- **Stored segments vs recomputed**: the runner recomputes CPE symbols from
  panel IPA under the live encoder and asserts equality with stored
  `segments__*`; the offline builder cannot recompute segmentation (no
  encoder config) and trusts the stored lists, cross-checking only
  host-segments equality between host/mod and wrongmod captures.
- **Wrongmod `tokens_hash`**: not recomputable offline (needs the synthetic
  panel's whitespace IPAs; no CLI arg for it). Builder checks presence only
  for wrongmod captures, full equality for host/mod captures.
- **Wrongmod manifest exact form in production**: supported forms are the
  `build_wrongmod.py` manifest (`built` list, no capture paths — captures
  must then sit beside the manifest; in the production layout the manifest
  and `CAP_OUT` differ, so pass the captures DIR) and DIR filename scan.
  If the deployed manifest carries different keys, DIR scan is the fallback.
- **Mixed-wrong layer semantics**: a layer with wrong rows for some but not
  all universe pairs is refused outright (no files that layer), per
  a3_steering semantics; the alternative (silent tgt-only downgrade) was
  rejected as less fail-closed. Coordinator may revisit.
- **Provenance wrongmod hashes**: `capture_hashes` holds the host/mod file
  sha (runner donor cross-check compatibility); wrongmod shas are in
  `build_receipt.json` only, not in Delta provenance.
- **k > 2**: builder accepts any k >= 1; the runner anchored spec allows
  only 1|2, so k>2 files would refuse at runner preflight.
- **Cap-frame stratum (DESIGN 2.7)** and distant-span availability (2.4):
  not evaluated offline (generation-side quantities); receipt counts only
  the offline-checkable qualification criteria.
- Tonight's concurrent `activation_patching.py` edits: builder imports its
  helpers from the current working tree; if those helpers are renamed, the
  `anchored_span` fallback engages (same underlying math) but the
  import-parity guarantee weakens to dispatch parity.
