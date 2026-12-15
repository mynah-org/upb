**PASS**

### Verification Summary
1. **Explicit, fail-closed sparse exception (`input_mutation_counts`)**:
   - `iter_events()` permits absence of `SPARSE_COUNTER_FIELD` (`"input_mutation_counts"`) **only** when `row.get("route_status") == "NO_MIT_TABLE"`; any other status (including routed statuses or malformed/missing statuses) raises `ValueError`.
   - If `input_mutation_counts` *is* present on a `NO_MIT_TABLE` row, it still goes through `iter_counter()` and fails closed on `None`, non-dict values, bad keys, or invalid amounts.
   - `main()` surfaces the exception explicitly under `sparse_counter_field_policy` (`field`, `absent_only_allowed_for_route_status`, and `absent_rows_by_status`) rather than silently treating absence as zero.

2. **Required counter & schema validation**:
   - `COUNTER_FIELDS` (`fallback_counts`, `cleanup_counts`, `control_cleanup_counts`) are unconditionally required and validated on every row—including `NO_MIT_TABLE` and clean rows—rejecting non-dict values, empty/untrimmed/non-string keys, booleans, floats, strings, `None`, and negative integers (even when a key's value is `0`/falsy).
   - `main()` fails closed on non-UTF-8 input, duplicate JSON keys, non-finite constants (`NaN`/`Infinity`), non-object rows, empty sidecars, missing/untrimmed `language`/`route_status`/`filename`, and missing/empty/non-dict `word_alignment` on `WORD_ALIGNMENT_MISMATCH` rows.
   - Unknown counter keys are preserved explicitly as `unknown:<field>:<key>`, and `UNSAFE_TRANSFORM` rows without nonzero events are reported explicitly as `NO_RECORDED_REASON`.

3. **Adequacy of `main()` and tests**:
   - Output is bound to `sidecar_sha256`, marked `provisional: True`, `authoritative: False`, `diagnostic_only: True`, serialized deterministically with `sort_keys=True, allow_nan=False`, and keeps row counts separate from event counts.
   - [test_audit_mit_unsafe_rows.py](file:///Users/gabrielemastrapasqua/source/personal/upb/tests/test_audit_mit_unsafe_rows.py) covers unknown event keys, malformed amounts/objects, provisional metadata + SHA-256 binding, empty sidecars, missing required counters, cross-status event reporting, duplicate/non-finite JSON rejection, alignment object validation, and the `NO_MIT_TABLE`-only sparse `input_mutation_counts` rule.

### Non-blocking observations
- Optional test additions (behavior is already enforced in [audit_mit_unsafe_rows.py](file:///Users/gabrielemastrapasqua/source/personal/upb/experiments/prosody/audit_mit_unsafe_rows.py)): a `NO_MIT_TABLE` row with `input_mutation_counts: None` (malformed when present) and a `NO_MIT_TABLE` row missing one of `COUNTER_FIELDS`.
- `control_cleanup_counts` is validated, included in `row_reasons`, and aggregated under `event_counts_by_status`, though not duplicated as a top-level `unsafe_control_cleanup_event_counts` key alongside the other three `unsafe_*_event_counts` summaries.

### Not verified
- Read-only static review of the provided file contents only; no files were modified and `pytest` was not executed per your instructions.
