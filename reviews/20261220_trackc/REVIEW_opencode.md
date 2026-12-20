Independent read-only review — inspecting new vs HEAD source, diff, tests and design docs for byte-identity and fail-closed gaps.

Loaded the diff and both versions — now tracing every absent-key path through preflight, the generate closure, and main to check for silent fallbacks.

# Independent review — `donor_pairing` (Track C mismatched-donor)

Read in full: new `experiments/prosody/activation_patching.py`, `activation_patching_HEAD.txt`, `CHANGE.diff`, `tests/test_activation_patching.py`, `reviews/20261220_trackc/RECEIPT.md`, `reviews/20261220_neon15/RECONCILIATION.md` Q1. No files edited, no tests executed (read-only tools only).

---

## BLOCKING

### B1. Absent-key `instrument.json` is not byte-identical — unconditional `FIELD_DESCRIPTIONS` addition
- New `FIELD_DESCRIPTIONS["donor_pairing"]` at `activation_patching.py:269` is unconditional, and instrument embeds the whole dict at `:1648` (`"fields": FIELD_DESCRIPTIONS`; HEAD equivalent `:1475` with HEAD dict `:246-256` lacking the key).
- Therefore an absent-key run's instrument record gains a nested field, contradicting the receipt claim “marker/instrument/run records gain no fields” (`RECEIPT.md:19-23`) and the binding absent = byte-identical requirement, *modulo the unavoidable launcher/script sha*.
- Impact is metadata-only (no effect on patching math, spec sha, or results), and the fix is trivial: emit the `donor_pairing` field description in `instrument["fields"]` only when `pairing_present`, or formally amend the byte-identity claim with coordinator acceptance. Must be resolved before relying on a byte-identity gate.

No other BLOCKING defect was found in the application/coverage logic itself (see Q2/Q3 below).

---

## NON-BLOCKING

### N1. Q1 — Absent path: spec/sha/file records mostly identical, with API-shape exceptions
Correct and verified by inspection:
- `validate_spec` adds `donor_pairing` only `if "donor_pairing" in spec` (`:438-451`), so absent normalised spec and `spec_sha` (`:459-461`) are unchanged. Test at `tests:638` asserts key absence.
- `validate_donor_coverage(..., donor_pairing=None)` keeps the original refusal/message verbatim (`:807-814`; HEAD `:729-736`).
- `main` adds marker/instrument/run pairing fields only under `pairing_present` (`:1620-1622`, `:1640-1641`, `:1715-1717`), so absent `PATCHED.json`, `patch_run.json` (top-level and per-item), and `results.patched.json` shapes are unchanged. Per-item/failure provenance fields are likewise conditional on `pairing is not None` (`:1313`, `:1451`, `:1482`).

Deviations without the key (additive/ordering, no key-access breakage):
- `preflight_panel` return always gains `donor_pairing` and `expected_donor_tokens_hash` (`:882-884`).
- `preflight_donors` records always gain `donor_base`, `used_for_selected`, `mismatched` (`:965-968`), and iteration is now sorted donor bases (`:944`) instead of selected-pair order (HEAD `:832`). Main’s file records sort donors anyway (`:1616`, `:1646`), so files are unaffected; in-memory dict order/equality consumers would see a change.
- `--items` help text changed (`:1533-1534`).

Literal “byte-identical behaviour” is therefore overstated for API returns, even though normalised spec, `spec_sha`, marker/run/patched-result records are identical absent B1.

### N2. Q1/Q5 — `preflight_donors` standalone tightening in absent path
HEAD `preflight_donors` looped selected pairs and raised `KeyError` on a missing `donor_captures` entry, ignoring extras (HEAD `:832-834`). New version validates coverage upfront (`:937-938`), so direct callers bypassing `restrict_pairs`/`preflight_panel` now get `SpecError` for missing/extra and extra keys are refused. Fail-closed improvement; main already refused these via `preflight_panel`. Only callers catching specifically `KeyError`, or relying on ignored extras, break.

### N3. Q2 — Fail-closed completeness: no silent host fallback found in inspected paths
Verified for each enumerated input:

| Case | Evidence |
|---|---|
| Stale mapping key | `validate_donor_pairing` stale check `:777-781`; invoked via coverage/preflight_panel/preflight_donors/make_generate |
| Donor base outside panel | `:791-796` (`resolved.values() - panel_bases`); also `donor_pair is None` refusal in `preflight_donors:946-949` and generate `:1332-1336` |
| Missing/extra `donor_captures` | Required = `{resolved.values()}`; missing+extra both reported `:815-822` |
| `tokens_hash` donor vs host | Preflight checks `expected_tokens_hash(donor_pair)` `:959-960`; per-item checks `expected_tokens_hash(donor_pair)` `:1341-1342`, never the host pair object |
| Mismatched mapping without panel context | `:784-789` refuses when `all_bases is None` and any `d != b`; both `preflight_donors` (`:937-940`, before the selected-pair fallback at `:941-942`) and `make_generate_patched` (`:1124-1126`) call it before use |
| Shared donor base | Required set dedupes (`:816`, `:944`); one capture loaded once, `used_for_selected` lists both (`:945`, `:967`) |
| Identity mapping | Allowed, resolved as identity (`:782-783`), retained in normalised spec/sha (`:438-451`) |

No capture access uses a host-pair fallback: per-item load is direct-index `loaded[donor_base]` / `spec["donor_captures"][donor_base]` (`:1338-1340`) and preflight `spec["donor_captures"][donor_base]` (`:950`); missing keys raise/refuse rather than defaulting. The only `.get(b, b)` default (`:782`) is the designed partial-map identity for *unmapped* selected pairs, and the resolved full map is recorded in main-path artefacts.

Residual caller-inconsistency note (not reachable via `main`, where selected ⊂ all from one `select_pairs` call): `pair_by_base.update(selected_pairs)` (`:941-942`, `:1127-1128`) lets a caller-supplied selected-pair object shadow a same-base `all_pairs` object for hash computation. Fail-closed in normal use; not a silent host fallback.

### N4. Q3 — Provenance in the `main` path is complete; two narrow silent-ish edges
Present-key `main` path traceability:
- Marker (written before generation, `:1623`): embedded declared spec + sha (`:977-978`), plus resolved `donor_pairing`/`donor_pairing_mismatched` extra (`:1620-1622`), donor captures keyed by donor base (`:1614-1616`).
- Instrument: specification/sha (`:1634-1635`), resolved pairing/mismatched (`:1640-1641`), donor-keyed captures (`:1643-1646`), written before generation (`:1654-1655`) and retained on update (`:1723-1726`).
- Run record: top-level pairing/mismatched (`:1715-1717`) and per-item `donor_base`/`donor_mismatched` via `run_sink` (`:1490-1495` → `:1714`), written before crash re-raise (`:1721-1732`).
- `results.patched.json`: `patch.specification` (declared) and `patch.run` copy incl. pairing/items via `finalize` after `:1715` (`:1012-1013`, `:1718`).
- Failures: `_refuse_item` (`:1313-1316`) and `PatchRefusalError` handler (`:1451-1454`) add donor fields when the pair is identified.

Edges (no mismatched *application* is silent):
- Unidentifiable-row refusal (`:1322-1324`) has `pair is None`, so its failure record lacks donor fields — but no donor was applied.
- Parity items in a pairing run get `donor_base=None`, `donor_mismatched=False` (`:1485-1493`, ctx is `None`); `mode="parity"` distinguishes them, but a consumer filtering only on `donor_mismatched` would be misled.
- Standalone helpers `marker_body`/`build_patched_result` embed only the *declared* map (`:977`, `:1012`); resolved map/mismatched list are added only by `main`. Direct API users must add them via `extra`/`run_record` themselves.
- `preflight_donors`’ `used_for_selected`/`mismatched` are not copied into marker/instrument (subset extraction `:1614`, `:1643`), but are derivable from the recorded resolved map.

### N5. Q4 — Test discrimination: pure-layer strong, closure/main untested
Seven new tests (`tests:606-717`) plus five syntax cases (`tests:133-134`):

- **Test 1 mismatched resolves (`:606-630`)**: discriminates `preflight_panel` resolved map + `expected_donor_tokens_hash` (`:616-617`), `preflight_donors` donor-only loading, donor-pair hash, `used_for_selected`/`mismatched` (`:620-623`), and `make_generate` *construction* with/without `all_pairs` (`:624-630`). **Would pass despite a defect in the generate closure**: `gen` is never called (only `callable(gen)` `:627`), so a host fallback at `:1338/:1340` or host-hash at `:1341`, or broken per-item fields `:1482-1493`, would not be caught. Also does not test `preflight_donors` without `all_pairs`.
- **Test 2 absent still refused (`:633-643`)**: discriminates missing-coverage preservation and absent key in normalised spec. Does not pin a golden `spec_sha`, marker/instrument/run shapes — which is why B1/N1 pass the suite. Extra-key absent behaviour is covered only by pre-existing direct test (`tests:348-353`).
- **Test 3 stale (`:646-653`)**: discriminates shared stale check — if ignored, direct call returns a map and panel raises “missing”, failing the `match="stale"` assertions. Does not exercise stale via `make_generate`/`preflight_donors` callers specifically.
- **Test 4 outside panel (`:656-667`)**: discriminates outside-panel refusal in `preflight_panel`, direct pairing, and `make_generate` construction (message-sensitive; removing the check changes messages/raises). Does not call `preflight_donors` for this case.
- **Test 5 donor hash mismatch (`:670-678`)**: discriminates preflight checking the shared donor capture against donor pair A when it carries B’s hash. **Weakness**: donor A is also an identity-selected pair in this setup, so a hypothetical “skip hash check for mismatched uses, keep for identity uses” defect would still raise via the identity use and pass this test. The positive counterpart Test 1 does catch a per-host hash check in preflight (A-capture would fail against B), and neither test exercises the per-item hash check at `:1341`. The isolating case — `selected=[pairB]`, `pairB→pairA` with A *not* selected, positive and negative — is missing, and that topology (donor not selected) is entirely untested despite being handled by inspection at `:878`, `:941-960`, `:1127-1342`.
- **Test 6 extra capture (`:681-691`)**: discriminates extra-key acceptance via `preflight_panel` and direct coverage. Does not test extra keys in `donor_captures_loaded` or `preflight_donors` callers.
- **Test 7 identity (`:694-717`)**: discriminates dropping declared identity from spec/sha, resolved identity at panel/preflight, `mismatched is False`, and embedding via `build_patched_result`/`write_marker`. **Would pass despite defects in `main`-only resolved fields, per-item fields, or `donor_pairing_mismatched`**, since neither `main` nor `gen()` is invoked.
- Syntax parametrize (`:133-134`): discriminates non-dict/empty/non-string pairing syntax in `validate_spec`.

This matches the receipt’s own NOT-verified list (`RECEIPT.md:139-145`) and the pre-existing pure-test boundary (no legacy test calls `gen()` either, `tests:496-517`). Acceptable only with the mandatory worker smoke explicitly asserting closure/main provenance (below).

### N6. Q5 — API/back-compat for existing callers
No break for normal two/three-argument callers:
- New parameters are trailing optional / keyword-only: `validate_donor_coverage(..., donor_pairing=None, all_bases=None)` (`:800`), `restrict_pairs(..., donor_pairing=None)` (`:840`), `preflight_donors(..., all_pairs=None)` (`:922`), `make_generate_patched(..., all_pairs=None)` (`:1088-1089`).
- Two-argument calls still work: `validate_donor_coverage(selected, captures)` (`tests:349`), `preflight_donors(spec, selected)` (`tests:379`, `:390`), positional `make_generate_patched(out, pairs, spec, loaded)` (`tests:500-501`). Absent generate return/item/failure shapes unchanged.
- Present-key semantics intentionally change keying: `preflight_donors`/`loaded` are keyed by *donor* base, not selected base (`:925-927`, `:1132-1135`) — only observable with the new key, which legacy specs cannot contain (HEAD `SPEC_KEYS` lacked it).
- Minor breaks are N1/N2 (additive return keys, sorted order, `SpecError` vs `KeyError`, extra-key tightening in standalone `preflight_donors`) and a message word change for loaded-mapping type (`:1132`).

---

## NIT

- Empty `donor_pairing: {}` is accepted (`:438-451`): identity semantics, but changes sha and adds provenance fields in `main`. Traceable, yet arguably should be refused as a no-op declaration or explicitly documented.
- No-panel message wording (`:786-789`) says donor is “outside the selected pairs” even when the donor *is* selected but `all_pairs` was simply not supplied.
- Receipt claim “throughout” vs code: per-item provenance is correctly conditional on pairing *presence* (including identity/unmapped items), not only on mismatch — good, but parity items (N4) are the exception.

---

## Verdict: **APPROVE-WITH-FIXES**

The core fail-closed design is sound by inspection: absent-key spec/sha and patching behaviour are preserved, every enumerated refusal (stale, outside-panel, missing/extra, donor-pair hash, no-panel mismatched) is enforced before application in `preflight_panel`/`preflight_donors`/`make_generate_patched`/`main`, shared donors and identity mappings work, and no path applies a mismatched donor without `main`-path marker/instrument/run/results provenance. The author’s receipt overclaims byte-identity (B1/N1) and the tests do not discriminate generate-closure or `main` provenance defects (N5).

Required before deployment / any falsifier GPU entry:
1. Fix B1 (conditional instrument `fields`) or amend the byte-identity claim with coordinator acceptance.
2. Add the cheap pure tests: isolated `selected=[B]→A` (donor not selected) positive + hash-negative, and `preflight_donors` mismatched-without-`all_pairs` refusal.
3. Make the worker smoke gating and assertive (per existing policy): at least one mismatched item’s marker/instrument/run/results per-item `donor_base`/`donor_mismatched`, plus one donor-hash refusal recorded in `patch_failures.jsonl` — pure tests cannot cover `:1330-1493` or `main:1601-1722`.

### Unverified
- Receipt’s “118 passed” (`RECEIPT.md:116-126`) was **not reproduced** — this review ran no code.
- No GPU/worker run; torch/`pocket_tts` generate closure, EOS/frame-count interaction with a mismatched donor, and end-to-end CLI with `donor_pairing` are unexercised (receipt `RECEIPT.md:128-145`; module smoke caveats `:149-166`).
- Dependencies not in workspace (`activation_capture.select_pairs/pair_tokens_hash`, `activation_analysis.load_capture`, pinned evaluator) were taken as-is; only their use sites here were reviewed.