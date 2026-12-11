Read-only review complete; no files were modified.

The permitted pytest command could not collect tests because the sandbox has no writable temporary directory:

```text
FileNotFoundError: No usable temporary directory found
```

I also used pure-Python probes where possible.

## Findings

1. **BLOCKER — `stage.sh`: staging references missing files**

   [stage.sh](.../stage.sh:14) rsyncs `tests/test_eos_replay.py`, `test_identity.py`, `test_access_gate.py`, and `test_derive_proof.py`, but these files are absent in this checkout. With `set -e`, staging fails before producing a usable bundle.

   Fix: stage only verified-existing files, or fail with a clear missing-input diagnostic.

2. **BLOCKER — `run_prep_cpu.sh`: CPU test step runs Torch tests**

   [run_prep_cpu.sh](.../run_prep_cpu.sh:22) invokes `run_pytest.py` on the entire tests directory. That includes `test_intervene_torch.py`; `run_pytest.py` explicitly enables model tests.

   Fix: pass the explicit pure-test allowlist, and reject Torch tests in the CPU-prep path.

3. **HIGH — `relational_shuffle.build_once/check`: relational maps can alter tone lanes**

   A pure probe with inventory containing `a˥`, `i˥`, and `u˥` produced a `COMPLETE` map such as:

   ```text
   a˥ -> u
   ```

   The relational check verifies modifier/core relationships but does not preserve tone/state/unknown lanes. This changes an additive input feature while claiming a valid relational control.

   Fix: preserve every non-modifier lane, or reject mappings that alter tone/state/unknown features. Add tone and stress tests.

4. **HIGH — `train_parent_map.load_map/main`: declared map is not cryptographically or semantically bound to training**

   A report marked `COMPLETE` for `{"z":"s","s":"z"}` can be paired with an edited same-sized map such as `{"z":"z","s":"z"}`. The launcher accepts it because it checks only report status, schema, count, and one derangement call. It also never invokes the existing checkpoint verification path.

   Fix: record and verify a map hash, validate the map against the inventory, and compare the first saved checkpoint’s `shuffle_map` to the declared map before success.

5. **HIGH — `derive_shuffle_ckpt.check_partial/from-hybrid`: arbitrary partial maps are accepted**

   A partial map such as `{"zˤ":"s"}` or `{"not-a-segment":"x"}` passes the current checks and can produce a `COMPLETE` derived checkpoint, despite changing/removing the intended modifier or being unused.

   Fix: validate keys and images against the actual inventory and unshared-modifier semantics; consume and verify the generator report/hash.

6. **HIGH — `run_prep_cpu.sh`: exposure audit uses the wrong donor corpus**

   The script audits the full donor manifest as `donor_all`, while holdout gating expects `acquisition_kept` after held-out donor rows are removed. If `zˤ` appears only in excluded rows, the audit reports exposure but cannot establish exposure in retained data; the gate becomes incorrectly inconclusive or blocking.

   Fix: generate the filtered retained manifest and audit it under the exact `acquisition_kept` name.

7. **HIGH — `run_validation_gpu.sh`: valid `NOT_RECORDED` provenance is treated as failure**

   The pinned evaluator can return `COMPLETE` with `training_source_identity="NOT_RECORDED"`. The shell conversion requires every check value to equal `PASS`, so that valid result becomes `FAILED`.

   Fix: require evaluator status `COMPLETE`, then explicitly accept `NOT_RECORDED` where the evaluator contract permits it.

8. **HIGH — `run_validation_gpu.sh`: GPU budget estimate does not match executed jobs**

   The causal loop executes seven intervention specs, while the entry metadata/comment describes five and budgets `0.4` GPU-hours for that work.

   Fix: update the estimate to seven jobs or guard each job independently.

9. **HIGH — `eos_fit_adapter.head_consistency`: NaNs pass the consistency check**

   With `z=[[nan]]` and `logit=[nan]`, the recomputed difference is `nan`; `nan > TOLERANCE` is false, so the adapter can continue and publish a successful fit.

   Fix: reject non-finite `z`, logits, and head outputs before comparing; require a finite maximum error.

10. **MEDIUM — `eos_fit_adapter.join/main`: empty replay split can yield `COMPLETE`**

    An input containing only `split="fit"` rows is accepted. The fit can complete while the independent replay section is empty, weakening the offline validation claim.

    Fix: require at least one valid fit item and one valid replay item, unless an explicit diagnostic mode allows otherwise.

11. **MEDIUM — `unk_drift.report`: drift can be `COMPLETE` without a baseline**

    If the parent vocabulary is `{"a"}` and the arm vocabulary is `{"s","sˤ"}`, a valid pair can have zero shared rows and still produce `COMPLETE` with no meaningful median shared-row movement.

    Fix: require a minimum number of shared rows and a positive baseline, or mark the result `INCONCLUSIVE`.

12. **MEDIUM — `validation/mod_norms.py`: unknown language silently falls back to null profile**

    `--language kabl` when only another language exists is silently converted to `language=None`, producing a successful measurement under the wrong profile.

    Fix: reject unknown languages explicitly.

13. **MEDIUM — intervention panel can report success when nothing was selected**

    A non-null spec selecting an absent segment, e.g. `select=["ʘ"]`, can run with zero selected tokens. `run_iv_panel.sh` does not require a positive selection count, so a no-op intervention may be reported as complete.

    Fix: require `tokens_selected_unique_texts > 0` for non-null specs, or mark the run `INCONCLUSIVE`.

14. **MEDIUM — `validation/iv_compare.effect`: locality is only checked at recording level**

    For an utterance containing selected `z`, a faulty intervention that also changes an unrelated `b` in the same recording still passes: the recording is classified as touched and changed.

    Fix: compare untouched token positions, or export per-token front/output representations and validate token-level locality.

15. **MEDIUM — `run_iv_panel.sh`: unique filename count is insufficient**

    The script checks `len({filename}) == rows`, but does not require exactly one record per expected `(condition, filename, seed)` key. Duplicate or omitted records can evade this check.

    Fix: compare the exact expected key set and require `len(records) == rows`.

16. **MEDIUM — `reuse_table.content_summary`: mixed named/nameless rows contaminate filtered summaries**

    With one named row dropped and one nameless row retained, the function includes the nameless row in the filtered average even though it cannot prove that row was not capped.

    Fix: refuse filtered summaries whenever any relevant row lacks a resolvable recording name.

17. **MEDIUM — `interp_ckpt.py`: incompatible output still writes files**

    If checkpoint compatibility fails, the script still creates the output directory and writes `compatibility.json`. It can also overwrite an existing compatibility report.

    Fix: perform all validation before creating or modifying the output directory, or clearly separate an explicitly requested diagnostic report from accepted output.

18. **MEDIUM — `holdouts.exposure_reasons`: global incomplete audit state is ignored**

    An audit object can contain all required corpus records and hits but also indicate `complete=false` or an un-audited required corpus; `exposure_reasons` can still return no reasons.

    Fix: validate required corpus audit status explicitly while preserving the intentional base-model “not verified” exception.

19. **LOW — `eos_dump_check.py` / `iv_compare.load`: duplicate records are silently overwritten**

    Dictionary comprehensions overwrite duplicate served records or traces. A duplicate can therefore disappear before validation.

    Fix: detect duplicate keys before constructing dictionaries.

## Missing tests

Add pure tests for:

- relational tone/state preservation, stress, prefix modifiers, and tampered maps;
- parent-map hash/checkpoint verification;
- invalid `from-hybrid` partial maps;
- retained-manifest exposure auditing;
- EOS NaN/Inf data, empty replay, and malformed frame counts;
- zero-shared-row and zero-median unknown drift;
- unknown-language `mod_norms`;
- no-op intervention status and token-level locality;
- exact IV panel key-set validation;
- mixed named/nameless reuse rows;
- incompatible interpolation output directories;
- staging’s explicit pure-test allowlist and absent-file handling;
- causal job count versus GPU budget estimate.

## Verdict by file

| File/group | Verdict |
|---|---|
| `relational_shuffle.py` | Fix first |
| `train_parent_map.py` | Fix first |
| `unshared_modifier.py` | Ready for worker validation; add edge-case tests |
| `derive_shuffle_ckpt.py` | Fix first |
| `exposure_audit2.py` | Ready standalone; integration is not |
| `holdouts.py` | Fix first |
| `eos_fit_adapter.py` | Fix first |
| `unk_drift.py` | Fix first |
| `validation/mod_norms.py` | Fix first |
| `intervene.py` / `iv_compare.py` | Fix first |
| `eos_dump.py` / `eos_dump_check.py` | Ready with duplicate-key test added |
| `run_validation_gpu.sh` | Fix first |
| `run_prep_cpu.sh` | Fix first |
| `stage.sh` | Fix first |
| `run_iv_panel.sh` | Fix first |
| `run_eos_dump.sh` | Ready for worker validation |
| `make_tonight_entries.py` | DAG appears structurally ready; upstream gates must be fixed |
| `reuse_table.py` | Fix first |
| `interp_ckpt.py` | Fix first |