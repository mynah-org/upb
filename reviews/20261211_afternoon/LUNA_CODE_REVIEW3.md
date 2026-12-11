# Review findings

No files were modified or created. I did not run `tests/test_intervene_torch.py`; probes used pure Python and did not import Torch.

1. **HIGH — NFC/NFD mismatch can produce a false COMPLETE shuffle**

   `experiments/r9/next/relational_shuffle.py:64`

   An inventory containing NFD `a\u0303` produces a COMPLETE map keyed by NFD text, while `upbn.encoder` looks up NFC `ã`. The generated mapping is therefore silently skipped and the segment remains unchanged.

   Fix: canonicalize inventory, pair, and mapping keys to NFC before building; reject or merge canonical collisions.

2. **MEDIUM — Shuffle search is unnecessarily expensive**

   `experiments/r9/next/relational_shuffle.py:123`

   Feature extraction and adjacency construction are repeated for every candidate seed. A 424-key synthetic inventory required about 87,000 feature calls per attempt; 5,000 attempts can take hours.

   Fix: cache feature vectors and seed-independent constraints, and cap/report expensive searches.

3. **LOW — Full-mode reports omit tone confounds**

   `experiments/r9/next/relational_shuffle.py:198`

   `pretraining_modifiers()` reports only the `modifier` lane, although full maps can also move `tone` features. The report can therefore omit a real pretraining-history change.

   Fix: report every carried lane, including tone.

4. **HIGH — Parent-map launcher accepts incomplete training as success**

   `experiments/r9/next/train_parent_map.py:138`

   The real trainer can return exit code 0 with result status `STOPPED`; the launcher then accepts a mapped checkpoint and emits success. It also chooses the lexically last checkpoint instead of `results.json["last_checkpoint"]`.

   Fix: require trainer status `COMPLETE` and the requested step count, then validate the checkpoint named by the result manifest.

   I found no normal-path bypass of the declared-map monkeypatch itself.

5. **MEDIUM — Unshared-modifier control refuses valid precomposed vowels**

   `experiments/r9/next/unshared_modifier.py:51`

   NFC `ã` is one code point, so `shared_position()` cannot remove the nasal feature. An inventory containing `a, ã, e, ẽ, ...` is refused even though the corresponding modifier exists.

   Fix: perform positional analysis in NFD and reconstruct NFC output, or explicitly support precomposed intrinsic features.

6. **HIGH — Exposure audit is fail-open**

   `experiments/r9/next/exposure_audit2.py:153`

   The CLI returns exit code 0 even when `audit["complete"]` is false. Empty input can also produce a vacuously complete audit. `run_prep_cpu.sh` uses only the exit code, so a failed required exposure audit can still contribute to an overall `SUMMARY.json` with status `COMPLETE`.

   Fix: return nonzero for incomplete required audits, or make the prep script validate each audit JSON semantically.

7. **MEDIUM — Duplicate corpus names silently discard earlier corpora**

   `experiments/r9/next/exposure_audit2.py:134`

   Repeating a corpus name overwrites its previous path and hash. One corpus is silently skipped.

   Fix: reject duplicate names or merge and record all supplied paths.

8. **MEDIUM — Mixed-case exposure counts are inflated**

   `experiments/r9/next/exposure_audit2.py:60`

   For `zˤ Zˤ`, the audit reports three hits: one raw occurrence plus two from the lowercased pass. The true occurrence count is two.

   Fix: count original tokens once and attribute uppercase variants only to characters/tokens actually changed by case normalization.

9. **LOW — Holdout exposure checks accept incomplete audit records**

   `experiments/r9/next/holdouts.py:72`

   `exposure_reasons()` returns no reason when `rows_without_phone_field` is absent, allowing a handcrafted or stale audit record to pass.

   Fix: require the complete audit schema and explicitly validate that field.

10. **MEDIUM — EOS split isolation trusts labels and allows missing speakers**

    `experiments/r9/next/eos_fit_adapter.py:51`

    Rows with `speaker=None` are excluded from overlap checks, so the same unknown speaker can appear across fit and replay. The existing `split_of()` function is also not used to verify supplied labels, allowing an intended confirm row to be mislabeled into replay.

    Fix: require non-null speakers and verify every supplied split against `split_of()`.

11. **LOW — `apply_head()` fails unclearly on 1-D NumPy output**

    `experiments/r9/next/eos_fit_adapter.py:79`

    A one-dimensional activation vector causes a `numpy.float64 is not iterable` error.

    Fix: validate shape explicitly or normalize 1-D input to one frame.

12. **MEDIUM — EOS adapter can exit without a failure report**

    `experiments/r9/next/eos_fit_adapter.py:130`

    A normal nonzero fit-tool exit writes `eos_refit.json` with `FAILED`, but process-start failures, malformed checkpoints, wrong head shapes, or non-finite values can raise before that report is written.

    Fix: wrap tool invocation, checkpoint loading, shape validation, and consistency checks so all failures produce a failed report.

13. **MEDIUM — Modifier norm calculation can be negative**

    `experiments/r9/next/validation/mod_norms.py:34`

    The code multiplies `mod_scale` before taking a norm. Since `mod_scale` is unconstrained, a negative scale produces a negative “size”, although the actual vector norm is positive.

    Fix: take the norm of the scaled vector, or use `abs(mod_scale)`.

14. **LOW — `--also` features are not validated as modifier features**

    `experiments/r9/next/validation/mod_norms.py:52`

    An invalid or core-lane feature passed via `--also` can index the wrong vector or raise unexpectedly.

    Fix: validate existence and lane membership before measuring.

15. **HIGH — IV panel script does not verify exact panel identity**

    `experiments/r9/next/run_iv_panel.sh:42`

    The final check validates only row count and unique filenames. A wrong panel with the same number of unique files can be marked COMPLETE; the script does not compare generated metadata against the requested specification hash or exact record set.

    Fix: compare all expected record identities and specification metadata, or invoke the generation checker.

16. **HIGH — EOS dump script accepts empty successful dumps**

    `experiments/r9/next/run_eos_dump.sh:35`

    The aggregate verdict checks exit codes, status, and checkpoint immutability but not that any trajectories or expected records exist. An empty structurally valid dump can therefore be marked COMPLETE.

    Fix: require nonzero and expected trajectory/record counts.

17. **MEDIUM — Prep output path is path-traversable**

    `experiments/r9/next/validation/run_prep_cpu.sh:11`

    `RUN=../../../outside` makes `O` resolve outside the intended `gap-cycle/runs` tree, redirecting logs and summaries.

    Fix: restrict `RUN` to a safe basename such as `[A-Za-z0-9._-]+` and verify the resolved path remains under the output root.

## File verdicts

- `relational_shuffle.py` — **FIX FIRST**
- `train_parent_map.py` — **FIX FIRST**
- `unshared_modifier.py` — **FIX FIRST**
- `derive_shuffle_ckpt.py` — **READY**; whole-checkpoint diff proof is sound
- `exposure_audit2.py` — **FIX FIRST**
- `holdouts.py` — **FIX FIRST**
- `eos_fit_adapter.py` — **FIX FIRST**
- `unk_drift.py` — **READY**
- `validation/mod_norms.py` — **FIX FIRST**
- `run_iv_panel.sh` — **FIX FIRST**
- `run_eos_dump.sh` — **FIX FIRST**
- `validation/run_prep_cpu.sh` — **FIX FIRST**
- `make_tonight_entries.py` — **READY**; generated ordering, splice position, dependencies, releases, and trainer arguments were consistent
- `upbn/encoder.py` — **READY** for the reviewed lookup/feature contract

No BLOCKER-level issue was found.