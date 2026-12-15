Reviewed inline files (read-only, no files modified, no tests executed):
- `experiments/prosody/audit_cap_waveforms.py`
- `tests/test_audit_cap_waveforms.py`

### Item-by-item check (observed from source and tests)

1. **Short-clip schema (`len(wave) < frame`) — Confirmed**
   - `frame_features()` returns the exact same 13 keys for both `< frame` and `>= frame` branches (`frames: 0`, `tail_window_s` populated, remaining 11 metrics `None`).
   - `delta()` skips `None` values cleanly.
   - Covered by `test_frame_features_removes_dc_for_periodicity_and_handles_short_clip` (`set(short) == set(...)`).

2. **DC-removal mutation test — Confirmed (with one non-blocking note)**
   - `frame_features()` subtracts per-frame mean once before RMS, FFT, ZCR, and periodicity (`chunks = chunks - chunks.mean(axis=1, keepdims=True)`).
   - `test_frame_features_removes_dc_for_periodicity_and_handles_short_clip` passes a constant `0.2` signal and asserts `active_frame_fraction == 0.0` and `periodicity_q50 is None`. Removing the DC-subtraction line causes `db ≈ -14 dB > -60 dB`, flipping `active_frame_fraction` to `1.0` and `periodicity_q50` to `~1.0`, killing the mutation.
   - *Non-blocking note:* Because pure DC becomes inactive after mean removal, the periodicity loop is skipped; if you later harden tests, adding an active signal + DC offset (e.g., noise or tone + `0.5`) would also guard against future refactors that remove DC only for RMS/activity and not for periodicity/ZCR.

3. **Output path containment — Confirmed in source (not unit-tested)**
   - `main()` rejects existing paths and dangling symlinks (`os.path.lexists(out_path)`), missing parent dirs (`not out_path.parent.is_dir()`), distinct-input violation (`multi_results_resolved == baseline_results_resolved`), writing in either result file's resolved parent directory, and writing anywhere inside either resolved audio root (`out_resolved.relative_to(root)`).
   - Final write occurs only after all reads and `json.dumps(..., allow_nan=False)` succeed, using atomic `os.open(..., O_WRONLY | O_CREAT | O_EXCL, 0o644)`.

4. **Missing seed-11 record handling — Confirmed in source (not unit-tested)**
   - When `baseline.get((filename, 11))` is `None`, the capped multi record is still audited, `missing_twin_records` records `{"filename": filename, "seed": 11}`, twin fields and `delta_vs_seed11` stay `None`, `twin_sr`/`twin_wave` are guarded by `twin_features is not None`, status becomes `INCOMPLETE_MISSING_TWIN_RECORD` (unless audio is also missing, in which case `INCOMPLETE_MISSING_AUDIO`), and `main()` exits with code `2`.

5. **`safe_audio` relative-root handling — Confirmed**
   - `safe_audio()` resolves `root = root.resolve()` up front, rejects absolute `value`, resolves `(root / value).resolve(strict=False)`, enforces `candidate.relative_to(root)` (blocking `..` and escaping symlinks), and requires `candidate.is_file()`.
   - Covered by `test_safe_audio_rejects_escape_and_missing`, including relative `Path("audio")` after `monkeypatch.chdir(tmp_path)`.

6. **New blockers for a read-only PROVISIONAL diagnostic — None found**
   - CPU-only (`numpy`, `soundfile`), deterministic, fail-closed (`allow_nan=False`, strict `load_results` typing, non-zero exit on incomplete audio/twins), and non-destructive.
   - *Unverified / non-blocking gaps:*
     - `main()` (output-path guards, `O_EXCL` write, missing-twin status/exit-code behavior) has no unit tests in `tests/test_audit_cap_waveforms.py` — verified by code inspection only.
     - No tests were executed in this review; pure tests should be run locally (`pytest`) and a worker run checked before citing any output (which remains `PROVISIONAL` and heuristic per its own limitations).
     - Note that `multi_results`/`baseline_results`/`*_audio_root` strings are written into the output JSON, so keep worker paths out of any public commit.

### Verdict
**PASS** — All five requested items are properly addressed in the current source, and no new blocker makes a read-only PROVISIONAL waveform diagnostic unsafe.
