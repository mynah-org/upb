Read-only review — confirming findings 03/04/05 against the code and drafting the minimal patch spec.

Finding 03 is already clear in the resume path — now verifying the empty-pool and gradient paths, and hunting silent divergences in fresh runs.

# Patch specification — acquisition trainer findings 03, 04, 05

Read-only review of `upbn/acquire3.py`, `standalone/run_train.sh` (+ `guards.sh`), `experiments/s1/build_dose.py`, `tests/test_objective3.py`, `tests/test_objective6.py`. Nothing modified, no tests run; counterexamples are static deductions from the code as read.

| Finding | Verdict | Fresh uninterrupted | Resumed |
|---|---|---|---|
| 03 resume binds wrong pools / stale checkpoint | **CONFIRMED** (all three sub-claims; some invariants do exist) | LOW | HIGH |
| 04 empty-pool hang; non-finite grads reach optimizer | **CONFIRMED** (both sub-claims, with the nuances below) | HIGH (conditional on the triggering config/step; see §04.2) | HIGH |
| 05 parsed bytes ≠ receipted bytes | **CONFIRMED** on the `build_dose.py` side; STIT-side `check` not in this workspace | HIGH for a *build's* admissibility; LOW for the trainer run itself | LOW / n/a (see §05.2) |

---

## Finding 03 — resume can combine different pools or return an old checkpoint

### 1. Verdict: CONFIRMED

**What *is* enforced on resume** (so the patch is additive, not a rewrite): parent path hash + weights mode (`acquire3.py:440-444`), locked options incl. caps, languages, shares, seeds (`RESUME_LOCKED` 53–59, checked 448–450), base-model safetensors hash (456–458), step ≤ last step (453–454), revision-6 refusal (445–447), contrast-history refusal (451–452), atomic-vocab consistency (525–528). Manifest paths are *not* in `RESUME_LOCKED`, and neither manifest content nor tokenizer is compared anywhere: `tokenizer_sha256` is computed (456) and recorded (640); `manifests_sha256` (keyed by path string) is recorded (661) — both are overwritten by the new run's values in the new `config` (633–663) and never read back from `parent_cfg` (628).

**Counterexample A — changed manifest, same command shape.** Run fresh with donor manifest M₁; at step 250 resume with `--donor-manifest M₂` (different rows, same language) or with M₁ rewritten in place (one row's IPA/audio changed). `options_diff` passes (manifest not locked), `model_sha` passes, training continues from step 250 on M₂'s rows. The rewritten `config.json` now records M₂'s hashes (661) and appends only `{path, sha256, step}` to `resumes` (621, 636), so the record looks self-consistent. *Mitigation note:* via `standalone/run_train.sh` the donor (+dev) manifest *content* is bound to its receipt by `upb_guard_donor` (`guards.sh:77-93`, called `run_train.sh:29-33`) — a changed donor manifest is refused there. That does **not** cover the replay manifest (only its path is hashed into `source_hashes.sha256`, `run_train.sh:50-51`, never compared to `POOL_ADMISSION.json`, checked for status only at :47), the tokenizer, or a direct `acquire3.py` invocation.

**Counterexample B — reordered pool changes sampler-index meaning.** The sampler state is `[shuffled_index_list, position, passes]` per pool (609, restored 612; `draw` 668–677 consumes `st[0][st[1]:…]`). Indices are positions in *this* invocation's `donor`/`replay` lists (727). Swap two lines in the donor manifest (same length, same language): at resume `donor[0]`/`donor[1]` have swapped meaning, the restored index list now draws the other rows, mid-pass coverage silently differs from the uninterrupted run (duplicates/omissions). Same-length reordering is the silent case; shrinkage may instead `IndexError` at 752 or silently start a new pass. The stratified replay *language* sampler has the same flaw one level up: saved values are indices into `replay_langs_sorted` (731, 742–743), rebuilt from the new pool.

**Counterexample C — stale/foreign checkpoint returned by `save`.** `save()` begins `if path.exists(): return` (681–682) — no step, index, or content validation. Sequence: out tree holds `checkpoint_000500.pt` from an earlier/foreign run; operator resumes from step 250 in the same tree (nothing checks that the resume checkpoint is the latest in `--out`, and the non-empty-directory refusal at 382 applies only when `not a.resume`). Training reaches 500, `save(500)` returns without writing weights or the index JSON (696–697 skipped), and `results.json` asserts `"status": "COMPLETE"` with `last_checkpoint` pointing at that path string only (805–808, no sha). A consumer of `checkpoint_000500.*` gets the old run's weights labelled as this run's step 500. The same hole covers the crash window between the `.pt` rename (694) and the index write (696): an orphan `.pt` that a later run reaching that step will silently adopt, index-less.

**Partly-right nuance:** required-*state* omissions are mostly loud (`ck["optimizer"]`, `ck["rng_python"]`, `ck["acq_sampler"]` raise `KeyError` at 611–613), except EMA: `if ema is not None and ck.get("ema")` (617–618) silently keeps a fresh EMA if the checkpoint has none.

### 2. Severity

- **(a) Fresh uninterrupted: LOW.** A clean fresh run is outside the defect (non-empty `--out` refused, 382–385; `save` cannot legitimately collide). Residual fresh exposure is only concurrent-modification TOCTOU: manifest hashes are computed late (661, after pools are parsed at 465–489 and cached at 555–558), so a manifest swapped during startup could be *recorded* as B while *trained* as A.
- **(b) Resumed: HIGH.** Silent wrong-data continuation (A/B) or a stale checkpoint presented as current (C), with the run's own record overwritten to look consistent.

### 3. Minimal patch

Add three module-level pure helpers (house pattern: `options_diff`, `atomic_extension_problems`) and call them as follows.

1. **`resume_input_problems(stored_config, manifests_by_role_now, tokenizer_sha_now, effective_digest_now) -> list[str]`** in `acquire3.py`:
   - stored `manifests_sha256_by_role` (new config key; keep the legacy path-keyed `manifests_sha256` too) vs now, per role `donor/donor_dev/replay/replay_dev`; stored `tokenizer_sha256` vs now; stored `effective_pools_sha256` vs now. Any missing stored key → problem `"not recorded in the checkpoint; cannot validate the resume"` (mirrors 363–364).
   - **Effective digest** (new config key `effective_pools_sha256`): sha256 over, per role in fixed order, the *ordered post-cache* rows (i.e. the exact lists `donor/donor_dev/replay/replay_dev` after 555–558), hashing role name + each row's identifying fields in order — `filename, audio, prompt_audio, ipa, language, speaker` (verify which keys cached rows actually carry at implementation time; `prompt_audio` is set pre-cache at 493–496). This catches reorder/prompt/cache changes that manifest bytes alone cannot.
   - Messages, e.g.: `"--resume: donor manifest sha256 differs from the run being continued (stored …, given …); a different pool needs a fresh --out"`, likewise `tokenizer`, `effective pools`.
   - **Placement:** manifest/tokenizer shas are cheap — check immediately after the existing resume checks at 448–454, *before* `make_model` (455) and all caching. The digest check runs once pools exist but **before the first destructive write**: before `truncate_log` (637) and `write_json(config)` (663), i.e. just before the `if a.resume:` block at 634. (The only earlier write is `a.out.mkdir` at 386.)
   - Pre-patch checkpoints lack the digest/role keys → refused for resume (fresh starts from a parent checkpoint remain fine). Add the EMA-presence refusal next to 617: if resuming with `ema is not None` and no `ck["ema"]`, raise.
2. **`checkpoint_index_problems(out_dir: Path, resume_path: Path, resume_step: int) -> list[str]`**:
   - sibling index `resume_path.with_name(stem + ".json")` must exist, parse, have `step == resume_step` and `full_sha256 == sha256(resume_path)` (format as written at 696–697);
   - no `checkpoint_*.pt` in `--out` with step > `resume_step`.
   - Message: `"--resume: {out} already holds checkpoint_{later:06d}.pt beyond resume step {step}; resume from the latest verified checkpoint or use a fresh directory"`. Call with the early checks (after 454, read-only). A deliberate fork to a fresh `--out` still works if the `.pt`+`.json` pair is copied together.
3. **`save()`:** replace the silent `return` (681–682) with `raise RuntimeError(f"refusing to reuse existing checkpoint {path} at step {step_now}: stale or foreign bytes must never stand as this run's checkpoint")`. No legitimate uninterrupted flow re-saves a step (steps are monotonic; `save_steps` at 416), so raising breaks nothing; the early index check (2) prevents reaching it in the same-tree rollback case. Also add `"last_checkpoint_sha256": T.sha256(...)` to the result dict (805–808).

### 4. Minimal regression tests (in `tests/test_objective3.py`, CPU, no audio)

| Test | Fixture | Assertion | Why it fails before |
|---|---|---|---|
| `test_resume_input_problems_bind_manifests_tokenizer_and_pool_digest` | stored config dict + now-values, mutated one at a time (donor hash, tokenizer hash, pool digest, missing digest key) | unchanged → `[]`; each mutation → problem naming the role | helper absent; and `options_diff` demonstrably returns `{}` for a changed `--donor-manifest` today (assert that too, as the gap proof) |
| `test_resume_behind_a_later_checkpoint_in_the_tree_is_refused` | `tmp_path` with dummy `checkpoint_000250.pt/.json` (matching sha) + `checkpoint_000500.pt` | `checkpoint_index_problems(out, resume250, 250)` non-empty; without the 500 file and with matching index → `[]`; wrong index sha → non-empty | helper absent; current `main` has no such check |
| `test_existing_checkpoint_problem_refuses_reuse` (+ save raising) | `tmp_path/checkpoint_000500.pt` created | helper returns refusal message; absent path → `None` | `save` at 681–682 returns silently today |

### 5. Existing coverage

Partial only: `test_resume_validation_compares_the_options_as_given` (`test_objective3.py:536-547`) covers locked *options* (and uses dummy manifest paths `"d"/"r"` for every role — a changed manifest passes by construction); `test_resume_across_revisions_is_refused…` (:355-365) and `test_resume_is_refused_in_both_directions` (`test_objective6.py:219-230`) cover revision-6/contrast-history semantics; `test_log_lines_beyond_the_resumed_checkpoint_are_set_aside` (:508-515) and the torn-line test (:550-561) cover log truncation; `test_fresh_run_refuses_a_non_empty_directory…` (:518-525) covers the fresh-only guard that resume bypasses. Nothing covers manifest/tokenizer binding, pool order, index verification, or `save` reuse (`save`/`draw` are closures in `main`, currently untestable — hence pure helpers).

---

## Finding 04 — empty pool never advances; non-finite gradients reach the optimizer

### 1. Verdict: CONFIRMED (both halves)

**Empty pool.** `draw()` (668–677): `while len(out) < n:` refill-if-exhausted; with `pool == []` the refill installs `[]`, `take` is empty, position advances by 0, loop forever (reshuffling nothing, `st[2]` spinning). Concrete fresh-run triggers, no resume needed:

- Stratified replay cap smaller than the language count: `quota = max_replay_rows // n_languages` (479) is 0 when e.g. `--max-replay-rows 3 --replay-stratified` with 7 replay languages → `kept == []` (482–486) → first `draw_replay` (742) requests from an empty language pool — hang at step 1.
- Language filter empties a pool: donor manifest with no `--donor-language` match (465), all donor rows excluded (469–472), or `--replay-languages` naming absent languages (477 via `upbn/train.py:107-108`) — hang at the first draw (752) if the corresponding per-step request is > 0.
- Cache drops everything (555–558; external code).

*Nuances:* contrast/retain pools are guarded by count checks when active (588–589, 590–592), and a zero request never hangs (`draw(...,0)` returns immediately; `n_donor = round(batch*share)` at 631 can be 0). So the hang applies to donor, replay, and replay-language draws — exactly the unguarded ones.

**Non-finite gradients.** The *total* loss (main + weighted contrast/retain terms) is checked finite before `backward` (779–781) — that part is fine. But grad norms from `clip_grad_norm_` (784–785) are never checked: a non-finite grad (finite loss, singular/overflowing derivative) yields an inf/nan pre-clip norm, clipping scales by ~0 or nan (inf·0 = nan), and `opt.step()` (789) writes nan into params, then `ema.update` (790–791) into the EMA shadow. Detection comes only if a *later* step's loss is nan (779) — after the damage — or never, if the poisoned step is a save step or the last step: `save(step)` (800–801) happily persists nan weights and `results.json` can report `COMPLETE` (805). `grad_report` (783) is telemetry-only on logging steps and refuses nothing. Also unguarded on resume: a poisoned checkpoint's weights/EMA are loaded without any finite check (459–462, 617–618).

### 2. Severity

- **(a) Fresh uninterrupted: HIGH, conditional.** Both defects are reachable fresh with no external event: the hang deterministically from the user's own command (stratified quota-0, language mismatch), the grad poisoning from the run's own numerics — silent precisely when it lands on the final/saved step. Under the `run_train.sh` defaults (no caps, no stratification, non-empty default pools) neither triggers, which is why no affected run is identified; likelihood is config-dependent, impact is not.
- **(b) Resumed: HIGH.** Same, plus a resumed sampler with stale indices against a now-empty pool trains briefly on wrong rows before hanging (677 refills only when the saved list is exhausted), and a nan-poisoned checkpoint resumes silently until the next loss check.

### 3. Minimal patch

1. **`empty_pool_problems(pool_sizes: dict[str,int], requests: dict[str,int]) -> list[str]`** (module-level). In `main`, after caches and contrast/retain pools are known (after 592) and **before** `config` is written (663) / step-0 evaluate+save (714–722) / the loop (746): call with sizes `{donor: len(donor), replay: len(replay), contrast: len(contrast_rows), retain: len(retain_rows)}` and requests `{donor: n_donor, replay: batch-n_donor, contrast: contrast_batch if use_contrast else 0, retain: contrast_batch if retain_weight>0 else 0}` (compute `n_donor` there; it is currently computed at 631). Zero requests are explicitly allowed (intentional zero share). Message: `"empty {name} pool: {n} rows requested per step but the effective pool is empty after language/exclusion/cap/duration filtering"`. Raise `RuntimeError` (matching 588–592). This single post-cache call also catches the stratified quota-0 case (`replay == []`, request > 0). Belt-and-braces: first line of nested `draw()` — `if n > 0 and not pool: raise RuntimeError(f"draw {name}: empty pool")` — covers the replay-language/per-language draws (742–743) and any future caller.
2. **Finite grad norms, before the optimizer step.** After 784–785 and before `opt.step()` (789): `if not (math.isfinite(gn_b) and math.isfinite(gn_e)): raise RuntimeError(f"non-finite gradient norm at step {step} (backbone={gn_b}, encoder={gn_e}): refusing optimizer step")`. (`clip_grad_norm_`'s return is the pre-clip norm; grads are already scaled in place but params/EMA are untouched, and the run aborts.) Put the predicate in a tiny module-level helper `nonfinite_grad_problem(step, backbone_norm, encoder_norm)` for testability.
3. **Finite final/saved state.** Helper `finite_state_problem(named, ema_shadow, step)` scanning `torch.isfinite` over the named trainable params (603–604) and EMA shadow; call it immediately before `save(step)` (800) and before writing `results.json` (808). Raise `RuntimeError(f"non-finite parameter/EMA state at step {step}; not saving")`. Cost is paid only at save steps.

### 4. Minimal regression tests (CPU, no GPU/audio)

| Test | Fixture | Assertion | Why it fails before |
|---|---|---|---|
| `test_empty_pool_problems_refuse_positive_requests_and_allow_zero_share` | dicts: `{"replay":0}` with request 5; request 0; non-empty pool | first → one problem naming `replay`; others → `[]` | helper absent; current `draw` loops forever on the same input (demonstrate pre-patch with a timeout-bounded manual run, never in CI) |
| `test_stratified_quota_zero_is_caught_as_empty_replay` | same helper with the quota-0 outcome (`replay` size 0, request `batch-n_donor` > 0) | refused | the inline quota at 478–486 has no guard today |
| `test_nonfinite_gradient_norm_refused_before_optimizer_step` | parametrize `(inf, 1.0)`, `(1.0, nan)`, `(1.0, 0.0)` | helper returns problem for inf/nan in either group, `None` for finite incl. 0.0 | helper absent; 784–789 steps unconditionally today |
| `test_finite_state_problem_detects_nan_parameter` | toy `{"p": torch.tensor([nan])}` dicts | problem reported; all-finite → `None` | no such check exists (805 can report COMPLETE over nan weights) |

### 5. Existing coverage

`test_gradient_report_groups_and_clip_statistics` (`test_objective3.py:384-401`) exercises `ClipStats`/`grad_report` on finite toy norms only — no non-finite case, no optimizer interaction. `test_anchor_without_replay_rows_is_refused` (:528-533) covers the *intentional* zero-replay case via the anchor guard (394–396), not emptiness after filters/caps/cache. The contrast/retain count guards (588–592) have no tests. `test_retention_is_zero_at_the_stage_start…survives_an_empty_selection` (`test_objective6.py:192-209`) is about empty *frame* selections in `retain_terms`, not empty row pools. Nothing tests `draw` (a closure) or pool guarding.

---

## Finding 05 — in `build_dose.py`, bytes parsed and bytes receipted can differ

### 1. Verdict: CONFIRMED (this-repo side)

Parsing reads the source **once** into a buffer and hashes/parses that buffer: `raw = f.read(); source_sha = sha256(raw)` (61–63), rows built from `raw` (65–75), and `source_sha` embedded in `REPORT.json` (101). But the receipt's source record is built at line 170 by `RCP.file_record(a.source, root=sroot)` — a **second, independent read of the path** at receipt time, after all selection and output writes (127–162). Nothing in `build_dose.py` compares the two hashes (both are in scope: `source_sha` at 63, the record at 170).

**Counterexample.** Replace the source file at the same path with different valid JSONL (different rows/durations) after line 61 but before line 170 — concurrent writer, partial sync, symlink retarget. Outputs and `REPORT.json` derive from source A (`source_sha256 = A`); `RECEIPT.json` names source B (170) alongside hashes of A's outputs (192, including `REPORT.json` itself). Every declared hash then matches the file currently on disk, so a receipt `check` that verifies each record against the filesystem passes, while the receipt falsely binds A's outputs to B as their source. (Whether STIT's `check` also cross-compares REPORT's embedded digest is in the STIT repo, not this workspace — see Not assessed. On this side the non-comparison is verified.)

### 2. Severity

- **(a) Fresh build: HIGH for admissibility.** A matching receipt is the build's reproducibility proof; here it can certify the wrong source while `REPORT` (correctly) names the parsed one. Requires a concurrent mutation during a window that includes all selection work (potentially minutes), so likelihood is low — but the failure is silent and defeats the receipt's purpose. For a downstream *trainer* run the effect is LOW: the trainer hashes the manifest files it actually reads (661), so it trains on the on-disk (A-derived) files; only their claimed provenance is wrong.
- **(b) Resumed runs: LOW / not applicable.** `build_dose.py` has no resume (`out` exists → return 6, 52–53). A resumed trainer inherits a possibly-wrong receipt as dataset provenance; no resume-specific amplification in this code.

### 3. Minimal patch

In `experiments/s1/build_dose.py`, after `RCP.make(...)` returns (168–196) and **before** `RCP.write(...)` (198) — the receipt's only write — assert the receipted source hash equals the parsed one. Extract a pure helper for testability, e.g. `source_sha_problem(recorded_sha, parsed_sha) -> str | None`; on mismatch: print to stderr `f"source changed during build: parsed sha256 {source_sha} != receipted sha256 {recorded} for {a.source}; RECEIPT.json not written — discard {a.out}"` and `return 5` (new code; existing codes are 2/4/6). Equality of sha256 implies the record describes the parsed bytes (incl. any size field), so no STIT API change is needed. *Optional hardening, same item:* re-hash the source file once more just before `os.makedirs(a.out)` (127) and abort early on drift — narrows the window and saves writing outputs, but the pre-write assert at 198 remains the correctness-bearing check; do not replace it with the early one.

### 4. Minimal regression tests (CPU; dummy audio files suffice — the builder only `os.path.isfile`-checks paths, 73)

Put in a new `tests/test_build_dose_receipt.py` (note: `tests/test_build_dose_rebuild.py` referenced in the docstring at :19 is not in this workspace).

| Test | Fixture | Assertion | Why it fails before |
|---|---|---|---|
| `test_source_sha_problem…` (unit) | recorded `"B"*64` vs parsed `"A"*64`; equal pair | mismatch → problem string; equal → `None` | helper absent; no comparison exists at 168–198 today |
| `test_build_dose_writes_no_receipt_when_source_changes_between_parse_and_receipt` (integration) | tiny source: ≥17 readers × ≥12 rows of 5 s (dummy empty audio files), `--hours 0.03` (one training reader, 55/105); monkeypatch `build_dose.RCP.file_record` so the *source* call returns a record with sha256 `"00"*32` (simulating the swap at the read/receipt boundary) | `main()` returns non-zero, stderr names both hashes, **no `RECEIPT.json`** in out dir, `REPORT.json`'s `source_sha256` is the parsed A hash | today the build writes a receipt naming B next to A's outputs and returns 0/4 with the receipt present — assertion fails |

(An unpatched dummy-source build may return 4 for panel-size `problems` at 123–124; the discriminating assertion is receipt *absence*, which holds either way.)

### 5. Existing coverage

None in the provided tests: `test_objective3.py`/`test_objective6.py` do not touch `build_dose.py`. The docstring cites `tests/test_build_dose_rebuild.py` (rebuild-identity) at :19, which is absent from this workspace and in any case tests same-source rebuilds, not mutation between the two reads.

---

## Other ways a fresh uninterrupted run can silently train on something other than its command/manifests say

All in `upbn/acquire3.py` unless noted; "record" = the run's `config.json` (633–662) unless stated.

1. **Language filters have no denominators.** Donor/donor-dev keep only `str(language) == donor_language` (465–466); replay keeps `replay_languages` via `T.filtered` (`upbn/train.py:107-108`). A mismatched/missing language value silently shrinks the pool; config records only post-filter counts (`donor_rows` 646, `replay_rows_by_language` 652–653) — no rows-in-manifest or rows-after-language-filter anywhere. Edge case: `--replay-languages ""` yields an empty set, and `filtered` treats empty as *keep everything* (`train.py:108`) — opposite of the likely intent; visible only via the recorded option string (633) vs `replay_rows_by_language`.
2. **Exclusions apply to donor train only, before the cap** (467–472; cap at 474–475). `donor_dev` keeps excluded-segment rows (466) for evaluation. Recorded: `donor_rows_removed_excluded` + `excluded_segments` (647–648) — visible. Exclusion matching is string-based on the *parent's* segmenter config (463, 470–471); a different parent silently changes which rows are "excluded", and no segmenter identity is hashed into config.
3. **Caps are filename-hash lotteries, applied pre-cache with no backfill.** Donor/replay non-stratified caps sort by `sha256(filename)` and truncate (473–475, 487–488) — speaker/duration composition is whatever the hash gives. Stratified replay quota discards the remainder (`max_rows // n_langs` × n_langs ≤ cap, 479–486). All caps are applied *before* `cache_audio_rows` (555–558), whose drops are never backfilled. Record: cap values in `vars(a)` (633) vs actual post-cache counts (646–653) — mismatch visible only by cross-reading.
4. **Prompt assignment precedes the duration filter.** `assign_independent_prompts(pool, pool, seed..)` at 493–496 runs before caching (555–558): prompts are chosen from rows the cache may then drop, and surviving targets keep prompts picked from the pre-filter pool. Only aggregate drop counts are recorded (`dropped_prompt: [d1..d4]`, 651); which prompt each target got is nowhere in the record. The one hard check is prompt ≠ target *by realpath* (497–499) — identical audio under a different path passes (no content hash anywhere in this file).
5. **Duration filter drops are discarded.** `donor, _ = cache(...)` etc. (555–558) throw away the per-pool long-row drop counts (the sibling trainer records them, `upbn/train.py:409-410`). Record shows only post-cache counts and `donor_seconds` summed from manifest `duration` fields (`r.get("duration") or 0`, 646) — a missing/wrong duration field silently contributes 0/wrong seconds, and drop-induced speaker/language skew is invisible without reconstructing pre-cache counts from the manifest.
6. **Cross-pool and within-pool overlap is unchecked in this file.** The only separation enforced is donor-train ∩ donor-dev speakers (490–491). Nothing checks donor↔replay, replay↔replay-dev, or donor↔replay-dev speaker/file/text/audio overlap, and no duplicate filename/audio/text check within a pool (any dedupe inside `read_manifest` is external — see Not assessed; the review report, line 64, cites first-duplicate-wins there). The sole leakage statistic recorded is `donor_dev_words_seen_in_train` (650, pre-cache word sets). Identical audio travelling under a different path in another pool leaves no trace in the record.
7. **New-language profile and atomic vocabulary are built pre-cache.** `profile_from_rows` (502) and `donor_keys`/`add_segments` (513–524) use `donor_raw` before duration drops: segments/profile of rows that never train still enter the model (atomic list recorded at 645 when the flag is on; the profile itself lives only in the checkpoint's `cpe_config`). Record shows post-cache `donor_rows` (646) — the mismatch is reconstructible only from manifest + filters.
8. **Batch composition details.** `n_donor = round(batch_size × donor_share)` (631, banker's rounding) sets the actual mix — recorded correctly as `donor_rows_per_step` (651). `draw` reshuffles mid-batch at pass boundaries (671–676), so a batch crossing a pass end can repeat a row, and the passes counter increments on the *first* refill (673): telemetry `donor_passes` (795) and checkpoint `completed_passes` (686) count passes *entered*, not completed. Contrast/retain draws (760, 772) consume the same global `random` shuffle stream, so enabling the contrast pass perturbs later main-batch order versus an otherwise identical arm — no draw digest is recorded to detect this post hoc.
9. **Dev-set asymmetry (evaluation only).** Donor-dev is silently capped at 200 rows when `--max-dev-rows 0` (`[:a.max_dev_rows or 200]`, 556) while replay-dev is uncapped (558); counts recorded (649), selection is manifest-order-after-prompt-assignment (order semantics external).
10. **Most numeric options are unvalidated.** `donor_share` outside [0,1] (631, 752) yields negative/oversized per-step requests that `draw` treats as empty/oversized batches rather than refusing; steps/batch/clip/LRs have no range checks in `parse` (62–138) beyond the handful at 380–413. The recorded `donor_rows_per_step`/`replay_rows_per_step` (651) would show it after the fact.
11. **Launcher-level substitution (by design, receipt-guarded for donor only).** `UPB_DONOR_*` env vars silently replace the default donor set (`run_train.sh:29-33, 45`) — verified against a receipt for donor+dev+language (`guards.sh:71-100`), but the replay manifest is a fixed stage path (42) whose *content* is hashed into `source_hashes.sha256` (50–51) and never compared with the admission record, and the foundation `tokenizer.json` is not hashed by the launcher at all (51 lists only `model.safetensors`). Trainer config records actual paths/hashes (633, 640–661), so substitution is detectable post hoc by comparing configs — provided configs are kept.

---

## Ordered implementation list

1. **03 — bind resume inputs:** add `resume_input_problems` + role-keyed manifest hashes + `effective_pools_sha256` (ordered post-cache digest incl. prompt fields); compare manifest/tokenizer shas right after 454, digest before 634 (before `truncate_log`/config write); refuse pre-patch checkpoints lacking the records; EMA-presence refusal at 617. *Tests:* `test_resume_input_problems_bind_manifests_tokenizer_and_pool_digest`.
2. **03 — verify the checkpoint chain:** `checkpoint_index_problems` (sibling index sha match; no later `checkpoint_*.pt` in `--out`) called with the early resume checks; `save()` raises on existing path instead of returning; add `last_checkpoint_sha256` to `results.json`. *Tests:* `test_resume_behind_a_later_checkpoint_in_the_tree_is_refused`, `test_existing_checkpoint_problem_refuses_reuse`.
3. **04 — refuse empty effective pools:** `empty_pool_problems` called after 592, before config write (663); entry guard in `draw()`. *Tests:* `test_empty_pool_problems_refuse_positive_requests_and_allow_zero_share`, `test_stratified_quota_zero_is_caught_as_empty_replay`.
4. **04 — refuse non-finite grads and state:** finite-norm check between 785 and `opt.step()` (789) via `nonfinite_grad_problem`; `finite_state_problem` before `save(step)` (800) and before `results.json` (808). *Tests:* `test_nonfinite_gradient_norm_refused_before_optimizer_step`, `test_finite_state_problem_detects_nan_parameter`.
5. **05 — bind receipt to parsed bytes:** in `build_dose.py`, assert receipt source sha == parsed `source_sha` after `RCP.make` (196), before `RCP.write` (198); return 5 with both hashes named, no receipt written. *Tests:* unit `source_sha_problem` test + monkeypatched-`file_record` integration test asserting receipt absence.
6. **Test pass:** run items 1–5 tests fail-before (unpatched tree) / pass-after; confirm the two `test_objective*.py` suites still pass unchanged; verify fail-before for the hang with a timeout-bounded manual `draw` run only (never in CI).
7. **Record-only hardening if capacity allows (no behaviour change):** record pre-cache row counts and the four cache drop counts in `config` (recoverable from the discarded `_` at 555–558), making items O3/O5 above directly auditable. *Not* a prerequisite for 03–05 fixes.
8. **Stage-gate note:** per the pinned-trainer rule, land 1–5 as one reviewed trainer revision; until then keep the standing rule (reconciliation: experimental resumes forbidden; only fresh uninterrupted runs). No historical run is invalidated by these defects on current evidence.

---

## What could NOT be assessed

- **STIT code** (`stit.receipt.file_record/check/same_build`, `stit.select`) is not in this workspace — Finding 05's "`check` passes anyway" half rests on the review report's citations (`REPORT.md:133`); only the `build_dose.py`-side non-comparison is verified here. Whether the receipt should be *built from the buffer* (STIT change) vs *asserted* (this patch) depends on STIT's `file_record` API, unseen here.
- **`runtime/cpe/bin/train_cpe_distill.py`** (`read_manifest`, `assign_independent_prompts`, `cache_audio_rows`) is not in this workspace: its dedupe/first-duplicate behaviour, prompt-selection rules (same-speaker?), `UPB_TRIM_SILENCE` inheritance, drop-vs-truncate duration semantics, row order preservation, and which fields cached rows carry (needed to finalise the digest field list in item 1) are all unverified — the report's line-64 claims about them could not be re-checked.
- **Importer-side code** (`upbn/encoder.py`, `phonetics_v2.py`, `acquire.py: twin_text/parse_layers`, pocket_tts, foundation model code) is absent; segmenter/profile/atomic internals are assessed only at their call sites.
- **`standalone/env.sh`, `budget.py`, the default donor receipt and `POOL_ADMISSION.json`** are absent; the launcher mitigation for Finding 03 is assessed from `guards.sh` logic, not from the receipt files' actual contents.
- **Historical runs/workers:** no logs, checkpoints, or queue state were inspected; "no affected run" statements are the reconciliation's, not re-derived. All counterexamples here are static — **not dynamically verified**; items 1–5 above include the fail-before demonstrations to run at implementation time.
- **Legitimate-workflow edge cases:** whether any real workflow resumes from a copied `.pt` without its `.json`, or resumes pre-patch checkpoints, is unknown from this workspace; item 1's "refuse legacy checkpoints" and item 2's sibling-index requirement should be confirmed against the workers' actual checkpoint trees before landing.