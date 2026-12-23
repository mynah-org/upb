END OF INPUT marker confirmed; 1 inlined file read (`reviews/20261223_mac_research/CONTRACT_AUDIT.md`), plus read-only inspection of live repository source files and the local `mynah-stit` branch `fix/phone-spans-contract` to verify the coordinator's post-audit fixes. Read-only scientific review only — no GO granted for pin changes, training, or deployment.

---

## 0. Verification of Coordinator's Post-Audit Fixes

### F-4 (`experiments/nc1/paired_recognition.py` + `tests/test_paired_recognition_leak.py`) — **PARTIALLY SUFFICIENT (leak closed; 4 residual defects)**
- **MEASURED** (`paired_recognition.py:21-33,115-120`; `test_paired_recognition_leak.py:22-48`): The cross-pair module-global `UNCALIBRATED` accumulation bug is closed in `main()`; regression tests genuinely verify per-readout overwrite and `pair(..., uncalibrated=...)`.
- **MEASURED residual defects**:
  1. **Fragile side-channel**: `items_of.last_uncalibrated` (`:33`) is mutated on each call rather than returned. Any external caller doing `c = items_of(p1); b = items_of(p2)` before reading `last_uncalibrated` silently clobbers `p1`'s uncalibrated set.
  2. **Hardcoded zero unpaired counts in `ALL_CALIBRATED`** (`:80-81`): `"only_candidate": 0, "only_baseline": 0` is hardcoded even when calibrated languages have unpaired items.
  3. **Item-mean vs unit-mean mismatch** (`:55`): `per_candidate` / `per_baseline` average over `known` *items*, whereas `stit.paired.compare` averages *per sentence unit* first. Whenever seed counts vary across sentences (unpaired seed or `ref_len == 0`), `per_candidate - per_baseline != per["mean_change"]`.
  4. **Inconsistent `COMPLETE` + `valid_languages` not checked** (`:29-32`): if `status == "COMPLETE"` carries a `False` entry in `valid_languages`, it is silently ignored. Also F-20 remains open (no STIT revision/path recorded in output JSON).

### S69-04 Five Files (`acoustic_leg.py`, `acoustic_probe69.py`, `acoustic_probe69c.py`, `sweep69c.py`, `freerun_decomp71b.py` + `tests/test_acoustic_leg69.py`) — **INSUFFICIENT FOR RERUN**
- **MEASURED**: The `s == j` phone-index fix and `_path_score` fix (`acoustic_leg.py:57-62,84`) are correct across all five files.
- **MEASURED remaining defects (missed or still open)**:
  1. **`viterbi_states -> None` crash in 4 of the 5 files (NEW-2)**: `acoustic_probe69.py:107`, `acoustic_probe69c.py:114`, `sweep69c.py:72`, and `freerun_decomp71b.py:70` never check `if path is None:` before `enumerate(path)`. A single short/infeasible wav crashes the entire batch with `TypeError`. (Only `acoustic_leg.py:71-76` checks `None`.)
  2. **CRITICAL — `freerun_decomp71b.py` measures the untruncated full-cap wav on head-silenced dumps (NEW-1)**: Lines `92-95` pass the full `wav` file to `measure_file(wav)` and `align_complete(..., wav, ...)` without slicing at `stop_s = frames / FPS`. On head-silenced full trajectories (which the docstring explicitly specifies, `:3`), an early-stopping item kept speaking past `stop_s` in the dumped wav — so `align_complete` tests whether the *unstopped* trajectory finished the sentence, not whether the free-run stop at `stop_s` cut off terminal phones, and `tail_lag_s` is corrupted by post-stop speech/babble.
  3. **Regression test violates CTC blank contract (NEW-4)**: `tests/test_acoustic_leg69.py:101` passes `ids_h=[2, 1, 0], ids_m=[3, 1, 0]` with `blank=0` — putting `blank` inside `targets` (violating F-14). It passes only because `viterbi_states` is stubbed; it will raise `ValueError` against a hardened `viterbi_states`.
  4. **Unfixed audit defects**: F-3(ii)–(iv) in `freerun_decomp71b.py` (`not last -> "omission"`, empty IPA `len(ids)-1 == -1` matching blanks, `+1` offset at `:99`); F-7 (`empty_span` uncounted in training in `acoustic_probe69.py:135`, `acoustic_probe69c.py:139`); F-23 (asymmetric `mm` dropped/collapsed check at `:182`/`:187`); F-35 (`n` missing beside source medians in `decide`/`decide69c`); F-14 (`vocab.get("<pad>", 0)` unchecked); F-20 (no STIT revision logged).
  5. **Docstring/code mismatch in `acoustic_probe69.py:224-225` (NEW-7)**: `context` averages LDA scores across *all* non-target phones (including consonants), contradicting its comment ("non-target vowel segments") and `acoustic_probe69c.py:226-228` (oral vowels only).

### STIT Branch `fix/phone-spans-contract` (`mynah-stit/src/stit/ctc_tail.py:149-167`, `tests/test_ctc_tail.py:310-331`) — **INSUFFICIENT AS WRITTEN (NEW-3)**
- **MEASURED**:
  1. **No `owner` parameter**: `phone_spans(path, n_phones)` hardcodes 1-to-1 `s == j` identity. It breaks for any `map_phones` output with splits (`owner=[0, 0, 1]`) or declared drops (`owner=[1]`), failing to serve `boundary_gaps`, `fr_nasal_export`, or `q_acoustic`.
  2. **Crashes on `path is None`**: `viterbi_states` returns `None` when infeasible; `phone_spans(None, n)` raises `TypeError` instead of handling or raising a clear `ValueError`.
  3. **Does not fail closed on out-of-range states**: Passing an extended-state path (`s >= n_phones`, the exact S69-04 failure mode) or `s < -1` is silently ignored rather than raising `ValueError`.
  4. **Bounding box vs internal blanks**: `(frames[0], frames[-1] + 1)` is blank-free only for 1-token phones (`test_ctc_tail.py:323`). Once extended to multi-token `owner`, a bounding box silently spans internal blank frames between a split phone's tokens.

---

## Q1. Audit Completeness & Most Dangerous Unexamined Seam

### Seam-by-seam assessment
1. **Frame-rate conversions (12.5 Hz Mimi / 50 Hz CTC / 50 Hz energy / 200 Hz DSP) — UNDERWEIGHTED**:
   - **MEASURED** (`CONTRACT_AUDIT.md` Clocks, F-29, F-34; `upbn/train_repa.py:49,69,78-85`): `train_repa.py` chunks 20 ms wav2vec2 frames ordinally (`SUB=4` from frame 0) and validates alignment only at 1-latent (80 ms) granularity (`alignment_gate`, lag ∈ {-2..2}).
   - **INFERENCE (unexamined)**: wav2vec2-XLSR-53's 7-layer CNN has stride 320 samples (20 ms) and valid-padded receptive field 400 samples (25 ms), so `T = floor((N - 400)/320) + 1` with frame `t` centered at `0.02*t + 0.0125 s` (shifted +2.5 ms vs `speech_bounds` center `0.02*t + 0.010 s` and ~1 frame shorter than `N/320`). `resample_poly(x, 16000, 24000)` vs `convert_audio` introduces up/down-sampling length rounding and filter-delay differences; `eos_replay`/`freerun_decomp71b` convert 3-dp seconds (`round((t+1)*0.02, 3)`) into non-integer 12.5 Hz frames (`end_min * 12.5`).
2. **Sample/second rounding in trim tools & trainer truncation — UNDERWEIGHTED**:
   - **MEASURED**: `CONTRACT_AUDIT.md` verified only `None` handling and exact-file-seconds trail recomputation in `build_trim_manifests*`.
   - **HYPOTHESIS (unexamined)**: (a) `int(t*sr)` vs `round(t*sr)` quantization on 24 kHz clips interacting with Mimi's 1920-sample (80 ms) frame grid (trailing pad up to 79.9 ms); (b) `upbn/train.py --max-seconds 20.0` truncation during caching — if a row > `max_seconds` has its audio truncated while keeping its terminal `is_eos` slot at `t = n`, training explicitly supervises EOS mid-utterance.
3. **EOS terminal-slot semantics across trainer, evaluator, dump, and D1 fitter — PARTIALLY EXAMINED**:
   - **MEASURED**: `upbn/train.py:181-253` (F-29) and `eos_replay.py:13-15,40-52` are internally aligned for `n >= 1`: training reads `z[n]` after feeding latent `n-1` (`normalized[:, :-1]`), and inference `stop_frame(..., countdown=1)` firing at `t=n` stops *before* keeping frame `n` (returning `n` frames kept).
   - **UNEXAMINED**: The pinned evaluator (`eval_upb_native.py`), `eos_dump.py` (exact `z[t]`/`logit[t]` alignment and `hit_max_frames` edge case when EOS fires on the final cap frame), and the worker-only D1 fitter `eos_head_refit.py` (`eos_fit_adapter.py:173`) — how `eos_head_refit.py` converts `(end_min, end_max)` into frame targets inside `zc` is completely unaudited.
4. **Speaker/seed aggregation denominators in campaign scorers — UNDERWEIGHTED**:
   - **MEASURED (NEW-6)**: `experiments/r9/v2/secondary_outcomes.py:157-160` computes `boot_ci(deltas)` over individual `(condition, filename, seed)` keys — treating multiple seeds of the same sentence as independent observations (anti-conservative CIs, contradicting `paired_recognition.py`'s sentence-unit clustering).
   - **MEASURED**: `paired_recognition.py:55` item-mean vs unit-mean mismatch; `independent_content.py:67-86` flat item pooling with no sentence/speaker clustering; `score_recognition.py` (worker-only campaign scorer) completely outside audit scope.

### Single most dangerous unexamined seam & cheap probe
- **Seam**: **Worker-staging `kab_probe.py` / `kab_probe_score.py` (plus `score_recognition.py` and `eos_head_refit.py`) vs STIT `ctc_tail` / `viterbi_states` / `owner` / `NEUTRAL` contracts.**
- **Why highest risk** (**INFERENCE** from `CONTRACT_AUDIT.md` NOT-verified + `FINDINGS.md`): It sits outside git on DGX staging, was never audited, and underpins UPB's flagship established results (Kabyle `q|k`, `zˤ`, `sˤ` acquisition & held-out composition in `FINDINGS.md`, Track S Arabic/Kabyle gates `§58–§62`, and `eos_label_dump`'s `probe_neutral` fallback in F-2). Any S69-04 analogue (`2j+1`, owner shift after drops, silent `path is None` skip, or `NEUTRAL` merge bug) there would have an order-of-magnitude larger blast radius than §69.
- **Cheap probe (0 GPU-h, <2 min on DGX CPU via `cpu.sh`, read-only)**:
  1. Record SHA-256 and inspect all occurrences of `viterbi_states`, `2 *`, `owner`, `NEUTRAL`, `logaddexp`, `to_ids`, `blank`, and `hit_max_frames` across `~/fable-upb-staging/regression/kab_acq/*.py`, `score_recognition.py`, and `eos_head_refit.py`.
  2. Run a 20-line pure-numpy synthetic `_peaky` CTC `logp` oracle (with known spans, repeated phone, split-owner phone, `NEUTRAL`-merged pair, and an infeasible 1-frame clip) directly through `kab_probe.to_ids` and `kab_probe_score.py`'s span extractor; assert exact recovered frame indices and clean abstention.

---

## Q2. Finding Triage, Retrospective Scope, and Recoverability

| Finding | Severity Assessment | Retrospective Scope & Correction vs Caveat | Rescoring Without GPU Regeneration? |
|---|---|---|---|
| **F-2** (`eos_label_dump` per-item `stit` vs `probe_neutral` mapping + unmerged vs merged `lp`, plus unblocked `collapsed`) | **CONFIRM DISTORTS; MAY INVALIDATE** label uniformity wherever both routes co-occur in one split (`eos_label_dump.py:277-288` MEASURED: `logaddexp` merge + `-1e9` shifts both `margin` and `free` path `fit`). | **Audit first (10 s CPU)**: count `phone_mapping` by language in every stored `ITEMS.jsonl`. **Caveat** qualitative PV bias-only falsification (logits ≪ thr−4 across long tails is large-margin). **Correct/re-label** any D1 `choose_shift` / `eos_fit_adapter` gate (`max_early=0.02`) or `items_gt` `Tend_GT` table (`§66`/`§71`/`§71b`/Part A) where `probe_neutral > 0%` or `collapsed > 0`. | **YES for labels & offline replay/refit** (full `wav/` and `dump/*.npz` stored; pure CPU). **NO** for any free-run confirmation audio generated with a refitted head trained on mixed labels (must re-run confirmation if such a head was used). |
| **F-4** (`paired_recognition` global `UNCALIBRATED` leak) | **CONFIRM DISTORTS** (INVALIDATES `ALL_CALIBRATED` and `recogniser_calibrated` on pairs 2..N only when an earlier pair had `PARTIAL` on a language calibrated in a later pair; per-language numeric `per`/`at_cap` values are unaffected). | Audit stored multi-pair `paired_recognition` JSONs for heterogeneous `valid_languages` across pairs. Single-pair runs and same-panel runs with identical `valid_languages` are **VALID**. Any affected multi-pair `ALL_CALIBRATED` line must be **corrected**. | **YES** (100% recoverable from stored `recognition.json` files in milliseconds). |
| **F-5** (`independent_content` abstentions scored as CER 1.0 + `None -> 0.0` floor) | **CONFIRM DISTORTS; CAN INVALIDATE** paired arm CER comparisons if abstention rates differ between arms (`independent_content.py:69-83,92` MEASURED). | All outputs are already marked `UNCALIBRATED` (exploratory, not promotion gates). Check `asr_gen.jsonl` status counts per arm: if `status != "MEASURED"` is 0, **VALID**; if non-zero, **correct** reported `mean_cer`, `mean_wer`, and `empty` counts before citing. | **YES** (100% recoverable from stored `asr_gen.jsonl` and `asr_real_*.jsonl` without re-running Omni ASR). |
| **F-6** (`secondary_outcomes` frozen `valid`, no inventory, mixed `@raw`, plus **NEW-6** unclustered seed bootstrap) | **CONFIRM DISTORTS** (INVALIDATES `all_valid` / contrast tables if `valid_languages` differed across runs or `@raw` was mixed; **NEW-6** narrows utterance CIs whenever >1 seed per sentence). | Primary Track S verdicts do not depend on `secondary_outcomes.py`. **Caveat** historical exploratory secondary tables (`del_share`, `unseen_diphone`, `P.compare` contrasts); **correct** any run where `valid_languages` differed across arms or multi-seed CIs were treated as confirmatory. | **YES** (100% recoverable from stored `recognition.json`, `recognition_input.json`, `raw_recognise` JSONLs, and `real_rows.jsonl`). |
| **F-13** (`map_phones` NFC inventory overwrite) | **CONFIRM DISTORTS (latent)** (`ctc_tail.py:182` MEASURED). | **Check `lv60/vocab.json` on DGX (1 s)**: if `len(vocab) == len({NFC(k) for k in vocab})`, retrospective impact is **ZERO**. If a collision exists on any active phone, all CTC-mapped readouts using that phone require **re-evaluation**. | **YES** (CPU CTC pass on stored wavs, if triggered). |
| **F-14** (`viterbi_states` no blank/OOV check) | **CONFIRM DISTORTS (latent)** (`ctc_tail.py:115-146` MEASURED). | Verify `"<pad>"` is `0` in `lv60/vocab.json` on DGX. If true and no target ever mapped to `0`, retrospective impact is **ZERO** (only `tests/test_acoustic_leg69.py:101` is currently defective). | **YES** (CPU only, if triggered). |
| **F-15** (`verify`/`verify_ipa` ragged keys) | **CONFIRM COSMETIC** (all in-scope consumers verified safe via `.get`/status filter). | **ZERO** retrospective impact. | N/A. |
| **F-16** (Three STIT segmentations; + UPB `phonetics_v2` = 4th, F-30) | **CONFIRM DISTORTS** cross-tool comparability; **does NOT invalidate** within-tool paired comparisons. | **Caveat** any cross-tool comparison of phone counts or PER denominators (`expected_phones` vs `phonetics.segment` vs `segmentation.segments`). Note `select.units_of` (dose selection) and `secondary_outcomes.py:72` (`diphones`) merge cross-word identical phones (`la a -> aː`): low-magnitude distortion unless cross-word identical phones dominate a panel. | **YES** (pure CPU recomputation on stored manifests/recognitions). |
| **F-17** (`genaudio.nphones` ≠ `expected_phones`) | **CONFIRM DISTORTS** cross-tool `sec_per_phone` comparability. | **Caveat** `observe-audio` / `stit_stop_summary.py` `sec_per_phone` against `boundary_gaps.sec_per_phone_ratio` or CTC phone counts. Within-panel relative comparisons are preserved up to a constant per-sentence factor. | **YES** (CPU recomputation from stored manifests/audio). |

**Unrecoverable without new GPU work**:
1. Any **free-running confirmation audio** generated from a D1 head that was fitted on mixed-mapping `ITEMS.jsonl` (F-2), if any such confirmation was run.
2. **Track C §69c `CRAND` (norm-matched random-vector negative control)** — never generated yet; required for `decide69c` to ever reach `SUPPORTED-acoustic` (`acoustic_leg.py:259-269`).
3. Any downstream training run whose training pool would change if a trim/selection rule changed (note: H1 screen was already `INCONCLUSIVE` and unpromoted).

---

## Q3. Fix Strategy & Branch-Divergence Execution

### Producer-side helper vs UPB-local fixes
- **Producer-side canonical helper in STIT IS the right hardening** — *only* if it eliminates hand-rolled state parsing rather than adding another half-baked convention (which `fix/phone-spans-contract`'s current `phone_spans(path, n_phones)` does).
- **Recommended STIT API (minimal, non-proliferating)**:
  - Make the primitive **`phone_frames(path, owner, n_phones)`** (returning `list[list[int]]` of exact labelled frames per phone `0..n_phones-1`, empty `[]` for dropped/zero-frame phones), plus an optional thin `span_summary(frames, frame_s)` returning `(start_s, end_s_exclusive, centre_frame)` with **one** pinned centre definition (closing F-21).
  - **Fail-closed invariants inside the helper**:
    - `path is None` → raise `ValueError` (callers must handle infeasibility explicitly before calling).
    - Any `s` in `path` outside `{-1} ∪ {0..len(owner)-1}` → **raise `ValueError`** (deterministically catches extended-state `2j+1` and target-length mismatches!).
    - Any `j` in `owner` outside `0..n_phones-1` → raise `ValueError`.
  - Why exact `frames` as primitive: feature poolers (`acoustic_probe69c`, `q_acoustic`) index `hidden[frames]` directly without accidentally pooling internal blanks inside split-owner phones, while boundary tools (`boundary_gaps`) take `frames[0] * frame_s` and `(frames[-1] + 1) * frame_s`.
- **Keep UPB consumer bugs UPB-local**: F-2, F-3, NEW-1, F-4, F-5, F-6, NEW-6, F-7, F-8, F-9, F-11, F-12, F-21, F-23, F-35 are UPB consumer defects and belong strictly in UPB. Do not pollute STIT with UPB-specific experiment conventions.

### Branch divergence & pin-bump execution
- **MEASURED** (`CONTRACT_AUDIT.md` Pin verification): `mynah-stit` local HEAD (`7f9641f`, base of `fix/phone-spans-contract`) diverged from the UPB pin `8b9631f3df872982909d914f60b2b949442844ff` at `986d853`. It **lacks** pin-only `select.py`, `receipt.py`, `identity.py`, and `paired.py` v3 (`3/units`, `attempted_population_upper`).
- **Execution strategy**:
  1. **DO NOT rebase UPB onto `research/phonetic-backends` or merge `fix/phone-spans-contract` as-is.** That would silently delete pin-only modules and regress `paired.py` v3 → v2 (F-20).
  2. **Branch directly from `8b9631f3df872982909d914f60b2b949442844ff`** (e.g., `upb-pin/8b9631f-contract-fixes`) and cherry-pick/author *only* the surgical, non-breaking contract fixes:
     - hardened owner-aware, fail-closed `phone_frames` / `phone_spans` in `ctc_tail.py`,
     - F-14 (`viterbi_states` blank-in-targets + OOV `ValueError`),
     - F-13 (`map_phones` NFC collision raise/flag),
     - F-36 (NFC in `select._norm_text`).
  3. **Defer metric-changing STIT refactors** (F-16 `phonetics.segment` change, F-17 `genaudio.nphones` value change, F-15 key-schema changes) to a separate versioned bump so historical comparability is not broken silently.
  4. **Decouple immediate UPB D0/D1 recovery from the STIT pin bump**: UPB's §69-family and Part A consumer fixes can run immediately against deployed pin `8b9631f` once UPB-local defects are closed, while the STIT pin patch goes through full review and owner GO.
- **Required compatibility evidence before any pin bump**:
  1. `git diff 8b9631f..<candidate_pin> --stat` proving byte-identical `paired.py`, `speech_bounds.py`, `acoustic.py`, `phonetics.py`, `recognition.py`, `asrtext.py`, `identity.py`, `receipt.py` and zero removed files.
  2. Full STIT test suite passing on `<candidate_pin>` (including pin-only `test_paired.py` v3, `test_select.py`, `test_identity.py`, plus new fail-closed/owner tests for `phone_frames` and F-13/F-14).
  3. **Zero-delta / byte-identical fixture replay**: run existing UPB consumers (`paired_recognition`, `boundary_gaps`, `build_dose`, `secondary_outcomes`, `ctc_tail.verify`) on pinned stored fixtures under both `8b9631f` and `<candidate_pin>` → **exact byte-identical JSON outputs** (0.000000 metric delta on all unchanged code paths).
  4. Symmetric deployment verification on both workers (preserving `8b9631f` rollback dir, recording SHA-256 + `git rev-parse` + env fingerprint in `docs/PINS.md`).

---

## Q4. Part A / §69 Rerun Sufficiency & Minimal Calibration Battery

### 1. Acoustic leg (§69 / §69b / §69c — D0/D1/D2)
- **MEASURED mathematical diagnosis of pre-fix §69b/§69c**: Under the old `s == 2j+1` bug, for any vowel at index `j < (L-1)/2`, `segment_features` extracted the hidden state of **unrelated phone `2j+1`** (mostly consonants/oral vowels) under phone `j`'s label; for `j >= (L-1)/2`, `2j+1 >= L` yielded an identically empty span (~50% of tokens: `1816` empty vs `1805` kept in `ACOUSTIC_LEG_RECEIPT.md:78-79`). This mathematically accounts for the ~0.53 AUC, the 1-frame median span, and `mean == centre3`.
- **Verdict on D0/D1/D2**: **NOT sufficient on the current commit, SUFFICIENT once 6 small consumer fixes land**:
  1. Handle `path is None` cleanly (count `align_infeasible`, never crash) in `acoustic_probe69.py:107`, `acoustic_probe69c.py:114`, `sweep69c.py:72`.
  2. Count and report `empty_span` during real-pool training (F-7) in `acoustic_probe69.py` / `acoustic_probe69c.py`.
  3. Check `mm.get("dropped")`/`mm.get("collapsed")` (F-23) in `acoustic_probe69.py` / `acoustic_probe69c.py`.
  4. Report `n` per source median in `decide`/`decide69c` (F-35).
  5. Fix `tests/test_acoustic_leg69.py:101` (`blank=0` inside `targets`) and assert `"<pad>" in vocab` + log `stit_commit`/`stit_file` (F-14/F-20).
  6. Retire `acoustic_probe69.py` (or fix NEW-7 `context` vowel filtering) and use `acoustic_probe69c.py` + `decide69c` (noting `CRAND` GPU generation is still required before any `SUPPORTED-acoustic` verdict).

### 2. Part A / §71b free-run decomposition (`freerun_decomp71b.py` + `decomp_analyze71b.py`)
- **Verdict**: **INSUFFICIENT — MUST BE REDESIGNED AND CALIBRATED BEFORE ANY RERUN IS INTERPRETABLE.**
- **Four MEASURED reasons**:
  1. **Untruncated audio bug (NEW-1)**: `freerun_decomp71b.py:92-95` runs `speech_bounds` and forced alignment on the full head-silenced wav rather than slicing at `stop_s = frames / FPS`. On head-silenced dumps, this measures post-stop audio and invalidates early-omission and `tail_lag_s`.
  2. **Correction to `CONTRACT_AUDIT.md` F-34**: Pre-fix `complete 0/23` was **not** caused by the ±0.15 s clock tolerance — under `2*(L-1)+1 >= L`, `last` was mathematically empty on 100% of utterances (`L >= 1`), so F-34 was never reached! Conversely, after fixing `s == len(ids)-1`, forced Viterbi *forces* a path through state `L-1` on every clip with `T >= min_frames(ids)`, cramming genuinely omitted tail phones onto the final frames and flipping `0% complete` into **vacuous near-100% complete**!
  3. **F-3(i)–(iv) still live**: `path is None` crashes; `not last` counts alignment failure as `"omission"` inside the trigger denominator; empty IPA matches blanks as `"complete"`; `fr_offset_frames = frames - (tend[fn] + 1)` shifts items by 80 ms against `eos_replay.classify` and `±1.25`-frame trigger edges.
  4. **Key/provenance hazards**: `tend[r["id"].split("|")[1]]` (`:56`) silently overwrites across seeds/conditions; `items_gt` `phone_mapping` uniformity (F-2) is unverified.

### Minimal calibration battery for redesigned Part A completeness classifier
- **Measure**: Evaluate **`stit.ctc_tail.verify`** posterior/margin (`p_complete`, `p_missing_ge_m`, `margin_per_phone`, `fit`, `prefix_rate`) strictly on the **stop-sliced audio prefix `[0, stop_s]`** (`x[:int(round(frames / FPS * sr))]` for head-silenced dumps, failing closed if dump metadata is missing; keep `fr_offset_frames = frames - tend[fn]` without `+1`, keyed by full `condition|filename|seed`). Also record `prefix_trace` margin on the same slice if post-speech babble occurs before late stops.
- **Controls (real speech from BOTH `pt` and `pv` languages, speaker-disjoint, common-denominator accounting with abstentions counted as not-complete — fixing F-9, cuts by phone index via `owner`)**:
  1. **`COMPLETE_REAL`**: intact real recordings → gate: **complete recall ≥ 0.90** (report abstention share separately).
  2. **`TRUNC_ONLY_30` & `TRUNC_ONLY_LAST2`** (cut at 70% of phones and before the last 2 phones) → gate: **false-complete ≤ 0.10** on both.
  3. **`TRUNC_ONLY_LAST1`** (cut before the final 1 phone) → **diagnostic/calibration curve** (explicitly test `min_missing=1` vs `2` because `verify`'s default `min_missing=2` cannot flag a 1-phone cut!).
  4. **`WRONG_FINAL_COMPLETE`** (complete audio, last reference phone substituted) → gate: **false-omission ≤ 0.15** (separates mispronunciation/breathy coda from genuine truncation).
  5. **`TRUNC_30_BABBLE` vs `BABBLE_TAIL`** (only required if late stops contain post-content babble inside `[0, stop_s]`) → gate: **`TRUNC_30_BABBLE` false-complete ≤ 0.10** (directly tests whether sum-over-paths `verify` is fooled by babble vs best-path `prefix_trace`).
- **Locking rule**: Fix `(min_missing, p_flag / margin_threshold, fit_floor, min_rate)` on the calibration battery **blind to Part A free-run rows**; fail closed (`INCONCLUSIVE-measurer`) on either language if any gate misses.

---

## Q5. Producer-Consumer Contract Testing Regime

### Regime to mandate for STIT ↔ UPB
1. **Real-STIT contract tests on shared ground-truth micro-oracles (NO hand-rolled STIT mocks)**:
   - Ship a tiny pure-numpy fixture helper in STIT (peaky CTC `logp` with exact ground-truth spans covering: repeated phone, split-owner phone, declared-drop phone, zero-frame phone, infeasible short clip → `None`; 1.807 s + silent wavs for `speech_bounds`/`acoustic` returning `None` ends; `PARTIAL` + `COMPLETE` readouts; NFD/NFC text pairs).
   - Replace every fake STIT stub in UPB tests (`test_acoustic_leg69`, `test_listening_gallery`, `test_boundary_gaps`, `test_retention_curves`) with calls to the **real pinned STIT module** on those fixtures.
2. **Fail-closed boundary assertions at both ends**:
   - STIT raises on invalid state/target/vocab inputs (F-13, F-14, out-of-range states in `phone_frames`).
   - Every UPB consumer asserts required vocab keys (`"<pad>" in vocab`), checks `status == "MEASURED"` and `is not None` explicitly (banning `or ""` / `or 0.0` on nullable metrics), and writes `stit_commit` + `stit_file` into output JSONs.
3. **Convention-flip mutation checks**:
   - Every consumer touching alignment/bounds/readouts pins at least one test that fails if you flip `s == j` ↔ `s == 2j+1`, `owner` split ↔ identity, `None` ↔ `len/sr`, `ABSTAINED` ↔ `""`, or multi-pair call order.
4. **No silent `importorskip` on contract tests in CI**:
   - Provide one explicit contract-test invocation with `PYTHONPATH=<pinned_stit>/src` that **fails** (not skips) if the pin is absent.

### Highest bug-detection per effort (ONE element)
- **Running every UPB consumer's pure core directly against the real pinned STIT package on 5-line ground-truth synthetic fixtures (banning hand-written STIT test doubles).**
- **Justification (MEASURED)**: STIT's core is pure Python + NumPy (milliseconds on Mac, zero torch). `CONTRACT_AUDIT.md` showed 3 UPB test doubles actively encoded wrong producer semantics (`speech_end_s_est = len/sr` instead of `None`, always-`None` viterbi, `[min, max]` interval), and `test_acoustic_leg69.py:101` passed invalid `blank=0` inside `targets` only because `viterbi_states` was stubbed. Eliminating fake STIT stubs would have caught S69-04, F-3(i)–(iii), F-4, F-5, F-12(ii), F-14, F-21, and F-36 at near-zero maintenance cost.

### Explicitly DO NOT build
- **Do NOT build** a cross-repo IDL/Protobuf/Pydantic serialization layer or mock-generation framework (high boilerplate, doesn't stop semantic convention mistakes like `2j+1` or untruncated wav slicing).
- **Do NOT build** a monolithic UPB "STIT facade" re-wrapping all STIT functions (creates a second seam that drifts from the pin).
- **Do NOT build** silent auto-converters between the 3 STIT segmentations or between `speech_bounds` and `acoustic` clocks (silent coercion masks scientific non-comparability; fail-closed naming is cheaper and safer).

---

## Summary Tables & Verdict

### Confirmed / Refuted per Major Finding

| ID | Status | Classification / Refinement |
|---|---|---|
| **F-0** (S69-04 `2j+1`) | **CONFIRMED** | **INVALIDATES** §69/69b/69c failure reasons & §71b Part A trigger; mathematically explains both `0/23 complete` and ~0.53 AUC / ~50% empty spans. Fix incomplete until NEW-1..NEW-4 closed. |
| **F-2** (`eos_label_dump` dual route) | **CONFIRMED** | **DISTORTS / MAY INVALIDATE** D1 uniformity where mixed; audit `phone_mapping` in stored `ITEMS.jsonl` first. |
| **F-3** (`freerun_decomp71b` bugs) | **CONFIRMED + EXTENDED** | **INVALIDATES** Part A rerun alongside **NEW-1** (untruncated wav on head-silenced dumps) and forced-Viterbi vacuity; `path is None` crash also hits `acoustic_probe69`, `acoustic_probe69c`, `sweep69c` (**NEW-2**). |
| **F-4** (`paired_recognition` leak) | **CONFIRMED (PATCHED W/ RESIDUALS)** | **DISTORTS** multi-pair `ALL_CALIBRATED`; leak fixed, but **NEW-5** (`ALL_CALIBRATED` hardcoded 0 unpaired, side-channel attr, item-vs-unit mean) remains. |
| **F-5** (`independent_content` CER 1.0) | **CONFIRMED** | **DISTORTS / CAN INVALIDATE** asymmetric-abstention arm comparisons; 100% rescorable from stored `asr_gen.jsonl`. |
| **F-6** (`secondary_outcomes` frozen `valid`) | **CONFIRMED + EXTENDED** | **DISTORTS** exploratory tables; **NEW-6** adds unclustered multi-seed utterance bootstrap (`boot_ci`). 100% rescorable. |
| **F-7, F-8, F-9, F-11, F-12, F-21, F-23, F-35** | **CONFIRMED** | **DISTORTS / COSMETIC** as graded in audit; F-7, F-23, F-35 must close before D0/D1; F-9 must close before Part A calibration. |
| **F-13, F-14** (STIT NFC collision, `viterbi_states` blank/OOV) | **CONFIRMED (LATENT)** | **DISTORTS (latent)** pending 1-second check of `lv60/vocab.json` on DGX; zero retrospective impact if vocab is clean. |
| **F-15** (`verify` ragged keys) | **CONFIRMED** | **COSMETIC** today; safe to normalize later only with byte-identical fixture checks. |
| **F-16, F-17, F-30** (multiple segmentations / `nphones`) | **CONFIRMED** | **DISTORTS** cross-tool counts/rates; within-tool paired comparisons intact. |
| **F-18, F-19, F-20, F-29, F-36** | **CONFIRMED** | **DISTORTS / REPRODUCIBILITY**; F-20 (unpinned STIT revision + branch divergence) is an immediate operational blocker for any pin bump. |
| **F-34** (§71b `complete 0/23` mechanism) | **PARTIALLY REFUTED** | Clock mismatch (±0.15 s) is a real calibration defect for *future* runs, **NOT** the cause of pre-fix `0/23` (which was 100% deterministic under `2*(L-1)+1 >= L`, so F-34 was never reached). |
| **NEW-1..NEW-7** (found in live source) | **MEASURED NEW** | **NEW-1** (`freerun_decomp71b` untruncated wav), **NEW-2** (`path is None` crash in 3 §69 probe/sweep scripts), **NEW-3** (`phone_spans` lacks `owner`/fail-closed checks), **NEW-4** (`test_acoustic_leg69` blank in targets), **NEW-5** (`paired_recognition` residuals), **NEW-6** (`secondary_outcomes` unclustered seeds), **NEW-7** (`acoustic_probe69` context includes consonants). |

### Corrected Blast Radius (S69-04-Family & Audited Consumers)
- **VALID (unaffected)**: Track C §68 representation-leg readout (`A2_READOUT_RECEIPT.md`); §66 / §71 / §71b `RATE_SLOW` / `TRUNC_ONLY` GPU counterfactuals (subject to F-2 `phone_mapping` verification of `items_gt`); `boundary_gaps` forced path, `fr_nasal_export` (except 1-frame even-span centre drift F-21), `build_trim_manifests*`.
- **SUPERSEDED (no-claim verdicts stand; stated failure reasons invalid)**: §69 CTC contrastive calibration failure (`0/8`), §69b real-speech LDA AUC (`0.529`), §69c front-end sweep (`AUC max 0.579`, `median span 1`, `empty_span 1816`).
- **INVALID (requires redesign + calibration before rerun)**: §71b Part A free-run stop decomposition (`complete 0/23`) and its architectural trigger readout.
- **REQUIRES AUDIT / POSSIBLE RESCORE (0 GPU-h, from stored artifacts)**: D1 `ITEMS.jsonl` (`phone_mapping` split, F-2); multi-pair `paired_recognition` JSONs (`ALL_CALIBRATED`, F-4); `independent_content` summaries (`status != "MEASURED"` counts, F-5); `secondary_outcomes` tables (heterogeneous `valid_languages` / multi-seed CIs, F-6/NEW-6).
- **UNVERIFIED (DGX check required before authoritative claims)**: Deployed DGX copies of §69 scripts, worker-only `kab_probe.py` / `kab_probe_score.py` / `score_recognition.py` / `eos_head_refit.py`, and `lv60/vocab.json` NFC/`<pad>` checks (F-13/F-14).

### Final Verdict
**THE PIN-BUMP + RERUN PLAN IS INSUFFICIENT AS CURRENTLY SCOPED AND MUST BE EXTENDED** before execution (no GO granted here):
1. **Extend STIT patch**: Replace `fix/phone-spans-contract` with a clean branch off pin **`8b9631f3df872982909d914f60b2b949442844ff`** implementing owner-aware, fail-closed `phone_frames`/`phone_spans` + F-13/F-14 + byte-identical compatibility proof (never merge `research/phonetic-backends` onto the UPB pin).
2. **Extend §69 consumer fixes before D0/D1**: Close `path is None` crashes (NEW-2), F-7, F-23, F-35, F-14/F-20, and `test_acoustic_leg69.py:101` (NEW-4) against real pinned STIT; run D0 deployed-hash & `lv60/vocab.json` audit first (decoupled from any STIT pin bump).
3. **Redesign Part A before any rerun**: Fix untruncated wav evaluation (NEW-1) by slicing head-silenced dumps at `stop_s`, fix F-3(i)–(iv) and F-2 `items_gt` provenance, replace forced-Viterbi reachability with `stit.ctc_tail.verify` (and babble-checked margin) locked on the minimal real-speech + `TRUNC_ONLY` calibration battery, and fail closed if calibration misses.
4. **Run the 2-minute DGX audit of worker-only `kab_probe*` / `score_recognition.py` / `eos_head_refit.py` and stored F-2/F-4/F-5 artifacts** to close the highest-leverage unexamined seam.
