Independent read-only review of TF v3 — tracing every changed path against v1/v2, flag validation, silence encoding, and the sec.64c preregistration.

## Verdict: **PASS WITH FINDINGS**

No measured blocker for the intended invocation — exact-token `--trim-frac {1.0,0.5}` + `--silence-continue 25` on judged items. The hook/endpoint indexing, judged-only silence feeding, and FPS fail-closed behaviour are correct in the main path. The findings below are mostly fail-open audit gaps around that main path: `=`-form flags, non-preregistered silence lengths, censored-window semantics, an unguarded trim-length overflow, and an all-unjudged run that still reports `COMPLETE`.

Measured facts are distinguished from hypotheses (worker/evaluator behaviour that cannot be verified from the exported files: only `tf_eos.py`, `eos_replay.py`, `test_tf_eos_v3.py`, and the sec.64c excerpt are present — no prior v1/v2 copy, no evaluator, no `pocket_tts`).

---

### Q1. Flags absent ⇒ v1/v2 behaviour unchanged?

**Generation effect: yes. Artefact bytes: no.**

- `parse_tf_v3_flags` returns `(None, 0)` (`tf_eos.py:65-97,139`). The trim-frac branch — including the nested silence append (`tf_eos.py:348-358`) — is skipped; the v2 `--trim-content-end` branch (`tf_eos.py:359-365`) is unchanged. The hook (`tf_eos.py:275-286`, feeds `gt[k-1]` at step `k`, `k=0` unmodified) sees the same `gt` tensor content/length, so trajectories are identical.
- `gt_len` semantics preserved: `tf_eos.py:370-371` yields trimmed `n` for v2, full length otherwise; traced at `tf_eos.py:452`.
- Evaluator argv stripping (`tf_eos.py:385-396`) adds `--trim-frac`/`--silence-continue` to the skip set; when absent the loop appends `rest` verbatim and `sys.argv` is identical.
- **Not byte-for-byte:** marker gains `trim_frac`/`silence_continue` (`tf_eos.py:243-244`), receipt gains both (`tf_eos.py:408`), and each trace row gains `gt_len_full`, `trim_len`, `silence_len`, `trim_frac`, `window_*`, `logit_silence_k*`, `tend_frames` (`tf_eos.py:453-465`) — inserted mid-object, with schema strings unchanged (`tf_eos.py:241,405`). Legacy field *values* are unchanged; file bytes are not. Note also that with v2 trim alone, `trim_len` is non-null (`tf_eos.py:365`), so the new endpoint fields become non-null even in a v2 cell unless the consumer checks `trim_frac`/`silence_len`.

### Q2. Flag validation fail-closed?

Mostly, for exact tokens. `_arg` (`tf_eos.py:38-43`) refuses `=` forms, duplicates, and missing values **when called**. Enumerated:

- **Refused (measured):** duplicate `--trim-frac` (`tf_eos.py:39,79`, tested `test_tf_eos_v3.py:42`); duplicate `--silence-continue` (`tf_eos.py:88`) and duplicate `--trim-content-end` (via `tf_eos.py:137-138`); missing value at end for frac/silence/content-end (`tf_eos.py:41-42`); value-is-a-flag for frac/silence (float/int parse fails, `tf_eos.py:81-83,90-92`); unknown frac incl. `0.75`, `abc`, `nan` (`tf_eos.py:84-85`); silence `>0` without frac (`tf_eos.py:95-96`); both trims with content-end `==\"1\"` (`tf_eos.py:75-76`); negative/non-integer silence (`tf_eos.py:93-94`, `test_tf_eos_v3.py:45-46`).
- **Slips through (measured code, Finding 1):** `--trim-frac=1.0`, `--silence-continue=25`, `--trim-content-end=1` alone — `in rest` exact-token checks (`tf_eos.py:72,87,137`) are false, `_arg`'s `=` check never runs, and the stripping loop (`tf_eos.py:391-392`) only removes exact tokens, so they leak into the evaluator argv (`tf_eos.py:396`) while the marker records defaults off.
- **Loose spellings accepted (measured):** `float()` makes `\"1\"`, `\"01\"`, `\"1e0\"`, `\"0.50\"`, `\"+1.0\"` all canonicalise to `1.0`/`0.5` (`tf_eos.py:80-85`); `int()` accepts `\"+25\"`, `\"025\"` (`tf_eos.py:89-91`). Numerically identical cells, raw spelling preserved in marker `evaluator_args` (`tf_eos.py:241`) — minor at most. Symmetrically, `--trim-content-end 01`/`true`/`1.0` is silently **off** (`== \"1\"` only, `tf_eos.py:73-74,137-138`).
- **Zero silence:** `--silence-continue 0` is accepted with or without frac (`tf_eos.py:95` requires `sil > 0` to refuse) and is indistinguishable from absent in the marker — effect-identical, provenance-ambiguous.
- **Any `S ≥ 0` accepted**, not just the preregistered 25 (Finding 2).

### Q3. Silence encoding identical to GT?

**Yes, measured.** Both paths call the same `_normalize` closure (`tf_eos.py:302` for GT, `tf_eos.py:318` for silence): same `[None]` batching, same move to `fl.bos_emb.device`, same `.float()`, same `emb_mean`/`emb_std` subtraction (`tf_eos.py:304-309`). Silence is built as `torch.zeros(1, int(tts.sr*3))` and passed through the same `convert_audio(wav, sr, tts.sr, 1)` signature (`tf_eos.py:317` vs `:301`), at native rate. Shape guard is shared (`raw.shape[-1] != fl.ldim`, `tf_eos.py:307-308`), and `lat[:n]` is length-checked (`tf_eos.py:320-322`). The cache is per-`load_tf` closure (`tf_eos.py:311`), slice views are copied by `torch.cat` (`tf_eos.py:357`) and never mutated by the hook. *Hypothesis (unverifiable in export):* a `convert_audio` that squeezes channels on the `sr == target` branch, or peak-normalises (division by zero on all-zeros), would diverge — no finite-value check exists (`tf_eos.py:313-323`); the preregistered one-entry smoke (`SUPERVISED_TRACK.md:30-31`) is the verification point on the worker.

### Q4. Index convention consistent?

**Yes for the preregistered cell.** Hook: step 0 unmodified, step `k ≥ 1` feeds `gt[k-1]` (`tf_eos.py:279-286`), so the last GT-influenced logit is `exact[trim_len]` and silence step `trim_len+k` feeds silence frame `k-1`, giving logit `exact[trim_len+k]` — exactly `silence_endpoint`'s `idx = trim_len + k` (`tf_eos.py:125-126`) and window `logits[trim_len+1 : trim_len+1+12]` (`tf_eos.py:121`), i.e. indices `trim_len+1 … trim_len+12`, matching `SUPERVISED_TRACK.md:23-26,33-36`. Boundary: `len == trim_len+13` ⇒ full window, `k12` present; `len == trim_len+12` ⇒ 11 values, `window_censored=True`, `k12=None`; `len == trim_len+1` ⇒ empty segment, `window_fired=False`, `window_censored=True`. **Caveat (Finding 3):** for a *partial* segment containing a logit `> -1`, code sets `window_fired=True` **and** `window_censored=True` (`tf_eos.py:122-123`).

### Q5. Silence fed while `trim_len` null, or trim unrecorded?

**No (measured).** Silence concatenation is nested inside the judged gate (`end_min` and `end_max` both present, `tf_eos.py:349-350`) *after* `trim_len_val = n` (`tf_eos.py:355-358`); unjudged items keep full `gt`, no silence, endpoint all-`None` (`tf_eos.py:119-120`), per `SUPERVISED_TRACK.md:16-17`. Trim is recorded in the arm (`tf_eos.py:373`) and trace (`tf_eos.py:454`); config is in marker/receipt (`tf_eos.py:244,408`). Exceptions during trim/silence (`n ≤ 0`, `tf_eos.py:352-353`; short silence, `tf_eos.py:321-322`) occur before arming and abort the run (Finding 5 covers aggregates). Two caveats: effective trim when `n > len(gt)` (Finding 4), and `gt_len` excludes silence (`tf_eos.py:370-371,452` vs `silence_len` at `:455`) — the fed sequence length is `gt_len + silence_len`.

### Q6. FPS assert placement fail-closed?

**Yes, with timing caveats.** `er.FPS != FPS` (12.5 both, `eos_replay.py:36`, `tf_eos.py:59`) sets `receipt[\"error\"]` and `ok=False` (`tf_eos.py:420-423`); trace writing is guarded by `if ok:` (`tf_eos.py:466-474`), so **no `tf_traces.jsonl`**; status is `FAILED` (`tf_eos.py:475`), receipt written (`tf_eos.py:476-477`), exit 1 (`tf_eos.py:481`). This matches “asserted at receipt” (`SUPERVISED_TRACK.md:15-16`) — but discovery is *after* the full generation (`tf_eos.py:398-399`), and the evaluator's own outputs plus `TF_MARKER.json` (`tf_eos.py:240-250`) already exist. Also the assert/import block is outside the `try` (`tf_eos.py:398-403`): an import failure at `tf_eos.py:420` aborts before any receipt (Finding 8).

### Q7. Do the tests pin the failure modes?

**Partially.** Real pins: refusals (frac values, fouble frac, silence-alone, content-end+silence, negative/fractional silence, both trims — `test_tf_eos_v3.py:38-51`); hand-computed `trim_length` (`test_tf_eos_v3.py:54-60`); silence `k` indexing with distinctive logits (`test_tf_eos_v3.py:63-71`); strict `> -1` (`test_tf_eos_v3.py:74-81`); censored-short and null-trim (`test_tf_eos_v3.py:84-98`). No test is literally tautological. **Gaps:** window slice bounds are not uniquely pinned (shifting the window start by ±1 still passes `test_tf_eos_v3.py:63-91`; the `k12`-in-window inclusion is masked by other `> -1` values); no empty-segment, exact-boundary, partial-firing-censored, or `trim_len > len(logits)` cases; no missing-value, duplicate-silence, `=`-form, spelling-variant, or `S ≠ 25` refusal cases; the hook itself (`tf_eos.py:275-286`), judged/unjudged nesting, FCF/FPS, encoding, argv stripping, and receipt/marker contents are entirely untested (pure helpers only). `test_parse_refusals` asserts any `SystemExit` without message match (`test_tf_eos_v3.py:49-51`).

### Q8. Other defects

Shared state is clean (pure endpoint, read-only cache, `rest` never mutated, `tf_eos.py:106-127,313-323,385-396`). Generation-phase exceptions are caught and receipted as `FAILED` (`tf_eos.py:398-412`); post-run exceptions are not (Finding 8). Marker is strong (`tf_eos.py:240-250`: raw args, ordered filenames, both configs, evaluator/items/manifest hashes, fsync) but records no wrapper-code hash, FPS value, or silence-encoding parameters, and schema versions_q were not bumped (`tf_eos.py:241,405`). Receipt lacks `n_trimmed`/`n_silenced` aggregates (Finding 5) and `trim_content_end` (marker only). `round()` ties-to-even (`tf_eos.py:103,361`) vs unspecified prereg “round” (`SUPERVISED_TRACK.md:14`) is an ambiguity the tests avoid (`test_tf_eos_v3.py:54-60` has no `.5` ties); internal consistency is safe since the endpoint uses the recorded `trim_len`.

---

## Findings

1. **Major — `=`-form own flags escape validation and leak to the evaluator.** `tf_eos.py:72,87,137-138,391-396`. *Scenario (measured code; evaluator behaviour hypothesis):* `--trim-frac=1.0 --silence-continue=25` parses as `(None, 0)`, marker records defaults off, tokens reach the evaluator in `sys.argv`. If the pinned evaluator uses `parse_known_args`/manual parsing, the run completes as a v1 cell; if strict `argparse`, it fails as `FAILED` — either way the wrapper itself is not fail-closed here, unlike `--tf-out`/`--items` which call `_arg` unconditionally (`tf_eos.py:135-136`).

2. **Major — preregistered `S=25` not enforced; endpoint mislabels free tails.** `tf_eos.py:86-96,121-126`; `SUPERVISED_TRACK.md:18,27-28`. *Scenario (measured):* `--trim-frac 1.0 --silence-continue 0` (explicitly accepted, `test_tf_eos_v3.py:34-35`) or `S=3` runs, yet `logit_silence_k6/k12` are populated from free-tail steps because `silence_endpoint` takes no `silence_len`. Recorded in marker/receipt/trace (`tf_eos.py:244,408,455`), so auditable, but nothing fails closed against the preregistered cell.

3. **Major — `window_fired` can be true on a censored window.** `tf_eos.py:121-126`, contradicting the literal preregistration “a run ending before the window fills … never counts as firing” (`SUPERVISED_TRACK.md:33-36`) and the docstring (`tf_eos.py:113-114`). *Scenario (measured):* `len(logits) = trim_len+5` with one `-0.5` in the partial segment ⇒ `window_fired=True, window_censored=True`. Correct only if the analysis filters `window_censored=False` first — not enforced anywhere; the censored test uses all `-5.0` logits and cannot distinguish (`test_tf_eos_v3.py:84-91`).

4. **Major — no guard that `trim_len ≤ encoded GT length`.** `tf_eos.py:351-358` (also v2 at `:360-365`). *Scenario (measured code, conditional frequency):* `n = gt_len_full + 1` (labelled end ≈ audio end, encoder frame-count rounding) ⇒ slice is a no-op, silence actually starts one step earlier than the endpoint assumes (`tf_eos.py:281,125`), shifting every silence-relative logit by one. Detectable post-hoc via `gt_len > gt_len_full` (`tf_eos.py:370-373,452-453`) but the run still reports `COMPLETE`.

5. **Major — all-unjudged / never-applied-silence runs report `COMPLETE`.** `tf_eos.py:348-358,410-412,475`. *Scenario (measured):* wrong items file or unlabelled smoke entry ⇒ every row `trim_len=null, silence_len=0$, endpoint null`, and a huge `--silence-continue` is never length-checked (`tf_eos.py:320-322` only reachable via `:357`), yet status is `COMPLETE`. Per-trace fields reveal it; receipt status does not.

6. **Minor — loose value spellings.** `tf_eos.py:73-85,89-94,137-138`. Frac `\"1\"`/`\"01\"`/`\"1e0\"` accepted as `1.0`; `--trim-content-end 01` silently off (marker records `false`, `tf_eos.py:243`); `--trim-content-end` followed by a flag token is consumed as a non-`\"1\"` value, misaligning argv stripping (`tf_eos.py:387-395`). Canonical values in receipt/marker mitigate the frac/silence cases.

7. **Minor — additive schema change without version bump or wrapper hash.** `tf_eos.py:240-250,405-409,450-465`. Marker/receipt schema strings unchanged despite new fields; new fields inserted mid-object break byte comparisons with v1/v2 artefacts; no `tf_eos` code hash/commit recorded, so the endpoint definition cannot be pinned from artefacts alone (evaluator/items/manifest hashes only). `gt_len` also silently changes meaning under silence (excludes `silence_len`, `tf_eos.py:370-371`).

8. **Minor — post-run section unprotected; FPS check is late.** `tf_eos.py:398-403,420,444-465,476-477`. *Scenario (measured):* `eos_replay` import failure, or a partially-labelled item (`end_min` present, `end_max` null — `tf_eos.py:349-350` treats it unjudged for trim but `tf_eos.py:445-448,464-465` dereferences `end_max`; valid items from `label_item` are both-null or both-numeric, `eos_replay.py:104-116`) raises before `TF_RECEIPT.json` is written, leaving marker + evaluator outputs but no receipt. FPS mismatch itself is fail-closed (Q6) but only discovered after generation.

9. **Minor — test gaps as detailed in Q7.** `tests/test_tf_eos_v3.py:38-98`. The claimed mutation targets in the test docstring (`test_tf_eos_v3.py:4-8`) — window off-by-one, silent wrong cell via malformed flags, hook/index consistency — are pinned only for the pure `k`-index arithmetic, not for the window bounds, `main()` argv handling, hook feeding, judged gating, FPS, or encoding.