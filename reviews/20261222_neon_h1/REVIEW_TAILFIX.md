Independent read-only review — tracking the freeze-trunc tail refusal through plan, fallback, trace and receipt.

Structure confirmed — now checking ordering, endpoint selection and receipt guards for any accidental downgrade.

## Verdict: **PASS WITH FINDINGS**

No implementation defect found in the supplied code by inspection. The one substantive finding is test coverage: the new test pins the exception type in `stretch_plan`, but none of the `vl_wrap` behaviour that constitutes the actual fix is pinned.

### Findings

**1. [INFO — verified] Exception ordering and narrowing (`tf_eos.py:197, 232-234, 537-564`)**
- `StretchTailRefusal(ValueError)` has exactly one raise site, guarded by `kind == "freeze-trunc" and tend_eff - ins <= k`.
- `except StretchTailRefusal` (`:540`) precedes `except ValueError` (`:553`), so the subclass is caught first; all other plan refusals remain plain `ValueError` → `RuntimeError` fail-closed: kind-0 frames (`:211`), unknown kind (`:215`), delete frames (`:218`), non-25 frames (`:220`), degenerate tend/ins (`:224`, checked *before* the tail check, so a degenerate freeze-trunc item still crashes plain), delete degenerate (`:228`).
- The `try` wraps only the `stretch_plan` call. `stretch_stream` is in the `else` clause (`:555-558`), unreachable when the refusal is raised.

**2. [INFO — verified] Fallback stream is exactly the BASE stream (`tf_eos.py:533, 544-547` vs `:568, 572-577`)**
- Fallback: `n_req = trim_length(1.0, end_min, end_max)`, `trim_len_val = clip_trim(n_req, gt_len_full)`, `gt[:trim_len_val] + silence_latents(25)`, `sil_len = 25`. The v3 BASE branch with `trim_frac=1.0, silence_n=25` computes the identical `n_req`, `trim_requested`, `trim_len_val`, slice, and silence append (stretch runs forbid `--trim-frac/--silence-continue`, `:189-191`, so the literal `1.0`/`25` are the only possible values).
- Recording matches BASE semantics: `trim_requested = n_req` (unclipped), `trim_len = trim_len_val`, arm `gt_len = trim_len_val` (`:591-594`; silence not counted in `gt_len`, same as BASE).
- Endpoint selection (`:714-721`): `stretch_endpoint` is called only when `stretch_applied`; tail-refused items keep `stretch_applied=False, manip_tend=None` (defaults `:527-529`, untouched in the handler) and take `silence_endpoint(exact, trim_len, 25)` — the BASE endpoint at the same anchor.
- Stream identity is latent-for-latent; trace *metadata* intentionally differs (`stretch_kind="freeze-trunc"`, `tail_refused=True`, `tend_eff`/`ins` populated, `trim_frac=None`).

**3. [LOW — reliance] Paired-denominator exclusion depends entirely on downstream filtering (`tf_eos.py:549-552, 714-721, 733-743`)**
- Within this file the discriminators are correct and consistent: `stretch_applied=False`, `tail_refused=True`, `manip_tend=None`, and `d_orig`/`d_manip`/`j_fire`/`fire_during_insert` are `None` via `.get` on the `silence_endpoint` dict (which lacks those keys), so no `KeyError`.
- However, refused traces *do* populate `tend_eff`, `ins`, `trim_len`, `silence_len=25`, `window_fired`, `logit_silence_k*`, `cls`, and `fired`. Any downstream filter keyed on tend/ins/window presence rather than `stretch_applied` would admit them. This is the stated design ("applied items only"), and for applied freeze-trunc `manip_tend == tend_eff`, so `manip_tend is None` is doing real work as a safeguard — but the readout code itself was not supplied (see below).

**4. [INFO — verified, with a LOW accounting note] Receipt integrity (`tf_eos.py:667-683, 763-769`)**
- All-refused freeze-trunc run: `n_stretched == 0` sets `receipt["error"]`, `ok=False` → status `FAILED`, return 1, and `tf_traces.jsonl` is not written. Fail-closed, as required.
- Mixed run: `n_stretched > 0` passes the guard and completes with `n_stretch_tail_refused` (`:672-674`), `n_stretch_unapplied` superset (`:669-671`), and `n_stretched` recorded. The guard is only `> 0` — a run with 1 applied and many refused still completes; the counts are recorded for the readout to judge, but there is no minimum-applied-fraction enforcement.
- [LOW] Clipped tail-refused items are invisible in the clipped counts: `n_trim_clipped` excludes all stretch runs (`:655-660`) and `n_stretch_clipped` counts applied items only (`:675-680`). Derivable from traces (`trim_requested > trim_len` + `tail_refused`), but not surfaced in the receipt.

**5. [MEDIUM — test gap] New test pins the subclass and geometry, but not the fix (`test_tf_eos_stretch.py:223-233`)**
- Pinned: `Tend=36` (ends 2.88/2.88 × 12.5 fps), `ins=18`, `tail=18 ≤ 25` raises `StretchTailRefusal`; subclass-of-`ValueError` asserted; `freeze` on the same geometry still plans with `manip_tend=61`.
- Surviving `vl_wrap`-level mutations (no test exercises `vl_wrap`, which is nested inside `main`/`load_tf`): swapping the except order (subclass handler unreachable — the original pv crash returns); feeding full untrimmed GT instead of `gt[:trim_len_val]`; omitting the silence append or setting `sil_len=0`; setting `stretch_applied=True` or `manip_tend=trim_len_val` (denominator contamination); wrong `ins`/`tend_eff` recording; missing receipt count or trace field; removing the `n_stretched==0` guard.
- Also unpinned: the subclass at the exact boundary `tail == K`. The pre-existing refusal test (`test_tf_eos_stretch.py:94`) asserts only `ValueError` there, so a mutation raising plain `ValueError` at `tail == K` and the subclass only at `tail < K` would pass both tests while crashing `tail == K` items in `vl_wrap`.

**6. [INFO — verified] Scope (`tf_eos.py:209-237, 530, 555-564`)**
- `base`/kind-0 never enters the stretch branch; `freeze`/`silence`/`delete` plans, degenerate checks, and plain-ValueError paths are unchanged; freeze-trunc with `tail > K` (pt-panel items) falls through to the untouched applied path (`manip_tend = tend_eff`, stretch stream, `stretch_endpoint`).
- Only additive changes elsewhere: `tail_refused` default in every arm's `stretch_info` (`:529`), trace field for all runs (`:734`), and `n_stretch_tail_refused` in the receipt (0 for non-stretch runs, `:672-674`).

**7. [LOW] Duplicated plan arithmetic in the handler (`tf_eos.py:549-552` vs `:221-222`)**
- `tend_eff`/`ins` are recomputed in the except block rather than carried on the exception. Currently identical (`trim_len_val` equals the plan's clipped `tend_eff`), but a future change to the plan's ins/clip formula would silently drift the refused-item recording.

### Could not verify
- **Test execution**: read-only review; the test imports `experiments/r9/next/tf_eos.py` relative to a repo layout (`test_tf_eos_stretch.py:16-20`) that does not match the flat review directory, so I verified the Tend=36 geometry arithmetically rather than by running pytest.
- **Downstream paired readout**: not supplied. Exclusion of refused items rests on it filtering by `stretch_applied` (finding 3); within-file fields support that, but the actual denominator code could not be checked.
- **Live evaluator/TTS behaviour**: stream identity is proven at the code level only; no run on the pv or pt panels was available.
- **Other callers of `stretch_plan`** outside `vl_wrap`, and whether receipt/trace consumers tolerate the new additive fields — outside the two supplied files (grep of `tf_eos.py` shows a single raise/catch site).