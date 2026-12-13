Read-only review of `resume_checks.py` against the trainer spec — tracing each check, its cadence/digest logic, and test gaps for counterexamples.

Core functions show several silent-pass holes (None==None, null index, digest collisions). Now checking which trainer fields survive caching and how the derived pools are built.

# Read-only review: `upbn/resume_checks.py` (trainer revision 8a, unwired)

Static review only; nothing modified, no tests executed. Counterexamples are traced from the code against `TRAINER_PATCH_SPEC.md` items 1–4 and `docs/RECOVERY_CHECKPOINTS.md` §8.1–8.3. For valid, trainer-shaped inputs most functions do what the spec says; the defects below are the inputs on which they fail open (return “no problem”) or crash instead of refusing.

---

## 1. `effective_pools_digest` — `upbn/resume_checks.py:28-41`

**[HIGH] Missing fields are hashed as null, so a cache that strips fields collapses the digest.**
Line 40: `None if row.get(k) is None else str(row.get(k))` — a missing key and an explicit `None` are indistinguishable, and no field is ever required to be present. Spec item 1 (`TRAINER_PATCH_SPEC.md:42`) explicitly warns: *“verify which keys cached rows actually carry at implementation time.”* In `acquire3.py` the post-cache lists (555–558) are only ever read for `ipa`/`language` (569–570), `speaker` (647, donor only), `language` (652–653, replay) and `duration` (646). Nothing in `acquire3.py` reads `filename`/`audio`/`prompt_audio` after the cache, so whether `cache_audio_rows` (external, `acquire3.py:422,553-558`) preserves them is unverified — and if it strips them, the digest degenerates to counts + `ipa`/`language`/`speaker`.

Counterexample (post-cache rows stripped to what `acquire3.py` provably reads):
```python
A = {"ipa": "aza", "language": "kab", "waveform": 1}
B = {"ipa": "aza", "language": "kab", "waveform": 2}
rc.effective_pools_digest({**ROWS, "donor": [A, B]}) == rc.effective_pools_digest({**ROWS, "donor": [B, A]})  # True: both rows hash to [null]*6
```
Two rows with the same text/speaker-template but different recordings swap places — exactly spec Counterexample B — and the digest says “same pools.” The test fixture `ROWS` (`tests/test_resume_checks.py:9-11`) always carries every field, so this never surfaces; `nofield` (line 43) drops `speaker` from *one* side only, not from both.

Minimal regression test: rows differing only in a field outside the stripped set (above) must *not* digest equally — i.e. the function must raise/refuse on a missing `POOL_FIELDS` key rather than hash null.

**[MEDIUM] `str()` coercion collides across types (line 40).**
`speaker=123` (int) and `speaker="123"` digest identically; likewise `1.0`/`"1.0"`, `True`/`"True"`, `["a"]`/`"['a']"`, `b"a"`/`"b'a'"`. By contrast `None` vs the string `"None"` **is** safe (`null` vs `"None"` in JSON), and separator injection through string values is **safe**: JSON escaping (`ensure_ascii=False`, line 40) makes each row self-delimiting, and the role header carries `len(rows)` (line 38), so `"]["`-style values cannot shift row boundaries. The collision class is purely the pre-JSON `str()` coercion. Trainer manifests are JSON, so values are normally strings — but after `cache_audio_rows`, an `audio` field replaced by an array/tensor would be `str()`-ed (huge, and type-colliding) rather than rejected.

Minimal regression test: `speaker=123` vs `speaker="123"` (all else equal) must digest differently or raise.

**[MEDIUM] Fields outside `POOL_FIELDS` that still change what a step draws.**
- *Derived sampler pools are not bound.* `contrast_rows` (indices into `donor`, `acquire3.py:571-577,760`), `retain_rows` (578–587,772) and `replay_by_lang`/`replay_langs_sorted` (728–731,742–743) determine draws but are not inputs to the digest. `replay_by_lang` is a function of `language` (hashed — covered). Contrast membership is a function of `ipa` + `seg_cfg` (from the checkpoint’s `cpe_config`, 462–463) + `twin_pairs` (RESUME_LOCKED, `acquire3.py:55`): the digest is blind to it and is only safe *in conjunction* with the existing `options_diff` (360–366) and parent-sha (442) checks. Wiring must not weaken those, and ideally the digest should bind `contrast_rows` explicitly.
- *Audio content behind a path.* `audio` is hashed as a string; if the file at that path is replaced, or a manifest field the external cache uses for segment extraction (start/end/duration semantics — `cache_audio_rows` is not in this workspace) changes, the cached tensors a step collates (752) change while the digest stands. `duration` itself (646, cosmetic in `acquire3.py`) is not hashed — safe *only if* the digest is taken post-cache, where inclusion already reflects the duration filter.
- Extra roles in `rows_by_role` are silently ignored (lines 32–41 iterate `ROLES` only); a missing role raises `ValueError` (good), an empty list is a legitimate pool (good, per docstring). `rows_by_role=None` raises `TypeError`, not the documented `ValueError` (loud, minor).

What the tests miss here: single-field mutants. `tests/test_resume_checks.py:37-45` drops/swaps/prompts/moves rows, but an implementation omitting `language` (or `audio`, or `filename`, or `ipa`) from `POOL_FIELDS` passes all five mutants, because every mutant also differs in another field or in count/order. Per-field sensitivity tests (mutate exactly one field, keep the rest) are absent, as is a key-order-permutation control (same row, different dict insertion order → currently equal, correctly).

---

## 2. `resume_input_problems` — `upbn/resume_checks.py:44-71`

**[HIGH] `None == None` on manifest hashes accepts a resume with no manifest binding (line 58).**
```python
stored = {"manifests_sha256_by_role": {r: None for r in rc.ROLES},
          "tokenizer_sha256": "tok", "effective_pools_sha256": D}
rc.resume_input_problems(stored, {}, "tok", D)   # -> []   (now.get(role) is None == stored[role] is None, all four roles)
```
The tokenizer path is safe (`if not stored_config.get(...)`, line 61 catches `None`/`""`), and the digest path is safe (line 66), but per-role manifest values are never checked for presence/type — only compared. Empty-string stored/now pairs (`"" == ""`) pass the same way. Spec item 1 (line 41) requires any missing stored value to refuse as “not recorded”; a JSON `null` in the checkpoint config is precisely a missing value.

Minimal regression test: the snippet above must return four “not recorded” problems (and the `""`/`""` variant must refuse).

**[HIGH] `digest_known=False` is an unconditional bypass of the core check (lines 65–70).**
With `digest_known=False`, a wrong `effective_digest_now="0"*64` returns `[]`, and a checkpoint with *no* recorded digest returns `[]` — the latter is enshrined by `tests/test_resume_checks.py:33-34`. The flag exists for the spec’s two-phase placement (manifest/tokenizer early at `acquire3.py:448-454`; digest late, before 634/637), but nothing in the API distinguishes “early call” from “final call”: a wiring that makes one call with the default spec signature (4 args, `TRAINER_PATCH_SPEC.md:40`) plus the flag, or that forgets the late call, silently loses the ordered-pools binding — the whole point of Finding 03B. The spec signature has no such flag; this is an invented escape hatch on the safety-critical argument.

Minimal regression test: at the final-phase call, `digest_known=False` (or any skip) with a mismatching/missing digest must refuse. Fix direction: split into early/late helpers so the late one cannot skip, or make the phase a required argument with no default.

Otherwise correct and discriminating: missing/non-dict `manifests_sha256_by_role` (52–53), missing role (56–57), real hash vs `None`/missing now-value (58), tokenizer mismatch (63–64), digest mismatch (68–70) all refuse. Note `manifests_by_role_now=None` crashes with `AttributeError` at line 58 (loud, but not a problems list).

**Not in this file at all:** the EMA-presence refusal of spec item 1, last bullet (“if resuming with `ema is not None` and no `ck["ema"]`, raise” — `acquire3.py:617-618` still silently keeps a fresh EMA). There is no helper for it; wiring must add it inline (§8.3 of `RECOVERY_CHECKPOINTS.md:145-146` requires EMA present, not merely finite).

---

## 3. `checkpoint_index_problems` (+ `sha256_file`) — `upbn/resume_checks.py:20-25,77-101`

**[HIGH] A JSON `null` index is silently accepted (lines 87–96).**
`rec = json.loads(...)` followed by `if rec is not None:` conflates “index failed to load” (`rec=None` set in the `except` branches, 88–91) with “index file literally contains `null`.”

```python
p.write_bytes(b"weights"); (p.with_name("checkpoint_000250.json")).write_text("null")
rc.checkpoint_index_problems(d, p, 250)   # -> []   no step check, no sha check
```
Related: a JSON list/string/`false` index (`[250]`, `"x"`) reaches `rec.get(...)` and raises `AttributeError` — loud, but a crash rather than a refusal from a function whose contract is to return problems. A dict index is never required.

Minimal regression test: index contents `"null"`, `"[250]"`, `"{}"` must each produce a problem (currently `[]`, crash, and two problems respectively — only `{}` behaves).

**[MEDIUM] The filename step is never cross-checked against `resume_step`/index step (lines 83,93).**
```python
# elsewhere/checkpoint_000500.pt, index {"step": 250, "full_sha256": sha256(body)}, out_dir = empty dir
rc.checkpoint_index_problems(empty_out, elsewhere_pt, 250)   # -> []
```
If the file sits in `out_dir` itself this is caught accidentally (500 > 250 trips the later-check, line 97); in the legitimate fork-to-fresh-`--out` case (spec line 49) it passes. The trainer restores `step` from `ck["step"]` (`acquire3.py:612`), not the filename, so wiring must derive `resume_step` from the filename pre-load and cross-check all three — the function should enforce the triad (`filename == resume_step == index step`) itself.

Minimal regression test: the snippet above must refuse.

**[LOW] Later-check pattern and type strictness.** `_CK = ^checkpoint_(\d{6})\.pt$` (line 74) misses the trainer’s own format at step ≥ 1,000,000 (`f"checkpoint_{step:06d}"`, `acquire3.py:680` → `checkpoint_1000000.pt`, 7 digits), non-padded and case-variant names — but `save()` only ever collides on the exact `%06d` name, so the practical exposure is negligible at today’s step counts. Index `step: 250.0` (JSON float) passes `== 250` (line 93); string step correctly refuses. Extra index fields (`full`, `parent`, as written at `acquire3.py:696-697`) are ignored — that matches the spec (only step + sha required, spec line 47) and is harmless because the sha binds the content. Symlinks are followed for file, index and `out_dir` (`is_file` 84, `with_name` 83, `is_dir` 97): content is sha-bound either way, so a symlinked fork pair is safe modulo the usual TOCTOU between this check and `torch.load` (`acquire3.py:435-436`). A missing `out_dir` skips the later-check (line 97) — semantically fine (no files can be in a nonexistent dir; the trainer `mkdir`s at 386 before any plausible call site). `sha256_file` itself is sound (chunked, 1<<22).

Otherwise this is the best-tested function: missing index, wrong sha, replaced body, wrong index step, corrupt JSON and later-unindexed-`.pt` are all pinned (`tests/test_resume_checks.py:58-74`).

---

## 4. `empty_pool_problems` — `upbn/resume_checks.py:104-113`

**[MEDIUM] Pool *sizes* are coerced with `int()` instead of validated (line 111), asymmetrically with requests (line 109).**
```python
rc.empty_pool_problems({"donor": "5"}, {"donor": 4})    # -> []      string size silently accepted
rc.empty_pool_problems({"donor": True}, {"donor": 4})   # -> []      bool size = 1
rc.empty_pool_problems({"donor": 5.9}, {"donor": 4})    # -> []      float truncated
rc.empty_pool_problems({"donor": None}, {"donor": 4})   # TypeError  (crash, not a problems list)
rc.empty_pool_problems({"donor": float("nan")}, {"donor": 4})  # ValueError from int(nan) — loud, not []
rc.empty_pool_problems({"donor": float("inf")}, {"donor": 4})  # OverflowError
```
So NaN-as-size does **not** silently pass — it crashes — but a string/bool/float size silently passes the type contract the request side enforces explicitly (line 109 rejects `bool`, non-`int`, negative; tests pin True/1.5/−1 for requests at `tests/test_resume_checks.py:82`, nothing for sizes). With intended wiring (`len(...)` ints) this is unreachable; as a pure check it is fail-open on types.

Minimal regression test: sizes `"5"`, `True`, `5.9`, `None`, `nan` with a positive request must each yield a problem, not `[]`/exception.

The core logic is spec-correct: missing requested pool treated as empty (111, `get(name, 0)`), zero request allowed (tested, line 79), request ≫ pool size allowed (correct — `draw` reshuffles mid-batch, `acquire3.py:671-676`, by design). Note the flat signature cannot express the stratified per-language pools (`draw_replay`, `acquire3.py:738-744`): overall `replay > 0` is sufficient only because `replay_by_lang` is derived from the rows (728–731) so each language sub-pool is non-empty by construction. The spec’s belt-and-braces guard inside `draw()` (spec line 87) has no helper here — wiring must add it at `acquire3.py:668`.

Direct donor-empty coverage is missing from the tests: line 81 exercises `contrast` missing, line 78 `replay` empty; an implementation checking only replay/contrast names would pass the suite.

---

## 5. `nonfinite_grad_problem` — `upbn/resume_checks.py:116-119`

Spec-correct for the trainer’s actual inputs (`float(clip_grad_norm_(...))`, `acquire3.py:784-785`): NaN/±inf/`None` in either group refuse, finite passes. Residual type holes are unreachable after the `float()` conversions: `True` passes as a finite int (`isinstance(True, int)`, line 118); `"1.0"`, `Decimal`, `np.float32` and tensors are flagged (safe-direction false refusals); a huge int (`10**400`) raises `OverflowError` in `math.isfinite` (loud). Negative finite norms pass — impossible from `clip_grad_norm_`, cosmetic.

Test gap worth naming: there is no `(0.0, 0.0)` → `None` control (`tests/test_resume_checks.py:85-89` uses 1.5/0.2). The spec’s own test table (`TRAINER_PATCH_SPEC.md:97`) requires `(1.0, 0.0)`; an implementation using `if not v` would pass the current suite. Also nothing asserts *which* group is named when only one is bad — messages could list both values and still pass the substring checks.

---

## 6. `finite_state_problem` — `upbn/resume_checks.py:122-130`

**[HIGH] The signature does not fit the trainer’s actual `named` (line 126).**
The docstring requires “iterable of (name, tensor)”, but `acquire3.py:603-604` builds `named` as a **dict** `{f"model.{k}": p, ...}`. Iterating a dict yields keys (strings), so the natural wiring call crashes:
```python
named = {"model.w": torch.tensor([float("nan")])}        # exactly the shape at acquire3.py:603-604
rc.finite_state_problem(named, None, 10)                  # ValueError: too many values to unpack (loud crash at save time)
rc.finite_state_problem(named.items(), None, 10)          # correct — but nothing says so
```
The asymmetry is telling: `ema_shadow` is correctly consumed as a dict via `.items()` (line 126) while `named` is consumed as pairs. The torch test (`tests/test_resume_checks_torch.py:9`) passes a list of tuples, masking the mismatch — the one test that would catch it uses the wrong shape.

Minimal regression test: `finite_state_problem({"w": torch.tensor([nan])}, None, 10)` (trainer-shaped dict) must return a message. Fix: accept a `Mapping` (`named.items()`) or raise a clear `TypeError` documenting pairs.

**[MEDIUM] Non-tensor and complex values are silently skipped (line 128).**
```python
rc.finite_state_problem([("w", float("nan"))], None, 10)                       # -> None
rc.finite_state_problem([("w", torch.tensor([complex(float("nan"), 0))])], None, 10)  # -> None (is_floating_point() is False for complex)
rc.finite_state_problem([], {}, 10)                                            # -> None (no evidence at all)
```
Integer tensors are skipped by design (and pinned by the test, line 9) — harmless, since ints cannot be non-finite. Trainer parameters/EMA shadow are real float tensors, so this is a contract hole rather than a live trainer hole; but `ema_shadow={}` or a missing-keys shadow passes without any completeness check (§8.3, `RECOVERY_CHECKPOINTS.md:145`, requires EMA *present*; presence/completeness is checked nowhere in this file). Also, only `named` (trainable, 603) + EMA are scanned per spec item 4 — frozen backbone parameters are not; a NaN in a frozen parameter would be saved without complaint. That matches the spec text but wiring should be aware the check at `results.json` time (`acquire3.py:805-808`) inherits the same blind spot.

---

## 7. Cadence — `upbn/resume_checks.py:133-178` (`RECOVERY_CHECKPOINTS.md` §8.1–8.2)

**Boundaries: confirmed correct.** Tiers `(30,None),(60,15),(120,10),(∞,5)` (line 134) with `<=` (line 142): 30→None, 30.1→15, 60→15, 61→10, 120→10, 121→5 — matches the §8.1 table (“up to 30”, “60 to 120”, “over 120”) and is well pinned by tests (92–99), including `<=` vs `<` discrimination. `recovery_interval_steps` implements the §8.1 floor formula (line 155) with one invention: `max(multiple, ...)` clamps a raw interval of 0 up to 50 steps. §8.1’s literal formula yields 0 there; the clamp instead yields, e.g., cadence 5 min at 30 s/step → 50 steps = 25 min actual interval (5× the tier). Unreachable at today’s 0.59–1.2 s/step (raw ≥ 250), but it is a deviation from the written formula that should be documented in the spec, not only in a docstring/test (line 107). Float truncation at exact multiples (true quotient integer, float division landing just below → one multiple low) is safe-direction and untested; `multiple` itself is unvalidated: `multiple=0` → `ZeroDivisionError`, `multiple=50.0` → returns float `1500.0` which then crashes `range()` in `recovery_steps`, `multiple=True` silently acts as 1, `multiple=-50` returns a positive non-multiple. `expected_minutes=True` passes as 1 minute (bool is int, line 139) → `None`.

**The “longest stretch ≤ (1+near)×interval” claim (lines 161–162,169–170): confirmed for valid inputs, false as implemented for invalid ones.**
For `interval>0`, `0≤total`, `near≥0`, scientific steps in `[0,total]`, the claim holds: a skipped grid point `s` implies a scientific point in `[s, s+near·interval]`, the previous valid point is at or after `s−interval`, so the gap is ≤ `(1+near)·interval` — with equality reachable (interval 500, sci at 1600: gap 1000→1600 = 600, as in `tests/test_resume_checks.py:118,124-126`). The tail is covered the same way (a skipped last grid point implies a scientific point within `near·interval`, or the end point itself, which `longest_unprotected_stretch` counts at line 177 — the trainer always saves `last_step`, `acquire3.py:415-416`). The `near` comparison is inclusive (`<=`, line 169): a point exactly `near·interval` before a scientific save is skipped, making the stretch exactly `(1+near)·interval` — §8.2 says “within a fifth,” and the claim is stated with `at most`, so inclusive is consistent. A grid point *on* a scientific step is skipped (diff 0, reuse correct); a grid point just *after* a scientific step is still written (spec only excludes “before the next,” lines 159–161 — wasteful, safe). The last step is never emitted (`range(interval, total, interval)`, line 167; tested line 120). Scientific step at 0 is harmless (start point duplicate).

Counterexamples are all in validation, where the two functions disagree:
```python
rc.recovery_steps(4000, -500, [])            # -> []   negative interval silently = "off" (line 163-167: range empty)
rc.longest_unprotected_stretch(0, [], [])    # ValueError: max() arg is an empty sequence (line 178, pts == {0})
rc.longest_unprotected_stretch(1000, [500], [-10000])   # -> 10000, not ≤ 600: negative sci counted (line 177 filters only x <= total)
rc.longest_unprotected_stretch(4000, [999999], [])      # -> 995999: recovery points not upper-filtered (line 177), sci are
rc.recovery_steps(3550, 500, [3600])         # excludes 3500: a beyond-total sci (never reached) suppresses a real point;
                                             # stretch still ≤600 only because `total` is counted as a point
rc.recovery_steps(4000, 500.0, [])           # TypeError from range() — float interval
```
Minimal regression tests: the five snippets above, expecting `ValueError`/filtered behaviour. Wiring passes `recovery_interval_steps` output (positive int multiple or `None`) and the trainer’s `save_steps` (all within `[0,last]`), so these are unreachable if wired as intended — but the functions accept and silently mishandle them, and `longest_unprotected_stretch` is the very function meant to *audit* the claim.

Also note: `longest_unprotected_stretch` counts every passed scientific step as a valid point. While `save()` silently returns on an existing path (`acquire3.py:681-682`, spec item 2 unwired), a stale foreign file at a “scientific” step would be counted as protection it does not provide. The claim is only as good as the save-path fix.

---

## 8. Wiring hazards (`acquire3.py` is unchanged; everything the wiring must get right)

1. **Where the rows are final.** The digest is defined over the exact post-cache lists `donor/donor_dev/replay/replay_dev` (spec line 42), i.e. after `cache_audio_rows` at `acquire3.py:555-558` — and only there are prompt assignment (493–496) *and* duration drops *and* the dev caps (556: `[:max_dev_rows or 200]`; 558) all reflected. Computing it on `*_raw` (465–489) misses cache drops; computing it before 493–496 misses prompts. Compute the digest string right after 558 (before the in-place `pack` mutation at 569–577 is cleanest, though extra `pack` keys are ignored by the digest). First verify — with a printed key set from a real cached row — that `filename/audio/prompt_audio/language/speaker/ipa` survive the cache (§1 above); if they do not, the digest must be taken from a representation that carries them, or the function must refuse missing fields.
2. **What `config` already records, and where the new keys go.** `tokenizer_sha256` already exists (640); `manifests_sha256` is path-keyed (661) — the new `manifests_sha256_by_role` (donor/donor_dev/replay/replay_dev → `T.sha256` of the four manifest args) and `effective_pools_sha256` must be added inside the `config.update({...})` at 639–662, *before* `write_json(config)` (663) so both `config.json` and the checkpoint payload (`"config": config`, 688) carry them. `stored_config` for the comparison must be `parent_cfg = ck["config"]` (628) — **not** the newly-built `config` (633, comparing new-vs-new always passes) and not the on-disk `a.out/config.json` read as `prev` at 635. Add `resume_checks.py` to the `sources` tuple at 643–644 or the trainer-source fingerprint will not cover the module gating the resume.
3. **First destructive writes.** In today’s order: `a.out.mkdir` (386, benign) … `truncate_log` (637, rewrites both logs, tail preserved aside) … `write_json(config)` (663, overwrites the provenance record — Finding 03A’s “record looks self-consistent”) … `evaluate(0)` progress append (706–707, fresh only, called 714) … `save()` (720/801). The digest check must sit after 558 and before 637/663 (spec: “just before the `if a.resume:` block at 634”); the manifest/tokenizer check belongs after the existing resume checks (448–454), which requires computing `tok_sha` earlier than its current home at 456 (after `make_model`, 455) — move or duplicate that one hash. `checkpoint_index_problems` is spec’d “after 454, read-only,” but note `torch.load` with `weights_only=False` already happened at 435–436: verifying the index/sha *before* the load (deriving `resume_step` from the filename, cross-checking `ck["step"]` — 612 — after) avoids pickling-untrusted-bytes and a wasted 5 GB load. The fresh-run path must *record* the digest but never compare it against the parent checkpoint’s (different stage, legitimate difference); comparisons are `if a.resume:` only.
4. **Sampling-state producers the digest does not see.** Sampler indices are positions in `donor_idx`/`replay_idx` (727) but *values* (donor indices) for contrast (760); on resume the saved `acq_sampler` (612) is consumed against the new lists. Order+length binding via the digest covers donor/replay; contrast membership (above) is covered only conjunctively by `options_diff` + checkpoint-bound `seg_cfg`. Do not drop either.
5. **Empty-pool call site.** After the contrast/retain guards (588–592) and before the config write (663)/step-0 save (714–722): sizes `{donor: len(donor), replay: len(replay), contrast: len(contrast_rows), retain: len(retain_rows)}`, requests `{donor: n_donor, replay: batch−n_donor, contrast: contrast_batch if use_contrast else 0, retain: contrast_batch if retain_weight>0 else 0}`. `n_donor` is currently computed at 631 with banker's `round()` — hoist that exact expression; recomputing with `int()` truncation diverges at .5 boundaries. Add the `draw()` entry guard (668) for the per-language calls (742–743) that the flat check cannot express.
6. **Finite-state call sites and the `named` shape.** Pass `named.items()` (603–604 is a dict) and `ema.shadow if ema else None`. Best placed *inside* `save()` (679) so it covers both call sites — including step-0 `save(0)` (720), which spec item 4’s “before `save(step)` (800)” misses — and ordered before the existing-path check. Also call it after resume restore (618) for a poisoned checkpoint (§8.3: usable only if finite), and before `results.json` (808) for the resume-at-last-step path where the loop (746) and hence `save` never run. `nonfinite_grad_problem` goes between the clip calls (784–785) and `opt.step()` (789), using the already-`float()`-converted `gn_b/gn_e`.
7. **Spec pieces with no helper in this file** (must be written in `acquire3.py`): EMA-presence refusal at 617; `save()` raising instead of returning at 681–682; `last_checkpoint_sha256` in results (805–808 — handle the resume-at-last-step and `no_initial_save` step-0 cases where the path is the resume file or absent); the `draw()` guard. None of these can be “wired” from `resume_checks.py` as it stands.
8. **Cadence (revision B) wiring.** `scientific_steps` must be the actual `save_steps` set (416: parsed `--save-every` ∪ `{last_step}`), filtered to `[0,last_step]` — not the raw `--save-every` string, or near-final points won’t be suppressed and `longest_unprotected_stretch` will audit a fiction. `total_steps` is `last_step` (415, respects `--stop-at`), not `a.steps`. `seconds_per_step` must come from the block specification (measured externally, §8.1:127-132), never from in-run elapsed time; expected minutes/tier/interval/provenance must be recorded in `config` by the caller (the functions return only the interval).

Signature-fit summary: everything else matches trainer types (`len()` ints, `round()` int, `float()` grad norms, `T.sha256` hex strings, `int(ck["step"])`) *provided* the caller supplies Python-native numbers (numpy scalars are rejected by the `isinstance` checks — safe direction) and the exact role-name strings of `ROLES`.

---

## 9. Tests — assertions that pass with a wrong implementation

Strong where it counts: cadence tier boundaries discriminate `<=` vs `<`; the near-rule equality case (1600 skipped, 1700 written, lines 118–119) discriminates `<` vs `<=`; sha/step/later-checkpoint cases discriminate a sha-only or step-only index check; the happy-path `== []` (line 60) catches an always-refuse implementation. Weaknesses:

- **Substring `any(...)` assertions throughout** (lines 25–32, 62, 66–74, 78–82): an implementation that returns a problem naming *all four roles* on any mismatch, or that lists both grad groups when one is bad, passes. Nothing asserts problem *count*, exclusivity, or the truncated hashes in messages.
- **Tautological digest fixture:** `stored()` (line 15) builds the stored digest with `rc.effective_pools_digest` itself, so the resume test passes for *any* deterministic digest (including a constant, except against the literal `"0"*64` probe). The dedicated digest mutants (37–45) carry the real weight — and, per §1, lack per-field mutants, key-order controls, missing-in-both controls, and numeric/string controls.
- **Enshrined bypass:** line 34 asserts the `digest_known=False` + missing-digest case returns `[]`. A permanently-skipping implementation passes the whole file.
- **Missing negative controls:** earlier-than-resume checkpoint present → must pass (an “any other `.pt` refuses” implementation passes today’s suite); fork-to-fresh-`--out` positive case (spec line 49); filename-step mismatch; null/list index; out-of-range steps; size-type mutants (§4); grad `(0.0, 0.0)` (§5); trainer-shaped dict for `finite_state_problem` (§6 — the torch test uses list-of-tuples, line 9, and is skipped wholesale without torch via `importorskip`, line 4); cadence invalid intervals/totals/scientific steps (§7). `longest_unprotected_stretch` has exactly one exact-value assertion (line 127); the `<= 1.2·interval` loop (124–126) passes an implementation that always returns `interval`.
- The checkpoint fixture’s index (line 54) omits `full`/`parent` entirely — pinning the spec-minimal index, which is correct per spec item 2, but means a wiring regression that *stops writing* `full_sha256`… is caught, while one that stops writing `full` is not (acceptable per spec).

---

## MUST FIX BEFORE WIRING

1. **`resume_input_problems` must fail closed:** per-role manifest values that are missing, `None`, empty or non-string on *either* side refuse as “not recorded” (kills the `None == None` / `"" == ""` hole, `resume_checks.py:58`); and the `digest_known=False` bypass (`:65-70`, test `:34`) must be removed or split into early/late APIs so the final check cannot skip the ordered-pools digest.
2. **`effective_pools_digest` must not hash missing fields as null (`:40`):** raise on any absent `POOL_FIELDS` key, replace `str()` coercion with a type-preserving encoding (reject list/dict/tensor values), and — before wiring — verify by inspection of a real post-cache row that all six fields survive `cache_audio_rows` (`acquire3.py:555-558`); add per-field single-mutant and numeric-vs-string regression tests.
3. **`checkpoint_index_problems` must require a dict index and the filename/index/`resume_step` triad to agree (`:87-96`):** the `null`-index sentinel conflation currently returns `[]`; use a distinct sentinel, treat non-dict JSON as a problem, and parse the filename step (`(\d+)` before `.pt`) so a forked `checkpoint_000500.pt` claiming step 250 refuses.
4. **`finite_state_problem` must accept the trainer’s `named` dict (`:122-130` vs `acquire3.py:603-604`):** consume `named.items()` (or require a `Mapping`), and refuse/raise on non-tensor values instead of skipping them; add the dict-shaped regression test to `tests/test_resume_checks_torch.py`.
5. **Numeric validators must be consistent and fail closed:** `empty_pool_problems` sizes validated exactly like requests (non-bool `int ≥ 0`; `"5"`/`True`/`5.9`/`None`/NaN → problem, not `[]`/crash, `:111`); cadence functions validate `interval` (positive int or `None`), `total_steps ≥ 0`, `multiple` (positive int), and filter scientific/recovery steps to `[0,total]` in *both* `recovery_steps` and `longest_unprotected_stretch` (`:163-178`) — killing the negative-interval `[]`, the `total=0` crash, and the `[-10000]` 10,000-step “stretch.”
6. **Implement the spec pieces that have no helper here, in `acquire3.py`, before relying on the checks:** EMA-presence refusal at 617; `save()` raise-on-existing at 681–682 (without it, `longest_unprotected_stretch`’s claim counts stale files as protection); `draw()` empty-pool guard at 668; `last_checkpoint_sha256` at 805–808; finite-state check inside `save()` covering step-0 (720) plus after resume-restore (618) and before results (808); new `config` keys + `resume_checks.py` in `sources` (639–662, 643–644), digest computed at 558 and checked before 637/663.

## Could not assess

- **External pool construction** (`train_cpe_distill.read_manifest/assign_independent_prompts/cache_audio_rows`, `upbn/train.py` `filtered/collate/EMA/sha256`): not in this workspace. Whether cached rows preserve `POOL_FIELDS`, cache order preservation, prompt-assignment determinism, duration-drop semantics, and which manifest fields the cache/collate actually consume are all unverified — load-bearing for finding 2 above.
- **Real checkpoint trees on the workers:** whether pre-patch checkpoints, `.pt`-without-`.json` copies, symlinked `--out`/`--resume` paths, or ≥1,000,000-step runs occur in practice (spec’s own open question, `TRAINER_PATCH_SPEC.md:178`).
- **Revision B machinery** (atomic recovery writer, retention, disk guard, cleanup — `RECOVERY_CHECKPOINTS.md` §5/§8.3): not represented in these functions; only the cadence arithmetic of §8.1–8.2 was reviewed.
- **Execution:** no test suite was run in this read-only review; all counterexamples are static deductions from the code as read (the float-epsilon-at-exact-multiples cadence case in §7 is therefore stated as a risk, not a demonstrated input).