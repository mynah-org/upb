READ-ONLY review — tracing the six earlier must-fixes through `resume_checks.py` → `acquire3.py` and the `build_dose` receipt binding, plus bit-identical non-resume checks.

`reviews/20261213_rev8a/` is absent from this export — I’ll note that and reconstruct the six items from the spec and the wired code instead.

The module-review file isn’t in the export, so I’m checking adjacent recovery reviews for the original six-item list before judging the wiring.

Found a candidate false-refusal: `rng_flow` is required non-None on every resume, though the trainer itself saves `None` when no flow generator exists. Now checking the remaining state fields.

Non-resume trajectory looks unchanged except for provenance/timing/config bytes. Now pinning down the documented rev8a checklist to map the six items honestly.

Helper-level tests exist, but no wiring-level test would fail if a call site were deleted. Checking for any end-to-end resume smoke coverage.

Verdict shaping up as FIX FIRST on five small, pre-validation items. Doing a final sweep for any missed `RC.` call sites or unwired helpers.

# Read-only implementation review — `trainer-rev8a` wiring

Static review only; no files modified, no tests executed (STATE.md:197's
“13 passed, 1 skipped / final review found no remaining concrete defect” was
not re-run). **Absence to note first:** there is no `reviews/20261213_rev8a/`
in this export (directory listing of `reviews/`; grep for
`MUSE_MODULE_REVIEW`/`rev8a` finds only STATE.md:191,197 and PLAN.md:100,107).
So the six items below are reconstructed from the only available source —
`reviews/20261213_astra_63_upb_review/TRAINER_PATCH_SPEC.md` ordered list
(:160-165) plus the EMA/RNG-presence item that became
`checkpoint_state_problems` — not quoted verbatim.

## (1) Six earlier MUST FIX items

**MF1 — Bind manifests-by-role + tokenizer; refuse unrecorded values
(spec §03.1). FIXED.**
Hashes computed `upbn/acquire3.py:440-443` (`manifests_sha256_by_role`,
`tok_sha`); early refusal before `make_model` at `acquire3.py:460` →
`make_model` :465; recorded at `acquire3.py:684-685`. Helper refuses missing
stored dict/role/tokenizer and mismatches: `upbn/resume_checks.py:51-64`.
Covered by `tests/test_resume_checks.py:22-34`.

**MF2 — Ordered effective-pools digest (rows/order/prompts/filters), checked
before any destructive write (spec §03.1). PARTLY.**
Core as spec'd: digest over ordered post-cache rows
`resume_checks.py:17,28-41`, computed `acquire3.py:565-570`, checked
`acquire3.py:571-574` — i.e. before `truncate_log` (`acquire3.py:660`) and
config write (`acquire3.py:687`); recorded `acquire3.py:685`; missing stored
digest refused `resume_checks.py:65-70`. PARTLY only because the hashed
fields are paths/strings (`resume_checks.py:17` =
filename/audio/prompt_audio/ipa/language/speaker): audio-file *contents* and
the `UPB_TRIM_SILENCE` env (`runtime/cpe/bin/train_cpe_distill.py:145,165-178`)
change cached latents without changing the digest — see Q2-A.

**MF3 — Checkpoint chain: sibling index (step+sha), no later checkpoint,
`save()` refuses existing path, `last_checkpoint_sha256` (spec §03.2). PARTLY.**
Core fixed: `resume_checks.py:77-105` (missing/unparsable/non-dict index,
step, sha, later-file scan), called early `acquire3.py:461`; save refusal
`resume_checks.py:108-114` → `acquire3.py:727-729`; sha recorded
`acquire3.py:752,757`, index written `acquire3.py:758-759`, results field
`acquire3.py:881`. PARTLY: the filename's step is never compared to the
internal/index step — wiring passes the *internal* step
(`acquire3.py:461` `int(ck["step"])`), helper checks index-vs-that only
(`resume_checks.py:97-98`), and the later-scan regex is exactly six digits
(`resume_checks.py:74`) while `save` formats `%06d` (`acquire3.py:726`), so a
7+-digit later checkpoint is invisible to the scan.

**MF4 — No fresh-EMA/RNG fallback on resume; device-correct `rng_cuda`
(spec §03.1 EMA sentence; RECOVERY §8.3). PARTLY.**
`resume_checks.py:117-134` wired at `acquire3.py:462`
(`require_ema = a.ema_decay > 0`, restore `acquire3.py:637-642`): missing
EMA refused when required; `rng_python/rng_cpu/rng_flow` missing-or-None
refused (`resume_checks.py:127-129`); `rng_cuda` field-missing refused even
on CPU, None refused on CUDA (`resume_checks.py:130-133`). Tested
`tests/test_resume_checks.py:89-98`. PARTLY: (i) on CUDA only `None` is
refused — `[]`/short list passes and goes straight to
`torch.cuda.set_rng_state_all` (`acquire3.py:639`) with no length check
anywhere; (ii) `rng_flow=None` is refused although `save` itself writes
`None` when the flow has no `_skip_rng`
(`upbn/train.py:236-237`, `acquire3.py:736`) — fail-closed and unreachable
for this trainer's hard-coded LSD flow (`upbn/train.py:271`), but the
helper docstring rationale at `resume_checks.py:120-122` (“restores them
unconditionally”) is false for `rng_flow` (`upbn/train.py:242` no-ops on
None).

**MF5 — Finding 04: empty-pool refusal + non-finite grad/state refusals.
FIXED.**
Empty pools: `resume_checks.py:137-146` (incl. negative/bool/float request
validation :142), called `acquire3.py:609-616` before config write/step-0
save, plus `draw()` guard `acquire3.py:693-694`. Non-finite grads:
`resume_checks.py:149-152` at `acquire3.py:851-853`, after clip
(`acquire3.py:849-850`), before `clip_stats.add`/`opt.step`
(`acquire3.py:855-857`). Non-finite state: `resume_checks.py:155-163` via
`acquire3.py:719-722`, before payload in `save` (`acquire3.py:730`) and
before `results.json` (`acquire3.py:877`). Tests:
`tests/test_resume_checks.py:101-118`, `tests/test_resume_checks_torch.py:8-14`.

**MF6 — Finding 05: dose receipt bound to parsed bytes. FIXED.**
Parse+hash from one buffer `experiments/s1/build_dose.py:68-70`; receipt
source re-read at `build_dose.py:177`; comparison before the only receipt
write: `build_dose.py:204-208` (return 5, no `RECEIPT.json`) →
`build_dose.py:210`. Helper `build_dose.py:44-48`. Tests
`tests/test_build_dose_receipt.py:23-63` (unit + monkeypatched-swap
integration asserting return 5 and receipt absence).

Two further concrete defects not in the six (they drive the verdict):
`upbn/resume_checks.py:1-2` still claims “NOT wired into the trainer yet:
`acquire3.py` is unchanged” — false (`acquire3.py:47`, nine `RC.` calls);
and the checkpoint `sources` tuple omits the new module
(`acquire3.py:666-667` lists seven files, not `resume_checks.py`), so revA
checkpoints do not record the hash of the code that gated their resume/save.

## (2) Ways a resume can still proceed from incomplete/mismatched state

**A. No crafted checkpoint needed (data/env mutation):**
- Audio/prompt file contents replaced in place (same path): manifest hashes
  (`acquire3.py:442`) and digest (`resume_checks.py:17,40`, paths only) are
  unchanged; cache builds different latents/voice
  (`runtime/cpe/bin/train_cpe_distill.py:165-178`); resume passes
  `acquire3.py:571-574`. Same for `UPB_TRIM_SILENCE` change
  (`runtime/cpe/bin/train_cpe_distill.py:141-145,170`) — env is recorded
  nowhere.
- Tokenizer swapped between hash (`acquire3.py:443`) and model/cache load
  (`acquire3.py:465,563-568`): never re-hashed. (Manifest swap in the same
  window *is* backstopped by the digest at `acquire3.py:571-574`.)
- `--model-dir`/`--pocket-root` changed with identical `model.safetensors`
  (only sha checked, `acquire3.py:466-468`) and tokenizer: neither is in
  `RESUME_LOCKED` (`acquire3.py:54-60`); an architecture/code-compatible
  change proceeds.

**B. Incomplete payload tolerated (revA's own §8.3 “every item present”):**
- `clip_stats` missing/None/`{}`: `acquire3.py:651` (`ck.get`) →
  `acquire3.py:797` `ClipStats.load`, which no-ops on falsy state
  (`acquire3.py:204-206`). Training math unaffected; clipping telemetry
  silently restarts from zero. `checkpoint_state_problems` does not check it.
- Sampler sub-state: missing pool keys (`donor`, `replay`, `contrast`,
  `replay_languages`, `replay:<lang>`) are recreated by `setdefault`
  (`acquire3.py:695`) — mid-pass coverage silently restarts; stored index
  values are never range-checked, and a negative value wraps in Python at
  `acquire3.py:817` (`donor[i]`). Only reachable with a crafted-but-index-valid
  file (a torn file fails MF3's sha), but nothing validates it.
- EMA key-set is checked only for truthiness (`resume_checks.py:125`):
  a subset loads (`acquire3.py:642`) and crashes loudly at the first
  `ema.update` *after* one `opt.step` (`upbn/train.py:254-255`,
  `acquire3.py:857-859`); superset extra keys are carried through saves
  unchecked (finite scan does check their values, `acquire3.py:720`).
- `rng_cuda=[]`/shorter than device count on CUDA: passes MF4(i) above.
- Buffers: finite check covers only floating *parameters* + EMA shadow
  (`resume_checks.py:159-162`; named set `acquire3.py:627-628`), while
  `save` persists full `state_dict()`s including buffers
  (`acquire3.py:731-732`) unchecked; a NaN buffer loads (`acquire3.py:470`)
  and proceeds unless the loss check (`acquire3.py:844-845`) happens to catch it.

**C. Index identity edges:** renamed pair (`checkpoint_000250.pt/.json`
containing internal+index step 500) passes MF3; index `full`/`parent`
fields unchecked (`resume_checks.py:96-100`); later checkpoint with
≥7-digit step missed by `resume_checks.py:74` (steps ≥10⁶ only).

**D. Beyond revA scope (RECOVERY §8.3 revB, not blockers):** trainer
`sources`/environment fingerprint are recorded but never compared on resume
(`acquire3.py:445-464` has no sources check); fork to a fresh `--out`
resets `config.resumes`/history provenance by design (`acquire3.py:658`,
`acquire3.py:777-778`) while training state resumes.

## (3) Fresh run, no `--resume`, no new option — every behaviour-affecting line

There is no new CLI option (`acquire3.py:63-139` unchanged; recovery-cadence
helpers `resume_checks.py:166-211` are not called from the trainer).
**Training trajectory is unchanged; checkpoint/results bytes and wall-clock
are not.** Line by line:

- **RNG / batch order: no change.** Seeding `acquire3.py:418-420`, step-0
  reseeding `:781-785`, sampler init `:633`, `random.shuffle` consumption in
  `draw` `:699` (same call count for non-empty pools), row assembly `:817`,
  LR-by-step `:814-815` all untouched. New lines consume no RNG:
  `acquire3.py:47` (import), `:442-444` (file hashing — manifest reads are
  new; tokenizer/parent hashes existed, only moved before `make_model`
  `:465`), `:569-570` (pure JSON digest), `:609` (`n_donor` hoisted, pure
  arithmetic), `:610-616` (pure predicate), `:693-694` (list-truthiness
  predicate before shuffle), `:851-853` (`math.isfinite` on the floats from
  `:849-850`), `:719-722/:730/:877` (`torch.isfinite(...).all()` — syncs
  CUDA per tensor, consumes no generator).
- **Aborts that only fire on previously-broken recipes (valid recipes
  unaffected):** empty/negative-request pools now raise at
  `acquire3.py:615-616` before config/step-0 (was: infinite loop in old
  `draw`, or later crash); `draw` guard `:693-694`; non-finite grad abort
  `:851-853` (was: poisoned `opt.step` :857); finite-state aborts
  `:730,:877` (was: poisoned checkpoint written / `COMPLETE` on NaN).
  Negative `--batch-size`/`--donor-share` outside [0,1] now abort via the
  request validation (`resume_checks.py:142-143`) instead of downstream.
- **Saved checkpoint content changes (every save):** config embedded in
  payload (`acquire3.py:736`) gains `manifests_sha256_by_role` and
  `effective_pools_sha256` (`acquire3.py:684-685`) — `.pt` bytes therefore
  differ from pre-revA for the same recipe (intended provenance; the
  `acquire3.py` source hash at `:666` also necessarily differs). `host_copy`
  (`acquire3.py:708-717`, applied `:739`) serializes CPU clones and plain
  dicts instead of live (possibly CUDA) tensors/`OrderedDict`s: values,
  dtypes, shapes equal, storage/pickle bytes and file sha differ. Payload
  keys/values otherwise identical (`acquire3.py:731-737`).
- **New/changed files & fields in a fresh `--out`:** `checkpoint_save_telemetry.jsonl`
  created at every save (`acquire3.py:760-761`); `save()` now returns the
  timing dict (`acquire3.py:762`, annotation still `-> None` at `:724`),
  added as `checkpoint_save` to telemetry on logging save-steps
  (`acquire3.py:867-869`); `results.json` gains `last_checkpoint_sha256`
  (init `None` fresh, `acquire3.py:706`) and `checkpoint_save_timings`
  (`acquire3.py:881`).
- **Timing-dependent behaviour (wall-clock only; no step logic reads time):**
  extra manifest hashing `:442` and digest `:569-570` at startup (both
  *before* `t0` at `acquire3.py:688`, so excluded from `elapsed_s` but real
  wall time); per-save finite scans (`:730`) and final scan (`:877`) add
  CUDA syncs; `host_copy` (`:738-740`) adds a full extra device→host clone
  pass (~checkpoint size) before serialization — `serialize_write_s` drops
  correspondingly, peak host memory rises (no peak field is recorded in the
  timing dict `acquire3.py:754-755`). `perf_counter` instrumentation
  (`:738-753`) interleaves but does not reorder the pre-existing
  write→fsync→rename→dir-sync→hash sequence (`:743-752`); hash still
  computed once (`:752`) and reused (`:759`). `elapsed_s` fields
  (`acquire3.py:864,879`) will reflect the added pauses. Net save pause
  increase is exactly what §8.5 step 2 must measure on a worker.
- **`build_dose.py`:** unchanged-source builds are byte-identical;
  changed-source builds now return 5 with outputs/`REPORT.json` already
  written and no receipt (`build_dose.py:204-208` after writes at
  `:153,:168`).

## (4) Missing tests for the refusals

Existing helper tests are good (`tests/test_resume_checks.py:22-118`,
`tests/test_build_dose_receipt.py:23-63`), but **no test exercises the
wiring** — deleting any call site below keeps the whole pure suite green:

1. Main-level resume refusal *before destructive writes*: tampered
   manifest/digest in a tree with `config.json`+logs → `SystemExit` and
   config/logs byte-identical afterwards. Catches moving
   `acquire3.py:571-574` after `truncate_log` `:660`/config write `:687`.
2. `save()`-on-existing raises (mutation: restore silent return at
   `acquire3.py:728-729` passes `tests/test_resume_checks.py:81-86`).
3. Non-finite grad refused *before* `opt.step` (mutation: delete
   `acquire3.py:851-853` passes `tests/test_resume_checks.py:114-118`).
4. Finite-state gate in `save` and before results (mutation: delete
   `acquire3.py:730` or `:877` passes `tests/test_resume_checks_torch.py:8-14`).
5. New branches from Q2/Verdict: `rng_cuda=[]` on CUDA refused; `clip_stats`
   missing/None/`{}` refused; renamed-pair filename-step mismatch refused;
   7-digit later checkpoint detected; `rng_flow=None` behaviour pinned
   either way; `require_ema=False` + missing EMA allowed (current
   `tests/test_resume_checks.py:98` never tests the allowed-missing case).
6. `draw()` empty-pool guard / stratified per-language draws — currently
   unreachable-by-construction given the pre-check, and untestable as a
   closure (`acquire3.py:692-703`); pin by extracting or accept as dead belt.
7. `build_dose`: `file_record` returning a record *without* `sha256`
   (recorded=None → return 5) and `sources=[]` (currently `IndexError` at
   `build_dose.py:204` — crash, not a clean refusal). The equal/changed
   integration paths are covered.
8. Digest limitation pins: duration-only or `self_prompt`-only row changes
   (digest unchanged), int-vs-str field collision (`resume_checks.py:40`
   `str()`), missing-field ≡ `None` (`resume_checks.py:40`).

## (5) Verdict: **FIX FIRST**

Trajectory/RNG/batch order for valid fresh recipes are untouched (Q3), and
MF1/MF5/MF6 are fixed; but the following must land *before* worker
validation, because each changes `acquire3.py`/`resume_checks.py` bytes
(hence recorded hashes) and would invalidate validation performed on the
current bytes as evidence for the final revision:

1. `upbn/resume_checks.py:1-2` — correct the false “NOT wired / acquire3
   unchanged” docstring; fix the `rng_flow` rationale at
   `resume_checks.py:120-122` against `upbn/train.py:242`.
2. `upbn/acquire3.py:666-667` — add `"resume_checks.py"` to the `sources`
   tuple.
3. `upbn/resume_checks.py:132-133` — on CUDA require `rng_cuda` to be a
   non-empty list (not merely non-None); add the `[]` refusal test.
4. `upbn/resume_checks.py:117-134` — require `clip_stats` present and
   shaped (`n`/`hit`/`peak`) on resume, per RECOVERY §8.3's “every item”
   (`acquire3.py:651,797` currently tolerate its absence); add the test.
5. `upbn/resume_checks.py:74,97-101` + `upbn/acquire3.py:461` — compare the
   resume filename's step (when it matches `checkpoint_(\d+).pt`, widened
   from `\d{6}`) to the internal/index step; add the renamed-pair test.

Then worker validation on the final bytes: unchanged objective suites +
`test_resume_checks_torch.py`, the acq3 resume smoke, and the §8.5
end-to-end save-cost A/B (the split timings at `acquire3.py:754-755`
separate copy vs serialize; peak host memory needs an external/worker
measurement since no field records it). Q2-A/C/D residuals (audio contents,
env, pocket/model-dir identity, sources/fingerprint comparison) are
revB/§8.3 scope — record them there, do not expand revA to chase them.