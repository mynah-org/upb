END-OF-BUNDLE-MARKER-7Q4 confirmed.

---

### Part A — `experiments/nc1/verdicts.py` (U-06, U-07)

1. **Is the finding closed?**
   **Partially (not fully closed).** The three gates are enforced on individual arm verdicts and plan thresholds are validated for basic finiteness/range, **but three concrete inputs still defeat the contract**:
   - **Impossible `twin_decoded_twin` count passes:** `counts()` never checks `twin_decoded_twin <= twin_read` (unlike `decoded_identity <= target_read`). Input: `{"target_read": 150, "target_scored": 150, "marked": 120, "decoded_identity": 130, "marked_and_identity": 110, "twin_read": 24, "twin_scored": 24, "twin_marked": 0, "twin_decoded_twin": 25}` → accepted as `"ACQUIRED"` with `twin_preserved: 1.0417`.
   - **Unmeasured control arm (`absent_arm`) certifies the evaluator as `SUPPORTED`:** `evaluator_status()` does not apply `coverage_min` (or `twin_gates`) to `absent_arm`. Input: arm `B` (`absent_arm`) has `target_read=150, target_scored=1, marked=0, marked_and_identity=0, twin_read=24, twin_scored=1, twin_marked=0, twin_decoded_twin=1` → `evaluators["A"]["status"] == "SUPPORTED"` with `absent_level == 0`, even though `arms["B"]["A"]["verdict"] == "INCONCLUSIVE"` (0.67% coverage!). Every other arm is then judged against an unmeasured control.
   - **Vacuous gate thresholds accepted:** `_num(cap, g, lo=0, hi=1)` accepts `coverage_min=0.0, twin_false_alarm_max=1.0, twin_preserved_min=0.0`. Input: a plan with `(0.0, 1.0, 0.0)` and an arm with `target_read=1000, target_scored=100, marked_and_identity=100, twin_read=100, twin_scored=1, twin_marked=1, twin_decoded_twin=0` → `"ACQUIRED"` under `"scope": "joint verdicts gated..."`.

2. **New defects / design checks:**
   - **Zero twin tokens:** Cannot pass vacuously (`share()` returns `None` when denominator is `0` → `"inconclusive"`). Same when `twin_scored == 0` and `twin_read > 0` (`fa is None` → `"inconclusive"`).
   - **Denominators:** `cov_t = target_scored / target_read`, `cov_w = twin_scored / twin_read`, `fa = twin_marked / twin_scored`, `kept = twin_decoded_twin / twin_read` match the semantics of forced-alignment scoring vs full-set ASR decoding, **provided** `twin_decoded_twin <= twin_read` is enforced in `counts()`.
   - **`TWIN_DAMAGED` vs `NOT_ACQUIRED` / `FORGOTTEN` / `ABSENT` / `PRESENT_WITHOUT_ITS_ROWS`:**
     - If an arm with `ABSENT` (e.g. a control arm that never trained capability A) destroys the plain twin (`twin_marked=24/24, twin_decoded_twin=0, marked_and_identity=5`), its verdict stays `"ABSENT"` — looking clean in `verdict` and in `main()`'s stdout summary (which prints only `verdict` and `value`, never `gates`). Same for `FORGOTTEN` / `NOT_ACQUIRED` with destroyed twins.
     - Conversely, overwriting `"PRESENT_WITHOUT_ITS_ROWS"` to `"TWIN_DAMAGED"` masks an unexpected-presence/leakage alarm as twin damage (only visible in `count_verdict`).
   - **`INCONCLUSIVE` on `ABSENT`:** **Correct** — low coverage means the missing tokens could push the count above `absent + spread`, so you cannot claim `ABSENT` under missing-sample bounds. That makes the omission of the coverage check in `evaluator_status()` for `absent_arm` directly self-contradictory.
   - **`legacy_count_only` leaking into a new readout:** **Yes, two bugs:**
     1. Both gated and `legacy_count_only=True` emit the **identical** `"schema": "upb-cycle-verdicts/2"` and identical verdict strings (`"ACQUIRED"`, `"RETAINED"`), with no boolean flag or distinct schema — any downstream reader checking `schema` + `verdict` silently treats a count-only readout as gated.
     2. Running `judge(gated_plan, tables, legacy_count_only=True)` on a plan that **does** have `GATES` still executes `twin_gates()` (because line 173 checks `all(g in cap for g in GATES)`, not `not legacy_count_only`) while falsely stamping `"scope": "COUNT ONLY: ... NOT gated"`.

3. **Tests (`tests/test_nc1_verdicts.py`) — surviving mutations / weak tests:**
   - **Mutating `share("twin_decoded_twin", "twin_read")` → `share("twin_decoded_twin", "twin_scored")` SURVIVES** (every test where `kept` decides has `twin_read == twin_scored == 100`).
   - **Mutating `share("twin_marked", "twin_scored")` → `share("twin_marked", "twin_read")` SURVIVES** for the same reason.
   - **Mutating `cov_w < cap["coverage_min"]` → `<=` SURVIVES** (`twin_scored` is tested at 89 and 100, never at the boundary 90/100).
   - **Mutating `_num` `lo=0` → `lo=-10` for all three `GATES` SURVIVES** (no test passes a negative gate threshold; `twin_false_alarm_max` and `twin_preserved_min` also never test `> 1`).
   - **Mutating `_num` `<` → `<=` / `>` → `>=` SURVIVES** (no test passes valid boundary thresholds `spread=0`, `absent_max=-1`, `acquired_min=1`, etc.).
   - **Removing `"PRESENT_WITHOUT_ITS_ROWS"` from the `TWIN_DAMAGED` tuple SURVIVES** (never tested with `state == "damaged"`).
   - `main()` (CLI `--legacy-count-only` parsing and output) is completely untested.
   - No tautological test, though `test_stored_tables_of_cycle_nc1_reproduce_the_readout` skips if stored tables are absent.

4. **Verdict: NO-GO.**
   Minimal changes: (1) add `above("twin_decoded_twin", "twin_read", ...)` in `counts()`; (2) enforce `coverage_min` (and non-missing twin coverage) on `absent_arm` in `evaluator_status()` when not `legacy_count_only`; (3) reject vacuous gate bounds (`coverage_min > 0`, `twin_preserved_min > 0`, `twin_false_alarm_max < 1`); (4) give `legacy_count_only=True` a distinct schema (`upb-cycle-verdicts/2-legacy-count-only`) and skip `twin_gates()` (or refuse a gated plan under `--legacy-count-only`); (5) preserve/surface twin damage on `ABSENT`/`FORGOTTEN`/`NOT_ACQUIRED` and don't mask `PRESENT_WITHOUT_ITS_ROWS`; (6) add tests with `twin_scored != twin_read` (e.g. `90/100`), boundary `cov_w = 0.9`, negative/`>1` gate values, and `twin_decoded_twin > twin_read`.

---

### Part B — `experiments/nc1/fetch.sh` (U-22)

1. **Is the finding closed?**
   **Not fully closed.** The `results.json`-only trust hole is closed for the common case, **but two concrete bypasses remain**:
   - **Sentinel leak in `upb_fetch_missing`:** `upb_fetch_sums` appends `UPBSUM-END`, and `upb_fetch` passes `sums_l` *including* `UPBSUM-END` into `upb_fetch_missing "$man" "$sums_l"`. Input: a corrupted/truncated `$man` containing only `UPBSUM-END\n` (11 bytes, so `-s "$man"` is true) → `grep -aFxv` matches `UPBSUM-END` against `sums_l`, exits `1` → `upb_fetch_missing` returns `0` → **`upb_fetch` returns `0` for any tampered directory!** Likewise, a `$man` that omits `./results.json` (e.g. lists one intact auxiliary file) passes even if `./results.json` is corrupted.
   - **`here`-without-manifest skips safety checks enforced on fresh transfer:** Lines 46–54 do not check for symlinks/special files (`odd`) or escaped filenames (`\`, newline — line 47's `.?` explicitly admits leading `\` from `sha256sum`, unlike line 75's `^[0-9a-f]` check). Input: peer and local both hold a file named `./a\b.wav` (or `./a<newline>b.wav`, or local holds a symlink `./extra`) → accepted and written into `$man`, violating the documented invariant.

2. **New defects / edge-case checks:**
   - **Temp-file race (`$man.pending.$$`):** Line 50 uses `$$`, which in Bash is the **parent shell PID**, not `$BASHPID`. Two concurrent subshells `( upb_fetch A g ) & ( upb_fetch A g ) &` share the same `$man.pending.$$` and race/clobber each other (and line 53 leaks `$man.pending.$$` if `mv` fails). Use `mktemp` like line 59.
   - **`grep -aFxv` with regex/whitespace:** `-F` (fixed strings) and `-x` (whole line) make regex metacharacters and whitespace safe.
   - **CRLF manifest:** Fails closed (`\r` does not match LF `sums_l`, returns 2).
   - **Empty manifest (0 bytes):** `-s "$man"` is false, so it falls through to the peer-check branch (safe). A 1-byte `\n` manifest fails closed (doesn't match `sums_l`).
   - **Peer holds MORE files than local:** Caught in `here`-without-manifest (`sums_r ⊆ sums_l` fails because the extra peer lines are missing from `sums_l`). Not re-checked once `$man` exists (by design, offline verification).
   - **Locally added files:**
     - Shadowing a transfer file (same path, different content): caught (its manifest line is absent from `sums_l`).
     - Extra local files with new paths (e.g. stray `.wav` from an aborted run or wrong prompt set): **silently accepted** (and in `here`-without-manifest, stamped with `$man`), because `upb_fetch_missing` only checks `manifest ⊆ local` to tolerate scorer outputs. If scorers glob `*.wav`, a stale extra `.wav` corrupts scoring silently.
   - **Residual design limit (not a `fetch.sh` bug, worth noting):** If `$dst/results.json` exists locally without `$man` and the peer returns `rc=1` (peer lacks it), `upb_fetch` assumes it was generated locally and returns `0` without any local integrity check.

3. **Tests (`tests/test_nc1_fetch.py`) — surviving mutations / weak tests:**
   - **Checking only `results.json` instead of all peer files SURVIVES:** in `test_case_a_directory_already_here_is_not_verified_by_its_results_file_alone`, `results.json` itself differs (`INCOMPLETE`), so no test exercises "local has matching `results.json` but peer has additional files (`a.wav` missing locally)".
   - **Removing `-F` (`grep -axv`) SURVIVES:** no test uses regex metacharacters (`[0]`, `a+b`) in filenames (`./a.wav` matches itself even as a regex).
   - **Removing `-x` (`grep -aFv`) SURVIVES:** no test has one filename as a prefix of another (e.g. `a.wav` missing while `a.wav.bak` exists with matching hash, or substring collision).
   - **Removing the `UPBSUM-END` check in the `here` branches (lines 38, 49) SURVIVES:** no test simulates checksum failure/truncation in either `here` branch.
   - **0-byte or corrupt (`UPBSUM-END`) `$man` with unreachable peer is untested.**

4. **Verdict: NO-GO.**
   Minimal changes: (1) strip `UPBSUM-END` from `sums_l` before passing to `upb_fetch_missing`, and verify `$man` contains only valid `^[0-9a-f]{64}  \./` lines including `./results.json`; (2) apply the same `odd`/`esc`/`^[0-9a-f]` rejections to the `here`-without-manifest branch (and verify `$dst/results.json` is not a symlink); (3) use `mktemp` for `$man.pending` and clean it up on `mv` error; (4) add tests for peer-has-more-files (with matching `results.json`), regex/prefix filenames, and corrupt `UPBSUM-END` manifest.

---

### Part C — `standalone/run_train.sh` + `standalone/guards.sh` (U-23, U-25)

1. **Is the finding closed?**
   - **U-23 (default donor receipt):** **Closed in code** — the `else` branch in `run_train.sh` runs `upb_guard_donor` against `standalone/receipts/kab_default.json` with both `kab_train.jsonl` and `kab_eval.jsonl` and language `kab`, and copies `kab_default.json` into `$RUN/DONOR_RECEIPT.json`. *(Note: the actual hashes in `kab_default.json` cannot be verified against the DGX workers' files from this dev machine.)*
   - **U-25 (abbreviations of `--steps` / `--save-every` / `--resume`):** **Closed** — [guards.sh](standalone/guards.sh#L105-L117) refuses any prefix of `--steps`, `--save-every`, `--resume`, and all launcher-set options (including `--`), with `"$name"` quoted so glob metacharacters cannot match.

2. **New defects / minor issues:**
   - In [guards.sh](standalone/guards.sh#L106-L115), `full` is not declared `local`, leaking a global variable into `run_train.sh`.
   - In `run_train.sh` line 21, `[[ "$x" == --resume || "$x" == --resume=* ]]` sets `RESUME=1` even on `--resume=` (empty value) or when `--resume` is passed as the value of another option (e.g. `--recipe --resume`), bypassing the line-25 finished-run check and writing guard/provenance files before `acquire3.py` rejects it.
   - In [guards.sh](standalone/guards.sh#L76-L81), a non-dict JSON receipt (e.g. `[]`) raises `AttributeError` outside the `try` block (still exits 4 via `|| return 4`, just noisy).

3. **Tests (`tests/test_standalone_guards.py`) — surviving mutations / weak tests:**
   - **Reverting `run_train.sh` line 52 back to `experiments/r9/v3/DONOR_RECEIPT.json` SURVIVES** (no test reaches line 52 to assert which receipt is copied into `$RUN/DONOR_RECEIPT.json`).
   - **Dropping the `kab` language argument on `run_train.sh` line 31 SURVIVES** (no test mutates `kab_default.json`'s `"language"` to `"ar"` on the default path).
   - **Refusing full `--resume` in `upb_guard_args` SURVIVES** (only full `--steps` and `--save-every` are checked for non-refusal, never full `--resume`).

4. **Verdict: GO WITH CHANGES.**
   Minimal changes: declare `local full` in `upb_guard_args`; reject `--resume=` (empty path) in `run_train.sh`; add tests for `language != "kab"` on the default receipt, full `--resume` acceptance, and `kab_default.json` being the file copied (or inspect it via a smoke/mock); verify `kab_default.json` hashes on both workers.

---

### Part D — Trainer branch `trainer-rev7` (`upbn/argcheck.py`, `upbn/acquire3.py`, `tests/test_argcheck.py`) (U-08, U-17, U-18, U-20, N-5)

1. **Is the finding closed?**
   - **U-08 (`non_finite`):** **Closed.** Catches `nan`, `+inf`, `-inf` on all float CLI args before range checks.
   - **U-20 / N-5 (`parse_pairs` always strict):** **Mostly closed**, with one edge case: `parse_pairs` in [acquire3.py](upbn/acquire3.py#L339-L351) does not strip `parts[0]` / `parts[1]`, so `--twin-pairs " :  "` (`parts = [" ", "  "]`) passes silently as `{" ": "  "}`, and `"q : k"` produces `{"q ": " k"}` which matches nothing.
   - **U-17 (exact phonetic segment exclusion):** **NOT closed** — broken in `atomic_extension_problems`, broken for multi-segment/geminate/half-long/colon inputs, and collapses short vs long in one direction (details below).
   - **U-18 (resume manifest check):** **NOT closed for old-format checkpoints** — role swaps pass silently (details below).

2. **New defects and specific questions:**
   - **CRITICAL — `atomic_extension_problems` still strips `"ː"` and misses excluded long segments:**
     In [acquire3.py](upbn/acquire3.py#L298), `held = sorted(k for k in vocab_keys if base_key(k).replace("ː", "") in excluded)` was **not updated**. With `--exclude-donor-segments aː`, `set(excl)` is `{"aː"}`, while `base_key(k).replace("ː", "")` strips `"ː"` from every `k`, so `"aː"` in `vocab_keys` can **never** match `held` — an excluded long segment with a vocabulary row in `atomic_fixed` silently passes!
   - **Unmarked item = "every length" vs owner's instruction & doubled-segment gemination:**
     - **Collapses phonemic length in one direction:** Under `argcheck.py`, `--exclude-donor-segments a` (or `t`) excludes both `a` and `aː` (`t` and `tː`). It is **impossible** to hold out short `a` while keeping `aː`, or singleton `t` while keeping geminate `tː`, contradicting *"exact phonetic segment exclusion including phonemic length and gemination, without collapsing meaningful length distinctions"*. Backward compatibility with past holdouts that wanted both `zˤ` and `zˤː` should be explicit (`zˤ,zˤː` or an explicit wildcard), not silent expansion of every unmarked phoneme.
     - **Doubled-segment gemination (`tt`, `zˤzˤ`) is silently broken:** `exclusion_sets("tt", key)` accepts `"tt"` without error into `any_length = {"tt"}`, but [phonetics_v2.py](upbn/phonetics_v2.py#L225-L277) `segment_utterance` splits `"tt"` into two tokens `["t", "t"]`. Result: `--exclude-donor-segments tt` **matches zero rows silently** (and `--exclude-donor-segments tː` also excludes zero rows if the manifest writes geminates as `tt`).
   - **Half-long (`ˑ`), extra-short (`\u0306`), and non-ASCII/ASCII colon variants (`:`, `꞉`):**
     - [phonetics_v2.py](upbn/phonetics_v2.py#L28-L29) explicitly models `"ˑ": "half_long"` and `"\u0306": "extra_short"`, yet `argcheck.py` hardcodes only `LENGTH = "ː"`. So `--exclude-donor-segments zˤ` lets `zˤˑ` leak into training despite claiming "every length", and `--exclude-donor-segments ˑ` is not rejected as a bare modifier.
     - `--exclude-donor-segments a:` (ASCII colon U+003A) or `a꞉` (U+A789) is silently accepted into `any_length` and matches **zero** rows because `segment_utterance` splits `:`/`꞉` into a separate token!
   - **Normalisation parity (item vs row tokens):** **Not equal.** Row tokens pass through `v2.segment_utterance(r["ipa"], seg_cfg)` (which runs `normalize_ipa` → `segment_word` with `seg_cfg.sequential_modifiers` and `keep_punctuation` → NFC per token), whereas exclusion items only run `v2.base_segment_key(v2.normalize_ipa(item, seg_cfg))` — never `segment_word`/`segment_utterance`! Consequences:
     1. Multi-segment items (`tt`, `a:`, `a꞉`, `zˤ z`) are not caught and silently exclude nothing.
     2. Under `seg_cfg.sequential_modifiers=("ː",)`, rows yield `["a", "ː"]` while `exact_long` holds `{"aː"}` (never matches).
     3. Two spacing modifiers in opposite order (`zːˤ` vs `zˤː`) do not match (NFC does not reorder spacing modifiers).
   - **Old-format manifest record bypass & false rejection:**
     - **Role-swap bypass:** For a rev ≤6 checkpoint (`{path: sha256}` without `"by_role"`), `manifest_problem()` compares sorted multisets of hashes. Resuming a rev-6 checkpoint with `--donor-manifest` and `--donor-dev-manifest` **swapped** (training on the dev set!) passes `old == new` and returns `None`.
     - **False rejection on shared paths:** If an old checkpoint passed the same file for two roles, `{str(p): sha}` has 3 keys while `current` has 4 → `old == new` is always False.
     - **Why this is unnecessary:** [acquire3.py](upbn/acquire3.py#L633) already stores `donor_manifest`, `donor_dev_manifest`, `replay_manifest`, `replay_dev_manifest` paths in `ck["config"]`! Passing `ck["config"]` to `manifest_problem` gives exact by-role hash lookup even for old checkpoints (`stored[ck["config"][r]]`), closing both the role-swap bypass and the shared-path bug.
     - Also: `manifest_problem` crashes with `AttributeError` if `stored` is a non-dict (e.g. list) instead of returning an error string.
   - **Missing provenance hash:** [acquire3.py](upbn/acquire3.py#L643-L644) `config["sources"]` does **not** include `"argcheck.py"`, so checkpoints and `config.json` omit the hash of the new module.

3. **Tests (`tests/test_argcheck.py`) — surviving mutations / weak tests:**
   - **Dropping `donor_dev_manifest` and `replay_dev_manifest` from `MANIFEST_ROLES` check in `manifest_problem` SURVIVES** (only `donor_manifest` and `replay_manifest` are ever perturbed).
   - **Fake `key` function hides real `phonetics_v2` integration:** `test_argcheck.py` never runs with `v2.base_segment_key`, `v2.normalize_ipa`, and `v2.segment_utterance` (so ASCII `g`→`ɡ`, `tt`, `a:`, `a꞉`, `zˤˑ`, `sequential_modifiers` are untested).
   - **No test exercises `acquire3.py`'s call sites** (`atomic_extension_problems` with `"aː"`, `parse_pairs` with `retain_weight == 0`, `non_finite` exit, or `manifest_problem` on resume).

4. **Training behaviour & pinning requirements (Part D only):**
   - **Change of training behaviour for valid arguments?** **No** for runs with valid finite arguments, valid `--twin-pairs`, and either no `--exclude-donor-segments` or unmarked exclusions (`zˤ,sˤ`): RNG draws, data filtering, model weights, losses, and optimizer steps are identical (only `config["manifests_sha256"]` adds `"by_role"` metadata). Runs that passed a length-marked exclusion (`aː`) change behaviour because rev 6 was broken and excluded nothing.
   - **Required before pinning as trainer revision 7:**
     1. Fix all Part D defects above (`atomic_extension_problems` using `AC.is_excluded`, exact segment-exclusion semantics + single-segment validation via `segment_utterance` + gemination/half-long/colon handling, by-role old-format manifest check via `ck["config"]`, `parse_pairs` stripping, adding `"argcheck.py"` to `config["sources"]`).
     2. Add pure tests against real `phonetics_v2` and `atomic_extension_problems` + `parse_pairs`, killing all surviving mutations.
     3. Update `build_ledger.py` and the pinned sources sha256 file (including `upbn/argcheck.py`), rebuild ledger (`ledger consistent`).
     4. Run GPU verification on a worker: (a) rev6 vs rev7 bit-for-bit equivalence smoke on valid args; (b) GPU smoke of `--resume` (rev7→rev7 and rev6→rev7, valid and role-swapped manifests); (c) GPU smoke of length-marked `--exclude-donor-segments` including `atomic_fixed` + `--atomic-add-donor-segments`.
     5. Independent review of the updated diff before pinning to any stage.

5. **Verdict: NO-GO.**

---

### Part E — Runtime repository (M-01, M-08, M-09, M-10, M-15, N-6)

1. **Is the finding closed?**
   - **M-01 (manifest readers fail closed):** **Mostly closed**, with two concrete gaps:
     - **Broken symlink bypass:** `read_manifest` checks `if not m.exists(): return {}`. For a broken symlink `manifest.json -> /moved/manifest.json`, `Path.exists()` is `False` → silently treated as absent (`{}` → v1, no stress) instead of failing closed!
     - **`--keep-stress` short-circuit in `server.py` line 168:** `keep_stress = a.keep_stress or manifest_keep_stress(a.model)` skips `manifest_keep_stress` when `--keep-stress` is passed, so a malformed `{"keep_stress": "yes"}` is never checked (though `manifest_g2p_tables` still parses the JSON).
   - **M-08 (`check_manifest` empty language list):** **Closed in `check_manifest` itself, UNVERIFIED at caller (`batch.py`):**
     - Also note: an explicit `{"languages": null}` in `manifest.json` passes `trained is None` and silently permits serving every language (distinguishing absent key vs explicit `null` is safer).
     - Non-string elements in `trained` (e.g. `["zu", 123]`) crash with `TypeError` on `sorted(trained)` only when `extra` is non-empty.
   - **M-09 (`backend_for_map` `keep_stress`):** **Closed.**
   - **M-10 (`words_of` unknown table version):** **Mostly closed** — `version = g2p_tables or DEFAULT_G2P_TABLES` still silently maps `g2p_tables=""`, `False`, or `0` to `"v1"` instead of raising `ValueError`.
   - **M-15 (`swahili_penultimate_stress` vowelless word):** **Closed** for marks stripped into `atoms` (cannot verify lines 1–81 of `ipa_words.py` from bundle to confirm secondary stress `ˌ` is also stripped).
   - **N-6 (CI trigger on `labs/phoneme_tts/**`):** **Closed** for both `push` and `pull_request` (job body not in bundle).

2. **Released model folders & caller analysis:**
   - **Absent `manifest.json`:** `read_manifest` → `{}`; `manifest_keep_stress` → `False`; `manifest_g2p_tables` → `"v1"`. Same as released **except** broken symlink (see above).
   - **Present `manifest.json`, key absent:** `manifest_keep_stress` → `False`; `manifest_g2p_tables` → `"v1"`. Same as released.
   - **Present `manifest.json`, key present:**
     - `keep_stress: true/false` → same as released. If any released manifest ever wrote `"keep_stress": null` or `0`/`1`, it now raises `ValueError` (previously `bool(...)`).
     - `g2p_tables: "v1"/"v2"` → same as released; unknown version → `ValueError` (same as before).
     - `swahili_penultimate_stress` on vowelless word (`"ˈstr"`): changes only if a released Swahili model uses `keep_stress=True`.
   - **CRITICAL UNVERIFIED QUESTION — `trained is None` vs `[]` in callers:**
     `server.py` line 181 calls `check_manifest(langs, tts.info.get("languages"))`. **`hybrid/tts/phonemes/batch.py` (which populates `tts.info`) is NOT in the bundle.** If `PhonemeBatchTTS.load()` defaults missing `"languages"` to `[]` (e.g. `list(manifest.get("languages") or [])`), then **every released/legacy model without `"languages"` in `manifest.json` will now fail to start!** This MUST be verified in `batch.py` (and all other `check_manifest` callers) before merging.

3. **Tests (`hybrid/tests/test_g2p_versions.py`) — surviving mutations / weak tests:**
   - **Removing absent-file handling in `manifest_g2p_tables` SURVIVES** (`manifest_g2p_tables` is never called on an absent file, nor on present `{}` without keys).
   - **Removing `OSError` from `except (OSError, ValueError)` SURVIVES** (no test passes an unreadable file / directory named `manifest.json` / broken symlink).
   - **Weakening `isinstance(v, bool)` to allow `0`/`1`/`None` SURVIVES** (only `"yes"` is tested).
   - **Removing `bytes` or `set`/`frozenset` from `check_manifest` SURVIVES** (only `[]`, `()`, `"zu"`, `{}` are tested).
   - **Mutating `base(words, keep_stress=keep_stress)` → `base(words, keep_stress=False)` in `rule_g2p.py` SURVIVES** if `v2/zu.csv` emits no stress on `"abantu"` (the test never asserts `"ˈ" in ...` or that `keep_stress=True != keep_stress=False`).
   - **Secondary stress `"ˌstr"` in `swahili_penultimate_stress` and `words_of(..., "")` are untested.**

4. **Verdict: GO WITH CHANGES (blocked on verifying `batch.py` callers of `check_manifest`).**
   Minimal changes: (1) verify `batch.py` (and every caller) passes `None`, never `[]`, when `"languages"` is absent, and uses `read_manifest` or fails closed too; (2) check `if not m.is_symlink() and not m.exists(): return {}` in `read_manifest`; (3) evaluate `manifest_keep_stress(a.model)` unconditionally before `or a.keep_stress`; (4) change `words_of` to `DEFAULT_G2P_TABLES if g2p_tables is None else g2p_tables` (after confirming no caller passes `""` as default); (5) add tests for broken symlink/unreadable manifest, `manifest_g2p_tables` on absent/`{}`, `keep_stress` with `0`/`1`/`None`, `keep_stress=True` actually changing output in `rule_g2p`, and `"ˌstr"`.

---

### Summary table

| Part | Item | Status | Severity | Concrete input | Minimal fix |
|---|---|---|---|---|---|
| A | `twin_decoded_twin > twin_read` unchecked | Open (new) | High | `twin_read=24, twin_decoded_twin=25` | Add `above("twin_decoded_twin", "twin_read", ...)` in `counts()` |
| A | `absent_arm` not coverage-gated in `evaluator_status` | Open (new) | High | `absent_arm` `B` has `target_read=150, target_scored=1, marked_and_identity=0` | Require `absent_arm` to pass `coverage_min` (target & twin) in `evaluator_status()` |
| A | Vacuous gate thresholds accepted | Open (new) | Medium | Plan with `coverage_min=0, twin_false_alarm_max=1, twin_preserved_min=0` | Enforce `coverage_min > 0`, `twin_preserved_min > 0`, `twin_false_alarm_max < 1` |
| A | `legacy_count_only` schema collision & mislabeling | Open (new) | High | `judge(gated_plan, tables, legacy_count_only=True)` | Distinct schema `upb-cycle-verdicts/2-legacy-count-only`; don't run `twin_gates` (or refuse gated plan) in legacy mode |
| A | `TWIN_DAMAGED` vs `ABSENT` / `PRESENT_WITHOUT_ITS_ROWS` | Open (new) | Medium | `B` (`has:["B"]`) with `marked_and_identity=5, twin_marked=24, twin_decoded_twin=0` → `"ABSENT"` | Surface twin damage on `ABSENT`/`FORGOTTEN`/`NOT_ACQUIRED`; don't mask `PRESENT_WITHOUT_ITS_ROWS` |
| A | Surviving denominator/boundary mutations | Test gap | Medium | `twin_read=100, twin_scored=90, twin_decoded_twin=70, twin_marked=14` | Test `twin_scored != twin_read`, `cov_w=0.9`, negative/`>1` gates |
| B | `UPBSUM-END` sentinel passes `upb_fetch_missing` | Open (new) | High | `$man` containing `UPBSUM-END\n` (11 B) with corrupted `a.wav` | Strip `UPBSUM-END` from `sums_l`; validate `$man` format and presence of `./results.json` |
| B | `here`-no-manifest skips `odd`/`esc`/`^[0-9a-f]` checks | Open (new) | High | Peer & local contain `./a\b.wav` or local symlink `./extra` | Apply same symlink/special/escape/hex-prefix checks as fresh fetch |
| B | `$man.pending.$$` subshell race | Open (new) | Medium | `( upb_fetch A g ) & ( upb_fetch A g ) &` | Use `mktemp` for pending manifest and remove on `mv` failure |
| B | Missing tests for peer-has-more-files, `-F`, `-x` | Test gap | Medium | Matching `results.json` + missing `a.wav`; filename `a+b[0].wav` | Add tests for subset-of-peer, regex/prefix filenames, corrupt `$man` |
| C | `full` not `local` in `upb_guard_args` | Minor (new) | Low | Any `upb_guard_args` call | Declare `local a name f full` in [guards.sh](standalone/guards.sh#L106) |
| C | `--resume=` / `--recipe --resume` sets `RESUME=1` | Minor (new) | Low | `run_train.sh RUN P --resume=` | Require non-empty value on `--resume=*` and option-position parsing |
| C | Untested default copy, `kab` lang, full `--resume` | Test gap | Low | `kab_default.json` with `"language": "ar"` | Add unit tests for all three; verify `kab_default.json` hashes on workers |
| D | `atomic_extension_problems` strips `"ː"` | Open (U-17) | Critical | `--exclude-donor-segments aː` with `"aː"` in `atomic_fixed` vocab | Pass `excl_sets` and check `AC.is_excluded([base_key(k)], excl_sets)` in [acquire3.py](upbn/acquire3.py#L298) |
| D | Exclusion collapses short/long; misses `ˑ`/`\u0306`; accepts `tt`/`a:`/`a꞉` | Open (U-17) | Critical | `--exclude-donor-segments tt`, `a:`, `a꞉`, `zˤ` vs `zˤˑ`, or wanting short `a` without `aː` | Validate each item via `v2.segment_utterance` (must be 1 token, or explicit geminate handling); handle `ˑ`/`\u0306`; make exact match default or provide explicit length-wildcard syntax |
| D | Old-format `manifest_problem` allows role swap & breaks shared paths | Open (U-18) | High | Rev-6 ckpt resumed with `--donor-manifest` & `--donor-dev-manifest` swapped | Resolve roles from `ck["config"][role]` into `stored[path]`; guard non-dict `stored` |
| D | `parse_pairs` accepts whitespace-only pairs | Open (U-20) | Medium | `--twin-pairs " :  "` | Strip `parts[0]` and `parts[1]` before emptiness/equality checks |
| D | `upbn/argcheck.py` missing from `config["sources"]` | Open (new) | Medium | Any rev-7 run | Add `"argcheck.py"` to `config["sources"]` in [acquire3.py](upbn/acquire3.py#L643) |
| E | Broken symlink `manifest.json` treated as absent | Open (M-01) | High | `manifest.json -> /nonexistent` | Check `if not m.is_symlink() and not m.exists(): return {}` |
| E | `--keep-stress` short-circuits `manifest_keep_stress` | Open (M-01) | Medium | `--keep-stress` with `{"keep_stress": "yes"}` | Call `m_ks = manifest_keep_stress(a.model); keep_stress = a.keep_stress or m_ks` |
| E | `batch.py` caller of `check_manifest` unverified | Unverified (M-08) | High | Legacy folder where `batch.py` sets `tts.info["languages"] = []` | Inspect `batch.py` & all callers; ensure absent key → `None` (and reject explicit `"languages": null`) |
| E | `words_of` maps `""`/`0`/`False` to `"v1"` | Open (M-10) | Low | `words_of("a/b", "sw", "")` | Use `DEFAULT_G2P_TABLES if g2p_tables is None else g2p_tables` (after checking callers) |
| E | Test gaps (`OSError`, `manifest_g2p_tables` absent, `keep_stress` effect, `ˌstr`) | Test gap | Medium | Unreadable `manifest.json`; `{"keep_stress": 1}`; `"ˌstr"` | Add targeted regression tests in `test_g2p_versions.py` |

---

### What was NOT verified in this review
- **Test execution:** No test suite (`pytest`) was executed; all findings are from static reading of the bundle plus local [guards.sh](standalone/guards.sh), [phonetics_v2.py](upbn/phonetics_v2.py), and [acquire3.py](upbn/acquire3.py).
- **Files absent from the bundle:** `hybrid/tts/phonemes/batch.py` (critical for `tts.info.get("languages")` in Part E), `hybrid/tts/phonemes/frontend.py` (`g2p_tables_of`), lines 1–81 of `labs/phoneme_tts/ipa_words.py` (`atoms` construction for `swahili_penultimate_stress`), `labs/phoneme_tts/g2p/v2/zu.csv`, and the `jobs:` body of `.github/workflows/hybrid-tests.yml`.
- **Worker-side facts:** `standalone/receipts/kab_default.json` hashes against the actual Kabyle manifests on both DGX workers, and GPU bit-for-bit equivalence / resume / atomic-exclusion smoke tests for `trainer-rev7`.
