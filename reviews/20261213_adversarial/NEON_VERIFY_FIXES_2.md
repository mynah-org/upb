Confirmed: `END-OF-BUNDLE-MARKER-7Q4` is visible in full.

---

### 1. Status of First-Verification Rows

**Part A — [verdicts.py](experiments/nc1/verdicts.py) / [test_nc1_verdicts.py](tests/test_nc1_verdicts.py)**
- `twin_decoded_twin > twin_read` unchecked → **CLOSED** (`verdicts.py:117`, tested at [test_nc1_verdicts.py](tests/test_nc1_verdicts.py#L277-L278)).
- `absent_arm` not coverage-gated in `evaluator_status` → **CLOSED** (`verdicts.py:142-146`, tested at [test_nc1_verdicts.py](tests/test_nc1_verdicts.py#L233-L239)).
- Vacuous gate thresholds accepted → **CLOSED** (`verdicts.py:66-70`, tested at [test_nc1_verdicts.py](tests/test_nc1_verdicts.py#L242-L246)).
- `legacy_count_only` schema collision & mislabeling → **PARTLY** (distinct schema at `verdicts.py:161` and full-gated refusal at `verdicts.py:64-65`, **but** a partially gated plan with 1–2 of `GATES` passes `legacy_count_only=True` because line 64 checks `not missing` instead of `any(g in cap for g in GATES)`).
- `TWIN_DAMAGED` vs `ABSENT` / `PRESENT_WITHOUT_ITS_ROWS` → **CLOSED** (`verdicts.py:185-190,209`, tested at [test_nc1_verdicts.py](tests/test_nc1_verdicts.py#L252-L264); minor stale docstring at `verdicts.py:20` still lists `PRESENT_WITHOUT_ITS_ROWS` as renamed to `TWIN_DAMAGED`).
- Surviving denominator/boundary mutations → **CLOSED** ([test_nc1_verdicts.py](tests/test_nc1_verdicts.py#L267-L278) kills `twin_scored` vs `twin_read` swaps on `fa`, `kept`, and `cov_w`; minor upper/lower bound test gaps remain, listed in §4).

**Part B — [fetch.sh](experiments/nc1/fetch.sh) / [test_nc1_fetch.py](tests/test_nc1_fetch.py)**
- `UPBSUM-END` sentinel passes `upb_fetch_missing` → **CLOSED** (`upb_fetch_list_ok` at `fetch.sh:28-33`, sentinel stripped + manifest validated at `fetch.sh:54-56`; tested at [test_nc1_fetch.py](tests/test_nc1_fetch.py#L213-L224)).
- `here`-no-manifest skips `odd`/`esc`/`^[0-9a-f]` checks → **PARTLY** (`upb_fetch_tree_problem` and `upb_fetch_list_ok "$sums_r"` added at `fetch.sh:34-39,71-72`, **but** if `$dst` itself is a symlink to a directory containing `results.json` plus symlinks or backslash filenames, `find "$dst" -mindepth 1` does not descend into `$dst` and prints nothing while `cd "$dst" && find .` in `upb_fetch_sums` follows it; also `esc` and `upb_fetch_list_ok "$sums_r"` in this branch have no tests).
- `$man.pending.$$` subshell race → **CLOSED** (`mktemp "$man.pending.XXXXXX"` + `rm -f` on failure at `fetch.sh:74-77`; fresh-fetch `stamp` already includes `${tmp##*.}` at `fetch.sh:81`).
- Missing tests for peer-has-more-files, `-F`, `-x` → **PARTLY** (peer-has-more-files at [test_nc1_fetch.py](tests/test_nc1_fetch.py#L227-L233), `-F` at [test_nc1_fetch.py](tests/test_nc1_fetch.py#L236-L246), corrupt `$man` at [test_nc1_fetch.py](tests/test_nc1_fetch.py#L213-L224); **no prefix-filename test** for `-x`, so dropping `-x` from `grep -aFxv` survives).

**Part C — [guards.sh](standalone/guards.sh) / [run_train.sh](standalone/run_train.sh) / [test_standalone_guards.py](tests/test_standalone_guards.py)**
- `full` not `local` in `upb_guard_args` → **CLOSED** ([guards.sh](standalone/guards.sh#L106)).
- `--resume=` / `--recipe --resume` sets `RESUME=1` → **PARTLY** (`--resume=` refused at [run_train.sh](standalone/run_train.sh#L22), **but** bare trailing `--resume` with no value and non-option-position `--recipe --resume` still set `RESUME=1` at [run_train.sh](standalone/run_train.sh#L21) and bypass the finished-run exit-6 guard at line 25, allowing guard/provenance files to be written into a finished run).
- Untested default copy, `kab` lang, full `--resume` → **PARTLY** (`kab` lang is tested and default copy is source-asserted at [test_standalone_guards.py](tests/test_standalone_guards.py#L311-L322); **full `--resume <ckpt>` is still completely untested**, and worker-side `kab_default.json` hashes cannot be verified here).

**Part D — `upbn/argcheck.py`, `upbn/acquire3.py` (branch diff), `tests/test_argcheck.py`, `tests/test_objective3.py`**
- `atomic_extension_problems` strips `"ː"` → **CLOSED** (`acquire3.py:299,540` now call `AC.is_excluded([base_key(k)], excluded)`; tested in `test_objective3.py:670-671`; stale annotation `excluded: set` remains at `acquire3.py:284`).
- Exclusion collapses short/long; misses `ˑ`/`\u0306`; accepts `tt`/`a:`/`a꞉` → **PARTLY** (syntax redesign is sound in concept, **but** Critical NFC bug breaks `\u0306`/`ă`..`ŭ` with the real `phonetics_v2` segmenter, High length-mark placement bug breaks `tː͡s` vs `t͡sː` and `zːˤ` vs `zˤː`, doubled geminates `tt`/`t t` are unhandled, and unknown/punctuation/malformed 1-token items are accepted — see §2 and §3).
- Old-format `manifest_problem` allows role swap & breaks shared paths → **CLOSED** (`argcheck.py:63-79` maps 4-key old records by `MANIFEST_ROLES` order and fails closed on `<4` shared-path records; `acquire3.py:447,461-463,675` record and check `by_role`; tested in `test_argcheck.py:74-89`).
- `parse_pairs` accepts whitespace-only pairs → **CLOSED in code, UNTESTED** (`acquire3.py:347,387-388,573` strip `parts` and validate `--twin-pairs` unconditionally, but no test in the diff exercises `parse_pairs`).
- `upbn/argcheck.py` missing from `config["sources"]` → **CLOSED** (`acquire3.py:657`).

**Part E — runtime repository (`batch.py`, `inproc_build.py`, `server.py`, `ipa_words.py`, `test_g2p_versions.py`)**
- Broken symlink `manifest.json` treated as absent → **CLOSED** (`server.py:106`, `batch.py:82`, tested at `test_g2p_versions.py:307-316`).
- `--keep-stress` short-circuits `manifest_keep_stress` → **CLOSED** (`server.py:186-187`, `inproc_build.py:64-65`).
- `batch.py` caller of `check_manifest` unverified → **CLOSED** (`batch.py:77-96,219-220`, `server.py:74-81,205`, `inproc_build.py:74`, tested at `test_g2p_versions.py:284-304`; note `batch.py:219-220` reads `manifest.json` twice and other runtime-repo callers outside the bundle were not inspected).
- `words_of` maps `""`/`0`/`False` to `"v1"` → **CLOSED** (`ipa_words.py:232`, tested at `test_g2p_versions.py:319-324`).
- Test gaps (`OSError`, `manifest_g2p_tables` absent, `keep_stress` effect, `ˌstr`) → **PARTLY** (broken-symlink `OSError` and `ˌstr` added; `manifest_g2p_tables` on absent file and `{"keep_stress": 1}` / `keep_stress` behavioral tests were not added in this diff).

---

### 2. New Defects Introduced by These Corrections

1. **D — Critical: `argcheck.strip_length()` operates on NFC strings, breaking extra-short `\u0306` on all precomposable vowels (`ă`, `ĕ`, `ĭ`, `ŏ`, `ŭ`, `ẵ`, …) with the real `phonetics_v2` segmenter (`upbn/argcheck.py:12-13`, `tests/test_argcheck.py:13-22`).**
   - [phonetics_v2.py](upbn/phonetics_v2.py#L265) (`segment_word`) and [phonetics_v2.py](upbn/phonetics_v2.py#L422) (`base_segment_key`) return **NFC** strings: `"a\u0306"` becomes single codepoint `'\u0103'` (`'ă'`), where `'\u0306'` is not present.
   - `argcheck.strip_length('ă')` returns `'ă'` unchanged, so `has_length` is `False`:
     - `--exclude-donor-segments "a\u0306"` (or `"ă"`) is **refused** with `does not say which lengths it excludes`.
     - `--exclude-donor-segments "a*"` **fails to exclude** rows containing `ă` (`a\u0306`), and likewise `e*`/`i*`/`o*`/`u*` leak `ĕ`/`ĭ`/`ŏ`/`ŭ`.
     - Contradictory `"a\u0306!"` and `"a\u0306*"` are **accepted**.
   - `tests/test_argcheck.py:66` (`assert sets("ă") == (set(), {"ă"})`) passed only because `test_argcheck.py` mocks `keys_of` without NFC normalization instead of importing pure-Python `upbn.phonetics_v2`.
2. **A — Medium: Partially gated plan silently accepted in `legacy_count_only=True` (`experiments/nc1/verdicts.py:61-65`).**
   - A plan containing 1 or 2 keys from `GATES` (e.g. a typo in `twin_preserved_min`) makes `missing` non-empty, so `if legacy_count_only and not missing:` does not fire; `judge()` then ignores the present gates without error.
3. **B — High: Symlinked destination directory `$dst` bypasses `upb_fetch_tree_problem` (`experiments/nc1/fetch.sh:34-39,71`).**
   - Empirically verified: when `$dst` is a symlink to a directory containing `results.json` and a nested symlink `extra -> /nonexistent`, `find "$dst" -mindepth 1 ! -type f ! -type d` prints empty output (does not dereference `$dst`), while `upb_fetch_sums` (`cd "$dst" && find . -type f`) follows `$dst` and hashes its files, so `upb_fetch` accepts the symlinked tree and writes `$man`.
4. **D — Medium: Non-phonetic / unknown / malformed single-token items accepted (`upbn/argcheck.py:39`, `upbn/acquire3.py:479`).**
   - Because `exclusion_sets` only checks `len(keys) == 1` and `bool(strip_length(keys[0]))`, `".*"`, `"Q*"` (unknown uppercase typo), `"ᵑ*"` (lone prefix modifier), `"t͡*"` (dangling tie), and `"\u0303*"` (lone combining mark) are all accepted; and with `stress="attach"`, `"ˈa*"` silently strips stress.
5. **D — Low: `config["excluded_segments"]` writes bare `"a"` for `"a!"` (`upbn/acquire3.py:482`).**
   - `sorted({k + "*" for k in excl_sets[0]} | excl_sets[1])` serializes short-only `"a!"` as bare `"a"` — indistinguishable from revision-6 `"excluded_segments"` (where bare `"a"` meant all lengths) and invalid as input to rev-7 `--exclude-donor-segments`.
6. **D — Low: Corrupt non-dict `"by_role"` ignored when 4 path keys are present (`upbn/argcheck.py:69-72`).**
   - `if isinstance(stored.get("by_role"), dict):` falls through to the legacy `else:` branch if `"by_role"` is present with a non-dict value (e.g., `None` or `"bad"`).
7. **A — Low: Docstring contradiction (`experiments/nc1/verdicts.py:20` vs `:22,188`).**
   - Line 20 still says `PRESENT_WITHOUT_ITS_ROWS` with a failed twin gate becomes `TWIN_DAMAGED`, contradicting line 22 and line 188.
8. **E — Low: Double read of `manifest.json` in `PhonemeBatchTTS.load` (`hybrid/tts/phonemes/batch.py:219-220`).**
   - Calls `manifest_languages(folder)` and `manifest_languages_declared(folder)` back-to-back (redundant I/O + minor TOCTOU window).
9. **B — Low: Cleanup `rm -f` on fresh-fetch manifest failure missing (`fetch.sh:104,109`) and `rm -f` without `|| true` (`fetch.sh:74,76,77`).**

---

### 3. Deep Assessment of D: Exact Phonetic Segment Exclusion

Does D now meet *"exact phonetic segment exclusion including phonemic length and gemination, without collapsing meaningful length distinctions"*? **No — not yet**, for four concrete reasons:

1. **Extra-short NFC failure (Critical):** As shown in §2.1, `strip_length` does not NFD-decompose before filtering `LENGTH_MARKS`, so `ă`/`ĕ`/`ĭ`/`ŏ`/`ŭ` (`a\u0306`..`u\u0306`) cannot be excluded via `a\u0306` and leak past `a*`..`u*`.
2. **Length-mark placement inside affricates and around secondary articulations (High):**
   - In [phonetics_v2.py](upbn/phonetics_v2.py#L225-L265), `"tː͡s"` (standard IPA geminate affricate with lengthened closure) and `"t͡sː"` both segment as 1 token and produce **identical** 69-D feature vectors in [phonetics_v2.py](upbn/phonetics_v2.py#L292-L398); likewise `"zːˤ"` vs `"zˤː"`, `"tːʰ"` vs `"tʰː"`, and `"aː\u0303"` vs `"ãː"`.
   - Because `argcheck.py` matches `exact` by raw string equality (`k in exact`), `--exclude-donor-segments "t͡sː"` misses `"tː͡s"`, `"zˤː"` misses `"zːˤ"`, and `"ãː"` misses `"aː\u0303"` (whereas `X*` catches both positions for `ː`/`ˑ`, and will catch `aː\u0303`/`ãː` once `strip_length` does NFD→strip→NFC).
   - Note also a segmenter quirk in [phonetics_v2.py](upbn/phonetics_v2.py#L252): `"t͡ːs"` (length *after* the tie) resets `joining = False` and splits into two tokens `['t͡ː', 's']`.
   - Fix in `argcheck.py`: key exact entries by canonical `(strip_length(k), length_marks(k))` (extracting `LENGTH_MARKS` from `NFD(k)` as a sorted tuple) so modifier placement is invariant while `∅`, `ː`, `ˑ`, `\u0306`, `ːː` remain distinct.
3. **Gemination written as a doubled segment (`tt`, `zˤzˤ`, or across a word boundary `t t`) (High/Design limit):**
   - [phonetics_v2.py](upbn/phonetics_v2.py#L225-L277) emits two separate tokens `["t", "t"]` for both intra-word `tt` and cross-word `t t`.
   - `t*` excludes singletons *and* doubled `tt`/`t t` (safe for whole-segment holdout).
   - However, `tː` **misses** doubled `tt` / `zˤzˤ` / `t t`, `t!` **removes** doubled `tt` / `t t` along with singletons, and `tt` / `tt*` / `tt!` is refused.
   - Per-token exclusion therefore covers single-token length notation (`Cː`/`Vː`/`ˑ`/`\u0306`) only. If any corpus represents gemination as doubled segments `CC` (or distinguishes intra-word `tt` from cross-boundary `t t`), either manifests must enforce canonical `Cː` notation before training, or `is_excluded` must take `SegmentToken` sequences (with `word_final`/`word_initial` boundary checks) rather than flat per-token keys.
4. **Does `keys_of` on the item equal the per-token key used on the rows?**
   - In `upbn/acquire3.py:479` and `:485`, **yes**: both run `[v2.base_segment_key(t.text) for t in v2.segment_utterance(..., seg_cfg)]` (and `atomic_extension_problems` uses `v2.base_segment_key` over `enc.seg_to_id`, which is built via `v2.segment_utterance` + `v2.base_segment_key`).
   - In `tests/test_argcheck.py`, **no**: the test double `keys_of` omits NFC normalization, `BASES`, `TIES`, `PREFIX_MODIFIERS_V2`, and `g→ɡ` canonicalization — directly masking the Critical NFC bug.

---

### 4. Surviving Mutations Tests Let Live

- **A:** Removing `hi=1` on `twin_preserved_min` or `lo=0` on `twin_false_alarm_max` in `verdicts.py:68-69`; changing `<=` to `<` at `coverage_min=1.0` / `twin_preserved_min=1.0` or `>=` to `>` at `twin_false_alarm_max=0.0`; changing `legacy_count_only` partial-gate handling (`verdicts.py:64`).
- **B:** Removing `-x` from `grep -aFxv` (`fetch.sh:24` — no prefix-filename test like deleting `a.wav` while keeping identical `a.wav.bak`); deleting the `esc` check in `upb_fetch_tree_problem` (`fetch.sh:37`) **and** deleting `! upb_fetch_list_ok "$sums_r"` (`fetch.sh:72`) — neither is exercised by any `here`-no-manifest test; omitting `-L "$1"` check on symlinked `$dst`.
- **C:** Deleting `RESUME=1` entirely (`run_train.sh:21`) or adding `--resume` to `forbidden` (`guards.sh:106`) — no test ever invokes `launcher` or `run_args` with a valid `--resume ckpt.pt`.
- **D:** Every NFC/`phonetics_v2` mismatch (`argcheck.py:12-13` — `test_argcheck.py` uses fake `keys_of`); removing `parts = [q.strip() for q in parts]` (`acquire3.py:347`) or removing `parse_pairs` from `main()` (`acquire3.py:387-388`) — zero tests for `parse_pairs`; removing `isinstance(v, str)` check or `len(old) != 4` upper bound (`argcheck.py:72`) — no test with 5 keys or non-string value in legacy `manifests_sha256`; removing `"argcheck.py"` from `config["sources"]` (`acquire3.py:657`).
- **E:** Mutating `manifest_g2p_tables` absent-file fallback or `manifest_keep_stress` rejecting `{"keep_stress": 1}` (not covered in this diff); mutating `server.py:186` / `inproc_build.py:64` back to short-circuit `or` (untested `# pragma: no cover` entrypoints).

---

### 5. Verdicts

- **A (merge/deploy): GO WITH CHANGES** — Fix partial-gate acceptance under `legacy_count_only=True` (`any(g in cap for g in GATES)`), fix docstring line 20, add `twin_preserved_min > 1` / `twin_false_alarm_max < 0` tests.
- **B (merge/deploy): GO WITH CHANGES** — Refuse symlinked `$dst` in `upb_fetch_tree_problem` (and reuse `upb_fetch_tree_problem` in fresh fetch), add tests for `-x` (prefix filename) and `here`-no-manifest `esc`/`upb_fetch_list_ok "$sums_r"`, clean up pending manifest on fresh-fetch write/`mv` error and guard `rm -f` with `|| true`.
- **C (merge/deploy): GO WITH CHANGES** — Refuse trailing `--resume` without value and parse `--resume` in option position, add positive `--resume <ckpt>` test (against finished `$RUN/train/results.json` and `upb_guard_args`), and verify `kab_default.json` hashes on both DGX workers before deployment.
- **D (pinned trainer revision after stop-loss logging + data-prep source pin): NO-GO** — In addition to stop-loss logging and the data-preparation source pin, require:
  1. Fix `strip_length()` to NFD-decompose → strip `LENGTH_MARKS` → NFC-recompose, and rewrite `tests/test_argcheck.py` to test against the real `upbn.phonetics_v2.segment_utterance` + `v2.base_segment_key`.
  2. Canonicalize exact-length matching to `(strip_length(k), length_marks(k))` so `tː͡s`/`t͡sː`, `zːˤ`/`zˤː`, `tːʰ`/`tʰː`, `aː\u0303`/`ãː` match consistently.
  3. Explicitly handle or enforce a corpus-level invariant for doubled-segment gemination (`tt`, `zˤzˤ`, cross-word `t t`).
  4. Validate that exclusion items parse as real IPA segments (no punctuation, unknown symbols, dangling ties, lone combining/prefix marks, or stress marks).
  5. Serialize short-only exclusions as `X!` (not bare `X`) in `config["excluded_segments"]`, fail closed on non-dict `"by_role"` in `manifest_problem`, fix stale `excluded: set` type hint, and add tests for `parse_pairs` and `manifest_problem` edge cases.
  6. Run torch unit tests (`test_objective3.py`) + 6-step GPU smoke on a worker covering rev-7 exclusion, `non_finite`, resume manifest checks, and verify `upbn/argcheck.py` is in the pinned `SOURCES.sha256`.
- **E (merge to runtime repo main): GO WITH CHANGES** — Collapse the double `manifest.json` read in `batch.py:219-220`, add the two small missing tests (`manifest_g2p_tables` on absent manifest, `{"keep_stress": 1}`), and confirm via repo-wide grep that no other caller of `check_manifest` / `manifest_languages` exists outside `batch.py`, `inproc_build.py`, and `server.py`.

---

### 6. Summary Table

| Part | Item | Status | Severity | Concrete input | Minimal fix |
|---|---|---|---|---|---|
| A | `twin_decoded_twin > twin_read` unchecked | CLOSED | High | `twin_read=24, twin_decoded_twin=25` | Done (`verdicts.py:117`) |
| A | `absent_arm` not coverage-gated | CLOSED | High | `B` with `target_scored=1/150` | Done (`verdicts.py:142-146`) |
| A | Vacuous gate thresholds accepted | CLOSED | Medium | `coverage_min=0`, `twin_false_alarm_max=1` | Done (`verdicts.py:66-70`) |
| A | `legacy_count_only` schema & partial-gate bypass | PARTLY | Medium | Plan with `coverage_min=0.9` only + `legacy_count_only=True` | Check `if legacy_count_only and any(g in cap for g in GATES): raise ValueError(...)` at `verdicts.py:64` |
| A | `TWIN_DAMAGED` vs `ABSENT`/`PRESENT_WITHOUT_ITS_ROWS` | CLOSED | Low | Docstring line 20 vs line 22/188 | Remove `or PRESENT_WITHOUT_ITS_ROWS` from `verdicts.py:20` |
| A | Remaining gate-range test gaps | Test gap | Low | `twin_preserved_min=1.5`, `twin_false_alarm_max=-0.1` | Add both cases in `tests/test_nc1_verdicts.py` |
| B | `UPBSUM-END` sentinel passes `upb_fetch_missing` | CLOSED | High | `$man` = `"UPBSUM-END\n"` | Done (`fetch.sh:28-33,54-56`) |
| B | Symlinked `$dst` bypasses `upb_fetch_tree_problem` | PARTLY (new) | High | `$X/A/g -> real_dir` containing `results.json` + symlink `extra` | Add `[[ -L "$1" ]]` refusal at start of `upb_fetch_tree_problem` (`fetch.sh:34-39`) |
| B | `$man.pending.$$` subshell race | CLOSED | Medium | Concurrent `upb_fetch A g` in subshells | Done (`fetch.sh:74-77`); add `|| true` on cleanup `rm -f` and unlink pending on `fetch.sh:104,109` error |
| B | Missing tests for `-x` and `here`-no-manifest `esc`/`sums_r` | PARTLY | Medium | Delete `a.wav`, add identical `a.wav.bak`; local/peer `a\b.wav` in `here`-no-manifest | Add prefix-filename test and `here`-no-manifest backslash test in `tests/test_nc1_fetch.py` |
| C | `full` not `local` in `upb_guard_args` | CLOSED | Low | Any `upb_guard_args` call | Done (`guards.sh:106`) |
| C | Trailing `--resume` / `--recipe --resume` sets `RESUME=1` | PARTLY | Low | `run_train.sh RUN P --steps 6 --resume` on finished `$RUN` | Parse `--resume` in option loop (`run_train.sh:18-22`), requiring non-empty next arg |
| C | Untested full `--resume` (and worker `kab_default.json`) | PARTLY | Low | `launcher(tmp, "--steps", "6", "--resume", "c.pt")` on finished `$RUN` | Add positive `--resume` test in `tests/test_standalone_guards.py`; verify worker hashes |
| D | `atomic_extension_problems` strips `"ː"` | CLOSED | Critical | `vocab={"zˤː"}`, `excl=(set(), {"zˤː"})` | Done (`acquire3.py:299,540`); fix stale `excluded: set` hint at line 284 |
| D | NFC precomposition breaks `\u0306` (`ă`..`ŭ`) in `strip_length` | OPEN (new) | Critical | `--exclude-donor-segments "a\u0306"` or `"a*"` on row with `ă` (real `v2`) | NFD→strip `LENGTH_MARKS`→NFC in `argcheck.strip_length()`; test with real `phonetics_v2` |
| D | Exact-length misses reordered length marks (`tː͡s`, `zːˤ`, `aː\u0303`) | OPEN (new) | High | `--exclude-donor-segments "t͡sː"` on row `"tː͡s"`, or `"zˤː"` on `"zːˤ"` | Match exact entries by canonical `(strip_length(k), sorted_length_marks(k))` |
| D | Doubled-segment gemination (`tt`, `zˤzˤ`, `t t`) unhandled | PARTLY | High | `--exclude-donor-segments "tː"` or `"t!"` on row with `tt` / `t t` | Enforce `Cː` canonicalization in manifests or match on `SegmentToken` sequences |
| D | Non-phonetic/unknown/stressed items accepted | OPEN (new) | Medium | `--exclude-donor-segments ".*,Q*,ᵑ*,t͡*,ˈa*"` | Validate item via `v2._parse_segment` (≥1 base, 0 unknown, no punct/stress/dangling tie) |
| D | Old-format `manifest_problem` role swap & shared paths | CLOSED | High | Rev-6 ckpt with swapped roles / shared paths | Done (`argcheck.py:63-79`); refuse non-dict `"by_role"` when key is present |
| D | `parse_pairs` whitespace-only pairs | CLOSED (untested) | Medium | `--twin-pairs " :  "` | Done (`acquire3.py:347`); add unit tests for `parse_pairs` |
| D | `upbn/argcheck.py` in `config["sources"]` | CLOSED | Medium | Rev-7 run `config.json` | Done (`acquire3.py:657`); include in pinned `SOURCES.sha256` |
| D | `config["excluded_segments"]` writes bare `"a"` for `"a!"` | OPEN (new) | Low | `--exclude-donor-segments "a!"` | Record `k + "!"` for lengthless exact entries at `acquire3.py:482` |
| E | Broken symlink `manifest.json` treated as absent | CLOSED | High | `manifest.json -> /nonexistent` | Done (`server.py:106`, `batch.py:82`) |
| E | `--keep-stress` short-circuits `manifest_keep_stress` | CLOSED | Medium | `--keep-stress` with broken `manifest.json` | Done (`server.py:186-187`, `inproc_build.py:64-65`) |
| E | `batch.py` caller / legacy vs declared empty list | CLOSED | High | Legacy folder vs `{"languages": []}` | Done (`batch.py:77-96,219-220`, `server.py:74-81`); avoid double-reading `manifest.json` |
| E | `words_of` maps `""`/`0`/`False` to `"v1"` | CLOSED | Low | `words_of("a/b", "sw", "")` | Done (`ipa_words.py:232`) |
| E | Remaining test gaps (`manifest_g2p_tables` absent, `keep_stress: 1`) | PARTLY | Low | Absent manifest + `{"keep_stress": 1}` | Add both cases in `hybrid/tests/test_g2p_versions.py` |

---

### 7. What Was NOT Verified

- No pytest suite was executed on the repository or on a worker (read-only review; only tiny stdlib/shell probes for `rm -f ""`, `find` on a symlinked directory, and `unicodedata` NFC composition were run in the sandbox).
- `upbn/argcheck.py` and the D branch changes to `upbn/acquire3.py` were inspected from the review bundle (the live working tree here is on rev-6 `acquire3.py`), and no torch / GPU smoke tests were run on a worker.
- `standalone/receipts/kab_default.json` hashes were not checked against the live files on the DGX workers.
- For Part E (separate runtime repository), only the bundled diffs and excerpt of `server.py` were inspected; no repo-wide grep for other callers of `check_manifest` or `manifest_languages` outside `batch.py`, `inproc_build.py`, and `server.py` was performed.
