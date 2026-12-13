Confirmed: saw `===== END OF BUNDLE (confirm you saw this marker) =====`.

**Verdict: GO WITH FIXES** (cannot be pinned until all BLOCKERs below are fixed, the missing `parse_pairs` / `eos_parts` / mutation tests and data-prep code pin are added, and the torch suite + 6-step worker smoke pass).

---

### BLOCKER

1. **Precomposed ASCII-`g` + diacritic leaks past `g*` / `ɡ*`, and `token_excluded` misses `"g"`** — `upbn/phonetics_v2.py:194-198`, `upbn/argcheck.py:18-27, 99-102`
   - `normalize_ipa` runs `NFC` *before* `.replace("g", "ɡ")`. For any precomposable `g` + combining mark (`"g\u0306"` → `"ğ"` U+011F, `"g\u0302"` → `"ĝ"`, `"g\u0301"` → `"ǵ"`, `"g\u030c"` → `"ǧ"`, `"g\u0304"` → `"ḡ"`), `NFC` absorbs ASCII `g`, so `.replace("g", "ɡ")` does nothing. `segment_utterance` then emits `"ğ"`, `_parse_segment` decomposes it back to `bases=["g"]` (since `BASES` has both `"g"` and `"ɡ"` with identical features), while `exclusion_sets("g*", CFG)` / `exclusion_sets("ɡ*", CFG)` records `bases=("ɡ",)`.
   - Concrete inputs (default `SegmenterConfig()`):
     - `row_exclusion(seg("ağa"), sets("g*"))` and `row_exclusion(seg("ag\u0306a"), sets("ɡ*"))` both return `None` (survives holdout despite identical encoder features to `"ɡ\u0306"`).
     - `row_exclusion(seg("aĝa"), sets("ɡ\u0302*"))` returns `None`, and `row_exclusion(seg("aɡ\u0302a"), sets("g\u0302*"))` returns `None`.
     - `token_excluded("g", sets("g*"))` and `token_excluded("ğ", sets("g*"))` both return `False` (a parent atomic vocab row for `"g"` or `"ğ"` escapes `atomic_extension_problems`).

2. **Doubled-segment exclusion leaks across `stress="separate"` and IPA syllable break `"."`** — `upbn/argcheck.py:105-119`, `upbn/phonetics_v2.py:24, 207-229`
   - `row_exclusion` overwrites `prev` on every token, including standalone stress tokens and punctuation.
   - Concrete inputs:
     - `SegmenterConfig(stress="separate")`, spec `"tː"`, row `"atˈta"` (or `"at ˈta"`): `segment_utterance` emits `["a", "t", "ˈ", "t", "a"]`; `"ˈ"` overwrites `prev`, so `row_exclusion` returns `None` (survives).
     - Default `SegmenterConfig(keep_punctuation=True)`, spec `"tː"`, row `"at.ta"` (standard IPA syllable break `.`, which is in `v2.PUNCTUATION`): emits `["a", "t", ".", "t", "a"]`; `"."` overwrites `prev`, so `row_exclusion` returns `None` (survives).

3. **`sequential_modifiers` causes silent false row removals and parse failures** — `upbn/argcheck.py:54-119`, `upbn/phonetics_v2.py:215-220`
   - `argcheck` assumes modifiers attach to their base. When `seg_cfg.sequential_modifiers` is non-empty, `segment_utterance` splits them into separate tokens.
   - Concrete inputs:
     - `SegmenterConfig(sequential_modifiers=("ː",))`: spec `"t!"` on row `"atːa"` (`["a", "t", "ː", "a"]`) returns `"segment"` (**falsely removes the long segment**); spec `"tː"` raises `ValueError` (`reads 2 segments ['t', 'ː']`).
     - `SegmenterConfig(sequential_modifiers=("ˤ",))`: spec `"z*"` on row `"azˤa"` (`["a", "z", "ˤ", "a"]`) returns `"segment"` (**falsely removes pharyngealized `zˤ`**); spec `"zˤ*"` is refused.
   - Fix: either explicitly refuse non-empty `sequential_modifiers` in `exclusion_sets` or handle sequential modifier tokens.

4. **Required pinning items from the earlier gate are still missing / unverified** — `upbn/acquire3.py:349-356, 668-669`, `tests/test_argcheck.py`
   - **No tests for `parse_pairs`** (and `parse_pairs` is still in `acquire3.py` behind `import torch` instead of `argcheck.py`).
   - **No pin of the data-preparation code**: `upbn/acquire3.py:668-669` adds `argcheck.py` to `sources` (done), but still records no hash/pin for data-prep / manifest-generation code.
   - **Torch tests and 6-step worker smoke**: NOT VERIFIED (commit `5aa780c` not run). Also NOT VERIFIED from bundle: `_eos_loss` exact formula/dtype, training-loop consumption/logging of `eos_pos` (which can be `None`!) in `acquire3.py`, `locked_options` containing `exclude_donor_segments`, and whether `O.RECIPE_REVISION` was bumped.

---

### SHOULD FIX

5. **Four `_item_problem` input-validation holes** — `upbn/argcheck.py:30-45, 76-80`
   - **`keep_punctuation=False` strips punctuation before `_item_problem` sees it**: with `SegmenterConfig(keep_punctuation=False)`, `"t!!"`, `"t!*"`, `"a:*"`, `"a:ː"` (ASCII colon), `"(t)ː"` all drop their punctuation in `segment_utterance`, produce 1 token, and are accepted (with the garbage recorded verbatim in `as_written`). Check `body` directly for `v2.PUNCTUATION` (as already done for `v2.STRESS`).
   - **Interior whitespace accepted**: under default `CFG`, `"t *"` and `"t !"` have `body = "t "`, which `segment_utterance` splits to `["t"]` → accepted, and `"t *"` is recorded in `as_written`. Reject any `any(ch.isspace() for ch in body)`.
   - **Trailing dangling tie on a 2-base segment accepted**: under default `CFG`, `"t͡s͡*"` gives `tokens = ["t͡s͡"]`, `len(p.bases) == 2`, so `len(p.bases) < 2` is False → accepted and collapsed into `t͡s`.
   - **Blanket exemption of unknown combining marks + unsorted `p.unknown`**: line 43 (`unicodedata.combining(ch) == 0`) accepts arbitrary unknown/non-IPA combining marks (e.g. `"t\u0307*"`, `"a\u0336*"`, `"t\u0650*"`) even though the encoder flags them `unknown_symbol` (this appears to be an overly broad workaround for `ç` under `version=1`). Further, `canonical` keeps `tuple(p.unknown)` unsorted and undeduplicated, so two unknown combining marks of the same combining class (`ccc=220`, e.g. `"t\u0318\u0323*"` vs `"t\u0323\u0318"`) fail to match each other.

6. **`eos_parts` `0 * inf = NaN` hazard on masked-out / opposite-class frames** — `upbn/objective3.py:116-117`
   - `eos_parts` is telemetry-only (`@torch.no_grad()`, `.detach().float()`, `~mask` allocates a fresh tensor without mutating `mask`, touches no RNG, does not alter `loss`, returns JSON-safe `float | int | None`).
   - However, `(F.softplus(-lg) * pos).sum()` and `(F.softplus(lg) * neg).sum()` evaluate `F.softplus` across all `(B, T)` frames before multiplying by the boolean mask. If a padded (`~shifted`) or opposite-class frame ever holds `±inf` or `NaN`, `inf * 0` yields `NaN` and corrupts both class means.
   - Concrete input: `mask = [[True, False, False]]`, `logits = [[0.0, 0.0, float("inf")]]` → `eos_neg` becomes `NaN` even though frame 2 is masked out (`shifted[0, 2] == False`).
   - Fix: index directly (`float(F.softplus(-lg[pos]).mean()) if n_pos else None`, `float(F.softplus(lg[neg]).mean()) if n_neg else None`).

7. **False revision-6 equivalence claim and surviving test mutations** — `tests/test_argcheck.py:66-102`, `tests/test_objective3.py:145-149, 660-676`
   - **False claim (`tests/test_argcheck.py:92-102`)**: the docstring claims `X*` removes *exactly* the rows revision 6 removed. In fact, `rev7`'s `X*` excludes rows that `rev6` (which only did `.replace("ː", "")` on NFC strings) kept:
     - half-long / extra-short: `"ħ*"` on `"aħˑa"` or `"aħ\u0306a"`, `"a*"` on `"mă"`;
     - alias modifier spellings: `"zˤ*"` (an actual rev6 holdout) on `"azˁa"` (U+02C1); `"bʱ*"` on `"ab\u0324a"`; `"lˠ*"` on `"al\u0334a"`; `"a\u0308*"` on `"aa\u033da"`;
     - modifier order / duplicates: `"tʷˤ*"` on `"atˤʷa"`, `"zˤ*"` on `"azˤˤa"`;
     - tie variants / placement: `"t͡s*"` on `"at͜sa"`, `"t͡sʰ*"` on `"atʰ͡sa"`.
     State this explicitly instead of asserting general equality.
   - **Surviving mutations**:
     - Deleting `tuple(p.tones)` from `canonical` (`argcheck.py:26`): passes all tests (zero tests use Chao tone letters `˥˦˧˨˩`).
     - Deleting `and q == ()` or relaxing `prev == (core, ())` to `prev[0] == core` in `row_exclusion` (`argcheck.py:116`): passes all tests (no test checks `"atˑta"` or `"attˑa"` under `"tː"`).
     - Hardcoding `feature_version=1` in `atomic_extension_problems` (`acquire3.py:304`): passes `test_objective3.py:660-676` (no `feature_version=2` test case with `ᵑǀ`, `ᶢǀ`, `ᵻ`, `ç`).
     - `tests/test_objective3.py:147` asserts `n_neg > n_pos >= 0`, so a fixture batch with equal lengths (`n_pos == 0`) would pass without ever testing `eos_pos`; and near-zero logits make a swapped-sign bug (`softplus(lg)` vs `softplus(-lg)`) pass the recombination check. Add a direct `eos_parts` unit test with asymmetric logits (e.g. `logits = +5.0`), `n_pos == 0`, mask-immutability, padded-`inf`, and a multi-batch `eval_terms` test (including a chunk with `eos_pos is None`).

8. **Redundant per-row re-parsing in `idle` check and unverified `--resume` exclusion check** — `upbn/acquire3.py:459-467, 493`
   - Line 493 calls `AC.exclusion_sets(it, seg_cfg)` inside `any(... for t in toks)`, re-parsing every item once per donor row. Hoist `s = AC.exclusion_sets(it, seg_cfg)` out of `any(...)`.
   - `--resume` does not verify `ck["config"].get("excluded_segments") == excl` (it relies solely on `options_diff` / `locked_options`, which is outside the bundle — NOT VERIFIED). Also note that a rev6 holdout checkpoint (which stored bare `"ħ,ʕ"` in `options`) cannot be resumed under rev7 (bare `"ħ,ʕ"` fails `exclusion_sets`; `"ħ*,ʕ*"` fails `options_diff`), even though `manifest_problem` explicitly maintains rev6 compatibility — refusing rev6 holdout resumes is safer given the semantic change in #7, but should fail with a clear reason if encountered.

---

### NOTE

9. **Feature-flag collisions vs distinct precomposed bases in `canonical`** — `upbn/argcheck.py:25-26`, `upbn/phonetics_v2.py:26-73, 129-145, 248-255`
   - Distinct IPA diacritics mapped to the same `v2` flag collapse into one core: `a\u0308` (centralized) == `a\u033d` (mid-centralized); `bʱ` == `b\u0324` (`breathy`); `lˠ` == `l\u0334` (`velarized`); under `v2`, `ᵑǀ` == `ǀ\u0303` and `ᶢǀ` == `ǀ\u032c`. Conversely, pre-baked bases (`ɫ` vs `lˠ`, `ɚ` vs `ə˞`, `ɝ` vs `ɜ˞`) stay distinct in `canonical` despite identical feature vectors.
   - Under `version=2`, `ç\u0334` decomposes in NFD to `c\u0334\u0327` (ccc 1 before 202), bypassing `phonetics_v2.py:254`'s `.replace("c\u0327", "ç")` (inherited consistently by `argcheck`).

10. **Doubled-segment edge semantics & telemetry count** — `upbn/argcheck.py:112-119`, `upbn/acquire3.py:497`
    - `"attta"` (three short `t`s) is excluded as `"doubled"` under `"tː"`, whereas overlong `"atːːa"` is kept.
    - `"att͡sa"` (geminate-affricate spelling `tt͡s`) is not matched as doubled `"t͡sː"`.
    - `"attatːa"` returns `"doubled"` before seeing `"tː"`, slightly over-counting `donor_rows_removed_as_doubled_long` (row is still removed).

11. **`eval_terms` aggregation vs recombination identity** — `upbn/acquire3.py:277-287`
    - `eval_terms` row-weights `eos` (`* len(chunk)`) while frame-weighting `eos_pos` / `eos_neg` (`* eos_c_frames`), so the exact recombination identity holds per batch (assuming `_eos_loss` matches) but not across variable-length eval batches. Frame-weighting `eos_c` is sensible when batches can have `n_pos == 0`, just document it so no check asserts exact recombination on `eval_terms` output.

12. **`manifest_problem` remaining minor holes** — `upbn/argcheck.py:126-144`, `upbn/acquire3.py:686`
    - `acquire3.py:686` mixes `"by_role": dict` into `"manifests_sha256"` alongside `{path: str}`, changing the dict value type from `str` to `str | dict` for any downstream consumer.
    - The rev6 fallback assumes JSON/dict insertion order matches `MANIFEST_ROLES` (breaks if a config was ever re-serialized with `sort_keys=True`).
    - Line 140 reports `"two of them shared a path"` even when `len(old) > 4` or a hash is non-string; extra unexpected keys in `by_role` are silently ignored.

---

### Fix List Required Before Pinning (for GO WITH FIXES)
1. Fix ASCII-`g` precomposed diacritic leak (`normalize_ipa` + `canonical` / `token_excluded`).
2. Skip standalone stress tokens (and IPA syllable break `"."` or define explicit boundary policy) in `row_exclusion` doubled detection.
3. Refuse or properly handle non-empty `seg_cfg.sequential_modifiers` in `exclusion_sets`.
4. Close `_item_problem` holes (`keep_punctuation=False` punctuation check on `body`, interior whitespace, trailing tie on 2-base segments, narrow unknown-combining-mark handling).
5. Replace `F.softplus(±lg) * mask` with masked indexing `F.softplus(-lg[pos]).mean()` / `F.softplus(lg[neg]).mean()` in `eos_parts`; verify training-loop consumers handle `eos_pos is None`.
6. Hoist `AC.exclusion_sets(it, seg_cfg)` in `acquire3.py:493`; verify `exclude_donor_segments` is locked on resume (or check `excluded_segments`).
7. Fix the false rev6 equivalence claim and add tests for: `parse_pairs`, `eos_parts` (asymmetric logits, `n_pos == 0`, padded `inf`, mask immutability), `eval_terms`, tone letters, `"atˑta"`/`"attˑa"`, `stress="separate"`, `keep_punctuation=False`, `feature_version=2` (`atomic_extension_problems` + prefix modifiers), and precomposed `ğ`.
8. Add the data-preparation code pin to `config["sources"]` (or equivalent provenance field) and run the torch test suite + 6-step worker smoke.
