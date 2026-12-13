Saw `===== END OF BUNDLE (confirm you saw this marker) =====`. Verification ran in memory (read-only) against the bundled `upbn/phonetics_v2.py`, `upbn/argcheck.py`, and `tests/test_argcheck.py` (54/54 bundled tests pass as written).

---

### Findings (most severe first)

#### 1. HIGH (NEW DEFECT — holdout leakage & false removal): `units` / `_dangling_tie` over-joins across word boundaries, corrupts adjacent segments, and breaks on fillers after a dangling tie
- **Where:** `upbn/argcheck.py:53-76`, `upbn/acquire3.py:487`
- **Why:** `acquire3.py:487` strips `SegmentToken.word_initial`/`word_final` before calling `row_exclusion`, `_dangling_tie` only checks `ties >= len(bases)`, and `units` glues any non-empty `pending` onto the next token (including fillers).
- **Concrete inputs (all verified against bundled `phonetics_v2.py`):**
  1. **Cross-word join (leaks excluded segment AND creates phantom affricate):** `row = "at͡ sa"` (`seg = ['a', 't͡', 's', 'a']`). `units` merges word-final `'t͡'` with word-2 `'s'` into `('t', 's')`:
     - `row_exclusion(seg("at͡ sa"), exclusion_sets("s*", CFG))` -> **`None` (LEAK: `'s'` vanishes)**; same for `"t*"` -> `None`.
     - `row_exclusion(seg("at͡ sa"), exclusion_sets("t͡s*", CFG))` -> **`"segment"` (false removal)**.
  2. **Swallows an adjacent real/excluded segment (leakage):**
     - Double tie: `row = "t͡͡sa"` (`seg = ['t͡͡s', 'a']`). `_dangling_tie("t͡͡s")` is `True` (`2 >= 2`), so `units` merges `'t͡͡s'` + `'a'` into `('t', 's', 'a')` -> **`out("a*", "t͡͡sa") is None`** and **`out("t͡s*", "t͡͡sa") is None`**.
     - Leading lone tie: `row = "͡sa"` (`seg = ['͡', 's', 'a']`). `pending` accumulates `'͡'` -> `'͡s'` -> `'͡sa'` -> **`out("s*", "͡sa") is None`** and **`out("a*", "͡sa") is None`**.
     - Dangling tie before a valid affricate: `row = "at͡ː t͡sa"` (`seg = ['a', 't͡ː', 't͡s', 'a']`) -> merges into `('t', 't', 's')` -> **`out("t͡s*", "at͡ː t͡sa") is None`**.
     - Two dangling pieces in a row: `row = "at͡ː k͡ː sa"` (`seg = ['a', 't͡ː', 'k͡ː', 's', 'a']`) -> merges into `('t', 'k', 's')` -> **`out("k͡s*", ...) is None`** and **`out("s*", ...) is None`**.
     - Tie + unknown before base: `row = "t͡7a"` (`seg = ['t͡7', 'a']`) or `"t͡ː7a"` (`seg = ['t͡ː', '7', 'a']`) -> swallows `'a'` -> **`out("a*", ...) is None`**.
     - Tie directly before punctuation: `row = "at͡.sa"` (`seg = ['a', 't͡.', 's', 'a']`). `_dangling_tie("t͡.")` is `True`, so `units` merges `'t͡.'` + `'s'` into `bases=('t', 's'), flags=('_punct', '_tied')` -> **`out("t͡s*", "at͡.sa") is None`** and **`out("s*", "at͡.sa") is None`**.
  3. **Filler after a dangling piece is glued onto `pending` (breaks `stress="separate"` and injects `_punct`):**
     - `row = "at͡ːˈsa"` under `SEP` (`seg = ['a', 't͡ː', 'ˈ', 's', 'a']`): on `'ˈ'`, `_is_filler(seg) and not pending` (`argcheck.py:66`) is `False`, so `text = "t͡ːˈ"` is flushed and `'s'` stays separate -> **`out("t͡s*", "at͡ːˈsa", SEP) is None`** (while `out("s*", "at͡ːˈsa", SEP) == "segment"`). Same for `"at͡ˈsa"` under `SEP` vs `CFG` (`CFG` returns `"segment"` for `"t͡s*"`, `SEP` returns `None`).
     - `row = "at͡ː.sa"` (`seg = ['a', 't͡ː', '.', 's', 'a']`): glues `'.'` onto `'t͡ː'` producing `flags = ('_punct', '_tied')` and leaves `'s'` separate (`out("t͡s*", "at͡ː.sa") is None`, `out("s*", "at͡ː.sa") == "segment"`).
  4. **Trailing dangling tie keeps `_tied` in `canonical`:** `row = "at͡"` -> `units` flushes `canonical("t͡") = ((('t',), ('_tied',), (), ()), ())` -> `out("t*", "at͡") is None`, even though `phonetics_v2.segment_feature_vector("t͡", version=2) == segment_feature_vector("t", version=2)`.
- **Consequence for N7/M5:** This directly falsifies the new superset claim (`argcheck.py:111-113`, `tests/test_argcheck.py:158-169`) that `X*` removes *never fewer* rows than revision 6: for `items=["s"], row="at͡ sa"` (or `"͡sa"`, `"at͡.sa"`), `items=["a"], row="t͡͡sa"`, and `items=["t͡s"], row="at͡ː t͡sa"`, `rev6` returns `True` and revision 7 returns `False`.

#### 2. MEDIUM (resume check gap): `acquire3.py:481` skips the exclusion comparison when `"excluded_segments"` is absent from `ck["config"]`
- **Where:** `upbn/acquire3.py:440-441,481-484`
- **Check on `ck`:** At line 481, `ck` IS the resumed checkpoint (`src = a.resume or a.parent` at line 440, loaded at line 441, never reassigned).
- **Wrong resume accepted:** `if a.resume and "excluded_segments" in ck["config"] and ...` silently **accepts** resuming a checkpoint whose `ck["config"]` lacks `"excluded_segments"` (e.g., an older checkpoint or one omitting empty exclusions) even when the resume command passes `--exclude-donor-segments "q*"`. Also, if `ck["config"]["excluded_segments"]` is `None` or non-iterable (damaged checkpoint), `sorted(...)` raises `TypeError` instead of `SystemExit` (unlike `manifest_problem`).
- **Legitimate resume refused (precomposed ASCII `g` & equivalent spellings):**
  - `argcheck.py:154` writes `unicodedata.normalize("NFC", v2.normalize_ipa(item, seg_cfg))`. Because `v2.normalize_ipa` runs NFC **before** `.replace("g", "ɡ")`, `exclusion_sets("g\u0306", CFG)["as_written"] == ["ğ"]` (U+011F) while `exclusion_sets("ɡ\u0306", CFG)["as_written"] == ["ɡ\u0306"]` (same for `g\u0301*` -> `["ǵ*"]` vs `ɡ\u0301*` -> `["ɡ\u0301*"]`). Resuming a `"g\u0306"` run with `"ɡ\u0306"` is refused at `acquire3.py:481`, even though `"g*"` vs `"ɡ*"` is accepted.
  - Likewise, semantically identical re-spellings (`zˤ*` vs `zˁ*`, `tʷˤ*` vs `tˤʷ*`, `tː͡s` vs `t͡sː`, `a\u0301*` vs `a˥*`) are refused because line 481 compares raw `as_written` strings rather than canonical sets (though refusing rev-6 bare items like `["q"]` vs `["q*"]` works as intended).

#### 3. MEDIUM (false doubled across sentence/clause boundaries): `_is_filler` drops all `PUNCTUATION` before the doubled-long check
- **Where:** `upbn/argcheck.py:47-50,66,173-175`
- **Concrete inputs:** Under `"tː"`, `"at. ta"` (sentence-final period + space), `"at? ta"`, `"at! ta"`, `"at; ta"`, `"at… ta"`, `"at—ta"`, `"a(t) (t)a"` all return `"doubled"`. Because token texts drop whitespace, `"at.ta"` (IPA syllable break) and `"at. ta"` (sentence break) are indistinguishable (`['a', 't', '.', 't', 'a']`).
- **Impact:** Conservative for holdout leakage (false-positive removal, never leaks a geminate), but over-drops multi-sentence donor rows, inflates `donor_rows_removed_as_doubled_long`, and can mask an otherwise idle `"tː"` item in `acquire3.py:490-492` if a manifest has no real `tː`/`tt` but has `"at? ta"`.
- **Minor `_is_filler` gap (`argcheck.py:49`):** Does not check `not p.tones`, so `".˥"` (punctuation + attached tone letter) returns `_is_filler(".˥") == True` (`out("tː", "at.˥ta") == "doubled"`).

#### 4. LOW–MEDIUM (`_tones` edge cases): mixed tone mark + tone letter drops the mark; two combining tone marks ignore order
- **Where:** `upbn/argcheck.py:20-28,43`
- **Concrete inputs:**
  - Mixed notation: `canonical("a\u0301˩") == canonical("a˩")` because `list(p.tones)` is truthy and `canonical` strips `set(TONE_MARKS)` from `flags`. Worse, `exclusion_sets("a\u0301˩*", CFG)` is **accepted** and silently excludes all `a˩` (not `a\u0301`).
  - Multiple combining tone marks: `canonical("a\u0300\u0301")` (grave + acute = rising) and `canonical("a\u0301\u0300")` both map to `(5, 1)` (falling!) because `p.flags` is an unordered set sorted alphabetically (`"tone_high" < "tone_low"`). `exclusion_sets("a\u0300\u0301*", CFG)` excludes falling `a˥˩` (`"ma˥˩"` -> `"segment"`) and keeps rising `a˩˥` (`"ma˩˥"` -> `None`).

#### 5. LOW (minor edge cases)
- `upbn/argcheck.py:126-131`: `exclusion_sets(",", CFG)` (or `" , "`) silently returns empty `{"any": set(), "exact": set(), "as_written": []}` (unlike `parse_pairs` which rejects `","`), whereas `exclusion_sets(",", unsupported_cfg)` raises `ValueError` because `spec.strip()` is truthy.
- `upbn/phonetics_v2.py:255` (pinned, pre-existing, not introduced by `eb75f17`): `ç\u0334` (velarized `ç`) decomposes in NFD to `c\u0334\u0327` (CCC 1 < 202), so `chars.replace("c\u0327", "ç")` misses it and `exclusion_sets("ç\u0334*", CFG)` is refused with `unknown symbol ['\u0327']`.

---

### Verification of Other Diffs & Claims

- **Closed cleanly in `argcheck.py`:**
  - **N1/M7 (matching & `token_excluded`)**: `canonical` (`argcheck.py:42`) maps `g -> ɡ` after NFD; `canonical("ğ") == canonical("ɡ\u0306")` and `token_excluded("g", sets("g*"))` is `True`. (Only `as_written` at line 154 still leaves precomposed `ğ`/`ǵ` un-canonicalized.)
  - **N3/M8**: `exclusion_sets` (`argcheck.py:128`) refuses `feature_version != 2`, `sequential_modifiers`, `not keep_punctuation`, `not canonicalize_ascii_g`.
  - **N5/M1**: `_item_problem` (`argcheck.py:79-98`) rejects whitespace, stress, punctuation, multi-token items, baseless tokens, unknown combining marks, and bad tie counts.
  - **M9**: `VERSION = 2` constant (`argcheck.py:17`), `feature_version` default arg removed from `argcheck.py` and `acquire3.py:290,304,551`.
  - **N4/M6**: `parse_pairs` (`argcheck.py:183-195`, wrapped at `acquire3.py:345-350`) is tested and clean; `acquire3.py:427,670` hashes `Path(legacy.__file__)`, pinning whichever `train_cpe_distill.py` Python actually imported across both `sys.path` entries.
- **`upbn/objective3.py:117-120` (`eos_parts`) and `tests/test_objective3.py:686-704` (N6, N11/M10):**
  - **Closed.** Indexing `lg[pos]` and `lg[neg]` eliminates `inf`/`-inf`/`nan` leakage from frames outside both classes. The test verifies asymmetric logits (catches sign swap), `inf` outside classes, no-stop-frame batch (`eos_pos is None`), and unchanged inputs/RNG. (Minor: doesn't test `eos_neg is None` on an all-False mask or `nan` outside classes, though indexing makes both safe.) Docstring at `objective3.py:108-109` accurately documents per-batch vs dev-total weighting.
- **`upbn/acquire3.py:489-493` (N8 idle check):**
  - **Closed.** `AC.exclusion_sets(it, seg_cfg)` is hoisted out of the per-row loop. (Minor: `units(t)` is still recomputed per item per row, negligible for typical small `excl`.)

---

### Audit of `tests/test_argcheck.py`

- **Assertions not true in general:**
  1. `tests/test_argcheck.py:158-169` (`test_the_star_form_removes_every_row_revision_6_removed_and_the_rows_it_let_through`): claims `X*` removes *never fewer* rows than revision 6; falsified by `"at͡ sa"`, `"͡sa"`, `"t͡͡sa"`, `"at͡ː t͡sa"`, `"at͡.sa"` (Finding 1).
  2. `tests/test_argcheck.py:143`: comment `# ASCII g is the segmenter's ɡ` on `as_written` holds for bare `"g*"` -> `"ɡ*"`, NOT for precomposed `"g\u0306"` (`"ğ"`) or `"g\u0301*"` (`"ǵ*"`) (Finding 2).
  3. `tests/test_argcheck.py:105`: asserts `out("tː", "at,ta") == "doubled"` — comma/sentence-boundary punctuation as "doubled" is a conservative over-exclusion (Finding 3).
- **Notable surviving mutations (verified by running the suite against each mutation):**
  1. `argcheck.py:44`: dropping `p.unknown` from `canonical` -> **SURVIVED** (no test checks that a row token with an unknown mark like `"at\u0307a"` is NOT excluded by `"t*"`).
  2. `argcheck.py:22`: swapping `tone_falling` and `tone_rising` in `TONE_MARKS` -> **SURVIVED** (only `tone_high` `a\u0301` is tested against a tone letter).
  3. `argcheck.py:66,69,74`: dropping `if pending: out.append(canonical(pending))`, dropping `and not _is_filler(seg)`, or dropping `and not pending` in `units` -> **ALL 3 SURVIVED** (only `"at͡ːsa"` and `"at͡ʰsa"` are tested — never a trailing dangling tie, a filler after a dangling tie, or a word boundary).
  4. `argcheck.py:49`: dropping `not p.unknown` or `not (p.flags - _STRESS_FLAGS - {"_punct"})` in `_is_filler` -> **SURVIVED**.
  5. `argcheck.py:85`: removing `if any(ch in v2.PUNCTUATION for ch in nfd)` in `_item_problem` -> **SURVIVED** (because every tested punctuation item is also rejected by `len(tokens) != 1` or `not p.bases` when `keep_punctuation=True`).
  6. `argcheck.py:40`: removing `sorted(...)` on `q` -> **SURVIVED** (no test compares `"tːˑ"` vs `"tˑː"`).
  7. `argcheck.py:130,155`: removing `if not item: continue` (no trailing comma tested for `exclusion_sets`), removing `set(...)` dedup in `as_written` (no duplicate item tested like `"t*,t*"`).
  8. `argcheck.py:204`: removing `or not stored` in `manifest_problem` -> **SURVIVED** (`{}` still fails `len(old) != 4`).

---

### Verdict: **GO WITH FIXES** (then run the owed worker smoke)

Exact required fixes before pinning:
1. **Fix dangling-tie joining (`upbn/argcheck.py:53-76`, `upbn/acquire3.py:487`):**
   - Preserve word boundaries (pass `SegmentToken`s or split per word) so a dangling tie **never** joins across whitespace (`"at͡ sa"`).
   - Restrict the join trigger to the actual `segment_word` split shape (a piece with a base and a trailing tie followed only by attaching marks, not `t͡͡s`, leading `͡`, or `t͡.`), and never glue a filler (`.`/`ˈ`) onto `pending` or swallow a following tied segment (`"at͡ː t͡sa"`).
   - Strip `"_tied"` from `canonical` flags when `len(bases) < 2` (or handle trailing dangling tie cleanly) so `"at͡"` matches `"t*"` as the featural encoder sees it.
2. **Fix resume exclusion check (`upbn/acquire3.py:481-484`):**
   - Refuse (or compare against `[]`) when `"excluded_segments"` is absent or not a `list[str]` in `ck["config"]` so a resume with mismatched exclusions cannot slip past `"excluded_segments" in ck["config"]` or crash with `TypeError`.
   - Canonicalize precomposed ASCII `g` in `as_written` (`argcheck.py:154`: NFD -> `.replace("g", "ɡ")` -> NFC) so `"g\u0306"` and `"ɡ\u0306"` record identically.
3. **Decide & bound filler stripping (`upbn/argcheck.py:47-50`):**
   - Either restrict punctuation fillers for the doubled rule to intra-word/syllable break (`.`, and exclude sentence-final `. ? ! ; … —` across word boundaries) or explicitly document the conservative over-removal across sentence boundaries; also add `and not p.tones` to `_is_filler`.
4. **Tighten `_tones` (`upbn/argcheck.py:20-28,79-98`):**
   - Reject contradictory mixed tone-mark + tone-letter items (`"a\u0301˩*"`) or multi-combining-tone items (`"a\u0300\u0301*"`) in `_item_problem` (or read combining tone marks in string order rather than alphabetical flag-set order).
5. **Add regression tests in `tests/test_argcheck.py`** covering: `"at͡ sa"`, `"at͡ˈsa"` / `"at͡ːˈsa"` under `SEP`, `"at͡ː.sa"`, `"at͡.sa"`, `"͡sa"`, `"t͡͡sa"`, `"at͡ː t͡sa"`, `"at͡"`, `"at\u0307a"` under `"t*"`, `tone_falling`/`tone_rising` (`a\u0302`/`a\u030c`), `"g\u0306"` vs `"ɡ\u0306"` in `as_written`, and resume with missing/malformed `excluded_segments`.
