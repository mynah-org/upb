## Verified findings

### 1. [HIGH] Repeated units in an utterance are over-counted when `bonus == 0`
- **Location:** `src/stit/select.py`, `greedy` -> `gain` (lines 185–187)
- **Failing input / scenario:** Default `greedy` and profiles `breadth`, `depth`, `rare_floor` all have `bonus == 0.0`, taking the `else` branch: `for u in us[i]:` with `n = 1`. Every duplicate occurrence of unit `u` in `us[i]` is scored at `step(u, cnt[u])` instead of `step(u, cnt[u] + k)`, violating the documented concave objective `F(S)` and paying full below-target utility past `target`.
  - Concrete input: `rows = [{"id": "rep", "ipa": "p p p", "duration": 2.0, "speaker": "s0"}, {"id": "div", "ipa": "p t", "duration": 2.0, "speaker": "s1"}]`, `greedy(rows, budget_s=2.0, context=False, profile={"utility": "target", "target": 1, "residual": 0.0, "weights": "uniform"})`. True objective: `F({"rep"}) = 1.0`, `F({"div"}) = 2.0`. `gain` scores `"rep"` as `3 * 1.0 / 2.0 = 1.5` and `"div"` as `2 * 1.0 / 2.0 = 1.0`, picking `"rep"`.
  - Same with `utility="log"`: `"pa pa pa"` (`F = 2 log 4 = 2.77`, buggy gain×dur `= 6 log 2 = 4.16`) beats `"pa ti k"` (`F = 5 log 2 = 3.47`, buggy gain×dur `= 3.47`).
- **Minimal fix:** Group unit counts unconditionally (also avoids `O(L^2)` `us[i].count(u)` and `set` iteration order):
  ```python
  us_counts = [sorted(Counter(u).items()) for u in us]
  ...
  for u, n in us_counts[i]:
      g += w[u] * sum(step(u, cnt[u] + k) for k in range(n))
      if bonus and len(unit_spk.get(u, ())) < spk_target and sp not in unit_spk.get(u, ()):
          g += w[u] * bonus
  ```

### 2. [HIGH] Held-out text exclusion fails open on case or whitespace differences (and unknown `exclude` keys)
- **Location:** `src/stit/select.py`, `admissible` (lines 106, 118)
- **Failing input / scenario:** `admissible` normalizes row text via `_norm_text(r)` (`.lower().split()`), but leaves `exclude["texts"]` unnormalized (`set(ex.get("texts", ()))`).
  - Concrete input: `rows = [{"id": "u1", "text": "Hello  World", "ipa": "həloʊ wɜːld", "duration": 2.0, "speaker": "s1"}]`, `exclude = {"texts": ["Hello World"]}` (or `["hello  world"]`). `_norm_text(r)` is `"hello world"`, which is not in `txt`; the held-out utterance leaks into the selected training set.
  - Also, passing a misspelled key such as `exclude={"speaker": ["s0"]}` or `exclude={"text": [...]}` is silently ignored and leaks all held-out rows.
- **Minimal fix:** Validate keys against `{"ids", "speakers", "texts"}` and normalize `ex.get("texts", ())` with the same normalizer:
  ```python
  bad = set(ex) - {"ids", "speakers", "texts"}
  if bad:
      raise ValueError(f"unknown exclude keys {sorted(bad)}")
  txt = {" ".join(str(t).lower().split()) for t in ex.get("texts", ())}
  ```

### 3. [HIGH] `calibrate` fails open when `control_targets` is omitted, and validates `PAIR` mode despite docstring contract
- **Location:** `src/stit/identity.py`, `calibrate` (lines 106, 186, 196)
- **Failing input / scenario:** The module contract (lines 22–24) states a rule is only `VALIDATED` with negative controls from other consonant classes, yet `control_targets=()` is the default and line 186 (`if ctg and ...`) skips the control requirement when `ctg` is empty.
  - Concrete input: `calibrate(toks, "q", ["q"], ["q"], ["k"])` (omitting `control_targets`) returns `status: "validated"` even if every `p` and `t` token has `q=0.9` and fails negative control.
  - Likewise, `calibrate(..., mode=PAIR, negative_symbols=["k"])` returns `status: "validated"` even though `PAIR` is blind to third sounds (and passes controls whose `q` posterior is below floor).
- **Minimal fix:** Require non-empty `control_targets` for `VALIDATED` (if `not ctg`, append a reason or return `NOT_TESTED` rather than `VALIDATED`) and refuse to mark `mode == PAIR` as `VALIDATED` (or document/enforce an explicit separate status).

### 4. [HIGH] Sentinel `low = -1e18` and filtered `fit["pos"]` distort `_threshold` and invert `sens`/`spec`/control FA
- **Location:** `src/stit/identity.py`, `_threshold` (lines 91–97) and `calibrate` (lines 127, 169–185)
- **Failing input / scenario:**
  1. **All `fit["pos"]` tokens lack evidence (`v is None`):** `[v for v in fit["pos"] if v > low]` is `[]`, so `or fit["pos"]` passes `[low, ...]` to `_threshold`. At `t = low`, `sens = 1.0, spec = 0.0` (`s = 1.0`), which strictly beats every `t > low` (`sens = 0.0, spec < 1.0`), so `_threshold` returns `thr = -1e18`. On `rep` and `controls`, `v >= thr` evaluates `-1e18 >= -1e18` -> `True`, reporting `sensitivity = 1.0`, `specificity = 0.0`, and `judged_positive = 1.0` on controls—the exact inverse of `judge()`, which returns `False` for every `v is None` token (`sens = 0.0, spec = 1.0, fa = 0.0`).
  2. **Partial missing evidence in `fit["pos"]`:** Dropping `low` from `fit["pos"]` divides the sensitivity term in `_threshold` by `(1 - miss_rate)` while leaving `spec` unscaled, so `_threshold` maximizes `sens/(1 - miss_rate) + spec` instead of balanced accuracy `(sens + spec) / 2`. Concrete input: `fit["pos"]` = 15% `None`, 5% `-1.0`, 80% `+2.0`; `fit["neg"]` = 94.5% `None`, 5.5% `-0.5`. True `sens + spec`: `1.795` at `t = -1.0` vs `1.800` at `t = +2.0`, yet filtered `_threshold` scores `1.945` vs `1.941` and picks `t = -1.0` (lower balanced accuracy and 5.5% FA instead of 0%).
  3. **`_threshold` cannot predict all-negative:** Searching only `set(pos + neg)` never tests `t > max(pos + neg)`.
- **Minimal fix:** Store `None` (not `-1e18`) for missing evidence, evaluate `v is not None and v >= thr` identically in `_threshold`, `sens`, `spec`, `controls`, and `judge`, search only finite float values (plus `math.inf`) over the unfiltered `fit["pos"]`, and return `REJECTED` (with `sens = 0.0`, `spec = 1.0`) if no finite values exist in `fit["pos"]`.

### 5. [MEDIUM] Lazy greedy violates deterministic smallest-id tie-breaking
- **Location:** `src/stit/select.py`, `greedy` (line 201)
- **Failing input / scenario:** `if heap and fresh > heap[0][0] + 1e-12:` compares only the numeric gain and ignores `key = str(id)`.
  - Concrete input: `utility="target", target=1, residual=0.0, context=False, weights="uniform", budget_s=2.0` with rows `{"id": "0", "ipa": "p k", "duration": 1.0}`, `{"id": "b", "ipa": "p t", "duration": 1.0}`, `{"id": "a", "ipa": "t", "duration": 1.0}`.
  - Step 1 picks `"0"` (gain `2.0`). Heap is `[(-2.0, "b", 1), (-1.0, "a", 2)]`.
  - Step 2 pops `"b"`, recomputes `fresh = -1.0`, compares `-1.0 > -1.0 + 1e-12` (`False`), and selects `"b"` over `"a"` despite identical true gain `1.0` and `"a" < "b"`.
- **Minimal fix:** Requeue on ties where `key > heap[0][1]`:
  ```python
  if heap and (fresh > heap[0][0] + 1e-12 or (fresh >= heap[0][0] - 1e-12 and key > heap[0][1])):
      heapq.heappush(heap, (fresh, key, i))
      continue
  ```

### 6. [MEDIUM] Non-submodular utility jump in `step()` breaks lazy greedy, and unknown `utility` silently falls back to `"target"`
- **Location:** `src/stit/select.py`, `greedy` -> `step` (lines 174–180)
- **Failing input / scenario:**
  - When `1.0 / t < residual * math.log(2)` (e.g., `profile={"utility": "target", "target": 100, "residual": 0.02}`: `step(u, 99) = 0.01 < step(u, 100) = 0.01386`), marginal gain increases after hitting `target`. Lazy greedy assumes gains only decrease (`fresh <= g`), so stale heap entries underestimate their true gain and can be skipped indefinitely.
  - Passing `profile={"utility": "linear"}` (or any typo other than `"log"`) does not raise `ValueError`; it silently executes the `"target"` branch.
  - Negative `target`, `weights`, `bonus`, or `quality` are also unvalidated and break submodularity / cause `ZeroDivisionError` or `math.log` domain errors.
- **Minimal fix:** Validate `utility in ("log", "target")`, require `t >= 1` (or `t > 0`) and `residual >= 0`, `bonus >= 0`, and either reject `residual * math.log(2) > 1.0 / t` or cap the post-target marginal step at `min(1.0 / t, residual * (math.log(2 + c - t) - math.log(1 + c - t)))`.

### 7. [MEDIUM] `curves` crashes with `TypeError` when a budget selects zero rows or pool has no contexts
- **Location:** `src/stit/select.py`, `curves` (lines 373–374)
- **Failing input / scenario:**
  - Any budget smaller than the shortest admissible row (or empty `pool`, or `speaker_cap_s < min_duration`): `describe` returns `"q50": None`, so `r["median_row_s"]` is `None`, and `sum(r[k] for r in rnd)` raises `TypeError: unsupported operand type(s) for +: 'int' and 'NoneType'`.
  - Any corpus of single-phone utterances (`cx_p` empty): `_token_share` returns `None`, raising the same `TypeError` on `r["token_share"]`.
- **Minimal fix:** Guard `None` values per key in `curves`:
  ```python
  vals = [r[k] for r in rnd if r[k] is not None]
  mean[k] = round(sum(vals) / len(vals), 3) if vals else None
  ```

### 8. [MEDIUM] `evidence` mishandles `decoded is None`, `floor <= 0`, `NaN`, empty `negative` in `PAIR`, and string arguments
- **Location:** `src/stit/identity.py`, `evidence` (lines 62–76) and `calibrate` (lines 123, 151–152)
- **Failing input / scenario:**
  - `tok = {"target": "q", "op": "miss", "decoded": None, "posterior": {"q": 0.9}, "floor": 0.001}`: `account` counts this as `deleted` (line 47 checks `decoded is None`), while `evidence` ignores `decoded is None` and returns a positive score.
  - `floor = 0.0`: `token.get("floor") or 0.001` silently replaces `0.0` with `0.001`. `floor = -0.1` with `post = {}`: `p = 0.0 >= -0.1` passes line 68, then `math.log(0.0)` raises `ValueError`.
  - `post = {"q": float("nan")}`: `max([nan, 0.0])` is `nan`, `nan < floor` is `False`, so `evidence` returns `nan` instead of `None`.
  - `evidence(tok, ["q"], mode=PAIR)` with default `negative=()`: silently computes `log(p) - log(floor)` (`>= 0` for any `p >= floor`) with no error.
  - Passing a multi-char IPA string like `positive="zˤ"` instead of `["zˤ"]` silently splits it into `{"z", "ˤ"}` via `set(positive)`.
- **Minimal fix:** Check `token.get("decoded") is None` in `evidence`; reject `isinstance(positive, str)` (and same for target/symbol collections); validate `floor > 0` using `token.get("floor")` with `is None` check; treat non-finite `p`/`v` as invalid; require non-empty `negative` in `PAIR` mode.

### 9. [MEDIUM] `joint` returns `"COMPLETE"` on empty target set, ignores cell/target mismatch, and mixes `n` vs `probed` denominators
- **Location:** `src/stit/identity.py`, `joint` (lines 215–250)
- **Failing input / scenario:**
  - `tokens` has 0 rows with `target="q"` (e.g., label typo): `joint` returns `{"status": "COMPLETE", "n": 0, "identity": 0, "marked_and_identity": 0, ...}`.
  - Passing a `VALIDATED` cell calibrated for `"p"` (`positive_targets=["p"]`) to `joint(tokens, "q", "k", cell_p)` silently returns `"status": "COMPLETE"` with `identity=0`.
  - When half of `tg` tokens have `marked=None` (`probed < n`), `identity` is summed over all `n` tokens, `marked` over `probed`, and `marked_and_identity` implicitly treats `marked=None` as `False` without reporting `identity_on_probed`, making rates incomparable.
  - If `target == twin`, `account(tg + tw)` double-counts every token.
- **Minimal fix:** Return `INCONCLUSIVE` when `not tg`; reject `target == twin`; check `target in cell.get("positive_targets", ())` (or require explicit override); report `identity_on_probed` alongside `identity` (and `twin_without_evidence`).

### 10. [MEDIUM] `calibrate` silently omits 0-token `control_targets` and silently hides overlapping target sets
- **Location:** `src/stit/identity.py`, `calibrate` (lines 123, 138–144, 177)
- **Failing input / scenario:**
  - `control_targets=["p", "t"]` where `"t"` has 0 tokens in `tokens`: `ctrl` never gets a key for `"t"`, so `negative_controls` omits `"t"` entirely instead of listing `{"status": "not_tested", "n": 0}` as documented (line 120).
  - Overlapping `positive_targets` / `negative_targets` / `control_targets` (e.g., `"k"` in both `negative_targets` and `control_targets`): the `if / elif / else` silently drops `"k"` from `control_targets` without raising `ValueError`.
- **Minimal fix:** Validate pairwise disjointness of `ptg`, `ntg`, `ctg`, and iterate `for tg in sorted(ctg): vals = ctrl.get(tg, {1: []})[1]`.

### 11. [MEDIUM] `PROFILES["retention"]` silently ignores `other_weight` if called by name, and `quality: None` crashes `greedy`
- **Location:** `src/stit/select.py`, `greedy` (lines 161–163, 190)
- **Failing input / scenario:**
  - `greedy(rows, 120.0, profile="retention")`: `PROFILES["retention"]` sets `"other_weight": 0.05` without `"protect"`, so `if protect:` is `False`; `"other_weight"` is silently ignored and all units get weight `1.0`. Also, when `protect` is provided alongside custom `weights`, line 163 silently overwrites `w`.
  - Any row containing `"quality": None`: `float(pool[i].get("quality", 1.0))` raises `TypeError: float() argument must be a string or a real number, not 'NoneType'`.
- **Minimal fix:** Raise `ValueError` if `"other_weight"` is set (or `profile == "retention"`) without a non-empty `"protect"`; use `q = pool[i].get("quality"); qual = 1.0 if q is None else float(q)`.

### 12. [LOW] `describe` quantiles are biased upward and `duration=0` causes `ZeroDivisionError`
- **Location:** `src/stit/select.py`, `describe` (lines 307, 312)
- **Failing input / scenario:**
  - `dur = [2.0, 4.0]`: `q(0.5)` indexes `dur[int(0.5 * 2)] = dur[1] = 4.0` instead of `3.0`; for `len(dur) == 20`, `q(0.95)` returns `dur[19]` (the maximum).
  - Calling `describe([{"id": "a", "ipa": "pa", "duration": 0.0, "speaker": "s0"}], ...)` directly divides by `sum(dur) == 0.0` -> `ZeroDivisionError`.
- **Minimal fix:** Use `int(p * (len(dur) - 1))` (or linear interpolation) for `q`, and guard `largest_speaker_share` with `if sum(dur) > 0 else None`.

### 13. [LOW] Missing `speaker` (`None`) collapses all speakerless rows into a single `"None"` speaker
- **Location:** `src/stit/select.py`, `greedy` (lines 183, 197), `random_matched` (line 252), `describe` (lines 302, 305)
- **Failing input / scenario:** Multiple rows with `"speaker": None` (or key omitted) all map to `str(None) == "None"`, sharing one `speaker_cap_s` quota and counting as a single speaker for `speaker_bonus` and `describe["speakers"]`.
- **Minimal fix:** Document and reject/filter missing speakers in `admissible` when `speaker_cap_s` or `speaker_bonus` is active, or give each speakerless row a unique sentinel / exclude `"None"` from speaker counts.

---

### Tests that would pass with a wrong implementation

### 14. [HIGH] `test_case_pair_probe_marking_is_not_identity` passes even if `joint` ignores `marked` or checks different tokens
- **Location:** `tests/test_identity.py` (lines 78–89)
- **Failing scenario:** All 10 `"q"` tokens have `marked=True`, and 3 have `identity=True`, so `identity == marked_and_identity == min(marked, identity) == 3`. Replacing `marked_and_identity` with `sum(ident)` or `min(marked, identity)` (violating the same-token requirement) still passes.
- **Minimal fix:** Include `"q"` tokens that have `identity=True, marked=False`, `identity=False, marked=True`, `identity=True, marked=True`, and `marked=None`, so `marked`, `identity`, `min(marked, identity)`, and `marked_and_identity` are all distinct.

### 15. [HIGH] `test_calibration_is_speaker_disjoint_and_counts_missing_evidence_as_misses` does not test speaker-disjoint calibration
- **Location:** `tests/test_identity.py` (lines 102–113)
- **Failing scenario:** Lines 105–108 only assert that calling `I.half(sp)` repeatedly with the same `sp` returns one value (true of any pure function, even `lambda s: 0`). A broken `calibrate` that splits each speaker's tokens 50/50 across fit/report or fits `threshold` on `rep` (full data leakage) passes every test in `test_identity.py`.
- **Minimal fix:** Construct speakers in half 0 with a shifted posterior distribution (or swapped labels) vs half 1 and assert that `threshold` depends only on half-0 speakers while `sensitivity`/`specificity`/`auc` depend only on half-1 speakers.

### 16. [HIGH] `test_target_utility_stops_paying_after_the_target` passes if `utility="target"` is replaced by `utility="log"`
- **Location:** `tests/test_select.py` (lines 154–163)
- **Failing scenario:** `"pa"` and `"ʃi"` have identical unit counts and durations, and the test only asserts `count("pa") == 10`, `count("ʃi") == 10`, and `set(kinds[:10]) == {"pa", "ʃi"}`. Both `utility="log"` and ignoring `target` completely satisfy all three assertions.
- **Minimal fix:** Make the two classes asymmetric (e.g., `"pa ta"` vs `"ʃi"`, same duration, `target=5`, `residual=0.0`): assert that `"pa ta"` is selected 5 times first and then selection switches to `"ʃi"` (whereas `"log"` switches before 5 and continues taking `"pa ta"` past 5).

### 17. [MEDIUM] `test_custom_weights_pull_named_units_first_and_quality_scales_the_gain` passes if `quality` is ignored
- **Location:** `tests/test_select.py` (lines 86–89)
- **Failing scenario:** Line 87 asserts `sum(... noisy ...) <= sum(... rows ...)`. Deleting `* float(pool[i].get("quality", 1.0))` makes both sides equal and passes `<=`.
- **Minimal fix:** Assert strict `<` on a deterministic fixture where `"ʃ"` rows have `quality=0.01` and non-`"ʃ"` rows have `quality=1.0`.

### 18. [MEDIUM] `test_tokens_without_speaker_are_not_used` passes even if speakerless tokens ARE used
- **Location:** `tests/test_identity.py` (lines 126–128)
- **Failing scenario:** Only asserts `tokens_without_speaker == 5`. Removing `continue` on line 135 of `identity.py` (so speakerless tokens are hashed as `"None"` and included in `fit`/`report`) still passes.
- **Minimal fix:** Add 200 deleted `speaker=None` positive tokens and assert `tokens["fit"]["pos"] + tokens["report"]["pos"]` and `sensitivity` are unchanged relative to `real_speech()`.

### 19. [LOW] `test_rare_floor_brings_every_phone_to_its_minimum_before_anything_else` passes when phones are missing
- **Location:** `tests/test_select.py` (lines 166–175)
- **Failing scenario:** Line 173 checks `with_at_least["5"] == covered` rather than `== in_pool`; a broken selector that omits rare phones entirely still satisfies `with_at_least["5"] == covered`.
- **Minimal fix:** Assert `floor["coverage"]["phones"]["with_at_least"]["5"] == floor["coverage"]["phones"]["in_pool"]` (and `missing == []`).

---

## Suspicions (not verifiable without external modules / callers)

- **Phone symbols containing `"+"` (`src/stit/select.py`, lines 166, 178, 296):** `select.py` distinguishes context bigrams from phones solely via `"+" in u`. Because `stit.phonetics.segment` is not included here, I cannot verify whether it can emit `"+"` (e.g., prosodic/juncture markers or ASCII-IPA diacritics); if it can, those phones are misclassified as contexts in `context_weight`, `step`, and `describe`.
- **`exclude["texts"]` when both `"text"` and `"ipa"` exist (`src/stit/select.py`, line 97):** `_norm_text` returns `row.get("text") or row.get("ipa")`. If real corpus rows carry both fields and a caller passes held-out IPA strings in `exclude["texts"]`, those rows will not be excluded.
- **`auc` tie credit on missing evidence (`src/stit/identity.py`, lines 84–88, 172):** Assigning `low` to both `pos` and `neg` tokens without evidence gives `0.5` credit for every `(missing_pos, missing_neg)` pair in Mann-Whitney AUC, even though `judge()` can never vary its decision on `None` tokens (the achievable ROC curve stops at `(FPR_with_ev, TPR_with_ev)`). On a recogniser with high deletion rate on positives and ~100% no-evidence on negatives (e.g., 18% deleted positives, 0% FA), `auc` reports `0.91` (passing `AUC_GATE = 0.90`) while max achievable sensitivity is `0.82`. Whether this is intended standard ROC AUC with ties or an over-optimistic gate depends on the project's statistical definition.
- **Threshold placement at `min(fit["pos"])` (`src/stit/identity.py`, lines 91–97):** When `fit["pos"]` and `fit["neg"]` are cleanly separated, `_threshold` picks `t = min(fit["pos"])` rather than the midpoint `(max(neg) + min(pos)) / 2`, leaving zero margin on the positive side and potentially degrading report-half sensitivity on small halves.

---

## Three findings to fix first

1. **Finding #1 (`src/stit/select.py`, `greedy.gain` lines 185–187):** Repeated units are over-counted whenever `bonus == 0` (the default and three of five built-in profiles), silently corrupting the core submodular selection objective and selecting repetitive utterances over diverse ones.
2. **Finding #2 (`src/stit/select.py`, `admissible` lines 106, 118):** Unnormalized `exclude["texts"]` and unvalidated `exclude` keys fail open and can silently leak held-out calibration/evaluation speech into training selections.
3. **Finding #4 & #3 (`src/stit/identity.py`, `calibrate` / `_threshold` lines 91–97, 106, 127, 169–187):** Fix the `low = -1e18` sentinel / filtered-`fit["pos"]` threshold bug (which optimizes the wrong objective and inverts `sens`/`spec`/control FA to `1.0`/`0.0`/`1.0` when `fit["pos"]` has no evidence) and close the fail-open `control_targets=()` default that allows rules to be marked `VALIDATED` without any negative controls.
