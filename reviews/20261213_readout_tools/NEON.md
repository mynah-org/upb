Confirmed: saw `===== END OF BUNDLE =====`.

Independent read-only review (correctness, most severe first):

---

### 1. `experiments/nc1/paired_weights.py` — **GO WITH FIXES**

- **BLOCKER — `experiments/nc1/paired_weights.py:20,58-59`: Missing probe-only `marked` outcome vs pre-registration for `ħ` and `q`.**
  `OUTCOMES` only tests `joint` (`score > 0 and dec(r) == ident`), `twin_marked`, and `twin_kept`. Those three match `joint_table.py`'s `marked_and_identity`, `twin_marked`, and `twin_decoded_twin` exactly (same `decode_op is not None`, `ː` stripping, `score is not None`, `score > 0`, and `dec()` handling of `decode_op == "del"`). However, `joint_table.py:25` also reports target `marked` and `decoded_identity` separately, and `SUPERVISED_TRACK.md` §14.1 prediction (ii) explicitly distinguishes *"zˤ / sˤ joint token; **ħ, q judged as the marked segment**; plain twin kept"*. If `verdicts.py`'s rule for `hx`/`qx` is probe-only `marked` (or decode-only `decoded_identity`), testing `joint` measures the wrong binary outcome and drops tokens where the probe marked `ħ`/`q` but the exploratory CTC decoder disagreed. Add `marked` (and optionally `decoded_identity`) to `OUTCOMES`.
- **SHOULD FIX — `experiments/nc1/paired_weights.py:55-64`: Silent duplicate-key overwrite in `outcomes()`.**
  The key `(str(r.get("filename")), r.get("j"), s)` is never checked for collisions (`out[key] = ...`). For single-seed Kabyle panels with unique `(filename, j)` and identical reference text, raw and EMA will pair cleanly (stripping `ː` cannot cause same-`j` collisions). However, if an export ever contains multiple seeds/conditions sharing `filename`, duplicate JSONL lines, or missing `j` (`None`), later rows silently overwrite earlier ones (contrast `paired_recognition.py:24-25`, which aborts on duplicate keys). Raise on duplicate keys and reject `filename is None` or `j is None`.
- **SHOULD FIX — `experiments/nc1/paired_weights.py:107-109,113`: Empty side / zero paired tokens silently vanish.**
  When one side is empty or `filename` formats fail to match (`v["paired"] == 0`), line 107 prints nothing to stdout, line 113 drops the arm from `across_arms`, `unpaired_*` are never aggregated in `across_arms`, and `main()` exits `0`. Always print a row (or warning) when `paired == 0` with `unpaired_first`/`unpaired_second > 0`, and fail or flag if all arms have `paired == 0`.
- **NOTE — `experiments/nc1/paired_weights.py:53-64,72-78`: Informative missingness can shrink apparent differences.**
  If one side fails alignment/decoding (`decode_op is None`) or probe scoring (`score is None`) on degraded/deleted tokens, those tokens drop out of `both` into `unpaired_*` instead of counting as failures (`False`), biasing discordance toward zero. (Tokens missing on *both* sides are not counted anywhere.)
- **NOTE — `experiments/nc1/paired_weights.py:23-29,39-41,116-118`: Statistics & pooling.**
  `_mcnemar_local` matches `stit.recurrence.mcnemar_exact` identically (Python 3 `int / int` scales safely past `n >= 1024`). `sign_p` drops tied arms (`second == first`), so `arms` can exceed `arms_second_higher + arms_second_lower` (note §14.1(b)'s *"every arm moves in the same direction with at least six arms"* must check `arms_second_higher == arms` or `arms_second_lower == arms`, not `sign_p <= 0.03125` alone). Token-level McNemar ignores within-utterance clustering across `j`, and `pooled_p` treats discordant tokens across all 8 arms on the *same* panel (and including anchor `G1` alongside the 7 fine-tuned arms) as independent—both can make `p` anti-conservative (matches §14.1(b) as pre-registered, worth keeping explicit). Duplicate CLI arm/contrast names also overwrite silently (`L98-104`).

---

### 2. `experiments/nc1/paired_recognition.py` — **NO-GO**

- **BLOCKER — `experiments/nc1/paired_recognition.py:26`: `bool(i.get("hit_max_frames"))` silently turns missing field into `False` (`0 vs 0`).**
  `preserve_score.sh:29-33` opens `recognition_input.json["records"]` solely to count `hit_max_frames`, rather than reading it from `recognition.json`. If `score_recognition.py` does not copy `hit_max_frames` into `recognition.json["items"]` (or writes `None`), `bool(i.get("hit_max_frames"))` silently evaluates to `False` for every item, zeroing out `at_cap_candidate`/`at_cap_baseline` and invalidating §14.1 predictions (iii) and (v). Require `"hit_max_frames" in i and i["hit_max_frames"] is not None` (or join against `recognition_input.json` if `score_recognition.py` omits it).
- **BLOCKER — `experiments/nc1/paired_recognition.py:23,35-36`: Unfiltered `condition` silently mixes conditions into one sentence unit.**
  Unlike `preserve_score.sh:25`, `items_of()` does not filter to a single `condition`. If a `recognition.json` contains multiple conditions (e.g., guidance sweeps or text baselines), all conditions are paired separately by `(lang, filename, seed, condition)` and then **collapsed into one unit** `k[1]` (`filename`) in `compare()`. Conversely, if two readouts use different condition labels, `both` is empty and triggers the crash below. Add a `--condition` filter (or reject multi-condition inputs).
- **BLOCKER — `experiments/nc1/paired_recognition.py:33,69`: `TypeError` crash on empty overlap / missing language / mixed `seed` types.**
  If any language is present on only one side, or `both == []`, or all `ref_len == 0`, then `per_candidate`, `per_baseline`, and `mean_change` are `None`, and line 69 (`{v['per_candidate']:.4f}`, `{p['mean_change']:+.4f}`) crashes with `TypeError` before writing `OUT.json`. Similarly, line 33 `sorted(keys)` crashes if `seed` mixes `None` and `int`.
- **SHOULD FIX — `experiments/nc1/paired_recognition.py:35,38,43-45`: `per_candidate - per_baseline` can disagree with `mean_change`, and no cross-language total for §14.1(d).**
  `per_candidate`/`per_baseline` are unweighted means over *items* (including an item whose partner has `ref_len == 0`), whereas `mean_change` is a mean over *sentence units* of jointly non-`None` items—they diverge whenever seeds are unbalanced or `ref_len == 0` occurs asymmetrically. Also, §14.1(d) specifies *"12 rows per language decide nothing alone — only the sum over languages is read against prediction (iii)"*, but `paired_recognition.py` outputs only per-language rows (no per-arm all-languages aggregate).
- **SHOULD FIX — `experiments/nc1/paired_recognition.py:35`: `interval="boot"` on parent languages.**
  `kind="numeric", interval="boot", boot=10000` matches §14.1(c) for French. On parent languages (~6–12 sentences per language), `stit/paired.py:9-11,60-61` explicitly warns that percentile bootstrap over-rejects with few units (9.5% vs 2.5% nominal) and produces a degenerate `[v, v]` interval for `n=1`. Fine if per-language parent intervals are never used for decisions (per §14.1(d)), otherwise `t` or a robust interval from `stit` should be used or noted.
- **NOTE — `experiments/nc1/paired_recognition.py:26,35-36,64-66`: Mapping, binary frame-cap, unit key, and PER definition.**
  - `CANDIDATE:BASELINE` maps to `candidate - baseline` with `higher_is_worse=True` (positive = candidate worse), matching every `NAME` in `readout_ema.sh` (`EMA-raw`, `raw-anchor_raw`, `1000-500`, `FR3-FS0`).
  - `at_cap` (`kind="binary"`) correctly clusters seeds per sentence (`k[1]`) and counts sentences with net more/fewer cap hits (`units_worse`/`units_better`) with exact two-sided `p_sign`. Note that `at_cap["verdict"]` stored in JSON is one-sided (`FAIL` only when `candidate > baseline`) and uses `interval="t"` (or rule-of-three when 0 changed), not `boot`.
  - Verify on actual `recognition.json` that `i["filename"]` is the sentence stem (shared across seeds) and does not embed the seed; otherwise `units == items` and seed correlation is ignored.
  - Per-item `edits / ref_len` is unbounded above `1.0` (a frame-cap hallucination on a short utterance can heavily skew the unweighted sentence mean relative to length-weighted corpus PER; already disclosed in JSON `"note"`).

---

### 3. `experiments/nc1/readout_ema.sh` — **NO-GO**

- **BLOCKER — `experiments/nc1/readout_ema.sh:16-17,19`: Wait loop exits immediately (`0 == 0`) when `Q` fails or when `SA-ema-` entries are absent.**
  `grep -E ' SA-ema-' | grep -cvE "$FINAL"` prints **`0`** on empty input (its non-zero exit status under `pipefail` is ignored by `$(...)` without `set -e`). Thus:
  - If `Q` (`qstat.py`) fails or errors locally, `open_here` prints `0`.
  - If worker 2's `standalone.json` is non-empty (older jobs) but has no `SA-ema-` entries yet, `open_peer` prints `0`.
  Both satisfy `until [[ "$(open_here)" == 0 && "$(open_peer)" == 0 ]]`, launching readout immediately on incomplete/absent runs. Check that `Q` and `P` succeed AND that the total matched `SA-ema-` lines equal the expected counts (25 local, 22 peer—or at least `> 0`) before counting open ones.
- **BLOCKER — `experiments/nc1/readout_ema.sh:20-21`: Silent loss of worker-2 queue failures on transient SSH error.**
  If `P` fails on line 20, worker 2's entries are silently omitted from `ema_queue_status_$T.txt`; `grep -vqE '^PASS '` exits `1` (no failing lines seen) and writes no `note`, masking any worker-2 `FAIL` entries. Capture `Q` and `P` with explicit exit checks and verify non-empty/expected line counts.
- **BLOCKER — `experiments/nc1/readout_ema.sh:27-33,48`: Missing Kabyle arm/panel can write `ema.DONE` on a partial result.**
  `pairs()` silently drops any arm lacking `id_$pn.jsonl` without calling `note` or setting `RC=1` (line 30 only triggers when *zero* arms pair). Because `collect.sh:11` ignores `upb_fetch` return code `1` ("peer does not have it") and `paired_weights.py:107` exits `0` even on `paired == 0`, an arm whose generation or analysis failed/vanished can be silently omitted and still produce `ema.DONE`. Define expected arms per panel explicitly (`zx`/`hx`: all 8; `sx`: 7, excluding `B6d`; `qx`: 7, excluding `K0s`) and call `note` + `RC=1` for any missing expected pair.
- **BLOCKER — `experiments/nc1/readout_ema.sh:15,48-49`: Untimestamped `ema.notes` and unremoved stale `ema.DONE`.**
  `$L/ema.notes` is appended to across runs and never cleared or timestamped (`ema_notes_$T.txt`): any note from a prior run permanently forces every subsequent clean run to write `ema.FAILED`. Conversely, a failing re-run appends `ema.FAILED` without removing a stale `ema.DONE`.
- **SHOULD FIX — `experiments/nc1/readout_ema.sh:48`: Fragile log-grep gate.**
  `grep -qiE "fetch error|failed|WARNING|no preservation generation"` can false-fail on benign Python/library `UserWarning`/`FutureWarning` in `collect_ema_$T.log` (stderr redirected `2>&1`), while missing `preserve_score.sh` errors like `"no row of condition"` (`preserve_score.sh:38`) or `"refused:"` (`fetch.sh:45`), and never checking `paired_weights`/`paired_recognition` outputs for `paired == 0` or `unpaired > 0`.
- **SHOULD FIX — `experiments/nc1/readout_ema.sh:27,32,44`: Quoting / Bash quirks.**
  Line 32 relies on unquoted `$p` word-splitting (safe only if `$X` has no spaces/globs; prefer an array like `pv`/`fr`), line 27 `"${out[@]}"` trips `set -u` on Bash < 4.4 when empty, and line 44 `set -- $a` clobbers the script's positional parameters.
- **NOTE — Arms, specs, paths, and hangs.**
  - Arm lists match `spec_w1_ema.json` (25 entries) and `spec_w2_ema.json` (22 entries): `K0s` omits `qx`, `B6d` omits `sx`/`pv`, `G1` maps to `G1-RAW`/`G1-EMA`, `K0` has `K0-RAW-QX`, `PV` covers the 8 arms with `preserve`, and French covers `FR3-EMA` (1000, 0500) and `FS0-EMA` (1000).
  - Path check: `F FR3-EMA 1000` -> `FR3-EMA_fr1000@$X/FR3-EMA/gen_fr1000`; `preserve_score.sh:13` writes to `$X/FR3-EMA/FR3-EMA_fr1000_preserve/recognition.json`, matching `G FR3-EMA 1000`. Raw French `G FR3 1000` expects `$X/FR3/FR3_fr1000_preserve/recognition.json` (verify raw `FR3`/`FS0` used the same `NAME@GEN_DIR` convention).
  - Wait loop is bounded by `LIMIT` (`+ 300s` sleep) and `P()` sets `-n`, `BatchMode=yes`, `ConnectTimeout=15`, `ServerAliveInterval=15`, `ServerAliveCountMax=4` (won't hang on dead SSH, though a hung remote `qstat.py` would need `timeout`; `fetch.sh` omits `-n` on `ssh`). If `env.sh` leaves a variable unset, `set -u` exits before writing `ema.FAILED`.

---

### 4. Tests — **GO WITH FIXES**

- **`tests/test_nc1_paired_weights.py` would NOT catch:**
  1. Duplicate `(filename, j, sym)` keys or missing `j` silently overwriting tokens.
  2. An empty side or zero paired tokens (`paired == 0`) vanishing silently from stdout and `across_arms` with exit `0`.
  3. Three-part contrasts (`ħ|h|ħ`, `q|k|q`), multi-contrast CLI specs (`hx:ħ|h|ħ,q|k|q`), or divergence from `joint_table.py` (including missing target `marked` outcome).
  4. `--only-files` filtering, deleted *target* tokens (`decode_op="del"` with/without `score`), or tied arms in `across_arms` `sign_p`.
- **`tests/test_nc1_paired_recognition.py` would NOT catch:**
  1. `score_recognition.py` omitting `hit_max_frames` from `recognition.json["items"]` (the synthetic fixture injects `"hit_max_frames"` directly).
  2. Multiple conditions in one `recognition.json` (silently pooled) or mismatched condition names / missing language on one side / all `ref_len == 0` (crashes line 69 with `TypeError`).
  3. `per_candidate - per_baseline != mean_change` when seeds are dropped unequally (the drop test uses constant `edits=1`, hiding the discrepancy) or when `ref_len == 0` on one item.
  4. Mixed `seed` types (`None` vs `int`, crashes `sorted()`), multi-language outputs, small unit counts (`n=1`, `n=6`), or opposite-direction cap hits across seeds of one sentence.
- **`experiments/nc1/readout_ema.sh` has no automated tests** (none of the wait-loop false-zero, SSH drop, partial-panel `ema.DONE`, or stale `ema.notes` bugs are covered).
