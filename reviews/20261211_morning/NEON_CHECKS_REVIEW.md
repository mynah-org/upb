### Numbered Findings

#### 1. `xz2_contrasts.py` — Statistical Validity and Implementation Bugs

1. **[BLOCKER] `missing_against_first` has the inverted (anti-conservative) direction when the claimed winner sorts second**
   - **Location**: `xz2_contrasts.py` (`diff`, lines computing `worst_a` and `dw`, called from `direct` over `encs = sorted(...)`).
   - **Concrete scenario**: `encs` is sorted alphabetically, so the direct contrast is `flat - hybrid` (`-0.53`, and later `atomic - hybrid`). In `diff(a, b, "marked")`, `worst_a = False` assigns missing marked tokens to `0` (miss) for `a` (`flat`) and `1` (hit) for `b` (`hybrid`), pushing `flat - hybrid` **more negative** (e.g. `-0.53 -> -0.65`). If `hybrid:heldout` has 15–20% missing tokens due to EOS frame caps, this bound makes `hybrid` look *better*, not worse. The exact same inversion happens for `heldout_false_alarm` on `flat - hybrid` (`worst_a = True` inflates `flat`'s FA and zeroes `hybrid`'s FA). Furthermore, `recovered` and `parent_relative_gain_difference` (`did`) report neither missingness bounds nor `common_tokens` (`n`), despite parent arms having ~1% caps and fine-tuned arms 12–21% caps (high risk of asymmetric MNAR missingness).
   - **Minimal fix**: Report **two-sided Manski bounds** `[lower, upper]` for every difference: `lower = rate(ks, ga, False) - rate(ks, gb, True)` and `upper = rate(ks, ga, True) - rate(ks, gb, False)` (regardless of member or alphabetical order), and log `common_tokens` (and missing counts per arm) for `recovered` and `did`.

2. **[HIGH] Reference inventory construction can silently shrink, misclassify segments, or conflate roles/seeds**
   - **Location**: `xz2_contrasts.py` (`load`, `main`).
   - **Concrete scenario**:
     - `inv[key] = "marked" if str(t["sym"]).startswith(marked) else "plain"`: (i) anything else scored for `pair` (unexpected symbols or corrupted labels) is silently dumped into `"plain"`; (ii) if the script is reused with a shorter `marked` prefix (e.g. `t|tˤ` or `s|ʃ`), `startswith` mislabels the plain twin as marked; (iii) geminates (`zˤː`, `zː`) are silently pooled with singletons without reporting their share.
     - `else: got[key] = t["scores"][pair] > 0`: any `role` other than `"reference"` (e.g. `"prompt"` if added later) overwrites system judgments; `key = (t["filename"], t["j"])` drops `(condition, seed)` and silently overwrites duplicates; `float("nan") > 0` silently counts as `False`.
     - In `main`, `if i != inv: inv = {k: v for k, v in inv.items() if i.get(k) == v}` **silently shrinks** the evaluation inventory to the intersection across systems with only a `stderr` note (not recorded in `OUT.json`), so one broken export quietly alters every system's numbers.
   - **Minimal fix**: Explicitly whitelist `marked_syms = {marked, marked + "ː"}` and `plain_syms = {plain, plain + "ː"}` (asserting no unexpected `sym`, and optionally stratifying geminates); filter `role == "system"` (or the explicit system role); assert `not math.isnan(score)` and unique keys; fail hard (or record `dropped_reference_tokens` in JSON) if any system's reference inventory differs from the first.

3. **[HIGH] Sequential shared RNG makes published CIs order-dependent and uncoupled across related contrasts**
   - **Location**: `xz2_contrasts.py` (`analyse`: `rng = random.Random(SEED)` passed sequentially to every `boot(...)`).
   - **Concrete scenario**: Adding `atomic` and `shuffled` to the CLI changes `systems` and `encs` (notably `"atomic"` sorts *before* `"flat"` and `"hybrid"`), advancing the RNG stream before `flat` and `hybrid` are bootstrapped. Every previously reported CI for `flat` and `hybrid` will shift purely due to argument order. Moreover, `absolute`, `parent`, `recovered`, and `direct` use different speaker draws rather than one shared resample matrix.
   - **Minimal fix**: Pre-generate one deterministic `(DRAWS, len(spk))` speaker-resample matrix per `(subset, member)` seeded from a hash of `(SEED, subset, member, sorted(spk))` and reuse it across all statistics in `analyse`.

4. **[HIGH] `recovered` and `parent_relative_gain_difference` (`did`) suffer from ratio selection bias, differing uncalibrated parent baselines, and missing discrimination metrics**
   - **Location**: `xz2_contrasts.py` (`ci`, `frac`, `did`).
   - **Concrete scenario**:
     - `ci(vals)` silently drops `None` draws (empty `common(ks)` in `diff`/`did`, or `den <= 0.05` in `frac`). Conditioning on `den > 0.05` introduces **upward/truncation bias** whenever an arm has a small or noisy supervised gain (`seen - parent`), hiding sign flips where the ratio explodes to `±∞`. For `diff`/`did`/`absolute`, dropped empty draws are not even counted.
     - Both `parent` arms have almost **zero discrimination** between `zˤ` and `z` (`hybrid:parent` recall 0.25 vs FA 0.21, $\Delta = +0.04$; `flat:parent` recall 0.35 vs FA 0.29, $\Delta = +0.06$) — their "recall" is merely an uncalibrated noise/false-alarm offset on out-of-domain Kabyle. Subtracting raw parent recall on a bounded $[0, 1]$ scale without accounting for FA confounds bias shifts with real gain: `flat:heldout` dropped recall from `0.35 -> 0.20` while dropping FA from `0.29 -> 0.04`, so its discrimination (`recall - FA`) actually *rose* (`+0.06 -> +0.16`), yet `recovered` calls it `-0.36` and `did` penalises `flat` by `-0.10` for starting at a noisier parent baseline. Meanwhile `hybrid:seen` has recall `0.95` with **FA `0.33`** (`recall - FA = +0.62`, *lower* than `hybrid:heldout`'s `+0.69`!).
   - **Minimal fix**: Add a discrimination metric (`recall - FA` / balanced accuracy, plus threshold-free **ROC-AUC** and Cohen's $d$ on continuous `t["scores"][pair]`), report `undefined_draws` for *all* bootstrapped metrics, and treat `recovered` as secondary (or use Fieller / paired numerator-denominator reporting when `undefined_draws > 0`).

5. **[MEDIUM] Small plain-token cluster count is hidden, and `ci()` floor indexing + `outside_standard_200` reconstruction have minor drift risks**
   - **Location**: `xz2_contrasts.py` (`res["inventory"]`, `ci`, `main`).
   - **Concrete scenario**: `res["inventory"]["speakers"]` reports only `len(by_spk["marked"])`, hiding how many distinct speakers contain the 24 plain tokens (if concentrated in e.g. 8–15 speakers, percentile cluster bootstrap CIs for FA are anti-conservative/too narrow). In `ci`, `int(0.975 * (n - 1))` floors the upper quantile (negligible at `n = 4000`, noticeable if many draws are `None`). In `main`, `std` is reconstructed by hashing `kab_eval` rather than reading the actual standard readout's manifest/results, which silently diverges if the standard readout filtered inadmissible rows before slicing `[:200]`.
   - **Minimal fix**: Log `plain_speakers`, use linear quantile interpolation in `ci`, and pass the actual standard-readout `results.json` (or assert manifest SHA) to define `std_files`.

---

#### 2. Alternative Explanations Not Excluded by Current Checks (and Cheapest Decisive Checks)

6. **[BLOCKER] Probe calibration shift, non-zero parent baseline (0.21–0.29 FA), `hybrid:seen` 0.33 FA, and possible collapse onto a trained emphatic (`sˤ` / `ðˤ`)**
   - **Location**: Measurement design & `xz2_contrasts.py` (binary `score > 0` on `zˤ|z` only).
   - **Concrete scenario**: The probe has 0.00 FA on real speech but 0.21–0.29 FA on parents and **0.33 FA on `hybrid:seen`** (8/24 vs 0/24 on `flat:seen`, $p < 0.01$). That proves synthetic-speech domain shift and/or over-pharyngealisation in `hybrid:seen`. Even more critically, a binary `zˤ|z` linear probe only tests "more pharyngealised than plain `z`" — it does **not** verify that `hybrid:heldout` preserved `+voiced, +alveolar, +fricative` rather than collapsing unseen `zˤ` onto a **trained** emphatic like voiceless `[sˤ]` or dental `[ðˤ]` (which would still score positive on a pharyngealisation direction!).
   - **Cheapest decisive checks (CPU only on existing files, 0 GPU-hr)**:
     1. Compute continuous `t["scores"]["zˤ|z"]` distributions and **ROC-AUC** (marked vs plain) for every arm from existing `kab_tokens.jsonl`.
     2. Run the underlying phone recogniser / check phone-identity & **voicing** (F0/periodicity during the fricative span, spectral centroid, and phone confusion matrix against `sˤ, tˤ, ðˤ, rˤ, z`) on the existing `hybrid:heldout` wavs to confirm `zˤ` tokens are actually `[zˤ]` and not `[sˤ]` or `[ðˤ]`.
     3. Inspect/listen to the 8 FA plain `z` tokens in `hybrid:seen` and 20–30 `zˤ` tokens in `hybrid:heldout` vs `flat:heldout`, plus extract adjacent-vowel F2/F1 (Praat/LPC) on existing wavs as an independent physical acoustic correlate.

7. **[BLOCKER] Co-occurring trained emphatics & vowel-context confounding + allophonic `[zˤ]` in kept training rows**
   - **Location**: Panel composition (146 rows containing `zˤ`) and `exposure_audit.py`.
   - **Concrete scenario**:
     - *(Evaluation side)*: If many of the 151 `zˤ` tokens sit in words/sentences that also contain trained emphatics (`sˤ, tˤ, ðˤ, rˤ`), emphasis spreading onto neighbouring vowels (and contextual frames of the phone recogniser) can trigger the probe even if `zˤ` itself is realised plain. Similarly, vowel-context imbalance between the 151 `zˤ` and 24 `z` tokens could bias a linear probe.
     - *(Training side)*: Kept training rows with plain `z` near `sˤ, tˤ, ðˤ, rˤ` (or G2P-dropped `ẓ -> z`) contain real acoustic `[zˤ]` in the training audio. While this does not invalidate *encoder* compositionality (since the text label was plain `z`), it invalidates any claim of "zero acoustic exposure to `[zˤ]`" and could explain why the decoder already knows how to articulate `[zˤ]`.
   - **Cheapest decisive checks**:
     1. *(CPU, 0 GPU-hr)*: Stratify the existing `kab_tokens.jsonl` recall by **(a) zero other emphatics in the word/utterance** vs co-occurring emphatic, and **(b) flanking vowel identity**.
     2. *(CPU, 0 GPU-hr)*: Run the **existing acoustic probe** on all plain `z` tokens in the **held-out training audio** (especially those in emphatic words or where orthographic `text` has `ẓ`) to measure real acoustic exposure to `[zˤ]`.
     3. *(Inference only, ~0.1 GPU-hr)*: Synthesise **matched minimal pairs** (`zˤ` vs `z` in identical carrier sentences with *zero* other emphatics, same prompt & seed) on existing `hybrid:heldout` and `flat:heldout` checkpoints.

8. **[BLOCKER] EMA (parents) vs raw (fine-tuned arms) weights confound, single training seed (`n=1`), and `n=24` plain tokens all inside `zˤ` sentences**
   - **Location**: Experimental protocol & `eval_contract_check.py` (`"weights"` in `IGNORED`).
   - **Concrete scenario**:
     - Every parent-relative metric mixes EMA->raw weight change with acquisition training.
     - With 1 training seed per arm (and `flat:seen` only 0.77 vs `hybrid:seen` 0.95), the `hybrid` vs `flat` gap could reflect lucky initialisation, faster convergence at 1,000 steps, or optimizer noise rather than a reproducible architectural property.
     - All 24 plain `z` tokens come from the 146 sentences selected *for containing `zˤ`*, giving high variance and exposing every plain `z` to within-utterance emphasis spread.
   - **Cheapest decisive checks**:
     1. *(CPU, 0 GPU-hr)*: Score plain `z` tokens from the **existing standard 200-row Kabyle evaluation readout** (rows *without* `zˤ`, stratified by other emphatics) — immediately yields a large, uncontaminated plain-`z` FA estimate and resolves why `hybrid:seen` hit 0.33 FA.
     2. *(Inference only, ~0.2 GPU-hr)*: Re-evaluate existing `parent` checkpoints with **raw** weights (and/or arms with EMA weights if stored) on the 146-row panel; also evaluate any saved intermediate checkpoints (e.g. step 250/500/750) to compare learning curves of `flat` vs `hybrid`.
     3. *(CPU, 0 GPU-hr)*: Dump and verify the exact feature vectors fed to `flat` vs `hybrid` for `z`, `zˤ`, `s`, `sˤ` to rule out a featurisation/scaling bug in `flat`.

9. **[HIGH] Same-speaker prompts and unstratified `prompt_holds_segment` rows**
   - **Location**: `build_xz_panel2.py` -> `xz2_contrasts.py`.
   - **Concrete scenario**: `build_xz_panel2.py` falls back to prompts containing `zˤ` when no segment-free same-speaker prompt exists and marks `prompt_holds_segment = True`, but `xz2_contrasts.py` **never reads or stratifies by `prompt_holds_segment`**. Even when `prompt_holds_segment == False`, same-speaker Kabyle prompts can carry other emphatics or pharyngeal voice quality.
   - **Cheapest decisive checks**:
     1. *(CPU, 0 GPU-hr)*: Stratify `xz2_contrasts.py` by `prompt_holds_segment == False` and by whether `prompt_ipa` contains any emphatic.
     2. *(Inference only, ~0.1 GPU-hr)*: Run existing `hybrid:heldout` with **non-Kabyle speaker prompts** (from the 7 parent languages with zero pharyngealisation) to rule out Kabyle speaker/prompt priming.

---

#### 3. Additional Controls for Publishability (Ranked by Information per GPU-Hour)

| Rank | Control | Est. GPU Cost | Why it ranks here / what it decides |
|---|---|---|---|
| **1** | **Inference-time causal feature & interaction ablation on `hybrid:heldout`** (zero `[pharyngealised]` bit; zero interaction branch; inject `+pharyngealised` onto plain `z` in matched zero-emphatic minimal pairs) | **~0.1–0.2 GPU-hr** (inference only) | **Highest info/GPU-hr.** Directly proves *causal* reliance on the `[pharyngealised]` feature (recall collapses `0.73 -> ~0.04` when bit is zeroed) and separates feature composition from `<unk>`/untrained-interaction artifacts. |
| **2** | **Matched pseudo-emphatic & unseen-orthogonal probes on existing `hybrid:heldout`** (`dˤ`, `lˤ`, `fˤ` + an unseen *non*-emphatic feature bundle; check both pharyngealisation AND base-consonant preservation) | **~0.1–0.2 GPU-hr** (inference only) | Tests whether composition is **productive and base-preserving** (e.g. `lˤ` sounds like pharyngealised `[l]`, not collapsed to `[sˤ]`) vs blind `<unk>`-triggered pharyngealisation (checked by the non-emphatic unseen bundle giving ~0% `zˤ` probe score). |
| **3** | **Analogical-initialisation `atomic` control applied post-hoc to trained `atomic:heldout`** (`row(zˤ) = row(z) + mean_{X∈{s,t,ð,r}}(row(Xˤ) - row(X))`) | **~0.1 GPU-hr** (inference only on trained `atomic:heldout`) | Replaces the `<unk>` strawman without a full retraining run. Tests whether `atomic`'s learned embedding geometry already supports linear analogy or whether `hybrid`'s feature-structured training is genuinely necessary. |
| **4** | **Inference-only confound controls** (parent on raw weights; non-Kabyle prompts; intermediate checkpoints if saved) | **~0.3–0.5 GPU-hr** (inference only) | Closes the EMA/raw mismatch, prompt-priming, and `flat`-underconvergence loopholes cleanly before spending GPU budget on new training. |
| **5** | **Additional training seeds (+2 seeds, total 3 per arm for `hybrid:heldout`, `flat:heldout`, `shuffled:heldout`)** | **~4–6 short runs** (1k steps each) | Mandatory for publication: turns a single-seed anecdote (`n=1`) into a replicable architectural claim and quantifies seed variance (especially important given `hybrid:seen`'s 0.33 FA and EOS drift). |
| **6** | **Second held-out emphatic (`sˤ` or `tˤ`)** | **~2–4 short runs** (+ probe already validated/easy) | Strongest internal replication: rules out a `z`/`zˤ`-specific quirk (or hidden `[zˤ]` allophony) with far better plain-twin sample size than `z`. |
| **7** | **Non-emphatic held-out compositional segment (`q` or `ħ`, *only* if every component feature is attested in training)** | **~2–4 short runs + new probe validation** | Highest external validity (generalises from "pharyngealisation diacritic" to "general phonological feature composition"), but lowest info/GPU-hr due to new probe calibration/validation overhead — do after #1–#6 pass. |

*(Note: once the currently running `shuffled` and `atomic` arms finish, `shuffled:heldout` is the critical capacity-matched control; if `shuffled:heldout` stays near `flat`/parent while #1–#3 pass, the mechanism is sharply pinned down.)*

---

#### 4. Verification & Audit Script Holes (`xz_run_check.py`, `eval_contract_check.py`, `build_xz_panel2.py`, `exposure_audit.py`)

10. **[BLOCKER] `xz_run_check.py` has zero provenance binding between generation (`kab/results.json`) and scoring (`kab_probe.json`, `kab_tokens.jsonl`)**
    - **Location**: `xz_run_check.py` (`problems`, lines checking `kab_probe.json` and `kab_tokens.jsonl`).
    - **Concrete scenario**: If `kab/` is regenerated with a new checkpoint or inference config, or if `kab_tokens.jsonl` from `hybrid:seen` is accidentally copied into `hybrid:heldout`, `kab/results.json` passes the checkpoint/manifest SHA checks while `kab_tokens.jsonl` contains **scores from a completely different run/checkpoint** — and `xz_run_check.py` exits `0 (COMPLETE)`. Additionally, `xz_run_check.py` passes even if: (i) all 146 rows abstained (`status != "ok"`), (ii) all `role == "reference"` rows are missing, (iii) duplicate `rec == "file"` entries were appended to `kab_tokens.jsonl`, (iv) an extra contract check not in `CHECKS` failed, or (v) `weights`, `seed`, `guidance`, or `eos_threshold` differed from the reference run.
    - **Minimal fix**: Require `kab_probe.json` and a header record in `kab_tokens.jsonl` to embed the exact `kab/results.json` SHA-256 (and probe-model SHA-256); verify `seen == set(names)` with no duplicate file records, non-empty `role == "reference"` tokens, minimum `status == "ok"` token coverage, `all(v == "PASS" for v in ch.values())`, and `effective_config` parity (including `weights` and `eos_threshold`).

11. **[HIGH] `eval_contract_check.py` allows EMA/raw mismatch, partial-panel `admissible` counts, and 1-row `cross_arm_unknown` passes**
    - **Location**: `eval_contract_check.py` (`IGNORED`, `check`, `cross_arm_unknown`).
    - **Concrete scenario**:
      - `"weights"` is in `IGNORED` and `weights_recorded` accepts either `"raw"` or `"ema"`, silently passing EMA-vs-raw comparisons.
      - `one_recording_per_admissible_row` checks `len(recs) == c["rows"]["admissible"]`, NOT `len(recs) == total_manifest_rows`. The exact 46/146 panel failure described in `build_xz_panel2.py` would **pass** `eval_contract_check.py`!
      - `cross_arm_unknown` skips any key `k not in a`: if `seen_gen` and `held_gen` overlap on just 1 row containing `segment` and mismatch on the other 145, it returns `COMPLETE`.
      - For `arm == "atomic_fixed"`: `if held` is empty (misconfigured `TRAIN_CONFIG.json`), `for seg in held:` loops zero times and silently passes; `seg in ipa(r)` / `ipa(r).count(seg)` breaks for any single-character base segment that is a prefix of an emphatic/affricate (e.g. `t` inside `tˤ`/`tʃ`) or differs in NFC/NFD; `added_segments_use_their_own_rows` only checks `any(s in ipa(r))`, not that *every* added segment was exercised.
      - For non-atomic arms (`hybrid`, `flat`, `shuffled`), `eval_contract_check.py` never checks `excluded_segments` or training-manifest identity at all, and `UPBN` only hashes 3 encoder files (changes to decoder/EOS/vocoder files go undetected).
    - **Minimal fix**: Pass expected `weights` and `panel_sha256`/expected row count explicitly; require `n == len(seen_recs) == len(held_recs)` in `cross_arm_unknown`; require `excluded_segments` to match an explicit CLI expectation for all arms; normalize IPA and tokenize before counting `seg`.

12. **[HIGH] `exposure_audit.py` misses realistic equivalent spellings, ignores orthographic `ẓ` (G2P dropouts) and secondary fields, and does not verify manifest or base-model provenance**
    - **Location**: `exposure_audit.py` (`MARKS`, `scan`, `main`).
    - **Concrete scenario**:
      - **Missed spellings**: Case-sensitive `ipa[j] == base` misses uppercase `Z`/`Ẓ` (NFD `Z` + U+0323); `MARKS` omits `ʕ` (`U+0295`, commonly used in `zʕ` IPA transcriptions), retracted `̠` (`U+0320`), retroflex `ʐ` (`U+0290`), and tie-barred forms.
      - **Ignored fields**: `for f in ("ipa", "phonemes", "ipa_g2p"): ... break` stops at the first non-empty field — if training reads `phonemes` while `ipa` is clean, the leak is missed. Worse, `text` is never scanned for Kabyle `ẓ`/`Ẓ` (or Arabic `ظ`/`ض`), so G2P errors that dropped pharyngealisation (`ẓ -> z`) in kept training rows are completely invisible.
      - **Manifest / base-model provenance**: `OUT.json` does not record `manifest_sha256` or verify it matches `TRAIN_CONFIG.json`; and the **pretrained base backbone** (prior to the 7-language parent) is completely unaudited for prior acoustic exposure to pharyngealised speech (e.g. Arabic).
      - **Minor counting bug**: `nxt = ipa[i+1:i+3]` misclassifies `z` in a cluster before an emphatic (`ztˤ` -> `ˤ` in `nxt`, so plain `z` is undercounted) and misses a mark at `i+3` after two combining marks/length (`z̃ːˤ` -> double-counted as both equivalent and plain).
    - **Minimal fix**: Lowercase before matching; expand `MARKS` with `U+0295`, `U+0320`, `U+0335`, `U+0336` (and check `ʐ`); scan **all** phoneme fields independently plus scan `text` for `ẓ`/`Ẓ` cross-tabulated against `ipa`; record SHA-256 of every audited manifest and cross-check against `TRAIN_CONFIG.json`; fix `plain_base_tokens` using the same combining-mark loop as the `MARKS` branch; explicitly document base-backbone pretraining scope in any exposure claim.

13. **[MEDIUM] `build_xz_panel2.py` prompt filtering misses equivalent spellings, and speaker disjointness from training is unchecked across all scripts**
    - **Location**: `build_xz_panel2.py` (`build`).
    - **Concrete scenario**: `segment not in m["ipa"]` uses raw substring matching without NFD normalization or `exposure_audit.py`'s `MARKS` equivalents — a prompt containing `zˁ` or `ẓ` would be labeled `prompt_holds_segment = False` (and for single-char `segment`, `"z" in "zˤ"` would false-match). Also, none of the four scripts verify `eval_speakers ∩ train_speakers == ∅` or `eval_audio ∩ train_audio == ∅`.
    - **Minimal fix**: Reuse `exposure_audit`'s normalized segment matcher for `build_xz_panel2.py`, and add a speaker/audio disjointness check against the training manifests into `build_xz_panel2.py` (or `xz_run_check.py`).

14. **[LOW] Minor file-validation loopholes in `xz_run_check.py`**
    - **Location**: `xz_run_check.py` (`problems`, `wav_file` check).
    - **Concrete scenario**: `size > 1000` bytes accepts a 35 ms glitch or pure-silence/all-zero wav; `os.path.join(out, "kab", r["wav_file"])` would silently escape `out/kab` if `wav_file` were an absolute path.
    - **Minimal fix**: Assert `not os.path.isabs(wav)` and check valid WAV header + finite non-zero RMS + duration consistent with `frames`.

---

#### 5. EOS Analysis (`cap_anatomy.py`, `threshold_replay.py`, Truncation Check, and D1 Refit Criterion)

15. **[HIGH] `cap_anatomy.py` content classes and EOS summaries are systematically distorted on capped and fast-stopped items**
    - **Location**: `cap_anatomy.py` (`eos_stats`, `kab_classes`, `analyse`).
    - **Concrete scenario**:
      - **Forced alignment over 19 s (`kab`)**: Forced alignment over a capped recording with post-content babbling/repetition can pull final expected phones late into the babble, masking extra speech as `COMPLETE_THEN_TAIL` (note `kab` has **no** `EXTRA_SPEECH` class!) and shrinking the measured tail. Conversely, stretching the final phone across silence overestimates `content_end_s`. Also `kab_classes` keys only by `filename` (not `(condition, filename, seed)`), silently overwriting multi-seed runs.
      - **Transcript-length ratio (`preserve`)**: `q = len(hyp) / len(ref)` ignores phone alignment and identity. An utterance that truncates the last 40% of the sentence and hallucinates random syllables gets `q ≈ 1.0` -> falsely labeled `NON_SPEECH_TAIL`. On a 60-phone sentence, losing the final 10 phones gives `q = 0.83` -> falsely labeled `NON_SPEECH_TAIL` instead of `INCOMPLETE`.
      - **`eos_stats` window & extreme-value bias**: `w = eos[max(0, e-3) : e+8]` centers a narrow window on **reference** duration (`exp`), ignoring speaking-rate differences and reference silence; on fast-speaking stopped items (`len(eos) < e - 3`), `w` is **empty**, silently biasing `eos_stopped["eos_max_near_expected_end_median"]` upward/slower. Meanwhile, `share_eos_max_above_minus3` takes `max(eos)` over all 19 s of a capped item (extreme-value bias: a late peak at 17 s or an early false peak mid-sentence both count as `> -3`).
    - **Minimal fix**: On `kab`, replace `exp` with the aligned `content_end_frame` (and cross-check trailing energy/VAD + free phone recognition to separate silence tails from babble); on `preserve`, classify using **Levenshtein alignment** of `hyp` to `ref` (trailing deletions -> `INCOMPLETE`, trailing insertions -> `EXTRA_SPEECH`, neither -> `NON_SPEECH_TAIL`); key `kab_classes` by `(condition, filename, seed)`.

16. **[HIGH] `threshold_replay.py` misses the exact-until-first-crossing property for $T < -1$ and evaluates against noisy reference duration instead of aligned content end**
    - **Location**: `threshold_replay.py` (`replay`).
    - **Concrete scenario**: The docstring treats all offline replay as approximate, but for any **lower** threshold $T < -1$ (such as `-3`), autoregressive decoding is **exact and identical** to the served (`-1`) trajectory up to the first frame $t^*$ where `eos[t*] > T` — because neither run has stopped yet! At $t^*$, the lower-threshold run terminates while the served run continues. Yet `threshold_replay.py` only compares $t^*$ against `0.85 * exp` (reference length with silence, giving 100–160 "early" flags even at the served rule `-1`), never comparing $t^*$ against `content_end_frame` from `kab_tokens.jsonl` spans and never reporting how many served-stopped items stop earlier by $> \Delta$ frames. It also silently skips records missing `duration_ratio` or traces without reporting skipped count.
    - **Minimal fix**: For `kab`, compute the **exact** offline truncation rate at each $T < -1$: fraction of served-complete items with `first_cross(T) < content_end_frame + safety_margin` (e.g. 2–3 frames), paired with residual cap/late-tail rate (`first_cross(T)` absent or `> content_end_frame + W`).

- **Right check that a lower stop threshold does NOT truncate content (using standard-readout files)**:
  1. **Exact offline screen on served `kab` (`eos_traces.jsonl` + `kab_tokens.jsonl` spans)**: Flag every served-complete item where `first_cross(T) < content_end_frame + 2` frames (exact lower bound on truncation, zero GPU).
  2. **Paired free-running confirmation (served `-1` vs candidate `T`, same seed/prompts)**:
     - On `preserve` (`recognition.json` with `ref`/`hyp`): align `hyp` to `ref` (Levenshtein) and measure **(a) trailing reference deletions** (how many of the last 1–3 `ref` phones present in served `hyp` disappear in candidate `hyp`), **(b) paired deletion-rate and PER deltas** stratified by served-stopped vs served-capped items (do NOT rely on `len(hyp_cand)/len(hyp_served) < 0.85`, which misses 2–4 phone cutoffs on long utterances and penalises removing babble on capped utterances).
     - On `kab` (`kab_tokens.jsonl`): count `complete -> incomplete` transitions in `tail.verdict`, any increase in `tail.expected_missing`, any drop in scored `zˤ`/`z` tokens near utterance end, and verify post-`content_end_s` buffer $\ge 40\text{–}60\text{ ms}$ (no abrupt final-phone clipping).

- **Minimal evidence justifying a D1-style EOS head refit over a threshold shift**:
  1. **No viable operating point on the exact truncation-vs-cap Pareto curve**: Sweep $T \in [-8, 0]$ using the check above across `kab` and `preserve` (and free-running confirmation at 1–2 candidate $T$). A scalar threshold shift only changes the bias; if **no $T$** simultaneously brings caps down to parent-like rates (~1–2%) AND keeps trailing-phone truncation near 0% (note that the preliminary `-3` run already points this way: `preserve` caps stayed at 10/188 = 5.3% while 3/188 already had `<0.85x` transcripts!), then in-content and post-content EOS logits genuinely overlap and a threshold shift is structurally insufficient.
  2. **Capped items are genuinely post-content (`COMPLETE_THEN_TAIL` / `NON_SPEECH_TAIL`), not `INCOMPLETE`/`EXTRA_SPEECH` decoder loops**: Confirmed via alignment-based `cap_anatomy` (if the decoder never finished the text, refitting the EOS head cannot fix it).
  3. **Linear separability in free-running hidden states**: Fitting a 1,025-parameter logistic head on frozen free-running states labelled `0` for $t < \text{content\_end}$ and `1` for $t \ge \text{content\_end}$ (evaluated on held-out speakers/utterances) yields a substantially cleaner Pareto frontier (higher AUROC / much lower cap rate at <1% truncation) than the existing 1D EOS logit — proving the stopping signal is linearly present in the free-running state space and merely rotated by fine-tuning.

---

### Prioritised Improvements to the Checks (Top 8)

1. **Fix `xz2_contrasts.py` statistical & reporting core**: Replace one-sided `missing_against_first` with two-sided Manski bounds on every contrast (including `did` and `recovered`); add continuous-score ROC-AUC + `recall - FA`; pre-generate one deterministic speaker-resample matrix per `(subset, member)`; whitelist exact `marked`/`plain` symbols, log `plain_speakers`, `common_tokens`, and `undefined_draws` everywhere, and fail on reference-inventory mismatch.
2. **Bind scoring to generation in `xz_run_check.py` and tighten `eval_contract_check.py`**: Embed `results.json` SHA-256 and probe SHA-256 in `kab_probe.json`/`kab_tokens.jsonl`; verify non-empty `role == "reference"`, unique `file` records, minimum `status == "ok"` coverage, and full `effective_config` parity (including explicit `weights` and `eos_threshold`); check `admissible == manifest_rows`, full overlap in `cross_arm_unknown`, and `excluded_segments` on all arms.
3. **Add stratification & plain-`z` expansion (CPU-only) to the contrast pipeline**: Stratify `xz2_contrasts.py` by `prompt_holds_segment`, presence of other emphatics (`sˤ, tˤ, ðˤ, rˤ`) in the sentence/word, and flanking vowel; score plain `z` tokens from the existing 200-row standard Kabyle readout (`zˤ`-free sentences) to eliminate the `n=24` FA bottleneck and diagnose `hybrid:seen`'s 0.33 FA.
4. **Add consonant-identity and physical-acoustic verification on existing wavs (CPU-only)**: Check phone-recogniser confusions (`zˤ` vs `sˤ`/`ðˤ`/`z`), fricative voicing, and adjacent-vowel F2/F1 on generated wavs to prove `hybrid:heldout` produces voiced pharyngealised `[zˤ]` rather than a probe shortcut or devoiced `[sˤ]`.
5. **Run the zero-training causal inference suite (~0.5 GPU-hr total)**: Feature/interaction ablation + matched zero-emphatic minimal pairs on `hybrid:heldout`, pseudo-emphatic + non-emphatic unseen probes, post-hoc analogical initialisation on `atomic:heldout`, raw-weight parent evaluation, and non-Kabyle speaker prompts.
6. **Upgrade `exposure_audit.py` and add audio-level allophony & speaker-disjointness audits**: Lowercase matching, expand `MARKS` (`U+0295`, `U+0320`, `ʐ`), audit all phoneme fields + orthographic `text` (`ẓ`/`Ẓ`), hash manifests against `TRAIN_CONFIG.json`, run the acoustic probe on plain `z` in held-out training audio, and assert `eval_speakers ∩ train_speakers == ∅`.
7. **Replace length-ratio & reference-duration EOS checks in `cap_anatomy.py` / `threshold_replay.py`**: Use Levenshtein alignment (trailing deletions / trailing insertions) on `preserve`, aligned `content_end_frame` + exact-until-first-crossing Pareto curves for $T < -1$ on `kab`, and key `kab_classes` by `(condition, filename, seed)`.
8. **Scale out training replications once #1–#6 clear**: Add $\ge 2$ additional seeds for `hybrid`/`flat`/`shuffled` and a second held-out emphatic (`sˤ`), plus a D1 head-refit linear-probe feasibility check if the exact EOS Pareto frontier confirms logit overlap.

---

### Verdict on How the Compositionality Result May Be Worded Today

Today, the result can only be stated as **preliminary single-seed evidence that, under one calibrated acoustic `zˤ|z` probe on one held-out Kabyle segment, the `hybrid` encoder fine-tuned without `zˤ` in its training IPA triggers substantially higher probe recall (0.73) with low panel false alarms (0.04) than `flat` (0.20 / 0.04) on the same evaluation sentences — pending completion of the `shuffled` and `atomic` controls, correction of inverted missingness bounds and EMA-vs-raw parent comparisons, and exclusion of key confounders**. You **cannot** yet claim general phonetic compositionality, zero acoustic exposure to `[zˤ]`, or even confirmed `[zˤ]` consonant realisation: the checks currently do not rule out (i) probe firing on co-occurring trained emphatics or collapse onto a trained emphatic like `[sˤ]`/`[ðˤ]`, (ii) probe calibration/bias distortion (evidenced by 0.21–0.29 parent FA and 0.33 `hybrid:seen` FA on only 24 in-sentence plain `z` tokens), (iii) unstratified `prompt_holds_segment` rows or EMA-vs-raw weight differences, (iv) untranscribed `[zˤ]` allophony/G2P dropouts in kept training audio or unaudited base-model pretraining, or (v) single-seed variance. Completing the ~0.5 GPU-hour inference-only causal/diagnostic suite (#3–#5 above) and fixing the provenance/contrast bugs (#1–#2) would establish whether the effect is genuinely causal, feature-mediated `[zˤ]` composition on this checkpoint; adding `shuffled`, analogical `atomic`, multiple seeds, and a second held-out segment is what is required to make the broader architectural claim publishable.
