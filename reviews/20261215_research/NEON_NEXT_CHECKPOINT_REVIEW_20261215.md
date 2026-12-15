CONFIRMATION MARKER CONFIRMED: REVIEW THE EVIDENCE ABOVE, NOT A SUMMARY OF IT. (Inline evidence reviewed: 0 external source/config files attached; 3 inline duration/energy tables plus inline summaries of single-listener audit, EOS forensics, EMA causal suite, and MIT CPU audit.)

---

## Executive Verdict

**HOLD training (`C0` vs `P1` and G1.1-MIT).** Run one short, strictly bounded, generation-only + CPU diagnostic block first. The current evidence does **not** establish a prosodic advantage for A1 over A0, does **not** prove A0/A1 beat G1 on a calibrated panel, and shows that **EOS runaway is still severe even on non-capped A0/A1 audio** (`cs 103609` has `5.80–6.22 s` trailing energy-low audio after `3.64–3.90 s` of active speech). Meanwhile, training G1.1-MIT on the current fail-closed split would silently drop **15.24%** (`623/4,087`) of the `sw/xh/yo` rows and confound relabeling with non-random data loss.

---

## 1. Strongest Defensible Interpretation of the A0/A1 Listening and Duration Lead

**Overall interpretation (`INCONCLUSIVE`):** No defensible A1-specific lead exists, and even a shared `{A0, A1} > G1` lead is unestablished. The single-listener note is exploratory (`n = 3`, unblinded) and groups **A0 and A1 together** against G1, which—if real at all—points to the shared 8k-step child training rather than A1's typed boundary sidecar. Moreover, the three rows reveal two major overlooked signals in the raw tables:
1. On `cs 103609`, avoiding the `19.20 s` cap did **not** yield clean stopping: A0 (`6.22 s` trailing, `58.9%` of `10.56 s`) and A1 (`5.80 s` trailing, `54.9%` of `10.56 s`) still ran ~6 s past speech end.
2. On the two Italian rows, `A0` and `A1` show **no consistent duration direction** vs G1 (`it 000029`: A0 `-0.80 s`, A1 `-0.64 s`; `it 000067`: A0 `0.00 s`, A1 `+1.28 s`), and the energy heuristic reports `max internal pause = 0.02–0.08 s` across all 6 Italian generations vs `1.90–2.40 s` in the human targets.

Separating the six hypotheses:

- **Global speaking rate — `INCONCLUSIVE`.** Active spans move in opposite directions across the two Italian items (`it 000029`: G1 `9.42` vs A0 `8.58`, A1 `8.86`; `it 000067`: G1 `10.38` vs A0 `10.44`, A1 `11.72`) and are nearly flat on `cs 103609` (`3.98 / 3.90 / 3.64 s`). Notably, on `cs 103609` and `it 000029`, target active span *minus* the target's large internal pause (`6.64 - 2.66 = 3.98 s`; `10.84 - 1.90 = 8.94 s`) closely matches the generated active spans—meaning apparent total-duration gaps may be **collapsed pauses** (or skipped/extra words) rather than global speaking rate. Without ASR/alignment word-count verification, speaking rate cannot be separated from content error or pause collapse.
- **Local timing (pre-boundary lengthening, rhythm, micro-prosody) — `HYPOTHESIS`.** This is the only non-bias mechanism consistent with a listener perceiving better "rhythm, pauses and implicit prosody" on Italian despite `0.02–0.08 s` energy-detected pauses—*unless* the 20 ms energy heuristic is masking real 150–400 ms pauses under synthesized floor noise/breaths. Neither local timing nor floor-noise masking is measured here.
- **Pause position and controllability — `NEGATIVE-for-tested-form` (for A1 directed boundary control); `INCONCLUSIVE` (for spontaneous pauses).** The EMA causal suite establishes that A1's typed boundary channels are causally active on changed rows (`MEASURED`), but failed to produce directed relocation to a shifted boundary (`NEGATIVE-for-tested-form`), with type-swap unidentifiable (`INCONCLUSIVE`). Spontaneous pause placement across G1/A0/A1 is `INCONCLUSIVE` because the 20 ms energy heuristic is uncalibrated and detects near-zero pauses on 8 of 9 generated clips (only A1 `cs 103609` reaches `0.44 s`).
- **Target tail — `INCONCLUSIVE` (on the 3 rows) / `HYPOTHESIS` (at training-pool scale).** The three human targets have modest, consistent trailing spans (`0.39–0.50 s`), which do not directly explain `5.80–14.84 s` generated tails. Whether *training-pool* targets in specific languages/corpora carry long or noisy tails that bias the EOS head remains an unmeasured `HYPOTHESIS`.
- **Prompt conditioning — `HYPOTHESIS` (high-priority suspect for `cs 103609`).** The `cs 103609` prompt is an extreme outlier: `4.10 s` total, **`2.20 s` leading silence (`53.7%`)**, only `1.90 s` active speech, and `0.00 s` trailing silence—whereas `it 000029` and `it 000067` have `10.34–10.84 s` active speech and `0.32–0.40 s` leading silence. (Note also that `it 000067`'s prompt stats `11.74 / 10.84 / 1.90 / 0.50` are identical to `it 000029`'s target stats, indicating cross-utterance pairing.) Correspondingly, residual leading silence (`total - active - trailing`) on `cs 103609` is elevated in all arms (`G1 0.38 s`, `A0 0.44 s`, `A1 1.12 s` vs `0.04–0.22 s` on Italian) alongside massive trailing runaway. Prompt silence/shortness destabilizing EOS is a concrete, zero-training-testable `HYPOTHESIS`.
- **EOS failure — `MEASURED` (as a real failure mode), `HYPOTHESIS` (as to root cause).** Cap rows are `MEASURED` (`10/127` on seed 29, `8/127` on seed 47, all at `19.2 s`, EOS trace never crossing `-1`). Furthermore, `cs 103609` A0/A1 show that **binary `19.2 s` cap counts under-report EOS failure**: a clip can avoid the cap and still waste ~6 s of trailing dead air. Lowering the `-1` threshold without margin diagnostics remains unjustified (`INCONCLUSIVE` / high premature-truncation risk).

---

## 2. Minimum Matched Generation-Only / CPU Diagnostic Block Before Training

Design principle: **one bounded pass (<= 1–2 GPU-hours of inference + worker CPU pass), zero training, zero endless audit.** Reuse STIT for calibrated VAD/alignment tooling.

### Step 2.1 — Calibrated VAD + Alignment Gate (Fail-Closed Prerequisite)
Replace the 20 ms energy heuristic with a calibrated STIT VAD + forced aligner/ASR check, validated **first** on a **20-item hand-audited mini-set** (stratified across human targets and G1/A0/A1 generations, explicitly including `cs 103609`, `it 000029`, `it 000067`, and >= 6 cap/long-tail rows):
- **Speech-end accuracy gate:** MAE `<= 150 ms` vs manual boundary audit, with `0` catastrophic (`> 500 ms`) misses on noisy/breathy synthetic tails.
- **Internal pause gate (pauses `>= 200 ms`):** precision `>= 0.85`, recall `>= 0.85`, duration MAE `<= 100 ms`, and **human-vs-synthetic false-negative gap `<= 10` percentage points** (specifically blocks the floor-noise masking artifact).
- **Content/alignment gate:** `>= 95%` alignment coverage on non-capped rows, with word-count / ASR sanity check to distinguish silent tails from babble/looping hallucinations and speech-rate changes from skipped words.
- **Gate failure interpretation:** If the detector fails on synthetic audio (e.g., flow-matching floor noise defeats VAD), **stop automated pause/rate claims (`INCONCLUSIVE`)**, fix the STIT detector before using it as any training gate, and rely only on cap rate + EOS logit traces + small blinded listening for EOS triage.

### Step 2.2 — Full 127-Row Matched Panel Audit (G1 vs A0 vs A1, Seeds 29 & 47)
On the existing `127 × 2 = 254` matched generations per arm (saving per-frame 12.5 Hz EOS logits alongside audio):
1. Measure paired deltas (`A0 - G1`, `A1 - A0`) for: (a) `19.2 s` cap rate and **seed-overlap** (are the 10 and 8 rows the same utterances?), (b) **non-capped long-tail rate** (calibrated post-speech trailing `> 1.5 s`), (c) premature truncation (missing final words via ASR/aligner), (d) net speaking rate (aligned words/syllables per active non-pause second), and (e) internal pause recall/duration/position relative to punctuation/target pauses.
2. Align EOS logit trajectories to calibrated speech-end: report `max(EOS_logit)` *during* active speech vs `max(EOS_logit)` and slope in `[0, +2 s]` *after* speech-end, and classify post-speech audio into **silence/floor noise** vs **babble/hallucinated speech**.

### Step 2.3 — Surgical Prompt-Conditioning Counterfactual (Generation-Only, ~25–30 Rows)
Take the union of all cap + long-tail (`> 1.5 s`) rows from Step 2.2 (plus 10 matched clean controls) and run two minimal inference-only interventions on frozen G1, A0, A1 (same seeds):
- **P-trim:** trim leading/trailing silence from the prompt with calibrated VAD (requiring `>= 3 s` active speech, or flagging short prompts).
- **P-swap:** replace the prompt with a clean, low-leading-silence (`< 0.3 s`) prompt from the same language (same speaker if available).

### Step 2.4 — One-Pass Training-Pool Target-Tail CPU Audit + Mini Blinded Check
- **CPU audit (worker CPU):** run the gated VAD on the 11,412 training targets (or a language-stratified sample if slower) to check trailing silence > `0.8 s`, leading silence > `0.8 s`, and prompt-duration outliers by language/corpus.
- **Blinded listening (optional, ~15 min):** 12–15 loudness-matched, tail-trimmed non-capped A/B/C items (G1 vs A0 vs A1) only if Step 2.2 shows any non-zero timing difference between A0/A1 and G1.

### Failure Interpretations (Pre-Registered Before Running)
| Observed outcome in Block 2 | Interpretation | Action |
|---|---|---|
| **P-trim / P-swap cuts cap + long-tail (`> 1.5 s`) rate by `>= 70%`** | EOS runaway is primarily a **prompt-silence / conditioning artifact** (`MEASURED`). | Fix prompt hygiene/trimming policy; **skip EOS retraining**. |
| **Caps/long-tails persist on clean prompts; post-speech audio is silence/noise; EOS logits plateau `< -1`** | Genuine **in-model EOS stopping / target-tail calibration defect** (`MEASURED`). | Justifies short matched `C0` vs `P1` (EOS/tail branch). |
| **Post-speech audio contains hallucinated speech/babble (ASR extra words)** | **Alignment/attention runaway**, not an EOS-threshold/head bug (`MEASURED`). | Do **not** run EOS-head-only `P1`; diagnose text-alignment/duration stability first. |
| **`A1 ≈ A0` on calibrated pauses, rate, and tails** | Current typed boundary sidecar has no measurable net benefit (`NEGATIVE-for-tested-form`). | Retire A1's boundary sidecar; do **not** carry it into `P1`. |
| **`A0 ≈ G1` on panel + blinded check** | Exploratory `n = 3` lead was noise/unblinded bias (`NEGATIVE-for-tested-form`). | Keep G1-original as Track S anchor. |

---

## 3. Is a Short Matched `C0` vs `P1` Training Justified After Block 2?

**Current status: NOT YET JUSTIFIED (`INCONCLUSIVE`).** Launching `C0` vs `P1` before Block 2 risks training on a prompt-hygiene bug, or training an EOS fix for a babble-loop bug, or carrying A1's unvalidated boundary sidecar forward.

**Conditional GO:** A short matched `C0` vs `P1` pair is justified **if and only if** Block 2 passes the calibration gate **and** establishes a persistent **in-model** defect on clean prompts (specifically, EOS silence-tail runaway or a verified, target-aligned timing deficit).

If that gate is met, specify **strictly one manipulated axis** (never bundle EOS + prosody sidecar + MIT relabeling):

- **Exact single difference (`P1` vs `C0`):**
  - *Primary expected branch (persistent in-model EOS silence-tail runaway):*
    - **Identical across `C0` and `P1`:** same parent checkpoint (G1-original or validated A0 anchor), exact same 11,412-row pool and order, same historical frontend, **same architecture (no typed boundary sidecar, no new inference modules)**, same optimizer/LR/batch, same seed(s), same step count.
    - **Only difference in `P1`:**
      - If Step 2.4 finds long/noisy trailing silences in training targets: `P1` applies **deterministic, STIT-receipted target-tail standardization** (trimming/capping training-target trailing silence to a consistent short buffer, e.g., `0.20–0.40 s`), with `C0` on unmodified targets. *(Zero new losses or modules — preferred Track S intervention.)*
      - Else if training targets are already clean: `P1` applies **matched EOS calibration supervision** on the existing EOS head (e.g., explicit post-speech EOS framing / positive-class weighting without changing architecture), with `C0` on the baseline EOS loss.
  - *Alternative branch (only if EOS is resolved by prompt hygiene AND Block 2 proves a real acoustic pause/timing deficit):* do **not** rerun A1's failed typed boundary sidecar unchanged. Require first proving that target acoustic pauses align with text boundaries (`>= 0.7` recall/precision) and diagnosing why EMA boundary relocation failed; otherwise **do not train a prosody `P1`**.
- **Cost ceiling:** 6-step smoke per arm first, then **4k–8k steps per arm** (matched to the A0/A1 8k budget), hard ceiling **`<= 16` GPU-hours total** (training + matched 127-row × 2-seed evaluation), within worker budget guard.
- **Controls:**
  - Matched `C0` trained in the exact same run/queue with identical data, seed, and steps; G1-original kept as frozen external anchor.
  - Frozen `-1` EOS inference threshold (no threshold tuning to pass a gate).
  - Evaluated on both raw prompts and P-trim clean prompts across seeds 29 & 47 (`254` paired items).
- **Promotion criteria (fail-closed, paired common samples + missing-sample bounds):**
  1. **Primary EOS target (if EOS branch):** `19.2 s` cap rate reduced by `>= 50%` relative vs `C0` **and** non-capped long-tail rate (`> 1.5 s`) reduced by `>= 50%` relative vs `C0`, with paired McNemar/sign significance and `<= 1` newly capped row.
  2. **Twin false-alarm guard (premature truncation):** ASR-verified final-word truncation rate increase `<= +1.0` pp vs `C0` (upper 95% CI `<= +2.0` pp). Stopping earlier by clipping final words fails the gate.
  3. **Retention & quality guards:** per-language ASR WER/CER degradation `<= +1.0` pp vs `C0` and G1; STIT speaker cosine similarity drop `<= 0.01`; alignment coverage `>= 95%` (non-inferior vs `C0`); calibrated pause/rate non-inferior vs `C0`.
  4. **Blinded listening check:** `>= 20` paired stratified items show `P1 >= C0` with zero new catastrophic artifacts.
  5. *Scope of promotion:* promotes `P1` only as an internal Track S anchor candidate, **not** as an MIT-clean or public release.

---

## 4. Proceeding With the Separate G1.1 MIT Route Without Conflating Relabeling and Prosody

**Critical confound detected in the inline MIT CPU audit (`MEASURED`):**
`3,464 + 9 + 612 + 2 + 7,325 = 11,412` rows. Within the `4,087` rows belonging to the MIT-table languages (`sw/xh/yo`), `623` rows (**`15.24%`**) are currently fail-closed (`612` unsafe, `9` transform-nonidentity, `2` Yoruba word-alignment failures). Because unsafe rows are mostly orthography/Unicode/token-boundary issues, dropping them is **non-random selection** (likely biased against punctuation, diacritics, loanwords, or complex phrasing). Training G1.1-MIT on `10,789` rows and comparing against G1-original on `11,412` rows would **conflate relabeling with a 15.2% language-specific data drop**.

### Smallest Safe Adjudication Plan (Strictly Orthogonal to Prosody/EOS)
1. **CPU-only triage & review (before any GPU job):**
   - Complete table lineage, attribution, and implementation review for `sw/xh/yo` (keep `CANDIDATE_RULE_EXECUTION_CLEAN` distinct from MIT-verified; keep software/table/output-IPA/dataset/foundation/codec/weights license audits separate).
   - Bucket the `612 + 9 + 2` fail-closed rows: apply deterministic, reviewed normalization fixes only where orthography/Unicode edge cases are unambiguously clean (verify two-build deterministic equality and per-row provenance receipts), and keep genuinely unmappable rows explicitly fail-closed—**zero silent fallback** to eSpeak/phonemizer/AfricaG2P.
   - Run a **CPU phonetic-contrast diff** between historical IPA and candidate-MIT IPA on the clean `sw/xh/yo` intersection: verify whether tone (`yo`), click (`xh`), implosive, or length contrasts are altered before spending GPU hours.
2. **Smallest safe acoustic adjudication (matched common-row pair; optional 3rd arm only if exclusion > 5%):**
   - **Freeze prosody/EOS completely** (zero boundary sidecar, zero EOS loss changes, same foundation/anchor, seed, recipe, and short 4k–8k step budget).
   - **Arm `H-matched` (historical compatibility control):** historical routes for all 7 languages on the **exact common clean row set `N_clean`** (`7,325` historical-route rows + clean `sw/xh/yo` intersection).
   - **Arm `M-matched` (candidate MIT):** candidate MIT routes for `sw/xh/yo` + historical routes for the other 4 languages on the **exact same `N_clean` rows**.
   - *(Only if `> 5%` of `sw/xh/yo` rows still remain fail-closed after CPU triage)*: add **`H-full`** (historical routes on all `11,412` rows) so **`H-full` vs `H-matched`** isolates the *data-drop cost* while **`M-matched` vs `H-matched`** isolates the *pure relabeling effect*.
3. **Adjudication gate (non-inferiority, not superiority):**
   - Evaluate `sw/xh/yo` intelligibility and validated phonetic-contrast cells (reporting both **target recall and twin false alarm**, marking unvalidated cells `INCONCLUSIVE`), plus 4-language retention (`cs/en/hi/it`) and EOS cap/tail guard.
   - Require `0` silent fallbacks, complete per-row provenance receipts, and non-inferiority of `M-matched` vs `H-matched` within pre-registered margins. Do **not** claim acoustic superiority or an "all-MIT model" from this test.

---

## 5. One Concrete Cumulative Track C Block Returning to Core UPB Research

Once the EOS/MIT decision yields a single frozen, clean Track S anchor (**`G1.x-anchor`**) and a calibrated STIT measurement stack, return directly to UPB's binding objective (shared, controllable, compositional phonetic representations learned from few languages, with no extra inference-time modules and no per-language models):

### Proposed Block: **2×2 Factorial Phonetic Composition, Cross-Speaker Reuse, and Minimal Sequential Acquisition on `G1.x-anchor`**
Select **one** segmental-identity × modifier axis already supported by **calibrated STIT probes (validated target recall + twin false alarm)** in the 7-language pool (e.g., voicing/aspiration/nasalization/tone/length depending on which cell is already probe-validated—do not use an unvalidated cell).

1. **Stage C1 — Held-out zero-shot composition & cross-speaker reuse baseline (generation-only):**
   - Test held-out `(segment, modifier)` combinations on `G1.x-anchor` across both **donor-language speakers** and **cross-lingual host speakers**.
   - Report paired target recall, twin false alarm, alignment coverage, missing-sample bounds, and explicit donor vs host recall (enforcing that a smaller donor-host gap from worse donor recall is a FAIL, not voice independence).
2. **Stage C2 — Identifiable 2×2 causal-patching audit (reusing EMA/causal tooling):**
   - Unlike A1's unidentifiable boundary type-swap, run a balanced **2×2 factorial representation swap** across two base segments `{S1, S2}` and two modifier states `{M1, M2}` holding speaker fixed (`(S1,M1) -> (S1,M2)` and `(S2,M1) -> (S2,M2)`).
   - Success criterion for compositional factorization: swapping `M` produces a directed target-probe shift in `M` with twin false alarm controlled *without* collapsing `S` identity (and vice versa). This cleanly separates true factorized composition from diffuse causal activity.
3. **Stage C3 — Minimal-budget sequential acquisition + compositional transfer test (only on a verified weak held-out cell):**
   - Using the shared backbone + balanced replay (`acquire3` / ordinary flow-matching objective, matched against a replay-only control), acquire a missing modifier capability from a **small, measured real-speech budget** on subset `A` (donor language `L1`).
   - Measure three simultaneous criteria: (i) **acquisition** on `(A, M)` (recall ↑, twin FA controlled), (ii) **retention** across the other 6 languages + EOS cap/tail guard, and (iii) **zero-shot compositional transfer** to held-out base segments `B` and cross-lingual host speakers `L2`.

This block is strictly cumulative: it builds on the cleaned Track S anchor, reuses STIT and causal-suite infrastructure, keeps Track S promotion decoupled from Track C zero-shot success, and directly tests UPB's core scientific hypothesis.

---

## Decision Tree

```text
START (Hold C0/P1 and G1.1-MIT training)
 │
 ├─[1] Run Block 2.1: Calibrate STIT VAD + aligner on 20-item gold audit
 │      ├─ FAIL gate ──► STOP automated pause/rate claims (INCONCLUSIVE);
 │      │                fix STIT detector first; triage EOS via cap/logits + manual check.
 │      └─ PASS gate ──► Run Block 2.2 (127×2 panel) + 2.3 (P-trim/P-swap) + 2.4 (target-tail CPU)
 │
 ├─[2] EOS / Prosody Branch (Track S)
 │      ├─ P-trim/P-swap cuts caps & >1.5s tails >= 70%
 │      │    └─► Adopt prompt-hygiene fix; SKIP EOS retraining; check if A0/A1 > G1 holds
 │      │        (if A1 ≈ A0, retire A1 boundary sidecar).
 │      ├─ Caps/tails persist on clean prompts & post-speech is silence/noise (EOS < -1)
 │      │    └─► Run matched C0 vs P1 (single EOS/target-tail axis, <= 16 GPU-h, no sidecar).
 │      │        ├─ Passes EOS + truncation + retention gates ──► Promote P1 as G1.x-anchor.
 │      │        └─ Fails gate ──► Keep G1/A0 anchor; diagnose EOS objective before retry.
 │      └─ Post-speech is babble/hallucinated speech
 │           └─► Do NOT run EOS-head P1; diagnose text-audio alignment stability.
 │
 ├─[3] Separate G1.1 MIT Branch (Orthogonal, no prosody/EOS edits)
 │      ├─ CPU: finish table/license review + triage 623 fail-closed sw/xh/yo rows + IPA contrast diff
 │      └─ GPU: matched common-row H-matched vs M-matched (+ H-full only if >5% rows excluded)
 │           ├─ Passes sw/xh/yo + 4-lang non-inferiority & zero-fallback ──► Candidate MIT route validated.
 │           └─ Fails ──► Keep historical routes; fix specific sw/xh/yo table/contrast defects.
 │
 └─[4] Return to Core UPB (Track C on frozen G1.x-anchor)
        └─► Run 2×2 Factorial Composition + Causal Patching + Minimal Sequential Acquisition block.
```

---

## Classification Summary of Key Conclusions

- **`MEASURED`**:
  - Real `19.2 s` cap rows exist: seed 29 `10/127`, seed 47 `8/127`; EOS trace never crossed `-1`.
  - On `cs 103609`, G1 hits the `19.20 s` cap (`14.84 s` trailing), and non-capped A0/A1 still show `6.22 s` and `5.80 s` energy-low trailing spans (over 54% of total duration).
  - A1 typed boundary channels are causally active on changed rows in the EMA causal suite.
  - In the MIT CPU audit, `623 / 4,087` (`15.24%`) of the MIT-table language rows are fail-closed (`612` unsafe, `9` transform-nonidentity, `2` Yoruba alignment failures), vs `3,464` candidate-clean and `7,325` non-MIT-table rows.
- **`NEGATIVE-for-tested-form`**:
  - A1's typed boundary sidecar failed directed boundary relocation in the EMA causal suite.
  - Lowering the `-1` EOS threshold is unsupported on current evidence.
  - Training G1.1-MIT directly on the current fail-closed split against G1-original is confounded by non-random 15.24% row loss in `sw/xh/yo`.
- **`INCONCLUSIVE`**:
  - Whether A0/A1 genuinely outperform G1 on rhythm, pauses, implicit prosody, or global speaking rate (`n = 3`, single unblinded listener, uncalibrated 20 ms energy heuristic, inconsistent Italian duration signs).
  - Whether A1 has any advantage over A0.
  - EMA boundary type-swap identifiability.
  - Whether `C0` vs `P1` training is justified before Block 2 runs.
  - Acoustic non-inferiority and licensing status of the candidate MIT frontend.
- **`HYPOTHESIS`**:
  - Prompt leading silence / short active duration (`cs 103609`: `2.20 s` leading, `1.90 s` active) drives part or all of the EOS runaway.
  - Synthesized floor noise/breaths mask real internal pauses in the 20 ms energy heuristic (versus genuine model pause collapse).
  - Training-pool target trailing silences bias the EOS head toward late/non-firing.
  - Subtle local timing/F0 differences explain the single-listener preference on Italian.

---

## What Remains Unverified

1. **No source code, training/inference configs, or `C0`/`P1` pre-registration documents** were inlined; this review covers only the evidence provided in the prompt.
2. **Full 127-row × 2-seed distributions** for G1, A0, and A1: seed-29 vs seed-47 cap-row overlap, per-language cap breakdown, non-capped long-tail rate (`> 1.5 s`), EOS logit margins during active speech vs post-speech, and whether A0/A1 differ from G1 across the panel.
3. **Acoustic content of trailing audio and generated utterances**: whether trailing spans on cap/long-tail rows are silence, room noise, breathing, or babble/looping speech; and whether generated utterances match reference word counts (ASR/forced alignment).
4. **Calibrated VAD/alignment accuracy** on synthesized vs human audio (floor-noise masking vs true pause collapse).
5. **Exact difference between G1-original and A0** (why A0 differed from G1 on `cs 103609` and in single-listener listening despite having no typed boundary sidecar).
6. **Training-pool target/prompt silence distributions** across the 11,412 rows by language and corpus.
7. **Per-language breakdown and phonetic-contrast impact** of the `612` unsafe, `9` transform-nonidentity, and `2` Yoruba alignment-failure rows in the MIT CPU audit, plus independent table-lineage, implementation, and component-level license review.
8. **Blinded multi-item human listening** (even a small 12–20 item check) to separate genuine prosodic gains from unblinded `n = 3` expectation effects.
