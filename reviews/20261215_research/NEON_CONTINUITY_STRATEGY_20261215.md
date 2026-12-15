Confirmed: I can see the `END OF INPUT` marker and all **3** inlined files (`HISTORICAL_CONTINUITY_RECOVERY`, `FINDINGS`, `NEXT_CYCLE`). This is a read-only scientific review; no files were edited, no commands were executed, and no owner authorization is granted.

---

### 1. Reconciliation of Legacy `UPB-7` vs. Current `G1` and Audit of Dispositions

#### Generation-0 `UPB-7` vs. Current `G1`
- **Measured historical fact (distinct populations and roles):**
  - **Legacy `UPB-7`** (generation-0, bundle `2c2082d713a2`, 4,000 steps, 3,071 rows) covered seven European languages (`de, es, fr, it, nl, pl, pt`). It established that a feature encoder could replace a lookup table without material paired PER loss on the legacy calibrated panel, while its apparent unknown-language gain was a stopping/length artifact rather than new-phone acquisition.
  - **Current `G1`** (research anchors `W2-HYBRID`, `W2-HYBRID-P2`, `W2-FLAT`, 8,000 steps; `G1` staged as preview `v0.2.0-preview.1`) covers seven typologically broader languages (`cs, en, hi, it, sw, xh, yo`). Only `it` overlaps.
  - **"French added to UPB7" is therefore an invalid conflation:** French was already *inside* legacy `UPB-7`; `FS0/FR1/FP1/FR3` and `FX3/FX3b` are **continuations from G1** targeting French as an unseen language.
- **Lineage hygiene gap to close before preregistration:** `HISTORICAL_CONTINUITY_RECOVERY` uses `G1` while `NEXT_CYCLE` uses `W2-HYBRID` (step 8,000, EMA vs. raw). The continuity table should pin the exact parent checkpoint SHA-256 and weight basis (EMA vs. raw) for every run so `G1` and `W2-HYBRID` cannot drift across tables.

#### Verification of Artifact Dispositions (Preventing Over-Promotion)
Overall, `HISTORICAL_CONTINUITY_RECOVERY` is well-disciplined and does not promote any checkpoint to a release candidate. However, **five specific tightenings** are required so no artifact is implicitly over-claimed:

1. **French `FS0/FR1/FP1/FR3` and `FX3/FX3b`:**
   - *Tightening required:* `HISTORICAL_CONTINUITY_RECOVERY` labels `FX3/FX3b` a **"MEASURED curve"** while acknowledging historical freshness/readout-contract defects and missing parent-retention tables. Under UPB rules, numbers from a readout with contract/freshness defects are **PROVISIONAL / REQUIRES RE-EVALUATION**, not unqualified `MEASURED`.
   - *Additional qualifiers from `FINDINGS`:* The 1h French numbers (`0.135–0.146` at 500 steps; worse at 1k: `0.157–0.196`) were read on **RAW weights at constant LR** without running the anchor through the identical generation path. Moreover, generated PER *below* the real-speech floor (`0.103–0.146` vs. `0.178` real floor) is explicitly flagged in `FINDINGS` (ZS1) as **not sufficient evidence of success** (it can reflect recognizer preference for slow/hyper-canonical synthetic speech or alignment survivorship).
2. **Kabyle `K0/K0b`, `K0L/K0Lb`, `K0X/K0Xb`:**
   - *Disposition verified as appropriately bounded (`MEASURED, PARTIAL` for `K0/K0L`; `INCONCLUSIVE` for `K0X`).* The 2026-12-13 correction on `K0L/K0Lb` (seed 2 fails the registered plain-`k` minimum `44/73` vs. `45`, and `d' = 1.69` does not beat all contrast arms) is accurately reflected.
   - *Keep explicit:* `K0L/K0Lb` counts are **RAW weights**, **exploratory greedy decode** for base identity, and unverified by listening; `q` recall suffers from recognizer fragility on codec/generated audio (instrument limit, not yet separated from model limit).
3. **Tamil `B9/B11` and `TAE2`:**
   - *Dispositions verified (`INCONCLUSIVE` for `B11`; `NOT VALIDATED` / diagnostic-only for `TAE2`).*
   - *Architectural boundary to state explicitly:* `B11` is a **LoRA adapter** (`ta_lora4000_B11`) on an earlier staging base, not a G1 full-backbone plain-supervision continuation. Under the binding UPB objective (one shared backbone, no per-language adapters/models), `B11` is reusable strictly as a **diagnostic reference** for short-item/EOS failure modes, never as a matched G1 control or continuation parent.
4. **Suspended lines & core-lane held-out `q`:**
   - *Tightening required:* `HISTORICAL_CONTINUITY_RECOVERY` calls held-out `q → k` "a negative result for that tested mechanism." Per the 2026-12-13 correction in `FINDINGS`, uvular place had **no trained host** (only 13 pretraining rows carried `q`), so that run tested **extrapolation to an untrained feature value**, not **composition of trained feature values**. Keep that distinction sharp so core-lane composition is not prematurely declared negative.
5. **Out-of-bundle `A0/A1` reference:**
   - `HISTORICAL_CONTINUITY_RECOVERY` cites "A0/A1's perceptual improvement" and proposes pairing `A0/A1/G1`, but `A0/A1` are neither defined nor audited in `FINDINGS` or `NEXT_CYCLE`. Flag `A0/A1` as **UNVERIFIED / OUT OF BUNDLE** until their checkpoint hashes, provenance, and listening/perceptual protocols are verified; do not make primary experimental gates depend on them.

---

### 2. Ranking of Cheapest Next Strategies for Adding a Language or Phonetic Feature

The binding UPB objective requires one shared, controllable, compositional backbone learned from few representative languages. Evaluating strategies **(a)**, **(b)**, and **(c)** against all five mechanistic dimensions yields the following ranking for the **next** action:

#### Rank 1 — **(a) Plain-Supervision Continuation from Existing `G1` (`W2-HYBRID`) Anchor with Balanced Replay** *(cheapest immediate path for adding a language or seen-feature capability, contingent on fixing EOS/EMA first)*
- **Evidence basis (MEASURED within scope):** 500–2,000 steps (~0.25–0.45 GPU-h) already move French (`FS0/FX3`) and seen Kabyle contrasts (`K0L/K0Lb`, `PXZS1–4`) without degrading calibrated parent PER (`cs, en, it, sw`), and without the twin-margin objective that destroyed plain twins (`h, k`).
- **Prompt-contract history:** Historical Mixed23/Tamil replay failures were confounded by prompt-contract contamination. Clean replay eliminated one failure mechanism, but did **not** eliminate Kabyle stopping regression or Tamil short-item no-phone failures (`6/620`). Continuation is valid only under strict prompt-tail and target-tail parity between donor and replay pools.
- **EOS/stopping:** Regresses in *every* tested continuation (`6–22/188` parent caps in Kabyle, `32/188` in 3h French). M2b forensics (`63/66` capped parent rows = `SILENT TAIL`, `3` `STALL`, `0` `BABBLE`) plus parent causal evidence (prompt level and target trailing silence drive caps) point to a **stop-head / inference-rate bound**, not alignment collapse—and stop behavior shifts even when the stop head does not move.
- **Replay & exposure:** Replay preserves calibrated parent PER and stabilizes sequential retention (`AR` / rehearsal), whereas over-exposure at constant LR degrades the target language (French worsens from 500→1k and 2k→4k in `FX3/FX3b`) and worsens stopping.
- **Raw vs. EMA:** A critical unresolved confounder. `K0L/K0Lb`, `FX3`, and `PXZS1–4` primary tables use **RAW** weights because EMA stops later, yet `W2-HYBRID` is forked from **EMA** and `PXZS1–4` EMA at 2k actually shows *higher* held-out `zˤ` joint counts (`78–83` vs. raw `70–86`). Until EMA vs. raw stopping is separated from phonetic quality, continuation cost cannot be truthfully accounted.
- **Acquisition vs. Access vs. Composition:**
  - *Acquisition (donor voices, seen phones):* Cheapest and demonstrated for partial-to-strong seen acquisition.
  - *Access (cross-voice / host-voice reuse):* **INCONCLUSIVE / PARTIAL** (`q` recall `0.61–0.79` donor voices vs. `0.26–0.47` host voices; `zˤ` `0.63` vs. `0.42`; voice-shift probe validity unbounded). Mono-language continuation risks binding new capabilities to donor speaker/language conditioning.
  - *Composition:* Plain continuation achieves provisional held-out `zˤ` composition on `W2-HYBRID` (`PXZS1–4`), but collapses above strength `1.0`, fails extrapolation (`q → k`), and cannot erase the anchor's underlying host confounding.

#### Rank 2 — **(b) Selective / Host- & Tail-Balanced Continuation** *(cheapest targeted test for compositionality and EOS hygiene; NOT justified as a default generic recipe)*
- **Crucial distinction between two forms of "selection":**
  - *Generic context-type coverage selection:* **No replicated model gain** (French 1h: `+25%` CPU context coverage produced `-0.020` and `+0.001` PER across two seeds). Do not adopt as a default.
  - *Phonetic host-balancing + silence/tail hygiene:* **High-value untested hypothesis** (`I9-bal` in `PLAN.md` 13.9). Because `PXZS1–4` show the encoder is nearly invariant across seeds while the backbone collapses the held-out host above strength `1.0`, balancing trained hosts (e.g., across emphatic hosts) and filtering silent-tail outliers is far cheaper (~6–7 GPU-h) than retraining an anchor and directly tests whether data balance fixes both **composition** (host stability) and **EOS** (`SILENT TAIL`).
- **Ceiling:** Single-language selection cannot create multi-language host diversity for features that only occur on one host class within that donor language, nor can it fix anchor-level consonant confounding retroactively if the backbone already locked in single-host shortcuts.

#### Rank 3 — **(c) New Anchor from the English Foundation with Representative Languages** *(NOT the next automatic step; strategically required ONLY if (a) and (b) hit an anchor-level ceiling)*
- **Why last *now*:** Anchor-scale training (8,000+ steps, full dataset-reproducibility contract, re-baselining all panels) is 10× more expensive than auditing existing checkpoints and running one short continuation titration. Running (c) before diagnosing why continuations suffer `SILENT TAIL` caps, EMA lag, and exposure collapse risks paying anchor cost only to reproduce the same recipe defects.
- **Why it remains binding long-term (strategic trigger):** The 2026-12-13 text audit **VERIFIED** that in `G1`'s design, every consonant feature pair is dominated by one phone (**effective hosts `1.0–1.8`; zero valid held-out consonant cells**, vs. `20` valid vowel cells). If Block R0 + conditional Block T1 show that (i) backbone host-confounding cannot be undone by balanced continuation, (ii) sequential acquisition (`A→B`) cannot retain capabilities without full rehearsal, or (iii) cross-voice access fails even under clean prompts, then a **small, phonetically representative, host-balanced anchor** becomes the only route consistent with UPB's universal objective.

---

### 3. Proposed Generation-Only / CPU Block Before Any New Training (`Block R0`)

**Principle:** Zero new training; no repetition of completed runs for cleaner tables. Resolve the exact evaluator, calibrated-identity, EMA-vs-raw, EOS-forensics, and causal-sufficiency gaps on saved checkpoints first.

#### Structure (Three Tight Sub-Blocks)

| Sub-block | Compute | Saved Artifacts Reused | What It Resolves |
|---|---|---|---|
| **R0.1 — Calibrated Re-scoring, Codec Gate & Probe P2** | **CPU only** (`$STAGE/cpu.sh`) | Existing audio + weights: `PXZS1–4`, `PFZS1–4` (as available), `PYZS1–2`, `K0L/K0Lb`, `W2-HYBRID`, `W2-FLAT`, `W2-HYBRID-P2`, twin-term seeds 1–3, real speech | 1. Re-score all existing Kabyle/C1 audio with calibrated one-against-rest rules (`identity_calib.py`) replacing exploratory greedy decode.<br>2. Produce the 3 missing C1 audit artifacts: paired token-level McNemar tables vs. parent (`s`, `z`), parent `plain-k judged q` count (G3), and **real-speech + codec round-trip validity gate** for every recognizer/acoustic metric (`zˤ, sˤ, q, ħ`, FR PER).<br>3. Run **Probe P2** (`encoder_context_probe.py`) to localize base collapse (encoder vs. backbone). |
| **R0.2 — Matched Continuation, EMA-vs-RAW & Stratified EOS Audit** | **Generation-only GPU + CPU scoring** | Matched G1 (`W2-HYBRID`) family:<br>• Parent `W2-HYBRID` (EMA + raw if saved)<br>• French `FX3`, `FX3b` at **0.5k, 2k, 4k** (RAW & EMA)<br>• Kabyle `K0L/K0Lb` (2k) & `K0X/K0Xb` (4k) (RAW & EMA)<br>*Separate non-matched diagnostic appendix:* `B11` + `TAE2` (reuse verified audio where hashes match) | Re-evaluates French curve, Kabyle 2k→4k consolidation, parent retention, and RAW-vs-EMA stopping on the **exact same inference path and repaired evaluator**, eliminating historical contract/freshness defects. |
| **R0.3 — Auditable `M000`, Plain-`z` Injection & Cross-Voice Probe** | **Generation-only GPU + CPU scoring** | Existing `PXZS1–4` (2k) + `W2-HYBRID` parent | 1. Re-generate `M000` (strength 0) while **retaining derived weight hashes through audit** (fixes "UNVERIFIED BY DESIGN" lane effect `L`).<br>2. **Plain-`z` modifier injection** on non-emphatic sentences (24 twins + 111-token injection panel) to test causal sufficiency outside emphatic contexts and separate plain-`z` centroid shift from sentence-level context leakage.<br>3. Paired **donor-voice vs. host-voice** prompts on identical texts (scored with codec-valid acoustic shift; recognizer counts tagged EXPLORATORY until voice-shift probe calibration passes). |

#### Matched Controls & Strata (R0.2)
- **Matched parent control:** `W2-HYBRID` EMA (and raw, if archived) generated through the *identical* pinned runner and evaluator as every continuation checkpoint.
- **Real-speech + codec round-trip control:** Same panels passed through the codec round trip to anchor recognizer ceilings/floors and detect instrument artifacts.
- **Required strata (every table reported overall and by stratum):**
  1. **Language:** all 7 G1 parent languages on `panel_test8` (verdicts restricted to calibrated `cs, en, it, sw`; `hi, xh, yo` reported as `INCONCLUSIVE` / descriptive until calibrated), plus French and Kabyle target panels.
  2. **Utterance length:** short / medium / long tertiles (catches `B11`-type short-item no-phone/truncation collapse).
  3. **Prompt-tail bucket:** clean/abrupt prompt ending vs. trailing-silence/low-energy prompt tail.
  4. **Target-tail bucket:** short vs. long reference trailing silence.

#### Primary Outcomes (Reported Separately — Never Collapsed)
1. **EOS / Stopping & Prosody decomposition:** Frame-cap rate; M2b STIT classes (`SILENT TAIL`, `STALL`, `BABBLE`); premature truncation / no-phone rate; active speech duration ratio vs. reference; internal pause duration; trailing silence duration; EOS latency.
2. **Parent Retention:** Paired per-language PER delta vs. `W2-HYBRID` EMA with item/speaker bootstrap 95% CIs, alignment coverage, and missing-sample bounds.
3. **Target Capability:**
   - *French:* Paired PER vs. parent **and** vs. codec-round-tripped real speech, alongside speaking-rate/active-duration ratio (prevents calling slow-speech recognizer bias "acquisition").
   - *Kabyle:* Calibrated one-against-rest `zˤ` joint (marked AND base), calibrated `q` identity + codec-valid acoustic place metric, and paired McNemar plain-twin preservation (`z, s, k, h`).
4. **RAW vs. EMA Paired Delta** on every metric above.

#### Pre-Specified Failure Interpretations
- **Instrument failure (blocks model claims):** Any contrast whose recognizer/probe fails the R0.1 real-speech or codec round-trip gate (e.g., `q` recall collapses on codec-round-tripped real speech while acoustic measures stay intact, or French PER drops below real speech via speaking-rate distortion / alignment drop) → classify **INCONCLUSIVE (instrument failure)**; do not infer model failure or success.
- **EMA-only stopping regression:** EMA matches/beats RAW on active-speech PER and phonetic identity while failing ONLY via `SILENT TAIL` caps → stop-head / EMA-lag / inference-threshold mismatch, **not** backbone forgetting.
- **Tail-bucket localization:** `SILENT TAIL` caps concentrate in noisy/long prompt-tail or target-tail buckets while clean-tail prompts stay near parent cap rates → donor/replay silence-contract mismatch (fixable by data/prompt hygiene + EOS supervision).
- **Exposure/forgetting collapse:** French 2k→4k (or Kabyle 2k→4k) degrades on *both* RAW and EMA with rising `STALL`/content errors or calibrated parent PER > `+0.05` → continuation schedule/replay failure (LR overshoot or insufficient replay share).
- **Context-bound composition (R0.3):** Plain-`z` injection in non-emphatic sentences fails to produce marked+`z` near the held-out rate, or plain-`z` negative control still shifts strongly even without emphatics in the sentence → weakens the host-independent modifier-control claim.

#### Conservative GPU-Hour Estimate (Block R0)
Using `NEXT_CYCLE`'s measured ~`0.07–0.20` GPU-h per panel generation (conservatively budgeted at **0.15–0.20 GPU-h/panel**):
- **R0.1 (CPU only):** `0.0` GPU-h.
- **R0.2:**
  - *Lean priority grid* (reusing hash-verified existing generations; `W2-HYBRID` EMA + `FX3/FX3b` at 0.5k, 4k + `K0L/K0Lb/K0X/K0Xb` at 2k, 4k, raw & EMA on `panel_test8` + target panel; `B11/TAE2` existing audio): ~20–24 new panel-gens = **3.5–4.5 GPU-h**.
  - *Full worst-case grid from scratch* (including `FX3/FX3b` 2k and fresh `B11/TAE2` stratified regen): ~44–48 panel-gens = **7.5–9.5 GPU-h**.
- **R0.3 (`PXZS1–4` + parent × auditable `M000` + plain-`z` injection + cross-voice pair):** 12–15 panel-gens = **1.8–2.5 GPU-h**.
- **Total Block R0:** **~5.5–7.0 GPU-h (lean, reusing verified audio)**; **~9.5–12.0 GPU-h (conservative worst-case ceiling from scratch)**. Zero training GPU-hours.

---

### 4. Conditional Short Training Block (`Block T1` — At Most One, Separate from `G1.1 MIT` and Release)

#### Trigger Gate (When T1 Runs vs. Does Not Run)
- **Do NOT run T1** if R0 shows: (a) calibrated instrument failure on the target contrasts (repair evaluator first); (b) existing EMA checkpoints already pass calibrated retention and stratified EOS gates; or (c) calibrated parent PER degrades severely (`> +0.05` CI above 0) even at 500–1k clean-tail steps (escalate to replay/anchor architecture design).
- **Run T1 ONLY IF** R0 confirms that plain continuations (`K0L/K0X`, `PXZS`) preserve calibrated parent PER on clean speech while exhibiting genuine, non-instrument **host-fragility / base collapse** and/or **tail-driven EOS (`SILENT TAIL`) regression**.

#### Design (Clean 2-Arm Matched Continuation Test — Zero New Frontend, Zero New Labels, Pinned Revision-6 Trainer)
- **Scope separation:** Strictly a **Track C / Track S diagnostic research block** on the existing G1 manifests and pinned revision-6 trainer (`--twin-weight 0`, `--scope joint`). Independent of `G1.1 MIT` frontend migration and **not** a release candidate.
- **Parent:** `W2-HYBRID` EMA step 8,000 (SHA-256 pinned).
- **Donor subset (Kabyle, existing manifest, exact `PXZS` 1,218-row `{zˤ, sˤ}` exclusion so seen acquisition AND held-out composition are tested simultaneously without adding extra runs):**
  - **Arm `T1-BASE` (Strategy a control + tail hygiene):** Random donor draw (`max-donor-rows 3000`) from the existing Kabyle manifest after applying a deterministic **STIT silence/tail filter** (dropping extreme trailing-silence outliers using already-computed audio duration/energy stats; zero new labels) to match parent prompt/target tail distributions.
  - **Arm `T1-BAL` (Strategy b test — host-balanced + tail hygiene):** Identical parent, tail filter, replay pool, step count, and pinned trainer flags as `T1-BASE`, changing **only** donor row sampling weights to **equalize effective host counts** across trained emphatic hosts (`ðˤ, tˤ, rˤ`), `q`, and plain controls (capped per speaker/utterance to prevent 4k-style memorization).
  - *Note on attribution:* `T1-BAL` vs. `T1-BASE` cleanly isolates **host-balanced selection** (single factor). `T1-BASE` vs. historical `PXZS1–4` evaluates **tail-hygiene (+ existing anchor-EOS weight if enabled in rev 6)** as a stated bundle.
- **Replay:** Existing 7-language G1 replay manifest (`max-replay-rows 3000`, 50/50 donor/replay mix, same tail hygiene check on replay).
- **Seeds & Checkpoints:** **2 seeds** (`20261209`, `20261210` matching `PXZS1/2` and `K0L/K0Lb`); **2,000 steps**; checkpoints saved at **500, 1,000, 2,000** (evaluate **EMA primary** and **RAW secondary** at 1k & 2k; strength sweep `0, 1.0, 1.25, 1.5` at 2k with derived weights retained through audit).
- **Estimated cost:** 4 runs × ~0.45 h training (`~1.8` GPU-h) + ~24–28 panel-gens (`~4.0–5.0` GPU-h) + 6-step smoke (`~0.1` GPU-h) = **~6.0–7.0 GPU-h total**.

#### Fail-Closed Retention, EOS & Acquisition Gates (Primary on EMA; RAW Reported Beside)
- **G0 (Integrity & Coverage):** Verified SHA-256s; exact `1,218`-row exclusion logged; ≥90% token scoring coverage; auditable `M000` weights preserved.
- **G1 (EOS / Stopping):** On `panel_test8` and Kabyle `zˤ` panel, cap rate ≤ parent + 3 pp (and ≤ `8/146` on Kabyle), one-sided McNemar test of `SILENT TAIL` increase vs. parent non-significant (`p > 0.05`), short-stratum no-phone/truncation rate ≤ `1%`, active-speech duration ratio within `[0.85, 1.15]` of parent.
- **G2 (Parent & Plain-Twin Preservation):** Zero calibrated parent language (`cs, en, it, sw`) degraded by `> +0.03` paired PER (95% CI upper bound `< +0.05`); plain `z` and `s` calibrated identity satisfy the amended parent-referenced McNemar gate with leakage ≤ `5/24` (`z`) and ≤ `4/45` (`s`).
- **G3 (Seen Acquisition):** Seen `q` (if R0 codec gate passes; otherwise verified seen emphatic host cell) meets calibrated acquisition bar with plain-`k` false alarm ≤ parent + 1.

#### Decision Tree
1. **`T1-BAL` passes G0–G3 on EMA AND outperforms `T1-BASE` in both seeds on calibrated held-out `zˤ` joint identity at strength 1.0 or base preservation at strength 1.25 (≥ +15 tokens or preventing base collapse):** Adopt host/tail-balanced continuation (Strategy b) for Track C/S; add seed 3 + cross-voice access check before any consolidation proposal.
2. **`T1-BASE` passes G0–G3 on EMA, and `T1-BAL` shows no consistent advantage (< 15 tokens or split seeds):** Retain clean-tail plain continuation (Strategy a) for Track S language additions; for Track C, single-language host balancing is insufficient—escalate to either an explicit backbone invariance objective (`I9`) or a multi-language host-diverse anchor (Strategy c).
3. **Both arms pass G2–G3 on RAW but FAIL G1 (EOS) on EMA:** Isolates EMA stopping lag / stop-head drift as the binding mechanism; run NC1 §4.1–4.3 (STIT completion-control set + stop-head refit or EOS supervision), **not** more donor sampling or a fresh anchor.
4. **Both arms FAIL G2 (calibrated parent retention) or fail G3 without breaking G1:** Continuation from G1 has hit an anchor/replay structural ceiling; justifies preregistering a minimal, host-balanced representative-language anchor design (Strategy c).

---

### 5. Recovery of Open Scientific Hypotheses, Evidence Status, and Cheapest Falsifiers

| Domain & Hypothesis | Current Evidence Status | Next Cheapest Falsifier |
|---|---|---|
| **H1.1 (Feature Composition — Modifier on seen base):** Hybrid plain supervision composes held-out pharyngealized sibilants (`zˤ, sˤ`) with intact base identity and beats a flat encoder. | **MEASURED (narrow scope)** for marking of `zˤ` on twin-term hybrid (3 seeds, 2 parents); **PROVISIONAL** for plain-supervision `PXZS1–4` joint marking+base (exploratory greedy decode, unaudited `L`); **INCONCLUSIVE / UNVALIDATED** for `sˤ` (probe failed real-speech calibration), for hybrid vs. flat under plain supervision (`PFZS` calibrated re-scoring pending), and for fast non-spreading segments (stops). | **R0.1 (0 GPU-h CPU):** Calibrated one-against-rest re-scoring + codec gate on existing `PXZS1–4`, `PFZS1–4`, `PYZS1–2`, plus **R0.3** auditable `M000` and plain-`z` injection (~1.5 GPU-h). |
| **H1.2 (Feature Composition — Cause of base collapse > 1.0 strength):** Collapse of held-out `zˤ` above strength `1.0` is driven by backbone host confounding / dominant-host pull rather than encoder dilution. | **UNVALIDATED (HYPOTHESIS)** for causal mechanism; phenomenon (base collapse at 1.25–1.5, encoder near-invariance across seeds, `1.75×` modifier-to-core norm ratio) is **MEASURED**. | **R0.1 Probe P2 (0 GPU-h CPU)** on existing checkpoints (separates encoder vs. backbone); if backbone-localized, **T1-BAL vs. T1-BASE** (~6–7 GPU-h). |
| **H1.3 (Feature Composition — Core-lane recombination):** The backbone/encoder can compose unseen core-lane feature combinations (place/manner/voicing) when every component feature value has multiple trained hosts. | **UNVALIDATED** for true composition. Held-out `q → k` is **NEGATIVE FOR THE TESTED FORM OF EXTRAPOLATION** (uvular place had no trained host; seen `q` reference also fragile under recognizer/codec). | **CPU + ~0.5 GPU-h:** (a) Cross-model encoder-output patch (`NC1` §3: seen-arm `q` vector into held-out backbone) + codec-valid acoustic place check; (b) test composition on G1's **20 verified valid held-out vowel cells** (which actually have multi-host feature coverage) before designing new consonant anchors. |
| **H1.4 (Retention / Consolidation — Plain vs. contrastive sequential learning):** Plain supervision + rehearsal avoids plain-twin destruction and retains capability A across sequential `A→B` acquisition. | **NEGATIVE FOR THE TESTED FORM** for rev-5 unanchored twin term (destroyed plain `h, k`); **MEASURED (PARTIAL)** for `A→B` order effect (2 seeds, though capability B's `ħ|h` probe failed calibration); **INCONCLUSIVE** on whether plain supervision matches a fixed twin term at equal steps. | **CPU (0 GPU-h):** Calibrated re-scoring of existing `K0L/K0Lb`, `A→B`/`B→A`/`AR`, and rev-6 stage-2 audio; no new sequential run until a second capability has a calibrated, codec-valid identity probe. |
| **H2.1 (Language Selection — Multi-host feature coverage):** Balanced multi-host coverage of feature-value pairs/triples across few representative languages is a necessary condition for host-independent composition. | **UNVALIDATED (HYPOTHESIS)** causally; rests on a **VERIFIED** structural count on G1 texts (effective hosts per consonant feature pair = `1.0–1.8`; `0` valid held-out consonant cells). | **CPU (0 GPU-h):** Stratify existing verified `ZS1` 23-language audio (restricted to the 15 passing-floor languages) by the verified absent-pair table to test whether multi-host covered unseen phones outperform single-host/absent-pair phones. |
| **H2.2 (Language Selection — Context-type coverage vs. host-balanced selection):** Selecting donor subsets by context-type coverage improves low-budget continuation. | **INCONCLUSIVE / NO ADVANTAGE SHOWN** (French 1h: `+25%` context coverage gave `-0.020` and `+0.001` across 2 seeds; raw weights, underpowered). | **CPU (0 GPU-h):** Re-score existing `FS0/FR1/FP1/FR3` audio with calibrated/duration-controlled metrics; pivot any future selection test to **host balancing** (`T1-BAL`). |
| **H3.1 (Zero-Shot Generalization — Unseen languages):** Shared phonetic representations yield genuine zero-shot phone realization on unseen languages (23-language `ZS1`). | **INCONCLUSIVE** (`ZS1` generation contract verified, but free-CTC readout is `PARTIAL`—15/23 floors pass, `lg` floor broken, no paired CIs/twin false alarms, uncontrolled prompts). Gen-0 `UPB-7` unseen-language gain was **NEGATIVE FOR THE TESTED FORM** (length/stopping artifact). | **CPU (0 GPU-h):** Re-analyze existing verified `ZS1` audio on the 15 passing-floor languages with paired CIs, alignment coverage, speaking-rate checks, and codec-round-tripped real-speech baselines. |
| **H3.2 (Zero-Shot Generalization — Cross-voice access):** Acquired capabilities transfer cleanly from donor-language voices to host-language speaker prompts. | **INCONCLUSIVE** (descriptive recall drops `0.61–0.79 → 0.26–0.47` on `q`, `0.63 → 0.42` on `zˤ`, but probe validity under speaker shift is uncalibrated on real speech; A3/A4 invariance loss was **NEGATIVE FOR THE TESTED FORM**). | **CPU first, then R0.3 (~0.5–1.0 GPU-h):** Calibrate acoustic/probe invariance across real-speech speaker shifts on CPU, then run paired donor-vs-host prompt generation on existing `K0L/K0Lb` & `PXZS1–4` checkpoints. |
| **H4.1 (Causal Phonetic Control — Local modifier necessity & sufficiency):** The pharyngeal modifier direction is locally necessary and sufficient for marking on plain-supervision checkpoints without context dependence. | **MEASURED (scope-limited)** on twin-term hybrid (marking probe only, not identity); **UNVERIFIED BY DESIGN** for `PXZS1–4` necessity (`M000` weights deleted) and **UNVALIDATED** for plain-`z` sufficiency on `PXZS1–4`. | **R0.3 (~1.2–1.5 GPU-h):** Auditable `M000` + plain-`z` modifier injection on non-emphatic sentences using existing `PXZS1–4`. |
| **H4.2 (Causal Phonetic Control — Smooth, non-entangled dose response):** Scaling modifier strength modulates pharyngealization smoothly without perturbing non-target plain hosts or adjacent tokens. | **PROVISIONAL ACOUSTIC-ONLY / INCONCLUSIVE FOR HOST ENTANGLEMENT** (`PXZS2–4` show directional `zˤ` centroid shift `-3210` to `-3450 Hz` at 1.5, but plain-`z` negative control also shifts `-683` to `-1238 Hz`; encoder context leakage is **MEASURED/PROVISIONAL** at `15–26%` adjacent-token displacement, representation-only). | **CPU + R0.3:** Compare plain-`z` acoustic shifts in **emphatic-free sentences** vs. sentences containing emphatics (isolates whether plain-`z` drift is utterance-wide sweep / adjacent-token leakage vs. true backbone entanglement). |
| **H4.3 (Causal Control — Decoupling EOS from phonetic acquisition):** Continuation stopping regression (`SILENT TAIL` caps) can be eliminated without sacrificing acquired phonetic recall or parent preservation. | **MEASURED** causally for parent prompt-level/trailing-silence caps and M2b `SILENT TAIL` (`63/66`); **UNVALIDATED** for any fix (threshold `-3` had too-small emphatic cells `9–19`; `TAE2` refit failed extended preservation). | **R0.2 + CPU STIT completion-control set (`NC1` §4.1):** Stratified EOS forensics across raw/EMA and prompt/target tail buckets on existing checkpoints before any stop-head refit or EOS-weighted training. |

---

### Ranked Recommendation and Scientific Readiness Verdict

#### Ranked Recommendation
1. **Execute `Block R0` first (CPU-only `R0.1` immediately, then generation-only `R0.2` and `R0.3`; ~5.5–7.0 GPU-h lean, ~9.5–12.0 GPU-h worst-case, zero training).** It resolves calibrated identity, codec validity, EMA-vs-RAW stopping, French/Kabyle exposure curves, `PXZS` causal sufficiency, and encoder-vs-backbone localization using exclusively existing checkpoints.
2. **Gate `Block T1` (2-arm × 2-seed Kabyle host/tail-balanced continuation on `W2-HYBRID` EMA, ~6.0–7.0 GPU-h) strictly on `Block R0`'s outcome.** Run it only if R0 passes its codec/instrument gate and confirms non-instrument host fragility or tail-driven EMA EOS regression.
3. **Defer Strategy (c) (new representative-language anchor from English foundation)** until `R0` and (if triggered) `T1` establish whether continuation and single-language host balancing hit an anchor-level ceiling. Do **not** repeat any completed training (`UPB-7`, `FS0/FR1/FP1/FR3`, `FX3/FX3b`, `K0/K0L/K0X`, `B9/B11`).

#### Verdict on Scientific Readiness for Preregistration *(Not Owner Authorization)*
- **`Block R0` (Generation-Only / CPU Continuity & Mechanism Audit):** **SCIENTIFICALLY READY FOR PREREGISTRATION WITH THREE MINOR PRE-LOCK ITEMS** — before freezing the spec, (1) pin exact SHA-256s and weight bases (`EMA` vs. `raw`) mapping `G1` to `W2-HYBRID` and remove or separately verify the out-of-bundle `A0/A1` references, (2) fix numerical pass/fail thresholds for the R0.1 codec round-trip instrument gate, and (3) freeze exact cutoffs for the utterance-length, prompt-tail, and target-tail strata.
- **`Block T1` (Conditional Short Training Block):** **NOT YET READY FOR PREREGISTRATION (HOLD PENDING `R0`)** — its exact trigger, whether `T1` should prioritize host-balancing (`T1-BAL`) vs. EOS/stop supervision, and its EMA-vs-RAW primary endpoint must be conditioned on `R0`'s measured results.

*This is an independent scientific review and readiness verdict only; it does not constitute implementation verification, a release gate, or owner authorization to launch jobs.*
