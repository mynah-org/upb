### Findings (most severe first)

#### BLOCKER FOR A PREVIEW

1. **[BLOCKER FOR A PREVIEW] (Q5) Foundation gated terms unread and weights licence unset.**
   - `MODEL_CARD.md` still has `Weights licence: [OWNER'S DECISION]`, `RELEASE.json` has no licence field, and no `LICENSE` file is mentioned for the staged upload.
   - `DATA_LICENCES.md` admits *"Licence TEXTS were not re-downloaded today"* even though `kyutai/pocket-tts` is a **gated download whose terms must be accepted**. Gated Hugging Face models often add acceptable-use or redistribution terms beyond plain CC BY 4.0. Derivative weights cannot be redistributed until the actual gate/licence text of revision `db04f0e` is verified to allow redistributing fine-tuned weights and all pass-through obligations are met.

2. **[BLOCKER FOR A PREVIEW] (Q5, Q1) Data-licence verification is still open for 6 of 7 languages and sample texts, yet claimed "VERIFIED".**
   - `DATA_LICENCES.md` leaves row-level checks against downloaded metadata **OPEN before publication** for FLEURS rows in `en` (1,816), `hi` (1,518), `yo` (1,739), and the FLEURS portions of `cs`/`sw`, and notes that 1,600 `it` pool rows do not retain per-row source IDs in the manifest.
   - Because the numeric FLEURS IDs and downloaded metadata already exist on the worker, completing the same metadata check run for `xh` is fast and closes the risk that an incompatible-licence corpus (e.g., NC/SA) entered the training mix. (`RELEASE_PROCESS.md` step 5 and `DATA_LICENCES.md` already make this a pre-publication requirement.)
   - Likewise, the **11 test-panel texts** rendered into `samples/` and listed in `SAMPLES.json` come from *"FLEURS, Common Voice, MLS"* without per-row provenance verification or CC BY 4.0 attribution for the FLEURS/MLS texts.

3. **[BLOCKER FOR A PREVIEW] (Q1, Q2, Q7) Zero human listening completed yet.**
   - Neither a listening test nor the owner's listening of the 22 samples has happened yet (`DECISION.md` §7, `RELEASE_POLICY.md` preview gate). Publishing audio weights on the strength of a single automatic phone recogniser without a single human having verified that the exported audio is intelligible and free of gross artifacts violates `RELEASE_POLICY.md`'s own preview gate.

4. **[BLOCKER FOR A PREVIEW] (Q1, Q3) Unresolved trailing-silence discrepancy, omitted 43 normal stops, and uninspected premature ends (5/135 = 3.7%).**
   - `DECISION.md` and `MODEL_CARD.md` report **`1.3 s`** mean trailing non-speech after a normal stop. That `1.33 s` figure (`RELEASE.json`) is conditioned on the **152 pairs where raw weights also did not hit the cap**—dropping 26 harder EMA normal stops where raw hit the cap.
   - In `STOP_FRAMES.md`, the 57 generations at ≥5-shared frames average `2.13 s` and the 78 at <3-shared frames average `1.26 s` — a weighted mean of **`1.63 s`** across those 135 normal stops alone, while **43 of the 178 EMA normal stops** (frames shared by 3–4 sentences) are omitted from both the silence average and the premature-end check.
   - STIT flagged **5 premature ends in 135 normal stops (3.7%)**, yet `STOP_FRAMES.md` and `MODEL_CARD.md` assert *"The speech itself is complete"* without checking whether those 5 utterances actually cut off speech. All of this can be closed quickly on the already-generated 13 Dec audio (computing unconditional stats over all 178 normal stops and inspecting the 5 flagged files).

---

#### MUST FIX IN THE TEXT

5. **[MUST FIX IN THE TEXT] (Q1, Q6) `MODEL_CARD.md` falsely claims everything was measured on the exact exported file and through the same code.**
   - Banner: *"Everything this card says was measured on the exact file listed under 'Files and identity'."*
   - Stopping section: *"measured 2026-12-13 through the same code as every other number here."*
   - Both are false: the Evaluation table (`2026-12-10`, 42–60 utterances/lang) was run on the **anchor checkpoint** via the research evaluator before `model.safetensors` was exported on 12 Dec; the 13 Dec stopping/raw-vs-EMA runs used the research evaluator; GPU speed and the 22 samples used the standalone loader; and the 12 Dec matched panel (which *was* run on the exact export via the standalone loader) is omitted from the card entirely.

6. **[MUST FIX IN THE TEXT] (Q1) `DECISION.md` §3–4 conflates evidence classes and overstates audit scope ("VERIFIED for the entries used").**
   - The 13 Dec execution audit (`AUDIT.md` §9) verified only the **13 Dec** generations (stopping / raw-vs-EMA). It did **not** audit the 12 Dec `matched_panel.py` generations cited in `DECISION.md` for phonetic quality and retention, nor the 10 Dec `eval_final_ema` table in `MODEL_CARD.md`.
   - Meanwhile, 13 Dec EMA recognition is still running (`DECISION.md` §4). Claiming `"VERIFIED for the entries used"` and `"Generation provenance: established for the generations the numbers come from (audit)"` extends the 13 Dec audit to unaudited 10 Dec and 12 Dec runs.

7. **[MUST FIX IN THE TEXT] (Q1, Q3, Q6) `MODEL_CARD.md` overclaims stopping reliability and hides premature-end risk and `--trim-end` lack of validation.**
   - *"stops reliably on six of the seven languages (0-2 of 42-60 generations at the cap)"* is directly contradicted by `STOP_FRAMES.md` (*"the count at the cap alone called G1's stopping good on six languages"*): 32% of generations stop at seed-locked frames waiting in trailing silence (up to 4.4 s at frame 83; 0.9–3.4 s on the 22 samples).
   - *"The speech itself is complete; trim the end of the audio (`--trim-end`...)"* omits the 5/135 (3.7%) STIT premature ends and recommends an **untested** level-based post-processing rule without stating it has not been evaluated for clipping soft endings or failing on non-silent tails.

8. **[MUST FIX IN THE TEXT] (Q2, Q1) Unqualified `"Supported: cs, en, it, sw"` and `"certified"` overstate single-recogniser, zero-listening evidence.**
   - Calling four languages "supported" or `"certified_by_the_evaluator"` based on 12 in-corpus sentences × 2 seeds (or 21–30 × 2 on the anchor), one phone recogniser, zero human listening, zero speaker-similarity checks, zero language-contrast probes, and a 32% seed-locked stopping defect is too strong even for a preview (required wording under Q2 below).

9. **[MUST FIX IN THE TEXT] (Q5, Q1) False `"verified by row"` / `"VERIFIED for the data"` claims and incomplete CC BY 4.0 attribution.**
   - `MODEL_CARD.md` says `(DATA_LICENCES.md, verified by row)` and `DECISION.md` says `VERIFIED for the data`, contradicting `DATA_LICENCES.md`'s own open items (especially the 1,600 `it` pool rows whose per-row IDs were not kept in the manifest).
   - CC BY 4.0 attribution in `MODEL_CARD.md` is legally incomplete: missing links to the CC BY 4.0 legal text, links/citations/creators for MLS, FLEURS, and `kyutai/pocket-tts`, a non-endorsement notice, and attribution for the FLEURS/MLS **texts** used in `samples/`.

10. **[MUST FIX IN THE TEXT] (Q1, Q6) Retention overclaim, dangling `(below)` reference, and inconsistent recogniser floor ranges.**
    - `DECISION.md` §3 (*"G1 not worse on the four certified languages"*) and `MODEL_CARD.md` (*"Against the earlier models... on the same 94 sentences (below): not worse on the four languages..."*): (a) there is **no comparison table below** in `MODEL_CARD.md`; (b) G1 *is* worse than G0 and Mixed23 on stopping (10/188 vs 2/188 at cap; 32% vs 5–13% seed-shared frames), so "not worse" must be restricted to **automatic phone error rate**.
    - `MODEL_CARD.md` gives `hi, xh, yo` floors as `0.37-0.55` (10 Dec), while `DECISION.md` gives `0.35-0.53` (12 Dec) with no explanation of the two different panels.
    - `MODEL_CARD.md` "What it claims" bullet 2 (*"starting point from which new sounds can be acquired"*) describes an architectural research property of the internal resumable anchor, not a capability of this inference-only export.

---

#### SHOULD FIX

11. **[SHOULD FIX] (Q4, Q1) Missing quantitative raw-vs-EMA phonetic error comparison and undisclosed Kabyle panels in `DECISION.md`.**
    - The 13 Dec raw-vs-EMA comparison measured stopping and trailing silence only; raw PER is never reported quantitatively anywhere (only asserted as *"same error rates"* in prose in `MODEL_CAPABILITY.md` §2). Attach the quantitative raw-vs-EMA PER (once 13 Dec scoring finishes, or from 10 Dec records).
    - `DECISION.md` §2 cites `"15 of 146 and 37 of 407 against 0 and 0 on the two other panels"` without revealing they are **Kabyle** (untrained/unclaimed) panels. Drop them from G1's selection table or label them explicitly as out-of-scope auxiliary panels.

12. **[SHOULD FIX] (Q1, Q7) Parity checks only covered 12 items of the Kabyle `zˤ` probe panel (seed 11).**
    - Both `export-parity` and `infer-parity` tested only 12 rows of the `zˤ` panel on seed 11, float32 GPU, and staging self-test checked 1 CPU sample. Parity was not verified across the four preview languages (`cs, en, it, sw`), nor was `--trim-end` or unknown-IPA reporting tested in the staging self-test.

13. **[SHOULD FIX] (Q6) Ambiguous runtime figures in `MODEL_CARD.md`.**
    - `"CPU speed beyond the samples' run (about 3.7 × real time on 8 CPU threads)"` embeds an undocumented benchmark inside "Not measured" (contradicting `RELEASE.json`'s `"not_measured": "CPU speed"`). Either specify CPU model, utterance lengths, and whether load/voice-encoding are included, or remove the number.
    - `"24 ms to the first frame"` can be misread as streaming latency; clarify it is non-streaming latency to the first latent frame (and whether voice-prompt encoding is excluded, noting `0.166` in `RELEASE.json` vs `0.173` "with voice encoding" in `MODEL_CAPABILITY.md` 4.1).
    - Add *"(speaker similarity not measured)"* beside *"Voice from a 5-second prompt"* in "What it is".

14. **[SHOULD FIX] (Q7) Structural mismatch in `RELEASE_PROCESS.md` between Step 3 (nc1 queue audit) and Step 4 (exact-file standalone eval), plus missing lightweight preview gates.**
    - See Q7 below for the exact proportionate adjustments (no new infrastructure).

---

#### NOTE

15. **[NOTE] (Q1) `DECISION.md` §2 omits "keep `v0.1.0` only / do not ship G1 yet" as an alternative, and §3 misstates how `MODEL_CARD.md` handles French/Kabyle.**
    - `DECISION.md` §2 evaluates G1-raw, Kabyle/French arms, and waiting for G2, but does not articulate why publishing G1 alongside `v0.1.0` is worthwhile given G1 covers fewer languages (7 vs 23) and stops worse than G0 (it is justified under the owner's directive as an architectural preview of the jointly trained backbone, which should be stated plainly).
    - `DECISION.md` §3 says `"card and manifest say so"` for French/Kabyle; `RELEASE.json` names `fr` and `kab` explicitly, while `MODEL_CARD.md` only says `"does not claim... support of any language outside the seven"` (fine for the card; make `DECISION.md` accurate).

16. **[NOTE] (Q1, Q5) Minor housekeeping.**
    - `DATA_LICENCES.md` does not report the row split between Common Voice and FLEURS inside `cs` (1,991) and `sw` (2,000).
    - `MODEL_CARD.md` states `Code: MIT` without noting the licence of the required upstream package `pocket-tts==4.0.1` or the Mozilla Common Voice non-identification expectation.
    - `AUDIT.md` §9 leaves negative controls for the pair tool and derived-file checks open; fine for a preview if noted, should be closed before G2.

---

### Direct Answers to Questions 1–7

#### 1. Is `DECISION.md` (§1–4) supported by the evidence it cites?
**Partially—not as currently written.** The core engineering case for preferring G1-EMA over G1-raw and rejecting Kabyle/French arms is sound, but several claims outrun their evidence and multiple §3 state labels are too generous:

- **Claims stronger than their evidence:**
  - §1 `"Supported languages: Czech, English, Italian, Swahili"` (see Q2).
  - §2 `"15 of 146 and 37 of 407 ... on the two other panels"` hides that those are untrained **Kabyle** panels; raw-vs-EMA comparison omits quantitative PER.
  - §3 `"G1 not worse on the four certified languages"` holds only for automatic PER (within ±0.03–0.05 CIs on 12 sentences), **not** for stopping/trailing silence, where G1 is worse than G0 and Mixed23.
  - §3 `"1.3 s after a normal stop on the panel"` comes from the biased 152-pair subset where *raw* also avoided the cap, understating `STOP_FRAMES.md`'s 1.63 s weighted mean over 135 normal stops (and omitting 43 normal stops).
  - §3 `"STIT premature end in 5 of 135 normal stops"` omits 43 of 178 normal stops and is inconsistent with the card's claim that speech is complete.
  - §3 `"no French / Kabyle claim ... card and manifest say so"` (only the manifest names them explicitly).
  - §4 `"Generation provenance: established for the generations the numbers come from (audit)"` — false for the 12 Dec matched panel and 10 Dec card table, which were outside the 13 Dec audit.
  - §4 `"Evaluation completeness: established for the stop counts and the matched panel"` — 43 of 178 normal stops are missing from the STIT breakdown, and the 12 Dec matched panel was not audited for completeness.
- **Overly generous §3 state labels:**
  - `raw-against-EMA comparison`: `MEASURED 13 Dec` → should be **`MEASURED for stopping/trailing silence (13 Dec); PER not re-measured`**.
  - `generation provenance`: `VERIFIED for the entries used` → **too generous**; only **`VERIFIED (recorded identity) for 13 Dec stopping/raw-vs-EMA entries; 12 Dec matched panel and 10 Dec table unaudited`**.
  - `dataset and weight redistribution rights`: `VERIFIED for the data; one owner decision` → **too generous**; directly contradicts `DATA_LICENCES.md`'s open items → should be **`PARTIAL / OPEN`**.
  - `listening samples with redistribution rights`: `DONE` → **too generous**; voices are CC0, but sample **texts** lack verified row provenance / CC BY 4.0 attribution, and owner listening is pending → **`GENERATED; text attribution and owner listening open`**.
  - `supported languages and limitations recorded`: `DONE` → **premature** given internal contradictions in `MODEL_CARD.md`.

#### 2. Is `"Supported: cs, en, it, sw"` defensible for an experimental preview? Required wording?
- **Unqualified `"Supported"` (and `"certified"` in `DECISION.md` / `RELEASE.json`) is NOT defensible**, even for an experimental preview. Evidence rests on a single automatic phone recogniser (which scores synthetic `en` and `sw` *below* real speech, confirming recogniser bias), 12 held-out **in-corpus** sentences × 2 seeds on the exact export (±0.03–0.05 CIs), zero human listening, zero speaker-similarity checks, zero contrast probes, and a 32% seed-locked stopping weakness affecting those same languages.
- **Required wording:**
  - Replace `"Supported languages"` / `"certified_by_the_evaluator"` with **"Evaluated preview languages (automated phone recognition only): `cs`, `en`, `it`, `sw`"** (and in `RELEASE.json`: `"evaluated_at_recogniser_floor"`).
  - Follow immediately with the scope qualifier: *"Automatic phone error rate is at one recogniser's real-speech floor on 12 held-out in-corpus sentences × 2 seeds (`model.safetensors`, standalone loader). No human listening test, speaker-similarity evaluation, or language-contrast test has been run; all four languages exhibit the trailing-silence / seed-dependent stopping weakness below."*
  - Keep `hi`, `xh`, `yo` as **"Trained, not evaluated for intelligibility (recogniser uncalibrated; `yo` stopping unreliable)"**.

#### 3. The stopping weakness (`STOP_FRAMES.md`): reading, threshold/trim decision, and misleading card statements
- **Is the reading sound?**
  - The empirical finding (seed-specific stop-frame clustering: 32% at ≥5-shared frames vs 5–13% for G0/Mixed23; median 1.7 s trailing silence at shared frames) is **sound**, and attributing it to per-frame RNG noise crossing a sluggish post-speech stop logit is a **plausible, properly labeled hypothesis** (though untested without a noise-reseed/logit-trace counterfactual).
  - **Three weaknesses in `STOP_FRAMES.md`:** (1) dismissing 5/135 (3.7%) STIT-flagged premature ends with *"the speech is complete"* is unsupported without inspecting them; (2) 43 of 178 normal stops (shared by 3–4 sentences) are dropped from the silence and premature-end numbers; (3) citing a `−4` threshold from `reviews/20261213_ema/` relies on the 146-item Kabyle panel's offline logit traces, not re-generated audio on `cs, en, it, sw`.
- **Default threshold (−1) + optional end trim vs holding / changing threshold:**
  - **Keep default `--eos-threshold -1`**: every reported measurement used `−1`; switching to an untested `−4` would invalidate all metrics and risk silent speech truncation.
  - **Do NOT hold the preview to fix the stopping architecture** (acceptable as an experimental preview once honestly disclosed and listened to by the owner).
  - **Keep `--trim-end` off by default, and stop advertising it as a verified fix**: state plainly that it is an **unvalidated** amplitude heuristic that may clip quiet endings and will not remove loud trailing noise/breathing if present.
- **Misleading statements in `MODEL_CARD.md`:**
  1. *"stops reliably on six of the seven languages (0-2 of 42-60 generations at the cap)"* — conflates rare hard-cap hits with reliable stopping; change to *"rarely hits the 19 s hard cap on six of the seven languages, but frequently waits in trailing silence at seed-dependent frames"*.
  2. *"The speech itself is complete; trim the end of the audio (`--trim-end`...)"* — hides the 5/135 STIT premature ends and presents an untested trim rule as a clean fix.
  3. *"about 1.3 s of non-speech on average"* — understates the unconditional normal-stop mean (1.63 s across the 135 reported in `STOP_FRAMES.md`; recompute across all 178).
  4. *"measured 2026-12-13 through the same code as every other number here"* — inaccurate (mixes evaluator and standalone loader).

#### 4. Raw-vs-EMA selection: is the comparison sufficient to prefer EMA?
- **Yes, sufficient to prefer EMA for this file**, despite one gap. Raw weights fail stopping severely even on English (`20/60` at cap on 10 Dec; `34/188` vs `10/188` on 13 Dec) and add `+1.60 s` mean trailing non-speech (95% CI `−2.21` to `−0.99 s`; still `+0.42 s` worse even on the 152 non-cap pairs). Shipping raw weights would be clearly worse.
- **What should be cleaned up:** attach quantitative raw-vs-EMA PER (once 13 Dec recognition completes, or from 10 Dec `eval_final`) rather than relying on an unquantified prose claim (*"same error rates"*), and stop calling the two Kabyle test panels *"the two other panels"* without identifying them as out-of-scope Kabyle panels.

#### 5. Licences (`DATA_LICENCES.md`): what is missing, and is the open FLEURS check a blocker?
- **Missing for redistribution of weights and samples:**
  1. **Weights licence** (still `[OWNER'S DECISION]`; needs a `LICENSE` file in the staged upload and a `license` field in `RELEASE.json`).
  2. **Verification of `kyutai/pocket-tts` gated terms** (licence text was not re-downloaded/checked; must confirm the gate adds no restriction incompatible with redistributing fine-tuned weights).
  3. **Complete CC BY 4.0 attribution** in `MODEL_CARD.md`: links to the CC BY 4.0 legal text, upstream URLs and creator citations for MLS, FLEURS, and `kyutai/pocket-tts`, and non-endorsement notice.
  4. **Provenance & attribution of the 11 sample texts**: `MODEL_CARD.md` attributes only the CC0 voices, not the FLEURS/MLS (CC BY 4.0) texts rendered in `samples/` and stored in `SAMPLES.json`; per-row corpus verification of those 11 texts is missing.
  5. **Common Voice vs FLEURS row counts** in `cs` and `sw`, Mozilla non-identification note, and upstream `pocket-tts==4.0.1` package licence clarity.
- **Is the open row-level check for the other FLEURS languages a blocker?**
  - **Yes for `en`, `hi`, `yo`, and the FLEURS rows of `cs`/`sw`**: the numeric IDs and downloaded metadata already exist, the verification script already exists (used for `xh`), `DATA_LICENCES.md` and `RELEASE_PROCESS.md` step 5 already require it before publication, and running it closes the risk of an unrecorded NC/SA corpus in the training mix.
  - **No for the 1,600 `it` pool rows whose per-row IDs were dropped from the manifest**, *provided* the upstream pool build record/directory is checked to confirm only MLS + FLEURS entered the pool, and `MODEL_CARD.md` / `DECISION.md` honestly disclose build-record provenance instead of falsely claiming `"verified by row"`.

#### 6. `MODEL_CARD.md`: every sentence a reader would take as a capability not measured on this exact file
1. *"Everything this card says was measured on the exact file listed under 'Files and identity'."* — False: the 10 Dec Evaluation table was measured on the anchor checkpoint; the 13 Dec stopping/raw-vs-EMA metrics used the evaluator, not the standalone export.
2. *"It synthesises cs, en, it and sw from IPA with a phone error rate at the level the same recogniser gets on real recordings (0.19-0.27 against 0.19-0.26), and stops reliably on six of the seven languages (0-2 of 42-60 generations at the cap)."* — Both sets of numbers are from the 10 Dec anchor evaluation (not `model.safetensors`), and "stops reliably" overclaims given 32% seed-locked stopping.
3. *"Its backbone was trained with the feature encoder, so — unlike generation 0 — it is the starting point from which new sounds can be acquired (shown in separate research checkpoints, with the limits above)."* — Describes a research property of the internal resumable anchor, not an offered/measured capability of this inference-only export.
4. **Entire `Evaluation (2026-12-10, ...)` table** — Measured on `runs/W2-HYBRID/eval_final_ema`, not on `model.safetensors`. (Replace with or add the 12 Dec exact-export matched-panel table, and explicitly label any anchor-evaluated table as anchor EMA linked by 12-item parity.)
5. *"The speech itself is complete; trim the end of the audio (`--trim-end` of the loader, or `trim_end(wav, sr)`...)."* — Unchecked 5/135 premature ends; `--trim-end` is unmeasured.
6. *"Against the earlier models of the family on the same 94 sentences (below): not worse on the four languages the recogniser can judge"* — No `(below)` table exists in the card; "not worse" applies only to automatic PER, not stopping.
7. *"CPU speed beyond the samples' run (about 3.7 × real time on 8 CPU threads)"* — Undocumented CPU performance claim tucked inside "Not measured".
8. *"Voice from a 5-second prompt"* (under "What it is") — Reads as a cloning capability unless paired with *(speaker similarity not measured)* inline.
9. *"24 ms to the first frame"* (under "Inference") — Reads like streaming latency unless explicitly qualified as non-streaming time to first latent frame (and stating whether voice encoding is excluded).
10. *"measured 2026-12-13 through the same code as every other number here"* (under "Stopping") — Inaccurate (evaluator vs standalone loader vs 10 Dec anchor eval).
11. *"IPA from other tools may contain symbols the parser does not know (they are reported, not guessed)"* — Runtime loader behavior not shown as verified in `DECISION.md` / `RELEASE.json`.
12. *(Verification claim, not capability)* *"Training data (`DATA_LICENCES.md`, verified by row)"* — False for 6 of 7 languages.

#### 7. `RELEASE_PROCESS.md`: missing vs disproportionate/mismatched gates (no new infrastructure)
- **Missing gates a preview must have:**
  1. **Card-to-evidence provenance check (Step 7/8):** A short checklist mapping every number in `MODEL_CARD.md` to its source file, date, exact artifact (export vs anchor), code path (loader vs evaluator), and audit status. Prevents the 10 Dec / 12 Dec / 13 Dec mix-up with zero new tooling.
  2. **Foundation gate/licence text + sample-text rights check (Step 5):** Require reading the actual upstream foundation licence/gate terms (not a secondary note), attributing sample *texts* as well as voices, and staging a `LICENSE` file.
  3. **Explicit owner-listening gate (Step 6 → Step 9):** `RELEASE_POLICY.md` requires owner listening for a preview, but `RELEASE_PROCESS.md` omits it from steps 1–9.
  4. **Multi-language parity & advertised-flag smoke test (Step 3 / Step 7):** Run `export-parity` and `infer-parity` on at least one utterance per preview language (not only Kabyle `zˤ`), and smoke-test any CLI option advertised in the card (or ban recommending untested options).
  5. **Minimal rollback/deprecation note (Step 10):** Two lines defining how to mark a bad tag deprecated or yank weights on a licence/corruption defect.
- **Present gates that are mismatched / overly rigid for a preview:**
  1. **Step 3 vs Step 4 mismatch:** Step 3 demands `audit_entries.py` (`nc1` research runner audit) on *every* generation whose numbers are used, while Step 4 demands evaluating the *exact exported file* (run via the standalone loader outside `nc1`). Proportionate fix: for standalone-loader release evaluations, running from the staged directory into a fresh output directory with input/output SHA-256 receipts eliminates the directory-reuse defect without wiring the standalone loader into `nc1`; if anchor-evaluated tables are kept for larger sample sizes, require multi-language bit-exact parity and label them explicitly as anchor-evaluated.
  2. **Step 5 row-level metadata rule without a legacy-pool escape hatch:** Keep row-level verification mandatory whenever IDs exist (G2+ and FLEURS `en, hi, yo, cs, sw`), but allow an explicit, disclosed build-record verification (never labeled "row-verified") for historical pools where per-row IDs were dropped (`it` 1,600 rows).

---

### Verdict: **HOLD** (short pre-upload hold — do NOT hold for G2 or retraining)

G1-EMA (`W2-HYBRID` step 8,000) is a **viable experimental preview** under the owner's rules once four quick, non-infrastructure verification items and the text fixes below are completed. It does **not** need retraining or G2.

**Required non-text actions before upload:**
1. Read and record the actual **`kyutai/pocket-tts` (`db04f0e`) gated licence/terms** confirming derivative weight redistribution is permitted; have the owner choose the **weights licence** and add `LICENSE` to the staged directory.
2. Run the existing metadata-verification check for the remaining FLEURS languages (`en`, `hi`, `yo`, `cs`, `sw`), check the upstream pool build record for the 1,600 `it` rows, and verify corpus provenance for the **11 sample texts**.
3. Complete the **owner's listening** of the 22 untrimmed samples.
4. On the already-generated 13 Dec panel, compute unconditional normal-stop trailing silence and premature-end counts across **all 178** EMA normal stops (resolving the `1.33 s` vs `1.63 s` gap), inspect the **5 STIT-flagged premature ends**, and attach the **quantitative raw-vs-EMA PER** (from the running 13 Dec job or 10 Dec records).

**Required text fixes (before owner sign-off):**
- **`MODEL_CARD.md`:**
  - Remove the false claims *"Everything this card says was measured on the exact file"*, *"through the same code as every other number here"*, and *"verified by row"*.
  - Present the exact-export 12 Dec matched-panel table (or clearly label the 10 Dec table as anchor EMA linked by parity, and align the `hi, xh, yo` floor ranges).
  - Replace `"Supported"` with **"Evaluated preview languages (automated phone recognition only)"** with scope qualifiers; remove `"stops reliably on six of the seven languages"` and replace with an honest statement of cap-hit rate + seed-locked trailing silence.
  - Replace `"1.3 s"` with the unconditional 178-stop mean; remove `"The speech itself is complete"` (report the inspected premature-end finding); state `--trim-end` is an unvalidated heuristic.
  - Fix the dangling `(below)` comparison reference and scope `"not worse"` strictly to automatic phone error rate.
  - Move the acquisition remark out of "What it claims" into architectural background; qualify `"Voice from a 5-second prompt"`, `"24 ms to the first frame"`, and either document or drop `"3.7 × real time on 8 CPU threads"`.
  - Fill in the weights licence and add complete CC BY 4.0 attribution (links, citations, modifications, non-endorsement) for MLS, FLEURS, `kyutai/pocket-tts`, and the 11 sample texts.
- **`DECISION.md` & `RELEASE.json`:**
  - Downgrade the overly generous §3 state labels (`generation provenance`, `dataset and weight redistribution rights`, `listening samples`, `raw-against-EMA`) and fix §4's audit-scope overstatement.
  - Identify the two Kabyle panels in §2 explicitly (or drop them) and correct §3's `"card and manifest say so"` note for French/Kabyle.
  - Rename `certified_by_the_evaluator` in `RELEASE.json`, add the chosen `license` field, and align `blocking_before_publication` with the remaining licence/verification checks.

---

### What Could Not Be Assessed From the Text
- **Actual audio quality**: intelligibility, naturalness, prosody, speaker similarity, or whether the trailing "non-speech" is clean silence vs noise/breaths/hallucinations (not listened to).
- **The 5 STIT-flagged premature ends** and the **43 omitted normal stops** (frames shared by 3–4 sentences).
- **Actual legal text of `kyutai/pocket-tts` (`db04f0e`)** gated terms, `pocket-tts==4.0.1` licence, and dataset licence texts.
- **Exact standalone loader code, `--trim-end` implementation, IPA parser behavior on unknown symbols, and `SAMPLES.json` / `SHA256SUMS` / `EXPORT.json`** (not included in the prompt text; covered by the separate packaging/loader review).
- **13 Dec per-language PER** (still scoring) and **10 Dec raw-weight PER numbers** (not tabulated).
- **Whether the 12 Dec `matched_panel.py` run** used a clean output directory free of directory-reuse artifacts, and the **contents of `reviews/20261213_ema/`** behind the `−4` threshold note.
