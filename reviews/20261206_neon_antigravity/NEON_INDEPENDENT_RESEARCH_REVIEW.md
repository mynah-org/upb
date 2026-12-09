# Independent Scientific Review — UPB / UPB-Native

**Reviewer:** Independent Senior ML Research Scientist (Neon, via Antigravity)  
**Date:** 2026-12-06  
**Scope:** Strictly read-only scientific, architectural, implementation, phonetic, and methodological audit of the Universal Phonetic Backbone (UPB) and UPB-native research program across `~/source/personal/mynah-s2s`, `research/upb/`, `~/source/personal/mynah-stit/`, and `~/upb-independent-reviews/`.  
**Execution Contract:** No code, tests, configurations, workflows, Git state, model artifacts, or existing research records were modified. No remote DGX hosts were accessed and no training or inference jobs were launched. Only this document was created.

### Epistemic Labels Used Throughout
- **`[VERIFIED]`** — Directly confirmed in inspected local source code, manifests, Git commits, STIT modules, raw JSON/Markdown result tables, or verified primary literature.
- **`[INFERRED]`** — Logical scientific conclusion strongly supported by multiple verified local facts.
- **`[HYPOTHESIS]`** — Falsifiable causal or architectural explanation not yet isolated under clean experimental controls.
- **`[SPECULATIVE]`** — Novel research architecture or training mechanism proposed here requiring empirical validation.
- **`[REMOTE-UNVERIFIED]`** — Depends on artifacts residing only on inaccessible DGX hosts (enumerated explicitly in Section 12).

---

## 1. Executive Scientific Assessment

### 1.1 Headline Verdict

The UPB research program has achieved **unusual operational discipline**—hash-pinned immutable parents, STIT-first integrity tooling, explicit failure denominators, willingness to retract invalid findings, and a strategically sound pivot toward the **true UPB objective**: a lightweight universal phonetic intelligence module controlling a shared acoustic backbone via compositional phonetic representations rather than language-specific token memorization (`research/upb/reviews/20261205_sol_g2p_foundation/REPORT.md:9-21`).

**However, direct forensic inspection of the December 5–6 UPB-native implementation reveals that the current UPB-native campaign cannot yet support any scientific conclusion about compositional vs. atomic representations, checkpoint selection, or donor capability access.** Five concrete, code-verified findings govern how the entire current state must be read:

1. **All December 6 Morning Free-Running Readouts and the Local Listening Pack Are Invalidated by a CPE-Only Overlay Defect (`[VERIFIED]`):**  
   Every single free-running generation in `research/upb/reviews/20261205_upb_native_overnight/EXECUTION.md:64-98,174-187` and `research/upb/reviews/20261206_upb_morning/` (all 14 primary milestone runs `{B,C}_orig_{1K,2K,4K,6K,8K}` and `{B,C}_lr_cum{4K,6K}`, both Italian 4K probes, all 21,498×2 STIT `genaudio@1` observations, all saved XLS-R CTC PER scores, and the entire listening pack) was executed by `research/upb/experiments/run_upb_native_freerun.sh`. That runner loaded **only `cpe_checkpoint_XXXXXX.safetensors`** (which contains exclusively `cpe.*` weights—zero `flow_lm.*` weights, `research/upb/scripts/train_upb_native.py:328-329`) onto the **unmodified English 24L orthographic backbone**, while simultaneously importing **`neon-orig`** (schema v1) instead of `neon-experiments-fixed` (schema v2) (`run_upb_native_freerun.sh:16-17,71-98`). This completely explains why calibrated English PER degraded to `0.78–0.98`, Hindi PER exceeded `1.05`, and Xhosa was `50–100%` empty (`PER_LANGUAGE.md:9-108`). **We currently have ZERO valid free-running intelligibility, EOS, or listening readouts of the jointly-trained UPB-native checkpoints on the 7 training languages or held-out Kinyarwanda.** Even the operational preference for `C reduced-LR cumulative-4K` (`20261206_upb_morning/REPORT.md:98-104`) rested on this broken overlay.

2. **Severe Training-vs-Inference CFG Mismatch and Textbook Small-Corpus Overfitting in `train_upb_native.py` (`[VERIFIED]` / `[INFERRED]`):**  
   `train_upb_native.py:179` trains the 316M-parameter English 24L backbone for 8,000 steps with **`text_dropout=0.0, voice_dropout=0.0`**—never once training the unconditional `[bos_before_voice]` branch—yet the "corrected" full-checkpoint evaluator (`run_upb_native_joint_freerun.sh:85-97` → `eval_cpe_free_running.py:57` → `serving_bridge.py:77-78,111`) evaluates at **`cfg=2.0`**, extrapolating the jointly-updated conditional manifold against a drifted unconditional branch. Simultaneously, relative to Kyutai's official `finetune_language.yaml` (`lr=2e-4`, `batch_size=64`, `flow_batch_multiplier=4`, `text_dropout=0.2`, `voice_dropout=0.2`, `ema_decay=0.999`), `train_upb_native.py` uses **`lr_backbone=1e-5`** (20× lower; 80× lower in the LR fork), **`lr_encoder=5e-4`** (50× higher than backbone), **`batch_size=8`**, **`flow_batch_multiplier=1`** (32× higher flow-gradient variance), **`weight_decay=0.0`**, no EMA, no LR decay, and joint global gradient clipping across backbone + encoder (`:248-253,372`). Over 2,528 training rows (~361 utterances/language), 8,000 steps is **25.3 full epochs**. The common post-2K (6.3-epoch) teacher-forced dev/host deterioration (`0.273 → 0.354`, host `0.455 → 0.611`) is classic memorization; the reduced-LR fork from 2K merely slowed memorization (`dev 0.27286 → 0.27336`, `host 0.45490 → 0.46494`, still slightly worse than 2K) rather than establishing a winning training recipe.

3. **Arm B (`contextual_atomic_only`) vs. Arm C (`contextual_factorized`) Is Neither Information-Matched Nor Parameter-Matched (`[VERIFIED]`):**  
   Sol's preregistration explicitly mandated: *"Carry word boundaries, prosody, unknowns and explicit modifiers symmetrically"* (`20261205_sol_g2p_foundation/REPORT.md:106`). Direct inspection of `encoder.py:256-268,295-300` and `phonetics.py:268-277` proves that `segment_utterance` strips whitespace and encodes word boundaries exclusively in `features[..., 4:6]` (`word_initial`, `word_final`). **Arm C receives word boundaries; Arm B drops them completely**, receiving a spaceless phoneme stream. Furthermore, Arm B maps any unseen segment (even a seen base with unseen stress/diacritic, or Kabyle `/ðˤ/`) to `padding_idx=0` (exact zero vector) without even falling back to `base_segment_key`, and has `26` tensors (`797,953 + 256*(V+1)` params) vs. Arm C's `33` tensors (`887,041` params). Conversely, Arm C's 89K-parameter 2-layer nonlinear `feat_mlp` + 2 ConvNeXt1d blocks trained with zero compositional regularization can easily memorize the ~150–250 distinct binary training vectors as an alternative atomic hash code.

4. **The December 6 Full-Checkpoint Controllability and Donor-Access Probes Are Methodologically Confounded and Underpowered (`[VERIFIED]` / `[REMOTE-UNVERIFIED]`):**  
   - **Audit flag on target-audio prompt leakage (`[REMOTE-UNVERIFIED]`):** Unlike `run_upb_native_freerun.sh:56-67`, `run_upb_native_joint_freerun.sh:34-69` does **not** patch `self_prompt` handling into `eval_cpe_free_running.py`. Because `build_upb_controllability_manifest.py:49-61` creates `__base` and `__replace_*` rows sharing the exact same target `audio` under the same `(language, speaker)`, unless remote `neon-experiments-fixed/bin/eval_cpe_free_running.py` natively honors `self_prompt`, the mate selector (`eval_cpe_free_running.py:98-103`) would feed target audio as `prompt_audio`.
   - **Tamil `/ɖ|d/` is not a compositional generalization test (`[VERIFIED]`):** Hindi (`hi`) is in the 7-language training panel and already contains `/ɖ/` and `/d/`. Both B and C saw `/ɖ/` during training. Worse, `20261206_upb_controllability/REPORT.md:76-80` pooled `true/null/wrong` language conditions into one aggregate (`B 0.411` vs. `C 0.489`), scored ~95 `/ɖ/` occurrences across 4 utterances rather than isolating the 1 intervened segment, omitted plain `/d/` false-alarm rates from the table, and saw 88% probe-seen words (`82–84/95`) with novel-word reversal (`B 0.273` > `C 0.083`, `n=11–12`).
   - **Kabyle `/ðˤ|ð/` was run ONLY on Arm B (where `ðˤ` maps to exact zero vector `seg_id=0`), not Arm C**—and in Arm C, the `pharyngealized` feature bit had **zero nonzero training instances** across `{cs,en,hi,it,sw,xh,yo}` (`REPORT.md:87-103`).

5. **The Deeper Scientific Bottleneck Remains Unresolved—and UPB-Native Has Not Yet Tested It (`[VERIFIED]` / `[INFERRED]`):**  
   Across the entire Mixed23 campaign (Dec 1–5), three hard empirical truths emerged:
   - **Access to existing backbone sounds works compositionally** (`UPB-23` strict 3-phone holdout `/ɡ, ʒ, ɲ/` vs. shuffled `≈ 0`; `P5C3` causal steering at L4–L6).
   - **Single-donor acoustic acquisition is cheap in-language (`712–1,746` GPU-s), but voice-gated in cross-lingual reuse (`V1` supported, `U1/H1KV-x` DID `+.313 [.182,.442]`), causally localized to voice-prefix K/V at layers 6–11 (`VI-A`: 68–72% recovery).**
   - **Composing a genuinely unseen feature conjunction across a held-out backbone failed with flat pooled feature vectors (`A20`: HO `.046` < SH `.169`), whereas a separate modifier token (`A20P`: `ˤ` piece swap `+.1475 [.1112,.1859]`) succeeded.**  
   UPB-native (joint training from English 24L) is **scientifically the right strategic direction** to eliminate Mixed23's label-alias debt (`b→ɓ/b`, `k→kʼ/k`, Korean fake `q`, Hindi `bʰ`) and Unigram fragmentation—**provided** we fix the evaluator, restore CFG training parity, fix B/C symmetry, upgrade the feature schema beyond flat v2, and design an explicit mechanism to break voice-prefix gating and enforce compositional structure.

### 1.2 Separation of Evidence Tiers

| Claim Category | Teacher-Forced Evidence | Free-Running Acoustic Evidence (Valid) | Scientific Status |
|---|---|---|---|
| **Mixed23 + CPE retention & strict holdout access (`/ɡ, ʒ, ɲ/`)** | Strong (`A20G` ~11% TF win) | Strong (`UPB-23` clean `R1x` `−.005`; strict `ɡ .856`, `ʒ .886`, `ɲ .40–.63` vs. shuf `≈0`) | **Supported (access only)** |
| **Single-donor LoRA acquisition (`ta ɻ`, `kab ħ,q,zˤ,ðˤ`)** | Strong | Strong in-donor (`ɻ .10→.81/.97`, `kab .06–.37→.72–.98`, `KC` twin `h→ħ .49→.04`) | **Supported (in-language; EOS-limited)** |
| **Voice-gated cross-lingual reuse (`V1`, `VI-A` L6–11)** | — | Strong (`H1KV-x` DID `+.313`; `VI-A` L6–11 recovers 68% of voice gate) | **Supported (major bottleneck)** |
| **Unseen-feature composition (A20 vs. A20P)** | — | `A20` pooled CPE `FAIL` (`.046 < SH .169`); `A20P` piece `ˤ` `PASS` (`+.1475`) | **Supported (favors explicit modifier lane)** |
| **UPB-native joint training (Dec 5–6 B vs. C)** | Valid (`2K` min `0.273`, `8K` overfit `0.354`, LR-fork `0.273`) | **INVALIDATED** for all morning 1K–8K/LR-fork readouts (CPE-only overlay bug); 7 full-ckpt 4-pair panels `INCONCLUSIVE` | **Unmeasured / Inconclusive** |

---

## 2. Verified Research Timeline (Late Nov – Dec 6, 2026)

### 2.1 Ten-Stage Progression

1. **Stage 1 — Mixed21/Mixed23 Foundation & Phonetic Label Audits (Nov 2026):**  
   Built on Kyutai `english_2026-09_24l` (24L causal FlowLM, `d_model=1024`, 16 heads, 6-layer AdaLN `flow_net` `d=512`, 12.5 Hz / 32-D Mimi codec). Staged `EU14 → Mixed21 (R2@13000)` → on-policy linear EOS refit `D1` (`R2h`, caps `15–20% → 0%`) → `Mixed23` (`v3-mixed23-n-14250`, SHA `08d0698a…`, tokenizer `ipa_sp4000_v3.json` SHA `d2acc81a…`, 4,006 pieces / 4,007 embed rows). Stage U phoneme-density sampling produced the lineage's first validated training phonetic gain (`cs ř` `+288 Hz` per-context validated, `15/18` units). Audits later exposed severe label defects: Korean `7,450` spurious `q` tokens (96% of Mixed23 `q`, uvular posterior `.0024`), Hindi breathy stops labelled with `ʰ`, and lossy `upb_iface.ipa.phone_string` collapsing 132 phones into 49 (`DONOR_ATLAS.md:50-63,88-94`).

2. **Stage 2 — Early Local Steering, Residuals, Timeline Controllers & Integrity Reset (Nov 28–30; Phases 1–9, `A01–A26`, `B01–B45`, `C01–C30`):**  
   Static 1K residuals, LoRA, per-frame dynamic/timeline flow injection, and miniature GRUs failed to produce stable free-running quantity/rhotic control in Pocket TTS. The **Nov 30 independent reviews (Neon, Fable, DeepSeek) and `R0` integrity reset** proved that UPB endpoint scripts (`C11–C25`) ran unguided `TTSModel.generate_audio` (`cfg=1.0, eos=-4.0`) on OOD isolated strings (`"t a t"` → babble), batch-1 custom trainers used `valid=ones` (zero positive EOS targets), `A07` fed white noise into `flow_net`, Phase 8 duplicated quantity channels across both arms with 4× OOD durations, and CTC 1-frame occupancy was a peakiness artifact (`FINDINGS.md:450-518`). `C27–C30` established bounded miniature decoded composition on `/d, ɡ/` (`89–96%` positive pairs, reduced outside MAE under framewise MLP), while `B24–B27` were reclassified as tokenizer-span smoke runs and `B30/B31/B39/B45` exposed severe duration blow-up (`17–21 s` vs. `3.5–11 s`) under naive segment migration.

3. **Stage 3 — Fable Recovery & Internal Representation Probing (Nov 30–Dec 1; `P1–P5c`):**  
   `P1` showed Mixed23 reads canonical segments at `cfg=2.0` with modest language-specific PER costs (`+.010` es, `+.036` it, `+.024` nl; no caps) and table training repairs Dutch `e/o`. `P4` showed local contrast harmed Spanish preservation (`+.064–.146` PER). Corrected 1,000-row `P5a` (5 derangements) proved linear phonetic organization rises sharply at layers 3–8 and peaks at **L10 (`.5237`)** (`R3-P5A`). `P5b` proved table-level analogy loss is unnecessary (composition comes from factorized input). `P5C3` demonstrated causal feature-vector steering at L4–L6 on 7/12 relations (`t→d`, `p→k`, `t→k`, `n→m`, `s→ʃ`, `x→k`, `n→d`) with null controls `≈ 0` (`REPORT_20261201.md:§3`).

4. **Stage 4 — Compositional Phonetic Encoders (`CPE` / `UPB-7` / `UPB-23`) & Strict Holdouts (Dec 1–3; `R3`, `C3`, `N2–N5`, `L1–L3`, `F1–F4`, `G1–G7b`):**  
   Distilling Neon's ~887K-param `ContextualPhoneticEncoder` (87-D articulatory MLP + `LanguageFiLM` + 2× `ConvNeXt1d`) onto frozen Mixed23 matched Mixed23 retention (`UPB-23` `.345/.344` vs. `.349`, caps `1.4%→0.2–0.4%`, confirmed under clean prompts `R1x` `+.001/−.005`). On the strict 3-phone holdout (`2,112` `train_rows` in released manifest, all `ɡ/g/ɲ/ʒ/d͡ʒ` variants removed), factorized CPE achieved `ɡ .797–.856`, `ʒ .861–.922`, `ɲ .398–.633` vs. shuffled `≈ 0.00–0.08`; guidance distillation (`G6/G7b`) lifted weak `ɲ` seeds to `~.60` at zero serving cost. Crucially, `L2/L3` (`LOLO5`) and `F4` (`nobantu`) showed unseen-language/family transfer was equal for shuffled encoders (interface effect, not feature composition; `yo` sole exploratory exception).

5. **Stage 5 — Acoustic Capability Acquisition: Tamil & Kabyle (Dec 3–4; `B0–B11`, `K1–KC`, `KR1–KR5R`, `B20A`):**  
   Calibrated L12 XLS-R hidden-state probes (`AUC .923–1.000` on validated cells) overturned Dec 1's blind band-energy negative (`R1tb`) and cleanly separated **access** (`ta ɖ/ʈ` from Hindi donor, `.64→.93` table-only) from **acquisition** (`ta ɻ .10→.81/.97` in 712–2,117 GPU-s; `kab ħ/q/zˤ/ðˤ .06–.37→.72–.98` in 1,746 GPU-s). Two major side effects emerged: (i) **short-utterance 1–2-frame EOS empties** (`B11` `6/46` on `≤16` phones because frozen `out_eos` saw shifted adapter states), and (ii) **twin confusion** (`K1` `h→ħ` FA `.40→.63`), which teacher-forced contrastive twin margin **`KC`** eliminated (`.492→.039`, `PX-kab`). Released `UPB-23` could not reach newly acquired sounds (`ɻ .07–.18`, `ðˤ/zˤ .00`), requiring 800-step encoder realignment (`B5b/B20A` `ɻ .90–.92`; `KR2` `ðˤ/zˤ .96`). Prompt-contract audits (`G9`, `E4b`) proved self-prompt replay was a major (though not sole) cause of preservation harm (`ΔPER +.225 → +.007`), while corrected replay-only still failed empties (`+.106–.132`).

6. **Stage 6 — Voice-Prompt Dependence, Causal Dissection & Compositional Ceiling (Dec 4–5; `H1`, `H1KV-x`, `U2`, `U3`, `U6`, `V0`, `V-NAT`, `VI-A/B`, `P-DOSE`, `A10`, `A20/P/G/H`, `A31`):**  
   `H1` / `U1 (H1KV-x)` proved single-donor acquired capabilities are **voice-gated** in cross-lingual reuse (`DID +.313 [.182,.442]`, language tag effect `0.000`), verified not to be a probe artifact by `U6` (195 Arabic speakers). `VI-A` localized 68–72% of the voice gate to **voice-prefix K/V at layers 6–11** (`+.173 [.074,.286]`). Every Mixed23 LoRA training attempt to break voice-gating—`VI-B` (`VD/FZ/FZ2/RS/CC`), `U7G` / `A10` (Kabyle+Arabic multi-donor LoRA), `A31F` (0.5 prompt dropout), `A31` (4-slot pooled speaker prefix), `A40F`—either **failed** or remained **inconclusive**. On composition: `U3`/`V0`/`P-DOSE` proved 1-bit `pharyngealized` column toggling causally drives probe responses when the backbone already knows the phone (`d1−sham +.176`, replicated on `zˤ +.625`, `ta ɖ +.848`), but **`A20`** (holding `ðˤ` out from *both* backbone and encoder) **failed** for pooled CPE (`HO .046 < SH .169`) while **`A20P`** (`ˤ` subpiece swap) **passed** (`+.1475 [.1112,.1859]`), launching `A20H` (hybrid gated modifier lane, eval rebasing).

7. **Stage 7 — Multilingual Retention & Model Merging (Dec 4–5; `ER-F`, `B10P`, `C-MERGE`, `B25/B30*`, `B-LAYER-MERGE R2`):**  
   `ER-F` (`B11` + 6-frame EOS floor) passed frozen full gate v1 (`ΔPER −.0195`), then was halted after exposing Polish Item-1 8-vowel looping (`PER .79`) and 7/460 continuations; `B10P` failed (`0.0 [0.0,0.0]` early-failure delta). Production cumulative chains (`CUM3`) stayed blocked. Research-only merges (`C-MERGE`, `B25`, `B30`, `B30M`, `B30U`, `B30U-S`, `B-LAYER-MERGE R2`) showed persistent specialist trade-offs and worse exploratory dev PER than base (`base .2468` vs. `LS .2882 / NMS .2863 / Sparse .3113`).

8. **Stage 8 — Clean-Room G2P v2 Redesign & Matched Compatibility Micro-Training (Dec 4–5; `G2PMT 2K/4K`, `G2P-CROSS`, `AMX`):**  
   Authored clean-room MIT v2 packs (`zu, yo, ha, lg, rw`) + reviewed `xh, sn, sw, am` (`8b6cc4b`, `g2p-v2-frontend-rc-20261205`), removing `africa-g2p` (`8666e8b`). Matched 2K & 4K Mixed23 migrations both **FAILED** (2K: Yoruba duration `.8649` from trailing-silence collapse `7.09→3.08 s`; 4K: Swahili gross errors `12→17`, CER `+.0535`, driven by `0.558×` sequence compression and checkpoint-side harm `E1 = +.0500`), while `ha/zu/rw/yo` adapted cleanly (`E2 GAIN`) despite 118 new pieces and Hausa `j̰` byte fallback (`20261205_sol_g2p_foundation/REPORT.md:§3-4`).

9. **Stage 9 — STIT Infrastructure Hardening (Dec 3–6):**  
   `mynah-stit` grew into a comprehensive CPU integrity & regression suite (`training-contract`, `coverage-loss`, `speech_bounds`, `contrast-validate`, `calibrate-recognition`, `ipa-seg/1`, `regress --adaptation backbone` with 6 mandatory dimensions including short-stratum `eos_calibration`), pinned across both DGXs (`986d853` / `7f6e7d10`) with fail-closed `check_source_identity.py`.

10. **Stage 10 — English-24L UPB-Native Foundation Campaign (Dec 5–6):**  
    Following Sol's Dec 5 review (`20261205_sol_g2p_foundation/REPORT.md`), launched matched joint training from `english_2026-09_24l` (`778b53db…`) on 7 languages (`en,it,hi,xh,yo,sw,cs`, 2,528 rows, held-out `rw`) comparing Arm B (`contextual_atomic_only`) vs. Arm C (`contextual_factorized`) to 8K steps, plus 2K→+4K reduced-LR forks (`2.5e-6 / 1.25e-4`), morning STIT readouts (later found to use the buggy CPE-only overlay), and Dec 6 full-checkpoint controllability and Tamil/Kabyle donor-access probes (`20261206_upb_controllability/REPORT.md`).

### 2.2 Historical Claims: Withdrawn / Superseded vs. Still Valid

| Historical Claim | Status | Exact Correction / Controlling Evidence |
|---|---|---|
| `C11–C25` prove Mixed23 lacks local contrast realization | **SUPERSEDED (CONFOUNDED)** | Unguided `cfg=1.0, eos=-4.0` babble on OOD strings; CTC 1-frame occupancy is peakiness (`FINDINGS.md:457-474`). |
| Old `P5a` (`D06`), `P5b` L14 analogy, `C24` "no alignment heads" | **WITHDRAWN** | Invalid probe / 384-head averaging (`FINDINGS.md:40-46`). Replaced by 1,000-row `P5a` (L10 `.524`). |
| `B24–B27` tested segment-interface migration | **RECLASSIFIED (SMOKE)** | Kept SentencePiece IDs/spans (`STATE.md:579`). |
| `R1tb`: Tamil retroflexes fail on novel words | **SUPERSEDED (EVAL DEFECT)** | Weak band-energy probe (AUC `.72`); L12 probes showed novel `ɖ/ʈ/ɭ` at ceiling & `ɻ .10→.81` (`ACQUISITION_PLAYBOOK.md:§1`). |
| `L1/F2` unseen-language/family transfer = feature composition | **CORRECTED** | Shuffled controls (`L2/L3/F4`) transferred equally → interface effect (`DIRECTION_20261203.md:§1.3`). |
| `mixed23_exposure.json`: zero ejectives; Mixed23 has `q` | **INVALIDATED** | Lossy `phone_string` stripped 84,404 `ʼ`; 96% of `q` is defective Korean (`.0024` posterior, `DONOR_ATLAS.md:§2-3`). |
| `G9`: corrected replay removes all damage; replay-only harmless | **CORRECTED (PARTIAL)** | Corrected replay-only still FAILS empties (`+.106–.132`) and content (`kab 4K +.068`, `CROSS_REVIEW.md:§2`). |
| `VI-B CC` "SUCCESS" on voice invariance | **RETRACTED** | Host `.204 = VD .204`; donor competence collapsed `.510→.214` (`20261204_audit/CROSS_REVIEW.md:§1`). |
| `P-DOSE` acoustic identity confirmed; "saturating" | **CORRECTED** | Still rising at 1.25; sham also shifted vowel F2 `-49 Hz` (`20261204_audit/CROSS_REVIEW.md:§4`). |
| `ER-F` (`B11+F`) ready for alpha listening | **PUT ON HOLD** | Pooled PASS hid Polish Item-1 8-vowel loop (`PER .79`) and `7/460` continuations (`NEXT.md:3356`). |
| `B30U-S` Tamil `ɭ|l` gain `+.13` | **SUPERSEDED (SCORER V2)** | `cmerge-readout/2` dropped 83 rejected medial tokens → `−.059 [−.462,.200]` (`NEXT.md:3605`). |
| Dec 6 morning B/C free-running readouts (`PER_LANGUAGE.md`, listening pack, `C_lr_cum4K` selection) | **INVALIDATED (NEW AUDIT FINDING)** | `run_upb_native_freerun.sh` overlaid `cpe.*` ONLY onto unmodified English 24L `flow_lm` + `neon-orig` v1 (`train_upb_native.py:328`, `run_upb_native_freerun.sh:16-98`). |

---

## 3. Previous Independent Research Ideas vs. Actual Experimental Evidence

### 3.1 Master Idea-to-Evidence Mapping

*(Note: "Astra" was explicitly audited across all local directories; per `reviews/20261205_overnight/PROPOSALS_RECOVERY.md:8`, zero standalone Astra files exist.)*

| # | Proposal & Originator | Mechanism / Hypothesis | Status | Exact Experiment IDs & Quantitative Outcomes | UPB-Native Outlook |
|---|---|---|---|---|---|
| 1 | **Contextual Factorized CPE + Multi-Layer Distill** (`Neon H2/Exp2`, `Fable E5`) | 887K articulatory MLP + `LanguageFiLM` + 2× `ConvNeXt1d` distilled to frozen Mixed23 L4/L12/`z` | **Supported** (access/retention only) | `R3-neon-exp2-*`, `UPB-23` (`R1x` clean `−.005`), strict `N3–N5` (`ɡ .856`, `ʒ .886`, `ɲ .40–.63` vs. shuf `≈0`) | **Core of UPB-native Arm C**, now jointly trained (needs symmetry/schema v3 fixes) |
| 2 | **Mixed-Seg / Compact-Gesture Migration w/o LUT Reset** (`Fable P1`, `Fable×Neon M1`, `DeepSeek pkgA/B1`) | Re-key existing Unigram rows to phone/gesture units without resetting table | **Invalidated by defect / Inadequately tested** | `B24–B27` (invalid), `B30–B39/B45` (duration blow-up), `FABLE-P1` (`+.010–.036` PER, no caps), `DS1R4/DS2R4/DSA1–6` (TF only) | **Bypassed** by UPB-native clean start; ID-parity audits reusable for schema morph |
| 3 | **Init × Input 2×2 (Eng24L vs. Mixed23 × Atomic vs. UPB)** (`Fable E7`, `DeepSeek I13`, `Sol A30 / Report §5.3`) | Isolate ancestry from representation in matched joint training | **Partially implemented / Tested inconclusive** | `UPB-NATIVE-{B,C}` (only Eng24L B/C ran; no Arm A or shuf-C; morning free-runs invalidated by overlay bug; TF `2K` min `0.273`) | **Active platform**—must add Arm A, shuf-C, fixed B/C parity, and full-ckpt eval |
| 4 | **Held-Out Untrained Feature Composition (`U3`, `A20`, `A20P`, `A20H`)** (`DeepSeek E10`, `Fable E8`, `Sol A20/P/H`) | Compose new feature (`ˤ`) to unseen phone (`ðˤ`) across held backbone | **Mixed:** `U3/V0` **Supported** (access); `A20` **Rejected (specific config)**; `A20P` **Supported**; `A20H` **Inadequately tested** | `U3` `.249` (29% ceil); `A20` HO `.046 < SH .169` (`FAIL`); `A20P` piece `ˤ` `+.1475 [.111,.186]` (`PASS`); `A20H` eval rebasing (`EXPERIMENTS.jsonl:405`) | **High priority:** integrate `A20H` explicit modifier lane + Schema v3 into UPB-native |
| 5 | **Feature Schema v3 (Phased Events + 4-State Masks)** (`Sol NEXT_TRAINING_PLAN §6`) | Ordered multi-event gestures (`k͡p`, `t͡ʃ`, clicks) + `present/absent/unknown/inapplicable` masks | **Never implemented** | Zero code in repo; `train_upb_native.py:78` uses flat `feature_version=2` | **Critical enabler** for clean UPB-native multilingual supervision |
| 6 | **Per-Language Narrow Phone Tables / Clean-Room G2P v2** (`Fable×Neon M2`, `Sol G2P`) | Replace aliased legacy G2P with consistent MIT v2 canonical IPA packs | **Rejected (Mixed23 2K/4K direct migration)**; **Supported** for clean-room training | `G2PMT 2K` `FAIL` (YO dur `.865`), `4K` `FAIL` (SW gross `12→17`, CER `+.0535`); `G2P-CROSS` `ha/zu/rw/yo` `E2 GAIN` | **Directly enabled by UPB-native** (eliminates Mixed23 alias debt) |
| 7 | **Negative / Contrastive Phonetic CFG** (`Neon Road A/Exp1A`, `Fable P3b`) | Push away from twin branch (`z_pos − γ(z_neg − z_uncond)`) with zero training | **Supported (narrow)** / **Inadequately tested** | `G1b–G3` (`ɲ .53→.74`, hurts non-deficit); `P3B-GPU-R1` running (`EXPERIMENTS.jsonl:401`) | Cheap zero-training access oracle for UPB-native (requires CFG-trained backbone!) |
| 8 | **Velocity-Space CFG, EOS-Decoupled CFG, Multi-Step LSD** (`Neon Exp3a`) | Apply CFG in velocity space `v_θ`, decouple `out_eos(z_pos)`, test `n_steps ∈ {2,4}` | **Invalidated by defect** (velocity pilot); EOS-decoupled & multi-step **Never implemented** | `G01/G02` (`DIAGNOSTIC_COMPLETE_CONFOUNDED`, 2 Alba variants); `K1-neon-exp3a` (`INCONCLUSIVE`) | Revisit ONLY if CFG-trained UPB-native exhibits CFG-induced EOS shrinkage |
| 9 | **On-Policy Rollout / Guidance Distillation ("D1 for Phonetics")** (`Neon Road C/Exp1B`, `DeepSeek D1-analogue`) | Distill best guided rollouts (`selected_sft` / `flow_dpo`) into single-branch weights | **Invalidated by defect** (`G2`); **Supported narrow / Inconclusive ext** (`G6/G7`); Flow-DPO & latent editor **Never implemented** | `G2` (prompt leak/drift); `G6/G7b` (`ɲ .40/.45→.59/.60`, `γ0 .43`); `R4_g7` `DiD +.034 [−.069,+.155]` (contaminated prompts) | **Prematurely parked**; high upside once UPB-native has clean prompts + calibrated probes |
| 10 | **Voice-Prefix Disentanglement Diagnostic & Perceiver Resampler** (`Neon Exp3b`, `Sol V3/A31`) | Scramble/reverse prompts; replace 128-frame voice prefix with permutation-invariant `K`-token resampler | `U2/VI-A` **Supported** (L6–11 voice gate); `A31` 4-slot pool **Rejected (specific config)**; Perceiver `K=8–32` **Never implemented** | `U1/H1KV-x` DID `+.313`; `U2` scramble DID `+.198`; `VI-A` L6–11 `+.173` (68%); `A31` pool `−.034/−.019` (`FAIL`) | **Much more feasible in UPB-native** (joint training from step 0 vs. frozen-backbone retrofit) |
| 11 | **Prompt Dropout, Layer Freezing & Consistency (`VI-B`, `A31F`, `A40F`, `V4`)** (`Sol`, `Neon H5`) | Break voice-gating via voice dropout, L0–11 freezing, or 2-prompt MSE | `FZ/FZ2/A31F` **Rejected (specific config)**; `VD/CC/A40F` **Tested inconclusive**; contrast-only `V4` **Never implemented** | `VI-B` `VD .204` (`+.071`), `FZ2 +.010`, `CC` donor collapse `.214`; `A31F` donor `.884 < .90` (`FAIL`); `A40F` `−.010` | Whole-utterance MSE/LoRA dropout failed; **contrast-only `Δh` consistency (`V4` / Proposal 2)** untested & well-matched to UPB-native |
| 12 | **Contrastive Twin Margin (`KC`) & Shared-Noise Minimal Pairs** (`Campaign KC`, `Neon 6.4`, `Sol V5`) | Hinge margin on `L_flow(true) − L_flow(twin)` with shared noise | `KC` **Supported** (twin specificity); generalized phone-local `Neon 6.4/V5` **Never implemented** | `PX-kab` `KC` `h` FA `.492→.039` (`−.218` vs. base); replay length `−.069` (74–90% reduced trailing silence) | **Immediate high-leverage addition** to UPB-native acquisition arms |
| 13 | **Multi-Donor Redundancy (`U7/A10`) & Set-Cover Donor Curriculum (`D0–D4`)** (`Sol`, `Neon §9`, `DeepSeek E-XFER`) | Acquire feature from ≥2 languages (`kab+ar`) to break single-donor binding | `U7G/A10` (Mixed23 LoRA) **Rejected (specific config)** on EU host probe; clean set-cover `D0–D4` **Never implemented** | `U7G` native `kab .65–.73`, `ar .46–.65`, host near floor; `A10` host `.038/.010/.038` vs. base `.034` (`FAIL`) | **Core untested hypothesis of UPB-native** (joint multi-donor learning from Eng24L) |
| 14 | **Per-Head Monotonic Alignment (`AEAM`) & Training-Only Prior** (`Neon H1/Dir 5`, `Fable E2/M3`) | Extract 24×16 text-normalized attention; regularize top-K monotonic heads to beat 50-token wall | **Partially implemented / Inadequately tested** (`B18`); alignment prior **Never implemented** | `B18` 24×16 guided baseline (median all-head mass `.059`, fused tokens, no causal/held-out test or EN24L control) | Cheap 30-min diagnostic on UPB-native; needed if compact segments exceed 50 tokens |
| 15 | **Auxiliary Mid-Layer Phonetic Grounding (`SPARC` → `XLS-R REPA`)** (`Neon H3/Dir 7`, `Fable §3.3`) | Align rank-64 subspace of mid-layer `h` to multilingual SSL teacher (deleted at inference) | `SPARC` **Genuinely contradicted** (25 Hz Nyquist/coverage); `XLS-R REPA` **Never implemented** | Local audit confirmed XLS-R L12 probes hit AUC `.92–1.00` on `ta/kab` & `.999` `cs ř`, `.887` `yo` tone | **High-leverage for UPB-native** (accelerates convergence & sub-frame grounding with 0 serving cost) |
| 16 | **Teacher-Forced Counterfactual Swap (`Fable E3 / P3a`)** (`Fable`) | Measure localized TF flow-loss delta under single-phone swaps | **Supported** (TF diagnostic only) | `P3A-GPU-R1` (36 s, 220 records): `a↔i` localized, `t↔d` & `k↔ɡ` strongest, rhotics mixed | **Immediately run (36 s!) on UPB-native checkpoints** to map learned access |
| 17 | **Layerwise Probing (`P5a`), Causal Steering (`P5C3`), Feature Dose (`P-DOSE`), SAE** (`Fable`, `DeepSeek`, `Sol`) | Probe L0–23 linear phonetic structure; sweep 1-bit feature columns | `P5a` **Supported**; `P-DOSE` **Supported (probe) / Inconclusive (acoustics)**; `P5C3` **Inconclusive**; `SAE` **Never implemented** | `R3-P5A` L10 `.524` (null `<.039`); `P-DOSE` `ðˤ +.176`, `zˤ +.625`, `ta ɖ +.848` (sham shifted vowel F2 `-49 Hz`) | Run `P5a` + `P-DOSE` on UPB-native C to test whether joint training builds true articulatory control vs. memorization |
| 18 | **Oracle Latent Splice / Codec Ceiling & Output-Space Latent Editor** (`DeepSeek §1.3, E1, E4`) | Splice real phone Mimi latents into generated trajectories; post-hoc latent editor | **Never implemented** (only `C15` 1-frame duplication ran) | `C15` proved 80-ms frame edit survives Mimi cleanly (prefix MAE `0.0`); real-phone splice never run | Fast 20-min diagnostic if a sub-frame contrast (clicks/VOT/trill) fails in UPB-native |
| 19 | **Task-Vector / Layer-Selective Merge & PCGrad (`DeepSeek E7`, `Neon Dir 6`, `C-MERGE`, `B-LAYER R2`)** | Merge specialist deltas or project conflicting gradients (`PCGrad`) | `C-MERGE/B25/B30*` **Rejected (specific config)**; `B-LAYER R2` **Tested inconclusive**; `PCGrad` **Never implemented on GPU** | `B-LAYER R2` exploratory dev PER worse than base (`base .2468` vs. `LS .2882/NMS .2863/Sparse .3113`); `BC5` smoke `|cos| ≤ .03` | Largely mooted by joint UPB-native training; keep asymmetric PCGrad only if sequential donor replay conflicts |
| 20 | **Low-Rank Typological `E_lang` + Episodic Compositional Meta-Training** (`Neon Dir 4 & Dir 8`) | Rank-16 shared `LanguageFiLM` basis (32 B/lang) + LOCO meta-episodes | **Never implemented** | Not yet built; `LanguageFiLM` is currently fixed `nn.Embedding(8, 256)` | **Directly solves UPB-native's 7-language blocker & MLP memorization** |
| 21 | **Free-Running EOS Head Refit (`D1`, `TAE2`, `ER-R`) & CFG+Depth Distillation (`6L–12L`)** (`Campaign D1`, `Neon 2D`) | Refit 1,025-param `out_eos` on free-running states; bake CFG into 6L–12L student | `D1` on Mixed21 **Supported**; `TAE2` **Invalidated by defect** (10 s vs. 5 s prompt mismatch); CFG baking **Never implemented** | `R2h` caps `15–20% → 0%`; `TAE2` failed content `+.038` from prompt mismatch | Essential final stage for UPB-native deployment into `mynah-tts` C11/CUDA |

### 3.2 Self-Critical Audit of Earlier Neon Proposals

Applying the same skepticism to my own November 30 proposals (`NEON_INDEPENDENT_ML_RESEARCH.md`, `NEON_CROSS_analysis_v2.md`, `NEON_RESEARCH_BLUEPRINT.md`):

- **What held up strongly:** The forensic code audit (unguided `cfg=1.0`, zero-positive EOS bug, `A07` white noise, Phase 8 duplication, CTC peakiness); **Contextual Phonetic Encoder (`CPE`)** (which became `UPB-23` and now UPB-native Arm C); **re-normalizing `out_proj` to LUT norm ~32**; **identifying voice-prompt accent hijack** (subsequently proved as the #1 bottleneck in `H1KV-x` and `VI-A`); and **replacing SPARC with multilingual XLS-R SSL**.
- **Where earlier Neon proposals were wrong, flawed, or over-engineered:**
  1. **`encoder.py` symmetry bug (MY OWN CODE!):** The `ContextualPhoneticEncoder` I designed in `neon-experiments/exp2` (`encoder.py:256-300`) is the exact module that **silently dropped `word_initial` and `word_final` from `contextual_atomic_only` (Arm B)**, creating an unfair comparison when reused verbatim in `train_upb_native.py`, and failed to fall back to `base_segment_key` on OOV segments!
  2. **Overclaiming flat-feature compositionality:** My `exp2` hypothesis assumed a 2-layer nonlinear MLP over 87 binary features would generalize compositionally to unseen feature conjunctions. **`A20` directly refuted that assumption on a held-out backbone** (`HO .046 < SH .169`), while `A20P` (`+.1475`) showed explicit modifier decomposition beats pooled MLPs. A nonlinear 89K-param MLP over ~200 binary vectors has **too much capacity to memorize conjunctions** and **no structural bias toward additivity**.
  3. **Premature advocacy of SPARC (`H3`), AEAM dwell steering (`H1`), and soft-gated LoRA packs (`H4`):** Rightly dismantled by Fable's cross-review (SPARC 25 Hz Nyquist/coverage; dwell stuttering; non-zero soft gates) and still unnecessary in the primary UPB-native path.
  4. **Over-broad `LanguageFiLM` parametrization:** Storing independent `(γ, β) ∈ ℝ²⁵⁶×ℝ²⁵⁶` per language (`encoder.py:82-83`) directly created the **fixed 7-language schema blocker** now stalling UPB-native donor admission (`DONOR_READINESS.md:33-45`).

---

## 4. Critical UPB-Native Implementation Audit (December 5–6)

### 4.1 Line-by-Line Audit of `train_upb_native.py` and Runners

| Component | Exact Code Reference | Verified Implementation Fact | Scientific Impact |
|---|---|---|---|
| **CFG Training Dropout** | `train_upb_native.py:179`, `:104-133` | `text_dropout=0.0, voice_dropout=0.0`; `native_loss` NEVER computes an unconditional pass | **CRITICAL DEFECT.** Backbone updates for 8,000 steps purely conditionally, while `eval_cpe_free_running.py:57` evaluates at `cfg=2.0`, extrapolating against an untrained/drifted `[bos_before_voice]` branch! |
| **Optimizer & LR Ratio** | `train_upb_native.py:71-73, 248-253, 364-373` | `lr_backbone=1e-5` (fork `2.5e-6`), `lr_encoder=5e-4` (fork `1.25e-4`), `wd=0.0`, 200-step warmup, **constant LR (no decay)**, no EMA; redundant manual LR + `LambdaLR` | Official `finetune_language.yaml:2-3,29` explicitly warns: *"Keep lr at 2e-4: the text embedding starts random, so the backbone has to move with it."* Using 20× lower backbone LR + 50× higher encoder LR + `wd=0.0` forces the encoder to overfit a sluggish English backbone. |
| **Flow Variance & Batch Size** | `train_upb_native.py:70, 179` | `batch_size=8`, `flow_batch_multiplier=1` (vs. official `64 × 4 = 256` flow draws/step) | **32× higher LSD gradient variance** per update, noisier velocity targets on rare phones. |
| **Joint Gradient Clipping** | `train_upb_native.py:372` | `clip_grad_norm_(list(model.parameters()) + list(cpe.parameters()), 1.0)` | Couples 316M backbone and 887K CPE norms; large early CPE gradients throttle backbone updates (or vice versa). Should clip param groups separately. |
| **Data Exposure / Overfitting** | `EXECUTION.md:107-111`, `train_upb_native.py:352-361` | 2,528 rows across 7 languages (~361 rows/lang); 8K steps × batch 8 = **25.3 full epochs** (incomplete tail batch dropped; `completed_passes` off by +1 at start) | Classic memorization past ~6 epochs (2K steps): dev `0.273 → 0.354`, host `0.455 → 0.611`. |
| **Unused Dead Parameters** | `train_upb_native.py:244-245` | `for p in model.parameters(): p.requires_grad_(True)` leaves `flow_lm.conditioner.embed.weight` (`4,097,024` params) trainable despite `None` gradient | Wastes checkpoint/optimizer bookkeeping; benign for numerics only because `wd=0.0`. |
| **B vs. C Asymmetry** | `encoder.py:171-196, 256-300` | B drops `word_initial`/`word_final`, drops OOV segments to zero vector (`padding_idx=0`), and has ~25–51K fewer params (`26` vs. `33` tensors) | **Violates Sol preregistration (`REPORT.md:106`).** B and C are NOT a fair representation comparison. |
| **RNG Stream Divergence** | `train_upb_native.py:203, 229-233` | Different `cpe` param tensor shapes consume different numbers of PyTorch RNG draws before step 1 | Python `random.shuffle` batch order stays identical, but LSD flow noise draws diverge from step 1. |
| **EOS Supervision (`E4`)** | `distill.py:38-71`, `train_upb_native.py:113-120` | `make_cpe_batch` appends `+1` terminal invalid slot (`check_e4_mask` enforced); `shifted` mask gives every row 1 positive EOS target | **SOUND.** The historical Nov 30 zero-positive EOS bug is properly fixed in `train_upb_native.py`. |
| **Morning Free-Run Overlay Bug** | `run_upb_native_freerun.sh:14-22, 71-98` | Loaded ONLY `cpe_checkpoint_*.safetensors` (`cpe.*` only) onto unmodified base `english24l` + imported `neon-orig` (v1!) | **TOTAL INVALIDATION** of all 14 morning free-run milestones, both Italian probes, all morning PER/STIT tables, and the local listening pack! |
| **Full-Checkpoint Runner** | `run_upb_native_joint_freerun.sh:48-61` | Loads `full["model"]` (`flow_lm.*`) via `tts.flow.load_state_dict(model_state, strict=True)` + uses `neon-experiments-fixed` | **Fixes overlay bug**, EXCEPT fails to patch `self_prompt` (`[REMOTE-UNVERIFIED]` target-audio prompt leak risk on controllability pairs!). |

### 4.2 Direct Answers to the Nine Core UPB-Native Audit Questions

1. **Do B and C constitute a scientifically fair representation comparison?**  
   **No (`[VERIFIED]`).** Arm B loses all word boundaries (`word_initial`/`word_final`), maps every unseen `(base × modifier/stress)` to exact zero without base fallback, and has ~25–51K fewer parameters than Arm C. Fixing B requires either adding a dedicated 2-bit word-boundary embedding `(w_init, w_final) → d_enc` to B (or explicit `<WB>` tokens in both B and C), plus a `base_segment_key` fallback and capacity-matched `shuffled_features` control.
2. **Does the training objective actually encourage compositional phonetic intelligence?**  
   **No (`[VERIFIED]` / `[INFERRED]`).** `native_loss` is pure i.i.d. teacher-forced `flow_loss + 0.1 * eos_loss`. There is zero feature dropout, zero additive/structural bottleneck, zero contrastive twin margin, zero cross-language/cross-speaker invariance term, and zero compositional holdout pressure.
3. **Can C simply learn an alternative contextual embedding code without meaningful phonetic structure?**  
   **Yes (`[INFERRED]`).** With 89,088 parameters in `feat_mlp` (`87 → 256 → 256` with GELU) plus 529,408 parameters in 2 `ConvNeXt1d` blocks memorizing ~150–250 distinct training segments over 25 epochs, C has >350× more parameters than unique segments. Without a `contextual_shuffled_features` control and a `P-DOSE` 1-bit intervention test on C, there is zero proof that C's 8K weights use compositional geometry rather than memorized bit-pattern hashes.
4. **Are acoustic and representation learning sufficiently disentangled?**  
   **No (`[VERIFIED]`).** Both `model` (316M) and `cpe` (887K) update simultaneously from step 1 with a 50:1 LR skew (`5e-4` vs. `1e-5`), zero warm-start alignment of `cpe` to the English 24L acoustic manifold, and zero separation between voice-prefix conditioning and phonetic conditioning.
5. **What explains the common held-out deterioration after 2K steps?**  
   **Small-corpus memorization compounded by optimization settings (`[VERIFIED]` / `[INFERRED]`):** 2,528 rows × batch 8 → step 2K = 6.3 epochs, step 8K = 25.3 epochs, with `weight_decay=0.0`, constant LR, no EMA, and no CFG dropout. Both B and C deteriorate identically (`dev`: C `0.273→0.354`, B `0.274→0.350`; `host`: C `0.455→0.611`, B `0.456→0.617`), proving it is a shared training-recipe/exposure effect, not a representation effect.
6. **Does the reduced-LR result support a meaningful training strategy?**  
   **Partially—it confirms LR/overfitting sensitivity, NOT a winning recipe (`[VERIFIED]`).** Forking at 2K with 1/4 LR (`2.5e-6 / 1.25e-4`) prevented the severe 6K blow-up (`dev 0.2734` vs. `0.2958`, `host 0.4649` vs. `0.5123`), **but did not beat the 2K parent itself** (`2K: dev 0.27286, host 0.45490` → `+4K fork: dev 0.27336, host 0.46494`). Real improvement requires **more unique data per language** (2,528 rows is ~10× too small for 316M joint fine-tuning), **cosine LR decay + weight decay + EMA**, **`text_dropout=0.2, voice_dropout=0.2`**, and **`flow_batch_multiplier=4`**.
7. **Does the native architecture improve on the historical post-hoc UPB interface?**  
   **Unestablished (`[VERIFIED]`).** Architecturally it removes Mixed23's label aliases and Unigram lock-in, which is a major structural advantage. Empirically, **no valid full-checkpoint free-running comparison** has yet been run on the 7 training languages, held-out `rw`, or calibrated contrasts against Mixed23/UPB-23 (and the 7-language pilot had only 2,528 rows vs. Mixed23's 112,211 unique utterances).
8. **Does the full-checkpoint evaluator correction invalidate earlier conclusions?**  
   **YES—completely for all morning free-running tables (`[VERIFIED]`).** Specifically:
   - **Invalidated:** All duration, cap, empty, trail, pause, early-end, XLS-R PER, and STIT `regress` results in `20261205_upb_native_overnight/EXECUTION.md:64-98,174-187`, `20261206_upb_morning/REPORT.md`, `PER_LANGUAGE.md`, `SUMMARY.json`, the Italian 4K probe, and the local listening pack.
   - **Still valid:** Teacher-forced dev/host loss curves (`EXECUTION.md:44-51,165-169`, computed inside `train_upb_native.py`) and the 7 full-checkpoint panels in `20261206_upb_controllability/REPORT.md` (subject to verifying remote `self_prompt` handling).
9. **Does current evidence justify selecting `C reduced-LR cumulative-4K` (or any checkpoint) as parent?**  
   **No (`[VERIFIED]`).** First, `C reduced-LR cumulative-4K` (`0993aee4…`) was selected based on broken CPE-only overlay cap rates (`20261206_upb_morning/REPORT.md:98-104`). Second, **every** Dec 5–6 UPB-native checkpoint was trained with `text_dropout=0.0, voice_dropout=0.0` (broken CFG manifold) and `word_boundary`-asymmetric Arm B over only 2,528 rows. **Re-evaluating existing checkpoints at `cfg=1.0` vs. `cfg=2.0` with the full-checkpoint runner is mandatory** before deciding whether to reuse `C 2K` / `C LR-4K` for a quick schema-morph smoke or immediately launch a clean CFG-enabled, larger-data UPB-native v2 parent!

---

## 5. Tokenizer and Representation Architecture Audit

### 5.1 Verified Vocabulary & Embedding History

Pocket's `LUTConditioner` (`.work/research-src/pocket-tts/pocket_tts/modules/text_conditioner.py:139`) always allocates `nn.Embedding(n_bins + 1, dim)` (`+1` for pad ID `n_bins`), and `JsonTokenizer.__init__` (`:61-64`) asserts `nbins == tokenizer.get_vocab_size()`.

| Checkpoint Lineage | Tokenizer | `n_bins` | `flow_lm.conditioner.embed.weight` | Reason / Notes |
|---|---|---:|---|---|
| **English 24L** (`db04f0e6…`, SHA `778b53db…`) | English Unigram `tokenizer.json` (`f498428e…`) | `4000` | `(4001, 1024)` `F32` (4.10M params) | Upstream Kyutai orthographic subwords; 87/87 Mimi tensors bit-identical to Mixed23 (`a30/register.json:54-87`). |
| **EU14 V1** (`v1-eu14-s9-15000`) | AfricaTTS `ipa_sp4000.json` | `4000` | `(4001, 1024)` `F32` | Had 22–36% byte-fallback on EU/SW due to missing IPA chars. |
| **Mixed21 / Mixed23 V3** (`08d0698a…`) | `ipa_sp4000_v3.json` (`d2acc81a…`) | `4006` | `(4007, 1024)` `F32` (4.10M params) | `tokenizer_extend.py` appended 6 high-freq pieces at IDs 4000–4005 (`ˈ`, `ˌ`, `ø`, `ɵ`, `̝`, `ɳ`), cutting tokens 12.5% and byte-fallback to 0% (`docs/phoneme-tts-training.md:266-282`). |
| **UPB-Native B & C** (Dec 5–6) | English `tokenizer.json` (`f498428e…`) | `4000` | `(4001, 1024)` `F32` (**unused in forward**) | Restored `--n-bins 4000` in commit `27716b0` to fix crash against `eval_cpe_free_running.py`'s legacy default `--n-bins 4006`. |

### 5.2 Exact End-to-End Tensor Flow (Current UPB-Native)

```text
IPA string (e.g. "kˈaːza")
  │
  ▼ [phonetics.py:214-277] — IDENTICAL FOR B AND C
NFC normalize → ASCII 'g'→'ɡ' → whitespace split → NFD scan:
  attach ˈ/ˌ and v2 ᵑ/ᶢ as prefix; attach combining, ties (͜͡\u200d), tones, spacing mods as suffix
  → SegmentToken(text, word_initial, word_final) × L_b  [NO whitespace token emitted!]
  │
  ├──── ARM B (contextual_atomic_only) ─────────┐   ┌──── ARM C (contextual_factorized) ────┐
  │ seg_ids = seg_to_id.get(tok.text, 0)        │   │ features = segment_feature_vector(    │
  │   [B, L] int64  [DROPS word_initial/final!] │   │   tok.text, w_init, w_final, v=2)     │
  │   [OOV → 0 = permanent zero vector!]        │   │   [B, L, 87] float32 (open-vocab!)    │
  │ atomic_embed(seg_ids) * mask                │   │ feat_mlp: 87→256→LN→GELU→256→LN       │
  │   nn.Embedding(V+1, 256, padding_idx=0)     │   │   89,088 params                       │
  └─────────────────────┬───────────────────────┘   └───────────────────┬───────────────────┘
                        └───────────────────────┬───────────────────────┘
                                                ▼ h: [B, L, 256]
  LanguageFiLM (gamma, beta: nn.Embedding(8, 256), zero-init, lang_dropout=0.4, id=0→exact identity)
    → 2× MaskSafeConvNeXt1dBlock(d=256, k=3 then k=5, RF=7 segments, expansion=2, res_scale=0.5)
    → LayerNorm(256) → Linear(256→1024) → L2-normalize → * out_gain (~32.0) * mask
                                                │
                                                ▼ text_emb: [B, L, 1024]  (flow_lm.conditioner BYPASSED!)
  [distill.py:74-115 / serving_bridge.py:74-125]
  Prefix: [bos_before_voice (1,1024), speaker_proj(voice_latents) (Tv,1024), text_emb (L,1024)]
  Train:  concat [prefix, input_linear([bos_emb, norm_latents[:-1]])] → 24L StreamingTransformer → out_norm → z [B,T+1,1024]
          ├─► out_eos(z) → E4 shifted-mask BCE (weight 0.1)
          └─► flow_net(z[mask], s, t, noise) → 1-step LSD loss (6-block AdaLN MLP, d=512, 32-D latent)
  Infer:  [cond, uncond=[bos_before_voice]] right-aligned (CFG=2.0!) → 24L KV-cache decode → lsd_decode → Mimi (24kHz)
```

### 5.3 Five Active Code Paths Still Coupled to Legacy Tokenizer / Discrete IDs (`[VERIFIED]`)

Although Arm C bypasses `flow_lm.conditioner.embed` in `native_loss` and `generate_with_cpe`, **five active paths still depend on the discrete tokenizer**:
1. **Model instantiation & checkpoint loading** (`train_upb_native.py:186,207`; `batch.py:196-200`): requires `tokenizer.json` with `n_bins == vocab_size` and loads the unused `(4001, 1024)` `conditioner.embed.weight` under `strict=True`.
2. **Norm-scale initialization** (`train_upb_native.py:231`): reads `median(||conditioner.embed.weight||_2)` to initialize `cpe.out_gain`.
3. **Manifest audio caching** (`train_upb_native.py:236-239` → `train_cpe_distill.py:147`): calls English `tokenizer.encode(r["ipa"])` on every train/dev/host row to populate unused `batch.teacher_tokens`.
4. **Evaluator baseline** (`eval_cpe_free_running.py:144-169`): computes `unigram_len` and generates `teacher_unigram` using English 24L's orthographic tokenizer on IPA strings.
5. **Production streaming engine** (`hybrid/tts/phonemes/batch.py:257,737`): `PhonemeBatchTTS.stream` and `ContinuousPhonemeTTS.admit` hardcode `fl.conditioner(self.tokens(ipa))`—no UPB/CPE serving path exists in `hybrid/tts/phonemes/` yet.

### 5.4 Recommended Clean Architecture & Functional Analysis of Language Conditioning

1. **Retire `LUTConditioner` cleanly after weight initialization:** Keep `conditioner.embed` ONLY inside a one-time `init_from_pocket_24l()` loader (extracting `target_norm` scalar `32.0` into `CPEConfig`), then strip `conditioner.embed` from UPB-native's `TrainableTTS` wrapper (saving 4.10M dead params and eliminating `tokenizer.json` from training, caching, and inference). Add a `prefix_encoder` hook to `PhonemeBatchTTS` / `ContinuousPhonemeTTS` (`batch.py:257,737`) so UPB-native shares the exact batched streaming and CUDA-graph decode loop with 0 extra per-frame FLOPs.
2. **Functional Analysis of Language Conditioning (`LanguageFiLM`) — Do NOT Simply Delete It:**
   - *What language conditioning is NOT for:* Phonemic realization of distinct sounds (`es r` vs. `it ɾ`, `zu ɓ` vs. `am b`) must live in narrow canonical IPA, not in a language ID. Moreover, `H1` proved `LanguageFiLM` had `0.000` effect on acquired Kabyle `q/zˤ` reuse (voice dominated).
   - *What language conditioning IS genuinely needed for:* Continuous sub-phonemic **base of articulation** (French/Italian dental `/t/` VOT ~12 ms vs. English alveolar `/t/` VOT ~25–70 ms, vowel formant dispersion, phrase-level rhythm/intonation) when cloning a foreign voice prompt (`alba` speaking Yoruba or Italian)—otherwise the model must steal rhythm/VOT from the foreign voice prompt!
   - *Cleaner design:* Replace fixed `nn.Embedding(N_lang + 1, 256)` (which crashes on every new donor language!) with a **Factorized Low-Rank Typological Basis + Phonetic-Context Inference**:
     $$\gamma(\ell) = w(\ell)\, B_\gamma, \quad \beta(\ell) = w(\ell)\, B_\beta, \qquad w(\ell) \in \mathbb{R}^{R}\;(R=16), \quad B_\gamma, B_\beta \in \mathbb{R}^{16 \times 256}$$
     with (i) `lang=None` structurally exact identity (`w(0)=0`, `lang_dropout=0.4–0.5`), (ii) **optional typological initialization** (nearest neighbor or explicit phonological-inventory summary vector computed directly from the utterance's IPA stream so unseen languages get zero-shot prosodic calibration without adding table rows!), and (iii) dynamic schema-safe row appending (`add_language(lang_code, init_vec=zeros)` preserving all existing weights and optimizer state).

---

## 6. Phonetic Frontend, G2P Tables, and Feature Schema Assessment

### 6.1 Linguistic Audit of the Clean-Room v2 Frontend (`8b6cc4b`, `g2p-v2-frontend-rc-20261205`)

The shared engine (`labs/phoneme_tts/ipa_words.py`, `rule_g2p.py`, `ipa_structure.py`, `hybrid/tts/phonemes/frontend.py`) cleanly eliminates runtime `africa-g2p` (`8666e8b`) and in-process `libespeak-ng` (`inproc_build.py:53-55`), and produces **0 parser unknowns and 0 exact vector collisions** across 195 distinct segments in the 9 relabelled packs (`20261205_sol_g2p_foundation/REPORT.md:48`). However, deep linguistic inspection reveals concrete defects that matter for training a new acoustic foundation:

| Phonetic Dimension | Verified Findings & Concrete Defects | Exact Code / Evidence Reference |
|---|---|---|
| **Phoneme vs. Allophone** | Zulu `p,t,k → pʼ,tʼ,kʼ` abstracts over medial lenis `k` and omits depressor phonation on `d,g,v,z,j,dl,hh,mb`; Amharic intervocalic `b→β` fires across lexical geminates; Kinyarwanda `Cw/Cy → Cʷ/Cʲ` collapses stop/nasal fortition (`rwanda`, `hamwe`); Kabyle spirantizes plain `k→ç`, turning `q\|k` into `q\|ç` unless filtered (`spirant_k_stop`). | `v2/packs/zu/AMBIGUITY.md`, `v2/am.rewrites.json`, `PACK_REVIEW.md:9-44`, `kab_g2p_v2.py:16-49` |
| **Tone & Stress** | `upb_phonetics.py:395-397` keeps ONLY `tone_start` and `tone_end` (`a˥˧˩ == a˥˩`) and stores combining tone marks (`\u0301..\u030c`) in separate unaligned booleans. `stress="attach"` attaches `ˈ` to consonant onsets, not nuclei. Swahili `sw.post.json` (`673a73a`) fixes onset placement (`m̩ˈtoto`) but misses word-internal morphological syllabic nasals (`walimpa → waˈlimpa`, not `wa-li-ˈm-pa`). Unwritten tone/stress missing in `zu,xh,sn,ha,lg,rw,am`. | `upb_phonetics.py:67-71,176,395-397`, `ipa_words.py:69-91`, `20261205_sol_g2p_foundation/REPORT.md:38` |
| **Quantity & Gemination** | Doubled consonants (`kk`) = 2 tokens vs. `kː` = 1 token (`long=1`), altering prefix length & alignment. Luganda `lg.pre.json:7-64` regex-predicts pre-NC/post-glide lengthening, missing elisions (`bw'oba`). Hausa & Amharic leave quantity/gemination unmarked in ordinary orthography. | `G2P_REVIEW.md:85`, `PACK_REVIEW.md:37`, `lg.pre.json:7-64` |
| **Clicks & Accompaniment** | `feature_version=2` adds `PREFIX_MODIFIERS_V2 = {"ᵑ": "nasalized", "ᶢ": "voiced_diacritic"}`, **colliding `ᵑǀ == ǀ̃` and `ᵑǃ == ǃ̃`** even though `prenasalized` (`ⁿ`) already exists unused! Clicks lack lingual-ingressive airstream, posterior velar/uvular closure, and phase ordering (`ᵑǁʰ`, `ᶢǁʱ`). | `upb_phonetics.py:38,133-134,288` |
| **Ejectives, Aspiration, Retroflex, Pharyngeal** | **Mixed23 EU/Asian labels still corrupted:** Hindi eSpeak writes breathy stops as `bʰ,dʰ,ɡʰ` (conflating aspiration & breathy voice across 4,893 unique tokens); Korean has 0 aspirated/tense stops and 7,450 spurious `q`. `upb_phonetics.py` lacks fortis `͈` and retroflex implosive `ᶑ`. Amharic `ቋንቋ → kʼwanɨkʼwa` uses sequential `w` vs. Hausa/Kinyarwanda simultaneous `kʼʷ`/`Cʷ`. | `DONOR_ATLAS.md:88-94,115`, `ENGINE_DESIGN.md:74`, `REPORT.md:39` |
| **Unknown vs. Absent (`0.0`)** | Every vector initializes to `[0.0]*87` (`upb_phonetics.py:333`): `0.0` conflates **absent** (oral vowel, unaspirated stop), **unannotated/unknown** (unwritten Hausa tone/length, unmarked Yoruba mid, Amharic gemination), and **inapplicable** (vowel height on stops). Actively teaches false negatives! | `upb_phonetics.py:333-398` |
| **Affricates & Double Stops** | **Hard bug (`upb_phonetics.py:358-360`):** tied `stop+fricative` sets `places = cons[1]["place"]`, **discarding closure place `cons[0]["place"]`** → **`p͡f == t͡f`**, **`t͡ʃ == c͡ʃ`**, **`d͡ʒ == ɟ͡ʒ`**, **`t͡ʂ == ʈ͡ʂ`**! Tied double stops union places symmetrically → **`k͡p == p͡k`**, **`ɡ͡b == b͡ɡ`**. `ipa_words.py:39` blindly ties `tʃ,dʒ,ts,dz` across morpheme boundaries. No whistled-sibilant or ATR feature. | `upb_phonetics.py:358-367`, `ipa_words.py:39-47`, `ENGINE_DESIGN.md:65-74` |
| **Code & Schema Drift** | Docstring says `"69-D"`, actual `FEATURE_DIM = 87` (`upb_phonetics.py:1,170,328`). `find_compositional_holdout_candidates:439` omits `version=cfg.feature_version`, silently reverting to `v1` in `upb_encoder/phonetics.py`! Bare `͡` emits all-zero vector; `p͡` collides with `p`. | `upb_encoder/phonetics.py:1,170,439`, `PACK_REVIEW.md:57-58` |
| **Cross-Language & Tokenizer Effects** | Zulu uses `ɛ,ɔ` vs. Xhosa `e,o` (exaggerating Nguni distance). Mixed23 `ipa_sp4000_v3.json` suffers 118 new pieces and **244 Hausa `j̰` byte-fallback tokens** + 148 non-NFC rows on `NEW/valid_ipa.jsonl` (`WARNING`). UPB segmenter attaches Chao tones while `stit.ipa-seg/1` splits them (27 fixture diffs). | `REPORT.md:43,58,66`, `G2P_COMPATIBILITY_MATRIX.md:150-154`, `PACK_REVIEW.md:56` |

### 6.2 Assessment of Feature-Schema-v3 & Suitability for UPB-Native

- **Feature-schema-v3 (`20261204_audit/out/NEXT_TRAINING_PLAN.md:64-79`) and Hybrid v3 (`20261205_overnight/out/A20_REPRESENTATION.md:25-36`)** directly solve every structural defect above: phased multi-event gestures (preserving both closure and release places in `p͡f`, `t͡ʃ`, `k͡p`, and click accompaniment), 4-state `present/absent/unknown/inapplicable` value+mask channels, and a reusable base-segment + gated modifier lane (`A20H`). **Status: ZERO of schema v3 is implemented in UPB-native (`train_upb_native.py:78` uses flat v2).**
- **Suitability verdict:** The v2 G2P tables are **poorly suited for blanket Mixed23 migration** (proven by 2K/4K `FAIL`s due to Mixed23's structural label aliasing and Swahili `0.558×` length shock), **but well suited as the canonical frontend for a new UPB-native foundation**—*provided* we (1) fix Hindi breathy `ʰ→ʱ` and exclude/fix Korean labels before scaling, (2) patch the affricate-place, click-prenasalization, and `0`-vs-`unknown` masks in UPB schema v3, and (3) honor per-word ambiguity flags (`flags.py`: `lg` 634 rows, `zu` 201 rows, `yo` 56 rows).

### 6.3 Unresolved Provenance and Licensing Debt (Do NOT Assume Clearance)

| Asset | Current Status | Unresolved Legal / Provenance Blocker |
|---|---|---|
| **eSpeak-ng 1.51 / `phonemizer`** | **GPL-3.0+** (`G2P_INVENTORY.md:43,51`); excluded from in-process serving (`inproc_build.py:53-55`), still used in non-inproc EU + `sw/am` profiles | Separate legal clearance required for generated lexicon TSVs & EU/Hindi/Czech training labels (`en,it,hi,cs` in UPB-native!). |
| **`africa-g2p 0.3.5` & `g2p/v1`** | Removed from runtime (`8666e8b`), but `v1` tuned to `0.998–0.9999` agreement (`v1/PROVENANCE.md:19-20`) | Historical Mixed23/UPB-23 checkpoints permanently inherit `africa-g2p` research-only table lineage. |
| **Clean-room `g2p/v2` (`zu,yo,ha,lg,rw`)** | MIT candidate, rewritten 2026-12-04 | `v2/PROVENANCE.md:8-10` retains historical-draft caveat; `PACK_REVIEW.md:51` flags coarse Wikipedia (**CC BY-SA**) citations lacking page/section traceability. |
| **Tamil (`SLR65` / Kathbath / CV mirror)** | Staged corpus carries **CC BY-SA 4.0** notice (`PROVENANCE_ADDENDUM.md:22`); unofficial CV Tamil mirror is conditional | Share-alike conflict on CC BY-SA 4.0; mirror CC0 metadata insufficient proof of source provenance. |
| **Kabyle (`run/kab1b`, CV17)** | 9,793 audio paths on DGX2; `kab_orthography_rules.json` cites Wikipedia | Source/version/license receipt and speaker/lexical disjointness NOT yet bound (`DONOR_READINESS.md:10-16`). |
| **FLEURS / Common Voice / DoReCo / `NOTICE.md`** | FLEURS CC BY 4.0 (no reliable speaker IDs!); CV speaker client maps missing on workers; DoReCo Beja terms unverified | `NOTICE.md` omits Kyutai Pocket TTS (CC BY 4.0 weights / MIT code), G2P v2 packs, and dataset attributions. |

---

## 7. Acoustic Acquisition and Cross-Language Reuse

### 7.1 Six-Way Taxonomy Applied to All Verified Evidence

Conflating these six distinct phenomena has repeatedly distorted conclusions across both Mixed23 and UPB-native:

| Phenomenon | Definition | Verified Evidence |
|---|---|---|
| **1. Representation Access** | Interface reaches an acoustic motor pattern *already in* the backbone | `UPB-23` strict holdout `/ɡ, ʒ, ɲ/`; `B3` table-only Tamil `ɖ/ʈ` (`.64→.93`); `B5b/B20A/KR2` realignment on adapted teachers (`ɻ .90`, `ðˤ/zˤ .96`). |
| **2. Existing Acoustic Capability** | Backbone already produces the sound under a native/donor label | Mixed23 Hindi retroflexes (`ɖ/ʈ`); Mixed23 French uvular `ʁ` (`KR4` base+realign `ʕ\|ʁ .51→.90`). |
| **3. New Acoustic Acquisition** | Backbone weights must change to generate a genuinely missing sound | Tamil `ɻ` (`B9/B11`: `.10→.81/.97` vs. table-only `.32/.58` in `712–2,117` GPU-s); Kabyle `ħ/q/zˤ/ðˤ` (`K1/KC`: `.06–.37→.72–.98`). |
| **4. Compositional Generalization** | Unseen `(base × feature)` produced when held out from *both* backbone & encoder | **`A20` FAIL** for pooled CPE (`ðˤ .046 < SH .169`); **`A20P` PASS** for explicit `ˤ` modifier piece (`+.1475 [.111,.186]`). `C27–C30` miniature GRU only. |
| **5. Voice-Prompt-Mediated Realization** | Acquired sound fires ONLY when a donor-population voice prompt is supplied | **`U1/H1KV-x` SUPPORTED** (`DID +.313 [.182,.442]`); **`VI-A` L6–11 voice-prefix K/V** accounts for 68–72% (`+.173`); `V-NAT` Arabic voices also open Kabyle `q` (`d .36–.40`). |
| **6. Genuine Cross-Language Independence** | Acquired sound fires cleanly in a *third language*, with *host voices*, preserving carrier & twins | **NOT YET DEMONSTRATED ANYWHERE** in either Mixed23 or UPB-native (`U7G/A10/VI-B/A31/A40F` all failed or inconclusive on host voices). |

### 7.2 Deep Analysis of Hindi→Tamil, Kabyle, and Voice Conditioning

- **Hindi→Tamil Retroflex Transfer (`[VERIFIED]` / `[INFERRED]`):** In Mixed23, Hindi (`3,552` unique tokens, `4.97 h`) was the sole retroflex donor, and unmodified Mixed23 already realized Tamil `ɖ/ʈ` at `.64/.68` (reaching `.93` table-only)—correlational evidence for cross-language retroflex reuse (missing a Hindi-ablation control). In Dec 6 UPB-native (`20261206_upb_controllability/REPORT.md:71-85`), **both B and C were trained on Hindi (`hi`)**, so testing Tamil `/ɖ|d/` tests **Hindi→Tamil access**, NOT unseen-segment composition! The mixed result (`B 0.411` vs. `C 0.489`, novel-word `B 0.273 > C 0.083`) under English `LanguageFiLM` and `cfg=2.0` (on a `text_dropout=0.0` model!) shows that even Hindi→Tamil access is weak right now (~0.45 vs. Mixed23's `.64–.93`) because UPB-native only saw ~361 Hindi utterances with a mismatched CFG inference regime.
- **Kabyle Pharyngealization & Uvulars (`[VERIFIED]`):** In Mixed23, Kabyle proved three vital lessons: (1) `KC` twin-margin loss (`h↔ħ`) prevents twin bleed (`h` FA `.492→.039`); (2) `V0`/`P-DOSE` prove a trained `pharyngealized` column provides smooth, local, monotonic control (`d1−sham +.176`, replicated on `zˤ +.625`, `ta ɖ +.848`); (3) `A20` vs. `A20P` proves pooled feature MLPs fail where explicit modifier slots succeed. In UPB-native, **no language in `{cs,en,hi,it,sw,xh,yo}` contains pharyngealization or uvular stops**, making Kabyle/Arabic the cleanest possible test of true new acoustic acquisition + cross-language reuse—once the 7-language schema blocker (`encoder.py:82-83`, `train_upb_native.py:264`) is fixed!
- **Why Voice Conditioning Hijacked Mixed23 Acquisition (`[INFERRED]` / `[HYPOTHESIS]`):** In Pocket TTS, the 62–128-frame voice prefix sits directly in the KV cache and absorbs ~80% of early/mid-layer attention. When a single-donor LoRA adapter trains on Kabyle audio, every training example pairs `(Kabyle voice prefix, q/ħ/ðˤ)` while every replay example pairs `(EU/AFR voice prefix, plain k/h/ð)`. The cheapest zero-interference solution for SGD is a **conditional gate at layers 6–11**: *"emit uvular/pharyngeal acoustics ONLY when the voice prefix lies in the Kabyle/Arabic acoustic subspace."* Even `U7G`/`A10` (Kabyle+Arabic LoRA) failed to break this gate because **both Kabyle and Arabic voices sit in a Semitic/Afro-Asiatic donor subspace disjoint from European host voices** (`V-NAT` proved Arabic voices already open Kabyle `q`!). Breaking this gate requires either **(a) cross-lingual/mixed voice-prefix conditioning during acquisition**, **(b) a content/accent-stripped speaker bottleneck trained jointly from step 0**, or **(c) explicit contrast-only speaker-difference invariance (`Δh`)** (Section 9).

### 7.3 Are Encoder-Only, Selective Acoustic, and Joint Replay Arms Sufficient?

The planned 3-arm design in `20261206_upb_morning/CAPABILITY_ACQUISITION_PLAN.md:28-33` (Arm A: encoder-only; Arm B: encoder + selective acoustic layers; Arm C: joint encoder/backbone + capability-balanced replay) is necessary **but NOT sufficient** to isolate cross-language reusable acquisition. **Four additional controls are required:**
1. **Donor-ablated / replay-only control (matched steps & optimizer):** Proved mandatory by `G9`/`K1` (`replay-only` itself caused `+.106–.132` empties and `+.068` content harm!).
2. **Voice-transfer control (host voice vs. donor voice × `lang=None` vs. `lang=host` vs. `lang=donor`):** Without the 2×2 prompt-voice × language-tag readout on a third host language, in-donor gains cannot distinguish voice-gated acquisition (`V1`) from genuine universal reuse.
3. **Twin-margin & preservation sentinel control:** Every acquisition arm (especially Kabyle `ħ|h`, Tamil `ɖ|d`) needs a twin-confusion check AND per-item worst-case triage (preventing Polish Item-1 loops hidden by pooled PER).
4. **Shuffled-feature / held-out-combination control (for compositional claims):** Withhold one member of an acquired class (e.g., acquire `zˤ, sˤ, tˤ` while withholding `ðˤ`, or acquire `ɖ, ʈ, ɭ` while withholding `ɻ`) to distinguish compositional feature acquisition from per-segment memorization.

---

## 8. STIT and Measurement Reliability Audit

Direct inspection of `~/source/personal/mynah-stit/src/stit/` (`genaudio.py`, `calibration.py`, `contrast.py`, `regress.py`, `examples/runners/hidden_state_probe_runner.py`) and `research/upb/STIT_CAPABILITY_MATRIX.md` confirms that **STIT is an exceptionally well-engineered integrity and regression framework**, whose design rules (`calibration.derive`, `refusal`, `config_fixed_before_heldout`, `regress --adaptation backbone` 6 mandatory dimensions, `attempted` denominators) directly caught major historical confounds. **Nevertheless, ten concrete measurement defects still invalidate or weaken current claims:**

| Measurement Axis | Verified Current State / Defect | Impact on Current Claims |
|---|---|---|
| **1. Operational PASS vs. Scientific PASS** | `20261206_upb_controllability/REPORT.md:21-23` & `20261206_upb_morning/REPORT.md:13-17` report STIT `observe-audio` `PASS` on **garbled CPE-only overlay audio with EN PER `0.89–0.98`**! `observe-audio` checks file existence, readability, finiteness, and uncalibrated energy thresholds (`genaudio.py:21-35`). | Operational `PASS` verifies only non-corrupt WAVs, NEVER intelligibility or phonetics. |
| **2. Real-Speech Calibration vs. Generated-Audio Domain Shift** | Tamil `/ɖ\|d/` L12 probe (`AUC 0.999`) and Kabyle L12 probes (`AUC 0.93–1.00`) are calibrated solely on real human speech (`STIT_CAPABILITY_MATRIX.md:22-31`). On generated speech, CTC forced alignment can mis-localize frames (`C14/C16/C21`), and probes show voice bias (`H1KV` floor FA rose `.00→.18` under Kabyle voice). | High real-speech AUC does NOT certify generated-audio localization or cross-voice neutrality. |
| **3. Own-Label vs. Neutral Forced Alignment & Held-Out Layer Selection** | `hidden_state_probe_runner.py:14,120-132` aligns to the **expected label** (risking label-induced frame selection when both `ɖ` and `d` are in XLS-R's vocab!) and `:90-91` picks `L = max(aucs[heldout])`—violating STIT's own `config_fixed_before_heldout` rule (`calibration.py:57-65`)! Lab `kab_probe_score.py` and `ssl_probe_score.py` exist in **two incompatible forked versions** across DGX1/DGX2 (`STIT_CAPABILITY_MATRIX.md:74,89-94`). | Risk of optimistic layer selection and non-comparable token exports across workers. |
| **4. Missing-Token Denominators & Pooled Condition Masking** | `20261206_upb_controllability/REPORT.md:76-80` pooled `true/null/wrong` into `n=95/94` tokens, did not isolate the intervened token from background `/ɖ/` tokens, omitted `/d/` FA, and Kabyle had `12` alignment abstentions out of 64 files. | Prevents testing target specificity or monotonic `true > null > wrong` separation. |
| **5. Statistical Power & Clustering** | Dec 6 controllability & donor-access manifests have only **4 pairs (4 speakers)** (`build_upb_*_manifest.py:16-21,27`); morning per-language panel had **`n=4` clips (2 utterances × 2 seeds)** (`PER_LANGUAGE.md:9-108`). `stit.paired` is explicitly **not calibrated on real checkpoint pairs** (`6–8%` false FAIL vs. `2.5%` nominal, `regress.py:30-31`), and 4 inconsistent lab bootstraps exist outside STIT (`STIT_CAPABILITY_MATRIX.md:70`). | Zero statistical power to detect `<0.25` effect sizes or separate B from C. |
| **6. Instrument Coverage Desert** | Only Tamil retroflexes (4/5 pairs) and Kabyle uvular/pharyngeal/emphatics (7/8 pairs) have validated L12 probes (`STIT_CAPABILITY_MATRIX.md:18-53`). **No promotion-grade STIT instrument exists** for: voicing (C17/C21 only 2 Beja speakers, non-stop energy confound), aspiration/VOT (UNAVAILABLE), vowel/consonant length & gemination (label-circular / 1-frame CTC), clicks/type (recognizer vocabulary-blind), ejectives, implosives, or lexical tone (Yoruba H/L group-level `.76` only). | Blocks measuring 70%+ of UPB's target phonological space (including `xh` clicks, `yo` tone, `hi` breathy/aspiration, `it` gemination, `cs` length/ř!). |
| **7. Carrier Preservation & Per-Item Loops** | Pooled PER hid Polish Item-1 8-vowel loops (`PER .79`) and 7/460 continuations in `ER-F` (`NEXT.md:3356`). `repetition_check.py` and `wk_triage.py` are still uncalibrated lab-only scripts (`STIT_CAPABILITY_MATRIX.md:72-73`). | Pooled preservation PASS can mask catastrophic per-utterance looping/truncation. |
| **8. EOS & Speech-Bounds Calibration** | `genaudio.py:53-57` uses fixed energy thresholds (`premature_s_per_phone=0.045`, `long_trail_s=0.5`); `speech_bounds` (`02e3605/986d853`) failed acceptance against Silero VAD (`KC` gate v2 parked) and is not deployed uniformly. UPB-native generators do not save per-frame EOS logit traces for `stit eos-margin`. | EOS in UPB-native is currently an uncalibrated cap/energy proxy (`20261206_upb_morning/REPORT.md:78-79`). |
| **9. Prompt-Target Leakage Verification** | FLEURS lacks verified speaker IDs; historical UPB-23/Mixed23 had 60% overlapping conditioning (`HANDOFF.md:148`). In UPB-native, `run_upb_native_joint_freerun.sh` omitted the `self_prompt` patch (`[REMOTE-UNVERIFIED]`). | Must run `stit training-contract` and verify `prompt_audio != target_audio` on every eval manifest. |
| **10. Speaker Preservation Uncalibrated Outside Narrow EU** | `RawNet3 VoxCeleb12` (`d5a0511a…`) has no African/Tamil/Kabyle same-vs-different speaker `pair_cell` calibration (`20261205_sol_g2p_foundation/REPORT.md:88`), and was absent on DGX1 during `A20G`. | Speaker cosine deltas on AFR/donor languages remain descriptive only. |

### 8.1 Concrete STIT Extensions (Extending Existing Modules, Zero Redundant Infrastructure)

1. **Unify `examples/runners/hidden_state_probe_runner.py` with Neutral Alignment + `fit`-Only Layer Selection:** Add `--align-mode neutral` (replacing both members of a pair with a class-blind archiphoneme token or shared blank-tolerant span before Viterbi), enforce `--layer` chosen strictly on `fit` split (`calibration.selection_test("fit")`), emit `stit.tokens/0` JSONL with explicit `intervened: bool` and `probe_sha256`, and add a **generated-domain synthetic positive/negative sanity test** (Mimi-reconstructed real minimal pairs + swapped-phone negative controls) to every probe calibration cell.
2. **Promote 4 Lab Components Directly into `src/stit/`:** (i) `stit.paired.cluster_bootstrap(units, levels=("speaker","item"), paired_resample=True)` unifying the 4 lab bootstraps; (ii) `stit.dsp_features` VOT/burst + voicing (`C17` + `/a,n/` anti-class control) + vowel-length ratio + spectral-centroid (`cs ř`, `sn zʷ`) extractors calibrated through `stit contrast-validate` on multi-speaker real speech; (iii) per-clip loop/repetition/continuation triage (`repetition_check.py` + `wk_triage.py`) as an optional section of `stit regress`; (iv) `eos_logits` trace export in `serving_bridge.py` wired directly to existing `stit eos-margin`.
3. **Add `stit.phonetics` `voicing` & `retroflex` Predicates + Cross-Voice Neutrality Check:** Extend `contrast-validate` with a `cross_voice_null` test verifying that swapping a non-target speaker's voice does not inflate plain-twin FA above `0.15`.

---

## 9. Original Scientific Contributions & Architectural Proposals

Every proposal below directly addresses a **verified mechanistic failure** from Sections 2–8, avoids generic "scale up / train longer" advice, clearly distinguishes established methods from novel speculative designs, and specifies the smallest decisive falsification test.

---

### Proposal 1 — Four-State Phased-Event Hybrid UPB Encoder (`UPB-v3-Hybrid`) with Anti-Memorization Compositional Bottleneck `[SPECULATIVE, builds on A20P & IMS-Toucan arXiv:2203.03191]`

- **Mechanism:** Replace the current flat 87-D `feat_mlp` in `ContextualPhoneticEncoder` with a **three-pathway factorized prefix encoder** (`~950K` params, 0 decode-loop FLOPs):
  1. **Four-State Phased Articulatory Input (`Schema v3`):** Represent each canonical segment as two ordered sub-events `(onset/closure, nucleus/release)`—identical for monophthongs/simple consonants, distinct for affricates (`p͡f`, `t͡ʃ`), double stops (`k͡p`), and click+accompaniment (`ᵑǁʰ`)—plus a **4-state encoding** `(value ∈ {0,1}, known ∈ {0,1}, applicable ∈ {0,1})` so unannotated features (Hausa tone/length, unmarked Yoruba mid) pass `known=0` rather than false-negative `0.0`. Fix `ᵑ → prenasalized` and encode full 3-point tone contours `(start, mid, end)`. Emit explicit `word_initial`/`word_final` symmetrically to every arm (including atomic controls).
  2. **Additive Compositional Core + Low-Rank Interaction Residual (Anti-Memorization Bottleneck):**
     $$e_{\text{seg}} = \underbrace{\sum_{k \in \mathcal{F}} m_k \, v_k(x_k)}_{\text{strictly additive featural sum}} + \underbrace{\alpha_{\text{mod}} \cdot g_{\text{mod}}(x_{\text{base}}, x_{\text{mod}})}_{\text{gated explicit modifier lane (A20H/A20P)}} + \underbrace{\text{Drop}_{p=0.3}\big(W_{\text{int}}\,\phi(x)\big)}_{\text{rank-32 nonlinear interaction residual}}$$
     During training, apply **structured feature-channel dropout** and **interaction residual dropout (`p=0.3`)** so the network *cannot* rely on memorized conjunction hashes and must encode primary phonetic semantics in the strictly additive featural basis $v_k$ and explicit modifier lane $g_{\text{mod}}$.
  3. **Expandable Low-Rank Typological `LanguageFiLM` ($R=16$):** $\gamma(\ell) = w(\ell) B_\gamma$, $\beta(\ell) = w(\ell) B_\beta$ with dynamic `register_language()` (zero-initialized `w(l_new) ∈ ℝ¹⁶`, preserving existing weights/optimizer state—**permanently eliminating the 7-language schema blocker**) and an optional utterance-level phonetic-inventory summary fallback when `lang=None`.
- **Why previous attempts failed:** `A20` proved a flat 89K-param 2-layer MLP (`feat_mlp`) fails on unseen feature conjunctions (`HO .046 < SH .169`) because nonlinear MLPs memorize training bit patterns, whereas `A20P` proved an explicit modifier slot composes cleanly (`+.1475`). Flat v2 also dropped `cons[0]` place on affricates, collided `ᵑǀ == ǀ̃`, and taught `0.0` false negatives for unwritten tone/length.
- **Expected benefit:** Restores true compositional inductive bias, fixes B/C boundary symmetry, resolves all schema-v2 collisions, and unblocks incremental donor admission (`ta, kab, ar, ...`) with 32 bytes/language.
- **Failure modes:** Excessive interaction-residual dropout could underfit genuinely non-additive coarticulatory acoustics (e.g., vowel rounding × backness); mitigate by keeping rank-32 interaction active at `p=0.3` and validating on both seen-segment intelligibility and held-out conjunctions.
- **Smallest decisive experiment (~2.0 GPU-h):** Matched 3-arm English-24L joint pilot (2K steps, fixed CFG dropout `0.2/0.2`) holding out Kabyle `/ðˤ/` (or Tamil `/ʈ/` + `/ɳ/` or Spanish/English `/ɡ/` + `/b/`): `Atomic-Fixed (with word boundaries)` vs. `Flat-CPE-v2` vs. `UPB-v3-Hybrid` vs. `Shuffled-v3`. **Pass:** `UPB-v3-Hybrid` beats both `Flat-CPE-v2` and `Shuffled-v3` on calibrated held-out conjunction probes by `≥ +0.15` without degrading seen-language PER.

---

### Proposal 2 — Voice-Independent Phonetic Acquisition via Within-Speaker Contrastive Difference-Invariance (`Δh-INV`) + Cross-Prompt Timbre-Shuffled Conditioning `[SPECULATIVE, extends VI-A, KC, AccentBox arXiv:2409.09098 & Accent Vector arXiv:2603.07534]`

- **Mechanism:** Directly attacks the verified **layers 6–11 voice-prefix K/V gate (`VI-A`)** without collapsing voice cloning (which killed whole-utterance `VI-B CC` and `A31` pooling):
  1. **Within-Speaker Counterfactual Difference Consistency (`L_Δh`, zero external teacher, zero inference cost):** For any utterance containing a focal acquired phone (e.g., Kabyle `q` or `ðˤ`), construct its minimal-pair twin (`k` or `ð`) and evaluate the backbone hidden states at layers `L ∈ {8, 12}` under **two different voice prompts**—the native donor speaker prompt $v_{\text{donor}}$ AND a randomly sampled **host-language speaker prompt** $v_{\text{host}}$ (e.g., English/Italian/Spanish) while keeping the teacher-forced audio frames identical:
     $$\Delta h^{(L)}(v) = \big(h^{(L)}(\text{pos}, v) - h^{(L)}(\text{neg}, v)\big) \odot m_{\text{target}}$$
     $$\mathcal{L}_{\Delta h} = \Big\| \text{stopgrad}\big(\Delta h^{(L)}(v_{\text{donor}})\big) - \Delta h^{(L)}(v_{\text{host}}) \Big\|_2^2$$
     **Why timbre is 100% preserved:** For a fixed voice prompt $v_{\text{host}}$, speaker timbre is identical in $h(\text{pos}, v_{\text{host}})$ and $h(\text{neg}, v_{\text{host}})$ and **cancels out algebraically in $\Delta h^{(L)}(v_{\text{host}})$**! Meanwhile, matching $\Delta h^{(L)}(v_{\text{host}})$ to the donor's counterfactual phonetic shift $\Delta h^{(L)}(v_{\text{donor}})$ forces layers 6–11 to **keep the phonetic contrast channel open regardless of which language's voice sits in the KV prefix!**
  2. **Paired with `KC`-style Shared-Noise Twin Margin (`L_twin`):** Simultaneously enforce `max(0, m − (L_flow(twin) − L_flow(true)))` on shared LSD noise draws (`KC` proved this drops `h→ħ` FA from `.492` to `.039`), applied under both donor voice and voice-dropout (`voice_dropout=0.25`) branches.
  3. **Optional Block-Permuted Voice-Prefix Augmentation (`B=4` frames = 320 ms, `p=0.3`) during training:** Unlike inference-only scrambling (`U2`) or post-hoc 4-slot pooling (`A31`) on a frozen backbone, joint UPB-native training with 30% block-permuted voice prompts teaches `speaker_proj` + layers 6–11 to extract time-order-invariant timbre while ignoring prompt language/phonotactics.
- **Why previous attempts failed:** `VI-B CC` minimized absolute `||h(v1) - h(v2)||`, which directly fought voice cloning and crashed donor competence (`.51→.21`). `A10/U7G` combined two phonologically related donors (Kabyle+Arabic) whose voices still sat far from European host voices. `FZ2` froze L6–11 without giving any gradient signal to transfer the contrast across voice subspaces.
- **Expected benefit:** Directly closes the single biggest scientific gap in UPB—turning voice-gated donor skills (`host d ≈ 0.10`) into genuinely voice-independent universal phonetic capabilities (`host d ≥ 0.40` with preserved host-voice timbre cosine `≥ baseline − 0.01`).
- **Failure modes:** If `m_target` is estimated too broadly across the utterance, `L_Δh` may align spurious late drift; mitigate by localizing `m_target` strictly via the normalized counterfactual norm weight `w_t = ||Δh(v_donor)_t|| / max_u ||Δh(v_donor)_u||` (zero external alignment needed!).
- **Smallest decisive experiment (~1.5 GPU-h):** Acquire Kabyle `q|k` + `ðˤ|ð` on UPB-native (or Mixed23 control) comparing 3 arms at equal steps/exposure: `(1) Standard + KC twin margin`, `(2) + L_Δh cross-voice difference invariance`, `(3) + L_Δh + 30% block-permuted voice prompts`. Evaluate on **European host voices (`H1` panel) + native Kabyle + RawNet3 speaker cosine**. **Pass:** Host-voice `q|k` and `zˤ|z` `d` rises by `≥ +0.15` over Arm (1) with donor competence `≥ 90%` and speaker cosine loss `≤ 0.01`.

---

### Proposal 3 — Sub-Frame Phonetic Grounding via Rank-64 Multilingual SSL Alignment (`SubFrame-REPA`) `[SPECULATIVE, adapts REPA arXiv:2410.06940 to 12.5 Hz Continuous Audio LMs]`

- **Mechanism:** Pocket TTS operates at **12.5 Hz (80 ms/frame)**, whereas transient phonetic contrasts (tap `ɾ` ~25 ms, trill closures at 25–30 Hz, stop VOT 15–65 ms, clicks) unfold on a **20 ms sub-frame grid** (4 sub-frames per Mimi frame). Standard LSD supervises 32-D Mimi latents where >80% of MSE variance is speaker timbre/F0/channel. During **training only** (completely deleted at export: **0 inference FLOPs/bytes**), attach two tiny linear projectors:
  1. **Backbone Mid-Layer Subspace REPA (`L = 12`, rank 64 inside 1024-D):** Project `h^(12)_t ∈ ℝ^1024` via `P_12: ℝ^1024 → ℝ^(4×64)` to predict the PCA-64 projection of the **4 corresponding 20-ms XLS-R/MMS layer-12 frames** (`[4t : 4t+4]`) aligned to Mimi frame `t` (cosine loss, weight `λ_repa = 0.2`). Because `rank(P_12) ≤ 256 ≪ 1024`, ≥75% of backbone capacity remains untouched for speaker/prosody.
  2. **Flow-Head Sub-Frame Sharpness Auxiliary (`flow_net` block 3, `d=512`):** Predict a compact 4×20-ms acoustic summary (normalized energy, voicing, spectral centroid) from the `flow_net` intermediate state, forcing `SimpleMLPAdaLN` to preserve intra-frame temporal transitions rather than averaging over 80 ms.
- **Why it may work & why prior attempts failed:** In diffusion transformers, REPA (`arXiv:2410.06940`) accelerated convergence **>17×** by breaking the representation-learning bottleneck early in training. Earlier UPB `SPARC` proposals failed on 25 Hz Nyquist and missing click/nasal/tone channels; **multilingual XLS-R/MMS layer 12 runs at 50 Hz (20 ms)** and is already locally proven (`AUC 0.92–1.00` on Tamil retroflexes, Kabyle pharyngeals/uvulars, Czech `ř`, Yoruba tone).
- **Expected benefit:** Dramatically faster multilingual phonetic convergence from English 24L (preventing the 25-epoch overfitting collapse seen on 2,528 rows!) and sharper sub-80 ms consonants (`r/ɾ`, VOT, clicks) with zero runtime overhead.
- **Failure modes:** SSL features carry some speaker/channel leakage; mitigate via per-utterance feature mean-variance normalization before projection and verify speaker cloning cosine does not drop.
- **Smallest decisive experiment (~2.0 GPU-h):** Matched 2K-step UPB-native run (`LSD + EOS` vs. `LSD + EOS + SubFrame-REPA` vs. `LSD + EOS + Time-Shuffled-REPA control`) on the fixed CFG-enabled 7-language+Tamil dataset, measuring step-to-threshold convergence on calibrated `cs/en/it/sw` PER and Tamil `/ɖ|d/` + `/ɻ|r/` probes.

---

### Proposal 4 — Episodic Leave-One-Combination-Out (`LOCO`) Meta-Curriculum & Capability-Balanced Replay `[SPECULATIVE, builds on IMS-Toucan LAML arXiv:2203.03191 & arXiv:2406.06657]`

- **Mechanism:** Standard i.i.d. mini-batching lets a 316M Transformer memorize seen `(language, phoneme)` and `(base, modifier)` pairs. Structure every 4th update of UPB-native encoder+lower-layer training as a **first-order compositional meta-episode** (Reptile/FOMAML, zero Hessian memory):
  - Sample a temporary holdout cell $c_m$ (e.g., hold out `hi /ɖ/` while supporting on `ta /ɖ/` + `hi /ʈ, d/`, OR hold out `long /eː/` while supporting on `aː, iː, uː` + short `e`).
  - Take 1 inner SGD step on support batch $S_m$ (disjoint from $c_m$) updating **CPE + layers 0–3 only** (keeping `out_eos` and `flow_net` frozen to protect EOS stability).
  - Evaluate outer LSD gradient on query batch $Q_m$ containing $c_m$, then apply the outer update alongside a **capability-balanced replay batch** (sampling uniformly over `(phonetic feature class × unique speaker)` rather than raw utterance counts—preventing `sn/xh` 37× oversampling or 2,528-row repetition!).
- **Why previous attempts failed:** `train_upb_native.py` sampled uniformly over an unbalanced 2,528-row manifest with zero structural pressure against conjunction memorization, causing B and C to track almost identically in teacher-forced loss (`0.2727` vs. `0.2738` at 4K).
- **Expected benefit:** Explicitly rewards parameter updates that transfer phonetic features across segments and languages, creating measurable separation between compositional C and atomic B on permanently held-out test combinations.
- **Failure modes:** Inner-loop variance can destabilize autoregressive alignment/EOS; mitigate by restricting inner updates strictly to `CPE + layers 0–3` and keeping `75%` of steps standard capability-balanced joint LSD+EOS.
- **Smallest decisive experiment (~2.5 GPU-h):** Compare `UPB-v3-Hybrid (i.i.d.)` vs. `UPB-v3-Hybrid (LOCO episodic)` at identical data/step budget on two permanently held-out cells (never in $S_m$ or $Q_m$): held-out voiced stop `/ɡ/` and held-out language `rw` / donor `ta`.

---

### Proposal 5 — Unified CFG-Matched Training Recipe + Training-Only Alignment Prior + Production CFG-Baking Path `[ESTABLISHED components -> HYPOTHESIS integration, builds on Kyutai finetune_language.yaml, AlignDPO arXiv:2609.12855, D1]`

- **Mechanism:** Fix the broken optimization and inference physics of UPB-native in one clean, principled recipe:
  1. **Match training and inference CFG physics:** Restore `text_dropout=0.2, voice_dropout=0.2` inside `native_loss` (actually passing null text `[bos_before_voice, voice]` and null voice `[bos_before_voice, text]` / `[bos_before_voice]` branches per Kyutai's `build_sequences_with_conditions`), `flow_batch_multiplier=4`, effective `batch_size=32–64` (via grad accumulation `4–8`), `lr_backbone=5e-5` (after 200-step frozen-backbone CPE warm-start at `5e-4`), cosine decay to `5e-6`, `weight_decay=0.01`, separate grad-clipping per param group, and **EMA (`0.999`)**.
  2. **Training-Only Moderate Monotonic Alignment Prior (AlignDPO-inspired, `arXiv:2609.12855`):** If long-utterance (>50 segments) skipping or looping appears once full-checkpoint readouts run, apply a mild monotonicity + upper-entropy-band regularizer (`H ≤ 0.65 log L`, avoiding brittle over-sharpening) strictly on the top 4–8 dev-selected alignment heads during training (0 inference cost).
  3. **Production Deployment Path:** Once the 24L guided UPB-native teacher passes calibrated phonetic + retention + host-reuse gates, apply Kyutai's **CFG + depth distillation** (`builders.py:54-129`) into a single-branch 6L–12L student + **D1 free-running `out_eos` linear refit** (`1,025` params) with `CPE` compiled into prefix prefill (`<0.3 ms`, 0 per-frame decode overhead in `mynah-tts` C11/CUDA).
- **Why previous attempts failed:** `train_upb_native.py` omitted CFG dropout (`0.0/0.0`), ran 32× noisier flow updates, used 20× too-small backbone LR with 50× higher encoder LR, zero weight decay, zero EMA, and trained 25 epochs over 2,528 rows.
- **Smallest decisive experiment (~0.8 GPU-h):** First, **zero-training diagnostic (20 min)** running the *existing* `C 2K/4K/LR-4K` and `B 2K/4K` full checkpoints at **`cfg=1.0` vs. `cfg=2.0`** to measure how much of the current weakness is pure CFG mismatch. Second, 2K-step matched run comparing old recipe (`text_dropout=0.0, wd=0.0, fbm=1`) vs. corrected recipe (`text_dropout=0.2, voice_dropout=0.2, fbm=4, cosine+wd+EMA, warm-start`) on full `mls23clean` 7-language pool (`≥15k` unique rows).

---

### Proposal 6 — Replay-Protected Incremental Donor Admission (Schema-Morph Contract + Asymmetric Conflict Projection) `[HYPOTHESIS, builds on PCGrad arXiv:2001.06782 & A20H]`

- **Mechanism:** To make UPB-native genuinely *incrementally extensible and resumable* (one of the core UPB objectives):
  1. **Verified Schema-Morph Loader:** Add `expand_languages(new_langs)` to `ContextualPhoneticEncoder` (zero-initializing only new rows of low-rank `w(l_new)` while preserving all existing rows bit-for-bit, with optional optimizer-state zero-padding on expanded tensors and a strict unit test proving `max(|y_before - y_after|) == 0.0` on all old languages).
  2. **Two-Phase Acquisition with Anchor Preservation:** (i) 250-step encoder/modifier-lane-only warm-start (tests *access* first); (ii) selective acoustic update (layers `0–3` text reading + layers `8–15` mid-layer phonetic realization, keeping `out_eos` updated on E4-padded short+long replay!) with **asymmetric gradient projection** whenever `<g_donor, g_replay> < 0` (`g_donor ← g_donor − proj_{g_replay}(g_donor)`, protecting replay stability while allowing non-conflicting donor acquisition—only active when negative cosine actually occurs, avoiding `BC5`'s idle overhead).
- **Smallest decisive experiment (~1.0 GPU-h):** CPU schema-morph parity test (`0.0` max diff on all 7 parent languages), followed by a 500/1K-step Tamil+Kabyle admission screen on the clean CFG-matched UPB-native parent measuring donor acquisition, parent retention (including Polish/Swahili per-item loop triage), and third-language host transfer.

---

## 10. Prioritized Experimental Roadmap (24–72 Hours, Dual DGX Spark GB10)

### Strategy: Two Independent Complementary Workstreams
- **Workstream A (DGX1) — UPB-Native Foundation Repair, Representation & Voice Independence:** Immediately repairs the broken Dec 6 evaluation, tests CFG physics (`cfg=1.0` vs. `2.0`), fixes B/C symmetry + training recipe, and runs the decisive `UPB-v3-Hybrid` + `Δh-INV` voice-independence pilot.
- **Workstream B (DGX2) — Evaluator Calibration, Donor Readiness, Schema-Morph Admission & Acquisition Controls:** Closes STIT calibration & license/disjointness blockers on CPU, runs zero-train `P3A` counterfactual screening on UPB-native, builds the verified schema-morph contract, and runs the matched 3-arm + replay-only acquisition/reuse pilot (`ta` + `kab`/`ar`).

### Detailed Experiment Specifications

#### Exp R1 (Workstream A, Priority 0 — Immediate Triage): Full-Checkpoint Re-Evaluation of Existing UPB-Native Checkpoints (`cfg=1.0` vs. `cfg=2.0`)
- **Hypothesis:** (H1a) Loading the true full `flow_lm` weights (fixing `run_upb_native_freerun.sh`'s CPE-only overlay bug) dramatically improves intelligibility across `{en,it,hi,xh,yo,sw,cs,rw}` relative to the invalid morning `PER 0.78–1.12` readout; (H1b) because `train_upb_native.py` trained with `text_dropout=0.0, voice_dropout=0.0`, **`cfg=1.0` outperforms `cfg=2.0`** on full checkpoints, proving CFG-dropout omission corrupted the Dec 6 controllability/Tamil panels.
- **Parent checkpoints:** Existing immutable full checkpoints `B 2K`, `B 4K`, `B LR-4K`, `C 2K`, `C 4K`, `C LR-4K`, `C 8K` (e.g., `C LR-4K` `0993aee4…`, `C 4K` `3ce9a2b9…`, `B 4K` `9fddb826…`).
- **Arms:** Full-checkpoint inference × `{cfg=1.0, cfg=2.0}` on matched 7-language + `rw` test panel (`≥20` utterances/lang with verified `prompt_audio != target_audio`, 2 seeds) + Tamil `/ɖ|d/` access panel (fixing `self_prompt` explicitly and testing **both B and C** on **both Tamil and Kabyle**!).
- **Trainable components / Objective:** None (inference-only, zero training).
- **Evaluation metrics:** Calibrated XLS-R PER (`cs, en, it, sw`), STIT `genaudio@1` + `eos-margin` (save EOS logits!), per-clip loop/empty/cap triage, Tamil `/ɖ|d/` neutral-aligned L12 probe split by `true/null/wrong` and `intervened` vs. `background` with plain `/d/` FA, plus 16-clip blind listening pack.
- **Pass / Fail / Inconclusive:**
  - *H1a Confirmed:* Full-checkpoint calibrated `en/cs/it/sw` PER drops by `≥ 0.30` absolute relative to the broken morning overlay (`0.78–0.98`).
  - *H1b Confirmed:* `cfg=1.0` beats `cfg=2.0` on calibrated PER (`Δ ≤ −0.05`) or cap/empty rate (`Δ ≤ −0.05`) → **proves `text_dropout=0.0` broke CFG and mandates retraining UPB-native v2 with CFG dropout!**
  - *Inconclusive:* Both `cfg=1.0` and `cfg=2.0` produce PER `> 0.50` on `en` → indicates 2,528 rows / `lr_backbone=1e-5` under-trained the backbone, also mandating UPB-native v2.
- **Est. GPU cost:** `~0.6–1.0 GPU-h` on DGX1 (parallel CPU scoring on DGX2).
- **Dependencies:** Verify remote `neon-experiments-fixed/bin/eval_cpe_free_running.py` honors `self_prompt` (`prompt_audio != target_audio`) before running.
- **Fallback if failed:** Even if full-checkpoint PER is still poor (due to 2,528 rows + `lr=1e-5`), skip any further use of Dec 5 checkpoints and advance directly to Exp R3 (UPB-native v2 clean parent).

#### Exp R2 (Workstream B, Priority 0 — Parallel with R1): Fast `P3A` Counterfactual Access Screen + Neutral-Aligned STIT Probe & Donor Readiness Package
- **Hypothesis:** Teacher-forced counterfactual swaps (`P3A`, 36 s GPU) on full UPB-native `B 4K` vs. `C 4K` vs. `Mixed23` immediately separate which contrasts the jointly-trained backbone already accesses (`t↔d`, `k↔ɡ`, `ɖ↔d`, `a↔i`, `r↔ɾ`) from those it lacks, while CPU STIT work closes donor license/disjointness and neutral-alignment debt.
- **Parent checkpoints:** `C 4K` (`3ce9a2b9…`), `B 4K` (`9fddb826…`), `Mixed23` (`08d0698a…`).
- **Arms:** Inference-only TF counterfactuals (`P3A` extended with `hi ɖ↔d, ʈ↔t`) + CPU tasks: (i) unify `hidden_state_probe_runner.py` with neutral alignment + `fit`-only layer selection, (ii) bind Tamil (`SLR65`) & Kabyle (`run/kab1b`) license/speaker-disjointness receipts + `stit training-contract`, (iii) build & unit-test `expand_languages()` schema-morph parity (`max diff = 0.0`), (iv) calibrate `stit.phonetics` voicing (`b,d,ɡ|p,t,k`) & VOT extractor on existing real speech.
- **Metrics & Criteria:** `P3A` localized `a↔i` positive control passes (`p < 0.01`); schema-morph CPU parity test `0.0` diff; `stit training-contract` PASS on donor train/eval splits with 0 speaker/text overlap.
- **Est. GPU cost:** `~0.15 GPU-h` (`P3A` across 3 checkpoints) + `~2–3 CPU-h` on DGX2.
- **Dependencies:** None (immediately runnable once DGX network returns).
- **Fallback if donor license blocked:** Use already-cleared CV17 Arabic (CC0, 657 train speakers, validated `U6` probes for `q, ħ, ʕ, ðˤ`) as primary acquisition donor in Exp R5 instead of Kabyle/Tamil!

#### Exp R3 (Workstream A, Priority 1 — 8–24h): Clean UPB-Native v2 Foundation Pilot (CFG-Matched, Symmetry-Fixed, Larger Unique Corpus, `B_fixed` vs. `C_v2` vs. `C_v3_Hybrid` vs. `Shuf_v3`)
- **Hypothesis:** Fixing the 5 verified defects of Dec 5 UPB-native—(1) `text_dropout=0.2, voice_dropout=0.2`, (2) `flow_batch_multiplier=4`, effective `batch_size=32`, `lr_backbone=5e-5` (after 200-step encoder warm-start), cosine decay, `wd=0.01`, EMA `0.999`, (3) larger unique multilingual pool (`≥15,000` unique utterances across `en,it,hi,xh,yo,sw,cs`, fixing Hindi `bʰ→bʱ`), (4) **symmetric word boundaries + base fallback in Arm B**, and (5) **`UPB-v3-Hybrid` (Proposal 1: additive core + gated modifier lane + rank-32 interaction dropout + expandable rank-16 `LanguageFiLM`)**—eliminates post-2K overfitting and yields a decisive compositional advantage over both `B_fixed` and `Shuf_v3`.
- **Parent checkpoint:** Immutable `english_2026-09_24l` (`778b53db…`), stripping dead `conditioner.embed` after extracting `target_norm`.
- **Arms (4 matched arms, 4K steps each; screen at 1K/2K/4K, plus holdout of `/ɡ/` and `rw`):**
  - `Arm B_fixed`: `contextual_atomic_only` WITH symmetric `(word_initial, word_final)` embeddings + `base_segment_key` fallback.
  - `Arm C_v2`: existing flat 87-D `contextual_factorized` under the fixed recipe (isolates recipe fix from schema/architecture upgrade).
  - `Arm C_v3`: `UPB-v3-Hybrid` (4-state phased events + additive core + gated modifier lane + `p=0.3` interaction dropout + rank-16 expandable `LanguageFiLM`).
  - `Arm Shuf_v3`: capacity-matched deranged-feature control of `C_v3`.
- **Trainable components:** 200-step encoder-only warm-start, then full joint `flow_lm` + encoder (Mimi frozen); separate param-group grad clipping.
- **Metrics:** Full-checkpoint free-running calibrated PER (`en, cs, it, sw`), held-out `/ɡ/` realization (calibrated voicing/stop probe + `P3A`), held-out `rw` exploratory PER + STIT `genaudio`/`eos-margin` (short & long strata), `P-DOSE` 1-bit feature-control specificity, and RawNet3 speaker cosine.
- **Pass / Fail / Inconclusive:**
  - *Recipe PASS:* Dev/host loss decreases monotonically through 4K (no post-2K blow-up); calibrated `en/it/cs/sw` PER improves `≥ 0.20` over R1; short-stratum empty/cap rates `< 5%`.
  - *Compositional PASS:* `C_v3` beats `B_fixed` and `Shuf_v3` on held-out `/ɡ/` by `≥ +0.15` (95% speaker→item CI `> 0`) AND shows cleaner `P-DOSE` specificity than `C_v2`.
  - *Fail:* `C_v3 ≈ Shuf_v3` on held-out `/ɡ/` → nonlinear contextualizer still memorizing; trigger Proposal 4 (`LOCO` episodic meta-training).
- **Est. GPU cost:** `~2.5 GPU-h` per arm × 4 arms = `~10 GPU-h` (can split 2 arms on DGX1, 2 on DGX2 if R2 finishes early, cutting wall time to `~5 h`).
- **Dependencies:** R1 findings + CPU schema-v3 / `B_fixed` unit tests.
- **Fallback:** If `C_v3` lags `C_v2` on seen-language PER at 1K, reduce interaction-residual dropout from `0.3` to `0.15` and continue.

#### Exp R4 (Workstream A, Priority 2 — 24–48h): `SubFrame-REPA` (Proposal 3) Ablation on Winning UPB-Native v2 Parent
- **Hypothesis:** Adding training-only rank-64 50-Hz XLS-R L12 `SubFrame-REPA` alignment (`λ=0.2`) accelerates phonetic convergence (`≥25%` fewer unique frames to target quality) and sharpens sub-80 ms contrasts (`r/ɾ`, `t/d`, `ɖ/d`) without degrading RawNet3 speaker cosine (`Δ ≥ −0.01`).
- **Parent:** `english_2026-09_24l` (from step 0) or winning `R3` 1K checkpoint.
- **Arms:** `(1) Winning R3 recipe`, `(2) + SubFrame-REPA`, `(3) + Time-Shuffled-REPA control` (matched loss magnitude, broken alignment), 2K steps.
- **Metrics & Criteria:** Step-to-threshold on calibrated PER & `P3A` + Tamil `/ɖ|d/` + speaker cosine non-inferiority (`≥ −0.01`).
- **Est. GPU cost:** `~4–5 GPU-h` total.
- **Dependencies:** R3 winning representation (`C_v3` or `C_v2`).
- **Fallback:** If `SubFrame-REPA` lowers speaker cosine by `> 0.02`, cut projector rank from `64` to `32` and apply to layer `8` instead of `12`; if no speed/phonetic gain over shuffled control, drop REPA permanently.

#### Exp R5 (Workstream B, Priority 1 — 12–48h): Decisive Voice-Independent Donor Acquisition & Cross-Language Reuse Pilot (`UPB-v3` Schema-Morph + `KC` + `Δh-INV` Proposal 2)
- **Hypothesis:** Acquiring missing uvular/pharyngeal/emphatic contrasts (`q|k`, `ħ|h`, `ðˤ|ð`, `zˤ|z`) from cleared Arabic (CC0 CV17, 657 spk) and/or Kabyle (`run/kab1b`, once licensed) using **expandable rank-16 `LanguageFiLM` + `KC` twin margin + `Δh-INV` cross-voice difference invariance (Proposal 2)** achieves BOTH strong in-donor acquisition AND **voice-independent cross-language reuse on European host voices** (`host d ≥ +0.20` above standard acquisition) while preserving parent languages and speaker cloning.
- **Parent checkpoint:** Winning R3 `C_v3` 4K checkpoint (fallback before R3 finishes: run a 1.5 GPU-h pre-test of `Δh-INV` on `Mixed23 + Kabyle/Arabic` where `H1KV-x` baseline `host d = 0.146` is already pinned!).
- **Arms (5 matched arms, 1K–2K steps, equal unique donor frames + capability-balanced replay, withholding `/ðˤ/` in a sub-arm for compositional check):**
  - `A0 (Replay-Only Control)`: equal replay exposure, zero donor rows (measures pure replay EOS/preservation drift).
  - `A1 (Encoder-Only Access)`: freeze `flow_lm`, train `C_v3` encoder + new `w(l_new)` only.
  - `A2 (Selective Backbone + KC Twin Margin)`: unfreeze layers `0–3, 8–15` + `out_eos` (E4 short+long replay) + `KC` twin margin.
  - `A3 (Selective Backbone + KC + Δh-INV + 30% Block-Permuted Prompts)`: Proposal 2 voice-independence arm.
  - `A4 (Full Joint + Balanced Replay + KC + Δh-INV)`: tests whether full backbone plasticity beats selective layers under replay protection (asymmetric PCGrad if `<g_donor, g_replay> < 0`).
- **Evaluation metrics (all neutral-aligned STIT):**
  - In-donor `q|k, ħ|h, ʕ|ʁ, ðˤ|ð, zˤ|z` hit & twin FA on unseen speakers/words.
  - **Primary Universal Endpoint:** Host-language (`en, it, cs, de, fr`) reuse `d` under **host voices** × `{lang=None, lang=host}` vs. donor voices (2×2 matrix).
  - **Compositional Endpoint:** Held-out `/ðˤ/` realization via `pharyngealized` modifier lane (`P-DOSE` + natural carriers).
  - **Gates:** STIT `regress --adaptation backbone` (all 6 dimensions including short-stratum `eos_calibration`, per-clip loop triage, calibrated `cs/en/it/sw` PER non-inferiority `≤ +0.02`, RawNet3 speaker cosine `≥ baseline − 0.01`).
- **Pass / Fail / Inconclusive:**
  - *Universal Reuse PASS:* `A3` or `A4` achieves in-donor `d ≥ 0.70`, twin FA `≤ 0.15`, **host-voice reuse `d ≥ 0.35` AND `≥ +0.15` over `A2`** (95% speaker→item CI `> 0`), with preservation & EOS gates passing.
  - *Selective vs. Joint:* Prefer `A3` over `A4` unless `A4` beats `A3` by `≥ +0.08` on host reuse without retention harm.
  - *Fail:* `A3 ≈ A2` on host voices (`Δ < +0.05`) despite strong in-donor `d ≥ 0.70` → voice-prefix KV capacity itself is the bottleneck; escalate to a **jointly-trained `K=16` permutation-invariant `SpeakerPrefixResampler`** (Neon `exp3b` Phase 2, now trained natively from English 24L).
- **Est. GPU cost:** `~1.5–2.0 GPU-h` per arm = `~8–10 GPU-h` total (1-seed screen first; replicate winning arm + control on seed 2 only after calibrated signal).
- **Dependencies:** R2 donor readiness (`CV17 ar` immediately available as fallback if `kab`/`ta` receipts lag) + R3 parent (or Mixed23 pre-test).

#### Exp R6 (Conditional, 48–72h): `LOCO` Episodic Compositional Meta-Training (Proposal 4) + D1 EOS Refit & Multi-Seed Replication
- **Trigger:** Launch if R3 `C_v3` shows residual conjunction memorization (`held-out < 0.5 × ceiling`) OR to replicate the winning R3+R5 configuration on a 2nd training seed and independent held-out speaker panel, followed by a 15-min `D1` free-running `out_eos` refit if short-stratum empties exceed `2%`.
- **Est. GPU cost:** `~4–6 GPU-h` across both DGXs.

---

## 11. Bounded Two-DGX Overnight Execution Plan (Zero-Idle, Fault-Isolated)

Designed for a **12–16 hour unattended overnight window** once local network access to DGX1 and DGX2 resumes, obeying `research/upb/AGENTS.md` (persistent queues, fail-closed `source_identity`, Sol review gate before booking `>4 GPU-h` on a brand-new strategy, immutable parents):

| Time Window | DGX1 (Workstream A — Native Foundation & Disentanglement) | DGX2 (Workstream B — Calibration, Probes, Acquisition) | Sync / Fallback Guardrails |
|---|---|---|---|
| **T+0:00 – T+1:30** | **Job A1 (`~0.8h` GPU):** Exp R1 full-checkpoint re-eval (`cfg=1.0` vs. `cfg=2.0`) of existing `B/C 2K, 4K, LR-4K` on 7-lang+`rw` + matched B&C Tamil/Kabyle access (after verifying `self_prompt` patch!). | **Job B1 (`~0.2h` GPU + CPU):** Exp R2 `P3A` counterfactual screen on `C 4K / B 4K / Mixed23` + CPU STIT neutral-alignment runner patch + `expand_languages()` parity unit test + `CV17 ar` / `ta` / `kab` `training-contract` audit. | **Zero cross-blocking:** A1 and B1 are 100% independent. If `kab`/`ta` license check fails on B1, queue auto-selects **CC0 CV17 Arabic (`U6`-validated)** as primary donor for B2! |
| **T+1:30 – T+4:00** | **Job A2 (`~2.0h` GPU):** Pre-test of **Proposal 2 (`Δh-INV` + `KC`)** on **Mixed23 + Arabic/Kabyle** (1,500 steps, 2 arms: `KC-only` vs. `KC + Δh-INV + 30% block-permute`, scored on pinned `H1KV-x` 96-pair host panel). *High information gain even before R3 finishes!* | **Job B2 (`~2.0h` GPU):** Smoke + 2K screen of **Exp R3 (`B_fixed` vs. `C_v2` under corrected CFG `0.2/0.2` + `fbm=4` + cosine/wd/EMA recipe)** on full `mls23clean` 7-lang pool (`≥15k` rows, Hindi `bʰ→bʱ` cleaned). | **Bounded `<4 GPU-h` per new bet!** Both jobs emit automated 500/1K/2K full-checkpoint STIT readouts (`cfg=2.0` AND `cfg=1.0`) + `eos-margin` traces. |
| **T+4:00 – T+9:00** | **Job A3 (`~4.5h` GPU, conditional on B2 1K smoke PASS):** Exp R3 **`C_v3` (`UPB-v3-Hybrid`) + `Shuf_v3`** (4K steps each, holding out `/ɡ/` + `rw`, full-ckpt 1K/2K/4K eval + `P-DOSE`). | **Job B3 (`~4.5h` GPU):** Extend B2's `B_fixed` and `C_v2` to 4K + run **Exp R4 (`SubFrame-REPA` 2K screen)** vs. shuffled-REPA control on DGX2. | **Fault isolation:** If `C_v3` hits NaN/non-finite loss or `>10%` caps at 500 steps, DGX1 automatically falls back to **Job A3-FB (`A20H` rebase eval completion + `P3B` readout + `Exp3b` Perceiver resampler dry-run)**—never idling DGX1! |
| **T+9:00 – T+12:00** | **Job A4 (`~2.5h` GPU, conditional on A3 PASS):** First 2-arm native donor admission screen (`A0 replay-only` + `A3 selective + KC + Δh-INV`) on winning `C_v3` 4K parent using cleared `CV17 Arabic` (or `kab`/`ta` if B1 cleared them). | **Job B4 (`~2.5h` GPU):** Matched `A1 encoder-only` + `A2 selective + KC (no Δh-INV)` on the identical `C_v3` 4K parent + full neutral-aligned STIT & `H1` host-voice readout + compact morning listening pack (guaranteed full-checkpoint!). | **Sol Co-Research Gate:** Package A1–A4 & B1–B4 raw JSONs + STIT tables into a compact evidence snapshot for `scripts/sol_coreview.sh` before scaling to 2nd seed or `>10` donors. |

**Total Overnight Envelope:** `~10–11 GPU-h` per DGX (`~20–22` aggregate GPU-h), yielding decisive answers on: (1) true full-checkpoint UPB-native performance & CFG physics, (2) whether `Δh-INV` breaks Layers 6–11 voice-gating, (3) whether `UPB-v3-Hybrid` beats `B_fixed`, `C_v2`, and `Shuf_v3` on held-out composition, (4) whether `SubFrame-REPA` accelerates phonetic convergence, and (5) native donor acquisition vs. cross-language reuse.

---

## 12. Evidence Limitations and Unresolved Questions

Because the two DGX Spark machines were inaccessible during this review, the following items **could not be verified locally** and must be checked first when network access returns:

1. **Exact remote `neon-experiments-fixed/bin/eval_cpe_free_running.py` source (`[REMOTE-UNVERIFIED]`):** Cannot locally verify whether `neon-experiments-fixed` natively honors `self_prompt` / `prompt_audio` (if not, `run_upb_native_joint_freerun.sh` leaked target audio into `prompt_audio` on the 4-pair controllability panels).
2. **Exact remote `neon-experiments-fixed/neon_cpe/encoder.py` (`[REMOTE-UNVERIFIED]`):** Locally verified against the audited `20261204_audit/evidence/workerA/code/upb_encoder/encoder.py` (which matches the exact `33` vs. `26` tensor counts in `EXECUTION.md:118`). Still confirm live file SHA on DGX1/DGX2 matches and did not silently add word boundaries to Arm B.
3. **Exact `|atomic_vocab|` (`V`) and per-language row/speaker distribution of `mls23clean/train.jsonl` (SHA `3e202b…`):** Known total `2,528` train rows (`EXECUTION.md:109`), but per-language counts, unique speaker counts, and exact `V` reside only on DGX.
4. **Raw per-token probe outputs of Dec 6 Tamil & Kabyle panels (`46d0f3a4…`, `5e9b0b01…`):** Local `20261206_upb_controllability/REPORT.md` summarizes only pooled `/ɖ/` hit rates without per-condition (`true/null/wrong`), per-token (`intervened` vs. background), or plain `/d/` false-alarm breakdowns.
5. **Completed outcomes of Dec 5 evening runs `A20H-v1-eval-rebase` and `P3B-GPU-R1`:** Both were `RUNNING` at the last local `EXPERIMENTS.jsonl` sync (`rows 401, 405`).
6. **Listening verification:** No human listening was possible here; no audio files exist in `research/upb/` (and the local desktop listening pack was generated from the invalidated CPE-only overlay anyway).
7. **Ledger sync debt:** `EXPERIMENTS.jsonl` (406 rows) omits most Dec 3 night–Dec 5 afternoon runs (`B5b–B30U-S`, `K1–KC`, `H1–VI-B`, `U1–U7G`, `A10–A40F`, `G2PMT`, `B-LAYER R2`), which exist only in `NEXT.md` and `reviews/`. Re-running `scripts/sync_ledger.py` on return is recommended.

---

## 13. Source References and Relevant Literature

### 13.1 Primary Local Repository Evidence Inspected
- **UPB-Native Trainer, Configs & Runners:**
  - `research/upb/scripts/train_upb_native.py` (`:1-418`, HEAD `7f0119a`, SHA `dc0c90df…`)
  - `research/upb/experiments/UPB_NATIVE_ENGLISH24L_LOCAL.yaml` (`:1-57`)
  - `research/upb/experiments/run_upb_native_full.sh`, `run_upb_native_lr_fork.sh`, `run_upb_native_freerun.sh` (`:1-98`), `run_upb_native_joint_freerun.sh` (`:1-97`)
  - `research/upb/experiments/build_upb_controllability_manifest.py` (`:1-72`), `build_upb_donor_access_manifest.py` (`:1-79`)
  - `research/upb/experiments/UPB_NATIVE_{B,C}_QUEUE.json`, `UPB_NATIVE_{B,C}_FREERUN_*_QUEUE.json`, `UPB_NATIVE_{B,C}_LR_FORK*_QUEUE.json`
- **December 5–6 UPB-Native Reports & Raw Readouts:**
  - `research/upb/reviews/20261205_sol_g2p_foundation/REPORT.md` (`:1-134`)
  - `research/upb/reviews/20261205_upb_native_overnight/EXECUTION.md` (`:1-187`)
  - `research/upb/reviews/20261206_upb_morning/{REPORT.md,CAPABILITY_ACQUISITION_PLAN.md,readout_with_italian/PER_LANGUAGE.md}`
  - `research/upb/reviews/20261206_upb_controllability/{REPORT.md,DONOR_READINESS.md}`
- **Canonical UPB State, History & Inventories:**
  - `research/upb/{AGENTS.md,STATE.md,FINDINGS.md,HANDOFF.md,UNIVERSAL_BACKBONE_ROADMAP.md,STIT_CAPABILITY_MATRIX.md,STIT_INTEGRATION_ASSESSMENT.md,IDEA_INVENTORY.md,DONOR_ATLAS.md,ACQUISITION_PLAYBOOK.md,EOS_PLAYBOOK.md,EXPERIMENTS.jsonl}`
  - `research/upb/reviews/20261204*/`, `research/upb/reviews/20261205_{overnight,compositional_a20g,blayer_r2,g2p_4k,consolidation,report_update,impl_a1,impl_b2}/`
- **CPE Encoder, Phonetic Schema, Serving & Pocket TTS Source:**
  - `research/upb/reviews/20261204_audit/evidence/workerA/code/upb_encoder/{encoder.py,phonetics.py,serving_bridge.py}`
  - `research/upb/reviews/20261204_voicegate_eos/evidence/code/distill.py`
  - `research/upb/integration/agentA_neon_fable/neon_exp2/bin/{train_cpe_distill.py,eval_cpe_free_running.py}`
  - `hybrid/tts/phonemes/{batch.py,frontend.py,context_g2p.py,inproc_build.py}`
  - `labs/phoneme_tts/{ipa_words.py,rule_g2p.py,ipa_structure.py,g2p/v1/*,g2p/v2/*}`
  - `.work/research-src/pocket-tts/{pocket_tts/config/english_2026-09_24l.yaml,pocket_tts/modules/text_conditioner.py,training/configs/finetune_language.yaml}`
- **STIT Evaluation Framework (`~/source/personal/mynah-stit/`):**
  - `README.md`, `CHANGELOG.md`, `src/stit/{genaudio.py,calibration.py,contrast.py,regress.py}`, `examples/runners/hidden_state_probe_runner.py`
- **Prior Independent Reviews (`~/upb-independent-reviews/`):**
  - `NEON_INDEPENDENT_ML_RESEARCH.md`, `NEON_CROSS_analysis_v2.md`, `neon-experiments/NEON_RESEARCH_BLUEPRINT.md`, `FABLE_SCIENTIFIC_REVIEW.md`, `FABLE_NEON_CROSS_REVIEW.md`, `DEEPSEEK_RESEARCH_DISCOVERY.md`, `DEEPSEEK_NEON_CROSS_REVIEW.md`, `fable-campaign-audit/`, `fable-experiments/`, `deepseek-experiments/`.

### 13.2 Verified Scientific Literature References
1. **Lux, F., & Vu, N. T. (2022).** *Language-Agnostic Meta-Learning for Low-Resource Text-to-Speech with Articulatory Features.* ACL 2022. [`arXiv:2203.03191`](https://arxiv.org/abs/2203.03191) *(Articulatory feature representation + LAML for cross-lingual TTS transfer.)*
2. **Lux, F., Meyer, S., Behringer, L., Zalkow, F., Do, P., Mattiske, M., Müller, M., & Vu, N. T. (2024).** *Meta Learning Text-to-Speech Synthesis in over 7000 Languages.* Interspeech 2024. [`arXiv:2406.06657`](https://arxiv.org/abs/2406.06657) *(Massively multilingual articulatory TTS and phylogenetic/typological language initialization.)*
3. **Boffi, N. M., Albergo, M. S., & Vanden-Eijnden, E. (2025).** *How to build a consistency model: Learning flow maps via self-distillation.* *(Theoretical foundation of Lagrangian Self-Distillation [LSD] used in Kyutai Pocket TTS.)*
4. **Yu, S., Kwak, S., Jang, H., Jeong, J., Huang, J., Shin, J., & Xie, S. (2025).** *Representation Alignment for Generation: Training Diffusion Transformers Is Easier Than You Think (REPA).* ICLR 2025 (Oral). [`arXiv:2410.06940`](https://arxiv.org/abs/2410.06940) *(Training-only mid-layer alignment to pretrained SSL teachers accelerating generative convergence >17×.)*
5. **AlignDPO (2026).** *AlignDPO: Preference-Gated Alignment for Reducing Hallucination in Decoder-Only TTS.* [`arXiv:2609.12855`](https://arxiv.org/abs/2609.12855) *(Alignment-Emerged Attention Maps [AEAMs] and moderate-sharpness training-only alignment regularization.)*
6. **Zhong, J., Richmond, K., Su, Z., & Sun, S. (2024/2025).** *AccentBox: Towards High-Fidelity Zero-Shot Accent Generation.* ICASSP. [`arXiv:2409.09098`](https://arxiv.org/abs/2409.09098) *(Speaker-accent disentanglement in zero-shot multilingual TTS.)*
7. **Accent Vector (2026).** *Accent Vector: Controllable Accent Manipulation for Multilingual TTS Without Accented Data.* [`arXiv:2603.07534`](https://arxiv.org/abs/2603.07534) *(Disentangling accent from speaker timbre without parallel accented corpora.)*
8. **Yu, T., Kumar, S., Gupta, A., Levine, S., Hausman, K., & Finn, C. (2020).** *Gradient Surgery for Multi-Task Learning (PCGrad).* NeurIPS 2020. [`arXiv:2001.06782`](https://arxiv.org/abs/2001.06782) *(Projecting out negatively aligned multi-task gradients to mitigate interference.)*
9. **Zeyer, A., Schlüter, R., & Ney, H. (2021).** *Why does CTC result in peaky behavior?* Interspeech 2021. [`arXiv:2105.14849`](https://arxiv.org/abs/2105.14849) *(Explains why CTC non-blank occupancy collapses to 1-frame spikes and cannot measure phonetic duration.)*
10. **Mortensen, D. R., Li, X., Littell, P., Michaud, A., Rijhwani, S., Anastasopoulos, A., Neubig, G., & Levin, L. (2020).** *AlloVera: A Multilingual Allophone Database.* LREC 2020. [`arXiv:2004.08031`](https://arxiv.org/abs/2004.08031) *(Universal phone-to-language phoneme mapping framework.)*
