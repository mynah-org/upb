# Independent Strategy Review — Track S (`docs/SUPERVISED_TRACK.md`)

Labels used throughout: **(E)** follows directly from the provided records and verified source files ([acquire3.py](file:///Users/gabrielemastrapasqua/source/personal/upb/upbn/acquire3.py), [train.py](file:///Users/gabrielemastrapasqua/source/personal/upb/upbn/train.py), [encoder.py](file:///Users/gabrielemastrapasqua/source/personal/upb/upbn/encoder.py)); **(H)** testable hypothesis; **(S)** speculation.

---

## 1. Verdict on the diagnosis

**Has the project over-emphasised held-out composition and under-explored ordinary supervised expansion?**
- **(E) Yes, unambiguously.** The project's own legacy lineage (`EU14`, `AFR7`, `Mixed21`, `Mixed23`) demonstrated that staged supervised multilingual training with replay scales to 21–23 languages in one 316 M backbone (`R2@13000` matched `EU14` at `.144` native WER and beat `AFR7` at `.371` clone WER). Yet on the UPB-native anchor (`W2-HYBRID`), **zero plain supervised acquisition runs (`--twin-weight 0`) exist**. Weeks were spent on zero-shot held-out emphatics (marking established, realised identity not — 1 of 3 seeds), twin-contrast losses that damaged plain twins, sequential A→B/B→A ordering (1 seed; second evaluator failed its own control), and designing a revision-6 loss before checking whether vanilla supervised flow-matching + replay already acquires Kabyle or a new language.
- **(E)** Worse, `W2-HYBRID` itself has not been validated as an ordinary TTS: naturalness, speaker similarity, RTF/memory, utterances >19 s, and any matched comparison against `EU14`/`Mixed23` are all unmeasured, while Yoruba stopping is already failing (19/60 = 32% at frame cap). The pivot to Track S is overdue.

**What evidence in the historical table supports or contradicts "a small amount of diverse speech suffices"?**
- **Supports (weakly, mostly on phonetically close languages):**
  - **(E)** `W2-HYBRID` reached the phone recogniser's real-speech floor on 4 of 7 languages (`cs`, `en`, `it`, `sw`) from 22.3 h total (~3.2 h/language average, 64k draws).
  - **(E)** In `EU14`, `en` (5.4 h, but warm-started from the English base) hit `.098` native WER vs `.090` real.
  - **(E)** Kabyle on `W2-HYBRID` acquired `zˤ` identity (110–129/150 vs real 132) from ~3 h in 4k donor draws (though with the twin term, partial `q`, damaged plain twins, and stopping regression).
- **Contradicts or sharply narrows the hypothesis:**
  - **(E)** In `EU14` and `AFR7`, **every language in the 3.9–8.2 h band except English had a large residual error gap** above its real-speech floor:
    - `pt` (3.9 h): `.130` vs real `.052` (**+0.078** WER — fails Track S's own +0.05 rule),
    - `hi` (5.0 h): `.231` vs real `.173` (+0.058, and degraded to **`.306`** in `R2@13000`),
    - `ko` (5.6 h): `.408` vs real `.209` (**+0.199**),
    - `am` (7.0 h): `.400` vs real `.235` (**+0.165**),
    - `zu` (8.2 h): `.407` vs real `.255` (**+0.152**),
    - `yo` (7.5 h): `.557` vs real `.458` (+0.099, tones only partly realised).
  - **(E)** Meanwhile the languages that hit near-floor WER in `EU14` (`it`, `es`, `fr`, `de`, `cs`) had **11–21 h** and **17k–155k draws**.
  - **(E)** Voice cloning magnified errors even at 10–20 h: in `s9`, `en` native `.098` → clone **`.283`**; `et` `.183` → **`.325`**; `cs` `.083` → **`.177`**; `pl` `.128` → **`.218`**; `fr` `.109` → **`.158`**.
  - **(H)** The historical record supports a *narrower* hypothesis than the owner's broad framing: **1–3 h may suffice for intelligibility on languages close to English/Romance/Bantu already in the backbone, but there is no evidence yet that 1–3 h suffices for typologically distant languages (`ko`, `hi`, `yo`, `am`, `zu`), nor for clean cross-lingual voice cloning or stable stopping.**

**What is NOT known that the table seems to say?**
1. **(E) "At the real-speech floor" on `W2-HYBRID` ≠ EU14-grade TTS.** `EU14` used Omni CTC v2 3B WER (real floors `.03–.10` on European languages); `W2-HYBRID` used `wav2vec2-xlsr-53-espeak-cv-ft` free PER (real floors `.19–.26` on `cs/en/it/sw` and a nearly blind **`.37–.55`** on `xh/yo/hi`). Matching a noisy 0.20–0.55 PER floor hides prosodic, acoustic, cloning, and fine-phonetic failures. The "7.5× fewer draws" comparison is apples-to-oranges.
2. **(E) `Mixed23` (`xh`, `sn` from ~1 h each) has no evaluation numbers in the table.** Listing it as evidence for ~1 h acquisition is unsupported by the record shown.
3. **(E) Whether the UPB feature encoder beats the legacy IPA tokenizer under supervised expansion is unknown.** No matched run compares them.
4. **(E) Unique hours, speaker count, corpus noise (MLS vs FLEURS vs CV17), and optimizer passes are completely confounded** across every row of the historical table.
5. **(E) Intermediate forgetting is hidden:** `R2@13000` regressed `hi` (`.231`→`.306`) and `cs` (`.083`→`.117`) even with massive replay; per-stage retention trajectories were never measured with power.

---

## 2. Literature

**Continual learning, replay, and regularisation:**
- **McCloskey & Cohen (1989)**, *Catastrophic Interference in Connectionist Networks: The Sequential Learning Problem* — baseline forgetting dynamics under sequential SGD.
- **Kirkpatrick et al. (2017)**, *Overcoming catastrophic forgetting in neural networks* (PNAS) — **EWC** (diagonal Fisher weight penalty); generally brittle in deep transformers where representational rotations preserve function while changing weights.
- **Li & Hoiem (2018; ECCV 2016)**, *Learning without Forgetting* (TPAMI) — **LwF** (function-space distillation from a frozen parent).
- **Chaudhry et al. (2019)**, *On Tiny Episodic Memories in Continual Learning* — simple **Experience Replay (ER)** consistently rivals or beats weight-regularisation methods (EWC, A-GEM) when storing a small buffer is permitted.
- **Rolnick et al. (2019)**, *Experience Replay for Continual Learning* (NeurIPS, **CLEAR**) and **Buzzega et al. (2020)**, *Dark Experience for General Continual Learning: a Strong, Simple Baseline* (NeurIPS, **DER/DER++**) — **key result for UPB**: combining balanced experience replay with *function-space anchoring* to the parent's outputs/representations on replayed samples consistently outperforms both pure replay and weight-space regularisation. (`acquire3.py` already implements this exact mechanism via `--anchor-z-weight` and `--anchor-eos-weight`.)
- **Mirzadeh et al. (2020)**, *Understanding the Role of Training Regimes in Continual Learning* (NeurIPS) and **Ibrahim et al. (2024)**, *Simple and Scalable Strategies to Continually Pre-train Large Language Models* (TMLR) — learning-rate schedules (re-warmup + **cosine decay/cooldown**), batch size, and replay mix dominate stability; constant LR without cooldown leaves transformers in high-drift basins.

**Low-resource / cross-lingual TTS adaptation and phonological features:**
- **Zhang et al. (2019)**, *Learning to Speak Fluently in a Foreign Language: Multilingual Speech Synthesis and Cross-Language Voice Cloning* (Interspeech) — documents **speaker–language entanglement** in multilingual TTS when a language has few speakers or distinct recording conditions; requires explicit disentanglement or speaker diversity.
- **Staib et al. (2020)**, *Phonological Features for 0-Shot Multilingual Speech Synthesis* (Interspeech) and **Lux & Vu (2022)**, *Language-Agnostic Meta-Learning for Low-Resource Text-to-Speech with Articulatory Features* (ACL) — articulatory features enable adaptation from **5–30 minutes** of speech and beat phoneme IDs primarily in the ultra-low-resource regime (minutes to ~1 h), with the advantage narrowing once several hours of data exist, and with genuinely novel articulations still needing target speech.
- **Casanova et al. (2022)**, *YourTTS: Towards Zero-Shot Multi-Speaker TTS and Zero-Shot Voice Conversion for Everyone* (ICML) — adding languages with small datasets works for intelligibility, but **cross-lingual speaker similarity degrades sharply** when the target language has low speaker/recording diversity.
- **Pratap et al. (2024)**, *Scaling Speech Technology to 1,000+ Languages* (JMLR, **MMS**) — scales low-resource TTS across 1,000+ languages, but relies on per-language models/adapters rather than a single shared backbone without adapters.

**Flow-matching, codec-LM, and continuous autoregressive models:**
- **Lipman et al. (2023)**, *Flow Matching for Generative Modeling* (ICLR); **Le et al. (2023)**, *Voicebox: Text-Guided Multilingual Universal Speech Generation at Scale* (NeurIPS); **Chen et al. (2024)**, *F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching* — flow-matching TTS scales cleanly across languages, **but these are non-autoregressive with explicit duration/alignment**, not autoregressive EOS models.
- **Wang et al. (2023)**, *Neural Codec Language Models are Zero-Shot Text to Speech Synthesizers* (**VALL-E**); **Zhang et al. (2023)**, *Speak Foreign Languages with Your Own Voice: Cross-Lingual Neural Codec Language Modeling* (**VALL-E X**) — autoregressive codec LMs with 3–5 s prompts suffer chronically from **exposure bias, trailing babble/silence, and stopping failures**.
- **Li et al. (2024)**, *Autoregressive Image Generation without Vector Quantization* (**MAR**, NeurIPS) — the closest architectural analogue to Pocket-TTS (autoregressive transformer producing conditioning $z_t$ for a small continuous diffusion/flow MLP head). Continuous autoregressive models experience severe train/inference distribution shift (exposure bias), explaining why `out_eos` calibration degrades first under fine-tuning.
- **Défossez et al. (2024)**, *Moshi: a speech-text foundation model for real-time dialogue* — Mimi 12.5 Hz codec.
- **Smith et al. (2024; arXiv 2023)**, *Continual Diffusion: Continual Customization of Text-to-Image Diffusion with C-LoRA* (TMLR) — naive sequential fine-tuning of continuous generative models causes rapid drift unless anchored or isolated.
- *Explicit uncertainty:* Peer-reviewed literature specifically studying **continual multilingual learning in continuous-latent autoregressive flow-matching TTS** is virtually nonexistent; continual TTS papers in ICASSP/Interspeech (2021–2024) mostly address speaker/emotion incremental learning in Tacotron2/FastSpeech2/VITS (I am not certain of exact author/title matches for those specific Tacotron/FastSpeech continual-TTS papers, so I omit them rather than guess).

**Data selection for speech:**
- **van Santen & Buchsbaum (1997)**, *Methods for Optimal Text Selection* (Eurospeech); **Black & Lenzo (2001)**, *Optimal Data Selection for Unit Selection Synthesis* (SSW) — greedy weighted coverage of **diphones and contextual units** (not monophones) beats random selection in tight budgets (~30–60 min).
- **Wei et al. (2014)**, *Submodular Subset Selection for Large-Scale Speech Training Data* (ICASSP) and **Wei et al. (2015)**, *Submodularity in Data Subset Selection and Active Learning* (ICML) — concave-over-modular feature/n-gram functions with cost-normalized greedy (knapsack / CELF, **Leskovec et al. 2007**, *Cost-effective Outbreak Detection in Networks*) outperform random at 5–20% data budgets, with diminishing returns at larger budgets.
- **Sorscher et al. (2022)**, *Beyond neural scaling laws: beating power law scaling via data pruning* (NeurIPS) — critical caveat: diversity/coverage selection **backfires on noisy corpora** by preferentially selecting corrupted, misaligned, or anomalous samples; strict quality filtering must precede coverage selection.

**What transfers vs does NOT transfer to Pocket-TTS + UPB (316 M):**
- **Transfers (H):** CLEAR/DER++ replay + function-space anchoring (`anchor-z`, `anchor-eos`); LR cooldown sensitivity (Mirzadeh 2020; Ibrahim 2024); continuous-AR exposure bias & EOS fragility (VALL-E, MAR); speaker–language entanglement risk (Zhang 2019; YourTTS); submodular diphone selection *only* below saturation and after quality filtering (Black & Lenzo 2001; Wei 2014; Sorscher 2022).
- **Does NOT transfer (H):** Voicebox/F5-TTS duration stability (they have no autoregressive `out_eos`); single-speaker 5–15 min adaptation claims (Lux & Vu 2022) do not guarantee 5 s zero-shot voice cloning; LLM 5–10% replay ratios (Ibrahim 2024) are too small when divided across 7–20 languages at batch size 8.

---

## 3. The baseline recipe (Section 3)

**Verdict: As currently wired in [acquire3.py](file:///Users/gabrielemastrapasqua/source/personal/upb/upbn/acquire3.py), the default acquisition recipe is NOT a clean plain baseline — it contains four silent recipe defects that bias it toward stopping regressions and parent drift.**

Verified directly in the code:
1. **(E) Constant LR (`--lr-min-ratio 1.0`), NO cooldown ([acquire3.py](file:///Users/gabrielemastrapasqua/source/personal/upb/upbn/acquire3.py#L112)):** Unlike `train.py` (`--lr-min-ratio 0.1`) and the legacy line (which needed 4× LR cooldowns to stabilise), `acquire3.py` keeps LR flat to step 1,000. On `W2-HYBRID`, un-averaged/un-cooled weights already had catastrophic stopping failures (`en` 20/60 cap hits vs EMA 1/60).
2. **(E) Step-1 EMA overwrite ([train.py](file:///Users/gabrielemastrapasqua/source/personal/upb/upbn/train.py#L122-L123), [acquire3.py](file:///Users/gabrielemastrapasqua/source/personal/upb/upbn/acquire3.py#L529)):** `ema_decay_at(step, 0.999) = min(0.999, (1+step)/(10+step))`. Starting from a converged EMA anchor with a **fresh** AdamW optimizer (zero second moments), **step 1 sets EMA decay to `2/11 = 0.182`**, immediately overwriting 82% of the converged anchor weights with noisy step-1 updates! At 250 / 500 / 1,000 steps, EMA decay is only 0.965 / 0.982 / 0.991 (effective window ~29–112 steps). Worse, `evaluate()` ([acquire3.py](file:///Users/gabrielemastrapasqua/source/personal/upb/upbn/acquire3.py#L625-L627)) evaluates **raw** weights, never swapping in EMA.
3. **(E) `--flow-batch-multiplier 1` ([acquire3.py](file:///Users/gabrielemastrapasqua/source/personal/upb/upbn/acquire3.py#L104)) vs `4` in `train.py` ([train.py](file:///Users/gabrielemastrapasqua/source/personal/upb/upbn/train.py#L73)):** `acquire3.py` silently uses 1 flow-time sample per frame instead of 4, quadrupling flow-matching gradient variance at batch size 8 (while `flow_net` is only 9.8 M of 316 M, so `fbm=4` is cheap).
4. **(E)/(H) `lr_encoder = 2e-4` is 20× `lr_backbone = 1e-5` on *shared* encoder parameters ([acquire3.py](file:///Users/gabrielemastrapasqua/source/personal/upb/upbn/acquire3.py#L110-L111), [encoder.py](file:///Users/gabrielemastrapasqua/source/personal/upb/upbn/encoder.py#L89-L144)):** `lr_encoder` updates not just the new language's FiLM row, but the shared `additive` core, `modifier` lane, `lang_film.basis_gamma`/`basis_beta`, `ctx_blocks`, and `out_proj` at `2e-4` while 50% of every batch is the new language (7× more than any individual parent language). That invites fast shared-encoder drift. Meanwhile `lr_backbone = 1e-5` (5× below `train.py`'s `5e-5`) is conservative — safe for retention, possibly slightly slow for genuinely novel acoustics in 1,000 steps.

**Concrete changes to the plain baseline:**
- **Keep (zero code needed):** `--scope joint`, `--twin-weight 0`, `--warmup 100`, zero-init new language row (`--init-language-from ""`, cleaner than typological warm-start for a baseline; `lang_dropout=0.4` already lets gradients flow into the shared core).
- **Change via existing CLI flags (zero code):** `--lr-min-ratio 0.1` (cosine cooldown), `--flow-batch-multiplier 4`, `--lr-encoder 5e-5` to `1e-4` (reduce 20× encoder/backbone mismatch; or split new-row LR from shared encoder if coding), `--weight-decay 0.01` on backbone (matching `train.py`).
- **Change via small surgical patch (strongly recommended before running):**
  - Fix EMA warmup when resuming/forking from an EMA parent (e.g., fixed `ema_decay = 0.99`–`0.995` or warmup offset `step + 200` so step 1 doesn't discard the anchor), and log EMA dev loss in `evaluate()`.
  - Consider **donor share = 0.25–0.375** (2–3 donor / 5–6 replay rows per batch of 8) once scaling past 7 languages; **0.5 is acceptable ONLY for this first 1,000-step diagnostic pilot** (each parent language gets just 0.57 rows/step — 4 rows cannot even cover 7 languages in one step!).

**Single most likely failure mode and how the pilot shows it:**
- **(H) Stopping regression (non-speech tails hitting the 240-frame cap) on parent languages and/or French — even with `--twin-weight 0`.** Every Kabyle arm regressed stopping up to 21% at cap, and there is no evidence the twin term was the sole cause: fresh AdamW + step-1 EMA wipeout + constant LR + `fbm=1` + MLS's ~15 s utterance/silence profile vs FLEURS/CV is a textbook recipe for `out_eos` miscalibration.
- **How the pilot detects it:** If **`S0` (replay-only)** already increases cap hits over the anchor, the recipe itself (EMA/LR/AdamW) is broken — stop before running French. If `S0` holds stopping flat while `R1`/`R3` blow past anchor cap rates (especially on `en`/`it`/`yo`), the cause is donor–replay duration/silence shift on `out_eos`, which points immediately to testing `--anchor-eos-weight > 0` / `--history-noise > 0` / `--freeze-modules out_eos`.

---

## 4. The pilot (Section 4)

**1. Are the arms matched and sufficient? NO — three concrete defects:**
- **(E) Defect 1 — RNG coupling breaks "identical replay rows drawn" ([acquire3.py](file:///Users/gabrielemastrapasqua/source/personal/upb/upbn/acquire3.py#L595), [L674](file:///Users/gabrielemastrapasqua/source/personal/upb/upbn/acquire3.py#L674)):** `draw("donor", ...)` runs before `draw_replay(...)` using Python's global `random.shuffle`. Because `R1`, `P1` (budgeted by hours, not row count), and `R3` have different donor pool lengths, `random.shuffle(donor_idx)` advances the global RNG differently on step 1 and reshuffles at different steps. **Replay draws will NOT match across arms** without giving each stream in `draw()` its own `random.Random` instance.
- **(E) Defect 2 — `S0` batch/replay mismatch:** With `--donor-share 0.0 --batch-size 8`, `S0` draws **8 replay rows/step** (2× the replay exposure of `R1`/`P1`/`R3`). With `--batch-size 4`, gradient variance changes. Acknowledge honestly that `S0` is a replay-only continuation drift control, not an identical-replay-count arm.
- **(E) Defect 3 — Severe arithmetic & prompt-assignment bug on MLS French:**
  - Section 4 states: *"1,000 steps draw 4,000 new-speech rows, i.e. about 5.5 passes over 1 h, 1.8 over 3 h, 0.55 over 10 h."* That assumes ~727 rows/h (~5 s/utt).
  - Historical Section 1.4 states: **`fr: 4,832 utterances / 20.0 h = 14.9 s/utterance ≈ 242 rows/h`!**
  - Consequences: (a) 4,000 draws is actually **~16.5 passes over 1 h**, **~5.5 over 3 h**, and **~1.65 over 10 h** (3× off!); (b) "reader-balanced 1 h" across ~130 training readers gives only **~1.8 utterances per reader**, which breaks `assign_independent_prompts` ([acquire3.py](file:///Users/gabrielemastrapasqua/source/personal/upb/upbn/acquire3.py#L428-L434)) — every reader with 1 utterance is dropped, and 2-utterance readers always reuse the same single prompt!; (c) utterances >20 s are dropped by `--max-seconds 20.0`, further shrinking rows/h.
  - **Fix:** Cap the number of training readers in `R1`/`P1` (e.g., 20–25 readers × ~10 utterances each, ≥2 utterances/reader guaranteed), and verify actual utterance counts after the `--max-seconds 20.0` filter before launching.

**2. Is French (MLS) the right first language and corpus?**
- **(H) Partially — and insufficient alone.** French is a *favourable* case (close to `en`+`it`, clean CC-BY-4.0, measurable floor, novel `/y ø œ ʁ/` — though note `hi`/`yo` already have nasal vowels). Passing on French MLS will NOT tell you whether 1–3 h works on distant languages (`ko`, `am`, `kab`), AND MLS's ~15 s read audiobooks introduce a domain/duration shift against `W2-HYBRID`'s FLEURS/CV pool.
- **(E)** More importantly, **French cannot answer Section 8 Question 1** ("does plain supervision acquire what the twin-term arms acquired?") because French has no twin-term baseline and no calibrated segment-identity evaluator. **Kabyle** already has both. Running a single plain-supervised Kabyle arm (`--twin-weight 0`) first is far more decisive per GPU-minute.

**3. Is the dose design (1 h / 3 h / 10 h at fixed steps) confounded, and how to separate unique hours from passes within ~1.6 GPU-h?**
- **(E) Yes, confounded** — especially at 16.5 vs 5.5 passes! If `R3` beats `R1` at 1,000 steps, you don't know if 1 h lacked diversity or overfit over 16.5 epochs; if they tie, `R3` might simply be under-trained.
- **Zero-extra-training fix:** Save checkpoints at **`250, 333, 500, 750, 1000`** (exact 3× step ratios matching the 3× data ratio!).
  - **Iso-compute:** `R1@1000` vs `R3@1000` (4,000 donor draws each).
  - **Iso-pass:** `R1@333` vs `R3@1000` (and `R1@250` vs `R3@750`) — identical passes over donor speech!
  - **Overfitting vs saturation curve:** Track `R1` across `250 → 333 → 500 → 1000` on held-out French dev loss (EMA) and PER. If `R1` peaks at 333–500 and degrades by 1,000 while `R3` keeps improving below `R1`'s peak, repeated exposure does *not* substitute for unique hours. (Caveat: iso-pass still differs in replay/optimizer steps, which is acceptable within a 1.6 GPU-h budget.)

**4. Are the rules and thresholds defensible with 60 sentences and one seed? NO.**
- **(E) Rule 1 (`PER <= floor + 0.05` on 60 utt):** On `W2-HYBRID`, 60-utterance 95% CIs are already 0.05–0.12 wide (`en` ±0.025, `cs` ±0.032, `xh` ±0.059). Worse, novel French phones (`/y ø œ ʁ ɑ̃ ɛ̃ ɔ̃/`) are ~15–20% of tokens — a model can completely neutralise `/y ø œ/` and still pass overall PER within +0.05! Require ≥100 sentences, paired bootstrap CI, and a **per-phone confusion check on the novel French phonemes**.
- **(E) Rule 2 (no parent language worse by > 0.05 on 188 generations):** 188 / 7 ≈ **27 utterances per language**, giving ~0.08–0.15 CI width per language — far too noisy for a 0.05 cutoff! Also allows **generational ratcheting** (+0.04 loss per generation × 3 generations = +0.12 unflagged collapse). Must use paired tests against **both parent and G1**.
- **(E) Rule 3 (aggregate cap hits ≤ anchor + 5/188):** Allows one healthy language (`en`, `it`) to regress from 0/27 to 5/27 (+19%!) if `yo` randomly drops by 1. Must be **per-language** (e.g., no stable language increases by >2 cap hits / >8%, plus aggregate ≤ +5/188, plus a French cap-rate limit).
- **(E) Rule 4 ("`P1` beats `R1` by more than `|R1_s1 - R1_s2|`"):** Statistically invalid — 2 seeds give **1 degree of freedom** (25% chance the noise gap is <0.45σ, causing false claims; 10% chance it is >2.3σ, hiding real gains). Replace with: (a) paired bootstrap 95% CI of `PER(P1) - PER(R1) < 0` on ≥100 sentences **plus** a practical margin (≥0.02 overall PER or ≥0.05 on rare/novel phones), confirmed on a second seed of **both** `R1` and `P1` only if seed 1 clears the practical margin.

**5. Cheapest decisive 4-training sequence (strict order, after fixing RNG + LR decay + `fbm=4` + MLS reader cap):**
1. **`K0_plain`** (Kabyle, `--twin-weight 0`, matched to existing twin-term Kabyle arm): tests immediately whether plain supervision acquires `zˤ`/`q` without damaging plain twins and whether stopping still regresses.
2. **`S0`** (replay-only continuation on `W2-HYBRID`): isolates optimizer/EMA/LR drift from donor-corpus interference. *(If `K0_plain` has zero stopping regression and clean parent retention, `S0` can be deferred and its slot reclaimed!)*
3. **`R1`** (1 h French MLS random, capped to 20–25 readers × ~10 utt, checkpoints `250, 333, 500, 750, 1000`): tests the low-resource hypothesis on a new language and yields the pass curve.
4. **Conditional Run 4:**
   - If `K0_plain`/`S0` regresses stopping → **`K0_fix`** (with `--anchor-eos-weight` / `--history-noise` or EMA fix).
   - Else if `R1` fails French acquisition → **`R3`** (3 h random, checkpoints `250, 333, 500, 750, 1000`) to measure dose + iso-pass (`R1@333` vs `R3@1000`).
   - Else if `R1` already passes cleanly → do **not** test `P1` at saturated 1 h; run **`R_20m` vs `P_20m`** (if budget allows) or **1–3 h on a distant language (`ko`/`am`)** where headroom exists.

---

## 5. Selection and the Replay Bank (Section 5)

**Making `P1` vs `R1` genuinely fair:**
- Hold strictly identical across `P1` and `R1`:
  1. **Same pre-filtered candidate pool** (identical quality/SNR/alignment-confidence/duration filtering and held-out reader exclusion — otherwise `P1` wins by filtering junk, not by phonetic coverage).
  2. **Same total audio seconds (±1%) AND same speaker count + per-speaker min/max utterance bounds** (ensuring identical prompt diversity in `assign_independent_prompts`).
  3. **Matched utterance-duration distribution (length-bucket quotas):** Naive `gain / seconds` greedy selection heavily biases toward short 3–5 s utterances, giving `P1` 2–3× more rows, higher EOS density, and different pass counts than `R1`. Enforce matched duration buckets!
  4. **Same `v3.profile`** (computed on the full French candidate pool, not per subset) and **identical replay draws** (post-RNG fix).

**Objective and algorithm:**
- **Do NOT use monophone coverage alone:** 1 h of French (~35k–45k phones) saturates monophones in ~3 minutes.
- **Objective:** Weighted concave-over-modular (submodular) function over **contextual units**:
  $$F(S) = \sum_{u \in \mathcal{U}} w_u \log\!\left(1 + \frac{c_u(S)}{\tau_u}\right)$$
  combining: (1) **diphones and word-boundary transitions** (`#C`, `V#`), (2) **parent-novel phones & feature bundles** up-weighted relative to the current anchor's inventory (e.g. French `/y ø œ ʁ ɑ̃ ɛ̃ ɔ̃ ɲ ɥ/`), (3) **minimal-pair / rare contrast environments**, and (4) **prosodic/structural strata** (utterance-final segments, stress/boundary positions).
- **Mandatory pre-filter:** Drop bottom-decile alignment-confidence / ASR-WER / SNR outliers *before* greedy selection, because coverage maximisers otherwise vacuum up G2P/alignment errors that produce fake "rare diphones" (Sorscher et al. 2022).
- **Algorithm:** Lazy cost-normalized greedy (CELF; Leskovec et al. 2007; Wei et al. 2014) under hard duration budget, per-speaker min/max caps, and length-bucket quotas.
- **CPU pre-check (0 GPU-h):** Measure the actual diphone & novel-phone coverage gap between `P1` and `R1` on MLS French *before* launching GPU runs. If random 1 h already covers >95% of French diphones ≥5 times, expect a null result at 1 h and test selection at **15–30 minutes** or on a skewed corpus (Common Voice / Kabyle).

**When does the literature say coverage selection helps?**
- **(E/H)** Strongly at **tight budgets below diphone saturation** (~10–45 min), on **skewed/redundant corpora** (repeated CV sentences, single-domain), or for **rare target contrasts** (<5% utterance prevalence). Weakly or negatively on clean, already-diverse corpora past saturation (like ≥1 h MLS audiobooks), or when evaluated only on aggregate PER.

**Building, validating, and sizing the Phonetic Replay Bank (7 → 8+ languages):**
- **Size:** **~200–400 utterances (~30–60 min) per language** (7 languages ≈ 1.4k–2.8k rows / 3.5–7 h; 20 languages ≈ 4k–8k rows / 10–20 h — trivially cacheable). Why not smaller? Each language needs **≥10–20 speakers (≥2 utts each)** to avoid collapsing voice-cloning diversity during replay, full diphone + plain-twin + novel-contrast coverage, **both short and long utterances (2–18 s)** to anchor `out_eos`, and **~10–20% reserved regression-memory slots** (e.g. `yo` long utterances, Kabyle plain twins). At 4,000 replay draws across 8 languages (500 draws/lang), 300 rows/lang = ~1.7 passes/lang (high diversity, low memorization).
- **Validation (matched compute):** Compare (a) full stratified parent pool vs (b) 30–60 min/lang Phonetic Replay Bank vs (c) equal-size random-subsampled bank on a real expansion, scoring **PER, rare-contrast/plain-twin FA, parent speaker similarity, and per-language stopping**. Enforce cryptographic disjointness from all eval/calibration panels (speaker + text).

---

## 6. Promotion gates (Section 6)

**Missing gates:**
1. **Cross-lingual voice cloning gate** (parent speaker → new language, AND new-language speaker → parent languages): `s9`'s English native `.098` vs clone `.283` proves native/same-language evaluation completely hides cloning collapse.
2. **Novel-phoneme / targeted contrast confusion gate:** Per-phoneme recall and confusion matrix for newly introduced sounds (e.g., French `/y ø œ ʁ ɑ̃ ɛ̃ ɔ̃/`), not just aggregate PER.
3. **Cumulative drift gate (vs introduction anchor G1, not only vs G_{k-1}):** Prevents death by a thousand +0.03 cuts across generations.
4. **Trailing-silence & duration-ratio gate:** Measures non-speech tail length and speaking-rate drift even on utterances below the 240-frame cap.
5. **Evaluator calibration validity gate (fail-closed):** Any language whose recogniser real-speech floor exceeds ~0.30 (`hi` 0.547, `yo` 0.446, `xh` 0.366 in wav2vec2) must be stamped **INCONCLUSIVE / UNCALIBRATED**, never "at floor = pass".
6. **Automated leakage & subset-licence gate:** Hash-verified zero speaker/text overlap with eval panels + licence record per manifest.
7. **Null-language (`lang_id=0`) sanity check:** Confirms `lang_dropout` fallback has not silently broken.

**Gates currently unmeasurable on `W2-HYBRID` (E):**
- Naturalness / human listening pack; speaker similarity (STIT direct runner not yet run on `W2-HYBRID`); utterances >19 s (240-frame cap); RTF / memory / standalone loader parity; reliable intelligibility on `hi/xh/yo` (wav2vec2 blind); calibrated segment-identity rules for any language besides Kabyle.

**Order to build missing measurements (highest risk & cheapest first):**
1. **Trailing-silence / duration-ratio + per-language cap-hit breakdown** (CPU, trivial to add; targets the #1 known failure).
2. **Speaker similarity (STIT direct runner, same-lang + cross-lang)** on `W2-HYBRID` first to establish the anchor floor.
3. **Reuse Omni CTC v2 3B from the legacy line** (per Rule 9!) + **novel-phone confusion breakdown**: immediately fixes the blind `hi/yo/xh` evaluation AND gives the first apples-to-apples benchmark between `W2-HYBRID` and `EU14`/`Mixed23`.
4. **Blinded mini-listening pack** (15–20 paired clips per new language + 5 per parent language vs real speech & parent anchor; mandatory before promoting any generation).
5. **Long-utterance set (20–30 s) + export parity/RTF benchmark** (required before promoting G2, not blocking the French pilot).

**Testing retention with power without linear evaluation cost:**
- **Two-tier evaluation:**
  - **Tier 1 (Every checkpoint / arm screening — O(1) cost):** (a) Teacher-forced **EMA dev loss** (`flow_diag` + `eos` per language) across *all* languages — costs seconds (no autoregressive sampling) and flags any drifting language immediately; plus (b) a fixed **Canary Generation Panel** (~25 utts × 5–6 sentinel languages: `en`, `yo`, prior generation's language, + 2–3 rotating older languages ≈ 150 generations) using **paired utterance-level bootstrap** against parent and G1.
  - **Tier 2 (Promotion gate only — run ONCE on the winning candidate before promoting G_k):** Full powered paired panel (≥60–100 utts/lang, native + cross-lingual clone) across all languages. Even at 20 languages × 60 utts = 1,200 generations, running once per promoted generation costs ~0.2–0.4 GPU-h and uses paired differences on frozen sentences/prompts to cut variance by ~30–50%.

---

## 7. Risks and failure modes of the strategy as a whole

1. **(E/H) Compounding EOS / stopping failure:** Already present in `W2-HYBRID` (`yo` 32%), raw weights (`en` 33%), and every Kabyle run (up to 21%). Mixing 15 s MLS audiobooks into shorter FLEURS/CV replay without fixing EMA/LR/`out_eos` anchoring risks baking progressive stopping decay into the generational lineage.
2. **(E/H) Capacity dilution & rank-16 Language FiLM interference ([encoder.py](file:///Users/gabrielemastrapasqua/source/personal/upb/upbn/encoder.py#L89-L103)):** `LowRankLanguageFiLM` has shared `basis_gamma`/`basis_beta` of rank 16 updated at `2e-4` (20× backbone LR). Each sequential expansion rotates the shared basis for all earlier languages; beyond 16 languages the FiLM space saturates linearly. Simultaneously, at fixed `donor-share=0.5`, each parent language's batch share shrinks as $0.5 / L$ (only 3.1% at $L=16$ = ~250 rows in 1,000 steps!).
3. **(H) Speaker–language leakage:** Training on single-corpus additions (e.g. MLS audiobooks) with same-speaker/same-language prompts encourages the model to bind French phonology/FiLM to audiobook narrator acoustics, degrading cross-lingual voice cloning in both directions.
4. **(E/H) Evaluator circularity & Goodharting:** Relying on `wav2vec2-xlsr-53-espeak-cv-ft` rewards espeak-like canonical phones, is blind on `hi/yo/xh`, and misses vocoder/flow artifacts. Promoting generations on weak evaluators risks irreversible lineage drift.
5. **(H) Unverified UPB-encoder tax:** Committing Track S exclusively to `W2-HYBRID`'s `hybrid_v3` encoder (with `lang_dropout=0.4`, `interaction_dropout=0.3`, strict additive/modifier constraints designed for Track C) without ever benchmarking it against `EU14`/`Mixed23` or `atomic_fixed` risks carrying an architectural quality ceiling into production.
6. **(H) Generational lock-in:** Promoting G2→G3→G4 before closing the measurement gaps (speaker sim, listening, cross-lingual cloning, cumulative drift) could force discarding multiple generations once real quality bugs surface.
7. **(H) Licence tainting:** In one consolidated backbone, a single non-commercial or share-alike subset silently entering G_k permanently taints G_k and every descendant; licence verification must be an automated pre-flight hard gate, not a manual note.
8. **(H) G2P / IPA schema drift across languages:** Inconsistent IPA conventions across `espeak-ng` vs custom rule tables (stress, length, rhotics, nasal diacritics) silently corrupt shared articulatory features.

---

## 8. Interaction of the two tracks

- **Should the corrected twin objective (revision 6) be tested inside Track S or kept separate?**
  - **Keep it strictly in Track C.** Neither `--twin-weight 0` nor revision 6 has been run yet; putting revision 6 into Track S before seeing what plain supervision achieves repeats the exact premature-complexity mistake this strategy corrects.
  - **Graduation rule into Track S:** Revision 6 enters Track S *only if* (1) plain supervised training (`--twin-weight 0`) fails to acquire a real contrast on a matched run, AND (2) revision 6 beats `--twin-weight 0` on both target recall and plain-twin false alarm without regressing stopping or parent retention.
  - **Distinction:** Function-space replay anchoring (`--anchor-z-weight`, `--anchor-eos-weight`) and `--history-noise` are *general continual-learning stabilisers*, not Track C contrastive terms — they belong in Track S immediately if `K0_plain`/`S0` shows stopping or retention drift.
- **What would justify stopping (or mothballing) Track C?**
  1. **Practical redundancy:** Track S shows 20–60 min of plain supervised speech acquires novel consonant/vowel classes cleanly without harming twins or retention (reducing zero-shot composition to pure curiosity research).
  2. **Null signal after clean evaluation:** After fixing the second evaluator to pass its own control and testing 3 seeds on a broader generation (`G2`/`G3`), zero-shot *realised identity* (not merely marking) still fails to beat `atomic_fixed` / `hybrid_v3_shuffled` across ≥2 distinct held-out phoneme classes.
  3. **Product tax:** A matched supervised test shows `hybrid_v3`'s compositional constraints measurably hurt fluency, naturalness, or cloning relative to `atomic_fixed` / IPA tokenizer.
- **Periodic test linking the two tracks:**
  - **One inference-only "Generational Composition Probe" (<0.05 GPU-h) run once per promoted Track S generation (`G1`, `G2`, `G3`, …)** on a frozen battery of held-out unseen feature combinations whose component features appear separately in `G_k`'s supervised languages (e.g. after adding French front-rounded vowels to `G1`'s nasal vowels, test zero-shot nasal front-rounded vowels + held-out emphatics). This directly tests whether scaling supervised coverage organically unlocks compositionality without bespoke losses.

---

## 9. The cheapest decisive next steps (within the ~4 GPU-hour ceiling)

| # | Experiment / Analysis | Cost | What it decides |
|---|---|---|---|
| 1 | **CPU pre-flight & surgical fixes:** (a) fix per-stream RNG in `acquire3.py` so replay draws truly match; (b) log EMA dev loss & fix step-1 EMA reset when forking from EMA parent; (c) audit MLS French duration/reader distribution after `--max-seconds 20` and compute CPU-only `P1` vs `R1` diphone/novel-phone coverage at 20 min / 1 h / 3 h. | **0 GPU-h** (CPU only) | Eliminates 3 proven bugs/confounds before spending GPU; tells you *before* running GPU at what hour budget phonetic selection has headroom. |
| 2 | **`W2-HYBRID` anchor audit:** Run Omni CTC v2 3B WER/CER on the 7 languages, STIT speaker similarity (same-lang + cross-lang), trailing-silence metric, and a 15-min owner listen on 20 anchor clips. | **~0.20 GPU-h** | Establishes real G1 baseline; checks whether `W2-HYBRID` is fit to parent G2 and how it compares to `EU14`/`Mixed23`. |
| 3 | **`K0_plain` (Kabyle, `--twin-weight 0`, `--lr-min-ratio 0.1`, `--flow-batch-multiplier 4`, `--lr-encoder 1e-4`, 1,000 steps):** Matched data/seed to existing Kabyle twin-term arm, read on existing emphatic + plain-twin + preservation + stopping panels. | **~0.35 GPU-h** | Directly answers Section 8 Q1: whether plain supervision acquires `zˤ`/`q` without damaging plain twins, and whether stopping still regresses without the twin term. |
| 4 | **`S0` (replay-only continuation) OR `K0_eos_fix` (conditional):** If `K0_plain` regresses stopping/retention, run `S0` to separate recipe drift from donor shift (and test `--anchor-eos-weight` / `--history-noise` if `S0` is clean but `K0_plain` regressed). If `K0_plain` is clean on stopping & retention, run `S0` only if needed as the zero-point. | **~0.35 GPU-h** | Prevents wasting the French sweep on a broken optimizer/EMA/EOS recipe. |
| 5 | **French `R1` (1 h random, capped to 20–25 readers × ~10 utt, checkpoints `250, 333, 500, 750, 1000`):** Scored on ≥100 held-out French utterances with Omni CTC 3B WER + wav2vec2 PER + novel-phone confusion (`/y ø œ ʁ ɑ̃ ɛ̃ ɔ̃/`) + speaker similarity (same + cross-lang) + per-language cap hits. | **~0.40 GPU-h** | Tests whether 1 h plain supervised speech suffices for French and reveals whether 1 h saturates or overfits across passes. |
| 6 | **Conditional decisive contrast (1–2 arms):** If `R1` fails French acquisition → run **`R3`** (3 h random, checkpoints `250, 333, 500, 750, 1000` for iso-pass vs `R1@333`) + **`P1`** (1 h duration/reader-matched coverage selection). If `R1` already passes cleanly → skip saturated 1 h selection; run **`R_20m` vs `P_20m`** OR **1–3 h on a distant language (`ko` or `am`)** where legacy models struggled at 5–7 h. | **~0.45–0.85 GPU-h** | Separates unique hours from repeated exposure, tests coverage selection *only where headroom exists*, or tests the strategy's real breaking point (distant languages). |

**Total planned cost: ~1.75–2.15 GPU-hours**, leaving **~1.85–2.25 GPU-hours** inside the 4 GPU-hour ceiling for 2nd-seed verification and G2 consolidation.

---

## 10. Specific items in `docs/SUPERVISED_TRACK.md` that are wrong, overstated, or missing

1. **Wrong (Section 4 — pass-count math):** Claims 4,000 draws = 5.5 passes over 1 h, 1.8 over 3 h, 0.55 over 10 h. Historical Section 1.4 shows MLS French is 4,832 utt / 20.0 h (**14.9 s/utt ≈ 242 rows/h**), so 4,000 draws is **~16.5 / 5.5 / 1.65 passes** (off by 3×), and reader-balanced 1 h across ~130 readers gives ~1.8 utt/reader, breaking `assign_independent_prompts`.
2. **Wrong (Sections 3 & 4 — "NO new code" + "identical replay rows drawn"):** Verified in [acquire3.py](file:///Users/gabrielemastrapasqua/source/personal/upb/upbn/acquire3.py#L595) & [L674](file:///Users/gabrielemastrapasqua/source/personal/upb/upbn/acquire3.py#L674): `draw("donor")` and `draw_replay` share global `random`, so differing donor pool sizes desynchronise replay draws from step 1; and `S0` draws 8 replay rows/step instead of 4.
3. **Wrong / misleading (Section 3 — calling `acquire3` defaults a clean plain baseline):** Silently runs constant LR (`lr-min-ratio=1.0`), `flow-batch-multiplier=1` (4× noisier than `train.py`), step-1 EMA overwrite (`d=0.182`), 20× encoder-vs-backbone LR on shared parameters, and raw-weight dev eval.
4. **Overstated (Section 2 — G1 vs EU14 efficiency & `Mixed23` 1 h claim):** Compares weak 0.20–0.55-floor wav2vec2 PER against 0.03–0.10-floor Omni CTC 3B WER; cites `Mixed23` (+1 h `xh`/`sn`) with zero metrics for `xh`/`sn`.
5. **Overstated (Section 4 — statistical rules):** 60-utt overall PER hides novel-phone failures; ~27-utt/lang preservation panel is underpowered for a 0.05 threshold and permits generational ratcheting; aggregate +5/188 cap-hit rule hides single-language stopping collapse; 2-seed range rule (Rule 4) is statistically invalid (1 d.f.).
6. **Contradictory / omitted (Sections 4 & 8):** Section 8 Q1 highlights a plain supervised Kabyle arm as a primary question, yet Section 4 omits it from the pilot budget and says "plain-twin and Kabyle panels are not relevant here."
7. **Missing (Section 4):** Speaker similarity and cross-lingual voice cloning are deferred until *after* choosing the winning arm, risking selecting an arm that memorised MLS narrators and broke cloning.
8. **Missing (Sections 2 & 6):** No plan to address `W2-HYBRID`'s pre-existing broken Yoruba stopping (32% cap hits) before building a multi-generation release line on top of it, and no matched benchmark of the UPB feature encoder against the legacy IPA tokenizer (`EU14`/`Mixed23`) or `atomic_fixed`.
9. **Missing (Section 7):** No versioned IPA/G2P standardisation contract across `espeak-ng` and rule-based languages (critical for a shared articulatory feature encoder).
10. **Missing (Section 4 — eval cost check):** Budgeting 0.6 GPU-h for 3 full generation readouts across 4 arms (~3,700 generations if 120 French + 188 preservation × 3 × 4) is likely optimistic; verify wall-clock generation cost first, and use EMA dev loss at 250/500 with full generation at 1,000 + the best dev checkpoint.

---

### What was NOT verified in this review
- Source files inspected directly: [upbn/acquire3.py](file:///Users/gabrielemastrapasqua/source/personal/upb/upbn/acquire3.py), [upbn/train.py](file:///Users/gabrielemastrapasqua/source/personal/upb/upbn/train.py), [upbn/encoder.py](file:///Users/gabrielemastrapasqua/source/personal/upb/upbn/encoder.py).
- **Not inspected:** `upbn/objective3.py`, `upbn/schema_v3.py`, `upbn/phonetics_v2.py`, `STATE.md`, `AUDIT_LEDGER.md`, STIT source code, worker manifests, actual MLS French utterance-length histograms on the workers, or existing Kabyle run logs/metrics beyond the prompt summary. All claims about worker manifests and literature transferability are therefore labelled **(H)** where not directly observed in the supplied records or read files.
