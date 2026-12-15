Confirmed: `END OF INPUT` marker visible; **11 files** inlined (`IMPL_PINNED_EVAL_GENERATE.py`, `IMPL_POCKET_FLOWLM_EXCERPT.py`, `FX3_TRAIN_CONFIG.json`, `CFG_DECOMP_SUMMARY.json`, `CFG_DECOMP_PER_ITEM.txt`, `CFG1_VS_CFG2_DECOMP_20261215.md`, `R0_PARENT_RETENTION_20261215.md`, `NEON_R49_RECONCILIATION_20261215.md`, `NEON_R49_REVIEW_20261215.md`, `R0_R5_READOUT_20261215.md`, `CAUSAL_EMA_RESULTS_20261215.md`).

*Tag legend:* `[MEASURED FACT]` = directly observed in or arithmetically derived from the 11 inlined files; `[HYPOTHESIS]` = mechanistic/scientific inference not yet empirically verified; `[RECOMMENDATION]` = concrete experiment, design, or correction.

---

## 0. Conceptual Errors & Factual Discrepancies in the Current Framing

Before answering Q1–Q6, five errors in the current framing should be corrected:

1. **Bookkeeping contradiction on the single `cfg=2` cap (`[MEASURED FACT]`):** `CFG1_VS_CFG2_DECOMP_20261215.md` states *"1 cfg2 cap is inside the cfg1-completed set by the completed-both filter."* This is contradicted by both `CFG_DECOMP_SUMMARY.json` (`completed_both.n = 46`, `cfg1_completed.n = 46`, identical stats) and `CFG_DECOMP_PER_ITEM.txt` (`fr__7239_2432_000061` has `cap=1` in **both** `cfg1` and `cfg2`, `19.2 s`, `eos_last = -7.044 / -5.475`). The single `cfg=2` cap is inside `cfg1_capped`, which is also why `eos_last_mean != eos_max_mean` (`0.856` vs `0.906`) appears only in `cfg1_capped.cfg2` (giving `fr__7239_2432_000061` a `cfg2` peak of `~ -2.78` before falling to `-5.48`).
2. **Metric-aliasing fallacy ("`cfg=1` PER `0.168` is relatively good / moves toward the real-speech floor `0.178`") (`[MEASURED FACT]` + `[HYPOTHESIS]`):** Moving corpus PER from `0.1045` to `0.1679` is a **+60.8% increase in total phone edits** (`986 -> 1585`), driven by a **2.58x explosion in deletions** (`189 -> 488`) and a **+42.7% rise in substitutions** (`620 -> 885`). Real speech has a `0.178` recognizer PER due to coarticulation, speaker variation, and G2P-vs-spontaneous pronunciation differences—not because humans delete 20–50 phones per utterance (`fr__2316_1745_000053`: `28 del` even while completing; `fr__7239_2432_000061`: `50 del`; `fr__14_394_000017`: `24 del`). Treating `0.168` as "near-natural" masks severe intelligibility degradation.
3. **False inference from `tail_ins ~ 0` and `hyp/ref = 0.968` (`[HYPOTHESIS]`):** Concluding that *"non-stopping does not inflate PER"* ignores **truncation deletions**. If `cfg=1` slows speech, inserts long pauses, or stalls mid-utterance, hitting the 240-frame cap cuts off the end of the text, which yields `tail_ins = 0`, `hyp/ref < 1`, and **high deletions**—matching the measured `3.33x` deletion surge on `cfg1_capped` (`290 vs 87`, `5.37 vs 1.61 del/item`) vs `1.94x` on `completed_both` (`198 vs 102`, `4.30 vs 2.22 del/item`). Furthermore, `tail_ins` is blind to internal loops anchored by a final matching phone (e.g., `fr__10827_11650_000012` has `24 ins` under `cfg1_capped`, yet total `tail_ins` across all 54 capped items is only `3`).
4. **Right-censoring blind spot in `eos_last` (`[MEASURED FACT]`):** In `IMPL_PINNED_EVAL_GENERATE.py`, whenever `eos_countdown <= 1`, the loop breaks on the **exact first frame** where `eos_val > -1.0`. Every completed item in `CFG_DECOMP_PER_ITEM.txt` has `eos_last > -1.0` (min `-0.985`) and `eos_last_mean == eos_max_mean` identically on `completed_both` (`0.583` and `0.970`), proving `eos_countdown in {0, 1}`. Thus `eos_last` on completed items is **right-censored** at the crossing frame: an item ending at `-0.85` could be a steep ramp caught on the rising edge or a hairline crossing.
5. **Hidden voice-coupling and norm-inflation in `generate()` (`[MEASURED FACT]`):**
   - `row_uncond = [bos_before_voice]` drops **both** `v_emb` and `t_emb`, so CFG simultaneously extrapolates voice prompt conditioning and text conditioning.
   - `FX3_TRAIN_CONFIG.json` (`trainable_by_group`) shows `out_norm = 2048` (`dim = 1024`), `out_eos = 1025`, and **no `z_proj`** (`z_proj is None`). In `generate()`, `out_norm` (LayerNorm) is applied **before** CFG, so `z_guided = z_uncond + cfg * (z_cond - z_uncond)` leaves the LayerNorm sphere with strictly inflated L2 norm at `cfg=2.0`, feeding an out-of-distribution norm into `flow_net` and linearly scaling the `w^T z` term of `out_eos` against its fixed bias `b`.

---

## 1. Causal Mechanism: Direct vs Indirect Guidance Paths (and Alternative Mechanisms)

### Exact algebraic structure in `generate()` (`[MEASURED FACT]`)
Because `out_eos = nn.Linear(1024, 1)` (`w^T z + b`) is affine, at any fixed KV-cache history $x_{<t}$:
$$\text{eos}_{\text{guided}}(t) = \text{eos}_{\text{uncond}}(t) + \gamma\,\bigl(\text{eos}_{\text{cond}}(t) - \text{eos}_{\text{uncond}}(t)\bigr), \qquad \gamma = \text{cfg}.$$
Thus $\text{eos}_{\text{cfg}=2}(t) = \text{eos}_{\text{cond}}(t) + \Delta\text{eos}(t)$ where $\Delta\text{eos}(t) = \text{eos}_{\text{cond}}(t) - \text{eos}_{\text{uncond}}(t)$, while $\text{eos}_{\text{cfg}=1}(t) = \text{eos}_{\text{cond}}(t)$.

### Why the existing traces already point to **BOTH** direct and indirect mechanisms (`[MEASURED FACT]` + `[HYPOTHESIS]`)

1. **Evidence for the Direct Contrastive EOS Path (`[HYPOTHESIS]` grounded in `[MEASURED FACT]`):**
   - Under `text_dropout = 0.2` and `voice_dropout = 0.2` (`FX3_TRAIN_CONFIG.json`), `row_uncond` sees no text and can only predict the text-blind frame hazard rate of stopping (~1 EOS frame per ~125–180 frames, log-odds $\approx -5$ to $-7$).
   - Look at `eos_mean_last10_mean` on `completed_both` (`CFG_DECOMP_SUMMARY.json`): removing the single crossing frame `eos_last`, the 9 frames immediately *before* stopping average **`-7.113` at `cfg=2`** vs **`-5.298` at `cfg=1`** (`[MEASURED FACT]`).
   - That **sign flip** is the fingerprint of contrastive guidance:
     - **Mid-utterance** (remaining text known): $\text{eos}_{\text{cond}} < \text{eos}_{\text{uncond}} \implies \Delta\text{eos} < 0$, so `cfg=2` pushes `eos_guided` **more negative** (`-7.11` vs `-5.30`), suppressing false stops.
     - **At utterance end** (text finished): $\text{eos}_{\text{cond}} > \text{eos}_{\text{uncond}} \implies \Delta\text{eos} > 0$, so `cfg=2` pushes `eos_guided` **more positive** (e.g., if `eos_cond = -3.48` and `eos_uncond = -6.5`, then `cfg=1` stays at `-3.48 < -1.0` and misses, whereas `cfg=2` jumps to `-0.46 > -1.0` and stops!).
   - Furthermore, `eos_weight = 0.1` (`FX3_TRAIN_CONFIG.json`) with heavy class imbalance makes `out_eos(z_cond)` plausibly under-calibrated on its own, with `cfg=2` masking that weak calibration.

2. **Evidence that the Direct Path ALONE is Insufficient (Indirect Trajectory Path is ALSO Active) (`[MEASURED FACT]` + `[HYPOTHESIS]`):**
   - **Massive duration inflation on *completed* items:** On `completed_both` (`n=46`, zero caps), `cfg=1` duration is **13.49 s vs 9.25 s (+45.9%, `+4.24 s`)** (`[MEASURED FACT]`). Extreme example: `fr__13634_14327_000183` has `0/0/0` edits at `cfg=1` and stops cleanly (`eos_last = -0.095`), yet runs **13.44 s vs 4.32 s (3.11x)**!
   - **Substantial phonetic degradation on *completed* items:** `edits/ref` rises `0.1128 -> 0.1693` (deletions `102 -> 198`, substitutions `282 -> 424`), including 23–28 deletions on non-capped utterances (`fr__2316_1745_000023`, `000053`) (`[MEASURED FACT]`). Direct `out_eos` scaling cannot change a single frame before stopping; this must come from unguided `z_cond` conditioning `flow_net` and feeding drifted `x_lat` autoregressively back into the transformer.
   - **Logit gaps too wide for pure `2x` linear amplification:** Several items that end at `+6.9` to `+7.2` under `cfg=2` (`fr__14_394_000017`, `000057`, `fr__2316_1745_000068`) end at `-4.2` to `-11.0` under `cfg=1` (`[MEASURED FACT]`). On `fr__14_394_000017` (`24 del`, `eos_last = -11.04`), the `cfg=1` trajectory likely never reached the clean end-of-text hidden state at all.

3. **Three Alternative / Coupled Mechanisms to Test (`[HYPOTHESIS]`):**
   - **M-A (Narrow-Window EOS Spike + Absorbing Post-End Attractor — "Miss Once, Cap Forever"):** On `cfg1_capped`, `eos_max_mean = -3.481` while `eos_last_mean = -6.144` (`[MEASURED FACT]`) — EOS **peaked** +2.66 logits higher earlier in the rollout and then **decayed back down**! Because teacher-forced training has *zero* post-EOS frames, once a trajectory misses the 1–3 frame end-of-text peak (either from lacking CFG boost or stochastic noise), subsequent frames push the KV cache into an off-manifold silence/drift attractor where `out_eos` reverts to `-6.1` and never recovers.
   - **M-B (Duration-Stretch Truncation):** Notice `cfg1_capped` items are already **+0.96 s longer at `cfg=2`** (`10.21 s` vs `9.25 s` for `completed_both`) (`[MEASURED FACT]`). If unguided `flow_net` expands duration by ~1.5–1.9x (slower rate + longer pauses/lead silence), items above ~10–12 s at `cfg=2` hit the 19.2 s wall *before* text completion, producing truncation deletions and deep mid-utterance `eos_last ~ -10.5`.
   - **M-C (Speaker/Prompt Conditioning Dilution):** Capping under `cfg=1` is heavily speaker-clustered (`[MEASURED FACT]` from `CFG_DECOMP_PER_ITEM.txt`): `8582_4991` caps `6/6`, `8778_2928` `7/8`, `12541_10527` `7/8`, `14_394` `6/8`, `13634_14327` `6/8`, vs `12981_10625` `0/3`, `10082_9061` `2/8`, `2316_1745` `2/8`, `13177_14238` `2/8`. Because `row_uncond` omits `v_emb`, `cfg=1` also weakens voice-prompt conditioning, potentially making prompt silence, speaking-rate mismatch, or OOD speakers trigger trajectory drift or slow articulation.

### What Trace Evidence Separates Direct vs Indirect Paths
- **Pure Direct dominates** if: (i) on the **same `cfg=2` trajectory** (counterfactual `(cfg_flow=2, cfg_eos=1)`), `eos_cond` fails to cross `-1.0` at the frame where `eos_guided` stopped, causing caps to jump sharply; AND (ii) on `cfg=1` trajectories, `argmax_t eos_cond(t)` aligns closely with the acoustic speech end while `delta_eos(t*)` is large and positive.
- **Pure Indirect dominates** if: (i) `(cfg_flow=2, cfg_eos=1)` still stops on almost all items (`eos_cond > -1.0` on clean `cfg=2` latents); AND (ii) `(cfg_flow=1, cfg_eos=2)` still caps at high rates because `z_cond` on drifted `x_lat` never produces a strong `delta_eos` peak before frame 240.
- **Both operate (my prior `[HYPOTHESIS]`)** if: `(cfg_flow=2, cfg_eos=1)` caps mainly on **low-deletion, clean-ending items** (post-end miss, M-A), while `(cfg_flow=1, cfg_eos=2)` rescues those clean-ending items yet still fails or truncates on **high-deletion / long-duration items** (M-B) and keeps degraded PER.

---

## 2. PER Decomposition & What the Extra ~9 Seconds Actually Are

### Assessment of the team's reading
**Partially confirmed, partially wrong (`[HYPOTHESIS]`):**
- **Confirmed:** Capped `cfg=1` items are *not* dominated by intelligible post-end babble (`tail_ins = 3` total across 54 items; `cfg=1` PER is essentially identical on `completed_both` `0.1693` and `cfg1_capped` `0.1668`).
- **Incorrect / incomplete:** That does **not** prove non-stopping leaves PER unaffected, nor that the extra ~9 s is uniform trailing silence. Looking at `CFG_DECOMP_PER_ITEM.txt`, `cfg1_capped` is **bimodal**, mixing at least two—likely four—distinct acoustic contents in the extra time:
  1. **Post-completion silence / low-energy room tone** (e.g., `fr__13634_14327_000098`: `0/0/1`, `2.08 s -> 19.2 s`, ~17 s of non-phone audio; `fr__13634_14327_000183`: `0/0/0`, `4.32 s -> 13.44 s`, +9.1 s even while completing).
  2. **Leading silence or inflated internal pauses** (explains +4.24 s even on `completed_both` without inflating insertions!).
  3. **Slowed speaking rate / elongated vowels + truncation before text end:** CTC collapses a 3-second sustained vowel into **one single phone** and maps cut-off final words to **tail deletions** (explaining `fr__7239_2432_000061` `50 del`, `fr__14_394_000017` `24 del`, `fr__5021_3078_000012` `20 del`, `eos_last ~ -10.5 to -11.0`, and `del` jumping `3.33x` on capped vs `1.94x` on completed).
  4. **Low-SNR vocal drift / hum / OOD noise or masked internal loops:** CTC maps unintelligible vocal energy to `<blank>` (zero insertions), while internal repetitions before a final matching phone appear as non-tail `ins` (e.g., `fr__10827_11650_000012`: `24/3/6`, `cap=1`).

### Zero-GPU-h Verification Protocol on Existing WAVs, Recognition Outputs & Traces (`[RECOMMENDATION]`)
Run on `dgx` via `$STAGE/cpu.sh` on the existing 100 `cfg=1` and 100 `cfg=2` WAVs + recognition JSONs + EOS traces (**0 GPU-h**):
1. **Reuse pinned STIT (`8b9631f`) `stit.speech_bounds` + `stit.acoustic` + `stit.eos_margin` on `cfg=1` (matched to the already-run `cfg=2` table):** report `lead_silence_s`, `effective_speech_s`, `internal_pause_s`, `trail_silence_s`, `phones/active_s`, `RMS_dBFS` (split into `[0, speech_end]` vs `[speech_end, wav_end]`), and `clip_frac`, stratified by `completed_both` vs `cfg1_capped`.
2. **CTC frame-level alignment timestamps (existing wav2vec2 logits/posteriors on CPU, or forced alignment):**
   - Measure `t_first_phone`, `t_last_phone`, and `wav_dur - t_last_phone` (true post-phone audio duration) vs `t_eos_peak = argmax_t eos_trace[t] * 0.08 s`.
   - Split Levenshtein edits into **`lead_del`**, **`internal_del`**, **`tail_del`** (deletions *after* the last matched reference token!), **`internal_ins`**, and **`tail_ins`**. Check whether `tail_del` accounts for the excess deletions on `cfg1_capped` (`eos_last < -9`).
   - Measure **post-phone energy & spectral-flatness / F0 voicing** over `[t_last_phone + 0.2 s, wav_end]`: distinguishes true silence (`RMS < -45 dBFS`) from non-phone hum/noise/sustained-vowel/babble (`RMS > -35 dBFS` with low/high periodicity).
3. **Self-similarity / repetition check (CPU):** compute mel-spectrogram or latent-frame cosine self-similarity matrix on the extra duration to detect periodic audio loops invisible to phone-level `tail_repeat`.
4. **Covariate regression (CPU):** correlate `cfg=1` capping and `dur_cfg1 / dur_cfg2` with `speaker_id`, `prompt_duration_s`, `prompt_trail_silence_s`, `ref_phone_len`, and `dur_cfg2` to test M-B (length truncation) and M-C (speaker/prompt effect).

---

## 3. EOS Tomography: Smallest Discriminating Measurement Set

### Target subset (existing FX3-500 EMA checkpoint, seed 11)
Do **not** run full-panel tomography first. Select **28 items** from the frozen 100-item French panel stratified by Stage-0 CPU results (`[RECOMMENDATION]`):
- **8 clean post-end caps** (`cfg1` capped, `del <= 2`, `tail_del == 0`; e.g., `13634_14327_000098`, `12541_10527_000015`, `13634_14327_000157`, `5021_3078_000021`, `8778_2928_000284`, `8582_4991_000001`, `10082_9061_000198`, `8582_4991_000012`).
- **8 high-deletion / deep-negative caps** (`cfg1` capped, `del >= 10` or `eos_last < -9`; e.g., `7239_2432_000061` [also cfg2 cap!], `14_394_000017`, `10827_11650_000019`, `5021_3078_000012`, `12541_10527_000046`, `8582_4991_000009`, `4699_3731_000005`, `13177_14238_000030`).
- **6 stretched-but-completed items** (`completed_both` with `dur_cfg1 - dur_cfg2 >= 5.5 s`; e.g., `13634_14327_000183`, `10082_9061_000176`, `4699_3731_000011`, `7239_2432_000012`, `13634_14327_000170`, `13177_14238_000057`).
- **5 well-behaved completed controls** (`completed_both`, `dur_cfg1 - dur_cfg2 <= 2.5 s`, low PER; e.g., `5021_3078_000005`, `78_1028_000010`, `8778_2928_000256`, `7239_2432_000177`, `10827_11650_000002`) + **1 high-insertion cap** (`10827_11650_000012`, `24 ins`).

### Exact per-frame signals to log (tiny `.npz`, ~200 KB/item)
At every frame $t = 0 \dots T-1$ (forcing `R=2` in diagnostic mode even at `cfg=1.0`, plus a 2-item parity check confirming `R=2, cfg=1.0` matches `R=1, cfg=1.0` within bf16 tolerance):
1. `eos_cond = out_eos(z_cond)`, `eos_uncond = out_eos(z_uncond)`, `eos_guided = out_eos(z_guided)`, and `delta_eos = eos_cond - eos_uncond`.
2. Geometry: `||z_cond||_2`, `||z_uncond||_2`, `||z_guided||_2`, `||z_cond - z_uncond||_2`, `cos(z_cond, z_uncond)`.
3. Acoustic trajectory: `||x_lat[t]||_2`, step velocity `||x_lat[t] - x_lat[t-1]||_2` (identifies frozen/silence attractors vs active speech), and `||latent_cond_only - latent_guided||_2` (optional on teacher-forced pass).
4. **Right-censoring removal:** on every stopping pass, continue **+8 shadow frames** past the first `eos > -1.0` crossing (without altering the saved primary WAV/stopping frame) to observe whether `eos` forms a narrow spike that collapses (M-A) or a sustained plateau.
5. **Conditional text-attention cursor** (optional if cheap without GQA bugs flagged in `NEON_R49_REVIEW_20261215.md`): per-layer (not head-averaged blindly—keep per-head or top-monotonic-head) center-of-mass over `t_emb` indices to locate exact attention stall vs completion.

### Five matched passes per item (28 × 5 = 140 short rollouts ≈ 0.15–0.20 GPU-h)
1. **Pass TF (Teacher-Forced real Mimi latents):** feed real-speech `Mimi.encode(real_wav)` latents + real prompt. Measures true `eos_cond`, `eos_uncond`, `delta_eos` at the true phonetic end **with zero autoregressive drift**.
2. **Pass C22 (`cfg_flow=2.0, cfg_eos=2.0`, +8 shadow frames):** standard `cfg=2` baseline.
3. **Pass C11 (`cfg_flow=1.0, cfg_eos=1.0`, logged `R=2`):** standard `cfg=1` baseline.
4. **Pass C21 (`cfg_flow=2.0, cfg_eos=1.0`, +8 shadow frames):** **pure direct EOS removal** on the clean `cfg=2` trajectory.
5. **Pass C12 (`cfg_flow=1.0, cfg_eos=2.0`, +8 shadow frames):** **pure direct EOS restoration** on the unguided `cfg=1` trajectory.

### Diagnostic Decision Matrix (`[RECOMMENDATION]`)

| Observed Pattern | Mechanism Confirmed | Mechanism Refuted |
|---|---|---|
| **TF:** `eos_cond` stays `< -1.0` at real speech end while `eos_guided > -1.0` (`delta_eos > +2.5`), **AND C21** caps heavily right at C22's stop frame | **Direct contrastive EOS dependency** (and weak conditional `out_eos` calibration) | Pure trajectory-drift-only explanation |
| **TF & C21:** `eos_cond` cleanly crosses `-1.0` on real & `cfg=2` latents (`C21` cap rate `<= 10%`), while **C11** `eos_cond` peaks `<= -3` | **Indirect autoregressive trajectory drift** suppresses `eos_cond` | Pure direct `out_eos` scaling explanation |
| **C21** caps on clean-ending items AND shadow frames show `eos_cond` peaks then drops back to `-6`; **C12** fixes clean-ending caps but still caps / high-`del` on stretched items | **Hybrid (Direct M-A + Indirect M-B)** | Single-cause models |
| **C11** `||x_lat[t] - x_lat[t-1]||` collapses to near-zero while `eos_cond` falls from `-3.5` to `-6.1` after `t_last_phone` | **Absorbing post-end silence attractor (M-A)** | Continuous babble / runaway drift |
| **C11 vs C22** `x_lat` diverges within the first 20 frames (long before speech end) with slower attention cursor & high `tail_del` | **Early flow-conditioning dilution & speaking-rate stretch (M-B)** | End-only EOS failure |

---

## 4. Inference-Only Margin & Alternatives

**Critical compute fact from `IMPL_PINNED_EVAL_GENERATE.py` (`[MEASURED FACT]`):**
```python
use_cfg = cfg != 1.0
rows = [row_cond, flow_lm.bos_before_voice[0]] if use_cfg else [row_cond]
```
Because `z_uncond` is produced by running the second row through all 24 transformer layers (`311.9M` params), **ANY setting where `cfg_flow != 1.0` OR `cfg_eos != 1.0` requires `R = 2` and saves ZERO per-step transformer compute** relative to `cfg = 2.0`. Only `cfg_flow == 1.0 AND cfg_eos == 1.0` enters the `R = 1` branch.

| Intervention | Implementation Locus (`generate()`) | Expected Effect (Caps / PER / Dur) `[HYPOTHESIS]` | Failure Risks | Per-Step Compute vs `cfg=2.0` `[MEASURED FACT]` |
|---|---|---|---|---|
| **1. Decoupled CFG** (`cfg_flow`, `cfg_eos`) | Compute `z_flow = z_u + cfg_flow*(z_c - z_u)` for `flow_net`; compute `eos_val = eos_u + cfg_eos*(eos_c - eos_u)` (via `out_eos(z_all)`). | `cfg_flow=1.4–1.6, cfg_eos=2.0`: keeps low caps (~1–3%) while moderating `cfg=2` over-sharpening/fast rate. `cfg_flow=1.0, cfg_eos=2.0`: reduces clean post-end caps, **unlikely** to fix PER (`~0.16`) or stretched-item caps. | **Premature truncation** at internal pauses if `cfg_eos >> cfg_flow` amplifies local pause `delta_eos` on slow/pausing `cfg_flow` rollouts. | **Identical (`R = 2`)** whenever `cfg_flow != 1` or `cfg_eos != 1`. |
| **2. Intermediate Coupled CFG** (`1.25, 1.5, 1.75`) | Existing `--cfg` flag; zero code changes. | Smooth Pareto curve: likely sweet spot around `1.4–1.6` (near-zero caps, PER near `0.11–0.12`, closer-to-human speaking rate, lower RMS than `2.0`). | Below ~`1.3`, sharp nonlinear cliff into M-A caps once peak `eos_guided` dips under `-1.0`. | **Identical (`R = 2`)** per step; **more** total compute if duration increases. |
| **3a. Continuous Dynamic `cfg(t)`** | Make `cfg` a function of step `t` inside the loop. | Marginal unless tied to an alignment/text-end signal; hard to tune across 2 s–18 s utterances. | Premature stop if `cfg_eos` ramps early on short utterances (e.g., `000098`). | **Identical (`R = 2`)** throughout. |
| **3b. Triggered Late-Prefill CFG** (`R=1` body, batch-prefill `row_uncond` on trigger) | Run `R=1` until `eos_cond > -4.5` or low-energy trigger, then 1 parallel forward of `row_uncond` on `x_lat[0..t]`, then `R=2`. | Saves FLOPs during body **only if** body doesn't stretch; does **not** fix `cfg=1` PER (`0.169`) or `+46%` duration stretch! | Misses trigger if `eos_cond` stays `< -5` during mid-utterance stalls; adds complex state-sync bug surface. | Lower FLOPs/frame during body, **likely worse end-to-end latency** if `cfg_flow=1` lengthens utterances by +46%. |
| **3c. Layer-Selective CFG** (`R=1` early layers, `R=2` late layers) | **Architecturally invalid for compute savings:** `row_uncond` has no `v_emb/t_emb` in its KV cache from layer 0. Reusing `row_cond` layers `0..L-1` leaks text/voice into `z_uncond`, collapsing `z_cond - z_uncond -> 0`. | N/A (would degrade guidance without saving KV cache cleanly). | Silent conditioning leakage; out-of-distribution `z` for `flow_net`/`out_eos`. | Cannot cleanly reduce `R=2` to `R=1`. |
| **4A (Original): Text-Only Unconditional Row** (`row_uncond = [bos_before_voice, v_emb]`) | 1-line change to `rows` in `generate()` (**prerequisite:** verify in `upbn/objective3.py` that `text_dropout` and `voice_dropout` are independent so `(voice, no-text)` is in-distribution!). | Guides **text & text-EOS only** (`cfg_voice=1.0`), eliminating voice-prompt extrapolation. Could cut speaker-clustered caps and RMS inflation while preserving `cfg=2` PER & stopping! | If training always dropped voice & text jointly, `(voice, no-text)` is OOD and could destabilize `z_uncond`. | **Identical (`R = 2`)** (slightly longer uncond prefix by `len(v_emb)`, negligible in decode). |
| **4B (Original): Norm-Rescaled `z_flow` (CFG-Rescale)** | After `z_guided`, rescale `z_flow` norm toward `||z_cond||` (e.g., `z_flow = (1-phi)*z_g + phi*z_g*(||z_c||/||z_g||)`), keeping `z_eos = z_guided`. | Directly tests & removes the `out_norm`-before-CFG norm inflation entering `flow_net`—candidate fix for over-sharpening, fast rate, and 4k RMS drift without touching EOS! | Over-rescaling (`phi=1.0`) may slightly soften phonetic crispness if `flow_net` relies on larger `||z||`. | **Identical (`R = 2`)** (negligible vector-norm overhead). |
| **4C (Original): `R=1` Adaptive Baseline-Delta + Energy-Gated EOS Rule** | Offline ROC on `eos_cond` traces first (**0 GPU-h**); in `generate()`, stop when `eos_cond - running_median > delta` AND latent-velocity/energy indicates speech end. | **Only** inference-only method that keeps **`R = 1`**! Could cut clean post-end caps at `cfg=1`. | **High premature-truncation risk** at internal pauses; **cannot** fix `cfg=1` PER (`0.169`) or duration stretch (`+46%`). Only attractive if `R=1` acoustics are later improved (e.g., CFG distillation). | **True `R = 1`** (half FLOPs/frame, though see Q6 on latency vs frame count!). |
| **4D (Original): Low-Temperature `R=1`** (`cfg=1.0, temp in {0.0, 0.1}`) | Existing `--temp` flag; zero code changes. | Tests whether `cfg=1` deletions/drift come from `temp=0.3` flow noise variance rather than mean conditioning bias. | Low `temp` can increase dullness/slurring or silence-attractor lock-in; unlikely to fix direct EOS deficit alone. | **True `R = 1`**. |

---

## 5. Wider Implications & Relationship to FX3-4k Degradation

### Implications across capabilities (`[HYPOTHESIS]`)
- **Internal pauses & prosody (`CAUSAL_EMA_RESULTS_20261215.md`):** Internal boundary pauses are acoustic "mini-ends" where vocal energy drops and `eos_cond` may briefly rise. Under `cfg=2`, remaining text keeps `eos_cond < eos_uncond` (negative `delta_eos`), actively *protecting* internal pauses from triggering EOS! Any naive attempt to fix `cfg=1` caps by lowering `eos_threshold` (or setting `cfg_eos` too high while `cfg_flow` is weak) directly threatens **premature truncation at internal boundaries**, and will confound prosodic pause experiments.
- **Duration, speaking rate, and naturalness:** At `cfg=2`, FX3-500 speaks **32% faster** than real French (`10.92 vs 8.27 phones/active s`, `8.67 vs 11.43 s` effective speech) (`[MEASURED FACT]`) with sub-floor recognizer PER (`0.104 vs 0.178`), indicating mode-sharpened, prosodically compressed speech. At `cfg=1`, duration stretches by +46% even on completed items, with massive deletions. Natural prosody likely requires separating *phonetic/alignment precision* from *acoustic over-sharpening* (e.g., intermediate `cfg_flow` or CFG-rescale 4B or text-only CFG 4A).
- **Stopping & seed fragility (`A0/A1` seeds 29/47):** Under M-A (narrow EOS spike + absorbing post-end attractor), **any** perturbation that nudges a single 1–3 frame peak below `-1.0` turns a normal utterance into a 240-frame cap. The `A0/A1` seed-29/47 caps (concentrated in `yo`/`xh`, 10/127 and 8/127 vs 0/127 at seed 11) are naturally explained by the same absorbing post-end cliff when `eos_guided` operates with thin margin on harder/lower-resource languages.
- **Multilingual generalization:** `row_uncond` shares one text-blind duration/hazard prior across all languages. Languages with shorter utterances, distinct pause structure, or weaker conditional text representations (`xh`, `yo`, or newly admitted donors) will have smaller `delta_eos`, making them disproportionately sensitive to CFG level, seed noise, and prompt acoustics.

### Link to FX3-4k Degradation: Independent, Same Cause, or **Opposite Poles of the Same CFG Axis**?
First, compare the **measured signatures** (`[MEASURED FACT]` from `CFG_DECOMP_SUMMARY.json`, `R0_R5_READOUT_20261215.md`, `R0_PARENT_RETENTION_20261215.md`):

| Signature | FX3-500 `cfg=2 -> cfg=1` | FX3 / FX3b `2k -> 4k` (at `cfg=2`) |
|---|---|---|
| Dominant edit shift | **Deletions +158%** (`189 -> 488`), Sub +43%, Ins +20% | **Insertions +47% to +62%** (`262 -> 386`; `260 -> 422`), Del +33–39%, Sub +17–26% |
| Cap rate | **1% -> 54%** (collapse) | Flat/mild (`1 -> 1`; `2 -> 4`) |
| Duration | **+6.80 s** (`9.77 -> 16.57 s`) | Minimal (`+0.18 to +0.40 s` effective speech) |
| RMS dBFS | *Not yet measured (Stage 0)* | **+3.7 dB rise** (`-27.1 -> -23.4 dBFS`, both seeds) |
| Shared fragile text | `fr__13634_14327_000098` (`2.08 s -> 19.2 s` cap) | `fr__13634_14327_000098` (worst regression in both seeds) |

**Diagnosis (`[HYPOTHESIS]`):** They are **NOT** the same direction of failure (one is deletion/cap-dominated; the other is insertion/RMS-dominated). However, they **may share a common CFG/exposure mechanism as opposite poles**:
- From `FX3_TRAIN_CONFIG.json` (`[MEASURED FACT]`): `donor_rows = 722`, `donor_seconds = 10516.6 s` (**mean training utterance = 14.57 s**), `donor_rows_per_step = 4`, `lr_backbone = 1e-5`, `lr_min_ratio = 1.0` (constant LR), `weight_decay = 0.0`. Thus 500 / 2k / 4k steps equal **2.8 / 11.1 / 22.2 epochs** over the same 722 long French rows!
- **Shared-axis hypothesis (Over-guidance + Unconditional Prior Shift):**
  1. Over 22 epochs at constant LR with zero weight decay, conditional overfitting increases `||z_cond - z_uncond||`. Under fixed `cfg=2.0` (with `out_norm` applied *before* CFG), `z_guided` gets pushed further off the LayerNorm sphere, causing **over-extrapolation**: rising RMS (`+3.7 dB`) and harsh/spurious acoustic transients decoded as **insertions** (+47–62%).
  2. Simultaneously, `text_dropout=0.2` trains `row_uncond` for 22 epochs on 14.57 s French rows, shifting the unconditional duration prior—which hits the shortest panel utterance (`fr__13634_14327_000098`, `2.08 s`) hardest in both regimes!
- **Independent-mechanism alternative:** 4k degradation is pure conditional overfitting / backbone weight drift (e.g., constant LR overshooting `flow_net` / decoder scale) unrelated to CFG extrapolation.
- **How to falsify a link (1 cheap test, ~0.08 GPU-h):**
  - **Falsifier 1 (Norm/logit tomography across 500 -> 2k -> 4k):** If `||z_cond - z_uncond||` and `||z_guided||` do **not** increase monotonically from FX3-500 -> 2k -> 4k (or if `eos_uncond` does not shift downward on short utterances), the shared CFG-drift mechanism is weakened.
  - **Falsifier 2 (FX3-4k at `cfg = 1.4–1.5` vs `cfg = 2.0`, matched 100 items):** If lowering CFG on FX3-4k **fails** to reduce RMS drift and insertions—and instead degrades PER monotonically just like FX3-500—then the **over-guidance link is falsified**, and 4k degradation is intrinsic conditional/exposure drift. Conversely, if `FX3-4k @ cfg=1.5` recovers PER and drops RMS toward `FX3-500 @ cfg=2.0`, over-guidance is directly implicated!

---

## 6. Efficiency: Can Reduced/Selective CFG Actually Save End-to-End Compute?

### Why naive `cfg=1.0` is currently a NET EFFICIENCY LOSS (`[MEASURED FACT]` + `[HYPOTHESIS]`)
Total inference cost per utterance is $C_{\text{total}} = N_{\text{frames}} \times c_{\text{step}}(R, B)$.
1. **Per-step reality:** On a 312M-parameter transformer (`~624 MB` weights in bf16), single-utterance autoregressive decoding (`B=1`) is **deeply memory-bandwidth-bound** at both `R=1` (~1 FLOP/byte) and `R=2` (~2 FLOP/byte), far below datacenter GPU compute ridge points. Dropping `R=2 -> R=1` halves FLOPs and KV-cache memory, **not** single-stream wall-clock latency (typically only ~5–20% faster per step at `B=1`; approaches ~1.6–1.9x throughput speedup only at high batched concurrency `B >= 16–32` or on bandwidth-limited CPU/edge devices).
2. **Frame-count penalty:** On FX3-500, `cfg=1.0` generates **1.70x more frames** overall (`207.2 vs 122.1` frames/item) and **1.46x more frames** even on `completed_both` (`168.6 vs 115.6`) (`[MEASURED FACT]`).
3. **Net result:**
   - **Single-stream latency (`B=1`):** `cfg=1.0` is **~1.4–1.6x SLOWER** end-to-end than `cfg=2.0` while capping 54% and worsening PER by +61%.
   - **Total FLOPs:** `0.5x FLOPs/frame × 1.70x frames = 0.85x` (barely 15% FLOP savings at catastrophic quality loss).
   - **Any `cfg != 1.0` or decoupled CFG (`cfg_eos != 1.0`):** `R=2` stays active, so per-step cost is unchanged—and any duration lengthening makes it strictly more expensive than `cfg=2.0`.

**Conclusion:** Inference-only CFG reduction **cannot** meaningfully save end-to-end GPU compute unless (a) it truly reaches `R=1` (`cfg_flow == cfg_eos == 1.0`), (b) `N_frames` does not inflate, AND (c) quality matches `cfg=2.0`. In practice, true `R=1` compute savings almost certainly require **training-time CFG distillation** (a separate Track S/C proposal, not inference-only).

### Honest Efficiency Measurement Protocol (`[RECOMMENDATION]`)
Never report cost-per-generated-frame or RTF against generated duration alone (generating 19.2 s of silence looks artificially "fast per generated second"). Measure:
1. **Primary metric:** wall-clock seconds **per second of real reference speech** ($\text{RTF}_{\text{ref}} = T_{\text{wall}} / D_{\text{real\_ref}}$) and **total GPU-seconds per 100-item panel**, alongside exact `mean_frames` and `cap_rate`.
2. **Quality-matched constraint:** only compare efficiency across operating points meeting pre-registered quality/cap gates (e.g., `cap_rate <= 2%`, paired `delta_PER <= +0.01` vs `cfg=2.0`, `premature_truncation <= +0.5 pp`).
3. **Regime separation:** benchmark warmed-up CUDA-event timings (`torch.cuda.synchronize()`) separately for:
   - Single-stream latency (`B=1` utterance, `R=1` vs `R=2`), and
   - Batched serving throughput (`B in {1, 4, 8, 16}` utterances/batch), reporting peak VRAM and component split (`prefill`, `transformer_decode`, `flow_net`, `mimi_decode`).

---

## 7. Sequenced, Budgeted Investigation Battery (Inference-Only, Zero Training)

All GPU estimates assume existing FX3-500 / FX3-4k checkpoints on a single worker, `n=100` French panel (~100 rollouts ≈ `0.06–0.10 GPU-h` including scoring/overhead; conservative upper bounds given).

### Stage 0 — Zero-Cost Forensics on Existing Artifacts (**0 GPU-h**, CPU/STIT on `dgx`)
- **Work:**
  1. Run pinned STIT `stit.speech_bounds` + `stit.acoustic` + `stit.eos_margin` on existing `cfg=1` WAVs (matched to `cfg=2` forensics).
  2. Extract CTC phone timestamps (`t_first_phone`, `t_last_phone`), split edits into `lead_del / internal_del / tail_del / internal_ins / tail_ins`, measure post-phone RMS/spectral-flatness/self-similarity, and correlate `t_eos_peak` vs `t_last_phone`.
  3. Regress `cfg=1` capping & duration ratio against `speaker_id`, `prompt_dur`, `prompt_trail_silence`, `ref_len`, `dur_cfg2`.
  4. Offline ROC of `R=1` adaptive EOS triggers (`eos_cond - baseline`, `max_t eos_cond`) on existing `cfg=1` traces.
  5. Code check (read-only): inspect `upbn/objective3.py` for whether `text_dropout` and `voice_dropout` are independent and whether `out_eos` loss is active on text-dropped rows; check runtime `n_steps` and `eos_countdown` passed in `eval_upb_native.py`.
- **Gate to Stage 1:** Stratify the 28 tomography items using observed `tail_del` and `t_last_phone` (replaces guesswork). **Stop rule:** if Stage 0 already shows `cfg=1` fails predominantly via acoustic collapse/silence across the entire utterance (not end-of-utterance), drop `4C` (`R=1` heuristic EOS) from downstream scope.

### Stage 1 — EOS Tomography + 2×2 Decoupled Factorial on 28 Stratified Items (**0.15–0.25 GPU-h**)
- **Work:** On FX3-500 EMA (seed 11, 28 items × 5 passes: `TF`, `C22+shadow`, `C11(R=2 logged)`, `C21+shadow`, `C12+shadow`, plus 2-item `R=1` vs `R=2` parity check at `cfg=1.0`, plus 10-item `TF + C22` on FX3-2k and FX3-4k to log `||z_cond - z_uncond||` and `eos_uncond` drift).
- **Acceptance criteria:** `R=1` vs `R=2` parity passes (`max_abs_diff` within bf16 noise, identical cap/PER); exact affine identity `eos_guided == eos_uncond + cfg * delta_eos` holds to `1e-4`; every item has paired `TF` and `C22/C11/C21/C12` traces.
- **Stop rules:**
  - If `C21` caps `>= 40%` while `C12` rescues clean-ending caps -> direct contrastive EOS is confirmed load-bearing; prioritize decoupled/intermediate/text-only/rescaled CFG in Stage 2 and discard `R=1` threshold tweaks.
  - If `C21` caps `<= 10%` -> indirect drift dominates; prioritize `cfg_flow` / CFG-rescale / `temp` sweep in Stage 2.
  - If `FX3-4k` shows no increase in `||z_cond - z_uncond||` or `eos_uncond` shift vs `FX3-500`, still run the 1-arm `FX3-4k @ cfg=1.4` falsifier in Stage 2 only if Stage 1 suggests norm/guidance sensitivity.

### Stage 2 — Full-Panel (`n=100`) Targeted Inference Margin & 4k Falsifier (**0.30–0.45 GPU-h**, gated on Stage 1)
- **Work** (max 5 arms × 100 items, matched seed 11, existing scoring wrapper + STIT forensics):
  1. `FX3-500 @ cfg=1.35` and `cfg=1.60` (maps coupled Pareto frontier with zero loop changes).
  2. Best Stage-1 decoupled or rescaled arm (e.g., `cfg_flow=1.5, cfg_eos=2.0`, OR `z_flow` CFG-rescale `phi=0.5`, OR text-only `row_uncond` if `objective3.py` confirms independent dropout).
  3. `FX3-500 @ cfg=1.0, temp=0.05` (only if Stage 1 indicates flow noise drives deletions; tests `R=1` floor).
  4. `FX3-4k @ cfg=1.5` (direct falsifier of the 4k over-guidance hypothesis vs existing `FX3-4k @ cfg=2.0`).
- **Acceptance criteria (exploratory candidate only; non-promotion):**
  - Beats or matches `cfg=2.0` cap rate (`<= 2/100`),
  - Zero premature truncations above baseline (`tail_del` increase `<= 1` item),
  - Paired common-sample `delta_PER` within pre-registered margin (e.g., `95% CI upper bound <= +0.015` vs `cfg=2.0`) AND improved speaking-rate/RMS proximity to real French (`8.27 phones/active s`, `-26.2 dBFS`).
- **Stop rule:** If no arm improves duration/RMS/PER tradeoff over `cfg=2.0` without increasing caps above `2/100`, **stop**—do not spend further GPU-h tuning inference CFG; escalate to training-side calibration/distillation design.

### Stage 3 — Multi-Seed Robustness + Honest Efficiency Benchmark (**0.15–0.25 GPU-h**, ONLY if Stage 2 yields a passing candidate)
- **Work:** Evaluate the winning candidate vs `cfg=2.0` across seeds `{11, 29, 47}` (checks `A0/A1`-style seed fragility) + 1 cross-language panel (e.g., `yo`/`xh` or `en`/`cs` if checkpoint-compatible) + warmed-up CUDA-event `RTF_ref` & batched throughput (`B=1, 4, 8, 16`) benchmark.
- **Total maximum GPU budget across Stages 0–3:** **~0.60–0.95 GPU-h** (with ~0.20 GPU-h sufficient to resolve Q1–Q3 and gate everything downstream).

---

## What Remains Unverified in This Review
- `[MEASURED FACT]` The following files/parameters were not inlined and were not inspected: `upbn/objective3.py` (exact dropout coupling and EOS loss masking on dropped rows), `cfg_decomp.py`, `eval_upb_native.py` outside `generate()` (actual runtime `n_steps`, `eos_countdown`, latent caching), the raw per-frame `eos_trace` arrays and WAV files for `R0G0-FX3-500-CFG1` and `cfg=2`, and GPU hardware bandwidth/throughput timings.
- `[MEASURED FACT]` This is an independent read-only scientific investigation only—no code was edited, no jobs were run or queued, and no checkpoint, threshold, or release change is authorised.

## Verdict: **PROCEED TO STAGE 0 (CPU-ONLY, 0 GPU-h) FIRST; HOLD GPU SWEEPS UNTIL STAGE 0 + STAGE 1 TOMOGRAPHY COMPLETE**
Do **not** launch broad CFG sweeps or threshold adjustments before running Stage 0 on the existing `cfg=1` WAVs/alignments and Stage 1's 28-item 2×2 + teacher-forced tomography (~0.20 GPU-h). Those two steps cleanly separate direct contrastive EOS boosting, absorbing post-end silence, and indirect trajectory/duration drift—and immediately test whether `cfg=1` failure and `FX3-4k` degradation are independent or opposite poles of CFG norm/exposure calibration.
