# READY Handoff — Package 1: Contrastive Phonetic CFG Oracle & On-Policy Phonetic Distillation ("D1 for Phonetics")

**Status:** `READY` (CPU-verified against real Pocket TTS `FlowLMModel`, `TrainableTTS`, and `LSD` modules; zero repo modifications; no GPU jobs launched)  
**Exact package path:** `/Users/gabrielemastrapasqua/upb-independent-reviews/neon-experiments/exp1_contrastive_cfg_and_onpolicy`  
**Author:** Neon (Independent ML Research Engineer)  
**Date:** 2026-11-30

---

## 1. Scientific Hypotheses & Architectural Mechanism

### Part 1A — Contrastive / Negative Phonetic CFG Accessibility Oracle (Zero Training)
- **Hypothesis H1A:** Under the true guided serving regime (`cfg=2.0, temp=0.3, eos_threshold=-1.0, eos_countdown=1, voice_sec=5.0`) on natural carrier phrases, synchronized 3-branch Contrastive / Negative Phonetic CFG:
  $$z_{\text{out}}(t) = z_{\text{uncond}}(t) + w_{\text{cfg}}\,(z_{\text{pos}}(t) - z_{\text{uncond}}(t)) + \gamma\,g(t)\,(z_{\text{pos}}(t) - z_{\text{neg}}(t))$$
  selectively amplifies target phonetic realization (Spanish alveolar trill `/r/` vs tap `/ɾ/`, Czech `/r̝/` vs `/r/`, Italian geminates, stop voicing) relative to `gamma=0.0` (exact stock parity), reverses direction under `gamma < 0`, and beats an orthogonal norm-matched random-direction control (`control_mode="random_dir"`), while preserving non-target carrier acoustics and EOS stability (`eos_source="pos_cfg"`).
- **Why this mechanism is unique and self-localizing:** Because `pos` and `neg` share the identical voice prompt, carrier prefix, and autoregressive latent feedback `x_lat`, their backbone difference `z_pos(t) - z_neg(t)` is naturally near-zero on shared carrier frames and spikes at the minimal-pair phonetic locus—giving both a causal accessibility probe and a timestamp-free, model-internal localization curve `z_diff_norm(t)`.
- **Decoupled EOS control:** Evaluating `out_eos` on `z_cfg` (`eos_source="pos_cfg"`) separates acoustic contrast amplification from the EOS/duration drift that confounded earlier `flow_net` interventions.

### Part 1B — On-Policy Selected-Rollout SFT & Continuous Flow-DPO ("D1 for Phonetics", Zero Serving Overhead)
- **Hypothesis H1B:** Distilling independently filtered, contrast-realizing free-running rollouts (from Part 1A / Best-of-K guided sampling, `split == "train"` only) back into stock single-branch Pocket weights via mergeable rank-8 LoRA on upper-mid backbone layers (`layers 12..19`, ~655K params, merged into `nn.Linear.weight` at export) with:
  1. `selected_sft`: divergence-weighted LSD (`1 + alpha * loc_mask`) + non-target `z`-anchor MSE `(1 - loc_mask) * ||z - z_ref||^2` + E4 `+1` terminal EOS supervision + 50% real multilingual replay, and
  2. `flow_dpo`: paired `(chosen, rejected)` Continuous Flow-DPO with shared `(t, noise)` draws between policy and frozen reference + non-target `z`-anchor + E4 EOS + 50% replay,
  improves target phonetic realization on **held-out carriers and unseen speakers** under **standard stock `PhonemeBatchTTS` inference (`gamma=0`, zero extra runtime branches/FLOPs/KV bytes)** over BOTH matched controls (`replay_only` and `random_rollout_control`), without degrading outer-carrier preservation, intelligibility, or EOS cap rate.

---

## 2. Files & Dependencies

```
exp1_contrastive_cfg_and_onpolicy/
├── neon_upb/
│   ├── __init__.py
│   ├── pairs.py              # 15 natural-carrier minimal pairs (explicit train vs heldout split, P4 context cells, relabel controls)
│   ├── contrastive_cfg.py    # 3-branch [pos, neg, uncond] sampler with exact gamma=0 parity, random_dir control, EOS decoupling, latent capture
│   ├── acoustic_eval.py      # Pure NumPy/SciPy class-blind DSP cues (trill modulation, ř centroid, stop voicing), DTW outer-carrier preservation, unit bootstrap
│   ├── lora_merge.py         # Zero-init LoRALinear for Pocket StreamingTransformer + exact merge_and_unload_lora()
│   └── onpolicy_losses.py    # Strict E4 +1 EOS mask contract, divergence-weighted LSD + non-target z-anchor, shared-noise Continuous Flow-DPO
├── bin/
│   ├── run_contrastive_cfg_oracle.py       # Part 1A CLI (oracle + latent/trace dump + DSP summary)
│   ├── select_rollouts.py                  # Part 1B-prep CLI (filters capped/drifted/garbled rollouts, excludes heldout, builds selected + random control pairs)
│   ├── train_onpolicy_phonetic_distill.py  # Part 1B trainer (4 matched arms: replay_only, random_rollout_control, selected_sft, flow_dpo)
│   └── eval_onpolicy_free_running.py       # Held-out stock PhonemeBatchTTS evaluation (zero-overhead merged serving)
├── tests/
│   └── test_exp1_cpu.py      # 9-test CPU verification suite exercising real Pocket FlowLMModel / TrainableTTS / LSD
└── READY_HANDOFF.md
```

**Dependencies:** Python 3.10+, PyTorch 2.7+, NumPy, SciPy, `soundfile`, `safetensors`, Pocket TTS source (`--pocket-root`), and serving module `hybrid.tts.phonemes.batch` (`--phoneme-root`). No new external packages required.

---

## 3. Executable Commands (Inference, Selection, Training, Held-Out Evaluation)

Set paths matching the DGX worker environment (`$MODEL_DIR` = immutable Mixed23 `hf_v3`, `$POCKET_ROOT`, `$PHONEME_ROOT`, `$OUT_ROOT`):

### Step 1A — Contrastive Phonetic CFG Oracle (~0.35 GPU-h)
```bash
python3 /Users/gabrielemastrapasqua/upb-independent-reviews/neon-experiments/exp1_contrastive_cfg_and_onpolicy/bin/run_contrastive_cfg_oracle.py \
  --model-dir "$MODEL_DIR" \
  --pocket-root "$POCKET_ROOT" \
  --phoneme-root "$PHONEME_ROOT" \
  --voice es_spk1 "$VOICE_ES_1" \
  --voice es_spk2 "$VOICE_ES_2" \
  --voice it_spk1 "$VOICE_IT_1" \
  --contrasts es_rhotic,cs_r_caron,it_gemination,stop_voicing \
  --splits train,heldout \
  --gammas -0.75,0.0,0.5,1.0,1.5 \
  --random-dir-gamma 1.0 \
  --eos-source pos_cfg \
  --seed 11 --seed 29 --seed 47 --seed 73 \
  --out "$OUT_ROOT/exp1a_oracle"
```

### Step 1B-prep — Independent Rollout Selection (CPU, <1 min)
```bash
python3 /Users/gabrielemastrapasqua/upb-independent-reviews/neon-experiments/exp1_contrastive_cfg_and_onpolicy/bin/select_rollouts.py \
  --oracle-results "$OUT_ROOT/exp1a_oracle/results.json" \
  --contrasts es_rhotic,cs_r_caron,it_gemination \
  --min-outer-cos 0.88 \
  --min-cue-margin 0.05 \
  --out "$OUT_ROOT/exp1b_pairs"
```

### Step 1B — Train All 4 Matched Arms (run only if Step 1A shows selectable positive signal; ~0.4 GPU-h/arm)
```bash
for ARM in replay_only random_rollout_control selected_sft flow_dpo; do
  PAIRS_FLAG=""
  if [ "$ARM" = "random_rollout_control" ]; then
    PAIRS_FLAG="--pairs-jsonl $OUT_ROOT/exp1b_pairs/random_control_pairs.jsonl"
  elif [ "$ARM" = "selected_sft" ] || [ "$ARM" = "flow_dpo" ]; then
    PAIRS_FLAG="--pairs-jsonl $OUT_ROOT/exp1b_pairs/selected_pairs.jsonl"
  fi
  python3 /Users/gabrielemastrapasqua/upb-independent-reviews/neon-experiments/exp1_contrastive_cfg_and_onpolicy/bin/train_onpolicy_phonetic_distill.py \
    --arm "$ARM" \
    --model-dir "$MODEL_DIR" \
    --pocket-root "$POCKET_ROOT" \
    --replay-train-manifest "$REPLAY_TRAIN_JSONL" \
    --replay-dev-manifest "$REPLAY_DEV_JSONL" \
    $PAIRS_FLAG \
    --lora-layers 12,13,14,15,16,17,18,19 \
    --lora-rank 8 --lora-alpha 16.0 \
    --steps 400 --batch-size 4 --lr 1e-4 \
    --dpo-beta 2.0 --target-alpha 4.0 --w-anchor 1.0 --w-eos 0.1 \
    --out "$OUT_ROOT/exp1b_$ARM"
done
```

### Step 1C — Held-Out Free-Running Evaluation via Stock `PhonemeBatchTTS` (~0.35 GPU-h)
```bash
python3 /Users/gabrielemastrapasqua/upb-independent-reviews/neon-experiments/exp1_contrastive_cfg_and_onpolicy/bin/eval_onpolicy_free_running.py \
  --model-dir "$MODEL_DIR" \
  --pocket-root "$POCKET_ROOT" \
  --phoneme-root "$PHONEME_ROOT" \
  --arm-dir replay_only "$OUT_ROOT/exp1b_replay_only" \
  --arm-dir random_rollout_control "$OUT_ROOT/exp1b_random_rollout_control" \
  --arm-dir selected_sft "$OUT_ROOT/exp1b_selected_sft" \
  --arm-dir flow_dpo "$OUT_ROOT/exp1b_flow_dpo" \
  --voice heldout_spk1 "$VOICE_HO_1" \
  --voice heldout_spk2 "$VOICE_HO_2" \
  --seed 11 --seed 29 --seed 47 --seed 73 \
  --out "$OUT_ROOT/exp1c_heldout_eval"
```

---

## 4. Tests Already Passed (CPU-Only)

Command: `python3 -m py_compile neon_upb/*.py bin/*.py && pytest -v tests/test_exp1_cpu.py`  
Result: **9/9 PASSED in 3.63s** on Python 3.10.0 / PyTorch 2.7.1 using real Pocket `FlowLMModel`, `StreamingTransformer`, `SimpleMLPAdaLN`, `TrainableTTS`, and `LSD`:
1. `test_minimal_pair_cases_have_train_and_heldout`: Verified disjoint `train`/`heldout` natural-carrier splits (no isolated OOD tokens).
2. `test_contrastive_cfg_gamma0_exact_parity_with_trainable_generate`: Verified 3-branch `gamma=0.0` reproduces stock 2-branch `TrainableTTS.generate` to `max_abs < 1e-5`.
3. `test_contrastive_cfg_identical_pair_and_random_dir_control`: Verified identical pair gives `z_diff_norm < 1e-5` and `gamma` invariance; verified `random_dir` control has exact matched L2 norm and `< 1e-5` cosine to `z_pos - z_neg`.
4. `test_eos_source_decoupling`: Verified `eos_source="pos_cfg"` holds EOS logits invariant to `gamma` while `eos_source="contrastive"` exposes EOS sensitivity.
5. `test_e4_mask_contract_rejects_all_valid_and_supervises_eos`: Verified `check_e4_mask` rejects all-valid/non-contiguous masks and `e4_eos_loss` applies positive EOS gradient strictly at each row's first invalid frame and zero beyond it.
6. `test_lora_zero_parity_gradients_and_exact_merge`: Verified `max |dz| == 0.0` at step 0, exact LoRA-only gradient paths (zero frozen/reference leak), export/reload round-trip, and `merge_and_unload_lora()` exact equivalence (`max_abs < 1e-5`) leaving zero `LoRALinear` layers.
7. `test_flow_dpo_loss_and_four_arm_training_step`: Verified Flow-DPO exact step-0 invariants (`margin == 0`, `loss == log(2)`), finite gradients, and positive margin optimization over 8 synthetic steps.
8. `test_independent_dsp_acoustic_positive_controls`: Verified synthetic positive controls for trill vs tap, Czech `ř` vs `r`, voiced vs voiceless stop, and local vs global outer-carrier preservation (`locality_ratio > 2x` higher for local edit).
9. `test_select_rollouts_cli_excludes_heldout_and_caps`: Verified CLI strictly excludes `heldout` rows and capped (`hit_max_frames=True`) rollouts even when they have higher raw DSP scores.

---

## 5. Required GPU-Side Validation

1. **Dry-run contract smoke on real Mixed23 (`hf_v3`):** Run `train_onpolicy_phonetic_distill.py --dry-run --arm replay_only` (2 steps, ~1 min) to confirm exact `model.safetensors` / `tokenizer.json` loading and step-0 parity on the real 24L checkpoint.
2. **Independent speech recognition & blind listening check on Part 1A winners:** Before running Part 1B, run existing Whisper/CTC free-recognition WER/CER + a 12-pair blind listening audit on Part 1A's top `gamma > 0` vs `gamma = 0` vs `random_dir` WAVs to verify DSP gains reflect true audible phonetic realization rather than DSP-hacking artifacts.
3. **Speaker-similarity & WER retention gate on Part 1C:** Score Part 1C held-out WAVs with existing ASR (WER/CER) and speaker embedding similarity against the prompt voice to confirm zero degradation of cloning or intelligibility.

---

## 6. Expected Artifacts & Estimated GPU Budget

- **Artifacts:**
  - `exp1a_oracle/{results.json, wav/*.wav, latents/*.pt}`
  - `exp1b_pairs/{selected_pairs.jsonl, random_control_pairs.jsonl, selection_summary.json}`
  - `exp1b_{arm}/{results.json, lora_delta.safetensors, model_merged.safetensors}`
  - `exp1c_heldout_eval/{results.json, wav/*.wav}`
- **Estimated GPU budget (1× DGX worker):**
  - Part 1A (Oracle, 3 voices × 15 cases × 4 seeds × ~7 conditions ≈ 1,260 short utterances): **~0.35–0.50 GPU-h**
  - Part 1B (4 matched LoRA arms × 400 steps × batch 4, frozen backbone except 655K LoRA): **~1.2–1.6 GPU-h total (~0.35 GPU-h/arm)**
  - Part 1C (Held-out eval, 5 models × 2 voices × 8 held-out cases × 2 polarities × 4 seeds ≈ 640 utterances): **~0.25–0.35 GPU-h**
  - **Total aggregate budget:** **~1.8–2.5 GPU-hours** (early-stoppable after Part 1A's 0.4 GPU-h if negative).

---

## 7. Scientific Decision Criteria

- **POSITIVE (Part 1A):** On at least one target contrast (e.g. `es_rhotic` or `cs_r_caron`), a positive `gamma > 0` achieves unit-level bootstrap 95% CI strictly `> 0` over `base_pos`, exceeds `random_dir` by a clear margin, reverses sign under `gamma < 0`, maintains `median_outer_mel_cos >= 0.88` and `cap_rate <= 0.05`, AND passes independent ASR/listening confirmation. -> **Proves hidden phonetic accessibility in Mixed23 and authorizes Part 1B.**
- **POSITIVE (Part 1B/1C):** Under zero-overhead stock `PhonemeBatchTTS` on **held-out carriers and unseen speakers**, `selected_sft` and/or `flow_dpo` increases `pos_minus_neg_cue` significantly over BOTH `replay_only` and `random_rollout_control` (bootstrap 95% CI `> 0`), preserves `median_outer_mel_cos_vs_base >= 0.90`, keeps `cap_rate <= base + 0.02`, and preserves multilingual WER/CER within `+0.01`. -> **First zero-overhead, on-policy phonetic repair in Pocket TTS.**
- **NEGATIVE (Genuine Scientific Negative):**
  - Part 1A: `gamma > 0` matches `random_dir` or fails to move target cue even when `z_diff_norm > 0` (and `relabel` also fails) -> capability is absent or inaccessible via backbone state contrast; requires targeted data/exposure acquisition or representation change (Package 2).
  - Part 1B: Part 1A works, `selected_sft`/`flow_dpo` improves on train carriers, but matches `random_rollout_control` on held-out carriers -> LoRA rank-8 on layers 12..19 memorized carriers rather than generalizing phonetic realization (test broader carrier diversity or Package 2's factorized input interface).
- **INVALID (Do Not Interpret Scientifically):** Step-0 parity `> 1e-5`, `base_pos` cap rate `> 20%` (decoder misconfiguration), `< 50%` of train groups producing valid non-capped pairs in `select_rollouts.py`, or DSP cue failing real-speech/blind-listening sanity check (evaluator failure, not model failure).
