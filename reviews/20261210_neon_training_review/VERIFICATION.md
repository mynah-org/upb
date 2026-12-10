# Verification of NEON_UPB_TRAINING_REVIEW.md (2026-12-10)

Independent check of the reviewer's findings against the code, the run configurations, the evidence files and, where
needed, the real checkpoints on the workers (CPU only, no GPU job touched). The review was produced read-only inside a
scrubbed bundle (`bundle/` in its links = the evidence bundle; prompt in `PROMPT.md`). **No roadmap change is made by
this file**: section 4 lists what the owner has to decide.

Verdict labels: CONFIRMED (checked directly), CONFIRMED-NARROWER (the fact holds, the stated consequence is larger
than what the evidence supports), NOT ESTABLISHED (reviewer's inference, no direct evidence), WRONG.

## 1. Implementation findings

| # | Claim | Verdict | What was checked |
|---|---|---|---|
| D1a | The learned loss weight of the flow objective (`model.flow.w_s_t`) starts at zero, is trained inside the backbone group at 1e-5 and has barely moved | CONFIRMED | `samplers.py:105-108`, `train.py:371-376`. Real checkpoints (W2-FLAT): every tensor of the MLP is exactly 0 except the last bias: 0 at step 0, 0.0371 at 4K, 0.0752 at 8K. One scalar, drifting linearly. |
| D1b | That drift lowers every logged flow loss regardless of model quality | CONFIRMED | Loss = mse·exp(w)/32 − w, so d/dw ≈ mse_norm − 1 ≈ −0.75. Expected fake drop ≈ −0.0035 per 500 steps; W2-FLAT dev, dev_uncond and unseen-language host all fall by 0.0027-0.0039 per 500 steps from 3K to 8K. Of the 0.068 dev drop between step 500 and 8000, about 0.053 is this term. **Logged flow losses are not comparable across step counts**, nor between joint scope (weight trains: A4K ends at 0.0765) and selective scope (weight frozen: A2K2 stays at 0.0676). PER, probes and listening are unaffected; inference never uses this weight. |
| D1c | It "hijacks" gradient clipping | CONFIRMED-NARROWER | The group holding it has gradient norm 0.65 / 0.79 with cosine 0.999 between draws (both GC runs), versus 0.34 for the flow head and ≤ 0.06 per layer. Logged backbone norm: median 0.84-0.88, above the clip of 1.0 on 30 % of steps in W2-FLAT and A4K; never above 0.71 in selective runs. So clipping is active on roughly a third of joint-scope steps and would almost never be without this term. Effect on the result: not measured. |
| D2.1 | True and twin texts are encoded with independent dropout draws | CONFIRMED | `acquire.py:170` calls the encoder twice in train mode (`:429`); language dropout 0.4 (`encoder.py:99-100`) and, in hybrid, per-segment interaction dropout 0.3 (`:265-267`) are drawn separately (config values read from the parent's encoder config). The RNG snapshot at `:181` is taken after both calls. Size of the harm: not measured. |
| D2.2 | The contrast pass always keeps the voice, so A5 never applied voice dropout to the twin term | CONFIRMED | `acquire.py:169` (`keep = torch.ones`). A5's negative is therefore a test of voice dropout on the main batch only. |
| D2.3 | The twin margin is computed on the full objective including the self-distillation term on 25 % of steps | CONFIRMED (fact); harm NOT ESTABLISHED | `acquire.py:158`, `samplers.py:140-167`. |
| D2.4 | Host rows are drawn from the unstratified replay sampler every contrast step even when the invariance weight is 0 | CONFIRMED | `acquire.py:462`. In unstratified runs this consumes the shared replay shuffle and inflates `replay_passes`. No effect on stratified runs' main replay stream. |
| D3 | `reuse_table.py` prints `del 0.000` always | CONFIRMED, FIXED | Our own readout bug: the scorer writes the deletion count (`del`) and reference length (`n`), the table read a key that does not exist. Fixed in this change; PER values were correct. No conclusion in the records relied on the deletion column. |
| D4 | The pool builder writes the target with its full trailing silence and every pool row uses a prompt cut from the same recording | CONFIRMED | `build_pool.py:108-115` (`x[b:]`, `self_prompt: True`), while the upstream loader keeps 0.2 s after the last word. Same-recording prompts were already recorded as a design limit; the trailing silence is the cause already found in the EOS investigation. |
| D5a | The gradient-anatomy decision ranks transformer layers only, ignoring the flow head and the input projection, where donor gradient is largest | CONFIRMED | `grad_conflict.py:221`; norms 0.34-0.35 (flow head), 0.12-0.15 (input projection), 0.02-0.06 per layer. |
| D5b | The record gives the wrong layer set for hybrid A6 | CONFIRMED | Config: hybrid `0,1,8,15,16-23`, flat `0,1,8,13,16-23`. Correction appended to `ACQ_READOUT.md`. |
| D6 | REPA head scaling, `train_access.py` eval mode enabling the distillation term on every step | CONFIRMED as code facts (`train_repa.py:60-66`, `train_access.py:201`); effect sizes NOT ESTABLISHED |
| — | Donor capped at 3,000 of 9,793 rows, replay at 3,000 of 11,412; batch multiplier 4, constant LR, no weight decay, EMA 0.999 in every acquisition arm | CONFIRMED | Arm configs. The cap and the multiplier were deliberate screening choices; A4KF / A0C already test the multiplier. |

## 2. Readings of the evidence

| Claim | Verdict | Note |
|---|---|---|
| The replay-only drift cannot be blamed on under-sampling of Swahili and Xhosa | CONFIRMED | A0M replay rows: sw 623 (largest language), xh 145 of 2,997 = 4.8 %, against 3.0 % in the pool. Swahili lost most (+.054). Our note "the replay draw is the suspect (145 Xhosa rows)" is withdrawn as an explanation for Swahili; the stratified arms still measure whether equal shares help. |
| The six "true causes" of that drift (batch multiplier, frame pooling, cold optimiser, etc.) | NOT ESTABLISHED | Each is a code fact; none is isolated. W1-DROPFBM (.270 vs .236) supports the multiplier; A4KF / A0C are the direct tests and are still running. Raw-vs-EMA parent difference on the 24-item panel (sw .237 vs .261) is CONFIRMED and is comparable in size to part of the "drift". |
| A4K host-voice q (.21) is barely above the EMA parent's Kabyle-voice value on the same panel (.18) | CONFIRMED | `reuse_FLAT-PE` first cells. The host-voice cells of the parent are still running: until then A4K's host-voice q gain is not established. The acoustic cross-check (F2 after q 300-370 Hz lower than after k under host voices) still says a contrast exists. |
| "Host text is a second, equally large barrier" (q .66 → .33 and zˤ .82 → .41 with a Kabyle voice) | CONFIRMED-NARROWER | The two numbers come from different instruments and tokens (Kabyle-sentence probe recall vs edited-phone rate on host calibration cells). What the table does show: on host text, Kabyle voice vs host voice is .30-.33 vs .19-.25, paired CI includes 0. So on host text the voice effect is small and the level is low in both: text context matters, its size is not measured. |
| 50-65 % of the acoustic q/k difference survives under host voices | CONFIRMED approximately | F2 difference −299 / −371 Hz vs −653 / −734 Hz with Kabyle voices; combined judge .63 vs .83-.90. Matches our own record (direction confirmed, size not established). |
| Kabyle k is mostly geminate in frequent words, so the q/k probe partly contrasts singleton uvular with geminate velar | CONFIRMED as corpus fact (donor evidence file); consequence for the probe NOT ESTABLISHED. Worth a singleton-only recalibration. |
| REPA secondary at 2K EMA shows no benefit | CONFIRMED | PER difference +.0076 [−.0045, +.0201] at cfg 2, +.0112 [−.005, +.027] at cfg 1; not significant either way. "Worse" is not supported; "no gain" is. |
| The four encoders tying on seen-language PER is not evidence against features | CONFIRMED (already our reading) |
| A3/A4 failed "because" of the un-detached encoder path; hybrid A4 survived "because" of the modifier initialisation; A6 failed on q "because" the flow head was frozen | NOT ESTABLISHED | Plausible mechanisms, each testable; none tested. The A6 statement in our records stays contrast-specific without layer localisation. |
| 82 % of the flow objective is reached without text or voice | CONFIRMED-NARROWER | dev 0.218 vs unconditional 0.285 at 8K is correct, but both include the same weight offset, and the remaining gap is exactly where text and voice act. The ratio is not a share of "gradient energy". |

## 3. Literature

All twelve arXiv identifiers cited exist and match the described content (checked on arxiv.org). One naming issue:
2301.10335 is titled "Multilingual Multiaccented Multispeaker TTS with RADTTS"; the page does not use the name the
review gives it. The REPA 17.5× figure is in the abstract. Applicability of each method to this model is the
reviewer's hypothesis, not a result.

## 4. What this changes, and what needs the owner

Done now (harness fixes, no experiment): `reuse_table.py` deletion column; correction notes in the records.

Consequences for reading existing results (no new run needed):
- Dev / replay flow losses are not a retention or overfitting measure across runs of different length or scope.
- A5 is a negative for voice dropout on the main batch only.
- The retention-drift cause is open; Swahili/Xhosa under-sampling is not it for Swahili.
- A4K's host-voice q gain waits for the parent's host-voice cells.

Proposed, not started (each is a recipe or trainer change, so outside "no new arms"):
1. Freeze the loss weight and log the unweighted terms. Changes the trainer for every future run; existing parents
   are not invalidated.
2. Contrast-pass fixes: shared dropout draws, configured voice dropout, no unused host draw.
3. Zero-training checks: weight interpolation between parent and A4K (evaluation only, about 0.5 GPU-h per point);
   the encoder analogy test with emphatic pairs (CPU).
4. The reviewer's larger programme (function-space replay anchor, flow-head scope arms, timbre-converted donor
   consolidation, history noise, articulatory head): hypotheses with stated falsification criteria in sections 9-12
   of the review; none is supported by our evidence yet.
