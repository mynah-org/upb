# UPB Dual-DGX Log

## 2026-11-29

- Campaign initialized from the pasted Master Steer.
- Vast evacuation artifacts are available on both DGX machines; no public
  release or immutable parent was modified.
- Shared preflight: both machines idle, ARM64/aarch64, NVIDIA GB10; storage is
  1.1T free on DGX1 and 672G free on DGX2. Mixed23 and tokenizer hashes match.
- Worker A and Worker B launched in isolated directories. Awaiting first
  evidence before escalating compute.
- Coordinator real-speech quantity probe: fixed local RMS-envelope duration on
  1,497 annotated Beja targets (399 long/1,098 short) was only exploratory and
  weak (pooled AUC 0.538; speaker A 0.581, speaker ZH 0.508). The existing XLSR
  CTC probe also failed to discriminate the real calibration set. Neither is a
  promotion metric; workers may continue exploratory learning with this
  limitation recorded.
- Worker B audit on DGX2: Southern-English /ɪ/ vs /iː/ mini-lab used 136 train
  items from `kent02` and 61 held-out items from `kent03`. Atomic/factorized
  target MSE overfit was 0.00918/0.01169, but held-out MSE was 1.18592/1.18747;
  CTC long-fraction was 0.0077 short vs 0.0682 long. This is an exploratory
  result with a quality/quantity confound and no promotion; it rejects no
  universal representation, but does reject claiming current factorized
  generalization.

- Worker A contextual timeline run completed on DGX1. The new conditioner uses
  current/previous/next phone identity plus quantity, progress and duration
  (317,632 trainable parameters; 300 steps). It changed free-running
  trajectories and durations, but did not stabilize them: four matched cases
  changed by 0.0496--0.0701 waveform L1 and active durations ranged from 1.20
  to 1.44 s versus 1.12--2.00 s baseline. This is EXPLORATORY only; no
  phonetic improvement or preservation claim is supported.

- Worker B same-speaker diagnostic completed on DGX2 using Beja speaker AA
  with deterministic 201/51 train/test rows and 1,500 steps. Atomic and
  factorized target-frame test MSE were 0.8247 and 0.8205 respectively;
  global test MSE was 0.7675 and 0.7594. This is better than the migrated
  cross-speaker split's target MSE (~1.00), but remains a latent prediction
  diagnostic, not an acoustic phonetic result. The result makes speaker
  variation a confirmed confound and justifies a matched speaker-conditioned
  or mixed-speaker follow-up.

- Current authoritative state check: both DGX GPUs are idle; all three new
  result files and checkpoints exist on their respective evacuation trees.
  The campaign is therefore active, not complete, and has not yet reached a
  promotion-level phonetic result.

- Worker B speaker-conditioned positive-control pilot completed on DGX2 after
  correcting a migrated `/root/upb-remote` audio path (the first attempt was
  an operational failure and produced no result). Training used 462 rows from
  both Beja speakers, with 116 deterministic held-out rows, explicit 16-D
  speaker conditioning and 1,500 steps. Atomic/factorized target-frame test
  MSE was 0.6863/0.7006, versus 0.8247/0.8205 in the same-speaker-only
  diagnostic and roughly 1.00 in the original speaker-disjoint run. This
  supports speaker variation as a major confound in the mini-lab, but remains
  latent prediction only and is not evidence of phonetic improvement.
  Checkpoints: `worker-b/speaker_conditioned/atomic_1500.safetensors`
  (SHA256 `9586db2335ce0b0a3c6ffb7730368379ebfbf2d4cc203daff057a830b1b489d2`)
  and `factorized_1500.safetensors`
  (SHA256 `7241af8505eab4ad63b073d04c169f0ff1d84a20d8e7f1f7db62aa87e3491f46`).

- New matched B01 2x2 completed on DGX2: atomic/factorized ×
  speaker-conditioned/unconditioned, 462 train and 116 held-out rows, 1,500
  steps each. Known-speaker held-out target MSE was 0.7663/0.7567 without
  speaker conditioning and 0.6863/0.7006 with it. All four decoded diagnostic
  WAVs were saved, but both synthetic short and long controls decoded to 1.44
  s. This is an important negative control: lower latent error did not produce
  measurable quantity control. No phonetic promotion.

- New A01 EOS-aware timeline training completed on DGX1: atomic/factorized,
  800 steps, 286,913/285,889 parameters. The objective adds an explicit
  terminal-frame EOS auxiliary signal to the existing flow-conditioned
  timeline; free-running evaluation is running through a matching EOS wrapper.
  Training completion alone is not a phonetic or EOS success claim.

- A01 free-running terminal-BCE evaluation is negative: atomic/factorized
  outputs shortened to 0.72--0.88 s for both short and long carriers. The
  terminal objective therefore controlled global termination, not the local
  quantity contrast.

- A02 EOS-preservation evaluation is also negative for promotion: atomic
  durations were 1.12--1.44 s and factorized durations 1.60--2.08 s, with the
  long/short ordering not preserved consistently. Matching the base EOS logits
  did not prevent flow-conditioned global duration drift.

- B02 generated CTC evaluation was attempted and failed before processing any
  sample because the requested Wav2Vec2 IPA model is absent and the HF cache
  lock is owned by root. The failure is recorded, not counted as a phonetic
  result; independent decoded-wave diagnostics continue.

- B02 was then recovered safely with an isolated user HF cache and the
  evaluator's phonemizer site-packages. It processed 80 real, 80 Mimi and all
  8 2x2 generated WAVs; all generated alignments returned OK, but target spans
  were only one CTC frame and real/Mimi short-vs-long discrimination remained
  weak. This restores an exploratory evaluator path, not a promotion metric.

- B04 direct-IPA microcorpus baseline is running on DGX2 using existing FLEURS
  Spanish/Italian references. It deliberately retains the absence of phone
  boundaries and is for cross-language atlas/blind material only.

- B04 completed: 20 selected Spanish/Italian FLEURS rows, 2 fixed seeds, 40/40
  successful generations. Mean real/synthetic durations were 9.39/9.748 s for
  Spanish and 15.168/15.328 s for Italian. These are baseline/reference and
  blind-listening assets only; IPA/transcript labels do not provide independent
  phone boundaries, so no rhotic/gemination correctness is claimed.

- B03 held-out context composition completed on DGX2: training excluded all
  rows whose target `a/a:` followed `h`; 15 held-out rows contained that
  context. A speaker-conditioned factorized model reached target MSE 0.7024;
  adding previous/next-phone embeddings reduced global test MSE to 0.6161 but
  worsened target MSE to 0.7484. This is inconclusive/negative for target
  compositional generalization and shows why global latent MSE is not enough.

- B05 used the 20 valid independent CTC alignments to train a 300-step
  Spanish-`r` target timeline residual (13 train / 6 test rows; 61/24 target
  `r` spans), with `ɾ` retained as the intended negative contrast. The run
  completed for atomic and factorized arms, but the existing teacher-forced
  target aggregation returned NaN on this short-span path and free-running
  durations changed without calibrated rhotic evidence. Preserve as
  EXPLORATORY_INCONCLUSIVE; do not call it a repair.

- After fixing empty-target aggregation, B05's valid test subset (5 examples)
  showed lower teacher-forced target flow loss: atomic 0.3429→0.3139 and
  factorized 0.3382→0.3249. The CTC evaluator accepted all 8 generated WAVs,
  but each requested `r`/`ɾ` was aligned to exactly one frame; because the
  sequence is forced to the requested IPA, this is not independent rhotic
  recognition. The result remains exploratory and unpromoted.

- B07 Spanish-r CTC posterior calibration completed on 54 aligned Spanish
  target spans (8 transcript/CTC `r`, 46 `ɾ`, four speakers). The exact aligned
  frame log-posterior margin gave AUC 0.750; a descriptive +/-2-frame local
  window gave AUC 0.639. Mean exact margins were -2.274 (`r`) versus -3.545
  (`ɾ`). However, 45/54 spans (83.3%) occupy one 20-ms CTC frame, and both
  labels and spans originate from transcript-IPA CTC forced alignment rather
  than independent phone annotation. This is an evaluator calibration
  diagnostic, not a generated-speech promotion metric. Spanish-r escalation is
  paused pending stronger independent evidence.

- The campaign remains active. DGX1 A04 contextual timeline preservation and
  DGX2 B06 unseen-speaker control are complete; the next DGX2 slot is reserved
  for an independently measurable capability.

- A04 completed on DGX1 with 252 train and 326 test rows, 317,632 trainable
  parameters and 300 steps (11.82 s measured). The contextual timeline changed
  trajectories, but free-running active durations were short 1.28/1.36 s and
  long 1.36/1.36 s versus baseline 1.36/1.36 and 1.04/1.28 s. This does not
  preserve the target quantity ordering and remains exploratory negative.

- B06 completed on DGX2 as a speaker-disjoint diagnostic: train only on Beja
  speaker AA (252 rows), test only on ZH (326 rows), 1,500 steps. Target latent
  MSE was 1.0389 atomic and 1.0344 factorized, much worse than known/mixed
  speaker arms. This confirms that the earlier gains are not speaker-independent
  phonetic acquisition evidence. The result is latent-only and unpromoted.

- A03 matched flow-only control completed on DGX1: 252 train/326 test rows,
  800 steps per atomic/factorized arm, 285,888/284,864 parameters and about
  30 s per arm. Corrected free-running evaluation used 301 target-bearing test
  rows (not 326, which included empty target masks). Atomic target loss was
  0.3435 active vs 0.3636 base; factorized 0.3592 vs 0.3836. Free-running
  durations were unstable: atomic short 1.36/1.12 and long 2.88/1.44 s;
  factorized short 1.52/1.28 and long 1.20/1.44 s. No local promotion.

- B08 contrast-selection audit found no usable promotion contrast in the
  existing ES/IT CTC microcorpus: all 6 Italian `kː`/`tː` target spans were a
  single 20-ms CTC frame, just like the rhotic spans. This is a data/evaluator
  limitation, not evidence that the backbone lacks quantity competence. No new
  training was launched on this invalid supervision path.

- A06 tested a genuinely different injection point: the per-frame timeline
  plan was added after Pocket flow `cond_embed` in 512-D hidden space and before
  the AdaLN residual blocks, with the backbone frozen. Both arms trained for
  300 steps (154,304 atomic / 153,280 factorized parameters) and ran causally.
  Free-running durations remained unstable: atomic short 1.68/1.28 and long
  1.44/1.12 s; factorized short 1.36/1.12 and long 1.28/1.12 s. This rejects
  “wrong injection point only” as a sufficient explanation; no phonetic
  promotion.

- A07 tested a causal generated-state controller: current flow state `x`, text
  timeline features and a recurrent hidden state were used at every generation
  step, with no oracle timestamps. Two implementation failures were preserved
  in the remote log (flattened-frame hidden shape, then fused GRUCell forward-AD
  unsupported); replacing GRUCell with an elementary tanh recurrence made the
  official LSD path executable. The 200-step pilot remained unstable: atomic
  short 1.44/1.28 and long 3.04/0.88 s; factorized short 0.96/1.12 and long
  1.28/1.12 s. This rejects a small causal-memory controller as a sufficient
  fix; no phonetic promotion.

- A06 tested a genuinely different injection point: the per-frame timeline
  plan was added after Pocket flow `cond_embed` in 512-D hidden space and before
  the AdaLN residual blocks, with the backbone frozen. Both arms trained for
  300 steps (154,304 atomic / 153,280 factorized parameters) and ran causally.
  Free-running durations remained unstable: atomic short 1.68/1.28 and long
  1.44/1.12 s; factorized short 1.36/1.12 and long 1.28/1.12 s. This rejects
  “wrong injection point only” as a sufficient explanation; no phonetic
  promotion.

- B09 resolved the missing-Allosaurus dependency on DGX2 (ARM64 wheel/source
  install plus IPA model download) and calibrated it against 60 DoReCo rows,
  169 annotated `a`/`a:` targets. It produced 123 valid independent decoded
  duration features, but short/long duration AUC was only 0.523 (mean 46.8 ms
  vs 49.8 ms). The recognizer is operational but not a promotion evaluator;
  no quantity training was launched on this weak signal.
