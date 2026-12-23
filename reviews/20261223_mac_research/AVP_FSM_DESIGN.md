# Acoustic-Verified Progress FSM (AVP-FSM) — design (2026-12-23)

Status: DESIGN + synthetic-logic prototype (`avp_tracker.py`, 9/9
scenarios). NOT authorised for training or serving integration (Neon #3
HOLD). Prototype validates contracts/logic only; efficacy needs a real
latent phone scorer (roadmap P1-2) and DGX calibration.

## Core distinction (vs NeuTTS Mini 1)

NeuTTS advances its `done` counter on SYMBOLIC events the model itself
emits (START/DUR/END tokens it generated); nothing checks the audio
realised them. AVP-FSM separates:
- **declared plan**: target phone sequence (known a priori);
- **verified progress**: cursor advances ONLY on acoustic evidence
  (margin of target phone posterior vs rivals, sustained frames);
- **completion**: TERMINAL_VERIFIED only when cursor reaches the final
  phone with evidence AND coverage/contrast gates pass (fail-closed).
The existing EOS head keeps its role (learned completion prior); the
FSM is an independent verifier whose disagreement with EOS is itself
the diagnostic (and, in retrofit mode, a gate).

## States (prototype emits exactly these)

NOT_STARTED, IN_PROGRESS, PAUSE_INTERNAL (silence/high-entropy freeze
while incomplete), UNCERTAIN (near-freeze ambiguity), REPEAT_SUSPECT
(previous phone sustained beyond boundary lag), ORDER_ANOMALY
(future-phone evidence out of order), SUSPECT_OMISSION (stall budgets
exhausted), TERMINAL_VERIFIED. Terminal tracker statuses:
COMPLETE / INCOMPLETE_PREFIX / STALLED_AT / LOW_CONTRASTIVE_MARGIN /
CAP_TRUNCATED.

Uncertainty handling (no indefinite blocking by design): separate
budgets — omission stall (w_stall frames of unexplained audio),
repeat budget (w_repeat previous-phone frames), silence freeze does
NOT consume stall budget (internal pauses are legal at any point),
hard outer frame cap (CAP_TRUNCATED) bounds every run. On stall the
tracker REPORTS (phone index, typed reason); caller policy (continue
generating, force-close, resynthesise word) is a serving decision,
not the tracker's.

## Granularity

| unit | evidence need | timing by-product | risk |
|---|---|---|---|
| phone | frame posteriors at 80 ms — thin (~1 frame/phone at fast speech) | phone timings | boundary jitter; short phones <1 frame unverifiable |
| syllable nucleus / vowel | most robust acoustic anchor | syllable timings | fewer units = coarser completion |
| word | words[] supervision exists | word timings (NeuTTS parity) | within-word omissions invisible |
| hierarchical (word > nucleus > phone) | word cursor gated by nucleus evidence; phone detail opportunistic | all levels | complexity; start here |

Recommendation: hierarchical word+nucleus cursor first (supervision
exists at word level; nuclei are the reliable landmarks), phone-level
detail only where posterior evidence is strong. Completion semantics
defined at the word/nucleus cursor; phone cursor is diagnostic.

## Mechanism comparison (cost/complexity at 12.5 fps)

| option | new params | training | causal? | leak-safe? | timings? |
|---|---|---|---|---|---|
| symbolic FSM only (NeuTTS-like) | event head | yes (native) | yes | NO (self-declared) | declared only |
| FSM + acoustic verify (this design, retrofit) | phone clf on latents | scorer only | yes | YES if scorer target-blind & causal (Neon Q3 rule) | verified |
| verifier w/o FSM (threshold on progress head) | head | scorer only | yes | same rule applies | coarse |
| aux progress head (diagnostic) | probe | no (probe) | n/a | n/a (diagnostic) | estimated |
| autoregressive event head | head+grammar | yes (native) | yes | NO unless acoustically gated | declared |
| monotonic DP tracker (prototype core) | scorer (shared) | scorer only | yes | YES w/ evidence gating | verified |
| GRU on latents (target-conditioned) | ~100-200k | scorer | yes | only if target-blind variant | estimated |
| hybrid hidden+latent | head | scorer | yes | NO for verification (plan in hidden) — diagnostic only | estimated |

## Retrofit paths

- **Frozen Pocket-TTS (original)**: external controller consumes Mimi
  latents from the generation loop (hook per step — same insertion
  points UPB already uses: flow.input_linear / step loop), runs AVP
  tracker, outputs verified timings + completion vote. No weight
  changes; CPU cost = phone classifier over 32-dim latents (tiny MLP/
  linear per frame) + DP cursor (O(1)/frame amortised).
- **Frozen UPB checkpoints**: identical; additionally z_pre_eos may
  feed DIAGNOSTIC probes (never the gating verifier — plan leakage).
- **Future training (P3, gated)**: words[]-derived fractional targets
  as auxiliary supervision on the backbone (Neon Q4/Q5 conditions);
  tracker then reads a natively-supervised progress signal. Only after
  P0 autopsy implicates cursor/EOS decoupling.
- **Serving**: batching unaffected (per-stream O(1) state); memory =
  cursor + few counters per stream; voice cloning unaffected (prompt
  is prefix, tracker starts at phonetic tokens); multilingual via
  shared phone inventory of the latent classifier (P1-2 scope risk).

## Timings as by-product

Verified advance frames give phone/nucleus/word boundaries causally
(emitted online, unlike offline forced alignment). Pause spans =
freeze intervals between verified units. These are MEASURED timings
(acoustic evidence), unlike NeuTTS declared DURs.

## Falsifiers / promotion conditions (locked)

Prototype-synthetic pass is NOT efficacy evidence. Promotion to DGX
experiment requires (roadmap D2/D3): calibrated completeness classifier
(recall>=.90, false-complete<=.10 on complete vs TRUNC_ONLY), oracle
EOS-suppression showing recoverable phones, wrong-target battery
(scrambled/suffix-swap stall or flag; false-complete <=5%). Abandon
retrofit route if latent classifier cannot calibrate on real held-out
speakers (P1-2 gate) or if autopsy shows stops are H-rate/garble
(problem is trajectory, not completion verification).

## NOT verified

Real posteriors behaviour (all synthetic), phone classifier existence,
boundary-lag parameters on real speech, interaction with batching,
cost on CPU serving hardware (estimate only: linear/MLP over 32-dim
at 12.5 fps is negligible vs the 100M-param backbone step).

## Corrigendum (2026-12-23, Neon #5 adopted — prototype formulation ABANDONED as designed)

1. The prototype is NOT a DP cursor: greedy irreversible pointer with
   vacuous gates (llr_f == 0 identically for normalized posteriors;
   cov==1 tautology; tau_term/allow_skip dead; post-terminal frames
   ignored -> false COMPLETE on post-terminal garble). Retained as
   logic smoke only.
2. Deadlock modes on real posteriors: confirm_frames=2 starves short
   phones (stops/flaps <1-2 frames at 12.5 fps); canonical-IPA exact
   lookup deadlocks on allophonic reduction; blank-excluded rival
   permits false advance on blank-dominated frames (no absolute
   posterior check); frozen-reset lets intermittent garble/truncation
   hang to CAP (no SUSPECT_OMISSION).
3. Replacement formulation (if built): causal soft forward DP over
   {emit_j, sil_j} + term-sil + post-extra states, penalized skip
   transitions, parallel free-loop forward LLR; COMPLETE iff
   P(term-sil) >= 1-delta AND speech-normalized LLR > tau AND expected
   skip fraction <= eps. Compute ~10L FLOPs/frame — negligible.
4. Granularity: phone-level NOT identifiable at 12.5 fps; nucleus/
   word cursor at 12.5 fps, broad-class landmarks at 25 fps (2x causal
   upsampling head), phones at 50 fps (4x head or ASR features).
   Timings at 12.5 fps carry +-40 ms quantization + lag bias; phone
   boundaries not claimable there.
5. Order now: calibrated autopsy + oracle EOS counterfactuals FIRST
   (R_oracle gates everything); Tier-0 zero-param guard (duration
   floor + EOS hysteresis/energy + loop backstop) before any learned
   scorer; Tier-1 = broad-class (10-16 universal classes) latent
   scorer + soft DP. NeuTTS declared-DUR hybrid rejected for UPB
   (KV-cache OOD on revision, timing exposure bias).
