# M-R2 end-to-end generation-control protocol (v0.1, 2026-12-29)

Consolidation of the Helium/Neon architecture round
(`reviews/20261229_arch/`). Status: Tier-1 CPU-verified (synthetic);
Tier-2 DP CPU-verified (synthetic emissions, brute-force checked);
no trained verifier exists yet. Native `out_eos` has NO authority in
this protocol (kept only as a diagnostic signal in presets A/F).

## Components and signals (per 12.5 Hz latent frame)

| Signal | Source | Trained? | Role |
|---|---|---|---|
| `r_cap` (0..1) | linear head on `z_cond` (NEW head, label `capped_remaining`, k_cap=12) | Stage-2 probe | Tier-1 completion gate (near-end resolution 1 phone) |
| `r_frac` (0..1) | existing C2 progress head semantics | existing recipe | divergence audit only (blind <12 phones from end if alone; r_cap blind earlier) |
| `ending` logit | existing C2 ending head | existing recipe | acoustic-done evidence (post-speech silence); NOT a babble precondition |
| `rms_db`, `vad` | decoded waveform per latent | none | activity/hysteresis; internal-pause protection |
| Tier-2 DP state | known-text CTC DP over 50 Hz verifier emissions | emission net = Stage-3 | conjunctive completion latch, omission/repetition alarms |
| `out_eos` | native head on `z_guided` | existing | diagnostic only in M2; never gates success |

## Mandatory-for-success matrix

- **Tier-1 success** (`COMPLETE_PROGRESS_RMS`): r_cap complete sustained
  (K frames) AND short done-hangover silence AND not uncertain AND
  min_active/min_frames gates. Babble guard active throughout.
- **Tier-2 success** (`COMPLETE_VERIFIED`): DP latch requires ALL of:
  p_complete>=0.95, end-gap, best path exited into final blank,
  backtrace non-OOV skip count == 0, every OOV slot occupied >=1
  VAD-active subframe, per-word LLR floor (when boundaries known) +
  window/mean LLR floors (utterance mean alone dilutes a single
  omission below any floor after 0.54 s — measured). OOV>0 downgrades
  label to `COMPLETE_PARTIAL_OOV_VERIFIED` = "non-OOV verified + OOV
  slots occupied, identity UNVERIFIED", success only at/below the
  failover fraction. Latched-but-LLR-bad tails end via explicit
  tail-timeout `FAILED_OMISSION`, never a hang.
- **Failover**: `ver_oov_frac > 0.25` (config) -> Tier-2 not
  authoritative; Tier-1 path governs with Tier-1 label.
- **Failures** (explicit, never success): `FAILED_BABBLE` (sustained
  activity after Tier-1-complete or Tier-2-latch), `FAILED_OMISSION`
  (Tier-2 LLR collapse sustained), `FAILED_REPETITION` (shadow track),
  `FAILED_UNCERTAIN_END`, `FAILED_STALLED`, `FAILED_BOUNDED`,
  `FAILED_NUMERICAL`. Every generation ends with a termination reason.

## When Tier 2 runs: continuously (not gated)

The DP is a prefix filter: its state at frame t depends on every
subframe since t=0. Starting it near completion or on uncertainty
destroys the path history (posterior would need the full prefix).
Therefore: **emission net + DP run continuously from frame 0**;
gating only the conjunctive *check* saves nothing. Cost structure:
emission net dominates (tiny GRU/conv over 50 Hz log-mel ~1.3M params
target; DP is O(L) per subframe with ~11 KB state, negligible).
Near-completion-only emission inference was considered and rejected:
it cannot compute llr_win/p_complete honestly. On-uncertainty
activation is likewise invalid for the same prefix reason; uncertainty
instead routes to bounded recovery/FAILED, with Tier-2 state already
available as evidence.

## Mimi temporal facts (verified in upstream source 2026-12-29)

- 24 kHz waveform; SEANet encoder hop 320 samples (ratios 8*5*4*2) ->
  **75 Hz** encoder embeddings + encoder transformer; ConvDownsample
  stride 6 -> **12.5 Hz** latents (1920 samples/frame). Decode:
  ConvTrUpsample stride 6 -> 75 Hz -> decoder transformer -> SEANet
  decoder -> waveform. Streaming decode via `mimi_state`; measured
  serving quantization >=2 latents/chunk (Track-A: 12f->13f trails).
- **Genuine 50 Hz-class acoustic information exists only in (a) the
  decoded waveform** (real synthesized samples; causal STFT log-mel at
  50 Hz is honest) **and (b) decoder-side 75 Hz activations** (the
  synthesis itself; causal via mimi_state). It does NOT exist in the
  12.5 Hz latents (80 ms/phone-scale) or by interpolating them.
- Verifier input ranking: (1) waveform log-mel (codec-independent,
  trainable on real + Mimi-roundtripped audio — recommended v1);
  (2) decoder-transformer tap at 75 Hz (cheaper, but couples verifier
  to codec internals and needs generated-audio training data);
  (3) backbone `z_cond` (linguistic intent — circular for omission
  detection; Tier-1 prior only); latents alone insufficient.
- Minimum verifier: causal conv/GRU emission net (CTC-only softmax,
  NO SIL/GARBAGE — separate VAD head) + this DP. Articulatory-feature
  targets (place/manner/voicing) generalize to unseen phones better
  than a closed phone classifier in principle, but need feature
  supervision per phone — deferred variant; v1 uses phone CTC with
  OOV wildcard + downgraded label (measured-safe default).

## Training contract (permanent, all future acquisitions)

- Tier-1 heads (r_cap + r_frac + ending): trained as frozen-backbone
  probes per promoted generation (cheap, minutes); during backbone
  acquisitions they are ANCHORED (`anchor_progress`-style replay
  terms, r12 scope) or re-probed after — never silently stale.
  Acquisition promotion requires the permanent EOS battery (below).
- Tier-2 emission net: trained separately on real + Mimi-roundtripped
  audio with licence-clean data, INCLUDING negative regimes for the
  VAD head (codec hiss, breathy babble, quiet loops). FROZEN across
  phonetic acquisitions (audio-space invariant in phone space, but
  new TTS artifacts/coarticulation can drift it — a clean-ref +
  generated-audio false-alarm check joins every promotion gate).
  Retrained only when the phone inventory grows beyond its seen set;
  any retrain forces full DP/VAD recalibration and receipts pin
  (verifier_ckpt_hash, inventory_hash, dp_config_hash). Effective IPA
  frontend pinned to UPB's serving frontend (stress/tone/length
  diacritics included) or mismatches become false omissions.
  Tier-1 heads: detached post-acquisition re-probing preferred over
  anchoring during 500-step forks (no unablated loss on z_cond
  geometry); low-resource languages where r_cap lacked probe data
  AND oov_frac>0.25 are flagged extrapolating, never pooled silently.
  Track-C composed targets run Tier-2 diagnostic-only (never
  authoritative) so a closed-inventory verifier cannot kill
  zero-shot composition probes. DP hyperparameters (kappa_skip etc.)
  calibrated on refs, gated on worst-language dev floors.
- No per-language thresholds: all controller constants are global
  (fractions of phones/seconds), calibrated on the dev partition,
  locked before held-out evaluation.
- Supervision reuse: r_cap/r_frac + DP alignment provide timestamps
  and remaining-duration estimates as by-products (rate control =
  hangover/pause-budget knobs per utterance class, not per language).

## Permanent-resolution contract (what "solved" means)

Hard guarantees (by construction): bounded frames (<= max_frames);
bounded trail for Tier-2 successes (latch + <=4f hangover);
no unlimited EOS wait; no silent success on incomplete/uncertain
content; bounded recovery attempts; correct streaming flush;
explicit termination reason on every output.
Empirical claims (measured, never guaranteed): content completeness
rate, cut/omission/repetition rates, naturalness, retention.
Release gates (torture battery, unchanged thresholds): zero caps;
zero successful trail>2s; p95 trail <0.8s; cuts <=0.5%; FAILED rate
reported with coverage floor (a controller that FAILEDs everything
fails the gate: successful-complete rate must stay >= native −2pp
on the same panel); retention intact; overhead measured (added
ms/frame + memory at serving rate).
