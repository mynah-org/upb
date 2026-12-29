# Tracks B/C/D/E design synthesis (2026-12-29, post-Helium + upstream2)

Inputs: Helium XHigh architectural review (review2/), upstream2 audit
(timestamped fork + issue #66 + newest upstream trainer), M0 pilot
negative (S74-24), frame-124 cliff diagnosis, Track-A replay/smoke,
fixed-Tv CTC floor. This is a design receipt, not results.

## Track B — timestamps / monotonic tracking

Fork evidence (upstream2): pocket-tts-timestamped (MIT, byte-identical
code licence to upstream) is a **causal read-only attention readout**:
per-checkpoint search over 2–5 candidate heads, softmax restricted to
text keys, monotone FSM gated by decoded-audio voicing RMS (−60 dB),
zero added parameters. It reports *attended* word spans; its own README
states attended ≠ pronounced. No CFG in its serving path.

UPB adaptation requirements if adopted as diagnostic: capture site must
be the cond row (fork captures its single row — with CFG=2 the guided
combination mixes cond/null attention; cursor must use cond-row
attention, mirroring the factorial capture), segment→unit mapping for
compositional IPA (fork assumes wordpiece words), per-checkpoint head
search over UPB's 24 layers/8 heads, voicing gate from Track-A decoded
RMS (already built). Prerequisites: S0 gate (iii) in-situ (entries
queued: SA-N28-GATE3SDPA/EAGER) — until it passes, all attention
readouts stay PROVISIONAL.

Role assigned: **measurement instrument** (online wasted-trail and
progress telemetry), never a completeness proof. Falsifier for any
cursor-based stop: cursor-complete items whose wav CTC floor shows
missing tail phones above the native-EOS baseline rate.

## Track C — explicit temporal architecture (shootout candidate C2)

Helium's preferred trained alternative: **z_cond-driven monotonic
progress/event supervision** — auxiliary heads on the conditioned
backbone state predicting (i) remaining-content fraction / next
boundary events at syllable-word hierarchy (12.5 fps cannot localize
every phoneme; predict syllable-scale progress + word boundaries),
(ii) a factorized acoustic-ending signal. Trained jointly with the
ordinary flow+EOS losses on a D1-clean parent (below), so serving uses
the same backbone with two tiny linear/MLP heads (precedent: out_eos
itself is one linear row). NeuTTS spoken/silent event FSMs are
ideas-only (Open License 1.1; symbolic completion ≠ acoustic
realisation — the acoustic-ending head is the correction).

Smallest informative test (matched shootout, pre-register before runs):
same parent + data + steps; arms = plain (D1-clean EOS) vs +progress
heads (B2/C2). Endpoints: battery served metrics with the Track-A
controller OFF (mechanism effect isolated), then ON. Kill criteria:
progress-head AUC on held-out free-running captures ≤ clock/duration
baselines, or shootout shows no paired trail improvement.

## Track D — M1 on-manifold (demoted, refined)

Pilot lesson: teacher-forced logit-formulation changes (guided BCE,
weight ×2) do not move tails; eos_null did not drift. M1 remains the
only track that attacks the TF→free-running distribution shift
directly, but Helium+upstream2 reshape it: upstream RL (Gaussian-Z
GRPO, ReFL) freezes flow_net+out_eos and optimises the *backbone
trajectory* with free-running rollouts and externally measured rewards
— i.e., the field's chosen lever is trajectory-level, not head-level.
UPB M1 v2 design: frozen-head minimal adaptation — LoRA-scale backbone
adaptation (or last-blocks) trained on **self-generated trajectories
labeled by independent evidence** (STIT bounds + CTC floor + duration
ratios, never the model's own EOS): triples of (silence-tail segments
to suppress, genuine endings to preserve, pause interiors to keep).
Controls: identical steps/data order vs plain continuation; endpoints
on the permanent battery + torture slices. This starts only after the
C2 shootout, because C2 is cheaper and more interpretable; M1 is the
fallback if progress supervision cannot be learned from TF states.

## Track E — training-time prevention (applies to every future arm)

1. **D1 target-end truth everywhere**: every pool (replay, donors)
   trimmed so trailing silence ≤ 0.25 s at the encoded end, verified
   per row at build (prior SEQTRIM evidence: trimming alone did not
   fix tails — necessary hygiene, not a cure).
2. **Duration-prior awareness**: the 10 s bailout cliff shows the
   backbone carries an inherited clip-length prior; long-form (>12 s)
   replay exposure with genuine endings is the counterweight — the
   torture `long10` slice measures survival per acquisition.
3. **Permanent regression**: every acquisition candidate runs the
   permanent battery (raw + served) before promotion; a candidate that
   regresses served trail>2s or caps beyond CI is not promoted
   regardless of phonetic gains (existing gate discipline, now with
   the EOS metrics as first-class columns).
4. Survival test: the chosen EOS mechanism (controller and/or C2/M1)
   must pass the battery after **two** subsequent phonetic
   acquisitions before release-candidate status.

## Ordering (adopted)

Controller validation (CTRL94 readout) → S0 gate (iii) → D1-clean
parent + C2/B2 shootout design/pre-register → M1 v2 only if shootout
fails → torture-battery candidate evaluation → two-acquisition
survival → release candidate staging. No HF publication without owner GO.
