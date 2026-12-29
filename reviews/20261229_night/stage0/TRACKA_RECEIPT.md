# Track A zero-training inference controller — receipts (2026-12-29)

Design: streaming state machine around the existing generation loop.
Signals (all causal): per-branch EOS logits, decoded-audio RMS activity
(Mimi streaming decode in 2-frame chunks, hysteresis vs running p90),
frame count. Stop authority: silence hangover (default 12 frames = 0.96 s
of inactive decoded audio after >= 8 active frames and >= 16 frames);
native EOS remains a parallel stop; frame cap bounds everything;
non-finite latent/EOS aborts as FAILED_NUMERICAL. Every item emits
{reason, completeness, stop_frame, silence_run, active_frames} — no
silent trimming: served audio is exactly the generated prefix and the
termination reason is part of the record. Implementation:
`controller_gen.py` (fork of the parity-checked factorial loop; disabled
path bit-identical, verified 6/6 wav sha vs factorial baseline).

## Offline replay on existing battery generations (188/arm, C0 shown)

| rule | served trail>2s | trail p95 | cut rate |
|------|----------------|-----------|----------|
| native | 17.0% | 7.2 s | — |
| hangover 6f | 0.0% | 0.48 s | 9.6% |
| hangover 12f (hyst.) | 0.0% | 0.96 s | 0.53% (1/188) |
| hangover 25f | 0.0% | 2.0 s | 1.6% |
| 12f + EOS gate (>−4) | 11.2% | 6.5 s | 0.5% |

EOS-gating hurts: the broken EOS logit stays < −4 through long terminal
silences. Internal-pause distribution in generated audio: p99 = 0.8 s,
so a 0.96 s hangover sits just above natural pauses. Causal-p90 activity
misclassifies quiet babble stretches as silence (yo__2150 in-loop smoke:
stopped at frame 38 while native activity continues — a real premature
risk on babble/quiet-speech items; prompt-anchored thresholds replayed
worse on cuts). Latent→activity linear probe unreliable across item
folds (AUC 0.54–0.98) → decoded RMS is the activity signal.

## In-loop smoke (6 factorial items, D3A3000-EMA, seed 11)

OFF parity: 6/6 wav sha identical to the factorial baseline.
ON: en__1819 native_eos at 125 (genuine long speech untouched);
cs__2073 native at 22; sw__1046 controller stop 48 (native 125, ~7 s
silence → ~1 s served trail); yo__1427 stop 50 (native 125);
yo__4875 stop 74 (native 96, reference 6.0 s — matches); yo__2150
controller stop 38 (native 343 babble frames; post-stop activity exists
— premature-cut risk item, see above). Prefix audio identical to OFF
(max abs diff ≤ 9.2e-5, decode-path numerics).

## Fixed-Tv content (XLSR floor, paired vs identity, 16 items)

Permuting the voice prefix degrades content, not only timing:
PER diff shuffle +7.6pp, swap2 +5.7pp, reverse +2.3pp (recall −4.4/−4.6/
−1.2pp). Duration compression from prefix disorder is therefore NOT
evidence of temporal control — it is realization damage. (Identity PER
0.284 absolute: recogniser floor; paired diffs are the signal.)

## Status / next gate

Controller v1 (decoded RMS, causal p90, hangover 12f) is a fail-safe
boundedness layer with a measured ~0.5–2% premature-cut risk class.
Decisive validation running: CTRL94 OFF/ON paired over the 94-item
battery panel x seeds 11/29 (items SA-N28-CTRL94*-R2), readout = served
trail (STIT) + per-item cut forensics vs OFF trajectories. Adoption
requires the torture-battery protocol (`TORTURE_SPEC.md`); a latent
activity probe trained on harvested latents is the v2 activity upgrade
if cuts dominate.
