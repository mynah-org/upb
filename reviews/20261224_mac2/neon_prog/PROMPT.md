# Neon High consultation 2 — internal phonetic-progress mechanism for Pocket-TTS/UPB (2026-12-24)

Independent scientific review, read-only. First line MUST confirm the
END OF INPUT marker and file count. Separate MEASURED from HYPOTHESIS.
End with a verdict. Ideas-only on NeuTTS (no code/weights adoption).

## Measured situation (from included files)

- Pocket-TTS: single causal stream, phonetic prefix + Mimi latents at
  12.5 fps (80 ms/frame), no explicit cross-attention, EOS head on
  backbone. TF experiments (sec.66): EOS firing tracks CONTENT
  completion (RATE_SLOW stretches firing; TRUNC_ONLY suppresses it
  despite long silence); pure timer rejected. The internal variable
  carrying the content plan is NOT isolated.
- D4: terminal-prefix attention patterns are content-aligned but
  causal single/few-head ablation gives no directional EOS control;
  384-head scan shows broadly distributed signal (top16 = 16% of
  score). Distributed probes/patching are the planned next step.
- NeuTTS Mini 1 audit: autoregressive START/DUR/END/GAP events,
  duration predicted BEFORE realization, grammar FSM + done counter
  governing EOS symbolically; word timings emitted. Its completion
  is symbolic, not acoustically verified. Licence: ideas-only.
- AVP-FSM greedy tracker was superseded (declared progress can fake
  completion). Soft-DP verifier designs exist on paper only.
- A separate scorer track (STIT) is being redesigned to measure
  coverage/omission/tail-residual from CTC posteriors; this mechanism
  track must NOT depend on it.

## Questions

1. Critique the design space: progress probe on frozen backbone,
   parallel progress/event head (START/END/GAP or fractional),
   syllabic/lexical granularity at 80 ms frames, soft forward DP
   tracker over backbone states or Mimi latents, explicit residual-
   content state, duration prediction. Which are identifiable from
   teacher-forced data alone, and which need free-running evidence?
2. Degenerations and shortcuts: clock/VAD-integrator shortcuts,
   target leakage (probe reads the plan it should verify), duration
   prior smuggling, speaker/prosody confounds. For each candidate:
   the decisive control that would kill it.
3. Declared vs verified progress: FSM designs where the backbone
   DECLARES progress (event head) but a verifier (acoustic-latent
   based, causal, streaming) must CONFIRM before EOS can fire.
   Failure modes: deadlock, false-complete via verifier leakage,
   latency. When is declared-only (NeuTTS-style) actually safer?
4. Integrated training variants: auxiliary progress/duration loss,
   event-token interleaving, separate content/tempo representations.
   Which single variant gives the most information per GPU-hour as a
   first training experiment (matched control, retention gates)?
   What could make it unlearnable or harmful silently?
5. Relation to EOS mechanism: what evidence would show the progress
   representation and the EOS computation are the same circuit vs
   parallel readouts of one plan? (Patching/probe designs welcome.)
6. Prioritized minimal experiments for the next DGX window
   (probe screen first?), each with falsifier and rough cost.
   Budget context: 214.7/380 GPU-h used.

Files follow. END OF INPUT is the last line.
