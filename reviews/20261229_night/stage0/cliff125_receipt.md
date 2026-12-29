# Frame-124 (10.00 s) EOS cliff — diagnosis (2026-12-29, CPU on existing artifacts)

Helium XHigh review (review2/) flagged the unexplained hard discontinuity:
6/18 factorial items stop at exactly generated frame 124 with both-branch
logit jumps of +5..+13 in one frame. Diagnosis on existing captures:

- Layouts of the 6 items differ (prefix totals 79–102; stop totals
  204–227) → not a fixed total-length window. No 125-frame chunking in
  the generation loop (per-frame); flow transformer has no finite
  context window in this configuration (mimi context=250 is codec-side).
- yo__2150 passes frame 124 flat (eos −5.4..−6.4 at 118–131) and stops
  at 342 → not a hard window/clock eviction.
- Waveform RMS (80 ms frames) on the 6 items' wavs: 5/6 have 5.8–7.3 s
  of silence before the jump (en__1819 is the exception: speech fills
  to ~9.8 s). Battery-wide (pilot gens): trace_len==125 items have
  STIT trail_s median 6.0–6.5 s vs 0.43–0.48 s for all other lengths.
- Latent L2 norm stays HIGH (~7) through the silence: latent norm is
  not an activity signal (model silence latents are large-norm).

**Verdict: learned duration+silence bailout prior** — EOS fires at
~10 s of generated audio *when the acoustic history is already silent*
(inherited plausibly from base-model training on ≤10 s clips; UPB
replay pool itself has 30% of clips >12 s, max 20 s, so UPB fine-tuning
did not teach the prior away). It explains part of the long-tail
structure: items that miss genuine EOS drift silent until the 10 s
bailout (or beyond, yo-style, when latents stay speech-like).

Consequences: (1) the 124-stop is a *symptom-masking* mechanism —
cap rate understates completion-EOS failure; (2) a controller can
stop seconds earlier on sustained decoded-audio silence — Track A
replay quantifies this; (3) any training fix must break the
duration+silence→EOS association or teach genuine endpoint detection
before 10 s (D1 target-end truth is necessary but not sufficient:
the bailout fires on generated silence, not training targets).
