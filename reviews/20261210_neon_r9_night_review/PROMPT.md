# Independent review request — UPB campaign R9, night of 2026-12-09 → 2026-12-10

You are an independent research reviewer. You reviewed this project on 2026-12-06 and on 2026-12-09
(`upb/PREVIOUS_NEON_REVIEW_20261209.md`; our check of it: `upb/VERIFICATION_OF_20261209_REVIEW.md`). Overnight the
campaign ran the experiments below. We want a critical review of what FAILED or stayed unresolved, of defects in
our training and evaluation, and concrete proposals to fix them. Do not confirm our conclusions out of politeness:
where the evidence does not support a statement in our records, say so and cite file and line.

This directory is a read-only bundle. Read files; do not run, modify or create anything; do not use the network.

## Goal of the project
One shared acoustic backbone (a 24-layer flow-matching TTS transformer over codec latents, conditioned on a
universal phonetic representation "UPB" instead of text) with: reusable phonetic capabilities across languages,
compositional generalisation (a new phone from known features), voice independence (a capability acquired from
one donor's voices usable in other voices / languages), and minimal inference overhead.

## What is here
- `upb/ACQ_READOUT.md` — Kabyle capability-acquisition screen (arms P, A0, A1, A2, A2K, A3, A2X, A4, A2L dose
  2K/4K, on a flat and on a hybrid encoder parent). Read the dated sections at the end first.
- `upb/EOS_INVESTIGATION.md` — end-of-speech / frame-cap investigation, sections 1–17 (seed-locked stop frames,
  causal noise intervention, text × prompt factorial, trimmed-target retraining W2T, deletion audit, a withdrawn
  verdict in section 17).
- `upb/WAVE2_READOUT.md` — matched foundation arms (flat_v2, hybrid_v3, shuffled, atomic), Xhosa-balanced
  control W2B, independent ASR content check.
- `upb/WAVE1_READOUT.md`, `RECOVERY_READOUT.md`, `NEON_VERIFICATION.md`, `NEXT_20261209_campaign_R9.md` (campaign
  log; its last entries are older than the readouts), `STIT_CAPABILITY_MATRIX.md`, `GIT_LOG_TODAY.txt`.
- `code/upbn` — model and trainers (`train.py`, `acquire.py` = acquisition trainer with twin margin and
  cross-voice invariance terms, `train_repa.py` = training-only phonetic grounding).
- `code/experiments_r9` — experiment, evaluation, queue and analysis scripts (`acq/`, `eos/`, `listening/`).
- `stit/` — the evaluation toolkit (phone-recogniser backends, calibration cells, new `continuation` module).

## Overnight outcome as we read it (challenge every line)
Confirmed or strongly supported: (a) one noise draw at the frame before the stop is necessary and sufficient
for stopping once content is complete; (b) the behaviour is introduced by our training, the original parent does
not have it; (c) retraining on targets with trimmed trailing silence removes caps (58/240 → 7/240 Yoruba over
eight noise streams) at unchanged PER and unchanged deletion rates; (d) Kabyle acquisition is dose dependent
(q|k .17 → .62 hybrid, .07 → .54 flat from 1K to 4K steps).
Single-seed screening only: all Kabyle arm comparisons.
Negative: (e) no encoder advantage (flat = hybrid = atomic on PER; equal acquisition at matched dose);
(f) composition arm A2X: ðˤ not built from ð + emphatic modifier (flat below parent, hybrid 3 → 7 of 30 tokens);
(g) the cross-voice invariance term (A3, A4) destroys acquisition and gives zero host reuse; host-voice /
host-language reuse of q is zero in every arm; (h) the twin-margin gain on the flat parent is not reproduced on
the hybrid; (i) five-fold Xhosa exposure does not improve Xhosa; (j) replay-only fine-tuning (A0) already loses
Swahili / Xhosa as much as the 4K acquisition arm.
Incomplete: REPA arms (training now), voice-prompt intervention, post-content temperature diagnostic, factorial
stages 2–3, shuffled-control final readouts, corrected twin-margin repeats.

## What we ask
1. **Failures (e)–(j)**: for each, is the negative result valid, or is it an artefact of the recipe, the code or
   the evaluation? Read `code/upbn/acquire.py` and the encoder / schema code and look for implementation defects
   that would make the hybrid encoder, the compositional modifiers, the twin margin or the invariance term fail
   for trivial reasons (gradient not reaching the feature embeddings, modifier features summed in a way that
   cannot compose, loss terms on the wrong tensors, detach / stop-gradient mistakes, scale mismatch between loss
   terms, trainable-scope masks, EMA vs raw weights, RNG handling, replay sampling by language).
2. **Compositionality**: why would ðˤ not be composed from ð + ˤ when zˤ / sˤ are in the data? What architecture
   or training changes would make composition likely (factorised feature embeddings, feature dropout, auxiliary
   feature-prediction heads, held-out-combination curriculum, ...), and what is the cheapest decisive test?
3. **Voice independence**: host reuse is zero everywhere and the invariance term hurts. Diagnose from the code
   and data design. Is the host readout itself valid? What mechanism would you try instead, given that the
   frame-cap study shows the voice prompt (level, leading silence) also controls stopping?
4. **Retention**: replay-only already degrades Swahili / Xhosa. Find the cause in the replay sampler / optimiser /
   scope code and propose the fix.
5. **End of speech**: is W2T (trimmed targets) a sound fix or does it hide the problem? What is still unverified
   (Yoruba content completeness, prompt-level dependence, premature stops), and what should the prompt and
   temperature interventions be read for?
6. **REPA / phonetic grounding**: review `train_repa.py` after the fixes; what readout would make the REPA arms
   decisive rather than another tie on aggregate PER?
7. **Evaluation defects**: anything in our probes / calibration cells / deletion audit / single-seed tables that
   would change a verdict; statistical power of the Kabyle cells (token counts are in the tables).
8. **Known unsolved problems**: Xhosa content loss at cfg 1 (29 % phones deleted in both models), cfg 1 vs cfg 2
   gap, q below real level, high plain-twin false alarms on ħ|h. Causes and cheapest tests.
9. **Process and resources**: five lanes share each GPU and three evaluations hit time limits. What would you cut,
   and what would you run in the next 24 GPU-hours on two machines, in order?

## Output
One Markdown report: executive verdict (10 lines); then numbered findings ordered by severity, each with evidence
(file:line), confidence, and a concrete action. Separate clearly: ERRORS (we are wrong), CODE DEFECTS (with the
exact lines), RISKS (unproven), AGREEMENTS, NEW IDEAS. End with a prioritised experiment list for 24 hours, each
with its hypothesis, control, and the result that would falsify it.
