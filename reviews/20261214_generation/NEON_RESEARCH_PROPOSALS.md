# Neon High — proactive research proposals (2026-12-14)

The prompt is in `NIGHT_NEON_RESEARCH_PROMPT.md`. Neon was asked to read the
actual onboarding and recent reports and to propose mechanisms, not just
criticise the evaluator. The response is retained here as a concise,
sanitised research record.

## Evidence levels

Neon agreed with the three-level split now recorded in
`docs/EVIDENCE_LEVELS.md`: exploration needs a reproducible script, hashes,
raw outputs and an explicit exploratory label; confirmation needs preregistered
matched controls, calibrated instruments, paired intervals and independent
review; publishable/release-quality work additionally needs independent
anchors, held-out slow/fast cells, cross-language and cross-speaker coverage,
codec-calibrated acoustics, blinded listening where relevant, and dataset
receipts.

## Mechanisms to distinguish

1. **M1 — attention Key/Value coupling and timing desynchronisation.** A
   marked segment may move the alignment cursor, so a plain `z` appears to
   shift when measured at the reference centre. Test attention mass/entropy
   and compare M000-centre, own-centre and local-peak measurements.
2. **M2 — flow conditional-mode averaging / CFG shear.** High-frequency
   frication may collapse in the flow trajectory even when the encoder state
   is stable. Tomograph teacher-forced hidden states or velocities across flow
   time and layers.
3. **M3 — nonlinear context/language warping before the backbone.** `front`,
   normalisation, language FiLM and context blocks may map an unseen feature
   toward a seen prototype. Measure geometry stage by stage and compare null
   language with controlled language inputs.
4. **M4 — slow frame-patch inventory hijacking.** The 12.5-Hz representation
   may preserve slow vowel cues but overwrite fast consonant cues under a
   prompt-conditioned inventory. Test slow/fast codec additivity and prompt
   acoustics proximity.
5. **M5 — optimisation subspace collapse.** Trained feature directions may
   collapse into a phone-prototype subspace while an untrained feature row
   remains random. Test internal displacements and overlap with trained-phone
   spans, including layer-0 routing gains.

## Cheap exploratory sequence

The recommended order is E1 dose timing/negative-control stratification, E2
teacher-forced backbone/flow tomography, E3 context-feature subspace audit,
E4 codec additivity/acoustic atlas, and E5 prompt-language leakage. E1 was
run on existing PXZS2–4 audio and is recorded separately as exploratory;
re-running it from a versioned script is in progress.

## Candidate training proposals (not authorised to run)

- **P1 — PF-Mask + XPrompt + Axis-Floor.** Mask feature groups per segment,
  decouple cross-speaker/cross-language prompts, and prevent block-disjoint
  axis/norm collapse. Compare against plain baseline, a hybrid-only control,
  and an orthogonalisation-only control. Read C1, G-phone, G-ctl, G-lang and
  G-ctx with twin and parent-preservation gates. Expected benefit is a more
  stable unseen `zˤ`-like axis without reducing trained-host performance.
- **P2 — KV-Scale.** Decouple routing Keys from phonetic Values and add fast/
  slow streams. This is a more invasive alternative and should be considered
  only if E1 plus attention tomography show alignment drift above the
  preregistered threshold.

Both are hypotheses/proposals only. Neon recommended preparing P1's matched
specification for review, not launching training before the owner gives GO.
