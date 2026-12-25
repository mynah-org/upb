# Independent review request — UPB progress-representation branch decision (2026-12-25)

You are given measured results from a preregistered probe screen (M1)
on a frozen Pocket-TTS-derived backbone (D3A3000), plus a STIT
screening result. Question: which branch does the evidence support now?

Measured facts (PT 100 items + DE 100 items, TF capture, speaker-disjoint):
- Linear ridge probes on z_pre_eos and residual layers L4..L23 decode
  fractional progress on BASE (MAE 0.068-0.146) and degrade modestly
  under rate warps (collinear with Clock by construction).
- Terminal discrimination COMPLETE vs audio-side SUFFIX_SWAP /
  TARGET_MISMATCH: AUC 0.29-0.52 at every tap, false-complete
  0.89-1.00 at BASE-95% threshold. Deconfounded training
  (BASE+SLOW+PAUSE) does not restore it (AUC 0.33-0.51).
- MLP (1x128) probes: AUC <=0.628, FC >=0.89. Same failure.
- TEXT-side cells (acoustics = own GT fixed; text prefix perturbed:
  TEXT_SUFFIX_SWAP, TEXT_MISMATCH, TEXT_EXTEND): AUC 0.29-0.49,
  FC 0.94-1.00 at every tap. Hidden states track fed acoustics, not
  text-plan alignment.
- M0 (384-head attention scan): split-half Spearman 0.970, top16
  overlap 0.875 vs chance 0.042, permutation p=0.0, band shares
  near-uniform (0.23-0.28) — reliable but distributed.
- Free-running premature-stop prevalence on the same checkpoint
  class: 24-32% (PT panel). Human-oracle readout (R_oracle) pending
  owner listening; packs delivered, ratings not yet returned.

STIT ctc_completeness DEV screen (ES, 241 items, DEV-A/B split):
tail_margin AUC 0.989/0.982, extra_tail_llr 0.926/0.918,
internal_del_llr 0.550/0.582, extra_insert_llr 0.590/0.569.
tau_term feasible on DEV-A; omit/tail/insert taus infeasible.

Your prior branch matrix (neon_ind review) said: M1 fail + deconfounded
fail across all taps -> M3 (target-blind Mimi-latent soft-DP) and
conditional Level-II induction (c); close M2 patching, frozen heads (a),
narrow last-layer (b). The text-side cells were your prescribed killer
gates for (a); they also fail.

Questions:
1. Do you agree the frozen-backbone readout branch (I-a/I-c, both
   formulations) is now falsified, or is there a confounder in the
   probe/target/capture design that invalidates that reading?
   Candidates to scrutinize: uniform-rate fractional targets,
   step-tag alignment, conditional-row (batch 0) features under CFG=2,
   TF-only evaluation, suffix donor construction (same-speaker mate,
   70% word splice), terminal-score definition.
2. Branch choice: M3 soft-DP feasibility next, Level-II induction (c)
   design now (needs owner GO + its own prereg), or a different
   discriminating experiment first? Rank by information per GPU-hour.
3. What must Level-II induction (c) include to be identifiable
   (piecewise warps? text-side perturbations in training? natural
   room-tone pauses?) and what is the single most informative
   matched-control design?
4. STIT screen: does the internal_del near-chance result kill the
   deletion-leg approach, or is it a span/floor issue (2-phone
   excisions vs PER 0.122)? Word-span re-screen pending — what
   outcome would change your assessment?
5. Anything in these numbers that contradicts the §66 TF EOS
   content-coupling evidence (EOS logit tracks RATE_SLOW/TRUNC_ONLY
   counterfactuals under TF)?

Classify measured facts vs hypotheses. End with a verdict. Read-only
review; no edits, no commands.
