# Neon EOS review reconciliation (2026-12-21 night)

Bundle: `PROMPT.md` + 7 inlined files (23,258 bytes, marker confirmed,
file count 7). Answer: `ANSWER_raw.txt` (rc=0). Verdict: run **E6** =
combined CPU existing-dump audit (H4 probing + H2 drift + H5 covariates
+ H1 pool audit) + 0-training teacher-forced counterfactual replay on
frozen PAR & D3A3000, before any training screen.

Classification of material claims:
- CONFIRMED (measured in inlined evidence): head locus falsified (E3
  swap-null, cos 0.9999984); E5 chunk-boundary falsified for eval;
  E4 duration-weighted replay negative in tested form; TET (H1)
  untested (SS61.3 unfired, B3b PV late .360 < .40 trigger); parent
  already pathological (PT prem .156-.174, T3 .400, PV late .500);
  caps8 D3a 19/840 = 2.26% fails <=2.0% leg.
- CONFIRMED catches (fix in E6 design): (1) persistence overlap is
  1-4 items (2-4 main arms), not 3-5 -- high turnover; (2) T3_long
  denominators swing 7..16 across arms (bucket by realized duration
  confounds E1); (3) wall-clock Delta-logit bins alias post/pre-EOS
  frames (align to content end / firing instead).
- RANKING adopted as working prior: H4 (absent progress representation)
  > H2 (TF/free-running mismatch) > H5 (conditioning/duration) > H1
  (target-end quality, untested) > H6 (drift amplifier, falsified as
  root cause) > H3 (accumulation, weak standalone); H7 ceiling-
  falsified as promotion fix on current PAR; H8 (aux progress
  supervision) highest-leverage intervention IF H4 confirmed.
- Branch rules adopted: TF-clean + drift => H2 screen (latent-noise /
  short-rollout); TF-fails + no remaining-content signal => H4 ->
  H8-lite screen; L_prompt ceiling => H5 decoupling first; pool
  truncation found => H1 cleanup first. Falsifiers per family as in
  the answer SS3(c). No GPU screen before E6 diagnostics complete.
- NOT verified by Neon (by design): any number beyond the inlined
  files; GPU-h estimates are hypotheses. E6 CPU diagnostics and the
  TF counterfactual are owed locally before any training entry.
