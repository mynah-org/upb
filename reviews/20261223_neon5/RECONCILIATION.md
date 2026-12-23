# Neon #5 reconciliation (2026-12-23)

Answer: `ANSWER.md` (marker confirmed). Verdicts adopted wholesale:

- Greedy AVP-FSM prototype ABANDONED as designed (not a DP; vacuous
  LLR/coverage gates; dead config; post-terminal blindness; short-phone
  starvation; blank false-advance). Prototype retained as logic-smoke
  artifact with superseded-formulation annotations in code + design
  corrigendum. No efficacy claim was or is made from it.
- Replacement formulation if built: causal soft forward DP (emit/sil
  states + term-sil + post-extra) + free-loop LLR + Bayes completion
  decision; broad-class (10-16 universal) latent scorer; nucleus/word
  cursor at 12.5 fps, landmarks at 25 fps, phones at 50 fps. Timings
  honesty tiers adopted (declared < causal-verified < post-hoc aligned).
- NeuTTS declared-DUR hybrid rejected for UPB (KV-cache OOD on
  revision; early-commitment exposure bias; symbolic blindness).
  Pure acoustic verification (no DUR tokens) is the only transferable
  direction, and only after D2/D3 gates.
- Order: calibrated autopsy + oracle EOS counterfactuals FIRST
  (R_oracle gates everything; Type1-4 taxonomy adopted verbatim);
  Tier-0 zero-param guard as mandatory control before any learned
  scorer; Tier-1 soft-DP only if Tier-0 fails and P1-2 calibrates;
  native supervision only if Type2/3 dominates with matched Arm 0.
- Overclaims 1-6 in my design doc: all confirmed, corrigendum appended.

Roadmap D0-D5 (mac_research/ROADMAP.md revision) encodes this order.
