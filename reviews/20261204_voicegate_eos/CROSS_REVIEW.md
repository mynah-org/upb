# Coordinator cross-review of the Sol co-review on voice gating and EOS (2026-12-04 ≈12:45 UTC)

- Review: `out/COREVIEW.md` and `out/EXPERIMENTS.tsv` (Codex gpt-6.2-sol, xhigh, network off).
- Input: the incremental snapshot in `evidence/` and the open questions in `PROMPT.md`.

## Agreements, already reflected in running work

- **Voice gating and its controls.** The prompt effect H1KV-x measures is specific to acquisition and carried by the
  probe, and it is graded rather than a switch. The floor's simultaneous rise in hits and false alarms is a clue to
  follow. U6 weakens the "the detector recognises Kabyle voices" explanation, but it does not validate positives on
  European host voices or on synthesised speech. Keep reporting the DID against the floor, with hit and false alarm
  separately.
- **V2 activation interchange.** It equals the voice-invariance agent's diagnostic. The co-review's refinements were
  forwarded: reciprocal swaps, voice K/V before text K/V, restoring base adapter blocks.
- **E2 multilingual / constrained / guidance-aware EOS calibration.** It partly equals the EOS agent's R and F arms.
  Residual and guidance-aware variants are queued as follow-ups if R / F do not resolve the issue.

## Corrections accepted

1. **Table ≈ encoder overstates the evidence.** The DID between them is −.094 [−.213, +.022], so equivalence is not
   established. Read both routes.
2. **TAE2 fit composition.** The "Tamil-only" description was wrong (the EOS agent counted 108 of 171 non-Tamil fit
   items). The co-review adds that the final accepted fit census is not in the snapshot. What is measured is the
   failure of that evaluated refit, not a claim about why it failed.
3. **The Tamil narrative overcounts two-word recoveries.** The verdict file shows 4/4 two-word and 1/4 isolated-word
   recoveries.
4. **U7 design, corrections forwarded to the U7 agent before any GPU time:**
   - a shared 1.5 h Kabyle core;
   - q|k as the single deciding contrast;
   - realised batch exposure matched, not pool inventories;
   - a sentinel screen (V6) before the full run;
   - the primary endpoint is the unseen-voice q|k d against the best single-donor arm;
   - an optional A2 variant with the Arabic q slots replaced by plain material.

## Not executable now (recorded as data / evaluator debt, not dropped)

- **V1 same-speaker bilingual prompt crossover.** It needs bilingual Kabyle + host recordings and native blind
  listening. Closest available proxies:
  - U2 (prompt content scramble);
  - an Arabic-voice prompt condition inside U7;
  - the H1KV-x listening pack the voice-invariance agent is preparing.

  A partial V1 is possible if any Common Voice Arabic speaker also recorded in a host language. Check for this on CPU
  (CV client ids across locales are not linkable, so this is probably impossible).

## Execution order (by information per GPU-hour)

1. Read U2 / U3 as they land.
2. V2, then V0, on worker A, through the voice-invariance agent.
3. The EOS F / R / RF arms and the KC shortening decomposition on worker B lane 2 / main lane.
4. The U7 sentinel (V6).
5. V3 / V4 training arms, only after the V2 localisation.
6. V5 / V7 later, after U3.
7. E3 only if head-level repairs fail.
