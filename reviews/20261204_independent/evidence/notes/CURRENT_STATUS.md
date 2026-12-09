# UPB — Current status (2026-12-04, ≈10:45 UTC)

Sources:
- the two independent reviews (`reviews/20261204/sol/`, `reviews/20261204/opus/`);
- the coordinator cross-review (`reviews/20261204/CROSS_REVIEW.md`);
- results read after the snapshot (H1KV, R4x).

All numbers come from the phone recogniser (calibrated for cs de en es fr it only) or from hidden-state probes
validated on their own language. **Nothing has been listened to.** One seed unless stated.

Path prefixes: `EA/` = worker A `~/fable-upb-staging/regression/night/`; `EB/` = worker B, same path.
Local mirror: `~/upb-codex-review/evidence/`.

## Immutable

- Mixed23: hf_v3, sha 08d0698a…
- UPB-23 seed1 / seed2: `checkpoints/20261201/bundles/`
- No public release since 2 Dec. No published weights changed.

## What works (scientific results)

| result | evidence | scope / caveat |
|---|---|---|
| **Feature encoder reaches phones withheld from its own training**: ɡ .856 vs shuffled .017 (teacher .873); ʒ gap +.848; ɲ gap +.524, growing under clean prompts | `EA/Rx_summary.txt`, `EA/R2g_strict_holdout_g.txt` | composition over capabilities **the backbone already has**; nothing new |
| **UPB-23 retention claim stands under clean prompts**: Δ +.001 [−.008, +.011] seed1, −.005 [−.011, +.001] seed2, n 395 | `EA/Rx_summary.txt` | pooled relative PER in 6 calibrated languages only |
| **Matched clean encoder retrain**: clean − overlap control −.005 [−.013, +.004] → keep UPB-23 | `EA/E4b_clean_vs_ovlctl.txt` | the clean builder lost hours (rw −74 %) |
| **Tamil acquisition** (B9-ta3 lora1500): ɻ .10 → .81, ɖ .61 → .93, ʈ .65 → .88; replay-only stays at base | `EB/acquisition_costs.txt`, `EB/probes_B9-…json` | Tamil probes; ɳ has no valid probe; novel ɻ thin |
| **Kabyle acquisition** (K1 lora4000): ħ .37 → .98, q .16 → .72, zˤ .16 → .95, ðˤ .06 → .95 | `EB/adapt_gate_K1-…txt`, `EA/KR4_kab_realign.txt` | K1 FAILS twin (h judged ħ .40 → .63) |
| **Selective control** (KC margin recipe): h judged ħ .062 at 4000, −.33 [−.48, −.19]; KC-1500 passes every twin cell | `EB/adapt_gate_KC-kab1c-twin-eval-…txt` | overall INCONCLUSIVE: replay length −8.8 % at 4000, medial ð +.062 |
| **Access ≠ acquisition**: on the adapted backbone the released encoder gives ðˤ .00 / zˤ .00; the realigned encoder (KR2) gives .96 / .96; replay realignment does not | `EA/KR4_kab_realign.txt` | the realignment rows contained the tested phones, so this is **not** composition (Q5 open) |
| **Prompt contract**: defective self-prompt replay explained most Tamil damage (+.225 → +.007 replay-only content) | `EB/adapt_gate_B3-…`, `EB/adapt_gate_B9-…` | **only one cause**: corrected replay-only still FAILS empties (Tamil 1500 +.106; Kabyle 4000 +.132) and content (Kabyle 4000 +.068) |
| **Generation menu**: tv3 first-phone bad .516/.419 → .210/.161 (M23/S1); refit-2 head long trail → 0 | `EA/a9_guidance_joint.txt`, `EA/a8_confirm_short.txt` | refit leaves 3–5 % empties on short items under some rules; echo non-inferiority unproven |
| **Costs**: Kabyle adapter 1,746 trainer GPU-s; Tamil 1500 steps 712 s; encoder realignment ~16 min | `EB/acquisition_costs.txt` | — |

## Deployment-gate results (not scientific claims)

- PASS on G9, GK1, PX-kab and PX-k1 preserve gates means no content damage was detected in 6 languages. Every one
  carries **5c original-language contrasts NOT_MEASURED** and a leakage lower bound.
- The full adaptation gate has not passed for any acquisition candidate:
  - KC: INCONCLUSIVE.
  - B11 Tamil: INCONCLUSIVE (empties).
  - K1: FAIL.
  - PX extended full gates: pending on worker B.

## Unresolved (ordered by value for the universal-backbone goal)

1. **Reuse — update ≈11:05 UTC (U1 H1KV-x, 96 pairs, pre-registered): V1 SUPPORTED.** The acquired q / zˤ appear in
   host sentences mainly under a Kabyle voice prompt: candidate d .146 → .417; DID vs floor +.313 [.182, .442]; new-pairs
   replication +.397. The capability is voice-gated inside the adapted backbone. Speaker identity vs prompt accent: U2 pending.
   Earlier text kept below for history.
   **Reuse (11:45 reading).** H1: host q|k d .10, zˤ|z .21, against .72 / .87 in Kabyle. The 2×2 shows that the voice prompt
   carries the binding, not the tag, and that the binding sits in the adapted backbone (table = encoder).
   - H1KV floor control: the candidate's voice effect minus the floor's is +.184 [−.026, .385], INCONCLUSIVE by the
     pre-registered rule.
   - The floor's own d does not move with the voice, but its hits AND false alarms do. The probes are biased by a
     Kabyle voice, and their sensitivity on non-Kabyle voices is unvalidated.
2. **Composition to features never active** (Q5 held-out emphatic). Not run.
3. **Phonetic variety vs language count.** Stated, never tested. No atlas layers 1/3, no set-cover, no matched
   comparison.
4. **Replay-only damage on corrected rows** (completeness, and content at 4000). The mechanism is unknown.
5. **Post-adaptation EOS.** The Tamil head refit is fitted (TAE2) but not yet evaluated. Its PX evaluation runs on
   worker B.
6. **Cumulative acquisition** (CUM3). Conditional on the PX selectors; not run.
7. **Original-language contrast preservation** (5c). Never measured.
8. **No instrument** for tone, clicks, ejectives, implosives, length, aspiration or phonation on generated speech.
9. **No listening anywhere.**

## Integrated candidates

None. Every improvement is a separate research artifact. See `INTEGRATION_PLAN.md`.

## Machines (≈10:45 UTC)

- **Worker A**: H1KV done; lane 2 done (R4x, Rx9). Both lanes are idle and ready for the universal track.
- **Worker B**:
  - PX-ta-eval is running.
  - Next: PX probes, the three full gates and the selectors.
  - Then CUM3, only if both selectors PASS.
  - TAE-fit / eval / gate are stale PENDING entries, superseded by TAE2 + PX.
