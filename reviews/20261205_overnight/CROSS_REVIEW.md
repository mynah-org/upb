# Coordinator cross-review of the overnight review (5 December 2026, morning)

- **Reviewed:** `out/OVERNIGHT_REVIEW.md`, `A20_REPRESENTATION.md`, `FAILURE_AUDIT.md` + `SAFEGUARDS.tsv`,
  `WEEKEND_PLAN.md` + `WEEKEND_QUEUE.tsv`.
- **Reviewer:** gpt-6.2-sol, xhigh, network off, ≈640 MB text / code / metadata snapshot.
- **Rule:** recorded preregistered verdicts are unchanged. Nothing in the review is dropped silently.

**Spot-checked against the raw records before acceptance**
- **F18:** B40-pregen. Both host sub-generations (`targeted600/h1`, `b30m600/h1`) are `INCOMPLETE`, `records 0`,
  `stopped: generation budget reached`, while the parent wrote `COMPLETE`. Confirmed.
- **B20A:** `train_rows` 5,657 (Tamil) vs 5,346 (replay control). The "equal rows" design was not realised. Confirmed.

## Corrections accepted (they change the readings)

1. **B20A** stays INCONCLUSIVE.
   - The ɻ restoration is large and robust: R−S1 +.828 [.712, .944]; R−replay +.841. But equal effective rows were
     not realised (CONTRADICTED), and the effect cannot be separated from target-domain / prompt exposure.
   - B11 + realigned CPE heads the *interface challenger* list. The B11 table stays the Tamil anchor; neither is an
     integrated alpha.
   - Settling non-inferiority needs about 130 independent ɻ clusters, paired by token / utterance / prompt / seed,
     with speaker clustering.
2. **A31 lead:** INCONCLUSIVE for any acoustic gain.
   - The seed-matched neutral moved .010 → .038.
   - The identity layout also changes prompt length, layout, positions and projection together.
   - The lead is compatible with a general competence change.
3. **B30 targeted ɻ PASS: CONTRADICTED.** Complete-case +.011 becomes −.051 all-item, so it is
   denominator-sensitive.
4. **B30-REP "same per-cell verdicts": CONTRADICTED.** ʈ is FAIL in B30M but INCONCLUSIVE in REP. The replication
   wording is unmet; the global FAIL stands.
5. **B30U:** the first seed-2 trigger was taken on a corrupted readout (F06). The corrected values give the same
   decision, but the decision-input defect stays on record.
6. **B40 / F18:** the speculative pre-generation is not a valid cache for host endpoints (0 / 208 clips). It was not
   used for any decision. It must never be reused.
7. **G2PMT**
   - am and sw harm vs OLD are SUPPORTED (sw +.062, .001 above the INFERIOR cutoff); yo CER is INCONCLUSIVE.
   - The test measures the *combined* continue-and-serve migration: NEW also serves with its own labels.
   - A checkpoint × inference-label crossover is needed to separate training from serving.
   - The speaker-similarity CPU summary keeps only the last seed per language and cannot support paired claims.
   - Duration metric v2 (validated speech span) would turn the overall result into INCONCLUSIVE. Proposed as a new
     version; the v1 FAIL stands.
8. **CC2 vs N15:** the training seeds differ (20261202 vs 20261201). The recovered screen does not qualify CC2.
9. **C-MERGE A2:** the tolerance was chosen after seeing the mismatch. Confirm it on fresh matched controls.
10. **Dev decision code** conflates "non-inferiority not shown" with "loss".
    - Adopted as a prospective **gate rule v2**, not retroactive. A cell is NI only if both denominators give lower
      Δd ≥ −.10 and upper ΔFA ≤ .10. A *material loss* requires both upper Δd < −.10 or both lower ΔFA > .10. Any
      drop with upper Δd < 0 is reported separately. Everything else is INCONCLUSIVE.
    - Under v2, these losses survive:
      - the Mixed23-start B30 Kabyle q / ðˤ losses;
      - DEVX c1_75 q / zˤ;
      - DEVX B30M q.
11. **B30U-S** is an exploratory start choice, honestly declared. Selection bias remains, so it cannot authorise hold
    selection. Next: freeze one primary checkpoint (seed 1) *before* any fresh data, then compare on fresh Tamil and
    Kabyle panels.
12. **Repetition cues:** prioritisation only (51 / 60 synthetic, one known natural family). Gate-grade calibration
    needs blinded labelled real events.

## Disagreements and adjustments

1. **Listening as a blocking dependency.**
   - The queue puts `B-LISTEN` first and gates eight GPU items on a "two-listener annotation contract".
   - The owner's standing directive limits listening to 8–12 high-information comparisons. Languages the owner
     understands come first; for the others, only perceptible defects. There is one listener, not two.
   - Adjusted:
     - automated triage selects at most 12 comparisons, mostly fr / es / it / pt stress items plus the Polish item-1
       family as a defect-only check;
     - development training does **not** wait on listening;
     - listening gates only promotion (hold / integrated alpha).
2. **Fresh Tamil panel (A-B20-NI, B-SHARED-NI) is a data prerequisite Sol does not resolve.** Only one disjoint Tamil
   speaker exists.
   - These rows are BLOCKED until a speaker-disjoint Tamil evaluation set with ɻ / ɭ carriers is staged on CPU from
     an open-licence source, with licence recorded per source.
   - Until then, B20A and B30U-S remain development leads. Kabyle can proceed on DEVX-style fresh speakers.
3. **A30-BRIDGE** (unit → native-embedding centroid bridge, ≤300 bridge updates) is new code, not a reuse.
   - Accepted as the first A30 step, but it needs a CPU design + smoke before any GPU and must stay bounded: one
     night's reservation.
   - If it fails its own preservation gate it becomes BLOCKED, not a rescue project.
   - The s4 2×2 is registered as a separate experiment.
4. **Safeguards: 18 proposed; implement a minimal set first.** Proposed for before the next GPU block:
   - **F01 / F18:** a completion check based on the artifact manifest (expected keys, child status), not log lines.
   - **F02 / F09:** readiness passed by producer run ID + digest; explicit allow-lists in `wk_wait.sh`.
   - **F03:** destination preflight (`sha256sum -c`, path resolution, loader smoke) in the existing STIT preflight.
   - **F06 / F17:** frozen decision-rule JSON plus input-identity assertions in readouts.
   - **F10 / F11:** watchdog fixes (my code). Applied now:
     - side lane;
     - dispatcher-consistent admission;
     - telemetry errors ≠ idle;
     - timeouts.
   - **F12:** a queue write lock (flock).

   Each comes with a fault-injection case in `smoke/qtest`. F04, F05, F07, F08 and F13–F16 follow incrementally.

## Plan adopted (pending the owner's GO), with machine mapping

**CPU now (no GPU)**
- Minimal safeguard set + fault-injection tests.
- Tamil fresh-panel staging (open licences).
- A20P-v1 preregistration.
- G2P-CROSS preregistration.
- B10 driver on worker A.
- Listening shortlist (≤12).

**Night block N1**
- **Worker A (≈495 min reserved):**
  1. A20P-v1 (30): the decisive piece-level intervention on existing weights.
  2. B10-POLICY (55).
  3. A20H-v1 (90): hybrid segment + modifier, gated on A20P controls working.
  4. A30-BRIDGE (85).
  5. A-PILOT-SENTINEL (160): 12-donor pilot sentinel on Mixed23. Needs donor data staged first; otherwise BLOCKED.
- **Worker B (≈485 min):**
  1. B-LAYER-MERGE (65): zero-update layer-selective vs scalar merge.
  2. B-CONFLICT-600 (120): gradient-conflict-aware vs ordinary 600 steps from sum11.
  3. G2P-CROSS (80).
  4. B-SHARED-NI (120): only when the fresh Tamil panel exists; Kabyle-only otherwise, labelled as such.
  5. B-TEACHER-QUAL (100).

**Later:** A30-2X2, B-DISTILL, A-HYBRID-REPL, A-VOICE-TWIN, B-G2P-REPAIR, B-SHARED-DOSE, A-PILOT-REPL,
B-INTEGRATED-HOLD, all as conditioned in `WEEKEND_QUEUE.tsv`.
