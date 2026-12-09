# Coordinator cross-review of the independent experiment audit (4 December 2026, night)

- **Reviewed:** `out/INDEPENDENT_EXPERIMENT_AUDIT.md` and `out/NEXT_TRAINING_PLAN.md`.
- **Reviewer:** gpt-6.2-sol, xhigh, network off, ≈600 MB raw-evidence snapshot.
- **Rule:** nothing in the audit is dropped silently.
- **Reviewer's procedural note:** it says it used scratch files outside `out/` during recomputation and removed them.
  It made no model, queue or repository changes.

## Corrections accepted (they change the campaign's readings)

1. **VI-B CC "SUCCESS" is over-stated.** It met the amended ratio rule against RS. Absolute endpoints:
   - CC host d .204 equals VD .204.
   - CC vs K1 host +.071 [−.020, .161].
   - The Kabyle-voice d fell to .214, so the voice gap closed partly by losing donor-voice competence.
   - In-language zˤ is about 70 % of K1.

   New reading: voice invariance is INCONCLUSIVE. VD and CC are research controls. A voice-independent claim needs an
   absolute donor-competence floor. My afternoon summary ("CC reaches success") is retracted.
2. **FZ2** (the VI-A-localised band frozen) has no host win: +.010 vs K1. The shipped VI-B summary omitted FZ2. This
   negative concerns one freezing implementation; it does not show that gating is absent at those layers.
3. **V-NAT.** "Target-phone presence does not matter" is too strong. The data lack a large positive effect of these
   particular Q windows. Equivalence, acoustic phone absence and accent vs speaker are INCONCLUSIVE.
4. **P-DOSE.** The "saturating" shape label is wrong: the probe response is still rising at 1.25.
   - The sham also lowers adjacent-vowel F2 by −49 Hz, so the acoustic identity is INCONCLUSIVE.
   - Selective movement of the probe response is SUPPORTED.
   - The edit stays out of the default candidate.
5. **C-MERGE parity.** Only 1 of 24 parity checks differed: one Tamil twin, max |Δsample| 7.9e-4. The preregistered
   exact-parity rule correctly made it INCONCLUSIVE.
   - Descriptive retention: q Δd −.041, ðˤ −.054. Tamil ɻ is sensitive to the missing-data treatment.
   - Action changed: localise the one discrepant key and verify repeat-run tolerance, instead of regenerating all
     comparators blindly. The historical verdict stands.
6. **Frontend v2 routing debt:**
   - `a«b»` becomes `ab` (embedded quotes are deleted before splitting);
   - `123` emits nothing;
   - the standalone wrapper drops empty outputs, losing word alignment.

   These must be fixed and added to the orthography suite before any v2-trained model is blessed. They do not affect
   the micro-train eval set: 232 / 232 items map, 0 exclusions.
7. **Preserve gate scope.** The frozen gate pools replay rows across up to 15 flagged languages, wider than the six
   calibrated content cells. Keep the frozen verdict as the release rule, and also publish a calibrated-only
   sensitivity with both denominators.
8. **KR5:** Italian +.050 [.004, .117] in a thin stratum. Replay-only realignment preservation was never run.

## Agreements

- **Tamil B11 lora4000 + F (six-frame EOS floor)** passes its frozen gate and harness: 0 short outputs, 99.4 % parity
  on long outputs, content −.0195.
  - It becomes the internal alpha listening / serving-parity candidate. It is a Tamil-specific stop-policy repair.
  - It is NOT promoted: listening, calibrated endpoint checks, the 7 divergent long pairs and serving-path parity come
    first.
- **Replay-only F arms fail parity** (83 % / 75 %); R / RF fail content. These are narrow negatives on those
  implementations.
- **U7S2 GO** reports donor competence under its own rule. It does not retroactively unlock the original U7. The U7G
  full trainings ran under the coordinator decision recorded at 16:20 UTC. Report them under that lineage.
- **Earlier proposals reconciled**, none discarded:
  - re-keying is INCONCLUSIVE (implementation debt);
  - guidance distillation is SUPPORTED only on calibrated cells;
  - cumulative work is INCONCLUSIVE.
- **Donor staging for objective B:**
  - 4 anchors: Arabic, Kabyle, Tamil, Hindi;
  - +7: Amharic, Georgian, Hausa, Shona, Zulu, Xhosa, Yoruba;
  - +4: Mandarin, Luganda, Italian, Czech;
  - each entry is evidence-gated.
- **The English-init × interface pilot** is a separate mechanism and does not wait for U7.

## Plan adopted, with machine mapping

**Tonight**
- U7G readout (DGX2 main, running).
- Internal alpha listening pack from saved outputs (CPU first): Mixed23 / UPB-23 / B11 + F.
- E-ANN sampling pack (CPU; annotators are an owner decision).

**Queued follow-ups, kept but adjusted per the audit**
- P-DOSE replication (zˤ, Tamil): matches audit item 7 (fresh dose replication).
- CC seed 2 + encoder path: kept as a replication. It is read with an absolute donor floor and against VD and a
  steps-matched neutral arm.
- C-MERGE: localise the single parity key first.
- G2P OLD / NEW micro-train (DGX2 main after U7): matches plan item 5. The routing fixes go in before any v2 model is
  blessed.

**Weekend** (needs the follow-up Sol review after the results)
- Alpha policy factorial (item 4).
- KC timing and F parity (item 6).
- Prompt bottleneck with separate speaker and phone paths (item 8).

**After the weekend**
- Held-out conjunction (10).
- Donor composition with matched twins / channel (11).
- English-init two-parent pilot (12).
- Joint vs routed cumulative (13).

## Disagreements

None of substance. I accept the frozen-gate scope critique without changing gates: the calibrated-only sensitivity is
added, and the frozen rule still decides.
