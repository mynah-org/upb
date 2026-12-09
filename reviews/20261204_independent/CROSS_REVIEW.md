# Coordinator cross-review of the independent Sol review (2026-12-04, afternoon)

- Review: `out/INDEPENDENT_REVIEW.md`, `out/MISSED_OPPORTUNITIES.tsv`, `out/EXPERIMENTS_NEXT.tsv`,
  `out/INTEGRATION_RECOMMENDATIONS.md` (gpt-6.2-sol, xhigh, network off).
- Snapshot: `evidence/`, include-only text/code.
- Rule: no proposal is dropped silently. Each one below is accepted, accepted with changes, deferred with a reason, or
  disputed with evidence.

## Corrections to the campaign's readings (accepted)

1. **V0 is not yet a paired result.** The rule used separated marginal intervals, and the exported summaries carry no
   token IDs. Claim scope: the column causally moves the **probe response**. Specificity is open: it might mean "exact
   ðˤ" or "broadly backed / marked", since both toggles edit every qualifying position and the encoder mixes context.
   Acoustic realisation is unverified.
   - Follow-up: a token-level transition table with item × speaker cluster bootstrap (CPU, needs per-token export),
     then P-DOSE.
2. **U2's pooled "content" effect −.042 hides opposite signs by contrast.** Scrambling *raises* the candidate's q
   response (intact − scrambled Kabyle d −.153) and *lowers* zˤ (+.135). The split is post hoc, and only 40 donor prompt
   files serve 96 pairs.
   - New reading: the prompt cue may be contrast-specific. No single "voice identity" mechanism is assumed. q vs zˤ
     becomes the falsifier in V-NAT.
3. **The amended U7 sentinel (A150) is exploratory, not a decision.**
   - Expanding the original panel and re-running a nominal 95 % interval after a failed first look is a second look
     without a sequential design.
   - My "fresh-90" guard is item-disjoint but has the same q-enriched mixture. It adds only ~13 plain-k tokens, so it
     cannot fix the estimand problem: the 9 /k/ tokens measure only k co-occurring with q.
   - Decision:
     - A150 finishes and is reported as EXPLORATORY.
     - A standalone **U7S2** (fresh disjoint speakers, plain-only and same-context plain quotas ≥ 30–50 independent
       plain units, token IDs kept, missingness as failure) is the decision instrument for buying full training.
     - The original NO_GO stays permanent.
4. **Arm b's Arabic gain (+.513) is primarily in-language acquisition.** The direct cross-language signal is Kabyle-only
   a / c improving the probe on Arabic sentences (+.234 / +.289). The b − d difference (+.217 [.060, .376]) motivates a
   targeted replacement experiment, not a redundancy claim.
5. **U7 matched q but not the rest.** Arm b's h draws are 2,627 vs 470 for a. Effective fed speakers at 1,500 steps are
   39.7 / 37.7 / 68.0 / 48.2. Arm d bundles a channel and per-speaker change. All future donor comparisons must report
   these accountings. Accepted for D-CTRL.
6. **H1 attribution.** "Realignment is required" should read "realignment restores **encoder** access". The adapted
   table is a second access path. The floor is a different text system, so same-encoder controls are needed for a
   precise backbone-mediation claim. Accepted.
7. **The F-arm interpretation was incomplete in the snapshot.** The snapshot held only preserve + probes. The
   generation, recognition, EOS logs, harness and full gate were missing because the snapshot mirrored `regression/`
   and not the run directories. F Tamil preserve PASS, ΔPER −.0195 [−.034, −.006], with probes ɻ .838 / .006 vs F-base
   .127 / .032, is real but has no full-gate status yet.
   - Action: E-REC on the coordinator side, CPU, from the worker-B lane-2 run directories once the ER full gates land
     (they are queued).
8. **KC-4000 duration.** The independent re-pairing agrees: 74–90 % of the saved time is edge silence across three
   estimators. Sol adds a tail that is not resolved: 52 / 404 pairs lose > .4 s of estimated effective span, 48 of them
   without a cap. This could be tempo, pauses or truncation.
   - Accepted: KC stays INCONCLUSIVE. Only a human reference can settle it.

## Agreements (already running or planned)

- Two objectives, kept separate: C1 policy candidate over immutable bases; C2 qualified acoustic candidate. This
  matches INTEGRATION_PLAN.
- VI-B design caveats:
  - FZ needs a random equal-parameter frozen-band control.
  - Read absolute host gains with donor d / FA stable (no "ratio" wins through loss of donor competence).
  - XS entangles cloning and invariance, so it stays unqueued.
  - These caveats are forwarded into the VI-B readout.
- E-ANN, a human boundary benchmark: CPU-only, a 60 calibration / 120 validation families split, two blind annotators
  plus adjudication, exported into the STIT speech-bound schema. This replaces a third detector attempt.
  - Accepted as the gate-v2 unblock path. It needs human annotators (the owner and native listeners), so it is
    **owner-dependent**. I prepare the sampling and pack, the owner decides who listens.
- The research-only cumulative protocol `RESEARCH_ONLY_EOS_LIMITED` is accepted in principle, with:
  - separate queue IDs and paths;
  - the production CUM3 selector untouched;
  - K1 / TAE2 as known-bad controls;
  - missing-as-failure bounds;
  - prior Δd ≥ −.10.

  First step: C-MERGE (additive delta, no training, 0.3–0.8 GPU-h).

## Partial disagreements

- **V-NAT ranked above P-DOSE.** Agreed for scientific value. On execution, P-DOSE is a small extension of `v0_gen.py`
  on already-trained checkpoints, while V-NAT needs natural q+ / q− same-speaker prompt selection with acoustic checks
  of target presence. Bilingual speakers are probably not available: Common Voice client ids are not linkable across
  locales. Both go to worker A after VI-B. P-DOSE goes first if V-NAT prompt selection is not ready.
- **E-REC at rank 1 with 0 GPU.** Agreed, but it is blocked on the ER full gates that are already queued on worker B
  lane 2. It is not neglected.

## Not adopted now (recorded, not dropped)

- **P-COMP, V-RESAMPLE, C-SEQ, D-CTRL, P-XFER:** deferred until P-DOSE / V-NAT / U7S2 / C-MERGE read out. Each is
  conditional on those results per Sol's own dependencies.
- **Missed-opportunity rows 6–8** (interface re-keying, duration-explicit models, curriculum rebuild): kept parked.
  Sol labels them as implementation or measurement failures, not refutations. IDEA_INVENTORY is updated to that wording.

## Execution order (information per GPU-hour, with machine availability)

1. **DGX2 main lane:**
   - A150 finishes (exploratory);
   - then C-MERGE, research lineage, Tamil B11 + KC deltas, free-running probes;
   - then U7S2 (fresh plain / marked panel on the frozen 1,500-step checkpoints).
   - The U7 full-training entries stay blocked.
2. **DGX2 lane 2:** ER-R / F replays and full gates (queued), then E-REC on CPU.
3. **DGX1:** VI-A, VI-B (running), then P-DOSE, then V-NAT. V-KV only after VI-A exports.
4. **CPU:** the V0 token-transition table (needs a per-token export, folded into P-DOSE); the E-ANN sampling pack.
5. **Next Sol follow-up:** incremental, when VI-A / VI-B / A150 / U7S2 / C-MERGE land.
