# Independent experiment audit and next training plan — UPB campaign, 4 December 2026

You are the campaign's independent scientific co-researcher. Today a large block of experiments ran. Before any
scientific conclusion is accepted or any training direction is chosen, audit them from the raw evidence and propose
what to do next.

The campaign's notes contain the coordinator's readings. Treat them as claims to test, not as conclusions. Do not aim
to confirm or reject them: reconstruct what the evidence shows.

## Rules

- Read-only outside your working directory (`out/`). No network, no GPU, no model execution.
- `python3` standard library only: recompute numbers from per-item / per-token records wherever they exist.
- Cite files for every claim. Label each claim:
  - **ESTABLISHED**: reproduced from raw records and robust;
  - **SUPPORTED**: consistent, with stated limits;
  - **INCONCLUSIVE**;
  - **NOT TESTED**;
  - **CONTRADICTED**.
- No person or company names.

## Material (`../evidence/`, text / code / metadata only)

- **`workerA/`**, research worker A, mirroring `regression/` there:
  - `night/`: readouts, among them:
    - H1*, U2, U3, VI_V0, PDOSE*, VNAT*, VI_A*, VI_B*, K2C*, KR4 / KR5;
    - `VI_A_complete.*`: a re-read of the first VI-A run with a partial condition removed from the intersection;
    - VI_A2: missing conditions generated, merged with VI-A.
  - Code, preregistrations, items and intermediate outputs: `voice_inv/`, `reuse_u2/`, `holdout_u3/`, `reuse_h1*/`,
    `ar_donor/`, `kab_acq/`, `kab_realign/`, `ta_acq/`.
  - `code/`: the trainer (`r1_acquisition/train_r1.py`), the encoder, the distillation, the serving bridge.
- **`workerB/`**, research worker B:
  - `night/`: full / preservation gate readouts.
  - `u7_redundancy/`: U7 design, sentinel U7S (NO_GO), A150 (exploratory), U7S2, and the U7 full-run evaluation if
    finished. `out/` holds the readouts.
  - `cumulative3/`: C-MERGE (`out_cmerge/`, PREREG_CMERGE.md).
  - `eos_repair/`: EOS F / R / RF and their gates.
  - `gate_v2/`: speech-boundary detectors and their failed validations; KC-4000 duration decomposition.
  - `adapt_gate_work/`, `donor_atlas/`, `kab_contrast/`, `kab_twin/`, `power_x/`, `ta_eos/`.
  - `g2p_microtrain/`: the matched G2P micro-training harness (prepared, may not have run yet).
  - `g2p_mit_relabel/`: the relabel reports and tools.
  - `jobs/`: the frozen gates.
- **`runs/{dgx1,dgx1b,dgx2,dgx2b}/<run_id>/`**: the queue run directories since 3 December 18:00 UTC. They hold
  `provenance.json`, `results.json`, logs, and generation / recognition records (wav files excluded). Use them to check
  what actually ran: commands, timings, statuses.
- **`g2p/`**: the new phonetic frontend on a local branch.
  - `tables/v1` is the frozen legacy frontend.
  - `tables/v2` is the new frontend, with independently written (clean-room) packs for zu / yo / ha / lg / rw.
  - Also the engine (`rule_g2p.py`, `ipa_words.py`) and `BRANCH_COMMITS.txt`.
- **`stit/`**: the integrity-toolkit modules for speech bounds, gates and paired statistics.
- **`notes/`**:
  - campaign documents: HANDOFF, PLAN, NEXT, CURRENT_STATUS, IDEA_INVENTORY, UNIVERSAL_BACKBONE_ROADMAP,
    DONOR_ATLAS, INTEGRATION_PLAN, STIT_CAPABILITY_MATRIX, FINDINGS, EXPERIMENTS, REPORT_20261201,
    DIRECTION_20261203, the session handoffs;
  - `integration/`: earlier proposals and failure reports from three earlier reviewer models;
  - `prev_reviews/`: every review from today, including yours, and the coordinator's cross-reviews.

## Experiments to audit

- **Voice conditioning:**
  - H1 / H1KV / H1KV-x;
  - U2 prompt scramble;
  - V-NAT natural prompts, with and without target phones, on Kabyle and Arabic speakers;
  - VI-A / VI-A2 activation patching;
  - VI-B training arms VD / FZ / FZ2 / RS / CC and the K1 / base references.
- **Composition:** U3 held-out feature, V0 toggle and its paired re-scoring, P-DOSE dose sweep with its acoustic
  estimates.
- **Donor redundancy:** U7 sentinel, A150, U7S2, and the U7 full trainings and evaluations, if present.
- **Cumulative merge:** C-MERGE (INCONCLUSIVE because generation parity failed).
- **Acquisition:** Tamil and Kabyle acquisition, encoder realignment (KR*), multilingual preservation and the full
  adaptation gates (PX*, KC*).
- **EOS:** F / R / RF repairs, speech-boundary detectors v2 / v2.1, KC-4000 duration.
- **Phonetic frontend:** the G2P v2 frontend and its integration. The matched micro-training may still be pending; if
  so, audit its design and preregistration.

## For each experiment, verify independently

1. Does the implementation actually test the intended hypothesis?
2. Are the controls, data selection, speaker separation, supervision and inference settings appropriate?
3. Is the evaluator calibrated, and does it measure the intended acoustic capability?
4. Can the reported numbers and statistical conclusions be reproduced from the raw evidence?
5. Bugs, confounders, implementation limits, alternative explanations.
6. What is demonstrated, what is inconclusive, and what was not actually tested.
7. Does a negative result reject the hypothesis, or only this implementation, configuration or evaluation?
8. Alternative implementations or experiments that could recover promising ideas.
9. Which findings are fit for integration into the UPB alpha / beta candidate, and which need more validation.

Then reconcile with the earlier reviewer proposals in `notes/integration/`, IDEA_INVENTORY and the session handoffs.
Do not discard a previously promising idea because one implementation failed.

Finally, independently propose the next research and training steps, including approaches the campaign has not
considered. The two objectives are:

- **A.** An integrated, measurable and listenable UPB alpha / beta candidate.
- **B.** A universal acoustic backbone pilot with a compact set of about 10–20 phonetically complementary donor
  languages, including Arabic. It may start from the original English 24-layer model rather than Mixed23. It is
  guided by the donor atlas, and theoretical IPA coverage is never a substitute for learned acoustic competence.

Also include a design sketch, not an implementation, of a **UPB feature schema v3**:
- simultaneous and sequential articulations;
- affricates with different closure / release places;
- clicks with secondary articulations and accompaniments;
- tone, quantity and phonation as separate axes;
- an explicit **absent vs unknown** distinction usable in training (an unmarked tone is not a neutral tone);
- compatibility with the trained encoders.

## Deliverables (in your working directory)

- **`INDEPENDENT_EXPERIMENT_AUDIT.md`**: per experiment, answers 1–9 with confidence labels, corrections to the
  campaign's readings, and unresolved issues.
- **`NEXT_TRAINING_PLAN.md`**: actionable experiments for both workers. For each:
  - parent checkpoint;
  - datasets / manifests;
  - configuration;
  - controls;
  - evaluators and decision rules;
  - GPU budget;
  - dependencies;
  - expected scientific value.

  Order them by information and model improvement per GPU-hour, for tonight, the weekend, and after.
