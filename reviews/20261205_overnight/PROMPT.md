# Independent review of the overnight execution, 4–5 December 2026: raw results, implementations, failures, next experiments

You are the campaign's independent scientific co-researcher. Two research workers ran a preregistered overnight
programme. Audit it from the raw evidence and the code that actually ran. Then propose the weekend's architectural and
training experiments.

The run logs, handovers and campaign notes hold the executors' and the coordinator's readings. Treat them as claims to
test, not as conclusions. Reconstruct what the evidence shows; do not aim to confirm or to reject.

## Rules

- **Read-only outside your working directory (`out/`).** No network, no GPU, no model execution.
- **Standard library only.** Use `python3` with the standard library. Recompute numbers from per-item / per-token /
  per-clip records wherever they exist.
- **Cite files for every claim.** Label each claim with one of:
  - **ESTABLISHED**: reproduced from raw records and robust;
  - **SUPPORTED**: consistent, with stated limits;
  - **INCONCLUSIVE**;
  - **NOT TESTED**;
  - **CONTRADICTED**.
- **Status categories.** Keep them separate and check each recorded status against the evidence:
  - TECHNICAL_FAILURE: tool, wrapper or environment;
  - BLOCKED: a missing prerequisite (NOT TESTED);
  - INCONCLUSIVE: evidence insufficient;
  - FAIL: scientific, by the preregistered rule, and only for the configuration tested.
- **Preregistered verdicts are never changed.** If you think a rule was wrong, propose a new versioned rule and say what
  it would conclude. The recorded verdict stands next to it.
- No person or company names.

## Material (`../evidence/`: text, code and metadata only; no audio or weights)

**`workerA/weekend_dgx1/`: the backbone track on worker A**
- RUNLOG.md, GPU_LEDGER.tsv, the preregistrations and per-slot folders:
  - `a10`, `a10f`: donor mixture / speaker diversity;
  - `a20`: held-out composition of /ðˤ/ through the factorised interface. Includes the staged piece-level follow-up;
  - `a30`: English 24-layer parent vs Mixed23. BLOCKED; see A30_STATUS.md;
  - `a31f`, `a31`: voice-dropout and 4-slot prompt layouts, with the replication seed if it finished;
  - `a40f`: neutral-arm and VD comparators;
  - `enc`: KR5R replay-only realignment preservation;
  - `b20`: encoder realignment on the Tamil B11 backbone, run on worker A.
- **`workerA/code/`:** the trainer and generator variants used tonight (`train_r1.py`, `train_vi*.py`, `a31_gen.py`,
  `mk_a31.py`, realignment / preservation jobs).

**`workerB/weekend_dgx2/`: the consolidation track on worker B**
- RUNLOG.md, HANDOVER_SAT.md, GPU_LEDGER.tsv, the preregistrations (B25, B30, B30M, B30U, B30D + A1, B30_REP, B40) and
  the decisions for B10 / B20 and their recovery.
- `weekend/shared/`: the frozen splits, the merge variants, the joint plans, and `preserved_b25_merges/` (manifests
  only).
- Code: `wk_*.py` / `wk_*.sh` and the readout scripts. DEV_POWER.md. U7G_FORWARD.md.
- `review_repetition_detectors/`: uncalibrated repetition / continuation cues with their calibration files.

**`workerB/g2p_microtrain/`: matched G2P OLD vs NEW micro-training**
- Preregistration with amendments, the readouts (the partial first readout moved aside, then the rerun), the
  exploratory duration decomposition and the CPU speaker-similarity rescoring.

**`workerB/cumulative3/`:** C-MERGE. Both the original readout (INCONCLUSIVE, exact parity) and Amendment 2
(NO_GO / NAIVE_ADDITION_PARTIAL).

**`runs/{dgx1,dgx1b,dgx2,dgx2b}/<run_id>/`:** every queue run since 4 December 20:00 UTC.
- Contents: `provenance.json`, `results.json`, logs, and the generation / recognition / per-clip records.
- Run-directory names use worker local time (UTC+1); RUNLOG times are UTC.

**`ops/`:** the execution machinery.
- The queue files as they stand.
- The queue worker and job-head scripts, and the micro-train wrapper before and after its fix.
- The coordinator's watchdog (`queue_probe.py`, `watch.sh`).

**`notes/`:**
- Campaign documents: NEXT (tonight's sections at the end), HANDOFF, PLAN, UNIVERSAL_BACKBONE_ROADMAP,
  STIT_CAPABILITY_MATRIX.
- Yesterday's independent audit (your earlier `INDEPENDENT_EXPERIMENT_AUDIT.md`, `NEXT_TRAINING_PLAN.md`, including the
  feature schema v3 sketch) and the coordinator's cross-review.

## Part 1: overnight results and implementations

For every slot, on both workers, answer:

1. Does the code that ran test the preregistered hypothesis? Check the commands, configs, seeds, step counts, manifests
   and checkpoint shas in the run directories, not the descriptions.
2. Are the controls, the matching (rows, frames, trainables, steps), the speaker separation and the inference settings
   appropriate?
3. Can the reported numbers and decisions be reproduced from the per-item records? Was the preregistered rule applied
   as written?
4. Is the recorded status the right category? Look in particular at:
   - G2PMT E-OLD / E-NEW;
   - the B30D teacher-gate amendment;
   - the "A31 BLOCKED → recovered" history;
   - A30.
5. Which bugs, confounders or alternative explanations remain?
6. What does each negative reject: the hypothesis, or only this implementation, configuration, dose or evaluation?

### Specific questions

**A20 anomalies**
- The shuffled-feature control scores **above** the held-out factorised arm (held+shuf d .169 vs HO .046).
- The table path shows a sub-piece composition signal: the tokenizer splits ðˤ into "ð" + "ˤ"; held+table d .131,
  about 20 % of the ceiling.

Explain the possible mechanisms and say which evidence separates them. Then judge whether **hybrid representations**
are a better route to compositional transfer than one factorised vector per phone. By hybrid we mean a segment
embedding plus separate articulatory-modifier tokens or channels (pharyngealisation, retroflexion, aspiration,
labialisation, length, tone). Connect this to your feature schema v3 sketch. Review `STAGED_A20P_piece_level.md` and
propose the smallest preregistered experiment that discriminates.

**A31 lead**
- Both 4-slot layouts sit above the matched neutral arm on host voices (identity − neutral +.091 [.024, .154]).
- This is exploratory. The replication seed (A31R) and a seed-matched neutral arm (A31N) ran later. Against the
  seed-matched neutral the gap is +.053 [−.000, .106], recorded as "not replicated".

Is the comparison fair: trainables, prompt length, steps? What would make it a real finding?

**A30**
The English 24-layer parent is registered. Design the smallest *valid* ancestry experiment: English 24L vs Mixed23 ×
table vs factorised interface. Cover three points:
- how to bridge English text pieces to IPA, or re-key at a dose matched to Mixed23, without a prolonged infrastructure
  project;
- how to match trainables;
- what the "ancestor s4 × interface" 2×2 alternative would and would not answer.

**Consolidation (B25 / B30 / B30M / B30U / B30D / DEVX / B30U-S)**
- Late-night additions are described in the RUNLOG and HANDOVER_SAT.md on worker B:
  - DEVX: an exploratory Kabyle-only panel of 613 utterances from speakers disjoint from training; Tamil had no
    disjoint speakers.
  - B30U-S: the B30U recipe started from sum11, chosen after seeing DEVX and labelled exploratory, two seeds.
- Check whether the post-hoc choice of start is handled honestly, and what a confirmatory step would require.
- **B20A (worker A):** encoder realignment on the Tamil B11 backbone moved ɻ from .071 to .899 (table .900). The replay-only
  control gives .058. The result is INCONCLUSIVE on ≈45 ɻ tokens. How should its non-inferiority be settled? Does it change
  what the alpha candidate should be?
- Read the dev-panel power analysis (DEV_POWER.md).
- Which conclusions survive: clear losses vs "non-inferiority not shown"?
- Is starting from the merged checkpoint better than from Mixed23, and on which cells?
- Does the Tamil ɻ direction repeated in B30U look real?
- What should replace dev-panel decisions at this n: a larger exploratory panel, sequential designs, pooled seeds?
- How should length-matched distillation be done?
- Which shared-backbone method should come next? Candidates: layer-selective merging, gradient-conflict-aware
  updates, specialist → shared distillation, replay targeting. Prefer methods that keep one shared backbone; routing is
  a control only.

**G2P micro-training**
- The preregistered duration bound was triggered by trailing silence (OLD seed 6 = 9.15 s).
- What do the OLD / NEW / BASE records actually say about the compatibility of the new tables with the existing
  backbone, and what do they not say about their linguistic quality? Look at sw and am especially.
- Should the duration metric become effective speech duration as a new metric version? What would that version
  conclude?
- What is the minimum evidence needed before a v2-label model is trained?

**Repetition / continuation cues**
Are the uncalibrated cues and the `item1_type` / continuation signatures fit for use as triage? What calibration
would make them gate-worthy?

## Part 2: audit of the operational and methodological failures

The last 24 hours contain avoidable failures, among them:
1. A completion-marker mismatch in a wrapper. It marked valid generations as FAIL → INCONCLUSIVE, blocked a dependency
   chain and left a GPU idle for an hour.
2. A dependent readout that treated INCONCLUSIVE / HELD as terminal and scored partially written outputs.
3. Jobs scheduled without their prerequisites verified on the destination machine (A30, A31, B10, B20).
4. GPU idle while waiting for CPU readouts.
5. RUNLOG timestamps written ahead of the real clock.
6. A reused variable name in a readout script. It compared the wrong arm, and a seed-2 decision was taken on the
   corrupted file.
7. A Tamil preservation "PASS" from a pooled gate while single items had audible loops.
8. Conclusions written beyond the evidence (a "SUCCESS" retracted after audit; "data composition cannot …").

Find any further failures the evidence shows. For each, give the root cause and propose a **minimal executable
safeguard**: a preflight, a test, a check in an existing script, or a queue rule. Prose instructions do not count. For
each safeguard give:
- where it runs (destination worker, queue worker, coordinator);
- what it blocks;
- how to test that it fires;
- its cost.

Reuse the existing machinery (queue worker, job head, STIT preflight, the watchdog) instead of designing new
infrastructure. Review the watchdog and the fixed wrapper for remaining holes.

## Part 3: weekend experiments

Propose the next experiments for both objectives:
- **A.** An integrated, measurable and listenable UPB alpha / beta candidate.
- **B.** A universal acoustic backbone pilot with about 10–20 phonetically complementary donor languages including
  Arabic. It may start from the English 24-layer parent, and learned acoustic competence decides, not theoretical IPA
  coverage.

Order them by information and model improvement per GPU-hour. Each worker has about 9.75 GPU-h per night block. For
each experiment give:
- the worker;
- the parent checkpoint (sha where known);
- the data / manifests;
- the configuration;
- the controls;
- the evaluators, with their calibration status;
- the preregistered decision rule;
- the GPU budget;
- the CPU prerequisites to verify on the destination machine;
- dependencies;
- the expected value.

Include ideas the campaign has not tried. Do not drop a promising idea because one implementation failed.

## Deliverables (in your working directory)

- `OVERNIGHT_REVIEW.md`: Part 1, per slot, with confidence labels and corrections.
- `A20_REPRESENTATION.md`: the A20 mechanisms, the hybrid-representation analysis and the discriminating experiment.
- `FAILURE_AUDIT.md` plus `SAFEGUARDS.tsv`, with columns: failure, root_cause, safeguard, runs_where, blocks_what,
  test, cost.
- `WEEKEND_PLAN.md` plus `WEEKEND_QUEUE.tsv`, with columns: order, worker, id, parent, data, config, controls,
  evaluator, decision_rule, gpu_min, prerequisites, depends, value.
