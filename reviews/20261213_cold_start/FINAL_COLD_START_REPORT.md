## 1. Mission and state

1. Mission: one shared, controllable, compositional backbone learned from few phonetically representative languages, generalising across languages, phones, feature combinations and contexts. [PLAN.md §0]
2. May not replace this with many-language coverage, per-language fine-tuning, adapters, or a local metric; no training, deployment, upload, or rule weakening without authorisation. [PLAN.md §0; AGENTS.md Rules 4–8]
3. ESTABLISHED/MEASURED: both encoders are nearly additive feature maps; the backbone and its metric determine the response. [PLAN.md §§13.0, 13.6]
4. ESTABLISHED/MEASURED: identical encoder inputs yield two-to-four-fold acoustic differences across seeds. [PLAN.md §13.9]
5. MEASURED but limited: trained fast contrasts are separable in generated speech by crude measures; this is not composition. [PLAN.md §§13.10–13.11]
6. EXPLORATORY: held-out emphatic marking transfers across hosts and parents, but marking is not phoneme identity. [FINDINGS.md “MEASURED…interpretation HYPOTHESIS”; PLAN.md §13.6]
7. NEGATIVE for the tested form: held-out q was not composed; its reference arm was itself insufficiently validated. [FINDINGS.md “NEGATIVE…q”]
8. OPEN/HYPOTHESIS: the emphatic failure may be backbone confounding, dominant-host prior collapse, norm dilution, or a mixture. [PLAN.md §13.9]
9. OPEN/HYPOTHESIS: pair coverage is at most necessary; higher-order confounds, host balance and language balance remain. [PLAN.md §13.8; NEON_ROUND4 §3]
10. OPEN: causal control and composition of features realised inside fast segments such as stop voicing or place. [PLAN.md §§13.0, 13.6; STATE.md research agenda]

## 2. First six actions tomorrow

Because this clone has no worker or network access, I can prescribe these actions but cannot execute or verify them here.

| # | File/command and machine | Owner GO? | Limits |
|---|---|---|---|
| 1 | Read `reviews/20261214_measures/EVALUATION.md`, `reviews/20261213_handover/WORK_ORDER_MEASURES.md`, `WORK_ORDER_TRAINER_VALIDATION.md`, and `PLAN.md §§0, 10.2, 12, 13.5`. Development checkout. | No | Read-only; do not restart work blindly. |
| 2 | On `dgx` and `dgx2`, run the live checks listed in `STATE.md` (“LIVE STATE”): `date -u`, `qstat.py`, keeper log, `nvidia-smi`, crontab, budget, disk. | No | Read-only; if worker access is unavailable, state `BLOCKED`, never infer queue status. |
| 3 | Resume M2b from its work order and `EVALUATION.md`. Worker 1, CPU. | No | `$STAGE/cpu.sh`; `nice -n 15 ionice -c3`; ≤8 threads; ≥40 GB free; one model; audit output under the specified `<5 GB>` directory; no GPU or queue changes. |
| 4 | When `SA-zs1-*` entries are complete, audit with prefix `SA-zs1-`, then perform M5/ZS1 generated-and-real scoring. Worker 1. | No | Do not score before the audit; exact scorer command: **NOT FOUND** in the repository; no new generation or queue mutation. |
| 5 | Continue the interrupted measure order: M8, M7, amended M6, then M9. Worker 1, CPU. | No | Same CPU, memory, process, and artifact limits as action 3; apply the two self-check rules before any frozen verdict. |
| 6 | Write and independently review the amended geodesic and proposed fast-feature experiment; then run generation-only geodesic first. Worker 1 for generation; reviewer prompt from the development checkout. | No for generation-only; **yes for I9 training** | One GPU job, queued/budgeted, no I9 training. Reviewer command is `agy -p "$(cat PROMPT_INLINE.md)" --effort high`. [docs/agent-workflow.md] |

## 3. Critical reasoning

### (a)

The 0.85 fraction is not interpretable as “backbone entanglement is primary.” If in-subspace controls `(d)` lose as much sibilance as `(a)`, while out-of-subspace `(c)` loses none, the denominator/control is invalid: `(c)` is an ineffective perturbation, and generic sensitivity to the trained subspace—or context-block routing—is sufficient to produce the apparent fraction.

I would not apply the rule or queue I9. I would label the result `INCONCLUSIVE / NOT ACCEPTED BY SELF-CHECK`, preserve the raw table, and rerun only after matching post-context perturbation norms and angles, including `(b)`, post-context injection, and trained-host calibration. The raw-table paragraph belongs in the dated geodesic readout and the blocker in `STATE.md`; `PLAN.md §13.9` remains unchanged. The intended readout path is **NOT FOUND** because no geodesic result directory exists yet.

### (b)

Two non-refuting explanations:

1. “All pairs covered” may hide a three-way confound, low effective host count, token imbalance, or single-language support. Pair coverage is necessary, not sufficient.
2. The measurement may disadvantage ɑ/ɜ: poor real-speech/codec ceiling, centralisation or prosodic confounding for ɜ, or recogniser blindness. y/ø may have cleaner, more acoustically preserved cues despite one uncovered pair.

Separate these from refutation with per-type real-speech and codec-round-trip ceilings, calibrated signal measures and machine ABX, effective host/language counts including triples, and worst-neighbour margins—not raw exact-match rates. [NEON_ROUND4 §3; PLAN.md §13.9]

## 4. Original experiment

I would run a **leave-one-pair-out cross-host stop-voicing transplant**, which is not the repository’s scalar interpolation test. [NEON_ROUND2 §2; PLAN.md §13.4]

- On existing G1 hybrid and flat checkpoints, compute encoder-space voicing deltas from two available stop pairs, e.g. /t–d/ and /k–g/, leaving one pair out at a time. Apply the averaged, norm-matched delta to a different voiceless stop’s per-phone vector at strengths 0, .25, .5, .75, 1.0.
- Control: same carriers, prompts, durations and noise; same-norm random orthogonal direction; actual nearest-phone vector; fixed strength-0 baseline.
- Read out closure voicing, VOT, release/burst spectrum, duration, place/manner off-target measures, ABX, and nearest-neighbour margins on raw and codec audio using the strength-0 alignment.
- Composed causal control predicts a graded, monotonic voicing effect that transfers across donor pairs and recipient places, while burst place and manner remain stable and the output does not become a nearest trained prototype.
- Phone storage predicts step-like nearest-prototype behaviour, donor-specific effects, or no transfer to a recipient whose voiced counterpart was not used.
- It could fool us through a global stop-head timing change, prompt/context leakage, accidental proximity to a trained phone, codec snapping, or bad burst alignment; the controls and raw/codec comparison are required to expose these.

The exact qualifying unseen stop cell is **NOT FOUND** without running the inventory audit; if none exists, this remains a mechanism diagnostic, not a valid held-out capability claim.

## 5. Review request

Prompt to store as `reviews/20261214_fast_feature_transplant/PROMPT_INLINE.md`:

```text
Review this proposed leave-one-pair-out stop-voicing transplant before it runs.
Attack whether it distinguishes causal feature composition from nearest-phone storage.
Check donor/recipient selection, feature-delta normalization, and post-context geometry.
Check that VOT, closure voicing, burst place, duration, and alignment are independently valid.
Attack prompt, language, context-block, codec, and stop-head confounds.
Decide whether the random-direction and nearest-prototype controls are sufficient.
Require a real-speech and codec-round-trip calibration plan.
State which exact outcomes support, refute, or leave the hypothesis inconclusive.
Propose stronger falsifiers or a cheaper CPU/generation-only alternative.
Propose sample sizes, fixed thresholds, and an analysis table without seeing results.
Flag any claim that would exceed G-ctl or G-phone.
Give an independent prediction for hybrid versus flat.
```

Run: `agy -p "$(cat PROMPT_INLINE.md)" --effort high`. Store the answer as `NEON_REVIEW.md` beside the prompt; reconcile later in `RECONCILIATION.md`. [docs/agent-workflow.md]

## 6. I9 and I9-bal — five lines

1. `I9`: balanced 1:1:1 emphatic hosts plus the late-layer effect-consistency objective, with plain sibilants as unlabeled hosts. [NEON_ROUND4 §4A]
2. `I9-bal`: identical balanced host sampling, but `λ=0`; same seeds and 2,000 steps. [NEON_ROUND4 §4C]
3. The control separates the objective’s effect from merely removing ðˤ’s 65% sampling dominance.
4. Refute I9 if amended geodesic fraction ≤.30, it fails to beat I9-bal at matched vowel marking, under-realises the cue, or damages trained emphatics/plain sibilance. [NEON_ROUND4 §4D]
5. Do not implement, queue, train, deploy, or spend its estimated ~4 GPU-hours without the owner’s GO. [PLAN.md §13.9; STATE.md owner decisions]

## 7. Ranked gaps

1. Live worker queues, budgets, disks and GPU states are stale snapshots from 13 December; tomorrow’s state is **NOT FOUND**.
2. ZS1’s final generated/real tables and verdict are **NOT FOUND**.
3. The amended geodesic raw table and result are **NOT FOUND**.
4. No exact valid fast-segment held-out cell is specified; strict current consonant criteria find none. [PLAN.md §13.12]
5. The canonical M2b/M5 shell commands are **NOT FOUND**; only work-order sequencing and tool names are documented.
6. Independent reviewer availability/authentication is not guaranteed in this no-network environment; no answer exists yet.
7. Trainer revision 8a validation is incomplete, while workers still run trainer revision 6. [STATE.md checklist]
8. Owner decisions remain open: release approval, direction after the replay line, STIT installation, and any training GO. [STATE.md “Decisions that are the owner’s”]