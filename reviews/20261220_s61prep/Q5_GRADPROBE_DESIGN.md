# Q5 gradient-cosine probe — design (prepared 2026-12-20, pre-harvest)

Status: DESIGN, not yet preregistered for queueing. The §61
preregistration proper is written after the §60 harvest judges the
dose line (SUPERVISED_TRACK §60 tree). This doc fixes the probe's
decision rule BEFORE its data exist, per Neon #15 Q5 ordering
(audit done → probe → only then replay changes).

## Question

Why does PT erode during Arabic acquisition despite replay (Q5 audit:
diffuse vowel drift, doubled by boosted share, B3b natural-dose arm
excepted)? Interference (AR gradient opposes PT gradient in shared
scope) vs allocation/drift (orthogonal but AR-dominated norms, or
narrow PT replay contexts: 196 rows / 28 speakers).

## Instrument (reuse, no trainer surgery)

- Loss: `upbn.objective3.native_loss3` via `upbn.train.collate` +
  `T.assemble` (the acquire3 path), eval mode, no dropout.
- Precedent: `upbn.grad_conflict.py` (R9 era, acquire.py loss —
  obsolete for this recipe; per-language replay decomposition is new).
  New driver reuses `objective3.group_of` / `grad_report`.
- Checkpoint: parent TRIM25P-S23 (step-0 anatomy; hash-verified on
  whichever worker runs it).
- Tasks/batches (batch 8 = training batch): AR donor rows (the §58/59
  AR pool), PT replay rows (staging-step4 replay manifest, language=pt),
  PV replay rows (same manifest, language!=pt). N=32 draws/task,
  independent seeds, paired across tasks where batch composition allows.
- Per layer-group: cos(AR,PT), cos(AR,PV), cos(PT,PV) of MEAN gradients;
  same-task references cos(AR,AR), cos(PT,PT), cos(PV,PV) per draw;
  gradient norms per task/group; donor_share analog.
- Secondary (same driver, forward-only): hidden-state cosine
  parent vs B3b on a fixed PT batch (drift anatomy). B3b ckpt
  `43a46714…` must be hash-present on the run worker.

## Decision rule (fixed now)

- **INTERFERENCE**: mean cos(AR,PT) < −0.05 in ≥3 layer groups AND
  below the same-task noise band (mean |cos(AR,AR)|, |cos(PT,PT)| of
  the group) → justify functional-distillation / consolidation-branch
  test (Neon Q5 order item 3 path).
- **ALLOCATION**: cosines inside noise band but AR gradient norm
  share dominates PT in the shared trainable scope (pre-registered
  threshold: AR/(AR+PT) mean-grad energy > 0.8 in ≥ half the scope
  groups) → context-diverse PT replay at matched speech-seconds is
  the discriminating arm (item 1 path).
- **NO_CONFLICT/DRIFT**: cosines ≥ noise band and no norm dominance →
  erosion reads as drift/overfit to narrow PT contexts → expand PT
  speaker/context coverage in replay (item 1 path, context axis).

Any outcome also reports raw numbers; the rule only orders the next
arm. Cost estimate <0.2 GPU-h. Implementation + pure/unit tests +
independent review precede queueing (trainer-adjacent surface);
deployment symmetric by hash + env fingerprint.
