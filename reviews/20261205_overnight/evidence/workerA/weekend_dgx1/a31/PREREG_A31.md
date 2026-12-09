# A31 — 4-slot speaker-summary projection vs matched identity projection (pre-registered 2026-12-05 ~01:15 UTC, before any A31 GPU job)
Status before tonight: BLOCKED (no implementation). Prerequisite recovered on CPU (coordinator/owner directive): `train_vi_a31.py` built by
`mk_a31.py` as explicit patches of train_vi.py (option --voice-summary pool|identity) and `a31_gen.py` (= u7_gen.py + the module at serving).
CPU smokes (3 steps each arm, 24 target + 16 replay rows): step-0 parity 0.0, finite decreasing loss, module saved; generator smoke with
the pool module produced audio (base + p, 1 item). Third plan arm (pool + KC/Neon shared-noise true/twin margin) NOT implemented -> BLOCKED.

Arms (both from Mixed23 08d0698a, A10 b manifest weekend/donor/u7_b, seed 20261202, 1,500 steps, A10 optimizer/dose, LoRA r16 + table):
- identity (a): 4 evenly spaced raw prompt frames -> Linear(4C->4C) identity init -> 4 reserved prefix positions (position- and
  parameter-matched comparator; 16,512 extra trainables).
- pool (b): mean of the valid frames of two independent same-speaker prompts (A and the second prompt of train_vis two-prompt
  assignment), tiled to 4 slots -> the same Linear(4C->4C) -> 4 positions; independent level (exp N(0,.1)) and channel (1+N(0,.05))
  jitter in training only, separate RNG (row sampling unchanged). Text stays the path for the requested phone; dropped voices stay 0 frames.
Serving: same module on the single serving prompt (pool = mean of that prompt). This changes the prompt layout for every request
(no legacy bypass in this research path).
Evaluation: A10 panels (U7S2 s11/12; strict held-out host panel s11+s12 pooled; preservation base+a+b, frozen gate); base reused from
A10-eval; readout a31_readout.py (u7_readout unchanged; contrast b−a = pool − identity). VD control (A10 b neutral / A31F d) descriptive only.
Decision (plan A31 rule): PASS iff host Δd(pool − identity) ≥ .10 with lower > 0, pool donor d ≥ .30 and ≥ 90 % of identity, plain FA
upper increase ≤ .05, preservation PASS. FAIL if donor/preservation degrades or a powered competent host result excludes +.10.
INCONCLUSIVE otherwise. Host cells calibrated for false alarm only. Budget: A30/A31 slot (2.80 h, 0.48 h used by A31F): ~55 min.

## Amendment 1 — 2026-12-05 01:55 UTC (before any A31 generation; coordinator / owner directive 01:40 UTC)
Second-seed replication of BOTH arms: identical manifest (weekend/donor/u7_b), steps (1,500), recipe, module, evaluation and readout,
training seed **20261203** (queue ids A31R-train-i / A31R-train-p / A31R-eval; env A31_SEED, outputs a31/A31R.{txt,json}).
Reported per seed (A31 = seed 20261202, A31R = seed 20261203, each with the rule above) and pooled over training seeds
(a31_pooled.py: generation seeds of the replication relabelled, host ids suffixed, units = the same speakers / host sentences;
descriptive). The seed-20261202 verdict stands as recorded whatever the replication shows; a claim needs the same direction in both.
Scripts changed only by parametrisation (SEED from env A31_SEED, default 20261202; run prefix from the eval TP argument; output prefix
from env A31_OUT); originals kept in a31/smoke/*.v1.
Ordering: A31R runs BEFORE the A10F rollover. Reason: A10F is a paired replication of a pre-registered FAIL on frozen U7 mixtures with
known confounds (k unmatched), and A10 already showed every arm at the host floor; a second training seed of a new mechanism (A31)
decides whether an A31 result is a replicable direction, which is higher information per GPU-h.

## Amendment 2 — 2026-12-05 03:05 UTC (after the seed-20261202 A31 readout, BEFORE any A31R generation) — EXPLORATORY only
Observation in A31 (seed 20261202), not a decision endpoint: the identity arm has host d .101 [.053, .154] (identity − base +.067
[.005, .135]; voice-cluster CI [−.005, .14]) while the A10 neutral b arm on the same manifest/panels had host d .010. Registered now,
before the replication generates anything: a31_vs_neutral.py merges the A10 b outputs as system "c" and reports, per training seed,
identity − neutral and pool − neutral (paired over host sentences). Reading rule (exploratory, no verdict): "identity prompt layout
raises host transfer" is reported as REPLICATED only if identity − neutral has lower 95 % > 0 in BOTH training seeds with neutral FA
not exceeded by > .05; otherwise "not replicated". The A31 / A31R verdicts (pool vs identity) are unaffected. Caveat: the neutral arm
was trained once (seed 20261202); for A31R the comparison is identity(seed 20261203) vs neutral(seed 20261202).


## Amendment 3 — 2026-12-05 05:15 UTC (after the A31R readout, before any A31N job) — seed-matched neutral control, EXPLORATORY
Why: amendment 2's identity − neutral lead replicated in both training seeds, but the neutral arm exists at ONE seed (20261202), so the
seed-20261203 comparison is not seed-matched. This adds the missing matched control; nothing else changes and no verdict is reopened.
Arm A31N: train_r1.py (the A10 b recipe, unchanged), manifest weekend/donor/u7_b, 1,500 steps, seed 20261203 (a31n_train.sh =
a10_train.sh with the seed from env). Evaluation = the A31F / A10 panels for the one new system (a31n_eval.sh; U7S2 s11/12, strict
held-out host panel s11+s12, preservation base + d with the frozen gate). Readout a31_vs_neutral.py with the A31N run as the neutral
source: identity(seed 20261203) − neutral(seed 20261203) and pool − neutral, paired over host sentences; outputs a31/A31N_vs_neutral*.
Reading rule (exploratory, fixed now): the "identity layout raises host transfer vs raw-prompt neutral" lead is SEED-MATCHED REPLICATED
iff identity − neutral lower 95 % > 0 with the seed-matched neutral as well (in addition to amendment 2); otherwise "not replicated
under a seed-matched control". Donor (U7S2) of the new neutral reported against both identity seeds.
Budget gate: A31N training starts only if GPU used ≤ 9.10 h (checked inside the job); estimated cost ~0.5 GPU-h (13 min training +
~15 min generation). Runs after B20A-eval. If the gate blocks it, it is recorded as BLOCKED (budget), not run.
