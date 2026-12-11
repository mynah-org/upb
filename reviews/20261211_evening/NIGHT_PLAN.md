# Night of 2026-12-11/12: chain, reading rules and fallbacks (written before any result of this chain)

Owner GO (evening): 80 GPU-hours in total, everything consumed included. At 20:58 UTC: 45.5 used, 34.5 left; free disk
196 GB (worker 1), 402 GB (worker 2); reserve 100 GB. Entries: `experiments/r9/next/make_night5_entries.py` (all
generated HELD), plus the evening's intervention cells. Estimated by the guard about 22 h; real time about 16 h.
Rates are "judged marked at the expected position": modifier detection, not consonant identity. An interval
containing zero is not equivalence. One seed is one seed.

## Chain

| worker | order | what | est. GPU-h |
|---|---|---|---|
| 1 | running | necessity (6 cells), sufficiency (4), EOS dump of the flat arm, panel of the XJH arm | 2.2 |
| 1 | then | extended causal cells (7) and plain-z cells (3) | 1.5 |
| 1 | then | XZS: joint holdout {zˤ, sˤ}, hybrid and flat arms, zˤ and sˤ panels | 2.6 |
| 1 | then | P2H: second hybrid parent (seed 20261212), its seen and zˤ-held-out arms, three panels | 5.3 |
| 1 | last | fetch + panel of worker 2's arms (flat XJ, REL1 and REL2 seen / held-out) | 0.8 |
| 2 | running | XJH evaluations, relational canary (20 steps) | 0.5 |
| 2 | then | XJF: flat arm of the joint holdout {zˤ, ðˤ} | 1.2 |
| 2 | then | REL1 parent, stage RELS (seen, held-out) | 4.8 |
| 2 | then | REL2 parent (second map), stage RELT | 4.8 |

A failed or inconclusive block does not stop a lane: the first entry of each block accepts any final state of the
previous one. No arm is trained on a parent that did not finish. Not in the chain (needs a decision or a tool
first): a flat second parent, the fully shuffled parent, q experiments, EOS confirmation runs.

## Release conditions
- **REL1 parent**: the canary ended STOPPED_EARLY and its directory was read (`derangement.calls == 1`, map found in
  the step-20 checkpoint, every configuration field but the output, the map and the stop equal to the matched
  shuffled parent's); feature removal AND the norm-matched random vector on zˤ are read and do not refute (below).
- **XZS, P2H**: after the necessity table is read. If necessity is REFUTED (feature removal leaves the rate well
  above the false-alarm level), P2H still runs (it tests replication, whatever the mechanism); REL1 / REL2 do not.
- **Extended causal cells**: after necessity + sufficiency PASS as jobs (their reading does not gate them).

## Reading rules

**Necessity (zˤ panel, hybrid held-out arm).** Supported when all hold: feature removal brings the rate to the plain
twin's false-alarm level with no rise of unread tokens; the norm-matched random vector ADDED to the marked token
leaves the rate near the untouched arm's (so the drop is not fragility to a perturbation of that size). Lane off
against interaction off says which path carries it (reported, not pass / fail). Target output replaced against
neighbours' outputs replaced says whether context is co-necessary (if replacing the neighbours also collapses the
rate, it is). **Sufficiency (plain-z panel)**: supported when injection raises the rate on plain z well above the
untouched panel and above the random vector; with and without the interaction term says which path.
Neither licenses "composition" or identity.

**XJH / XJF, joint holdout {zˤ, ðˤ}.** Hybrid XJ against the three single-holdout seeds (0.71-0.81, false alarm
0.00-0.08): inside their spread = no evidence that zˤ needs ðˤ; clearly below (paired interval against seed 1
excluding zero) = it needs a voiced-obstruent emphatic neighbour. Flat XJ gives the matched control: the claim
"hybrid advantage without ðˤ" needs hybrid − flat on recall − false alarm, paired, excluding zero.

**XZS, joint holdout {zˤ, sˤ}** (zˤ panel 150 tokens; sˤ panel 57 tokens, low power). hybrid keeps and flat falls
on BOTH panels = the hybrid advantage does not depend on the nearest sibilant emphatic, and the flat arm's sˤ
result of the day was interpolation from zˤ. Both fall = nearest-neighbour dependence in both encoders. Both keep =
the flat arm's failure on zˤ in the single holdout is not explained by the missing sibilant neighbour; nothing
further is attributed (which remaining emphatic, or another cause, is not identified by this design). The two
panels are always reported together; a disagreement between them is reported as such, and the 57-token panel
alone decides nothing.

**Relational parents (REL1, REL2).** Not compared with the campaign's shuffled arm (NDR-01). Validity gates first:
the parent does not separate zˤ from z; the SEEN arm acquires zˤ (recall − false alarm at least 0.5) and the
held-out arm acquires the other emphatics; coverage complete or bounds not crossing the decision. If a gate fails:
INCONCLUSIVE, not evidence about true cores.
- relational held-out clearly above flat (paired interval excluding zero) and hybrid − relational with an interval
  spanning zero: NO DETECTABLE DIFFERENCE from hybrid at this sample size; a parent with deranged cores and true
  modifier relations also yields the held-out marked rate. Not an equivalence, not "true features are unnecessary"
  (no margin was fixed in advance: none is claimed); says nothing about a parent with broken relations (the full
  map, not run tonight).
- relational held-out at the flat / parent level and below hybrid (paired interval excluding zero): true core
  geometry, or another property of the hybrid parent, contributes. Provisional until BOTH maps agree.
- between the two, or the two maps disagree: INCONCLUSIVE at parent level.
The relational map also stretches core distances (8.0 against 6.8 on the emphatics' bases): a drop cannot be
attributed to "phonetic truth" alone.

**Second hybrid parent (P2H).** Its held-out arm clearly above the day's flat arms (paired interval on the common
tokens excluding zero) with a low false alarm = the held-out marked rate is observed on a second parent (two
parents, one acquisition seed on the second: consistent with replication, not a variance estimate; "inside the
first parent's spread" is reported, not a criterion). At the flat level = the
result depended on one parent: every composition statement is withdrawn to "one parent". Its seen arm must acquire
first; otherwise INCONCLUSIVE.

## Corrections after the second pair of reviews (2026-12-11 21:40 UTC, before any result of the chain)
- Every block now waits on the previous block's GATE (any final state), not on a ledger-held arm: a failed parent no
  longer stops the lane (the live queues were repaired with `experiments/r9/qredepend.py`, previous dependencies kept).
- The relational parents' own panel (validity gate 1) is NOT in the generated entries: the parent checkpoint is
  copied to worker 1 by hand when it exists and its panel queued then; until it is read the stage is INCONCLUSIVE.
- A peer fetch waits up to 7 hours for its checkpoint: if a worker-2 run fails, its fetch must be held by hand.
- Release conditions are checked by the operator, not by the entries: recorded here as a limit of this chain.

## Fallbacks
- A relational parent fails its launcher checks → its stage is skipped; the other map still runs.
- Worker 2's queue keeper ends about 06:20 UTC, worker 1's about 08:30 UTC: entries not started by then stay
  PENDING (nothing is lost); they are restarted by `start_worker.sh` in a new session.
- Disk: each parent keeps five full states (about 25 GB) and each arm one (5 GB); worker 1 is the tight one
  (about 60 GB of new files tonight on 196 GB free). The parent wrapper refuses to start below need + 100 GB.
