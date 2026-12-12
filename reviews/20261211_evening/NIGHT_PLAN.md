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

## Addendum, 22:25 UTC: experiments added after the necessity table (written before their results)

New hypothesis (from `NIGHT_READOUT.md` 1-2): the modifier lane causally controls the pharyngeal marking of held-out
zˤ, and at its trained strength it may also disturb the BASE consonant (fewer tokens decoded as z than in the seen
arm; in seed 3, tokens decoded as s). HYPOTHESIS only: the decoding is an uncalibrated reading.

| block (worker 1, inference only, before any further training) | cells | GPU-h | disk |
|---|---|---|---|
| ZXSW: modifier strength 0.25, 0.5, 0.75, 1.25, 1.5 on zˤ, hybrid held-out arm seed 1 (0 and 1 exist) | 5 | 0.7 | 0.3 GB |
| ZXS3: strength 0, 0.5, 0.75 on the seed-3 held-out arm (the seed with tokens decoded as s) | 3 | 0.4 | 0.2 GB |
| ZXSEEN: strength 0, 0.5, 1.5 on the hybrid SEEN arm | 3 | 0.4 | 0.2 GB |
| SXH / SXF: feature removed on sˤ in the sˤ-held-out hybrid and flat arms; strength 0.5, 1.5 on the hybrid one | 4 | 0.5 | 0.2 GB |
| REL1-PE, REL2-PE: the relational parents' own panel (validity gate 1), fetched by a verified copy | 2 | 0.3 | 10 GB |

Order of worker 1's lane now: sufficiency → XJH panel → extended causal cells → sˤ removal cells → strength sweep →
XZS (training) → second hybrid parent and its arms → peer readouts → q readouts → relational parents' panels.
Every cell accepts any final state of the previous one. Successor keepers are installed on both machines
(`~/fable-upb-staging/keeper_next_20261211/`): when tonight's keeper loop ends, the same command starts again.

Reading rules of the sweep. Per strength, on the SAME tokens: marked rate, twin false alarm, share decoded as the
base (z), share marked AND decoded as the base, decoded as s, deleted, unread; frame caps and duration ratio of the
recordings. Speakers are split in two halves by a hash fixed here (sha256 of "upb-sweep-split/1|speaker", even =
selection, odd = report): any "best strength" is chosen on the selection half and quoted on the report half only.
- **Trade-off supported**: on the report half, some strength below 1 keeps the marked rate within 0.1 of the default
  while raising "marked and decoded as the base" (paired interval excluding zero). → next: the same strength on
  seeds 2-3 and on the seen arm; then a training pilot with a bounded modifier (design D), not before.
- **No trade-off**: "marked and base" is highest at the default or rises monotonically with strength → the base
  loss is not caused by the lane's size; next: the voicing evidence (B) and the interaction-off cell's decoding.
- **Inconclusive**: differences inside their intervals, or the decoding reading fails its own check on real
  recordings (it must give at least 0.8 z on real zˤ and at most 0.1 z-as-s confusion on real z and s).
- **Invalid**: a strength that changes untouched tokens (the plain-twin cells move), or unread tokens above 5 %.
sˤ cells: a drop to the twin's false-alarm level in the hybrid arm and NOT in the flat arm = the two encoders mark
held-out sˤ by different routes (flat not through the feature); a drop in both = the same feature carries it in
both, and the missing hybrid advantage on sˤ is not a difference of mechanism; no drop in the hybrid arm = the
zˤ mechanism does not carry sˤ (the claim stays on zˤ). 57 tokens: wide intervals; the rule is the paired interval.
Not run tonight, by decision: new training variants (D), other modifiers (E: no calibrated probe cell exists for
length, labialisation, palatalisation, aspiration, nasalisation or retroflexion in these panels — the capability
matrix is the prerequisite), new data.

### Corrections to the sweep's reading rules after the science review (22:40 UTC, before any sweep result)
- The interference hypothesis is NOT licensed by seed 1 (its marked tokens are decoded as z as often as the seen
  arm's; no token decoded as s). The sweep is therefore read as a description of the dose-response, and
  **"trade-off supported" cannot be declared from the recogniser's decoding alone**: weakening the pharyngeal lane
  moves the audio towards a plain z, which a recogniser without pharyngealised symbols decodes as z more often
  whatever happened to the base consonant. The acoustic voicing rule failed its calibration, so no independent
  reading exists tonight: the strongest verdict available is "pattern consistent with a trade-off (exploratory)".
- Selection objective, fixed now: on the selection half, the strength with the highest "marked AND decoded as z";
  ONE strength is then read on the report half (not "some strength"). The marked-rate loss is read with its paired
  interval too: "within 0.1" requires the interval's lower end above −0.1, not the point estimate.
- Scaling changes the share of the core after the front normalisation (the lane is larger than the core: 5.28
  against 3.51), and strengths other than 0 and 1 were never seen in training (the random vector costs 0.17 on its
  own): a change of decoding with strength cannot be attributed to "pharyngeal interference" without the untrained-
  modifier cell (`zx_wrong_modifier`, in the extended block) and is reported next to it.
- Cells added: lane removal and half strength on seed 2 (every held-out seed now has both). Not added tonight:
  replacement by a norm-matched random vector at each strength, scaling on plain z, copy-synthesis of real
  recordings (the ceiling of the decoding on codec audio): listed as the controls a trade-off claim still needs.
- The split by speaker leaves about 75 tokens per half and sentences may repeat across halves: stated limits.

## Addendum 3 (04:45 UTC): seed replication of the joint sibilant holdout on worker 2
Worker 2's lane ended at about 04:40 UTC with 19 authorised hours left and nothing admissible to run (the relational
readouts need the scorer that exists only on worker 1; the graded donor exclusion has no audited manifests). The
strongest result of the night (section 16 of the readout: hybrid − flat with neither sibilant emphatic trained) rests
on one seed per arm, so its replication was released there: hybrid and flat arms, acquisition seeds 2 and 3, the
seed-1 commands with only the seed, the run name and the copy of the hybrid parent changed (checked by test);
readouts on both panels on worker 1 at the end of its lane. Generator `experiments/r9/next/make_night6_entries.py`
(reading rule inside, fixed before any result), independent review and dispositions in `reviews/20261212_night6/`.
Released by the ledger gate of stage XZS on worker 2 at 04:45 UTC: budget 61.08 h used, 14.12 h left after the
stage's 4.8 h estimate; no blocking finding, no evidence problem. Worker-1 entries added after the gate passed.
