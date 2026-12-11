Focused SCIENTIFIC review. Do not call any tool: everything is inlined; answer from this text only. Be adversarial and concrete; no general advice.

A TTS backbone with a phonetic encoder (hybrid arm: additive core vector of the base segment + a gated modifier lane + a small interaction term). Kabyle was acquired in 1,000 steps with the emphatic zˤ held out. Tonight's intervention results and an exploratory identity reading are in NIGHT_READOUT.md; the plan and the reading rules of the experiments now queued are in NIGHT_PLAN.md (the addendum at its end is the newest part); READOUT.md is the day's replication readout.

New hypothesis under review: "the modifier lane causally controls pharyngeal marking of held-out zˤ, and at its trained strength it interferes with base-consonant identity / voicing".

Answer, numbered:
1. Is that hypothesis licensed by the tables, or is there a simpler explanation of each observation (probe behaviour, recogniser behaviour on pharyngealised audio, seed noise, the held-out arm simply being less trained on z in emphatic contexts, the 0.87 ceiling on real speech)? List the alternatives and the cheapest measurement that separates each from the hypothesis.
2. The modifier-strength sweep (addendum): is the design able to show a trade-off? Problems with scaling the gated lane contribution at inference (off-distribution inputs, the norm-matched random-vector control costing 0.17), with the selection / report split by speaker, with reading "decoded as z" from a recogniser without pharyngealised symbols? What control cells are missing (e.g. scaling an UNRELATED trained modifier on the same token, scaling on plain z, a random vector at each norm)?
3. Voicing: the recogniser decodes s for 22 of 150 zˤ tokens of one seed. What independent ACOUSTIC evidence of devoicing would you accept (measurements on the consonant span, how to calibrate them on real z / s / zˤ / sˤ, minimum counts), and what would make you call it a recogniser artefact?
4. zˤ against sˤ: hybrid and flat both mark held-out sˤ (~0.5) while only hybrid marks held-out zˤ. Rank the explanations (donor exposure asymmetry, flat's shared pharyngeal column, acoustic salience of the contrast in voiceless sibilants, probe cell reliability on 57 tokens, context / speaker effects) and say which of the queued cells discriminates which, and what remains untested.
5. A simpler, more disentangled hybrid (interaction term removed, bounded or normalised modifier contribution, identity-preserving constraint, local contrast supervision): which ONE pilot would you run first given about 8 GPU-hours (a parent is 2.2 h, an acquisition arm with readouts 0.9 h), with which matched control, and what result would make you abandon the direction?
6. Anything in the reading rules of the addendum that would let a result be over-read.
End with the three most valuable next experiments in order.


===== FILE: reviews/20261211_evening/NIGHT_READOUT.md =====
# Night of 2026-12-11/12: results as they are read (appended; reading rules in NIGHT_PLAN.md)

Rates are "judged marked at the expected position" by the pair probe unless a line says otherwise. Tables:
`results/night/iv_tables/`, `results/night/identity/`. Paired differences: speaker bootstrap on common tokens.

## 1. Necessity on zˤ — hybrid zˤ-held-out arm, whole held-out panel (read 22:10 UTC)
150 marked tokens (122 speakers), 24 plain-twin tokens; every token scored under every intervention (unread 0).

| intervention at inference | marked rate on zˤ | paired difference from untouched | false alarm on plain z |
|---|---|---|---|
| none | 0.727 [0.656, 0.794] | — | 0.042 |
| pharyngeal feature removed (lane and interaction input) | 0.073 [0.033, 0.117] | −0.653 [−0.729, −0.577] | 0.000 |
| modifier lane's contribution removed (feature still read by the interaction term) | 0.087 [0.045, 0.132] | −0.640 [−0.715, −0.564] | 0.000 |
| interaction term off | 0.693 [0.620, 0.763] | −0.033 [−0.084, +0.013] | 0.042 |
| norm-matched random vector ADDED to the marked token | 0.553 [0.472, 0.632] | −0.173 [−0.240, −0.113] | 0.000 |
| encoder OUTPUT of the token replaced by plain z's | 0.067 [0.028, 0.108] | −0.660 [−0.735, −0.583] | 0.000 |
| encoder outputs of the NEIGHBOURS replaced | 0.667 [0.593, 0.738] | −0.060 [−0.103, −0.021] | 0.042 |

Reading, by the rules written before:
- **Necessity SUPPORTED**: removing the feature brings the rate to the plain twin's false-alarm level with no unread
  token, and a random vector of the same size costs 0.17, not 0.65: the drop is not fragility to a perturbation of
  that size (the model is somewhat sensitive to it: 0.17 is not zero).
- **Path**: the modifier lane carries it; the interaction term's contribution is not distinguishable from zero here
  (−0.03, interval spanning zero: not an equivalence).
- **Where**: at the token. Replacing the token's own encoder output removes the effect; replacing its neighbours'
  costs 0.06 (interval excluding zero: a small contextual contribution, not co-necessity).
- Not licensed by this table: sufficiency (the plain-z injection cells are running), composition, identity.

## 2. What the recogniser decodes at the zˤ position (EXPLORATORY: not the calibrated identity rule)
The phone recogniser has no pharyngealised symbols; its free decoding, aligned to the expected phones, says whether
the consonant at the position is decoded as the BASE z, as another consonant, or is missing. The row of real
recordings is the ceiling of this reading. No threshold, no copy-synthesis condition, no held-out split: counts only.

| system (150 zˤ tokens each) | decoded as z | marked AND decoded as z | marked, decoded otherwise | decoded s | deleted |
|---|---|---|---|---|---|
| real recordings | 0.87 | 121 (0.81) | 18 | 2 | 1 |
| hybrid parent (no Kabyle) | 0.77 | 31 | 7 | 19 | 4 |
| hybrid seen arm | 0.78 | 112 (0.75) | 30 | 0 | 4 |
| hybrid held-out, seed 1 | 0.75 | 78 (0.52) | 31 | 0 | 10 |
| hybrid held-out, seed 2 | 0.67 | 69 (0.46) | 37 | 11 | 6 |
| hybrid held-out, seed 3 | 0.53 | 66 (0.44) | 56 | 22 | 8 |
| flat seen arm | 0.78 | 86 (0.57) | 29 | 0 | 4 |
| flat held-out | 0.77 | 22 (0.15) | 8 | 4 | 0 |
| shuffled held-out, seed 1 (NDR-01) | 0.09 | 0 | 33 | 19 | 30 |
| atomic held-out (`<unk>` row) | 0.02 | 1 | 62 | 0 | 21 |
| hybrid held-out, modifier lane removed | 0.87 | 10 | 3 | 0 | 1 |
| hybrid held-out, output replaced by z's | 0.85 | 7 | 3 | 5 | 0 |
| hybrid held-out, random vector added | 0.69 | 58 | 25 | 11 | 7 |
| hybrid held-out, interaction off | 0.72 | 80 | 24 | 0 | 10 |

Reading (exploratory; every sentence needs the calibrated rule before it is a finding):
- The modifier probe alone overstates the held-out result as a statement about the SEGMENT: of the hybrid held-out
  tokens judged marked (0.71-0.81), those also decoded as z are 0.44-0.52 of all tokens, against 0.81 on real
  recordings and 0.75 for the hybrid seen arm. Still three times the flat held-out arm (0.15).
- Seed 3, the seed with the highest marked rate (0.81), is the one with the fewest z decodings (0.53) and 22 tokens
  decoded as s: part of its marked tokens look devoiced. The three seeds differ more on this reading than on the probe.
- **The atomic `<unk>` arm's 0.42 and the shuffled arm's marked tokens are not z**: 1 and 0 tokens are marked and
  decoded as z. Whatever those arms produce at the position, the recogniser does not hear the base consonant. This
  is direct support for "not a floor of the segment" and, for the shuffled arm, for reading NDR-01 as a control
  that produces another sound.
- Removing the modifier lane gives the decoding profile of real plain z (0.87 as z, 13 marked): the intervention
  yields a plain z, not a damaged token.


===== FILE: reviews/20261211_evening/NIGHT_PLAN.md =====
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


===== FILE: reviews/20261211_evening/READOUT.md =====
# Readout of the autonomous day queue of 2026-12-11 (read 20:10-20:40 UTC, both workers)

Sources: `results/w1/` (worker 1 `summaries/day_20261211/`), `results/w2/` (reuse tables produced tonight from
existing panel outputs), `results/budget_20261211T2012Z.json`. Nothing was re-run. Rates are "judged marked at the
expected position" by the pinned pair probe: modifier detection, NOT consonant identity (ledger NDR-02).
Intervals: 95 % bootstrap over speakers/sentences as written by the day tools; a paired difference is over common
tokens. In sections 1 and 2 coverage was complete unless stated (missing-token bounds equal the point estimate);
sections 3 and 4 quote cells of the standard tables, whose coverage is in the source files.

Corrected on 2026-12-11 21:10 UTC after two independent reviews (`review/`): wording only, no number changed.

## Queue and budget state
- Worker 1 lane `dgx1r9x`: 254 entries, 223 PASS, 13 FAILED, 18 HELD. Worker 2 lane `dgx2r9z`: 116 entries, 101 PASS,
  8 FAILED, 7 HELD. **No entry failed after 05:46 UTC**: every FAILED entry is one already recorded (R10p-XZ-*,
  R10n-C6ZA-* evaluations: OWN-39 / OWN-40; R10c-FLAT-A4K-TRAIN; R9-R3-RESUME-SMOKE-B). The HELD entries are the
  older superseded ones. Both queues ran to their end (last finish 15:14 UTC worker 1, 14:53 UTC worker 2).
- Budget guard, both lanes, prefix R10: **44.82 of 60 GPU-hours used, 15.18 remaining** (worker 1 23.87 h over 200
  entries, worker 2 20.45 h over 100, 0.5 h peer margin).
- Disk free: worker 1 226 GB, worker 2 414 GB (reserve 100 GB).

## 1. Held-out zˤ: replication over three acquisition seeds
Panel: 150 marked tokens (122 speakers), 24 plain-twin tokens (22 speakers); scored 150/150 and 24/24 in every arm
except the atomic seen arm (149/150, 23/24). Seeds 2 and 3 of each encoder continue the SAME parent as seed 1 (and,
for the shuffled arm, the same map): the three seeds measure acquisition noise, not parent-to-parent variance.

| arm (zˤ held out) | seed | recall | twin false alarm | recall − FA |
|---|---|---|---|---|
| hybrid | 1 | 0.727 [0.656, 0.795] | 0.042 [0.000, 0.136] | 0.685 [0.566, 0.780] |
| hybrid | 2 | 0.707 [0.634, 0.776] | 0.000 | 0.707 [0.633, 0.779] |
| hybrid | 3 | 0.813 [0.752, 0.872] | 0.083 [0.000, 0.227] | 0.730 [0.588, 0.840] |
| flat | 1 | 0.200 [0.140, 0.264] | 0.042 | 0.158 [0.033, 0.252] |
| flat | 2 | 0.087 [0.044, 0.138] | 0.000 | 0.087 [0.041, 0.138] |
| flat | 3 | 0.180 [0.124, 0.240] | 0.042 | 0.138 [0.032, 0.223] |
| shuffled (NDR-01) | 1 | 0.220 [0.155, 0.288] | 0.000 | 0.220 [0.154, 0.289] |
| shuffled (NDR-01) | 2 | 0.453 [0.370, 0.537] | 0.042 | 0.412 [0.300, 0.516] |
| shuffled (NDR-01) | 3 | 0.500 [0.421, 0.580] | 0.042 | 0.458 [0.336, 0.561] |
| atomic (`<unk>` row) | 1 | 0.420 [0.338, 0.503] | 0.042 | 0.378 [0.253, 0.483] |
| atomic, analogical row | 1 | 0.273 [0.203, 0.350] | 0.083 | 0.190 [0.042, 0.313] |

Seen arms (zˤ in training), recall / FA: hybrid 0.947 / 0.333, 0.840 / 0.042, 0.907 / 0.042; flat 0.767, 0.620,
0.873 (FA 0); shuffled 0.773, 0.793, 0.920; atomic 0.403 (FA 0). Parents: hybrid 0.253 / 0.208, flat 0.347 / 0.292,
shuffled 0.227 / 0.250, atomic 0.320 / 0.167 (the interval of recall − FA contains zero in all four parents, on 24
plain tokens: low power, not a demonstration that the parents do not separate the pair).

Paired differences of held-out (recall − FA), same seed: hybrid − flat +0.527 [0.387, 0.669], +0.620
[0.535, 0.703], +0.592 [0.472, 0.691]; hybrid − shuffled +0.465 [0.339, 0.570], +0.295 [0.185, 0.412], +0.272
[0.141, 0.381]; hybrid − atomic (seed 1 atomic) +0.307 [0.146, 0.464], +0.328 [0.208, 0.471], +0.352
[0.220, 0.468]. Fraction of the supervised gain recovered without the segment: hybrid 0.68, 0.77, 0.86; flat
negative on all three seeds (held-out RECALL below the flat parent's; the flat parent's false alarm is 0.29 and
falls to 0.00-0.04, so flat's recall − FA rises from +0.06 to +0.09 … +0.16: both must be read).

Reading:
- **MEASURED, replicated over 3 acquisition seeds of one parent**: with zˤ absent from acquisition, the hybrid arm
  marks it at 0.71-0.81 with a twin false alarm of 0.00-0.08; flat stays at 0.09-0.20. The decision rule written
  before the results ("3 of 3 hybrid held-out seeds above flat and atomic", same-seed pairing) is met against flat
  on 3 of 3 seeds; against atomic only seed 1 exists (seeds 2-3 of hybrid are compared with it), and the atomic
  arm is not a clean floor (below).
- **Shuffled arm, under NDR-01**: the map leaves every emphatic with its TRUE vector, so this arm is not a
  no-structure control for zˤ. Its held-out rate moves from 0.22 to 0.45-0.50 across seeds: acquisition noise in
  this arm is as large as its distance from flat, and no single-factor reading of hybrid − shuffled is licensed.
  What can be said: an arm whose emphatics keep true vectors while their plain twins are deranged (z has the
  vector of ʁ: the minimal pair is broken), on a deranged parent, reaches an intermediate rate.
- **Atomic arm**: the plain `<unk>` row scores 0.42 on held-out zˤ, above its own SEEN arm (0.40) and above the
  analogical row (0.27). This does not show that an atomic row carries the segment: measured the same evening (`VALIDATION.md`), the rows
  the atomic arm adds for Kabyle start as copies of `<unk>` and stay at cosine 0.99 with it, so zˤ read through
  `<unk>` is read through a generic new-Kabyle row. Other explanations are not excluded. No statement about an "atomic floor" before `unk_drift`
  (ledger NR5-04).
- Seed 1 of the hybrid SEEN arm has a twin false alarm of 0.33 (8 of 24), seeds 2-3 have 0.04: the seen arm's
  specificity is seed-dependent on 24 plain tokens.
- Not shown, unchanged: consonant identity, mechanism (necessity / sufficiency are tonight's interventions),
  parent-to-parent variance, absence of exposure in the base model.

## 2. Second held-out segment sˤ (one seed per encoder)
Panel: 57 marked tokens (53 speakers), 45 plain-twin tokens (24 speakers), all scored (flat parent 44/45 plain).

| arm | parent R / FA | seen R / FA | held-out R / FA | held-out recall − FA |
|---|---|---|---|---|
| hybrid | 0.140 / 0.133 | 0.684 / 0.133 | 0.509 [0.370, 0.648] / 0.044 | 0.464 [0.314, 0.604] |
| flat | 0.316 / 0.227 | 0.491 / 0.089 | 0.456 [0.333, 0.593] / 0.089 | 0.367 [0.202, 0.524] |
| shuffled (NDR-01) | 0.158 / 0.133 | 0.509 / 0.044 | 0.474 [0.345, 0.597] / 0.089 | 0.385 [0.233, 0.521] |

Paired held-out (recall − FA): hybrid − flat +0.097 [−0.063, 0.272]; hybrid − shuffled +0.080 [−0.147, 0.306].
Hybrid seen − flat seen recall +0.193 [0.036, 0.339].

Reading:
- The hybrid arm again marks a segment it never saw (0.51 against a parent at 0.14, false alarm 0.04).
- **The hybrid advantage over flat is NOT replicated on sˤ**: flat and shuffled reach about the same held-out rate.
  The interval contains zero and is wide (57 tokens): this is neither a difference nor an equivalence.
- By the rule written before the results, the composition claim does not generalise from this evidence: it stays
  "zˤ, one parent". The joint holdout (XJH) gains priority; the uvular one (XQH) is not a held-out segment for the parents (q is
  in 13 pretraining rows, `VALIDATION.md`) and must be designed as rare-capability acquisition.
- HYPOTHESIS for the asymmetry (not tested): when sˤ is held out, acquisition still contains zˤ (131 tokens), the
  nearest emphatic (same place and manner, voicing differs), and any encoder with a shared pharyngeal dimension can
  interpolate; when zˤ is held out, the only sibilant emphatic left is sˤ (42 tokens). The joint holdout
  (zˤ and ðˤ excluded) and the uvular holdout separate "nearest-neighbour interpolation" from "modifier applied to
  an unseen base".

## 3. Cross-voice reuse panels of the hybrid arms (worker 2; tables built tonight)
The day table tool listed only `FLAT-R10*` panels, so the two hybrid panels had been generated and scored but not
tabulated; `results/w2/reuse_HYBRID-*.txt` are produced by the same `reuse_table.py` on the existing outputs.
Hybrid zˤ-held-out arm: Kabyle text and voice q|k 0.63 / 0.00 (38:17 tokens), zˤ|z 0.73 / 0.06 (11:16); Kabyle text
under a host voice (host id) q|k 0.42, zˤ|z 0.91 / 0.19; frame caps rise from 5 to 17 of 100. Host text, edited
minus control twin: q|k +0.16 [0.03, 0.28] under the host voice and +0.33 [0.17, 0.50] under the Kabyle voice;
zˤ|z +0.10 [−0.10, 0.30] and +0.25 [0.06, 0.50].
Reading: **INCONCLUSIVE**, as for the flat arms (NDR-08): 11-38 tokens per cell, the probe's validity under a voice
change is not bounded on real speech, and the donor-voice cell must be read first. The pattern is the same as in the
flat arms (lower q under host voices); no statement on voice independence.

## 4. Stopping at threshold −3 (hybrid zˤ-held-out arm; exploratory)
Frame caps, served rule → threshold −3: Kabyle 8/200 → 2/200; host 34/168 → 12/168; Kabyle voice 0/89 → 0/89;
preservation 51/188 → 16/188. Of the 51 served caps on the preservation set, 35 now stop; no item is cut
(truncation check, 8 languages, all calibrated); mean phone-error change −0.001. Kabyle pair cells on common
sentences: q|k unchanged (0.764 / 0.000), ħ|h recall unchanged with one more twin false alarm (1 of 13), zˤ|z
−0.053 [−0.167, 0.000] (19 tokens), sˤ|s −0.111 [−0.333, 0.000] (9 tokens).
Reading: a lower threshold removes about two thirds of the caps without measured truncation; the emphatic cells are
too small to exclude a small recall cost. It is a decoding setting, not a repaired head: the D1-style refit remains
the candidate fix.

## 5. Listening laboratory and report
`R10r-LAB-GEN-hybrid-seen`, `-hybrid-parent`, `R10r-LAB-BUILD`: PASS; pack `listen_v1` rebuilt (52 cases, 416 cells:
350 with audio, 66 missing), served on the lab network. Token classes on the pack's cases: hybrid held-out marked
and flat not 81; both 24; neither 36; flat only 4. The report HTML was rebuilt by the day job with all eleven
systems of the zˤ panel and the three of the sˤ panel.

## Not available from the day queue
- No relational shuffled control (prepared, not run); no identity readout; no necessity / sufficiency table.
- Flat cross-voice reuse entries `R10n-REUSE-FLAT-*` remain HELD (superseded by the `R10p-REUSE-*` runs, PASS).


===== FILE: reviews/20261211_evening/VALIDATION.md =====
# First execution of the code of 2026-12-11 on a worker (evening of 2026-12-11)

Worker 1, staging `~/fable-upb-staging/gap_cycle_20261211` (one staging = one revision; failed stagings are kept
beside it as `gap_cycle_20261211.failed_rev*`). Evidence copied here: `validation_cpu/`, `validation_gpu/`, `prep/`.
Ledger findings HW-01 … HW-08. The ledger has no registered evidence id for these runs, so the findings they close
are PATCHED there, with what ran in the note.

## CPU validation (`run_validation_cpu.sh`, 18 steps)

| run | revision | result | what failed |
|---|---|---|---|
| 1 | `86ad941` | FAILED (11 of 18 steps) | two tensor tests contradicted guards added after they were written (HW-01); the compatibility check crashed on the hybrid and shuffled arms (HW-02); the shuffled parent was named by its path on the other worker, six steps (HW-03); the flat check's texts held no sˤ (HW-04); the identity extractor took the references' files too (HW-05) |
| 2 | `55f4de0` | FAILED (1 step) | identity extractor (HW-05) |
| 3 | `7e7b822` | **COMPLETE** | — |

None of the failures was in the intervention arithmetic. What run 3 establishes, on real checkpoints:
- 267 unit tests pass on the worker, the tensor suite included (null intervention bit-identical in three arms,
  locality at the front, component scales, refusals).
- The `upbn` sources beside the evaluator are the ones the training run recorded (three file hashes equal).
- Hybrid held-out checkpoint: null and non-selecting specifications bit-identical; the two identity specifications
  (factors 1, dose 0) change nothing on 34 selected tokens; each of the 19 active specifications selects tokens,
  changes the encoder output of the texts that hold them, stays finite and leaves unselected tokens' front
  bit-identical. Flat checkpoint: both flat specifications likewise.
- The shuffled parent's map equals the acquisition arm's, byte for byte. Audit on the Kabyle inventories: for zˤ|z the
  marked member keeps its true vector, the plain member has another segment's (z → ʁ): the minimal pair does not
  survive (NDR-01 as measured, `validation_cpu/shuffle_audit_*.json`).
- Derivation tools: a head with bias + 1 is written as given, every other entry of the checkpoint equal; the
  derived shuffled parent with the consistent map likewise.
- Identity extractor: 146 files, 738 tokens, none missing. Format and coverage only — identity is NOT calibrated.

## GPU smokes (queue entries `R10v-GAP-*`, 8 rows, hybrid held-out checkpoint; all PASS, content read)

| entry | result |
|---|---|
| BASE | pinned evaluator alone, contract checks PASS, 8 records |
| PARITY | null, front recomputed with factors 1, output site with dose 0: each **bit-identical** to BASE (audio hash, EOS traces, frames), 8 of 8 records |
| CAUSAL | seven interventions: the 4 recordings that hold zˤ change, the 4 that do not are bit-identical, in every one; checkpoint unchanged |
| EOSDUMP | head-silenced dump contains the served traces of 8 of 8 records and replays to the served stops (all 8 stopped before the cap) |

Limits, unchanged from the runbook: 8 rows; the flat arm, the gate and interaction operations and the language
override ran on CPU with real checkpoints, not on GPU; the quarantine path was not provoked on a real run.

## CPU preparation (`run_prep_cpu.sh`, 18 steps, COMPLETE)

- **Exposure (second audit)**: zˤ — parents' corpus 0 hits in 11,412 rows; kept donor rows 6 sequences `z ʕ` in 3
  rows of 8,894. Joint holdout {zˤ, ðˤ} — 24 `ð ʕ` and 2 `z ʕ` in 13 rows of 6,251. These are a plain consonant
  followed by the pharyngeal consonant, not another spelling of the emphatic (no ẓ / ḍ in those rows' orthography):
  a coarticulation limit shared by every arm. **q — 13 rows of the parents' corpus hold q: the uvular holdout is not
  a held-out segment for the parents and its stage (XQH) is not released** (HW-08). The base model's own
  pretraining data is not audited in any case.
- **Atomic `<unk>` row**: the 26 rows the atomic arm added for Kabyle start as copies of `<unk>` (cosine 0.996-0.999
  with it in the parent) and are still at 0.991-0.997 after 1,000 steps; `<unk>` itself moved 0.41 (three times the
  median move of the 229 shared rows). So in the atomic held-out arm zˤ is read through a row that is nearly the
  trained emphatics' rows: its 0.42 is "a generic new Kabyle segment", not a no-information floor, and the atomic
  SEEN arm (0.40) barely separates its rows in 1,000 steps.
- **Sizes on the hybrid held-out arm** (zˤ against z): core 3.51, gated modifier lane 5.28 (gate 0.88, scale 0.78),
  interaction term 0.05 on the marked segment: the lane's contribution is about 110 times the interaction term's.
  An untrained modifier (labialised) gives the same lane size (5.38): size alone says nothing about training.
- Plain-twin panel: 104 rows, 118 plain z tokens, 89 speakers, no emphatic in the sentence (51 prompts hold one).
- Relational shuffled maps (two seeds) and full maps (two seeds): COMPLETE, no identity unit, no token with a true
  vector; relational keeps the modifier lane true on every token. Unshared-modifier map and derived parent: COMPLETE.

## Released after this validation
Worker 1: canaries of the causal table and of the EOS dump, then the necessity / sufficiency chain. Worker 2: joint
holdout XJH through its ledger gate (the hybrid parent copied there and verified, HW-06).


===== FILE: upbn/encoder.py =====
"""UPB-native prefix encoders with a shared back end and an expandable language channel.

Four arms differ ONLY in how a segment becomes a d_enc vector; segmentation, word boundaries, stress,
unknown handling, language conditioning, context blocks and output projection are shared:

* `atomic_fixed`       - segment lookup. Repairs the 2026-12-05 atomic control: unseen segments fall back to
                         their stress-free base and then to a trained <unk> row (never the padding zero), and
                         word boundaries + stress enter through the same 4 bits the feature arms see.
* `flat_v2`            - the schema-v2 87-D vector through the original two-layer MLP (baseline).
* `hybrid_v3`          - schema v3: strictly additive featural core, explicit gated modifier lane, and a
                         low-rank interaction residual that is dropped per segment during training.
* `hybrid_v3_shuffled` - `hybrid_v3` with a deranged segment -> feature mapping (same capacity and density).

Language conditioning is a low-rank FiLM: gamma = w(lang) B_gamma, beta = w(lang) B_beta, with w(null) = 0
enforced structurally. `add_language` appends one row of w; existing rows, every other tensor and the
optimiser moments are untouched, so old languages are bit-identical after an expansion. A language missing
from the mapping is never silently treated as known: it is generated as null and counted, or refused.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from . import phonetics_v2 as v2
from . import schema_v3 as v3

ARMS = ("atomic_fixed", "flat_v2", "hybrid_v3", "hybrid_v3_shuffled")
ENCODER_SCHEMA = "upbn/1"
PROSODY_BITS = 4  # word_initial, word_final, stress_primary, stress_secondary
PAD, UNK = 0, 1


class UnknownLanguage(ValueError):
    pass


@dataclass
class EncoderConfig:
    arm: str
    d_model: int = 1024
    d_enc: int = 256
    target_norm: float = 32.0
    lang_dropout: float = 0.4
    lang_rank: int = 16
    languages: list[str] = field(default_factory=list)          # append-only; id = index + 1, 0 = null
    profiles: dict[str, dict] = field(default_factory=dict)     # schema-v3 annotation profile per language
    atomic_vocab: list[str] = field(default_factory=list)
    shuffle_map: dict[str, str] = field(default_factory=dict)
    interaction_rank: int = 32
    interaction_dropout: float = 0.3
    unk_dropout: float = 0.01
    stress: str = "attach"

    def to_json(self) -> dict:
        return {"encoder_schema": ENCODER_SCHEMA, **self.__dict__}

    @classmethod
    def from_json(cls, d: dict) -> "EncoderConfig":
        if d.get("encoder_schema") != ENCODER_SCHEMA:
            raise ValueError(f"not a {ENCODER_SCHEMA} encoder config: {d.get('encoder_schema')!r}")
        return cls(**{k: v for k, v in d.items() if k != "encoder_schema"})

    @property
    def segmenter(self) -> v2.SegmenterConfig:
        return v2.SegmenterConfig(stress=self.stress, feature_version=2)


class ContextBlock(nn.Module):
    """Mask-safe depthwise ConvNeXt block over the segment sequence (same as the 2026-12-01 encoder)."""

    def __init__(self, dim: int, kernel_size: int, expansion: int = 2):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-5)
        self.pw1 = nn.Linear(dim, dim * expansion)
        self.pw2 = nn.Linear(dim * expansion, dim)
        self.res_scale = nn.Parameter(torch.full((dim,), 0.5))

    def forward(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        h = self.dwconv((x * m).transpose(1, 2)).transpose(1, 2) * m
        h = self.pw2(F.gelu(self.pw1(self.norm(h)), approximate="tanh"))
        return (x + h * self.res_scale) * m


class LowRankLanguageFiLM(nn.Module):
    def __init__(self, n_languages: int, dim: int, rank: int, dropout: float):
        super().__init__()
        self.dropout = float(dropout)
        self.w = nn.Parameter(torch.zeros(n_languages + 1, rank))
        self.basis_gamma = nn.Parameter(torch.randn(rank, dim) * 0.05)
        self.basis_beta = nn.Parameter(torch.randn(rank, dim) * 0.05)

    def forward(self, x: torch.Tensor, lang_ids: torch.Tensor) -> torch.Tensor:
        ids = lang_ids.to(x.device).long()
        if self.training and self.dropout > 0:
            ids = torch.where(torch.rand(ids.shape, device=ids.device) < self.dropout, torch.zeros_like(ids), ids)
        w = self.w[ids] * (ids != 0).to(x.dtype)[:, None]          # null row is identity by construction
        return x * (1.0 + (w @ self.basis_gamma)[:, None, :]) + (w @ self.basis_beta)[:, None, :]


def _strip_stress(seg: str) -> tuple[str, str]:
    marks = "".join(ch for ch in seg if ch in v2.STRESS)
    return marks, v2.base_segment_key(seg)


class UPBEncoder(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        if cfg.arm not in ARMS:
            raise ValueError(f"unknown arm {cfg.arm!r}; expected one of {ARMS}")
        self.cfg, self.arm = cfg, cfg.arm
        d = cfg.d_enc
        self.seg_to_id = {s: i + 2 for i, s in enumerate(cfg.atomic_vocab)}
        if self.arm == "atomic_fixed":
            self.atomic = nn.Embedding(len(cfg.atomic_vocab) + 2, d, padding_idx=PAD)
            nn.init.normal_(self.atomic.weight, std=0.5)
            with torch.no_grad():
                self.atomic.weight[PAD].zero_()
            self.prosody = nn.Linear(PROSODY_BITS, d, bias=False)
        elif self.arm == "flat_v2":
            self.feat_mlp = nn.Sequential(nn.Linear(v2.FEATURE_DIM, d), nn.LayerNorm(d, eps=1e-5),
                                          nn.GELU(approximate="tanh"), nn.Linear(d, d))
        else:
            a, b = v3.LANES["modifier"]
            self.n_mod = b - a
            self.additive = nn.Linear(v3.FEATURE_DIM - self.n_mod, d, bias=False)   # core + tone + state + unknown
            self.modifier = nn.Parameter(torch.randn(self.n_mod, d) * 0.5)
            self.mod_gate = nn.Linear(d, self.n_mod)
            nn.init.zeros_(self.mod_gate.weight)
            nn.init.constant_(self.mod_gate.bias, 2.0)
            self.mod_scale = nn.Parameter(torch.tensor(1.0))
            self.inter_in = nn.Linear(v3.FEATURE_DIM, cfg.interaction_rank)
            self.inter_out = nn.Linear(cfg.interaction_rank, d, bias=False)
            nn.init.zeros_(self.inter_out.weight)                                  # starts strictly additive
        self.front_norm = nn.LayerNorm(d, eps=1e-5)
        self.lang_film = LowRankLanguageFiLM(len(cfg.languages), d, cfg.lang_rank, cfg.lang_dropout)
        self.ctx_blocks = nn.ModuleList([ContextBlock(d, 3), ContextBlock(d, 5)])
        self.out_norm = nn.LayerNorm(d, eps=1e-5)
        self.out_proj = nn.Linear(d, cfg.d_model)
        self.out_gain = nn.Parameter(torch.tensor(float(cfg.target_norm)))

    # ------------------------------------------------------------------ construction

    @classmethod
    def build_for_corpus(cls, arm: str, train_rows: list[dict], *, seed: int, **kw) -> "UPBEncoder":
        seg_cfg = v2.SegmenterConfig(stress=kw.get("stress", "attach"), feature_version=2)
        languages = sorted({str(r["language"]) for r in train_rows if r.get("language")})
        by_lang: dict[str, list[str]] = {lg: [] for lg in languages}
        vocab: set[str] = set()
        for r in train_rows:
            by_lang[str(r["language"])].append(r["ipa"])
            for tok in v2.segment_utterance(r["ipa"], seg_cfg):
                vocab.update((tok.text, v2.base_segment_key(tok.text)))
        shuffle = {}
        if arm == "hybrid_v3_shuffled":
            shuffle = v2.build_feature_derangement(sorted({v2.base_segment_key(s) for s in vocab}), seed=seed)
        cfg = EncoderConfig(arm=arm, languages=languages, atomic_vocab=sorted(vocab), shuffle_map=shuffle,
                            profiles={lg: v3.profile_from_rows(lg, by_lang[lg]) for lg in languages}, **kw)
        return cls(cfg)

    def lang_id(self, language: str | None) -> int:
        return 0 if language is None else self.cfg.languages.index(language) + 1 if language in self.cfg.languages else -1

    def add_language(self, language: str, *, profile: dict | None = None, init_from: list[str] | None = None,
                     optimizer: torch.optim.Optimizer | None = None) -> int:
        """Append one language. Old rows are untouched; the new row is zero (identical to null) or the mean of
        `init_from` rows (typological initialisation). Adam moments of the grown tensor are zero-padded."""
        if language in self.cfg.languages:
            raise ValueError(f"language {language!r} already registered")
        old = self.lang_film.w
        row = torch.zeros(1, old.shape[1], device=old.device, dtype=old.dtype)
        if init_from:
            missing = [x for x in init_from if x not in self.cfg.languages]
            if missing:
                raise UnknownLanguage(f"cannot initialise from unregistered languages {missing}")
            row = old.detach()[[self.lang_id(x) for x in init_from]].mean(0, keepdim=True)
        new = nn.Parameter(torch.cat([old.detach(), row], dim=0))
        if optimizer is not None:
            for group in optimizer.param_groups:
                for i, p in enumerate(group["params"]):
                    if p is old:
                        group["params"][i] = new
            if old in optimizer.state:
                state = optimizer.state.pop(old)
                optimizer.state[new] = {k: (torch.cat([t, torch.zeros_like(row)], dim=0)
                                            if torch.is_tensor(t) and t.shape == old.shape else t)
                                        for k, t in state.items()}
        self.lang_film.w = new
        self.cfg.languages.append(language)
        self.cfg.profiles[language] = dict(profile) if profile else dict(v3.NULL_PROFILE)
        return len(self.cfg.languages)

    def atomic_keys_of(self, texts: list[str]) -> list[str]:
        """Stress-free segment keys of `texts`, in first-seen order: the fallback key featurize_texts uses for a segment
        whose exact (possibly stressed) text is not in the vocabulary. Length marks are part of the key (a geminate is
        its own row, as in the parent's vocabulary)."""
        out: dict[str, None] = {}
        for t in texts:
            for tok in v2.segment_utterance(t, self.cfg.segmenter):
                base = _strip_stress(tok.text)[1]
                if base:
                    out.setdefault(base, None)
        return list(out)

    def add_segments(self, segments: list[str]) -> list[str]:
        """Atomic arm only (revision 5, audit ledger OWN-28): append one vocabulary row per segment the vocabulary
        does not have, in the given order. A new row is a COPY of the <unk> row, i.e. of the row the segment used until
        now, so the encoder's output for every text is bit-identical right after the extension (the extension changes
        what CAN be learned, not what the parent computes). Existing rows and ids are untouched. Must be called before
        the optimiser is built (as add_language without an optimiser). -> the segments actually added."""
        if self.arm != "atomic_fixed":
            raise ValueError("add_segments is defined for the atomic arm only")
        stressed = [x for x in segments if _strip_stress(x)[0]]
        if stressed:                                            # a stressed key would stop falling back to its base row: not a copy of what it used before
            raise ValueError(f"add_segments takes stress-free keys (atomic_keys_of); got {stressed[:3]}")
        new = [x for x in dict.fromkeys(segments) if x and x not in self.seg_to_id]
        if not new:
            return []
        old = self.atomic.weight.detach()
        # built from the tensors themselves: no random initialisation is drawn (the random stream of the run is untouched)
        weight = torch.cat([old, old[UNK].unsqueeze(0).expand(len(new), -1)], dim=0).clone()
        grown = nn.Embedding(weight.shape[0], weight.shape[1], padding_idx=PAD, _weight=weight)
        grown.weight.requires_grad_(self.atomic.weight.requires_grad)
        self.atomic = grown
        vocab = list(self.cfg.atomic_vocab)                     # a new list: a configuration object shared with another encoder is not edited
        for x in new:
            self.seg_to_id[x] = len(vocab) + 2
            vocab.append(x)
        self.cfg.atomic_vocab = vocab
        return new

    # ------------------------------------------------------------------ featurisation

    def featurize_texts(self, texts: list[str], languages: list[str | None] | None = None,
                        device: torch.device | None = None, unknown_language: str = "error") -> dict:
        dev = device if device is not None else self.out_gain.device
        languages = languages if languages is not None else [None] * len(texts)
        toks = [v2.segment_utterance(t, self.cfg.segmenter) for t in texts]
        B, L = len(texts), max(1, max(len(t) for t in toks))
        dim = {"flat_v2": v2.FEATURE_DIM, "atomic_fixed": PROSODY_BITS}.get(self.arm, v3.FEATURE_DIM)
        feats = torch.zeros(B, L, dim)
        seg_ids = torch.zeros(B, L, dtype=torch.long)
        mask = torch.zeros(B, L, dtype=torch.bool)
        lang_ids = torch.zeros(B, dtype=torch.long)
        stats = {"segments": 0, "atomic_fallback_base": 0, "atomic_unknown": 0, "unknown_symbol": 0,
                 "unknown_language_rows": 0}
        for b, (tl, lg) in enumerate(zip(toks, languages)):
            lid = self.lang_id(lg)
            if lid < 0:
                if unknown_language == "error":
                    raise UnknownLanguage(f"language {lg!r} is not in the encoder mapping {self.cfg.languages}")
                stats["unknown_language_rows"] += 1
                lid, lg = 0, None
            lang_ids[b] = lid
            profile = self.cfg.profiles.get(lg) if lg is not None else None
            for i, tok in enumerate(tl):
                mask[b, i] = True
                stats["segments"] += 1
                marks, base = _strip_stress(tok.text)
                if self.arm == "atomic_fixed":
                    sid = self.seg_to_id.get(tok.text)
                    if sid is None:
                        sid = self.seg_to_id.get(base)
                        stats["atomic_fallback_base" if sid is not None else "atomic_unknown"] += 1
                    seg_ids[b, i] = UNK if sid is None else sid
                    feats[b, i] = torch.tensor([float(tok.word_initial), float(tok.word_final),
                                                float("ˈ" in marks), float("ˌ" in marks)])
                elif self.arm == "flat_v2":
                    vec = v2.segment_feature_vector(tok.text, tok.word_initial, tok.word_final, version=2)
                    stats["unknown_symbol"] += int(vec[v2.FEATURE_INDEX["unknown_symbol"]])
                    feats[b, i] = torch.tensor(vec)
                else:
                    text = tok.text
                    if self.arm == "hybrid_v3_shuffled":
                        text = marks + self.cfg.shuffle_map.get(base, base)
                    vec = v3.segment_feature_vector(text, tok.word_initial, tok.word_final, profile=profile)
                    stats["unknown_symbol"] += int(vec[v3.FEATURE_INDEX["unknown_symbol"]])
                    feats[b, i] = torch.tensor(vec)
        return {"features": feats.to(dev), "seg_ids": seg_ids.to(dev), "seg_mask": mask.to(dev),
                "lengths": torch.tensor([len(t) for t in toks], dtype=torch.long, device=dev),
                "lang_ids": lang_ids.to(dev), "stats": stats}

    # ------------------------------------------------------------------ forward

    def front(self, pack: dict) -> torch.Tensor:
        x = pack["features"]
        if self.arm == "atomic_fixed":
            ids = pack["seg_ids"]
            if self.training and self.cfg.unk_dropout > 0:
                drop = (torch.rand(ids.shape, device=ids.device) < self.cfg.unk_dropout) & (ids != PAD)
                ids = torch.where(drop, torch.full_like(ids, UNK), ids)
            return self.atomic(ids) + self.prosody(x)
        if self.arm == "flat_v2":
            return self.feat_mlp(x)
        a, b = v3.LANES["modifier"]
        core = self.additive(torch.cat([x[..., :a], x[..., b:]], dim=-1))
        gate = torch.sigmoid(self.mod_gate(core)) * x[..., a:b]
        h = core + self.mod_scale * (gate @ self.modifier)
        inter = self.inter_out(F.gelu(self.inter_in(x), approximate="tanh"))
        if self.training and self.cfg.interaction_dropout > 0:
            keep = (torch.rand(inter.shape[:2], device=inter.device) >= self.cfg.interaction_dropout).to(inter.dtype)
            inter = inter * keep[..., None]
        return h + inter

    def forward(self, pack: dict) -> torch.Tensor:
        m = pack["seg_mask"].unsqueeze(-1).to(pack["features"].dtype)
        h = self.front_norm(self.front(pack)) * m
        h = self.lang_film(h, pack["lang_ids"]) * m
        for blk in self.ctx_blocks:
            h = blk(h, m)
        out = self.out_proj(self.out_norm(h))
        return out / out.norm(dim=-1, keepdim=True).clamp_min(1e-6) * self.out_gain * m

    def encode_texts(self, texts: list[str], languages: list[str | None] | None = None,
                     unknown_language: str = "error") -> tuple[torch.Tensor, torch.Tensor]:
        pack = self.featurize_texts(texts, languages, unknown_language=unknown_language)
        return self.forward(pack), pack["lengths"]

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_encoder(cfg_json: dict, state: dict | None = None) -> UPBEncoder:
    enc = UPBEncoder(EncoderConfig.from_json(dict(cfg_json)))
    if state is not None:
        enc.load_state_dict(state, strict=True)
    return enc


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


===== END OF INPUT. Files inlined above, in order: reviews/20261211_evening/NIGHT_READOUT.md; reviews/20261211_evening/NIGHT_PLAN.md; reviews/20261211_evening/READOUT.md; reviews/20261211_evening/VALIDATION.md; upbn/encoder.py =====
First line of your answer: state whether you can see this END OF INPUT marker and the file count (5).