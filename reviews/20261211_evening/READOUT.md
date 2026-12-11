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
