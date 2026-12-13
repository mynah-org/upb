# C1 extensions — four flat seeds and a second hybrid parent

## Audit and panel

The extension marker is `c1x.DONE`. The worker-2 audit for prefix
`SA-c1x-` verifies all 33 extension entries: PFZS3/4 and PYZS1/2 smokes,
trainings, and readouts. The common acoustic panels are Kabyle (kab): 150
held-out zˤ targets with 24 plain-z twins, 57 held-out sˤ targets with 45
plain-s twins, and a q sub-panel with 109 scored q targets and 16 plain-k
twins. The parent-language preservation panels cover cs, en, hi, it, sw, xh
and yo. The separate `par`
readout that was meant to establish the flat-parent and second-hybrid-parent
baselines failed all six parent-generation entries on the source-contract
check; it is not a usable baseline.

## Raw table before the rules

The greedy tables show the following 2,000-step results. `z` is marked /
decoded as z / joint out of 150; plain-z is false marks / decoded z out of
24; `s` is joint out of 57; plain-s is false marks / decoded s out of 45; q
is marked / joint out of 109; plain-k is false marks out of 16.

| arm | zˤ | plain z | sˤ joint* | plain s | q | plain k | cap |
|---|---:|---:|---:|---:|---:|---:|---:|
| PFZS3 | 36 / 129 / 27 | 1 / 23 | 10 | 0 / 39 | 61 / 13 | 1 | 0/146 |
| PFZS4 | 50 / 140 / 45 | 2 / 23 | 15 | 0 / 37 | 53 / 16 | 0 | 0/146 |
| PYZS1 | 94 / 108 / 62 | 0 / 23 | 17 | 1 / 38 | 64 / 14 | 1 | 0/146 |
| PYZS2 | 105 / 123 / 85 | 2 / 24 | 23 | 0 / 36 | 67 / 26 | 0 | 10/146 |

\* The sˤ probe is invalid on real speech; these sˤ joint counts are
unsupported and descriptive only.

The raw result is seed-sensitive. PFZS3/4 give zˤ joints 27 and 45, while
PYZS1/2 give 62 and 85. Both second-parent arms acquire q by the registered
seen-q count, but PYZS2 has ten capped z-panel generations, above the fixed
eight-of-146 limit. These counts are read against the primary hybrid row in
the tables, not against the missing parent-2 baseline.

## Registered and amended rules

For PFZS3/4, the fixed per-seed bars pass: coverage is complete, 1,218 donor
rows were removed, caps are zero, plain-z and plain-s preservation bars pass,
and the q / plain-k bars pass. The four-seed flat extension nevertheless has
the registered block verdict **NOT READABLE**, because PFZS1 already failed
the registered plain-s bar at 35/45. The parent-referenced four-seed gate
cannot be applied: the flat-parent baseline needed for its relative
preservation check was not verified. The apparent four-seed zˤ mean of 27
(15, 21, 27, 45) therefore receives no amended outcome; calling it
“FLAT DOES NOT” would fail the self-check.

For C1-P2, PYZS2 independently fails the unchanged cap bar (10/146 > 8/146),
and the required parent-2 baseline is absent because the `par` entries failed
their source contract. The primary amended reading is therefore **NOT
READABLE**, before any replication label can be applied. PYZS1's raw zˤ joint
of 62 and PYZS2's 85 are retained as provisional table observations, not as a
second-parent replication. The fixed bars and the amended gate cannot turn a
failed verified gate into a readable block.

## Scientific effect

The four flat seeds do not provide an accepted architectural comparison: the
registered flat cell is unreadable, and its amended parent-relative check is
missing. The second hybrid parent also does not provide an accepted
replication: one verified arm fails the cap gate and its baseline contract
failed. Thus the near-identical-additive-map prediction in PLAN 13.0 remains
untouched, not weakened or supported by these extensions. The high PYZS raw
zˤ joints are a hypothesis-generating signal only. No claim is made from the
unsupported sˤ probe.

## Next three discriminating experiments

1. Rebuild the parent baseline readout with the evaluator/training source
   contract fixed, then rerun the calibrated identity re-score on the existing
   flat, hybrid, and parent-2 generations.
2. Run the pre-registered plain-z injection on existing checkpoints; it tests
   modifier transfer outside emphatic carrier contexts without another
   training confound.
3. If the repaired baselines pass, repeat only the minimum missing flat and
   parent-2 readouts; otherwise redesign the gate around the verified identity
   score rather than spend another training budget.

I9/I9-bal remains the best first training proposal provisionally, after the
calibrated generation checks and ZS1 contract repair. No extension here
overtakes it.
