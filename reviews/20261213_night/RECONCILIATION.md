# Pre-queue review of the night's two blocks (13 December) — reconciliation

Reviewer: Neon, high effort, read-only, from the pre-registrations and the specifications (`PROMPT.md`,
`NEON.md`). Verdict: both blocks GO WITH FIXES. Every fix was applied BEFORE anything was queued.

| finding | class | done |
|---|---|---|
| F2 rule 1: a save inside a 4,000-step run is not a rerun of a 1,000-step run; its threshold clause pointed at thresholds that do not exist | CONFIRMED | rule 1 is descriptive only; no threshold depends on it |
| F2 rules 2 and 4 not decidable: SUSTAINED defined jointly but used per step; a branch approved 2,000 steps when parents were already lost there; no branch for "both steps fine", for DEGRADES, for a seed split; interval unit unstated | CONFIRMED | definitions per step, 95 % interval over the 100 sentences, a five-row table tried in order, the split takes the smaller step count |
| F2 rule 3: caps compared with the anchor's RAW panel although the run starts from its EMA weights; pooled caps; no guard on French's own cap rate | CONFIRMED | per calibrated language against the anchor's EMA counts (+2); French guard (more than 20 of 200 at the cap) |
| F2 measures French under more exposure than a consolidated run | CONFIRMED (scope) | stated in "What it is not" |
| F2 specification: no evaluator pin on the parent-language and French generations | CONFIRMED | pin `c89b99e` added to the 14 generation entries (the pin of the day's other generations) |
| both specifications chain the second seed's training onto a secondary EMA entry | CONFIRMED | the second training depends on the first training only |
| C1: a gate failure in seeds 3-4 would have left a passing two-seed result standing (asymmetric) | CONFIRMED | the four-seed reading is the verdict; a VERIFIED run failing a gate makes it not readable, whichever seed; infrastructure failures are re-run |
| C1: "both seeds" unmapped; C1 strength could differ between seeds | CONFIRMED | "all four seeds"; one strength for all |
| C1: a four-seed C2 had "a third seed" as follow-up | CONFIRMED | follow-up written by cause |
| the PXZS4 half of the specification was not shown to the reviewer | checked here | 24 entries, no stray name of the third seed except the training dependency, seed 20261212, EMA variable on the EMA entry, the same exclusion |
| optional: EMA parent panels at 2,000 steps for a paired 2,000 / 4,000 EMA line | NOT TAKEN | the EMA line decides nothing in this block; it can be generated later from the saved checkpoints |
| worker imbalance (1 seed on worker 1, 3 on worker 2) | NOTE | stated as a limit in the amendment |

## Second part (12:36 UTC): the third seed of the Kabyle curve and the flat-encoder holdout — `PROMPT_SECOND.md`, `NEON_SECOND.md`
Verdict: both GO WITH FIXES; every fix applied before queueing.
| finding | class | done |
|---|---|---|
| the third seed should also be stated alone, as the out-of-sample check; "three seeds of one parent" | CONFIRMED | added (16.2 e) |
| no three-seed rule for q and stopping; rule 1's step pair, pooling and coverage fallback unstated; 3,000 against 4,000 could become an unregistered claim | CONFIRMED | stated; 3,000 against 4,000 is descriptive only |
| C1-F: "four-seed means" called a typo | REJECTED with evidence | block C1 has four seeds by its amendment of 13 December (the reviewer's bundle held the block without it); wording clarified |
| C1-F: the gate summary dropped "1,218 rows removed"; precedence unstated; diagnostics' role unstated | CONFIRMED | restored and stated |
| C1-F: sˤ joint in the stem and in no reading | CONFIRMED | declared descriptive |
| C1-F: "tied to the encoder" walked back by its parenthesis; hybrid-tuned recipe confound unnamed; the flat sweep of C1's follow-up is impossible | CONFIRMED | reworded; confound named; impossibility stated |
| specification: the second flat training depended on the first | CONFIRMED | depends on the smoke |
| checks asked: step-3,000 panels omit sˤ as in the cloned seed; panel hashes equal across workers | CHECKED | the third seed is a string clone of the second seed's two specifications (same panels per step); panels were hash-compared across workers for block C1 this morning |

## Third part (commit time): implementation review of the French readout chain and the new specifications — `PROMPT_MUSE_F2_READOUT.md`, `MUSE_F2_READOUT.md` (read-only enforced; nothing was run by the reviewer)
| finding | disposition |
|---|---|
| recognitions are not bound to the current generation (a stale file would be paired), including the pre-existing baselines of `FR3` and the anchor's EMA panel | ACCEPTED as a limit of the chain: the arms of the block did not exist before today (no stale file can exist for them); the two baselines come from entries the execution audit verified; **when the block is read, the source hashes recorded beside each recognition are compared with the generation's `results.json` by hand** |
| SKIPPED was exempted for every entry of the block | FIXED for later runs (only the second seed's moved entries are exempt); the running chain (started from commit `d198c02`) has the earlier text: a skipped first-seed entry would still fail it, through the missing recognition |
| a failed queue listing inside the "not passed" step was silent | FIXED for later runs (noted) |
| the second seed's parent-language generations are fetched by the scoring step, returns unchecked | ACCEPTED: a missing one leaves no recognition and the chain fails on it |
| the rendered second-seed queue with absolute donor paths should be verified and recorded | DONE at queueing time (every donor path and the anchor checked to exist, no literal variable; `docs/SUPERVISED_TRACK.md` section 17, execution record) |
No finding on the three other specifications required a change.

## Fourth part: the larger-replay block, the French step-3,000 generations, and three overnight extensions
- **Specifications of block R1 and of the French additions** — read-only implementation review (`MUSE_R1_SPECS.md`):
  no defect; its one request (confirm that the dependency id `SA-f2r1-FX3-TRAIN` exists in the queue) was checked
  before queueing (PASS in worker 1's queue). Block R1's design is the scientific review's own
  (`reviews/20261213_tracks/NEON.md`, question 3), adopted in part (the larger pool first).
- **Three extensions** — scientific pre-queue review (`PROMPT_FOURTH.md`, `NEON_FOURTH.md`): all GO WITH FIXES,
  applied before queueing:
| finding | done |
|---|---|
| "make sure the audio exists" is sound only if every checkpoint and audio file is kept and no follow-up is decided from the greedy tables before the calibrated re-scoring | written into the block |
| flat seeds: the four-seed wording of FLAT DOES NOT; precedence among two-seed / four-seed and registered / amended readings; no fallback to two seeds; depend on the flat smoke | written; dependency added |
| parent 2: NOT READABLE checked first; amended gate primary, per seed, without the four-seed mean clause; parent 2's levels logged before opening; replication labels conditional on block C1's outcome A; pretraining parity and vetted-parent note | written |
| raw panels: one primary paired outcome per panel; a cross-cell summary; the Swahili threshold in the reading | written |
